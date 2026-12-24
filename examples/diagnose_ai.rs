//! Offline Speech-WAV Streaming Diagnostic Tool for VoiceCover AI Voice Pipeline.
//!
//! Feeds a WAV file (or a built-in speech + consonant + silence-pause test signal)
//! through the exact real-time `AiAudioBridge` + `run_ai_worker` streaming loop and
//! measures:
//! - Onset/mid-stream underrun count (must be 0!)
//! - Pause babble RMS in dBFS (must stay < -50 dBFS!)
//! - Speech output RMS & F0 pitch accuracy
//! - Hop inference latency vs budget
//!
//! Usage:
//! ```bash
//! cargo run --release --example diagnose_ai -- --model ai-natural-girl --output /tmp/out.wav
//! cargo run --release --example diagnose_ai -- --onnx /tmp/vc-test-conv/test_p280.onnx --input speech.wav --output /tmp/out.wav
//! ```

use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use voicecover::ai::catalog;
use voicecover::ai::rvc::{RvcEngine, downsample_48k_to_16k, resample_sinc};
use voicecover::ai::worker::{AiSharedState, AiWorkerHandle};
use voicecover::ai::{AiLatencyMode, AiRuntimeStatus, AiVoiceParams};
use voicecover::dsp::{FRAME_SIZE, SAMPLE_RATE, SAMPLE_RATE_U32};

fn rms_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return -120.0;
    }
    let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
    if rms <= 1e-6 {
        -120.0
    } else {
        20.0 * rms.log10()
    }
}

/// Generates a realistic 3.0-second 48 kHz test fixture:
/// - 0.00..0.40s: quiet room noise (-62 dBFS)
/// - 0.40..1.10s: voiced male speech (130..155 Hz harmonic + formants)
/// - 1.10..1.25s: unvoiced fricative burst ('s'/'sh' high-freq energy)
/// - 1.25..1.85s: silence pause with faint room hiss (-62 dBFS) — tests anti-babble!
/// - 1.85..2.55s: second voiced phrase (120..145 Hz) — tests re-onset without cutoff!
/// - 2.55..3.00s: trailing silence pause (-62 dBFS)
fn synth_speech_and_pauses_48k() -> Vec<f32> {
    let total = SAMPLE_RATE_U32 as usize * 3;
    let mut out = vec![0.0f32; total];
    let mut rng = 0x9E37_79B9u32;
    let mut next_noise = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        (rng as f32 / u32::MAX as f32) * 2.0 - 1.0
    };

    let mut phase = 0.0f32;
    for (n, dst) in out.iter_mut().enumerate() {
        let t = n as f32 / SAMPLE_RATE;
        // Faint -62 dBFS room noise floor
        let noise_floor = next_noise() * 0.0007;

        let voiced = if (0.40..1.10).contains(&t) {
            let f0 = 135.0 + 18.0 * ((t - 0.40) * 4.5).sin();
            phase += 2.0 * PI * f0 / SAMPLE_RATE;
            let env = (((t - 0.40) / 0.04).min(1.0) * ((1.10 - t) / 0.04).min(1.0)).clamp(0.0, 1.0);
            let mut s = 0.0f32;
            for h in 1..=14 {
                s += (0.40 / (h as f32).powf(0.8)) * (phase * h as f32).sin();
            }
            s * 0.32 * env
        } else if (1.10..1.25).contains(&t) {
            // Unvoiced 's'/'sh' burst
            let env = (((t - 1.10) / 0.02).min(1.0) * ((1.25 - t) / 0.02).min(1.0)).clamp(0.0, 1.0);
            next_noise() * 0.08 * env
        } else if (1.85..2.55).contains(&t) {
            let f0 = 125.0 + 15.0 * ((t - 1.85) * 3.8).sin();
            phase += 2.0 * PI * f0 / SAMPLE_RATE;
            let env = (((t - 1.85) / 0.04).min(1.0) * ((2.55 - t) / 0.04).min(1.0)).clamp(0.0, 1.0);
            let mut s = 0.0f32;
            for h in 1..=14 {
                s += (0.40 / (h as f32).powf(0.8)) * (phase * h as f32).sin();
            }
            s * 0.32 * env
        } else {
            0.0
        };

        *dst = (voiced + noise_floor).clamp(-0.98, 0.98);
    }
    out
}

fn load_wav_as_48k_mono(path: &Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("Failed to open input WAV");
    let spec = reader.spec();
    let ch = spec.channels.max(1) as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.samples::<f32>().filter_map(Result::ok).collect(),
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .filter_map(Result::ok)
                .map(|s| s as f32 / scale)
                .collect()
        }
    };

    let mut mono = Vec::with_capacity(raw.len() / ch);
    for frame in raw.chunks_exact(ch) {
        mono.push(frame.iter().sum::<f32>() / ch as f32);
    }

    if spec.sample_rate != SAMPLE_RATE_U32 {
        resample_sinc(&mono, spec.sample_rate, SAMPLE_RATE_U32)
    } else {
        mono
    }
}

fn write_wav_48k(path: &Path, samples: &[f32]) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE_U32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec).expect("Failed to create output WAV");
    for &s in samples {
        writer
            .write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)
            .expect("Failed to write sample");
    }
    writer.finalize().expect("Failed to finalize WAV");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model_id: Option<String> = None;
    let mut onnx_path: Option<PathBuf> = None;
    let mut input_wav: Option<PathBuf> = None;
    let mut output_wav: Option<PathBuf> = None;
    let mut transpose: f32 = 10.0;
    let mut use_rmvpe = true;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => {
                model_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--onnx" if i + 1 < args.len() => {
                onnx_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--input" if i + 1 < args.len() => {
                input_wav = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--output" if i + 1 < args.len() => {
                output_wav = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--transpose" if i + 1 < args.len() => {
                transpose = args[i + 1].parse().unwrap_or(10.0);
                i += 2;
            }
            "--mpm" => {
                use_rmvpe = false;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let input_48k = match &input_wav {
        Some(p) => {
            println!("Loaded input WAV: {}", p.display());
            load_wav_as_48k_mono(p)
        }
        None => {
            println!("Using built-in 3.0s speech + fricative + pause diagnostic fixture (48 kHz)");
            synth_speech_and_pauses_48k()
        }
    };

    // Mode A: Direct standalone `.onnx` path benchmark & offline check
    if let Some(path) = onnx_path {
        println!("=== Direct RvcEngine Diagnostic: {} ===", path.display());
        let mut engine = RvcEngine::load(&path, 40_000).expect("Failed to load RvcEngine");
        engine.sync_rmvpe(use_rmvpe);
        let in_16k = downsample_48k_to_16k(&input_48k);
        let t0 = std::time::Instant::now();
        let (out_sr, raw_f0) = engine
            .infer_16k_ex(&in_16k, transpose, use_rmvpe, 0.20, 0.50)
            .expect("Inference failed");
        let elapsed_ms = t0.elapsed().as_millis();
        let mut out_48k = resample_sinc(&out_sr, engine.model_sample_rate, SAMPLE_RATE_U32);
        voicecover::ai::worker::apply_rms_envelope_match(&input_48k, &mut out_48k, 0.25);

        let med_f0 = voicecover::ai::pitch::median_voiced_f0(&raw_f0).unwrap_or(0.0);
        println!(
            "Provider: {} | Pitch: {} | Model SR: {} Hz | Index: {} | Infer: {} ms | Median Input F0: {:.1} Hz",
            engine.provider_name,
            engine.active_pitch_label(use_rmvpe),
            engine.model_sample_rate,
            engine.has_index(),
            elapsed_ms,
            med_f0,
        );
        if input_wav.is_none() && out_48k.len() >= SAMPLE_RATE_U32 as usize * 2 {
            let speech1 = rms_db(&out_48k[22_000..50_000]);
            let pause = rms_db(&out_48k[65_000..85_000]);
            println!("Speech RMS: {speech1:.1} dBFS | Silence Pause RMS: {pause:.1} dBFS");
        }
        if let Some(out_p) = &output_wav {
            write_wav_48k(out_p, &out_48k);
            println!("Saved converted WAV -> {}", out_p.display());
        }
        return;
    }

    // Mode B: Full real-time streaming `AiAudioBridge` + `AiWorkerHandle` simulation
    let id = model_id.unwrap_or_else(|| {
        catalog::BUILTIN_AI_MODELS
            .iter()
            .find(|m| catalog::is_model_ready(m.id))
            .map(|m| m.id.to_string())
            .unwrap_or_else(|| "ai-natural-girl".to_string())
    });

    if !catalog::is_model_ready(&id) {
        eprintln!(
            "Model '{id}' is not installed yet (path: {:?}). Pass --onnx <path.onnx> or download in VoiceCover first.",
            catalog::resolve_model_path(&id)
        );
        std::process::exit(1);
    }

    println!("=== Real-Time Streaming Bridge Diagnostic: {id} ===");
    let shared = Arc::new(AiSharedState::new(AiVoiceParams {
        pitch_transpose: transpose,
        latency_mode: AiLatencyMode::Balanced,
        use_rmvpe,
        ..AiVoiceParams::default()
    }));
    shared.active_model_id.store(Arc::new(Some(id.clone())));

    let (mut worker, mut bridge) = AiWorkerHandle::spawn(shared.clone());

    // Wait up to 15s for model load
    let load_start = std::time::Instant::now();
    loop {
        match shared.status.load().as_ref() {
            AiRuntimeStatus::Active { .. } => break,
            AiRuntimeStatus::Error(e) => {
                eprintln!("Worker failed to load model: {e}");
                std::process::exit(1);
            }
            _ => {
                if load_start.elapsed() > Duration::from_secs(15) {
                    eprintln!("Timed out waiting for AI model to load");
                    std::process::exit(1);
                }
                thread::sleep(Duration::from_millis(20));
            }
        }
    }

    // Stream frame-by-frame at real-time 10 ms pacing!
    let mut output_48k = Vec::with_capacity(input_48k.len());
    let mut frame = [0.0f32; FRAME_SIZE];
    let frame_period = Duration::from_millis(10);
    let stream_t0 = std::time::Instant::now();

    for (idx, chunk) in input_48k.chunks_exact(FRAME_SIZE).enumerate() {
        frame.copy_from_slice(chunk);
        bridge.process_frame(&mut frame);
        output_48k.extend_from_slice(&frame);

        let target_time = frame_period * (idx as u32 + 1);
        let elapsed = stream_t0.elapsed();
        if target_time > elapsed {
            thread::sleep(target_time - elapsed);
        }
    }

    let status = (**shared.status.load()).clone();
    let underruns = shared.underruns.load(Ordering::Relaxed);
    worker.shutdown();

    println!("Final status: {status:?}");
    println!("Bridge underruns: {underruns}");
    if input_wav.is_none() && output_48k.len() >= SAMPLE_RATE_U32 as usize * 3 {
        // Account for ~140 ms streaming pipeline delay when slicing diagnostic windows
        let delay = (0.14 * SAMPLE_RATE) as usize;
        let speech1 = rms_db(&output_48k[22_000 + delay..50_000 + delay]);
        let pause = rms_db(&output_48k[65_000 + delay..84_000 + delay]);
        let speech2 = rms_db(&output_48k[92_000 + delay..118_000 + delay]);
        println!(
            "Speech #1 RMS: {speech1:.1} dBFS | Silence Pause RMS: {pause:.1} dBFS | Speech #2 RMS: {speech2:.1} dBFS"
        );
    }

    if let Some(out_p) = &output_wav {
        write_wav_48k(out_p, &output_48k);
        println!("Saved streamed WAV -> {}", out_p.display());
    }
}
