//! Reproducible VoiceCover DSP & Neural RVC v2 performance benchmark.
//!
//! Run with:
//! ```bash
//! cargo run --release --example bench
//! ```

use std::f32::consts::PI;
use std::time::Instant;

use voicecover::dsp::{
    FRAME_SIZE, GlobalPreampParams, SAMPLE_RATE, VoicePipeline, builtin_presets,
};

fn synth_speech_like(total_samples: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(total_samples);
    for n in 0..total_samples {
        let t = n as f32 / SAMPLE_RATE;
        // Slowly varying vocal fundamental (120..165 Hz) with 10 harmonics
        let f0 = 140.0 + 20.0 * (2.0 * PI * 1.3 * t).sin();
        let mut s = 0.0f32;
        for h in 1..=10 {
            let amp = 0.35 / (h as f32).powf(0.85);
            s += amp * (2.0 * PI * f0 * h as f32 * t).sin();
        }
        out.push(s * 0.45);
    }
    out
}

fn percentile_us(sorted_us: &[f64], p: f64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_us.len() - 1) as f64 * p).round() as usize;
    sorted_us[idx.min(sorted_us.len() - 1)]
}

fn main() {
    voicecover::dsp::enable_realtime_ftz_daz();

    println!("=== VoiceCover Pure-Rust DSP Frame Benchmark (48 kHz, 480 samples = 10.0 ms/frame) ===");
    let warmup_frames = 50usize;
    let bench_frames = 1_000usize; // 10.0 seconds of audio per preset
    let signal = synth_speech_like((warmup_frames + bench_frames) * FRAME_SIZE);

    let preamp = GlobalPreampParams {
        voice_changer_enabled: true,
        mic_muted: false,
        denoise_enabled: true,
        noise_gate_enabled: true,
        echo_cancel_enabled: false,
        noise_gate_threshold_db: -50.0,
        input_gain_db: 0.0,
    };

    let target_ids = [
        "clean",
        "studio-radio",
        "lobby-2014",
        "walkie-talkie",
        "kid",
        "deep-giant",
        "robot",
        "demon-cave",
    ];

    println!(
        "{:<18} | {:>10} | {:>10} | {:>10} | {:>10}",
        "Preset", "Mean (ms)", "p99 (ms)", "1-Core CPU", "Realtime x"
    );
    println!("{}", "-".repeat(70));

    let presets = builtin_presets();
    let mut frame = [0.0f32; FRAME_SIZE];

    for id in target_ids {
        let Some(preset) = presets.iter().find(|p| p.id == id) else {
            continue;
        };
        let mut pipe = VoicePipeline::new();
        let mut times_us = Vec::with_capacity(bench_frames);

        for f in 0..(warmup_frames + bench_frames) {
            let offset = f * FRAME_SIZE;
            frame.copy_from_slice(&signal[offset..offset + FRAME_SIZE]);
            let t0 = Instant::now();
            let _ = pipe.process_frame(&mut frame, &preamp, &preset.params);
            let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
            if f >= warmup_frames {
                times_us.push(us);
            }
        }

        times_us.sort_by(|a, b| a.total_cmp(b));
        let mean_us = times_us.iter().sum::<f64>() / times_us.len() as f64;
        let p99_us = percentile_us(&times_us, 0.99);
        let mean_ms = mean_us / 1_000.0;
        let p99_ms = p99_us / 1_000.0;
        let cpu_pct_one_core = (mean_ms / 10.0) * 100.0;
        let realtime_x = 10.0 / mean_ms.max(1e-6);

        println!(
            "{:<18} | {:>8.3}ms | {:>8.3}ms | {:>9.2}% | {:>9.1}x",
            preset.name, mean_ms, p99_ms, cpu_pct_one_core, realtime_x
        );
    }

    // Optional Neural RVC v2 ONNX benchmark if any local ONNX model is installed
    let candidate = voicecover::ai::catalog::BUILTIN_AI_MODELS
        .iter()
        .find(|m| voicecover::ai::catalog::is_model_ready(m.id));
    if let Some(model) = candidate {
        if let Some(path) = voicecover::ai::catalog::resolve_model_path(model.id) {
            println!("\n=== VoiceCover Neural RVC v2 ONNX Benchmark (540 ms window = 450 ms ctx + 90 ms hop) ===");
            match voicecover::ai::rvc::RvcEngine::load(&path, model.sample_rate) {
                Ok(mut engine) => {
                    let n = 8_640usize; // 540 ms @ 16 kHz
                    let audio_16k: Vec<f32> = (0..n)
                        .map(|i| {
                            let t = i as f32 / 16_000.0;
                            0.35 * (2.0 * PI * 140.0 * t).sin()
                                + 0.15 * (2.0 * PI * 280.0 * t).sin()
                        })
                        .collect();

                    // MPM warmup + 10 steady hops
                    let _ = engine.infer_16k(&audio_16k, 12.0, false);
                    let mut mpm_ms = Vec::with_capacity(10);
                    for _ in 0..10 {
                        let t0 = Instant::now();
                        let _ = engine.infer_16k(&audio_16k, 12.0, false);
                        mpm_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
                    }
                    let mpm_mean = mpm_ms.iter().sum::<f64>() / mpm_ms.len() as f64;
                    println!(
                        "Provider: {} | Fast Rust MPM  | Mean: {:.1} ms / 90 ms hop ({:.1}x realtime)",
                        engine.provider_name,
                        mpm_mean,
                        90.0 / mpm_mean
                    );

                    if voicecover::ai::catalog::is_rmvpe_installed() {
                        engine.sync_rmvpe(true);
                        let _ = engine.infer_16k(&audio_16k, 12.0, true);
                        let mut rmvpe_ms = Vec::with_capacity(10);
                        for _ in 0..10 {
                            let t0 = Instant::now();
                            let _ = engine.infer_16k(&audio_16k, 12.0, true);
                            rmvpe_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
                        }
                        let rmvpe_mean = rmvpe_ms.iter().sum::<f64>() / rmvpe_ms.len() as f64;
                        println!(
                            "Provider: {} | Neural RMVPE   | Mean: {:.1} ms / 90 ms hop ({:.1}x realtime)",
                            engine.provider_name,
                            rmvpe_mean,
                            90.0 / rmvpe_mean
                        );
                    }
                }
                Err(e) => println!("Skipped ONNX benchmark: {e}"),
            }
        }
    }
}
