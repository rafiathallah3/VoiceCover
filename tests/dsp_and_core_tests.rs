use std::f32::consts::PI;

use rustfft::{FftPlanner, num_complex::Complex};
use voicecover::config::AppConfig;
use voicecover::dsp::{
    DspParams, FRAME_SIZE, GlobalPreampParams, SAMPLE_RATE, VoicePipeline, builtin_presets,
};

/// Generates a speech-like harmonic pulse wave with fundamental `f0` Hz
/// and realistic vocal formant emphasis.
fn synth_vocal_signal(f0_hz: f32, total_samples: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(total_samples);
    for n in 0..total_samples {
        let t = n as f32 / SAMPLE_RATE;
        let mut s = 0.0f32;
        for h in 1..=12 {
            let freq = f0_hz * h as f32;
            if freq >= SAMPLE_RATE * 0.45 {
                break;
            }
            // Gentle vocal-like spectral rolloff
            let amp = 0.35 / (h as f32).powf(0.85);
            s += amp * (2.0 * PI * freq * t).sin();
        }
        out.push(s * 0.55);
    }
    out
}

/// Measures the dominant spectral peak frequency in `samples[start..start+4096]`
/// within `[min_hz, max_hz]`.
fn dominant_frequency_hz(samples: &[f32], min_hz: f32, max_hz: f32) -> f32 {
    let n = 4096usize;
    assert!(samples.len() >= n);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);

    let mut buf: Vec<Complex<f32>> = samples[..n]
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let w = 0.5 - 0.5 * (2.0 * PI * i as f32 / n as f32).cos();
            Complex::new(s * w, 0.0)
        })
        .collect();
    fft.process(&mut buf);

    let min_bin = ((min_hz * n as f32) / SAMPLE_RATE).ceil() as usize;
    let max_bin = ((max_hz * n as f32) / SAMPLE_RATE).floor() as usize;

    let mut best_bin = min_bin;
    let mut best_mag = 0.0f32;
    for k in min_bin..=max_bin.min(n / 2 - 1) {
        let m = buf[k].norm();
        if m > best_mag {
            best_mag = m;
            best_bin = k;
        }
    }
    best_bin as f32 * SAMPLE_RATE / n as f32
}

/// Measures average spectral energy inside `[low_hz, high_hz]`.
fn band_energy(samples: &[f32], low_hz: f32, high_hz: f32) -> f32 {
    let n = 4096usize;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);

    let mut buf: Vec<Complex<f32>> = samples[..n]
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let w = 0.5 - 0.5 * (2.0 * PI * i as f32 / n as f32).cos();
            Complex::new(s * w, 0.0)
        })
        .collect();
    fft.process(&mut buf);

    let b0 = ((low_hz * n as f32) / SAMPLE_RATE).ceil() as usize;
    let b1 = ((high_hz * n as f32) / SAMPLE_RATE).floor() as usize;
    let mut energy = 0.0f32;
    for k in b0..=b1.min(n / 2 - 1) {
        energy += buf[k].norm_sqr();
    }
    energy / (b1.saturating_sub(b0) + 1) as f32
}

#[test]
fn all_12_presets_are_stable_bounded_and_finite_under_stress() {
    let presets = builtin_presets();
    assert_eq!(
        presets.len(),
        18,
        "Expected 12 DSP + 3 realistic female AI + 3 Anime JP AI presets"
    );

    let mut pipeline = VoicePipeline::new();
    let preamp = GlobalPreampParams {
        voice_changer_enabled: true,
        mic_muted: false,
        denoise_enabled: true,
        noise_gate_enabled: true,
        echo_cancel_enabled: false,
        noise_gate_threshold_db: -55.0,
        input_gain_db: 2.0,
    };

    // Process 1 second per preset + rapid switching with mixed speech, noise, and spikes
    let vocal = synth_vocal_signal(155.0, SAMPLE_RATE as usize);
    let mut frame = [0.0f32; FRAME_SIZE];

    for (idx, preset) in presets.iter().enumerate() {
        let mut max_out = 0.0f32;
        for chunk in vocal.chunks_exact(FRAME_SIZE) {
            frame.copy_from_slice(chunk);
            // Inject occasional non-finite guard stress test on first sample of first preset
            if idx == 0 && max_out == 0.0 {
                frame[0] = f32::NAN;
            }
            let metrics = pipeline.process_frame(&mut frame, &preamp, &preset.params);
            assert!(metrics.output_rms.is_finite());
            for &s in &frame {
                assert!(s.is_finite(), "Preset {} emitted non-finite sample", preset.id);
                assert!(
                    s.abs() <= 1.001,
                    "Preset {} exceeded [-1, 1] limiter ceiling: {s}",
                    preset.id
                );
                if s.abs() > max_out {
                    max_out = s.abs();
                }
            }
        }
        assert!(
            max_out > 0.02,
            "Preset {} produced near-silent output ({max_out})",
            preset.id
        );
    }
}

#[test]
fn pitch_shifter_shifts_fundamental_accurately_for_kid_girl_deep_and_helium() {
    let f0 = 160.0f32;
    // Pure sine test verifies exact fundamental transposition ratio without harmonic ambiguity
    let total = FRAME_SIZE * 40; // 400 ms
    let input: Vec<f32> = (0..total)
        .map(|n| 0.45 * (2.0 * PI * f0 * n as f32 / SAMPLE_RATE).sin())
        .collect();

    let preamp = GlobalPreampParams {
        voice_changer_enabled: true,
        mic_muted: false,
        denoise_enabled: false,
        noise_gate_enabled: false,
        echo_cancel_enabled: false,
        noise_gate_threshold_db: -60.0,
        input_gain_db: 0.0,
    };

    let cases = [
        ("kid", 5.2f32),
        ("girl", 6.5f32),
        ("deep-giant", -5.5f32),
        ("chipmunk", 9.0f32),
    ];

    let presets = builtin_presets();
    for (id, expected_semitones) in cases {
        let preset = presets.iter().find(|p| p.id == id).unwrap();
        let mut p = preset.params.clone();
        p.sub_octave_mix = 0.0; // isolate primary F0 pitch peak

        let mut pipe = VoicePipeline::new();
        let mut out = Vec::with_capacity(total);
        let mut frame = [0.0f32; FRAME_SIZE];

        for chunk in input.chunks_exact(FRAME_SIZE) {
            frame.copy_from_slice(chunk);
            pipe.process_frame(&mut frame, &preamp, &p);
            out.extend_from_slice(&frame);
        }

        // Skip initial STFT warmup (first 4000 samples)
        let measured = dominant_frequency_hz(&out[4096..], 80.0, 600.0);
        let expected_hz = f0 * 2.0_f32.powf(expected_semitones / 12.0);
        let err_hz = (measured - expected_hz).abs();
        assert!(
            err_hz < 22.0,
            "Preset {id}: expected ~{expected_hz:.1} Hz, measured {measured:.1} Hz (err {err_hz:.1} Hz)"
        );
    }
}

#[test]
fn lobby_2014_applies_headset_bandpass_and_keeps_peaks_safe() {
    let presets = builtin_presets();
    let lobby = presets.iter().find(|p| p.id == "lobby-2014").unwrap();

    // Broadband signal: 100 Hz sub + 1200 Hz voice mid + 9500 Hz air
    let total = FRAME_SIZE * 25;
    let input: Vec<f32> = (0..total)
        .map(|n| {
            let t = n as f32 / SAMPLE_RATE;
            0.30 * (2.0 * PI * 100.0 * t).sin()
                + 0.30 * (2.0 * PI * 1200.0 * t).sin()
                + 0.30 * (2.0 * PI * 9500.0 * t).sin()
        })
        .collect();

    let preamp = GlobalPreampParams {
        voice_changer_enabled: true,
        mic_muted: false,
        denoise_enabled: false,
        noise_gate_enabled: false,
        echo_cancel_enabled: false,
        noise_gate_threshold_db: -60.0,
        input_gain_db: 0.0,
    };

    let mut pipe = VoicePipeline::new();
    let mut out = Vec::with_capacity(total);
    let mut frame = [0.0f32; FRAME_SIZE];
    for chunk in input.chunks_exact(FRAME_SIZE) {
        frame.copy_from_slice(chunk);
        pipe.process_frame(&mut frame, &preamp, &lobby.params);
        out.extend_from_slice(&frame);
    }

    let sub_e = band_energy(&out[2048..], 70.0, 150.0);
    let mid_e = band_energy(&out[2048..], 900.0, 2200.0);
    let high_e = band_energy(&out[2048..], 7500.0, 12000.0);

    assert!(
        mid_e > sub_e * 8.0,
        "2014 Lobby Mic should strongly cut sub-bass (mid={mid_e}, sub={sub_e})"
    );
    assert!(
        mid_e > high_e * 8.0,
        "2014 Lobby Mic should roll off high frequencies like an Xbox 360 headset (mid={mid_e}, high={high_e})"
    );
}

#[test]
fn noise_cancellation_and_gate_suppress_stationary_background_noise() {
    let mut pipe = VoicePipeline::new();
    let clean_params = DspParams::default();
    let preamp = GlobalPreampParams {
        voice_changer_enabled: false,
        mic_muted: false,
        denoise_enabled: true,
        noise_gate_enabled: true,
        echo_cancel_enabled: false,
        noise_gate_threshold_db: -38.0,
        input_gain_db: 0.0,
    };

    // Low-level fan/room hiss (~ -44 dBFS)
    let mut rng = 0x1234_5678u32;
    let mut next_noise = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        ((rng as f32 / u32::MAX as f32) * 2.0 - 1.0) * 0.006
    };

    let mut frame = [0.0f32; FRAME_SIZE];
    let mut last_in_rms = 0.0f32;
    let mut last_out_rms = 0.0f32;
    for _ in 0..45 {
        for s in frame.iter_mut() {
            *s = next_noise();
        }
        let m = pipe.process_frame(&mut frame, &preamp, &clean_params);
        last_in_rms = m.input_rms;
        last_out_rms = m.output_rms;
    }

    assert!(
        last_out_rms < last_in_rms * 0.15,
        "Expected strong noise suppression (in_rms={last_in_rms}, out_rms={last_out_rms})"
    );
}

#[test]
fn config_roundtrip_and_custom_preset_lifecycle() {
    let dir = tempfile::tempdir().unwrap();
    let cfg_path = dir.path().join("config.json");

    let mut cfg = AppConfig::default();
    let mut custom_params = DspParams::default();
    custom_params.pitch_semitones = 3.5;
    custom_params.drive_db = 14.0;

    let saved = cfg.save_as_custom_preset("My Squad Voice", custom_params.clone());
    assert!(saved.is_custom);
    assert_eq!(cfg.active_preset_id, saved.id);
    cfg.toggle_favorite(&saved.id);
    cfg.save_to(&cfg_path).unwrap();

    let reloaded = AppConfig::load_from(&cfg_path);
    assert_eq!(reloaded.active_preset_id, saved.id);
    assert!(reloaded.is_favorite(&saved.id));
    let loaded_params = reloaded.effective_params(&saved.id);
    assert!((loaded_params.pitch_semitones - 3.5).abs() < 1e-4);
    assert!((loaded_params.drive_db - 14.0).abs() < 1e-4);

    let mut cfg2 = reloaded;
    assert!(cfg2.delete_custom_preset(&saved.id));
    assert_eq!(cfg2.active_preset_id, "clean");
}

#[test]
fn offline_wav_render_smoke_test() {
    let dir = tempfile::tempdir().unwrap();
    let vocal = synth_vocal_signal(150.0, SAMPLE_RATE as usize / 2);
    let preamp = GlobalPreampParams {
        denoise_enabled: false,
        noise_gate_enabled: false,
        ..GlobalPreampParams::default()
    };

    for id in ["clean", "lobby-2014", "kid", "girl", "robot", "demon-cave"] {
        let preset = builtin_presets().into_iter().find(|p| p.id == id).unwrap();
        let mut pipe = VoicePipeline::new();
        let wav_path = dir.path().join(format!("{id}.wav"));

        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 48_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(&wav_path, spec).unwrap();
        let mut frame = [0.0f32; FRAME_SIZE];
        for chunk in vocal.chunks_exact(FRAME_SIZE) {
            frame.copy_from_slice(chunk);
            pipe.process_frame(&mut frame, &preamp, &preset.params);
            for &s in &frame {
                writer
                    .write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)
                    .unwrap();
            }
        }
        writer.finalize().unwrap();
        assert!(std::fs::metadata(&wav_path).unwrap().len() > 20_000);
    }
}

#[test]
fn mpm_pitch_tracker_tracks_vocal_fundamental_including_quiet_mic_and_rmvpe_preproc() {
    let sr = 16_000.0f32;
    let f0 = 130.0f32; // Typical male voice fundamental
    let n = 4800; // 300 ms at 16 kHz

    // Test at quiet -46 dBFS mic level (simulating -11.9 dB Mic Input Gain!)
    let quiet_audio: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32 / sr;
            0.008 * (2.0 * PI * f0 * t).sin() + 0.004 * (2.0 * PI * 2.0 * f0 * t).sin()
        })
        .collect();

    let (pitch, pitchf) = voicecover::ai::pitch::extract_rvc_f0(&quiet_audio, 25, 12.0);
    assert_eq!(pitch.len(), 25);
    assert_eq!(pitchf.len(), 25);

    // Middle frames should track ~260 Hz (+12 semitones above 130 Hz) even at quiet mic gain
    let mid_f0 = pitchf[12];
    assert!(
        (mid_f0 - 260.0).abs() < 8.0,
        "Expected ~260 Hz (+12 st) on quiet mic, got {mid_f0:.2} Hz"
    );
    assert!(pitch[12] >= 1 && pitch[12] <= 255);

    // Verify RMVPE mel-spectrogram dimensions (padded to multiple of 32) & salience decoder
    let mut preproc = voicecover::ai::pitch::RmvpePreproc::new();
    let (orig_t, pad_t, mel) = preproc.compute_log_mel(&quiet_audio);
    assert!(orig_t >= 30);
    assert_eq!(pad_t % 32, 0);
    assert_eq!(mel.len(), 128 * pad_t);
    assert!(mel.iter().all(|v| v.is_finite()));

    // Synthetic peak at bin 120 -> 1997.3794 + 2400 = 4397.3794 cents -> ~126.9 Hz
    let mut fake_salience = vec![0.0f32; 360 * 3];
    fake_salience[120] = 0.95;
    fake_salience[360 + 120] = 0.95;
    let decoded = voicecover::ai::pitch::decode_rmvpe_salience(&fake_salience, 3, 0.03);
    assert_eq!(decoded.len(), 3);
    assert!((decoded[0] - 126.9).abs() < 1.5, "got {}", decoded[0]);
    assert_eq!(decoded[2], 0.0, "below-threshold frame should be unvoiced");
}

#[test]
fn ai_bridge_never_leaks_raw_voice_on_underrun_when_active() {
    use std::sync::Arc;
    use voicecover::ai::worker::{AiSharedState, AiWorkerHandle};
    use voicecover::ai::{AiRuntimeStatus, AiVoiceParams};

    let shared = Arc::new(AiSharedState::new(AiVoiceParams {
        dry_wet: 1.0,
        ..AiVoiceParams::default()
    }));
    // Mark AI voice active without feeding any output into from_ai (simulates startup / underrun)
    shared
        .active_model_id
        .store(Arc::new(Some("ai-natural-girl".into())));
    shared.status.store(Arc::new(AiRuntimeStatus::Active {
        model_id: "ai-natural-girl".into(),
        provider: "NVIDIA CUDA".into(),
        pitch_method: "RMVPE".into(),
        model_sr: 40_000,
        has_index: false,
        last_infer_ms: 12,
        budget_ms: 90,
        underruns: 0,
    }));

    let (mut worker, mut bridge) = AiWorkerHandle::spawn(shared.clone());
    // Immediately stop worker so from_ai stays empty and deterministically tests underrun guard
    worker.shutdown();

    let mut frame = [0.6f32; FRAME_SIZE]; // loud raw male voice
    let handled = bridge.process_frame(&mut frame);
    assert!(handled, "AI bridge should suppress raw voice on underrun");
    let peak = frame.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    assert!(
        peak < 1e-4,
        "Raw original voice leaked through during AI underrun! peak={peak}"
    );
}

#[test]
fn sola_crossfader_and_resamplers_maintain_continuity_and_bounds() {
    let mut sola = voicecover::ai::rvc::SolaCrossfader::new(48_000);
    let chunk: Vec<f32> = (0..5400)
        .map(|i| 0.5 * (2.0 * PI * 220.0 * i as f32 / 48_000.0).sin())
        .collect();
    let out1 = sola.process(&chunk, 4320);
    let out2 = sola.process(&chunk, 4320);
    assert_eq!(out1.len(), 4320);
    assert_eq!(out2.len(), 4320);
    assert!(out2.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

    let down = voicecover::ai::rvc::downsample_48k_to_16k(&chunk);
    assert_eq!(down.len(), chunk.len() / 3);
    let up = voicecover::ai::rvc::resample_sinc(&down, 16_000, 48_000);
    assert!((up.len() as isize - chunk.len() as isize).abs() <= 4);
}

#[test]
fn anti_alias_downsampler_strongly_rejects_above_nyquist_and_preserves_speech() {
    let n = 4800usize; // 100 ms @ 48 kHz
    // Passband 1.5 kHz vocal tone must pass cleanly
    let pass_in: Vec<f32> = (0..n)
        .map(|i| 0.5 * (2.0 * PI * 1_500.0 * i as f32 / 48_000.0).sin())
        .collect();
    let pass_out = voicecover::ai::rvc::downsample_48k_to_16k(&pass_in);
    let pass_rms = (pass_out[30..pass_out.len() - 30]
        .iter()
        .map(|s| s * s)
        .sum::<f32>()
        / (pass_out.len() - 60) as f32)
        .sqrt();
    assert!(
        (pass_rms - 0.5 / 2.0_f32.sqrt()).abs() < 0.03,
        "Passband 1.5 kHz attenuated unexpectedly: rms={pass_rms}"
    );

    // Stopband 11 kHz tone (above 8 kHz Nyquist!) must be rejected by > 55 dB
    let stop_in: Vec<f32> = (0..n)
        .map(|i| 0.5 * (2.0 * PI * 11_000.0 * i as f32 / 48_000.0).sin())
        .collect();
    let stop_out = voicecover::ai::rvc::downsample_48k_to_16k(&stop_in);
    let stop_rms = (stop_out[30..stop_out.len() - 30]
        .iter()
        .map(|s| s * s)
        .sum::<f32>()
        / (stop_out.len() - 60) as f32)
        .sqrt();
    let rejection_db = 20.0 * (pass_rms / stop_rms.max(1e-9)).log10();
    assert!(
        rejection_db > 55.0,
        "48k->16k anti-alias rejection too weak ({rejection_db:.1} dB at 11 kHz)"
    );
}

#[test]
fn rms_envelope_match_silences_pause_babble_and_preserves_speech_dynamics() {
    // Source: 100 ms loud speech (0.25 amp) followed by 100 ms quiet room floor (0.0005 amp)
    let half = 4800usize;
    let mut src = vec![0.0f32; half * 2];
    for i in 0..half {
        src[i] = 0.25 * (2.0 * PI * 180.0 * i as f32 / 48_000.0).sin();
    }
    for i in half..(half * 2) {
        src[i] = 0.0004 * (2.0 * PI * 300.0 * i as f32 / 48_000.0).sin();
    }

    // Simulated noisy RVC output that emits full-volume phantom babble even during the pause!
    let mut rvc_out: Vec<f32> = (0..(half * 2))
        .map(|i| 0.30 * (2.0 * PI * 320.0 * i as f32 / 48_000.0).sin())
        .collect();

    voicecover::ai::worker::apply_rms_envelope_match(&src, &mut rvc_out, 0.25);

    let speech_rms = (rvc_out[600..half - 600].iter().map(|s| s * s).sum::<f32>()
        / (half - 1200) as f32)
        .sqrt();
    let pause_rms = (rvc_out[half + 600..(half * 2) - 600]
        .iter()
        .map(|s| s * s)
        .sum::<f32>()
        / (half - 1200) as f32)
        .sqrt();

    assert!(
        speech_rms > 0.12,
        "Speech region should stay full volume (rms={speech_rms})"
    );
    assert!(
        pause_rms < 0.001,
        "Pause babble was not suppressed! pause_rms={pause_rms}"
    );
}

#[test]
fn vcindex_knn_retrieval_blends_voiced_and_protects_unvoiced_consonants() {
    let dir = tempfile::tempdir().unwrap();
    let idx_path = dir.path().join("test.vcindex");

    let dim = 16usize;
    // Cluster 0 centered near +1.0, Cluster 1 centered near -1.0
    let mut centroids = vec![0.0f32; 2 * dim];
    for i in 0..dim {
        centroids[i] = 1.0;
        centroids[dim + i] = -1.0;
    }
    let cl0: Vec<f32> = (0..10).flat_map(|_| vec![1.0f32; dim]).collect();
    let cl1: Vec<f32> = (0..10).flat_map(|_| vec![-1.0f32; dim]).collect();

    voicecover::ai::index::RvcFeatureIndex::save_from_clusters(
        &idx_path,
        dim,
        &centroids,
        &[cl0, cl1],
    )
    .unwrap();

    let loaded = voicecover::ai::index::RvcFeatureIndex::load(&idx_path).unwrap();
    assert_eq!(loaded.dim(), dim);
    assert_eq!(loaded.total_vecs(), 20);

    // Frame 0 (voiced): near +0.6 -> should pull toward +1.0 at index_rate=0.5 -> ~0.8
    // Frame 1 (unvoiced consonant): near -0.4 with protect=1.0 -> MUST stay -0.4 untouched!
    let mut feats = vec![0.6f32; dim];
    feats.extend(vec![-0.4f32; dim]);
    loaded.blend_features(&mut feats, 2, &[true, false], 0.5, 1.0);

    assert!(
        (feats[0] - 0.8).abs() < 0.02,
        "Voiced frame should blend toward nearest cluster (+0.8), got {}",
        feats[0]
    );
    assert!(
        (feats[dim] - (-0.4)).abs() < 1e-4,
        "Unvoiced consonant should be 100% protected when protect=1.0, got {}",
        feats[dim]
    );
}

#[test]
fn auto_pitch_calibration_computes_accurate_median_and_female_transpose() {
    // 130 Hz male speaker with a couple unvoiced zeros and one octave glitch
    let mut frames = vec![130.0f32; 24];
    frames.extend([0.0, 0.0, 0.0, 420.0, 128.0, 132.0]);
    let med = voicecover::ai::pitch::median_voiced_f0(&frames).unwrap();
    assert!((med - 130.0).abs() < 2.0, "got median {med}");
    let rec = voicecover::ai::pitch::recommended_female_transpose(med);
    // 12 * log2(192 / 130) = +6.75 st -> rounds to +7.0 st
    assert!((rec - 7.0).abs() < 0.51, "expected ~+7.0 st, got {rec}");

    // Verify F0 soft-knee ceiling tames squeaky >250 Hz peaks while leaving normal speech untouched
    let (_, pitchf) = voicecover::ai::pitch::f0_hz_to_rvc_tensors(&[130.0, 260.0], 2, 7.0);
    assert!((pitchf[0] - 194.8).abs() < 4.0, "normal speech shifted accurately: {}", pitchf[0]);
    assert!(pitchf[1] < 306.0 && pitchf[1] > 260.0, "high spike smoothly tamed: {}", pitchf[1]);
}

#[test]
fn aec_cancels_delayed_speaker_echo_and_preserves_near_speech() {
    let mut aec = voicecover::dsp::aec::AcousticEchoCanceller::new();
    let total = FRAME_SIZE * 100; // 1.0 s
    let delay = 960usize; // 20 ms acoustic speaker-to-mic delay

    // Simulated Discord friend speaking through speakers (pseudo-random speech-band signal)
    let mut rng = 0xCAFE_BABEu32;
    let far_sig: Vec<f32> = (0..total)
        .map(|i| {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let n = (rng as f32 / u32::MAX as f32) * 2.0 - 1.0;
            let t = i as f32 / SAMPLE_RATE;
            0.22 * (2.0 * PI * 185.0 * t).sin() + 0.14 * n
        })
        .collect();

    // Mic hears attenuated & delayed speaker echo (0.35x)
    let mut near_echo_rms_in = 0.0f32;
    let mut near_echo_rms_out = 0.0f32;
    let mut far_frame = [0.0f32; FRAME_SIZE];
    let mut near_frame = [0.0f32; FRAME_SIZE];

    for f in 0..80 {
        let start = f * FRAME_SIZE;
        far_frame.copy_from_slice(&far_sig[start..start + FRAME_SIZE]);
        for i in 0..FRAME_SIZE {
            let idx = start + i;
            near_frame[i] = if idx >= delay {
                0.35 * far_sig[idx - delay]
            } else {
                0.0
            };
        }
        let in_e: f32 = near_frame.iter().map(|s| s * s).sum();
        aec.process_frame(&mut near_frame, &far_frame);
        let out_e: f32 = near_frame.iter().map(|s| s * s).sum();
        if f >= 40 {
            near_echo_rms_in += in_e;
            near_echo_rms_out += out_e;
        }
    }
    let atten_db = 10.0 * (near_echo_rms_in / near_echo_rms_out.max(1e-12)).log10();
    assert!(
        atten_db > 18.0,
        "AEC should suppress delayed speaker echo by >18 dB, got {atten_db:.1} dB"
    );

    // When speakers go silent, near-end speech passes cleanly untouched
    let silent = [0.0f32; FRAME_SIZE];
    for _ in 0..30 {
        let mut s = [0.0f32; FRAME_SIZE];
        aec.process_frame(&mut s, &silent);
    }
    let mut speech = [0.0f32; FRAME_SIZE];
    for i in 0..FRAME_SIZE {
        speech[i] = 0.30 * (2.0 * PI * 160.0 * i as f32 / SAMPLE_RATE).sin();
    }
    let before_rms = (speech.iter().map(|s| s * s).sum::<f32>() / FRAME_SIZE as f32).sqrt();
    aec.process_frame(&mut speech, &silent);
    let after_rms = (speech.iter().map(|s| s * s).sum::<f32>() / FRAME_SIZE as f32).sqrt();
    assert!(
        (after_rms - before_rms).abs() < 0.01,
        "Near speech should pass untouched when speakers are silent ({before_rms} vs {after_rms})"
    );
}

#[test]
fn legacy_ai_voice_params_json_deserializes_with_safe_defaults() {
    let legacy_json = r#"{"pitch_transpose":12.0,"latency_mode":"Balanced","consonant_clarity":0.0,"dry_wet":1.0,"use_rmvpe":false}"#;
    let parsed: voicecover::ai::AiVoiceParams = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(parsed.pitch_transpose, 12.0);
    assert!((parsed.rms_mix_rate - 0.25).abs() < 1e-4);
    assert!((parsed.consonant_protect - 0.50).abs() < 1e-4);
    assert!((parsed.index_rate - 0.35).abs() < 1e-4);
    assert!((parsed.formant_shift - 0.0).abs() < 1e-4);
}

#[test]
#[ignore]
fn live_rvc_onnx_inference_smoke_test() {
    let model_path = voicecover::ai::catalog::resolve_model_path("ai-natural-girl").unwrap();
    let mut engine = voicecover::ai::rvc::RvcEngine::load(&model_path, 40_000)
        .expect("Failed to load RVC engine");
    // 540 ms (450ms context + 90ms block) of 140 Hz synthetic vocal audio at 16 kHz
    let n = 8640;
    let audio_16k: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            0.35 * (2.0 * PI * 140.0 * t).sin() + 0.15 * (2.0 * PI * 280.0 * t).sin()
        })
        .collect();

    // Warmup + 5 steady-state iterations for MPM
    let _ = engine
        .infer_16k(&audio_16k, 12.0, false)
        .expect("RVC MPM warmup failed");
    let mut mpm_times = Vec::new();
    let mut out_mpm = Vec::new();
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        out_mpm = engine
            .infer_16k(&audio_16k, 12.0, false)
            .expect("RVC MPM inference failed");
        mpm_times.push(t0.elapsed().as_millis());
    }
    let peak_mpm = out_mpm.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    println!(
        "RVC [{}] MPM (540ms audio): len={} peak={:.4} steady_ms={:?}",
        engine.provider_name,
        out_mpm.len(),
        peak_mpm,
        mpm_times
    );
    assert!(out_mpm.len() > 4000, "Output too short: {}", out_mpm.len());
    assert!(peak_mpm > 0.01, "Output was silent (peak={peak_mpm})");

    // Also verify RMVPE neural pitch end-to-end if rmvpe_q8.onnx is installed
    if voicecover::ai::catalog::is_rmvpe_installed() {
        engine.sync_rmvpe(true);
        let f0 = engine
            .extract_rmvpe_f0(&audio_16k)
            .expect("RMVPE F0 extraction returned None");
        let mid_f0 = f0[f0.len() / 2];
        println!("RMVPE tracked mid F0 = {mid_f0:.2} Hz (expected ~140 Hz)");
        assert!(
            (mid_f0 - 140.0).abs() < 12.0,
            "RMVPE F0 inaccurate: got {mid_f0:.2} Hz"
        );

        let _ = engine
            .infer_16k(&audio_16k, 12.0, true)
            .expect("RVC RMVPE warmup failed");
        let mut rmvpe_times = Vec::new();
        let mut out_rmvpe = Vec::new();
        for _ in 0..5 {
            let t1 = std::time::Instant::now();
            out_rmvpe = engine
                .infer_16k(&audio_16k, 12.0, true)
                .expect("RVC RMVPE inference failed");
            rmvpe_times.push(t1.elapsed().as_millis());
        }
        let peak_rmvpe = out_rmvpe.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        println!(
            "RVC [{}] RMVPE (540ms audio): len={} peak={:.4} steady_ms={:?}",
            engine.provider_name,
            out_rmvpe.len(),
            peak_rmvpe,
            rmvpe_times
        );
        assert!(peak_rmvpe > 0.01, "RMVPE RVC output silent");
    }
}
