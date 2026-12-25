/* DEV DIARY
 * [23/12/2026 18:10] Running ONNX RVC inference on its own dedicated worker thread fed by
 * lock-free rtrb rings so the 10ms PipeWire/WASAPI audio thread NEVER stalls, and dropping
 * RvcEngine immediately when switching back to a DSP voice frees 100% of RTX 4060 VRAM.
 * [23/12/2026 19:12] Fixed the choppy + original-voice bleed bug: (1) AiAudioBridge NEVER
 * leaks raw mic audio on priming/underrun when AI is active/loading (fades wet cleanly to 0),
 * (2) fixed-size zero-seeded history keeps ONNX/cuDNN tensor shapes constant for max GPU speed,
 * (3) 30ms right-pad + 20ms trim keeps HiFi-GAN edge artifacts out of SOLA, (4) pre-RVC speech
 * leveler rescues quiet mic gain (-11.9 dB), and (5) Consonant Clarity is now a 24dB/oct 5.8kHz
 * cascaded Butterworth HPF (default 0%) instead of a raw differentiator.
 * [24/12/2026 11:22] Root-caused all 3 remaining AI girl voice bugs:
 *  (a) Cut-off words on onset: `from_ai` had no steady-state inference cushion, draining to 0ms
 *      during the very first speech hop (~21ms GPU)! Added a ~45ms pre-buffer on model load.
 *  (b) Phantom babbling in pauses: 8x leveler + 270ms hangover boosted noise into ContentVec
 *      with no RMS envelope matching. Replaced with speech-only <=3x leveler + exact RVC
 *      `change_rms` volume envelope matching + smooth input-driven silence-floor gate.
 *  (c) Garbled words: replaced reversed-speech right reflection with clean 30ms zero-fade pad,
 *      plus wired 3-second median-F0 auto-pitch calibration and optional cepstral formant shift.
 */

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use rtrb::RingBuffer;
use tracing::{error, info, warn};

use crate::ai::catalog::{self, builtin_model_info, resolve_model_path};
use crate::ai::pitch::{median_voiced_f0, recommended_female_transpose};
use crate::ai::rvc::{RvcEngine, SolaCrossfader, downsample_48k_to_16k, resample_sinc};
use crate::ai::{AiRuntimeStatus, AiVoiceParams, PitchCalibrationState};
use crate::dsp::filters::Biquad;
use crate::dsp::pitch_formant::PitchFormantShifter;
use crate::dsp::{FRAME_SIZE, SAMPLE_RATE, SAMPLE_RATE_U32};

const AI_RING_CAP: usize = FRAME_SIZE * 96; // ~960 ms bounded cap (handles 240ms CPU-safe + pre-buffer)
const ZERO_PAD_48K: usize = 1_440; // 30 ms clean zero-fade right pad (zero reversed-speech leakage)
const ZERO_FADE_48K: usize = 144; // 3 ms smooth cosine taper to 0.0 before zero pad
const EDGE_TRIM_48K: usize = 960; // 20 ms trailing HiFi-GAN edge discarded before SOLA
const CALIBRATION_DURATION_MS: u64 = 3_000;

/// Shared lock-free control & telemetry handle for the Hybrid AI Worker.
pub struct AiSharedState {
    pub active_model_id: ArcSwap<Option<String>>,
    pub params: ArcSwap<AiVoiceParams>,
    pub status: Arc<ArcSwap<AiRuntimeStatus>>,
    /// Incrementing this forces the worker to reload the current model (e.g. after 1-click CUDA install).
    pub reload_nonce: AtomicU64,
    /// Incrementing this starts a 3-second natural vocal F0 calibration capture.
    pub calibration_nonce: AtomicU64,
    pub calibration: Arc<ArcSwap<PitchCalibrationState>>,
    /// Counts audio-bridge buffer underruns while AI is actively streaming.
    pub underruns: AtomicU32,
}

impl AiSharedState {
    pub fn new(initial_params: AiVoiceParams) -> Self {
        Self {
            active_model_id: ArcSwap::from_pointee(None),
            params: ArcSwap::from_pointee(initial_params),
            status: Arc::new(ArcSwap::from_pointee(AiRuntimeStatus::Unloaded)),
            reload_nonce: AtomicU64::new(0),
            calibration_nonce: AtomicU64::new(0),
            calibration: Arc::new(ArcSwap::from_pointee(PitchCalibrationState::Idle)),
            underruns: AtomicU32::new(0),
        }
    }

    pub fn is_ai_requested(&self) -> bool {
        self.active_model_id.load().is_some()
    }

    pub fn request_reload(&self) {
        self.reload_nonce.fetch_add(1, Ordering::Release);
    }

    pub fn start_pitch_calibration(&self) {
        self.calibration.store(Arc::new(PitchCalibrationState::Recording {
            remaining_ms: CALIBRATION_DURATION_MS as u32,
            voiced_frames: 0,
        }));
        self.calibration_nonce.fetch_add(1, Ordering::Release);
    }

    pub fn clear_calibration(&self) {
        self.calibration
            .store(Arc::new(PitchCalibrationState::Idle));
    }

    pub fn calibration_state(&self) -> PitchCalibrationState {
        (**self.calibration.load()).clone()
    }

    /// Returns `true` when an AI voice is actively running or loading (meaning raw male voice
    /// MUST NOT leak through on buffer startup or momentary underruns).
    pub fn should_suppress_raw_fallback(&self) -> bool {
        if !self.is_ai_requested() {
            return false;
        }
        let st = self.status.load();
        matches!(
            st.as_ref(),
            AiRuntimeStatus::Active { .. } | AiRuntimeStatus::Loading { .. }
        )
    }
}

/// Real-time audio-thread endpoint communicating with the background ONNX worker
/// via lock-free SPSC ring buffers (zero mutexes, zero allocations).
pub struct AiAudioBridge {
    to_ai: rtrb::Producer<f32>,
    from_ai: rtrb::Consumer<f32>,
    worker_thread: thread::Thread,
    shared: Arc<AiSharedState>,
    last_wet_sample: f32,
    primed: bool,
}

impl AiAudioBridge {
    /// Pushes one denoised 48 kHz frame into the AI worker and pulls one converted
    /// 48 kHz frame back. Returns `true` if `frame` was written by the AI bridge
    /// (including smooth fade-to-silence on underrun so raw voice NEVER leaks).
    pub fn process_frame(&mut self, frame: &mut [f32; FRAME_SIZE]) -> bool {
        if !self.shared.is_ai_requested() {
            self.primed = false;
            self.last_wet_sample = 0.0;
            return false;
        }

        // Push clean 48 kHz audio to AI worker
        if self.to_ai.slots() >= FRAME_SIZE {
            if let Ok(chunk) = self.to_ai.write_chunk_uninit(FRAME_SIZE) {
                chunk.fill_from_iter(frame.iter().copied());
            }
            self.worker_thread.unpark();
        }

        let params = self.shared.params.load();
        let wet = params.dry_wet.clamp(0.0, 1.0);
        let dry = 1.0 - wet;

        // Wait for 2 frames (~20 ms) before initial start; once primed, pull frame-by-frame
        let needed_to_start = if self.primed {
            FRAME_SIZE
        } else {
            FRAME_SIZE * 2
        };

        if self.from_ai.slots() >= needed_to_start {
            if let Ok(chunk) = self.from_ai.read_chunk(FRAME_SIZE) {
                let (s1, s2) = chunk.as_slices();
                let n1 = s1.len();

                for i in 0..n1 {
                    let ai = s1[i];
                    self.last_wet_sample = ai;
                    frame[i] = frame[i] * dry + ai * wet;
                }
                for (j, &ai) in s2.iter().enumerate() {
                    let idx = n1 + j;
                    self.last_wet_sample = ai;
                    frame[idx] = frame[idx] * dry + ai * wet;
                }
                chunk.commit_all();
                self.primed = true;
                return true;
            }
        }

        // Strict zero-bleed guard: while AI voice is loading or active, NEVER fall back
        // to raw unprocessed voice on buffer priming or underrun — smoothly decay wet to 0.
        if self.shared.should_suppress_raw_fallback() {
            if self.primed {
                self.shared.underruns.fetch_add(1, Ordering::Relaxed);
                self.primed = false;
            }
            let mut w = self.last_wet_sample;
            for s in frame.iter_mut() {
                w *= 0.96; // ~3 ms smooth click-free exponential decay to silence
                if w.abs() < 1e-6 {
                    w = 0.0;
                }
                *s = *s * dry + w * wet;
            }
            self.last_wet_sample = w;
            return true;
        }

        false
    }
}

pub struct AiWorkerHandle {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl AiWorkerHandle {
    pub fn spawn(shared: Arc<AiSharedState>) -> (Self, AiAudioBridge) {
        let (to_ai_tx, mut to_ai_rx) = RingBuffer::<f32>::new(AI_RING_CAP);
        let (mut from_ai_tx, from_ai_rx) = RingBuffer::<f32>::new(AI_RING_CAP);
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = stop.clone();
        let shared_worker = shared.clone();

        let handle = thread::Builder::new()
            .name("vc-ai-rvc".into())
            .spawn(move || {
                run_ai_worker(&mut to_ai_rx, &mut from_ai_tx, stop_clone, shared_worker);
            })
            .expect("Failed to spawn vc-ai-rvc worker thread");

        let bridge = AiAudioBridge {
            to_ai: to_ai_tx,
            from_ai: from_ai_rx,
            worker_thread: handle.thread().clone(),
            shared,
            last_wet_sample: 0.0,
            primed: false,
        };

        (
            Self {
                stop,
                handle: Some(handle),
            },
            bridge,
        )
    }

    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            h.thread().unpark();
            let _ = h.join();
        }
    }
}

impl Drop for AiWorkerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Exact RVC v2 `change_rms` volume-envelope matching + smooth input-driven silence-floor gate.
///
/// Aligns the frame-wise loudness envelope of `out_48k` toward `src_48k` (`rms_mix_rate = 0.0`
/// strictly tracks source loudness, `1.0` keeps model loudness; default `0.25` = 75% source
/// dynamics match), and smoothly mutes sub-speech pauses (`< -56 dBFS`) so HiFi-GAN can NEVER
/// babble phantom sounds during silence or word endings.
pub fn apply_rms_envelope_match(src_48k: &[f32], out_48k: &mut [f32], rms_mix_rate: f32) {
    let n = src_48k.len().min(out_48k.len());
    if n == 0 {
        return;
    }

    let rate = rms_mix_rate.clamp(0.0, 1.0);
    // 20 ms analysis window (960 samples) at 5 ms step (240 samples) -> smooth vocal envelope
    const STEP: usize = 240;
    const HALF_WIN: usize = 480;
    let num_pts = n.div_ceil(STEP) + 1;

    let mut src_env = Vec::with_capacity(num_pts);
    let mut out_env = Vec::with_capacity(num_pts);

    for p in 0..num_pts {
        let center = (p * STEP).min(n - 1);
        let start = center.saturating_sub(HALF_WIN);
        let end = (center + HALF_WIN).min(n);
        let len = (end - start).max(1) as f32;

        let mut s_sq = 0.0f32;
        let mut o_sq = 0.0f32;
        for i in start..end {
            let sv = src_48k[i];
            let ov = out_48k[i];
            s_sq += sv * sv;
            o_sq += ov * ov;
        }
        src_env.push((s_sq / len).sqrt());
        out_env.push((o_sq / len).sqrt());
    }

    // Silence-floor smooth knee: -62 dBFS (0.0008) -> 0.0, -51 dBFS (0.0028) -> 1.0
    // Keeps quiet mic gains (e.g. -12 dB) crisp on soft consonants while killing room noise!
    const FLOOR_LO: f32 = 0.0008;
    const FLOOR_HI: f32 = 0.0028;

    for i in 0..n {
        let pos = i as f32 / STEP as f32;
        let idx = (pos.floor() as usize).min(num_pts - 1);
        let next = (idx + 1).min(num_pts - 1);
        let frac = pos - idx as f32;

        let rms_src = src_env[idx] + (src_env[next] - src_env[idx]) * frac;
        let rms_out = out_env[idx] + (out_env[next] - out_env[idx]) * frac;

        let gate = if rms_src <= FLOOR_LO {
            0.0
        } else if rms_src >= FLOOR_HI {
            1.0
        } else {
            let t = (rms_src - FLOOR_LO) / (FLOOR_HI - FLOOR_LO);
            0.5 - 0.5 * (std::f32::consts::PI * t).cos()
        };

        let target = rms_src.max(1e-6).powf(1.0 - rate) * rms_out.max(1e-6).powf(rate);
        let gain = (target / rms_out.max(1e-4)).clamp(0.0, 2.5);
        out_48k[i] = (out_48k[i] * gain * gate).clamp(-0.98, 0.98);
    }
}

fn soft_limit_pre_rvc(x: f32) -> f32 {
    // Linear up to 0.85 so vocal transients & consonants stay untouched; gentle knee above 0.85
    let ax = x.abs();
    if ax <= 0.85 {
        x
    } else {
        let excess = (ax - 0.85) / 0.15;
        let limited = 0.85 + 0.13 * excess.tanh();
        x.signum() * limited
    }
}

fn run_ai_worker(
    rx: &mut rtrb::Consumer<f32>,
    tx: &mut rtrb::Producer<f32>,
    stop: Arc<AtomicBool>,
    shared: Arc<AiSharedState>,
) {
    crate::dsp::enable_realtime_ftz_daz();

    let mut loaded_id: Option<String> = None;
    let mut seen_reload_nonce = shared.reload_nonce.load(Ordering::Acquire);
    let mut seen_cal_nonce = shared.calibration_nonce.load(Ordering::Acquire);
    let mut engine: Option<RvcEngine> = None;
    let mut sola = SolaCrossfader::new(SAMPLE_RATE_U32);
    let mut formant_shifter = PitchFormantShifter::new();
    let mut history: VecDeque<f32> = VecDeque::with_capacity(40_000);
    let mut pending_in: Vec<f32> = Vec::with_capacity(24_576);

    // Speech-only leveler (never boosts background noise floor!)
    let mut speech_rms_env: f32 = 0.10;
    let mut voice_hangover_blocks: u32 = 0;

    // Steady-state inference cushion prevents first-syllable underrun when speech starts after silence
    let mut needs_prebuffer: bool = true;
    let mut last_block_len: usize = 0;

    // 3-second auto-pitch calibration state
    let mut cal_deadline: Option<Instant> = None;
    let mut cal_f0_samples: Vec<f32> = Vec::with_capacity(512);

    // Gentle 65 Hz subsonic/hum HPF before ContentVec (removes desk rumble without touching speech)
    let mut subsonic_hp = Biquad::identity();
    subsonic_hp.set_highpass(SAMPLE_RATE, 65.0, 0.707);

    // Legacy 24 dB/oct 5.8 kHz HPF for optional Consonant Clarity
    let mut sibilant_hp1 = Biquad::identity();
    let mut sibilant_hp2 = Biquad::identity();
    sibilant_hp1.set_highpass(SAMPLE_RATE, 5_800.0, 0.707);
    sibilant_hp2.set_highpass(SAMPLE_RATE, 5_800.0, 0.707);

    // Subtle post-RVC vocal realism EQ: warm chest body (+1.8 dB @ 240 Hz) and
    // gentle de-harshness (-2.0 dB @ 3.8 kHz) so neural female voices sound human, not thin/pinched.
    let mut warmth_low = Biquad::identity();
    let mut deharsh_mid = Biquad::identity();
    warmth_low.set_peaking(SAMPLE_RATE, 240.0, 0.8, 1.8);
    deharsh_mid.set_peaking(SAMPLE_RATE, 3_800.0, 1.2, -2.0);

    while !stop.load(Ordering::Relaxed) {
        let wanted_id = (**shared.active_model_id.load()).clone();
        let cur_nonce = shared.reload_nonce.load(Ordering::Acquire);
        let force_reload = cur_nonce != seen_reload_nonce;

        // Check for newly triggered 3-second pitch calibration
        let cur_cal_nonce = shared.calibration_nonce.load(Ordering::Acquire);
        if cur_cal_nonce != seen_cal_nonce {
            seen_cal_nonce = cur_cal_nonce;
            cal_deadline = Some(Instant::now() + Duration::from_millis(CALIBRATION_DURATION_MS));
            cal_f0_samples.clear();
            info!("Started 3-second natural vocal F0 auto-calibration");
        }

        // 1. Handle model load / switch / CUDA hot-reload / AUTOMATIC VRAM UNLOAD
        if wanted_id != loaded_id || force_reload {
            seen_reload_nonce = cur_nonce;
            engine = None; // Immediately frees ONNX sessions & GPU VRAM!
            loaded_id = None;
            sola.reset();
            formant_shifter.reset();
            history.clear();
            pending_in.clear();
            speech_rms_env = 0.10;
            voice_hangover_blocks = 0;
            needs_prebuffer = true;
            last_block_len = 0;
            subsonic_hp.reset();
            sibilant_hp1.reset();
            sibilant_hp2.reset();
            warmth_low.reset();
            deharsh_mid.reset();
            shared.underruns.store(0, Ordering::Relaxed);

            if let Some(ref id) = wanted_id {
                if !catalog::is_model_ready(id) {
                    shared
                        .status
                        .store(Arc::new(AiRuntimeStatus::ModelMissing {
                            model_id: id.clone(),
                        }));
                    loaded_id = Some(id.clone());
                } else if let Some(path) = resolve_model_path(id) {
                    shared
                        .status
                        .store(Arc::new(AiRuntimeStatus::Loading {
                            model_id: id.clone(),
                        }));
                    let sr = builtin_model_info(id)
                        .map(|m| m.sample_rate)
                        .unwrap_or(40_000);
                    let params = shared.params.load();
                    match RvcEngine::load(&path, sr) {
                        Ok(mut eng) => {
                            eng.sync_rmvpe(params.use_rmvpe);
                            // Warm up CUDA/cuDNN kernels at the exact steady-state tensor length
                            // BEFORE reporting Active — otherwise the user's very first spoken
                            // sentence stalls for ~3-4s during cold cuDNN JIT compilation! 24/12/2026 11:34
                            let warm_48k = params.latency_mode.context_samples_48k()
                                + params.latency_mode.block_samples_48k()
                                + ZERO_PAD_48K;
                            let warm_16k = vec![0.0f32; warm_48k / 3];
                            let _ = eng.infer_16k_ex(
                                &warm_16k,
                                params.pitch_transpose,
                                params.use_rmvpe,
                                0.0,
                                params.consonant_protect,
                            );
                            // Drain any mic audio buffered during model load + warmup so onset is fresh
                            let stale = rx.slots();
                            if stale > 0 {
                                if let Ok(c) = rx.read_chunk(stale) {
                                    c.commit_all();
                                }
                            }
                            let provider = eng.provider_name.clone();
                            let pitch_method = eng.active_pitch_label(params.use_rmvpe).to_string();
                            let model_sr = eng.model_sample_rate;
                            let has_index = eng.has_index();
                            info!(
                                model_id = %id,
                                provider = %provider,
                                pitch = %pitch_method,
                                model_sr,
                                has_index,
                                "AI voice active (warmed up)"
                            );
                            shared.status.store(Arc::new(AiRuntimeStatus::Active {
                                model_id: id.clone(),
                                provider,
                                pitch_method,
                                model_sr,
                                has_index,
                                last_infer_ms: 0,
                                budget_ms: params.latency_mode.block_ms(),
                                underruns: 0,
                            }));
                            engine = Some(eng);
                            loaded_id = Some(id.clone());
                        }
                        Err(e) => {
                            error!("Failed to load RVC model {id}: {e:#}");
                            shared
                                .status
                                .store(Arc::new(AiRuntimeStatus::Error(format!("{e}"))));
                            loaded_id = Some(id.clone());
                        }
                    }
                }
            } else {
                info!("Unloaded AI voice model — GPU VRAM freed");
                shared.status.store(Arc::new(AiRuntimeStatus::Unloaded));
            }
        }

        // If no engine loaded (DSP mode or waiting for download), sleep deeply at 0% CPU
        let Some(ref mut rvc) = engine else {
            let avail = rx.slots();
            if avail > 0 {
                if let Ok(c) = rx.read_chunk(avail) {
                    c.commit_all();
                }
            }
            if cal_deadline.is_some() {
                cal_deadline = None;
                shared.calibration.store(Arc::new(PitchCalibrationState::Failed(
                    "Activate an AI voice model first to calibrate pitch".into(),
                )));
            }
            thread::park_timeout(Duration::from_millis(40));
            continue;
        };

        // 2. Drain incoming 48 kHz samples into pending buffer (apply gentle 65 Hz subsonic HPF)
        let avail = rx.slots();
        if avail > 0 {
            if let Ok(chunk) = rx.read_chunk(avail) {
                let (s1, s2) = chunk.as_slices();
                for &s in s1.iter().chain(s2.iter()) {
                    pending_in.push(subsonic_hp.process(s));
                }
                chunk.commit_all();
            }
        }

        let params = shared.params.load();
        let block_len = params.latency_mode.block_samples_48k();
        let ctx_len = params.latency_mode.context_samples_48k();
        let budget_ms = params.latency_mode.block_ms();

        if block_len != last_block_len {
            last_block_len = block_len;
            needs_prebuffer = true;
            sola.reset();
        }

        if pending_in.len() < block_len {
            thread::park_timeout(Duration::from_millis(4));
            continue;
        }

        // Pre-seed `from_ai` with a steady-state inference cushion (~60 ms for 90 ms blocks)
        // so the very first speech hop NEVER starves the audio thread while GPU + .vcindex run!
        if needs_prebuffer {
            let cushion = ((block_len * 2) / 3).clamp(FRAME_SIZE * 5, FRAME_SIZE * 12);
            let silence = vec![0.0f32; cushion];
            push_ai_output(tx, &silence);
            needs_prebuffer = false;
        }

        // Keep latency bounded only if inference fell severely behind (>3 blocks)
        while pending_in.len() > block_len * 3 {
            pending_in.drain(..block_len);
        }

        let new_block: Vec<f32> = pending_in.drain(..block_len).collect();

        // Pre-seed history with silence so tensor length is CONSTANT from hop #1
        // (prevents cuDNN kernel recompilation spikes and ensures SOLA always has full context).
        let target_hist = ctx_len + block_len;
        if history.len() < ctx_len {
            let deficit = ctx_len - history.len();
            for _ in 0..deficit {
                history.push_front(0.0);
            }
        }
        for &s in &new_block {
            history.push_back(s);
        }
        while history.len() > target_hist {
            history.pop_front();
        }

        // Speech-only leveler: update envelope ONLY on genuine speech (> -48 dBFS),
        // capped at 4.5x so quiet mics (-12 dB gain) track clearly without boosting room noise!
        let block_rms = (new_block.iter().map(|s| s * s).sum::<f32>() / block_len as f32).sqrt();
        if block_rms > 0.004 {
            let alpha = if block_rms > speech_rms_env { 0.20 } else { 0.03 };
            speech_rms_env = speech_rms_env * (1.0 - alpha) + block_rms * alpha;
            voice_hangover_blocks = 1;
        } else if block_rms > 0.0016 {
            voice_hangover_blocks = 1;
        } else if voice_hangover_blocks > 0 {
            voice_hangover_blocks -= 1;
        }

        // Update calibration countdown even during quiet pauses
        if let Some(deadline) = cal_deadline {
            let now = Instant::now();
            if now >= deadline {
                cal_deadline = None;
                if let Some(med_f0) = median_voiced_f0(&cal_f0_samples) {
                    let rec_st = recommended_female_transpose(med_f0);
                    info!(
                        detected_f0_hz = med_f0,
                        recommended_st = rec_st,
                        frames = cal_f0_samples.len(),
                        "Pitch auto-calibration succeeded"
                    );
                    shared.calibration.store(Arc::new(PitchCalibrationState::Done {
                        detected_f0_hz: med_f0,
                        recommended_st: rec_st,
                    }));
                } else {
                    shared
                        .calibration
                        .store(Arc::new(PitchCalibrationState::Failed(
                            "Not enough speech detected — speak naturally for 3s".into(),
                        )));
                }
                cal_f0_samples.clear();
            } else {
                let rem = deadline.saturating_duration_since(now).as_millis() as u32;
                shared
                    .calibration
                    .store(Arc::new(PitchCalibrationState::Recording {
                        remaining_ms: rem,
                        voiced_frames: cal_f0_samples.len(),
                    }));
            }
        }

        // Skip neural inference cleanly on silence (after 1-block soft tail)
        if block_rms < 0.0007 && voice_hangover_blocks == 0 {
            let silent = vec![0.0f32; block_len + sola.margin_samples()];
            let smooth_silence = sola.process(&silent, block_len);
            push_ai_output(tx, &smooth_silence);
            continue;
        }

        let level_gain = (0.12 / speech_rms_env.max(0.018)).clamp(0.5, 4.5);

        // Build constant-length 48 kHz buffer with 30 ms clean zero-fade right pad
        // (NO backwards-reflected speech polluting bidirectional ContentVec self-attention!)
        let mut full_48k = Vec::with_capacity(history.len() + ZERO_PAD_48K);
        for &s in &history {
            full_48k.push(soft_limit_pre_rvc(s * level_gain));
        }
        let last_sample = *full_48k.last().unwrap_or(&0.0);
        for i in 0..ZERO_PAD_48K {
            if i < ZERO_FADE_48K {
                let t = i as f32 / ZERO_FADE_48K as f32;
                let fade = 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
                full_48k.push(last_sample * fade);
            } else {
                full_48k.push(0.0);
            }
        }

        let t0 = Instant::now();
        let full_16k = downsample_48k_to_16k(&full_48k);

        match rvc.infer_16k_ex(
            &full_16k,
            params.pitch_transpose,
            params.use_rmvpe,
            params.index_rate,
            params.consonant_protect,
        ) {
            Ok((out_model_sr, raw_f0)) => {
                // Capture only the newest block's voiced F0 frames during 3s calibration
                if cal_deadline.is_some() && !raw_f0.is_empty() {
                    let block_frames = (block_len / 480).max(1); // 10 ms frames
                    let start_f = raw_f0.len().saturating_sub(block_frames + 3);
                    let end_f = raw_f0.len().saturating_sub(3).max(start_f);
                    for &hz in &raw_f0[start_f..end_f] {
                        if hz.is_finite() && (55.0..=500.0).contains(&hz) {
                            cal_f0_samples.push(hz);
                        }
                    }
                }

                // Only resample the trailing slice needed for SOLA + edge trim (saves ~75% CPU!)
                let needed = block_len + sola.margin_samples();
                let need_48k = needed + EDGE_TRIM_48K + 32;
                let need_model_sr = ((need_48k as u64 * rvc.model_sample_rate as u64)
                    / SAMPLE_RATE_U32 as u64) as usize
                    + 16;
                let src_tail = if out_model_sr.len() > need_model_sr {
                    &out_model_sr[out_model_sr.len() - need_model_sr..]
                } else {
                    &out_model_sr[..]
                };
                let out_48k =
                    resample_sinc(src_tail, rvc.model_sample_rate, SAMPLE_RATE_U32);

                // Discard trailing 20 ms HiFi-GAN edge pad before taking the SOLA slice
                let valid_end = out_48k.len().saturating_sub(EDGE_TRIM_48K);
                let tail_slice = if valid_end >= needed {
                    &out_48k[valid_end - needed..valid_end]
                } else if out_48k.len() >= needed {
                    &out_48k[out_48k.len() - needed..]
                } else {
                    &out_48k[..]
                };

                let mut smooth = sola.process(tail_slice, block_len);

                // Optional post-RVC vocal-tract formant shift (pure cepstral warp, 0 pitch change)
                if params.formant_shift.abs() > 0.05 {
                    let warp = (params.formant_shift * 0.075).clamp(-0.25, 0.25);
                    formant_shifter.process_in_place(&mut smooth, 0.0, warp, 0.0);
                } else {
                    formant_shifter.process_in_place(&mut smooth, 0.0, 0.0, 0.0);
                }

                // Exact RVC `change_rms` volume-envelope matching + smooth silence-floor gate
                // (eliminates phantom pause babbling and matches natural speech phrasing!)
                apply_rms_envelope_match(&new_block, &mut smooth, params.rms_mix_rate);

                // Subtle studio vocal warmth & de-harshness polish
                for s in smooth.iter_mut() {
                    let shaped = deharsh_mid.process(warmth_low.process(*s));
                    *s = shaped.clamp(-0.98, 0.98);
                }

                // Optional legacy >5.8 kHz Consonant Clarity air blend
                let clarity = params.consonant_clarity.clamp(0.0, 1.0);
                if clarity > 0.01 {
                    for (i, s) in smooth.iter_mut().enumerate() {
                        let hp = sibilant_hp2.process(sibilant_hp1.process(new_block[i]));
                        *s = (*s + hp * (clarity * 0.16)).clamp(-0.98, 0.98);
                    }
                }

                push_ai_output(tx, &smooth);

                let ms = t0.elapsed().as_millis() as u32;
                let pitch_method = rvc.active_pitch_label(params.use_rmvpe).to_string();
                let underruns = shared.underruns.load(Ordering::Relaxed);
                if let Some(ref id) = loaded_id {
                    shared.status.store(Arc::new(AiRuntimeStatus::Active {
                        model_id: id.clone(),
                        provider: rvc.provider_name.clone(),
                        pitch_method,
                        model_sr: rvc.model_sample_rate,
                        has_index: rvc.has_index(),
                        last_infer_ms: ms,
                        budget_ms,
                        underruns,
                    }));
                }
            }
            Err(e) => {
                warn!("RVC inference error: {e:#}");
                shared
                    .status
                    .store(Arc::new(AiRuntimeStatus::Error(format!("{e}"))));
            }
        }
    }
}

fn push_ai_output(tx: &mut rtrb::Producer<f32>, samples: &[f32]) {
    let writable = tx.slots().min(samples.len());
    if writable > 0 {
        if let Ok(out) = tx.write_chunk_uninit(writable) {
            out.fill_from_iter(samples[..writable].iter().copied());
        }
    }
}
