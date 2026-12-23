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
 */

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use rtrb::RingBuffer;
use tracing::{error, info, warn};

use crate::ai::catalog::{self, builtin_model_info, resolve_model_path};
use crate::ai::rvc::{RvcEngine, SolaCrossfader, downsample_48k_to_16k, resample_linear};
use crate::ai::{AiRuntimeStatus, AiVoiceParams};
use crate::dsp::filters::Biquad;
use crate::dsp::{FRAME_SIZE, SAMPLE_RATE, SAMPLE_RATE_U32};

const AI_RING_CAP: usize = FRAME_SIZE * 80; // ~800 ms bounded cap (handles 240ms CPU-safe blocks cleanly)
const RIGHT_PAD_48K: usize = 1_440; // 30 ms right fade-pad to push HiFi-GAN edge ringing past trim point
const EDGE_TRIM_48K: usize = 960; // 20 ms trailing vocoder edge discarded before SOLA

/// Shared lock-free control & telemetry handle for the Hybrid AI Worker.
pub struct AiSharedState {
    pub active_model_id: ArcSwap<Option<String>>,
    pub params: ArcSwap<AiVoiceParams>,
    pub status: Arc<ArcSwap<AiRuntimeStatus>>,
    /// Incrementing this forces the worker to reload the current model (e.g. after 1-click CUDA install).
    pub reload_nonce: AtomicU64,
}

impl AiSharedState {
    pub fn new(initial_params: AiVoiceParams) -> Self {
        Self {
            active_model_id: ArcSwap::from_pointee(None),
            params: ArcSwap::from_pointee(initial_params),
            status: Arc::new(ArcSwap::from_pointee(AiRuntimeStatus::Unloaded)),
            reload_nonce: AtomicU64::new(0),
        }
    }

    pub fn is_ai_requested(&self) -> bool {
        self.active_model_id.load().is_some()
    }

    pub fn request_reload(&self) {
        self.reload_nonce.fetch_add(1, Ordering::Release);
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

        // Push clean denoised 48 kHz audio to AI worker
        if self.to_ai.slots() >= FRAME_SIZE {
            if let Ok(chunk) = self.to_ai.write_chunk_uninit(FRAME_SIZE) {
                chunk.fill_from_iter(frame.iter().copied());
            }
            self.worker_thread.unpark();
        }

        let params = self.shared.params.load();
        let wet = params.dry_wet.clamp(0.0, 1.0);
        let dry = 1.0 - wet;

        // Require 2 frames (~20 ms) before starting playback after an empty buffer to absorb OS jitter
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
            self.primed = false;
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

fn run_ai_worker(
    rx: &mut rtrb::Consumer<f32>,
    tx: &mut rtrb::Producer<f32>,
    stop: Arc<AtomicBool>,
    shared: Arc<AiSharedState>,
) {
    crate::dsp::enable_realtime_ftz_daz();

    let mut loaded_id: Option<String> = None;
    let mut seen_reload_nonce = shared.reload_nonce.load(Ordering::Acquire);
    let mut engine: Option<RvcEngine> = None;
    let mut sola = SolaCrossfader::new(SAMPLE_RATE_U32);
    let mut history: VecDeque<f32> = VecDeque::with_capacity(40_000);
    let mut pending_in: Vec<f32> = Vec::with_capacity(16_384);

    // Gentle pre-RVC speech leveler envelope (rescues quiet mic gain like -11.9 dB)
    let mut speech_rms_env: f32 = 0.10;
    let mut voice_hangover_blocks: u32 = 0;

    // 24 dB/oct (cascaded 2nd-order Butterworth) high-pass @ 5.8 kHz for optional Consonant Clarity
    let mut sibilant_hp1 = Biquad::identity();
    let mut sibilant_hp2 = Biquad::identity();
    sibilant_hp1.set_highpass(SAMPLE_RATE, 5_800.0, 0.707);
    sibilant_hp2.set_highpass(SAMPLE_RATE, 5_800.0, 0.707);

    while !stop.load(Ordering::Relaxed) {
        let wanted_id = (**shared.active_model_id.load()).clone();
        let cur_nonce = shared.reload_nonce.load(Ordering::Acquire);
        let force_reload = cur_nonce != seen_reload_nonce;

        // 1. Handle model load / switch / CUDA hot-reload / AUTOMATIC VRAM UNLOAD
        if wanted_id != loaded_id || force_reload {
            seen_reload_nonce = cur_nonce;
            engine = None; // Immediately frees ONNX sessions & GPU VRAM!
            loaded_id = None;
            sola.reset();
            history.clear();
            pending_in.clear();
            speech_rms_env = 0.10;
            voice_hangover_blocks = 0;
            sibilant_hp1.reset();
            sibilant_hp2.reset();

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
                            let provider = eng.provider_name.clone();
                            let pitch_method = eng.active_pitch_label(params.use_rmvpe).to_string();
                            info!(
                                model_id = %id,
                                provider = %provider,
                                pitch = %pitch_method,
                                "AI voice active"
                            );
                            shared.status.store(Arc::new(AiRuntimeStatus::Active {
                                model_id: id.clone(),
                                provider,
                                pitch_method,
                                last_infer_ms: 0,
                                budget_ms: params.latency_mode.block_ms(),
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
            thread::park_timeout(Duration::from_millis(40));
            continue;
        };

        // 2. Drain incoming 48 kHz samples into pending buffer
        let avail = rx.slots();
        if avail > 0 {
            if let Ok(chunk) = rx.read_chunk(avail) {
                let (s1, s2) = chunk.as_slices();
                pending_in.extend_from_slice(s1);
                pending_in.extend_from_slice(s2);
                chunk.commit_all();
            }
        }

        let params = shared.params.load();
        let block_len = params.latency_mode.block_samples_48k();
        let ctx_len = params.latency_mode.context_samples_48k();
        let budget_ms = params.latency_mode.block_ms();

        if pending_in.len() < block_len {
            thread::park_timeout(Duration::from_millis(5));
            continue;
        }

        // Keep latency bounded if inference ever fell behind
        while pending_in.len() > block_len * 2 {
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

        // Track speech envelope & 3-block hangover so word endings & soft breaths are never chopped
        let block_rms = (new_block.iter().map(|s| s * s).sum::<f32>() / block_len as f32).sqrt();
        if block_rms > 0.0012 {
            let alpha = if block_rms > speech_rms_env { 0.25 } else { 0.04 };
            speech_rms_env = speech_rms_env * (1.0 - alpha) + block_rms * alpha;
            voice_hangover_blocks = 3;
        } else if voice_hangover_blocks > 0 {
            voice_hangover_blocks -= 1;
        }

        // Skip neural inference only on sustained silence (after hangover expires!)
        if block_rms < 0.0005 && voice_hangover_blocks == 0 {
            let silent = vec![0.0f32; block_len + sola.margin_samples()];
            let smooth_silence = sola.process(&silent, block_len);
            push_ai_output(tx, &smooth_silence);
            continue;
        }

        // Gentle internal pre-RVC speech leveler (target ~ -17 dBFS RMS into ContentVec + RMVPE)
        let level_gain = (0.14 / speech_rms_env.max(0.003)).clamp(0.5, 8.0);
        let out_gain = (1.0 / level_gain).powf(0.45).clamp(0.55, 1.0);

        // Build constant-length 48 kHz buffer with 30 ms right fade-pad to isolate HiFi-GAN edge artifacts
        let mut full_48k = Vec::with_capacity(history.len() + RIGHT_PAD_48K);
        for &s in &history {
            full_48k.push((s * level_gain).tanh() * 0.96);
        }
        // Smooth cosine-tapered reflection pad at right edge (0 ms added audio latency)
        let hist_len = full_48k.len();
        for i in 0..RIGHT_PAD_48K {
            let mirror = hist_len.saturating_sub(1 + i.min(hist_len.saturating_sub(1)));
            let fade = 0.5 * (1.0 + (std::f32::consts::PI * i as f32 / RIGHT_PAD_48K as f32).cos());
            full_48k.push(full_48k[mirror] * fade);
        }

        let t0 = Instant::now();
        let full_16k = downsample_48k_to_16k(&full_48k);

        match rvc.infer_16k(&full_16k, params.pitch_transpose, params.use_rmvpe) {
            Ok(out_model_sr) => {
                let out_48k =
                    resample_linear(&out_model_sr, rvc.model_sample_rate, SAMPLE_RATE_U32);

                // Discard the trailing 20 ms HiFi-GAN edge pad before taking the SOLA slice
                let valid_end = out_48k.len().saturating_sub(EDGE_TRIM_48K);
                let needed = block_len + sola.margin_samples();
                let tail_slice = if valid_end >= needed {
                    &out_48k[valid_end - needed..valid_end]
                } else if out_48k.len() >= needed {
                    &out_48k[out_48k.len() - needed..]
                } else {
                    &out_48k[..]
                };

                let mut smooth = sola.process(tail_slice, block_len);

                // Match comfortable loudness + optional steep 24 dB/oct >5.8 kHz Consonant Clarity
                let clarity = params.consonant_clarity.clamp(0.0, 1.0);
                for (i, s) in smooth.iter_mut().enumerate() {
                    let mut v = *s * out_gain;
                    if clarity > 0.01 {
                        let hp = sibilant_hp2.process(sibilant_hp1.process(new_block[i]));
                        v += hp * (clarity * 0.18);
                    }
                    *s = v.clamp(-0.98, 0.98);
                }

                push_ai_output(tx, &smooth);

                let ms = t0.elapsed().as_millis() as u32;
                let pitch_method = rvc.active_pitch_label(params.use_rmvpe).to_string();
                if let Some(ref id) = loaded_id {
                    shared.status.store(Arc::new(AiRuntimeStatus::Active {
                        model_id: id.clone(),
                        provider: rvc.provider_name.clone(),
                        pitch_method,
                        last_infer_ms: ms,
                        budget_ms,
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
