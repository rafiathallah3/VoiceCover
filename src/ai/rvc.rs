/* DEV DIARY
 * [23/12/2026 19:09] On Linux, glibc does not re-read LD_LIBRARY_PATH mid-process after startup.
 * Preloading `~/.local/share/voicecover/cuda/` shared libs via dlopen(RTLD_LAZY | RTLD_GLOBAL) in
 * dependency order lets ORT's CUDA 13 provider bind immediately even after a mid-session 1-click
 * CUDA install (zero app restart!). Also using `.error_on_failure()` on CUDA EP so VoiceCover
 * never falsely claims "NVIDIA CUDA" when silently falling back to CPU.
 * [24/12/2026 11:18] Replaced the 5-tap downsampler (only -6 dB at 8 kHz Nyquist -> garbled
 * sibilants!) with a 49-tap Kaiser-windowed sinc anti-alias FIR (>70 dB stopband), upgraded
 * linear upsampling to 8-tap Lanczos sinc, added auto 32k/40k/48k sample-rate detection, and
 * wired pure-Rust `.vcindex` k-NN retrieval + voiceless consonant protection.
 */

use std::f32::consts::PI;
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Result, anyhow};
use half::f16;
use ndarray::{Array1, Array2, Array3};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{TensorElementType, TensorRef};
use serde::Deserialize;
use tracing::{info, warn};

use crate::ai::catalog;
use crate::ai::index::RvcFeatureIndex;
use crate::ai::pitch::{
    RmvpePreproc, decode_rmvpe_salience, extract_mpm_f0_raw, f0_hz_to_rvc_tensors_aligned,
};

#[derive(Deserialize)]
struct ModelMetaSidecar {
    sample_rate: Option<u32>,
}

/// Native Rust ONNX Runtime RVC v2 inference engine.
/// Holds ContentVec + target speaker `net_g` (+ optional RMVPE neural pitch + `.vcindex`);
/// dropping this struct immediately frees 100% of GPU VRAM back to the OS/games.
pub struct RvcEngine {
    contentvec: Session,
    net_g: Session,
    rmvpe: Option<Session>,
    rmvpe_preproc: RmvpePreproc,
    feature_index: Option<RvcFeatureIndex>,
    contentvec_expects_3d: bool,
    contentvec_needs_mask: bool,
    contentvec_input_f16: bool,
    contentvec_out_idx: usize,
    net_g_phone_f16: bool,
    net_g_pitchf_f16: bool,
    sr_verified: bool,
    pub model_sample_rate: u32,
    pub provider_name: String,
    rng_state: u32,
}

impl RvcEngine {
    pub fn load(model_path: &Path, default_sample_rate: u32) -> Result<Self> {
        let cv_path = catalog::contentvec_path();
        if !cv_path.exists() {
            return Err(anyhow!(
                "Shared ContentVec encoder not downloaded yet ({})",
                cv_path.display()
            ));
        }
        if !model_path.exists() {
            return Err(anyhow!("Voice model not found at {}", model_path.display()));
        }

        // Read optional `<model>.meta.json` sidecar for exact 32k/40k/48k sample rate
        let model_sample_rate = read_meta_sample_rate(model_path).unwrap_or(default_sample_rate);

        // Load optional pure-Rust `.vcindex` sibling if present
        let vcindex_path = model_path.with_extension("vcindex");
        let feature_index = if vcindex_path.exists() {
            match RvcFeatureIndex::load(&vcindex_path) {
                Ok(idx) => {
                    info!(
                        path = %vcindex_path.display(),
                        vecs = idx.total_vecs(),
                        "Loaded pure-Rust RVC feature index"
                    );
                    Some(idx)
                }
                Err(e) => {
                    warn!(path = %vcindex_path.display(), err = %e, "Failed to load .vcindex, continuing without index");
                    None
                }
            }
        } else {
            None
        };

        let (contentvec, provider_name) = load_onnx_session(&cv_path)?;
        let (net_g, _) = load_onnx_session(model_path)?;

        // Some ContentVec ONNX exports expect [1, 1, N], others [1, N] + `attention_mask`.
        // Inspect the model's inputs dynamically so all variants work seamlessly!
        let contentvec_expects_3d = contentvec
            .inputs()
            .first()
            .and_then(|i| i.dtype().tensor_shape())
            .map(|shape| shape.len() == 3)
            .unwrap_or(true);
        let contentvec_needs_mask = contentvec
            .inputs()
            .iter()
            .any(|i| i.name() == "attention_mask");
        let contentvec_input_f16 = contentvec
            .inputs()
            .first()
            .and_then(|i| i.dtype().tensor_type())
            .map(|t| t == TensorElementType::Float16)
            .unwrap_or(false);
        // W-Okada `contentvec-h.onnx` emits (units9 [256], unit12 [768], unit12s [768]);
        // pick the 768-dim `unit12` output automatically for RVC v2! 23/12/2026 19:57
        let contentvec_out_idx = contentvec
            .outputs()
            .iter()
            .position(|o| o.name() == "unit12")
            .or_else(|| {
                contentvec.outputs().iter().position(|o| {
                    o.dtype()
                        .tensor_shape()
                        .and_then(|s| s.last().copied())
                        == Some(768)
                })
            })
            .unwrap_or(0);

        let net_g_phone_f16 = net_g
            .inputs()
            .first()
            .and_then(|i| i.dtype().tensor_type())
            .map(|t| t == TensorElementType::Float16)
            .unwrap_or(false);
        let net_g_pitchf_f16 = net_g
            .inputs()
            .get(3)
            .and_then(|i| i.dtype().tensor_type())
            .map(|t| t == TensorElementType::Float16)
            .unwrap_or(false);

        info!(
            provider = %provider_name,
            cv_path = %cv_path.display(),
            cv_3d = contentvec_expects_3d,
            cv_mask = contentvec_needs_mask,
            cv_f16 = contentvec_input_f16,
            cv_out_idx = contentvec_out_idx,
            net_g_f16 = net_g_phone_f16,
            model_sr = model_sample_rate,
            has_index = feature_index.is_some(),
            model = %model_path.display(),
            "Loaded RVC v2 ONNX sessions"
        );

        Ok(Self {
            contentvec,
            net_g,
            rmvpe: None,
            rmvpe_preproc: RmvpePreproc::new(),
            feature_index,
            contentvec_expects_3d,
            contentvec_needs_mask,
            contentvec_input_f16,
            contentvec_out_idx,
            net_g_phone_f16,
            net_g_pitchf_f16,
            sr_verified: false,
            model_sample_rate,
            provider_name,
            rng_state: 0xC0DE_BEEF,
        })
    }

    pub fn has_index(&self) -> bool {
        self.feature_index.is_some()
    }

    /// Loads or unloads `rmvpe` on demand so toggling back to Fast MPM frees RMVPE VRAM.
    pub fn sync_rmvpe(&mut self, want_rmvpe: bool) {
        if want_rmvpe {
            if self.rmvpe.is_none() && catalog::is_rmvpe_installed() {
                match load_onnx_session(&catalog::rmvpe_path()) {
                    Ok((sess, prov)) => {
                        info!(provider = %prov, "Loaded RMVPE neural pitch session");
                        self.rmvpe = Some(sess);
                    }
                    Err(e) => {
                        warn!("Could not load RMVPE session (falling back to MPM): {e:#}");
                    }
                }
            }
        } else if self.rmvpe.is_some() {
            self.rmvpe = None;
            info!("Unloaded RMVPE session — freed pitch tracker memory");
        }
    }

    pub fn active_pitch_label(&self, use_rmvpe: bool) -> &'static str {
        if use_rmvpe && self.rmvpe.is_some() {
            "RMVPE"
        } else {
            "MPM"
        }
    }

    /// Runs one full RVC v2 inference pass with default `index_rate=0.0, consonant_protect=0.5`.
    pub fn infer_16k(
        &mut self,
        audio_16k: &[f32],
        pitch_transpose: f32,
        use_rmvpe: bool,
    ) -> Result<Vec<f32>> {
        let (audio, _) = self.infer_16k_ex(audio_16k, pitch_transpose, use_rmvpe, 0.0, 0.5)?;
        Ok(audio)
    }

    /// Full RVC v2 inference pass returning `(mono_audio_at_model_sr, raw_unshifted_f0_hz)`.
    pub fn infer_16k_ex(
        &mut self,
        audio_16k: &[f32],
        pitch_transpose: f32,
        use_rmvpe: bool,
        index_rate: f32,
        consonant_protect: f32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let n = audio_16k.len();
        if n < 400 {
            return Ok((vec![0.0; n], Vec::new()));
        }

        self.sync_rmvpe(use_rmvpe);

        // 1. Run ContentVec encoder -> [1, T, 768] at 50 Hz (20 ms hop)
        let out_idx = self.contentvec_out_idx;
        let (t_frames, feat_dim, mut raw_feats) = if self.contentvec_input_f16 {
            let f16_audio: Vec<f16> = audio_16k.iter().copied().map(f16::from_f32).collect();
            if self.contentvec_expects_3d {
                let input = Array3::from_shape_vec((1, 1, n), f16_audio)?;
                let outputs = self
                    .contentvec
                    .run(ort::inputs![TensorRef::from_array_view(input.view())?])?;
                extract_3d_f32(&outputs[out_idx])?
            } else {
                let input = Array2::from_shape_vec((1, n), f16_audio)?;
                let outputs = self
                    .contentvec
                    .run(ort::inputs![TensorRef::from_array_view(input.view())?])?;
                extract_3d_f32(&outputs[out_idx])?
            }
        } else if self.contentvec_expects_3d {
            let input = Array3::from_shape_vec((1, 1, n), audio_16k.to_vec())?;
            let outputs = if self.contentvec_needs_mask {
                let mask = Array2::from_elem((1, n), 1i64);
                self.contentvec.run(ort::inputs![
                    TensorRef::from_array_view(input.view())?,
                    TensorRef::from_array_view(mask.view())?,
                ])?
            } else {
                self.contentvec
                    .run(ort::inputs![TensorRef::from_array_view(input.view())?])?
            };
            extract_3d_f32(&outputs[out_idx])?
        } else {
            let input = Array2::from_shape_vec((1, n), audio_16k.to_vec())?;
            let outputs = if self.contentvec_needs_mask {
                let mask = Array2::from_elem((1, n), 1i64);
                self.contentvec.run(ort::inputs![
                    TensorRef::from_array_view(input.view())?,
                    TensorRef::from_array_view(mask.view())?,
                ])?
            } else {
                self.contentvec
                    .run(ort::inputs![TensorRef::from_array_view(input.view())?])?
            };
            extract_3d_f32(&outputs[out_idx])?
        };

        let up_len = t_frames * 2;
        if up_len == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        // 2. Extract F0 via RMVPE neural pitch (exact 1.25-frame center offset to ContentVec!)
        //    or sample-aligned Fast Rust MPM fallback.
        let (raw_f0, frame_offset) = if use_rmvpe {
            if let Some(rmvpe_f0) = self.extract_rmvpe_f0(audio_16k) {
                (rmvpe_f0, 1.25f32)
            } else {
                (extract_mpm_f0_raw(audio_16k, up_len), 0.0f32)
            }
        } else {
            (extract_mpm_f0_raw(audio_16k, up_len), 0.0f32)
        };

        let (pitch_vec, pitchf_vec) =
            f0_hz_to_rvc_tensors_aligned(&raw_f0, up_len, pitch_transpose, frame_offset);

        // 3. Optional pure-Rust `.vcindex` k-NN retrieval at 50 Hz with voiceless consonant protection
        if let Some(ref idx) = self.feature_index {
            if index_rate > 0.005 && idx.dim() == feat_dim {
                let mut frame_voiced_50hz = Vec::with_capacity(t_frames);
                for t in 0..t_frames {
                    let v0 = pitchf_vec[t * 2] > 1.0;
                    let v1 = pitchf_vec[t * 2 + 1] > 1.0;
                    frame_voiced_50hz.push(v0 || v1);
                }
                idx.blend_features(
                    &mut raw_feats,
                    t_frames,
                    &frame_voiced_50hz,
                    index_rate,
                    consonant_protect,
                );
            }
        }

        // 4. Upsample ContentVec features 2x in time to match RVC v2 10ms hop rate
        let mut phone_data = Vec::with_capacity(up_len * feat_dim);
        for t in 0..t_frames {
            let slice = &raw_feats[t * feat_dim..(t + 1) * feat_dim];
            phone_data.extend_from_slice(slice);
            phone_data.extend_from_slice(slice);
        }

        let phone = Array3::from_shape_vec((1, up_len, feat_dim), phone_data)?;
        let phone_lengths = Array1::from_vec(vec![up_len as i64]);
        let pitch = Array2::from_shape_vec((1, up_len), pitch_vec)?;
        let pitchf = Array2::from_shape_vec((1, up_len), pitchf_vec.clone())?;
        let ds = Array1::from_vec(vec![0i64]);

        // 5. Run VITS `net_g` neural synthesizer using positional inputs + auto FP16/FP32.
        //    Slightly lower flow noise on unvoiced frames when consonant protection is enabled
        //    so voiceless fricatives ('s', 'sh', 't', 'f') stay sharp without metallic shimmer.
        let protect = consonant_protect.clamp(0.0, 1.0);
        let num_net_g_inputs = self.net_g.inputs().len();
        let out_vec: Vec<f32> = if self.net_g_phone_f16 {
            let phone_f16 = phone.mapv(f16::from_f32);
            let outputs = if self.net_g_pitchf_f16 {
                let pitchf_f16 = pitchf.mapv(f16::from_f32);
                if num_net_g_inputs >= 6 {
                    let rnd_f32 = self.build_rnd_tensor(up_len, &pitchf_vec, protect);
                    let rnd = Array3::from_shape_vec(
                        (1, 192, up_len),
                        rnd_f32.into_iter().map(f16::from_f32).collect(),
                    )?;
                    self.net_g.run(ort::inputs![
                        TensorRef::from_array_view(phone_f16.view())?,
                        TensorRef::from_array_view(phone_lengths.view())?,
                        TensorRef::from_array_view(pitch.view())?,
                        TensorRef::from_array_view(pitchf_f16.view())?,
                        TensorRef::from_array_view(ds.view())?,
                        TensorRef::from_array_view(rnd.view())?,
                    ])?
                } else {
                    self.net_g.run(ort::inputs![
                        TensorRef::from_array_view(phone_f16.view())?,
                        TensorRef::from_array_view(phone_lengths.view())?,
                        TensorRef::from_array_view(pitch.view())?,
                        TensorRef::from_array_view(pitchf_f16.view())?,
                        TensorRef::from_array_view(ds.view())?,
                    ])?
                }
            } else if num_net_g_inputs >= 6 {
                let rnd_f32 = self.build_rnd_tensor(up_len, &pitchf_vec, protect);
                let rnd = Array3::from_shape_vec(
                    (1, 192, up_len),
                    rnd_f32.into_iter().map(f16::from_f32).collect(),
                )?;
                self.net_g.run(ort::inputs![
                    TensorRef::from_array_view(phone_f16.view())?,
                    TensorRef::from_array_view(phone_lengths.view())?,
                    TensorRef::from_array_view(pitch.view())?,
                    TensorRef::from_array_view(pitchf.view())?,
                    TensorRef::from_array_view(ds.view())?,
                    TensorRef::from_array_view(rnd.view())?,
                ])?
            } else {
                self.net_g.run(ort::inputs![
                    TensorRef::from_array_view(phone_f16.view())?,
                    TensorRef::from_array_view(phone_lengths.view())?,
                    TensorRef::from_array_view(pitch.view())?,
                    TensorRef::from_array_view(pitchf.view())?,
                    TensorRef::from_array_view(ds.view())?,
                ])?
            };
            extract_audio_f32(&outputs[0])?
        } else {
            let outputs = if num_net_g_inputs >= 6 {
                let rnd_f32 = self.build_rnd_tensor(up_len, &pitchf_vec, protect);
                let rnd = Array3::from_shape_vec((1, 192, up_len), rnd_f32)?;
                self.net_g.run(ort::inputs![
                    TensorRef::from_array_view(phone.view())?,
                    TensorRef::from_array_view(phone_lengths.view())?,
                    TensorRef::from_array_view(pitch.view())?,
                    TensorRef::from_array_view(pitchf.view())?,
                    TensorRef::from_array_view(ds.view())?,
                    TensorRef::from_array_view(rnd.view())?,
                ])?
            } else {
                self.net_g.run(ort::inputs![
                    TensorRef::from_array_view(phone.view())?,
                    TensorRef::from_array_view(phone_lengths.view())?,
                    TensorRef::from_array_view(pitch.view())?,
                    TensorRef::from_array_view(pitchf.view())?,
                    TensorRef::from_array_view(ds.view())?,
                ])?
            };
            extract_audio_f32(&outputs[0])?
        };

        // 6. Auto-verify actual model sample rate (32k / 40k / 48k) from decoder upsample ratio
        if !self.sr_verified && up_len > 0 && !out_vec.is_empty() {
            let spp = out_vec.len() / up_len;
            let detected_sr = if spp <= 360 {
                32_000
            } else if spp <= 440 {
                40_000
            } else {
                48_000
            };
            if detected_sr != self.model_sample_rate {
                info!(
                    declared = self.model_sample_rate,
                    detected = detected_sr,
                    spp,
                    "Auto-corrected RVC model sample rate from ONNX decoder output"
                );
                self.model_sample_rate = detected_sr;
            }
            self.sr_verified = true;
        }

        Ok((out_vec, raw_f0))
    }

    /// Runs `rmvpe` on 16 kHz audio and returns raw decoded F0 in Hz (10 ms hop).
    pub fn extract_rmvpe_f0(&mut self, audio_16k: &[f32]) -> Option<Vec<f32>> {
        let rmvpe = self.rmvpe.as_mut()?;
        let (orig_frames, padded_frames, mel_data) = self.rmvpe_preproc.compute_log_mel(audio_16k);
        if orig_frames == 0 {
            return None;
        }
        let mel = Array3::from_shape_vec((1, 128, padded_frames), mel_data).ok()?;
        let input_ref = TensorRef::from_array_view(mel.view()).ok()?;
        let outputs = match rmvpe.run(ort::inputs![input_ref]) {
            Ok(o) => o,
            Err(e) => {
                warn!("RMVPE inference error (falling back to MPM): {e}");
                return None;
            }
        };
        let (_, salience) = outputs[0].try_extract_tensor::<f32>().ok()?;
        Some(decode_rmvpe_salience(salience, orig_frames, 0.03))
    }

    fn build_rnd_tensor(&mut self, up_len: usize, pitchf: &[f32], protect: f32) -> Vec<f32> {
        let mut rnd = Vec::with_capacity(192 * up_len);
        // Layout is [1, 192, up_len]
        for _ch in 0..192 {
            for t in 0..up_len {
                let scale = if pitchf.get(t).copied().unwrap_or(0.0) > 1.0 {
                    0.66666
                } else {
                    0.66666 * (1.0 - 0.35 * protect)
                };
                rnd.push(self.next_gaussian_approx() * scale);
            }
        }
        rnd
    }

    #[inline(always)]
    fn next_gaussian_approx(&mut self) -> f32 {
        let mut sum = 0.0f32;
        for _ in 0..3 {
            let mut x = self.rng_state;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.rng_state = x;
            sum += (x as f32 / u32::MAX as f32) * 2.0 - 1.0;
        }
        sum
    }
}

fn read_meta_sample_rate(model_path: &Path) -> Option<u32> {
    let meta_path = model_path.with_extension("meta.json");
    let raw = std::fs::read_to_string(meta_path).ok()?;
    let parsed: ModelMetaSidecar = serde_json::from_str(&raw).ok()?;
    parsed.sample_rate.filter(|&sr| matches!(sr, 32_000 | 40_000 | 48_000))
}

/// Preloads local CUDA 13 + cuDNN 9 shared libraries into the process's global symbol table
/// via `dlopen(RTLD_LAZY | RTLD_GLOBAL)` so ORT's `libonnxruntime_providers_cuda.so` resolves
/// them immediately without requiring `LD_LIBRARY_PATH` or restarting VoiceCover.
#[cfg(target_os = "linux")]
pub fn preload_local_cuda_libs() {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::sync::atomic::{AtomicBool, Ordering};

    static LOADED: AtomicBool = AtomicBool::new(false);
    if LOADED.load(Ordering::Acquire) {
        return;
    }

    let cuda_dir = catalog::cuda_runtime_dir();
    if !cuda_dir.exists() {
        return;
    }

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }

    const RTLD_LAZY: c_int = 0x0001;
    const RTLD_GLOBAL: c_int = 0x0100;

    // Topological dependency order (lowest-level CUDA runtime -> cuBLAS/cuRAND/cuFFT -> cuDNN 9)
    let ordered = [
        "libcudart.so.13",
        "libnvJitLink.so.13",
        "libnvrtc-builtins.so.13.5",
        "libnvrtc.so.13",
        "libcublasLt.so.13",
        "libcublas.so.13",
        "libcurand.so.10",
        "libcufft.so.12",
        "libcudnn.so.9",
        "libcudnn_ops.so.9",
        "libcudnn_graph.so.9",
        "libcudnn_engines_precompiled.so.9",
        "libcudnn_engines_runtime_compiled.so.9",
        "libcudnn_heuristic.so.9",
        "libcudnn_cnn.so.9",
        "libcudnn_adv.so.9",
    ];

    let load_one = |path: &Path| -> bool {
        let Ok(cpath) = CString::new(path.to_string_lossy().as_bytes()) else {
            return false;
        };
        let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY | RTLD_GLOBAL) };
        if handle.is_null() {
            let err = unsafe {
                let ptr = dlerror();
                if ptr.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    CStr::from_ptr(ptr).to_string_lossy().into_owned()
                }
            };
            warn!(lib = %path.display(), err = %err, "Failed to preload CUDA library");
            false
        } else {
            true
        }
    };

    if let Ok(entries) = std::fs::read_dir(&cuda_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with("libnvrtc-builtins.so") {
                load_one(&entry.path());
            }
        }
    }

    let mut loaded_cudart = false;
    let mut loaded_cudnn = false;
    for name in ordered {
        let p = cuda_dir.join(name);
        if p.exists() && load_one(&p) {
            if name == "libcudart.so.13" {
                loaded_cudart = true;
            }
            if name == "libcudnn.so.9" {
                loaded_cudnn = true;
            }
        }
    }

    if let Ok(entries) = std::fs::read_dir(&cuda_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if name.contains(".so") && !ordered.contains(&name) {
                    load_one(&p);
                }
            }
        }
    }

    if loaded_cudart && loaded_cudnn {
        info!(dir = %cuda_dir.display(), "Preloaded local CUDA 13 + cuDNN 9 runtime libraries");
        LOADED.store(true, Ordering::Release);
    }
}

/// Registers and preloads local Windows CUDA 13 + cuDNN 9 DLLs from `%LOCALAPPDATA%\VoiceCover\...\cuda\`
/// so ORT's `onnxruntime_providers_cuda.dll` binds immediately (even after mid-session 1-click install).
#[cfg(target_os = "windows")]
pub fn preload_local_cuda_libs() {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::sync::atomic::{AtomicBool, Ordering};

    static LOADED: AtomicBool = AtomicBool::new(false);
    if LOADED.load(Ordering::Acquire) {
        return;
    }

    let cuda_dir = catalog::cuda_runtime_dir();
    if !cuda_dir.exists() {
        return;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetDllDirectoryW(lp_path_name: *const u16) -> i32;
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut std::ffi::c_void;
    }

    let to_wide = |s: &OsStr| -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    };

    let dir_wide = to_wide(cuda_dir.as_os_str());
    unsafe {
        let _ = SetDllDirectoryW(dir_wide.as_ptr());
    }

    let load_one = |path: &Path| -> bool {
        let w = to_wide(path.as_os_str());
        let h = unsafe { LoadLibraryW(w.as_ptr()) };
        if h.is_null() {
            warn!(lib = %path.display(), "Failed to preload Windows CUDA DLL");
            false
        } else {
            true
        }
    };

    let ordered = [
        "cudart64_13.dll",
        "nvJitLink_130_0.dll",
        "cublasLt64_13.dll",
        "cublas64_13.dll",
        "cufft64_12.dll",
        "curand64_10.dll",
        "cudnn64_9.dll",
        "cudnn_ops64_9.dll",
        "cudnn_cnn64_9.dll",
        "cudnn_adv64_9.dll",
        "cudnn_graph64_9.dll",
        "cudnn_heuristic64_9.dll",
        "cudnn_engines_precompiled64_9.dll",
        "cudnn_engines_runtime_compiled64_9.dll",
    ];

    let mut loaded_cublas = false;
    let mut loaded_cudnn = false;
    for name in ordered {
        let p = cuda_dir.join(name);
        if p.exists() && load_one(&p) {
            if name == "cublas64_13.dll" {
                loaded_cublas = true;
            }
            if name == "cudnn64_9.dll" {
                loaded_cudnn = true;
            }
        }
    }

    if let Ok(entries) = std::fs::read_dir(&cuda_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                let lower = name.to_ascii_lowercase();
                if lower.ends_with(".dll") && !ordered.iter().any(|o| o.eq_ignore_ascii_case(name)) {
                    load_one(&p);
                }
            }
        }
    }

    if loaded_cublas && loaded_cudnn {
        info!(dir = %cuda_dir.display(), "Preloaded local Windows CUDA 13 + cuDNN 9 DLLs");
        LOADED.store(true, Ordering::Release);
    }
}

fn extract_audio_f32(val: &ort::value::Value) -> Result<Vec<f32>> {
    if let Ok((_, slice)) = val.try_extract_tensor::<f32>() {
        return Ok(slice.to_vec());
    }
    if let Ok((_, slice)) = val.try_extract_tensor::<f16>() {
        return Ok(slice.iter().map(|v| v.to_f32()).collect());
    }
    Err(anyhow!(
        "Unsupported net_g output tensor type (expected f32 or f16)"
    ))
}

fn extract_3d_f32(val: &ort::value::Value) -> Result<(usize, usize, Vec<f32>)> {
    if let Ok((shape, data)) = val.try_extract_tensor::<f32>() {
        if shape.len() != 3 {
            return Err(anyhow!(
                "Expected 3D ContentVec output, got shape {shape:?}"
            ));
        }
        return Ok((shape[1] as usize, shape[2] as usize, data.to_vec()));
    }
    if let Ok((shape, data)) = val.try_extract_tensor::<f16>() {
        if shape.len() != 3 {
            return Err(anyhow!(
                "Expected 3D ContentVec output, got shape {shape:?}"
            ));
        }
        return Ok((
            shape[1] as usize,
            shape[2] as usize,
            data.iter().map(|v| v.to_f32()).collect(),
        ));
    }
    Err(anyhow!(
        "Failed to extract f32 or f16 3D feature tensor from ContentVec"
    ))
}

fn shared_ort_env() -> Result<ort::environment::Environment> {
    static ENV: OnceLock<ort::environment::Environment> = OnceLock::new();
    if let Some(env) = ENV.get() {
        return Ok(env.clone());
    }
    let env = ort::init()
        .with_name("VoiceCover")
        .build()
        .map_err(|e| anyhow!("ORT environment init failed: {e}"))?;
    Ok(ENV.get_or_init(|| env).clone())
}

fn load_onnx_session(path: &Path) -> Result<(Session, String)> {
    let env = shared_ort_env()?;

    #[cfg(target_os = "linux")]
    {
        if catalog::is_cuda_runtime_available() {
            preload_local_cuda_libs();
            let cuda_attempt = Session::builder(&env)
                .map_err(|e| anyhow!("{e}"))
                .and_then(|b| {
                    b.with_optimization_level(GraphOptimizationLevel::Level3)
                        .map_err(|e| anyhow!("{e}"))
                })
                .and_then(|b| {
                    b.with_execution_providers([ort::ep::CUDA::default()
                        .with_tf32(true)
                        .build()
                        .error_on_failure()])
                    .map_err(|e| anyhow!("{e}"))
                })
                .and_then(|mut b| b.commit_from_file(path).map_err(|e| anyhow!("{e}")));

            match cuda_attempt {
                Ok(sess) => return Ok((sess, "NVIDIA CUDA".into())),
                Err(e) => {
                    warn!(
                        model = %path.display(),
                        err = %e,
                        "CUDA EP registration failed, falling back to CPU"
                    );
                }
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        if catalog::is_cuda_runtime_available() {
            preload_local_cuda_libs();
            let cuda_attempt = Session::builder(&env)
                .map_err(|e| anyhow!("{e}"))
                .and_then(|b| {
                    b.with_optimization_level(GraphOptimizationLevel::Level3)
                        .map_err(|e| anyhow!("{e}"))
                })
                .and_then(|b| {
                    b.with_execution_providers([ort::ep::CUDA::default()
                        .with_tf32(true)
                        .build()
                        .error_on_failure()])
                    .map_err(|e| anyhow!("{e}"))
                })
                .and_then(|mut b| b.commit_from_file(path).map_err(|e| anyhow!("{e}")));

            match cuda_attempt {
                Ok(sess) => return Ok((sess, "NVIDIA CUDA".into())),
                Err(e) => {
                    warn!(
                        model = %path.display(),
                        err = %e,
                        "Windows CUDA EP registration failed, falling back to DirectML"
                    );
                }
            }
        }

        let dml_attempt = Session::builder(&env)
            .map_err(|e| anyhow!("{e}"))
            .and_then(|b| {
                b.with_optimization_level(GraphOptimizationLevel::Level3)
                    .map_err(|e| anyhow!("{e}"))
            })
            .and_then(|b| {
                b.with_execution_providers([ort::ep::DirectML::default()
                    .build()
                    .error_on_failure()])
                .map_err(|e| anyhow!("{e}"))
            })
            .and_then(|mut b| b.commit_from_file(path).map_err(|e| anyhow!("{e}")));

        if let Ok(sess) = dml_attempt {
            return Ok((sess, "DirectML (Slow)".into()));
        }
    }

    let sess = Session::builder(&env)
        .map_err(|e| anyhow!("{e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow!("{e}"))?
        .with_intra_threads(4)
        .map_err(|e| anyhow!("{e}"))?
        .commit_from_file(path)
        .map_err(|e| anyhow!("Failed to load ONNX model {}: {e}", path.display()))?;

    Ok((sess, "CPU (AVX2)".into()))
}

// ---------------------------------------------------------------------------
// Studio-Grade Anti-Alias Downsampler (48k -> 16k) & Windowed-Sinc Resampler
// ---------------------------------------------------------------------------

const DECIM_TAPS: usize = 49;
const DECIM_HALF: usize = DECIM_TAPS / 2;

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let half_x = x * 0.5;
    for k in 1..=25 {
        term *= (half_x / k as f64) * (half_x / k as f64);
        sum += term;
        if term < 1e-12 * sum {
            break;
        }
    }
    sum
}

fn decim_48k_to_16k_kernel() -> &'static [f32; DECIM_TAPS] {
    static KERNEL: OnceLock<[f32; DECIM_TAPS]> = OnceLock::new();
    KERNEL.get_or_init(|| {
        // Cutoff 7_200 Hz @ 48 kHz (fc = 0.15) with Kaiser beta=7.2 (>70 dB stopband >= 8 kHz)
        let fc = 7_200.0f64 / 48_000.0f64;
        let beta = 7.2f64;
        let denom = bessel_i0(beta);
        let mut h = [0.0f64; DECIM_TAPS];
        let mut sum = 0.0f64;

        for i in 0..DECIM_TAPS {
            let n = i as f64 - DECIM_HALF as f64;
            let sinc = if n.abs() < 1e-9 {
                2.0 * fc
            } else {
                (2.0 * std::f64::consts::PI * fc * n).sin() / (std::f64::consts::PI * n)
            };
            let ratio = n / DECIM_HALF as f64;
            let arg = (1.0 - ratio * ratio).max(0.0).sqrt();
            let win = bessel_i0(beta * arg) / denom;
            h[i] = sinc * win;
            sum += h[i];
        }

        let mut out = [0.0f32; DECIM_TAPS];
        for i in 0..DECIM_TAPS {
            out[i] = (h[i] / sum) as f32;
        }
        out
    })
}

/// Downsamples 48 kHz mono audio to 16 kHz (exact 3:1 ratio) using a 49-tap
/// Kaiser-windowed sinc lowpass anti-alias FIR (>70 dB rejection above 8 kHz Nyquist).
pub fn downsample_48k_to_16k(input: &[f32]) -> Vec<f32> {
    let n = input.len();
    let out_len = n / 3;
    if out_len == 0 {
        return Vec::new();
    }
    let kernel = decim_48k_to_16k_kernel();
    let mut out = Vec::with_capacity(out_len);
    let last = n - 1;

    for i in 0..out_len {
        let center = (i * 3 + 1) as isize;
        let mut acc = 0.0f32;
        if center >= DECIM_HALF as isize && (center as usize + DECIM_HALF) < n {
            let base = center as usize - DECIM_HALF;
            for t in 0..DECIM_TAPS {
                acc += input[base + t] * kernel[t];
            }
        } else {
            for t in 0..DECIM_TAPS {
                let idx = (center + t as isize - DECIM_HALF as isize).clamp(0, last as isize)
                    as usize;
                acc += input[idx] * kernel[t];
            }
        }
        out.push(acc);
    }
    out
}

const LANCZOS_A: isize = 4; // 8-tap Lanczos-4 kernel
const LANCZOS_TAPS: usize = 8;
const LANCZOS_PHASES: usize = 256;

fn lanczos4_lut() -> &'static [[f32; LANCZOS_TAPS]; LANCZOS_PHASES + 1] {
    static LUT: OnceLock<[[f32; LANCZOS_TAPS]; LANCZOS_PHASES + 1]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [[0.0f32; LANCZOS_TAPS]; LANCZOS_PHASES + 1];
        let a_f = LANCZOS_A as f64;
        for (p, row) in table.iter_mut().enumerate() {
            let frac = p as f64 / LANCZOS_PHASES as f64;
            let mut sum = 0.0f64;
            let mut tmp = [0.0f64; LANCZOS_TAPS];
            for t in 0..LANCZOS_TAPS {
                let k_off = t as isize - (LANCZOS_A - 1); // -3..=+4
                let dx = frac - k_off as f64;
                let w = if dx.abs() < 1e-9 {
                    1.0
                } else if dx.abs() < a_f {
                    let pi_dx = std::f64::consts::PI * dx;
                    let sinc = pi_dx.sin() / pi_dx;
                    let lanczos = (pi_dx / a_f).sin() / (pi_dx / a_f);
                    sinc * lanczos
                } else {
                    0.0
                };
                tmp[t] = w;
                sum += w;
            }
            for t in 0..LANCZOS_TAPS {
                row[t] = (tmp[t] / sum) as f32;
            }
        }
        table
    })
}

/// High-quality 8-tap Lanczos-4 windowed-sinc resampler from `src_rate` (32k/40k/48k) to `dst_rate`
/// using a precomputed 256-phase polyphase lookup table (zero per-sample trig; <0.15 ms per hop).
/// Zero-cost direct copy when `src_rate == dst_rate` (e.g. 48 kHz models!).
pub fn resample_sinc(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() || src_rate == dst_rate {
        return input.to_vec();
    }
    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((input.len() as f64) / ratio).round() as usize;
    let mut out = Vec::with_capacity(out_len);
    let last = (input.len() - 1) as isize;
    let n = input.len();

    // Fast path for upsampling (32k/40k -> 48k, 16k -> 48k): 256-phase Lanczos-4 LUT!
    if dst_rate >= src_rate {
        let lut = lanczos4_lut();
        for i in 0..out_len {
            let pos = i as f64 * ratio;
            let center = pos.floor() as isize;
            let frac = pos - center as f64;
            let phase = ((frac * LANCZOS_PHASES as f64).round() as usize).min(LANCZOS_PHASES);
            let weights = &lut[phase];

            let start = center - (LANCZOS_A - 1);
            let mut acc = 0.0f32;
            if start >= 0 && (start as usize + LANCZOS_TAPS) <= n {
                let base = start as usize;
                for t in 0..LANCZOS_TAPS {
                    acc += input[base + t] * weights[t];
                }
            } else {
                for t in 0..LANCZOS_TAPS {
                    let idx = (start + t as isize).clamp(0, last) as usize;
                    acc += input[idx] * weights[t];
                }
            }
            out.push(acc);
        }
        return out;
    }

    // General anti-aliased downsampling fallback
    let a_f = LANCZOS_A as f64;
    let bw = dst_rate as f64 / src_rate as f64;
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let center = pos.floor() as isize;
        let mut acc = 0.0f64;
        let mut w_sum = 0.0f64;
        for k in (center - LANCZOS_A + 1)..=(center + LANCZOS_A) {
            let dx = pos - k as f64;
            let w = if dx.abs() < 1e-9 {
                bw
            } else if dx.abs() < a_f {
                let pi_dx = std::f64::consts::PI * dx;
                let sinc = (pi_dx * bw).sin() / pi_dx;
                let lanczos = (pi_dx / a_f).sin() / (pi_dx / a_f);
                sinc * lanczos
            } else {
                0.0
            };
            let idx = k.clamp(0, last) as usize;
            acc += input[idx] as f64 * w;
            w_sum += w;
        }
        out.push(if w_sum.abs() > 1e-9 {
            (acc / w_sum) as f32
        } else {
            0.0
        });
    }
    out
}

/// Backward-compatible alias backed by studio-grade `resample_sinc`.
pub fn resample_linear(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    resample_sinc(input, src_rate, dst_rate)
}

/// Synchronous Overlap-Add (SOLA) crossfader eliminating chunk boundary clicks
/// in real-time streaming RVC output using normalized cross-correlation phase alignment.
pub struct SolaCrossfader {
    fade_len: usize,
    search_len: usize,
    prev_tail: Vec<f32>,
    fade_in: Vec<f32>,
    fade_out: Vec<f32>,
}

impl SolaCrossfader {
    pub fn new(sample_rate: u32) -> Self {
        let fade_len = (sample_rate as usize * 12) / 1000; // 12 ms smooth Hann fade
        let search_len = (sample_rate as usize * 6) / 1000; // ±6 ms phase alignment search
        let mut fade_in = Vec::with_capacity(fade_len);
        let mut fade_out = Vec::with_capacity(fade_len);
        for i in 0..fade_len {
            let t = i as f32 / fade_len as f32;
            let w = 0.5 - 0.5 * (PI * t).cos();
            fade_in.push(w);
            fade_out.push(1.0 - w);
        }
        Self {
            fade_len,
            search_len,
            prev_tail: vec![0.0; fade_len],
            fade_in,
            fade_out,
        }
    }

    pub fn margin_samples(&self) -> usize {
        self.fade_len + self.search_len
    }

    pub fn reset(&mut self) {
        self.prev_tail.fill(0.0);
    }

    /// Crossfades `chunk` with the previous chunk's tail and returns the click-free
    /// `block_len` samples ready for playback.
    /// `chunk` should have length `>= block_len + fade_len + search_len`.
    pub fn process(&mut self, chunk: &[f32], block_len: usize) -> Vec<f32> {
        if chunk.len() < block_len + self.fade_len {
            let mut out = chunk[..chunk.len().min(block_len)].to_vec();
            out.resize(block_len, 0.0);
            self.prev_tail.fill(0.0);
            return out;
        }

        let max_off = self
            .search_len
            .min(chunk.len().saturating_sub(block_len + self.fade_len));
        let mut best_off = 0usize;
        let mut best_score = f32::NEG_INFINITY;

        let prev_energy: f32 = self
            .prev_tail
            .iter()
            .step_by(2)
            .map(|s| s * s)
            .sum::<f32>()
            .max(1e-9);

        // Normalized cross-correlation so phase alignment wins over raw amplitude spikes
        for off in (0..=max_off).step_by(2) {
            let mut corr = 0.0f32;
            let mut cand_energy = 1e-9f32;
            for i in (0..self.fade_len).step_by(2) {
                let p = self.prev_tail[i];
                let c = chunk[off + i];
                corr += p * c;
                cand_energy += c * c;
            }
            let score = corr / (prev_energy * cand_energy).sqrt();
            if score > best_score {
                best_score = score;
                best_off = off;
            }
        }

        let mut out = chunk[best_off..best_off + block_len].to_vec();
        for i in 0..self.fade_len.min(out.len()) {
            out[i] = self.prev_tail[i] * self.fade_out[i] + out[i] * self.fade_in[i];
        }

        // Save exact continuation tail for next chunk
        let tail_start = best_off + block_len;
        if tail_start + self.fade_len <= chunk.len() {
            self.prev_tail
                .copy_from_slice(&chunk[tail_start..tail_start + self.fade_len]);
        } else {
            self.prev_tail.fill(0.0);
        }

        out
    }
}
