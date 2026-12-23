use std::fs;
use std::path::{Path, PathBuf};

use directories::ProjectDirs;

use crate::dsp::{DspParams, VoiceCategory, VoicePreset};

pub const CONTENTVEC_FILENAME: &str = "contentvec_768l12_q8.onnx";
pub const CONTENTVEC_URL: &str =
    "https://huggingface.co/TigreGotico/voiceclonnx-rvc/resolve/main/contentvec_768l12_q8.onnx";

pub const CONTENTVEC_FP16_FILENAME: &str = "contentvec-h.onnx";
pub const CONTENTVEC_FP16_URL: &str =
    "https://huggingface.co/wok000/vcclient_modules/resolve/main/contentvec/contentvec-h.onnx";

pub const RMVPE_FILENAME: &str = "rmvpe_q8.onnx";
pub const RMVPE_URL: &str =
    "https://huggingface.co/TigreGotico/voiceclonnx-rvc/resolve/main/rmvpe_q8.onnx";

pub const RMVPE_FP32_FILENAME: &str = "rmvpe.onnx";
pub const RMVPE_FP32_URL: &str =
    "https://huggingface.co/TigreGotico/voiceclonnx-rvc/resolve/main/rmvpe.onnx";

#[derive(Clone, Debug)]
pub struct BuiltinAiModel {
    pub id: &'static str,
    pub name: &'static str,
    pub filename: &'static str,
    pub url: &'static str,
    pub sample_rate: u32,
    pub approx_mb: u32,
}

pub const BUILTIN_AI_MODELS: &[BuiltinAiModel] = &[
    BuiltinAiModel {
        id: "ai-natural-girl",
        name: "Natural Girl (AI)",
        filename: "kikoto_mahiro_v2_40k_simple.onnx",
        url: "https://huggingface.co/wok000/vcclient_model/resolve/main/rvc_v2_alpha/kikoto_mahiro/kikoto_mahiro_v2_40k_simple.onnx",
        sample_rate: 40_000,
        approx_mb: 55,
    },
    BuiltinAiModel {
        id: "ai-clear-girl",
        name: "Clear Girl (AI)",
        filename: "tsukuyomi_v2_40k_e100_simple.onnx",
        url: "https://huggingface.co/wok000/vcclient_model/resolve/main/rvc_v2_alpha/tsukuyomi-chan/tsukuyomi_v2_40k_e100_simple.onnx",
        sample_rate: 40_000,
        approx_mb: 55,
    },
    BuiltinAiModel {
        id: "ai-soft-girl",
        name: "Soft Girl (AI)",
        filename: "amitaro_v2_40k_e100_simple.onnx",
        url: "https://huggingface.co/wok000/vcclient_model/resolve/main/rvc_v2_alpha/amitaro/amitaro_v2_40k_e100_simple.onnx",
        sample_rate: 40_000,
        approx_mb: 55,
    },
];

pub fn data_dir() -> PathBuf {
    if let Some(proj) = ProjectDirs::from("com", "voicecover", "VoiceCover") {
        proj.data_local_dir().to_path_buf()
    } else {
        PathBuf::from("voicecover-data")
    }
}

pub fn models_dir() -> PathBuf {
    data_dir().join("models")
}

pub fn custom_models_dir() -> PathBuf {
    models_dir().join("custom")
}

pub fn cuda_runtime_dir() -> PathBuf {
    data_dir().join("cuda")
}

pub fn contentvec_path() -> PathBuf {
    // Prefer GPU-native FP16 ContentVec on CUDA/DirectML (runs 5-10x faster than INT8 q8 on GPU) 23/12/2026 19:56
    let fp16 = models_dir().join(CONTENTVEC_FP16_FILENAME);
    let q8 = models_dir().join(CONTENTVEC_FILENAME);
    if is_cuda_runtime_available() && is_non_empty_file(&fp16) {
        fp16
    } else if is_non_empty_file(&q8) {
        q8
    } else if is_non_empty_file(&fp16) {
        fp16
    } else if is_cuda_runtime_available() {
        fp16
    } else {
        q8
    }
}

pub fn contentvec_fp16_path() -> PathBuf {
    models_dir().join(CONTENTVEC_FP16_FILENAME)
}

pub fn contentvec_q8_path() -> PathBuf {
    models_dir().join(CONTENTVEC_FILENAME)
}

pub fn rmvpe_path() -> PathBuf {
    let fp32 = models_dir().join(RMVPE_FP32_FILENAME);
    let q8 = models_dir().join(RMVPE_FILENAME);
    if is_cuda_runtime_available() && is_non_empty_file(&fp32) {
        fp32
    } else if is_non_empty_file(&q8) {
        q8
    } else if is_non_empty_file(&fp32) {
        fp32
    } else if is_cuda_runtime_available() {
        fp32
    } else {
        q8
    }
}

pub fn rmvpe_fp32_path() -> PathBuf {
    models_dir().join(RMVPE_FP32_FILENAME)
}

pub fn rmvpe_q8_path() -> PathBuf {
    models_dir().join(RMVPE_FILENAME)
}

pub fn builtin_model_info(id: &str) -> Option<&'static BuiltinAiModel> {
    BUILTIN_AI_MODELS.iter().find(|m| m.id == id)
}

pub fn resolve_model_path(model_id: &str) -> Option<PathBuf> {
    if let Some(info) = builtin_model_info(model_id) {
        return Some(models_dir().join(info.filename));
    }
    if let Some(stem) = model_id.strip_prefix("ai-custom-") {
        let p = custom_models_dir().join(format!("{stem}.onnx"));
        if p.exists() {
            return Some(p);
        }
    }
    None
}

pub fn is_base_encoder_installed() -> bool {
    is_non_empty_file(&contentvec_path())
}

pub fn is_rmvpe_installed() -> bool {
    is_non_empty_file(&rmvpe_path())
}

pub fn is_model_installed(model_id: &str) -> bool {
    resolve_model_path(model_id)
        .map(|p| is_non_empty_file(&p))
        .unwrap_or(false)
}

pub fn is_model_ready(model_id: &str) -> bool {
    is_base_encoder_installed() && is_model_installed(model_id)
}

pub fn is_cuda_runtime_available() -> bool {
    #[cfg(target_os = "linux")]
    {
        // ort 2.0.0-rc.15 links against CUDA 13 + cuDNN 9 (libcudart.so.13, libcublas.so.13, libcudnn.so.9) 23/12/2026 19:05
        let local_cuda = cuda_runtime_dir();
        let has_local_cu13 = local_cuda.join("libcudart.so.13").exists()
            && local_cuda.join("libcublas.so.13").exists()
            && local_cuda.join("libcudnn.so.9").exists();
        if has_local_cu13 {
            return true;
        }
        (Path::new("/opt/cuda/lib64/libcudart.so.13").exists()
            || Path::new("/usr/lib/libcudart.so.13").exists())
            && (Path::new("/opt/cuda/lib64/libcudnn.so.9").exists()
                || Path::new("/usr/lib/libcudnn.so.9").exists())
    }
    #[cfg(target_os = "windows")]
    {
        true // DirectML is built into Windows 10/11
    }
}

/// Scans `models/custom/*.onnx` and returns VoicePreset cards for user-imported RVC models.
pub fn discover_custom_ai_presets() -> Vec<VoicePreset> {
    let dir = custom_models_dir();
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut presets = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("onnx") {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                let id = format!("ai-custom-{stem}");
                let pretty = stem.replace(['_', '-'], " ");
                presets.push(VoicePreset {
                    id: id.clone(),
                    name: format!("{pretty} (AI)"),
                    tagline: "Custom imported RVC ONNX".into(),
                    category: VoiceCategory::AiVoices,
                    icon: "icons/sparkles.svg".into(),
                    is_custom: true,
                    ai_model_id: Some(id),
                    params: DspParams {
                        pitch_semitones: 12.0,
                        ..DspParams::default()
                    },
                });
            }
        }
    }
    presets.sort_by(|a, b| a.name.cmp(&b.name));
    presets
}

fn is_non_empty_file(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 100_000)
        .unwrap_or(false)
}
