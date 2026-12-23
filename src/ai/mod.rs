pub mod catalog;
pub mod downloader;
pub mod pitch;
pub mod rvc;
pub mod worker;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AiLatencyMode {
    Low,      // ~60 ms chunk (RTX GPU)
    Balanced, // ~90 ms chunk (default GPU)
    High,     // ~140 ms chunk (studio smooth)
    CpuSafe,  // ~240 ms chunk (CPU fallback)
}

impl AiLatencyMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::Low => "Low (~60ms)",
            Self::Balanced => "Balanced (~90ms)",
            Self::High => "High (~140ms)",
            Self::CpuSafe => "CPU Safe (~240ms)",
        }
    }

    pub fn block_ms(self) -> u32 {
        match self {
            Self::Low => 60,
            Self::Balanced => 90,
            Self::High => 140,
            Self::CpuSafe => 240,
        }
    }

    /// Block size in 48 kHz samples processed per inference hop.
    pub fn block_samples_48k(self) -> usize {
        match self {
            Self::Low => 2_880,       // 60 ms
            Self::Balanced => 4_320,  // 90 ms
            Self::High => 6_720,      // 140 ms
            Self::CpuSafe => 11_520,  // 240 ms
        }
    }

    /// Past phonetic context in 48 kHz samples prepended for ContentVec + RMVPE stability.
    /// Past context adds 0 ms of extra audio latency while dramatically improving vocal clarity.
    pub fn context_samples_48k(self) -> usize {
        match self {
            Self::Low => 19_200,      // 400 ms context
            Self::Balanced => 21_600, // 450 ms context
            Self::High => 24_000,     // 500 ms context
            Self::CpuSafe => 14_400,  // 300 ms context (lighter for CPU)
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AiVoiceParams {
    /// Semitone pitch transpose for neural conversion (default +12.0 for male -> female).
    pub pitch_transpose: f32,
    pub latency_mode: AiLatencyMode,
    /// Optional steep >5.8 kHz unvoiced sibilant air blend (defaults to 0% for zero dry bleed).
    pub consonant_clarity: f32,
    pub dry_wet: f32,
    pub use_rmvpe: bool,
}

impl Default for AiVoiceParams {
    fn default() -> Self {
        Self {
            pitch_transpose: 12.0,
            latency_mode: AiLatencyMode::Balanced,
            consonant_clarity: 0.0,
            dry_wet: 1.0,
            use_rmvpe: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AiRuntimeStatus {
    Unloaded,
    Downloading {
        label: String,
        percent: u8,
    },
    Loading {
        model_id: String,
    },
    Active {
        model_id: String,
        provider: String,
        pitch_method: String,
        last_infer_ms: u32,
        budget_ms: u32,
    },
    ModelMissing {
        model_id: String,
    },
    Error(String),
}
