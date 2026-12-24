pub mod catalog;
pub mod downloader;
pub mod index;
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
    /// Semitone pitch transpose for neural conversion (default +10.0, or auto-calibrated).
    pub pitch_transpose: f32,
    /// Post-RVC vocal-tract formant brightness adjustment in semitones (-3.0..=+3.0).
    pub formant_shift: f32,
    pub latency_mode: AiLatencyMode,
    /// RVC `change_rms` volume-envelope mix rate (0.0 = 100% source dynamics, 1.0 = 100% model).
    /// Default 0.25 (= 75% source dynamics match) eliminates pause babbling & matches mic phrasing.
    pub rms_mix_rate: f32,
    /// Voiceless consonant protection (0.0..=1.0, default 0.50 -> keeps s/sh/t/k/p/f crisp).
    pub consonant_protect: f32,
    /// Optional `.vcindex` k-NN timbre retrieval blend (0.0..=1.0, conservative default 0.20).
    pub index_rate: f32,
    /// Legacy optional >5.8 kHz sibilant air blend (kept for config.json compatibility, default 0%).
    pub consonant_clarity: f32,
    pub dry_wet: f32,
    /// Neural RMVPE pitch tracker (ON by default for accurate consonants & zero octave glitches).
    pub use_rmvpe: bool,
}

impl Default for AiVoiceParams {
    fn default() -> Self {
        Self {
            pitch_transpose: 10.0,
            formant_shift: 0.0,
            latency_mode: AiLatencyMode::Balanced,
            rms_mix_rate: 0.25,
            consonant_protect: 0.50,
            index_rate: 0.20,
            consonant_clarity: 0.0,
            dry_wet: 1.0,
            use_rmvpe: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum PitchCalibrationState {
    Idle,
    Recording {
        remaining_ms: u32,
        voiced_frames: usize,
    },
    Done {
        detected_f0_hz: f32,
        recommended_st: f32,
    },
    Failed(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AiRuntimeStatus {
    Unloaded,
    Downloading {
        label: String,
        percent: u8,
    },
    Converting {
        label: String,
    },
    Loading {
        model_id: String,
    },
    Active {
        model_id: String,
        provider: String,
        pitch_method: String,
        model_sr: u32,
        has_index: bool,
        last_infer_ms: u32,
        budget_ms: u32,
        underruns: u32,
    },
    ModelMissing {
        model_id: String,
    },
    Error(String),
}
