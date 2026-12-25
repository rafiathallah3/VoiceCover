pub mod aec;
pub mod denoise;
pub mod effects;
pub mod filters;
pub mod params;
pub mod pipeline;
pub mod pitch_formant;
pub mod presets;

pub use params::{DspParams, VoiceCategory, VoicePreset};
pub use pipeline::{GlobalPreampParams, PipelineMetrics, VoicePipeline};
pub use presets::builtin_presets;

pub const SAMPLE_RATE: f32 = 48_000.0;
pub const SAMPLE_RATE_U32: u32 = 48_000;
/// Exact frame length required by RNNoise (10 ms at 48 kHz).
pub const FRAME_SIZE: usize = 480;

/// Enables hardware Flush-To-Zero (FTZ) and Denormals-Are-Zero (DAZ) on x86/x86_64
/// audio threads so decaying filters and RNNoise GRU layers never trigger 100x
/// subnormal microcode traps during silence.
pub fn enable_realtime_ftz_daz() {
    // Future Rafi: without FTZ+DAZ on vc-dsp, RNNoise + noise gate decay caused CPU
    // to jump to ~18% during silence; keep this enabled on every audio worker thread 23/12/2026 14:35
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let mut mxcsr: u32 = 0;
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut mxcsr, options(nostack, preserves_flags));
        const FTZ_BIT: u32 = 1 << 15;
        const DAZ_BIT: u32 = 1 << 6;
        mxcsr |= FTZ_BIT | DAZ_BIT;
        std::arch::asm!("ldmxcsr [{}]", in(reg) &mxcsr, options(nostack, preserves_flags));
    }
}
