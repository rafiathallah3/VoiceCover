use crate::dsp::denoise::DenoiseStage;
use crate::dsp::effects::EffectsRack;
use crate::dsp::filters::{SoftLimiter, db_to_linear};
use crate::dsp::params::DspParams;
use crate::dsp::pitch_formant::PitchFormantShifter;
use crate::dsp::{FRAME_SIZE, SAMPLE_RATE};

#[derive(Clone, Debug, PartialEq)]
pub struct GlobalPreampParams {
    pub voice_changer_enabled: bool,
    pub mic_muted: bool,
    pub denoise_enabled: bool,
    pub noise_gate_enabled: bool,
    pub echo_cancel_enabled: bool,
    pub noise_gate_threshold_db: f32,
    pub input_gain_db: f32,
}

impl Default for GlobalPreampParams {
    fn default() -> Self {
        Self {
            voice_changer_enabled: true,
            mic_muted: false,
            denoise_enabled: true,
            noise_gate_enabled: true,
            echo_cancel_enabled: true,
            noise_gate_threshold_db: -48.0,
            input_gain_db: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PipelineMetrics {
    pub input_rms: f32,
    pub input_peak: f32,
    pub output_rms: f32,
    pub output_peak: f32,
    pub vad_prob: f32,
}

/// Complete real-time mono 48 kHz voice processing pipeline.
/// All internal buffers are pre-allocated once in `new()`; `process_frame`
/// executes with zero heap allocations and smooth click-free transitions.
pub struct VoicePipeline {
    denoise: DenoiseStage,
    pitch_formant: PitchFormantShifter,
    effects: EffectsRack,
    limiter: SoftLimiter,

    // Pre-allocated dry buffer for smooth dry/wet blending & bypass crossfading
    dry_buf: Box<[f32; FRAME_SIZE]>,

    // Click-free slew ramp (0.0 = bypassed/clean, 1.0 = wet voice filter active)
    wet_ramp: f32,
    mute_ramp: f32,
    ramp_step: f32,
}

impl VoicePipeline {
    pub fn new() -> Self {
        Self {
            denoise: DenoiseStage::new(SAMPLE_RATE),
            pitch_formant: PitchFormantShifter::new(),
            effects: EffectsRack::new(SAMPLE_RATE),
            limiter: SoftLimiter::new(SAMPLE_RATE),
            dry_buf: Box::new([0.0; FRAME_SIZE]),
            wet_ramp: 1.0,
            mute_ramp: 1.0,
            // 15 ms smooth crossfade at 48 kHz -> 720 samples
            ramp_step: 1.0 / (0.015 * SAMPLE_RATE),
        }
    }

    pub fn reset(&mut self) {
        self.denoise.reset();
        self.pitch_formant.reset();
        self.effects.reset();
        self.limiter.reset();
    }

    /// Processes one 480-sample (10 ms) frame in-place with zero heap allocations.
    pub fn process_frame(
        &mut self,
        frame: &mut [f32; FRAME_SIZE],
        preamp: &GlobalPreampParams,
        raw_params: &DspParams,
    ) -> PipelineMetrics {
        let params = raw_params.sanitized();

        // 1. Preamp input gain + sanitize non-finite input + compute input meters
        let in_gain = db_to_linear(preamp.input_gain_db.clamp(-24.0, 24.0));
        let mut in_sq_sum = 0.0f32;
        let mut in_peak = 0.0f32;
        for s in frame.iter_mut() {
            let v = if s.is_finite() { *s * in_gain } else { 0.0 };
            *s = v;
            let a = v.abs();
            if a > in_peak {
                in_peak = a;
            }
            in_sq_sum += v * v;
        }
        let input_rms = (in_sq_sum / FRAME_SIZE as f32).sqrt();

        // 2. Global pre-filter (Noise Gate + RNNoise) always runs before voice effects
        //    so even "Clean Studio" and bypassed voice benefit from clean mic audio.
        let vad_prob = self.denoise.process_frame(
            frame,
            preamp.noise_gate_enabled,
            preamp.noise_gate_threshold_db,
            preamp.denoise_enabled,
        );

        // Save clean denoised dry copy for smooth bypass & dry/wet mix
        self.dry_buf.copy_from_slice(frame);

        // 3. Voice character DSP chain (only run when active or ramping down)
        let target_wet = if preamp.voice_changer_enabled {
            params.dry_wet
        } else {
            0.0
        };

        if target_wet > 0.001 || self.wet_ramp > 0.001 {
            if params.needs_pitch_formant() {
                self.pitch_formant.process_in_place(
                    frame,
                    params.pitch_semitones,
                    params.formant_shift,
                    params.sub_octave_mix,
                );
            } else {
                // Keep shifter reset so latency drops to ~0 ms on non-pitch presets
                self.pitch_formant.process_in_place(frame, 0.0, 0.0, 0.0);
            }

            self.effects.process_in_place(frame, &params);
        } else {
            self.pitch_formant.process_in_place(frame, 0.0, 0.0, 0.0);
        }

        // 4. Smooth click-free dry/wet crossfade + mute ramp + brickwall SoftLimiter
        let target_mute = if preamp.mic_muted { 0.0 } else { 1.0 };
        let mut out_sq_sum = 0.0f32;
        let mut out_peak = 0.0f32;

        for i in 0..FRAME_SIZE {
            // Slew wet ramp
            if (target_wet - self.wet_ramp).abs() <= self.ramp_step {
                self.wet_ramp = target_wet;
            } else if target_wet > self.wet_ramp {
                self.wet_ramp += self.ramp_step;
            } else {
                self.wet_ramp -= self.ramp_step;
            }

            // Slew mute ramp
            if (target_mute - self.mute_ramp).abs() <= self.ramp_step {
                self.mute_ramp = target_mute;
            } else if target_mute > self.mute_ramp {
                self.mute_ramp += self.ramp_step;
            } else {
                self.mute_ramp -= self.ramp_step;
            }

            let blended = self.dry_buf[i] * (1.0 - self.wet_ramp) + frame[i] * self.wet_ramp;
            let limited = self.limiter.process(blended * self.mute_ramp);
            frame[i] = limited;

            let a = limited.abs();
            if a > out_peak {
                out_peak = a;
            }
            out_sq_sum += limited * limited;
        }

        PipelineMetrics {
            input_rms,
            input_peak: in_peak,
            output_rms: (out_sq_sum / FRAME_SIZE as f32).sqrt(),
            output_peak: out_peak,
            vad_prob,
        }
    }
}

impl Default for VoicePipeline {
    fn default() -> Self {
        Self::new()
    }
}
