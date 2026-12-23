use nnnoiseless::DenoiseState;

use crate::dsp::{FRAME_SIZE, filters::db_to_linear};

/// Global pre-filter combining a smooth Noise Gate and pure-Rust RNNoise
/// (`nnnoiseless`) neural noise suppression at 48 kHz / 480-sample frames.
pub struct DenoiseStage {
    rnnoise: Box<DenoiseState<'static>>,
    rnn_in: Box<[f32; FRAME_SIZE]>,
    rnn_out: Box<[f32; FRAME_SIZE]>,

    // Noise gate envelope state
    gate_env: f32,
    gate_gain: f32,
    gate_hold_samples: usize,
    hold_duration_samples: usize,
    attack_coeff: f32,
    release_coeff: f32,

    // RNNoise VAD grace period so soft trailing syllables aren't clipped
    vad_grace_samples: usize,
    vad_grace_limit: usize,
    last_vad_prob: f32,
}

impl DenoiseStage {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            rnnoise: DenoiseState::new(),
            rnn_in: Box::new([0.0; FRAME_SIZE]),
            rnn_out: Box::new([0.0; FRAME_SIZE]),
            gate_env: 0.0,
            gate_gain: 1.0,
            gate_hold_samples: 0,
            hold_duration_samples: (0.180 * sample_rate) as usize,
            attack_coeff: (-1.0 / (0.004 * sample_rate)).exp(),
            release_coeff: (-1.0 / (0.085 * sample_rate)).exp(),
            vad_grace_samples: 0,
            vad_grace_limit: (0.200 * sample_rate) as usize,
            last_vad_prob: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.rnnoise = DenoiseState::new();
        self.gate_env = 0.0;
        self.gate_gain = 1.0;
        self.gate_hold_samples = 0;
        self.vad_grace_samples = 0;
        self.last_vad_prob = 0.0;
    }

    /// Processes an exact `FRAME_SIZE` (480) mono 48 kHz frame in-place.
    /// Returns the estimated voice-activity probability (`0.0..=1.0`).
    pub fn process_frame(
        &mut self,
        frame: &mut [f32; FRAME_SIZE],
        gate_enabled: bool,
        gate_threshold_db: f32,
        rnnoise_enabled: bool,
    ) -> f32 {
        // 1. Optional Noise Gate before RNNoise (cuts keyboard/desk rumble cleanly)
        let mut frame_fully_gated = false;
        if gate_enabled {
            let threshold_lin = db_to_linear(gate_threshold_db.clamp(-75.0, -5.0));
            let close_threshold = threshold_lin * 0.72; // hysteresis prevents chatter
            let mut max_gain = 0.0f32;

            for s in frame.iter_mut() {
                let abs_s = s.abs();
                let env_c = if abs_s > self.gate_env { 0.05 } else { 0.002 };
                self.gate_env += env_c * (abs_s - self.gate_env);

                let target_gain = if self.gate_env >= threshold_lin {
                    self.gate_hold_samples = self.hold_duration_samples;
                    1.0
                } else if self.gate_hold_samples > 0 {
                    self.gate_hold_samples -= 1;
                    1.0
                } else if self.gate_env <= close_threshold {
                    0.0
                } else {
                    (self.gate_env - close_threshold) / (threshold_lin - close_threshold)
                };

                let smooth = if target_gain > self.gate_gain {
                    self.attack_coeff
                } else {
                    self.release_coeff
                };
                self.gate_gain = smooth * self.gate_gain + (1.0 - smooth) * target_gain;
                if self.gate_gain < 1e-6 {
                    self.gate_gain = 0.0;
                }
                if self.gate_env < 1e-12 {
                    self.gate_env = 0.0;
                }
                if self.gate_gain > max_gain {
                    max_gain = self.gate_gain;
                }
                *s *= self.gate_gain;
            }
            frame_fully_gated = max_gain == 0.0;
        } else {
            self.gate_gain = 1.0;
        }

        // 2. Optional RNNoise neural noise cancellation
        // Skip GRU neural inference when the noise gate has completely silenced the frame
        // so idle CPU drops to near-zero while gaming.
        if rnnoise_enabled && !frame_fully_gated {
            // Future Rafi: nnnoiseless expects 16-bit PCM magnitude scale (-32768..32767)
            // even though its buffer type is f32; forgetting this makes it treat speech as silence 23/12/2026 14:17
            const SCALE_IN: f32 = 32_768.0;
            const SCALE_OUT: f32 = 1.0 / 32_768.0;

            for i in 0..FRAME_SIZE {
                self.rnn_in[i] = (frame[i] * SCALE_IN).clamp(-32_768.0, 32_767.0);
            }

            let vad = self
                .rnnoise
                .process_frame(&mut self.rnn_out[..], &self.rnn_in[..]);
            self.last_vad_prob = vad;

            if vad > 0.35 {
                self.vad_grace_samples = self.vad_grace_limit;
            } else if self.vad_grace_samples > FRAME_SIZE {
                self.vad_grace_samples -= FRAME_SIZE;
            } else {
                self.vad_grace_samples = 0;
            }

            // During grace hold, output full RNNoise denoised signal; during pure noise,
            // apply gentle extra -6 dB residual floor attenuation for whisper-quiet idle mic.
            let floor_trim = if self.vad_grace_samples > 0 || vad > 0.20 {
                1.0
            } else {
                0.55
            };

            for i in 0..FRAME_SIZE {
                frame[i] = self.rnn_out[i] * SCALE_OUT * floor_trim;
            }
        } else {
            // Estimate lightweight energy-based VAD when RNNoise is disabled
            let rms = (frame.iter().map(|s| s * s).sum::<f32>() / FRAME_SIZE as f32).sqrt();
            self.last_vad_prob = (rms * 14.0).clamp(0.0, 1.0);
        }

        self.last_vad_prob
    }
}
