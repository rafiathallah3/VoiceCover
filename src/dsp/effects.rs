use std::f32::consts::PI;

use crate::dsp::filters::{Biquad, db_to_linear};
use crate::dsp::params::DspParams;

const COMB_BUF_LEN: usize = 2048; // > 42 ms at 48 kHz

// Prime delay lengths (samples at 48 kHz) for metallic-free Schroeder cavern reverb.
const REV_COMB_LENS: [usize; 4] = [1553, 1747, 1987, 2269];
const REV_AP_LENS: [usize; 2] = [347, 113];

/// Zero-allocation character FX rack:
/// Pre-EQ -> Overdrive/HardClip -> Sample-Rate Downsampler -> Bitcrusher ->
/// VoIP Packet Dropout -> Gated Radio Static -> Post-Bandwidth Filter ->
/// Ring Modulator -> Metallic Comb Resonator -> Schroeder Reverb.
pub struct EffectsRack {
    sample_rate: f32,

    // Cached parameters to avoid recomputing biquads on unchanged frames
    last_hp: f32,
    last_lp: f32,
    last_mid_db: f32,
    last_mid_hz: f32,
    last_mid_q: f32,

    hp: Biquad,
    lp_pre: Biquad,
    mid_eq: Biquad,
    lp_post: Biquad,

    // Sample-and-hold downsampler
    hold_sample: f32,
    hold_phase: f32,

    // Deterministic Xorshift32 PRNG (no allocations, no syscalls)
    rng_state: u32,
    dropout_remaining: u32,
    dropout_hold: f32,
    speech_env: f32,

    // Ring modulator oscillator
    ring_phase: f32,

    // Metallic / megaphone comb resonator
    comb_buf: Box<[f32; COMB_BUF_LEN]>,
    comb_idx: usize,

    // Schroeder reverb (fixed-capacity pre-allocated lines)
    rev_combs: [Box<[f32]>; 4],
    rev_comb_pos: [usize; 4],
    rev_comb_lp: [f32; 4],
    rev_allpass: [Box<[f32]>; 2],
    rev_ap_pos: [usize; 2],
}

impl EffectsRack {
    pub fn new(sample_rate: f32) -> Self {
        let mut rack = Self {
            sample_rate,
            last_hp: -1.0,
            last_lp: -1.0,
            last_mid_db: 999.0,
            last_mid_hz: -1.0,
            last_mid_q: -1.0,
            hp: Biquad::identity(),
            lp_pre: Biquad::identity(),
            mid_eq: Biquad::identity(),
            lp_post: Biquad::identity(),
            hold_sample: 0.0,
            hold_phase: 0.0,
            rng_state: 0x5EED_C0DE,
            dropout_remaining: 0,
            dropout_hold: 0.0,
            speech_env: 0.0,
            ring_phase: 0.0,
            comb_buf: Box::new([0.0; COMB_BUF_LEN]),
            comb_idx: 0,
            rev_combs: [
                vec![0.0; REV_COMB_LENS[0]].into_boxed_slice(),
                vec![0.0; REV_COMB_LENS[1]].into_boxed_slice(),
                vec![0.0; REV_COMB_LENS[2]].into_boxed_slice(),
                vec![0.0; REV_COMB_LENS[3]].into_boxed_slice(),
            ],
            rev_comb_pos: [0; 4],
            rev_comb_lp: [0.0; 4],
            rev_allpass: [
                vec![0.0; REV_AP_LENS[0]].into_boxed_slice(),
                vec![0.0; REV_AP_LENS[1]].into_boxed_slice(),
            ],
            rev_ap_pos: [0; 2],
        };
        rack.sync_filters(&DspParams::default());
        rack
    }

    pub fn reset(&mut self) {
        self.hp.reset();
        self.lp_pre.reset();
        self.mid_eq.reset();
        self.lp_post.reset();
        self.hold_sample = 0.0;
        self.hold_phase = 0.0;
        self.dropout_remaining = 0;
        self.dropout_hold = 0.0;
        self.speech_env = 0.0;
        self.comb_buf.fill(0.0);
        self.comb_idx = 0;
        for c in &mut self.rev_combs {
            c.fill(0.0);
        }
        self.rev_comb_pos.fill(0);
        self.rev_comb_lp.fill(0.0);
        for ap in &mut self.rev_allpass {
            ap.fill(0.0);
        }
        self.rev_ap_pos.fill(0);
    }

    pub fn sync_filters(&mut self, p: &DspParams) {
        if (p.highpass_hz - self.last_hp).abs() > 0.5 {
            self.hp.set_highpass(self.sample_rate, p.highpass_hz, 0.707);
            self.last_hp = p.highpass_hz;
        }
        if (p.lowpass_hz - self.last_lp).abs() > 0.5 {
            self.lp_pre
                .set_lowpass(self.sample_rate, p.lowpass_hz, 0.707);
            self.lp_post
                .set_lowpass(self.sample_rate, (p.lowpass_hz * 1.15).min(19_500.0), 0.707);
            self.last_lp = p.lowpass_hz;
        }
        if (p.mid_boost_db - self.last_mid_db).abs() > 0.05
            || (p.mid_freq_hz - self.last_mid_hz).abs() > 0.5
            || (p.mid_q - self.last_mid_q).abs() > 0.02
        {
            self.mid_eq
                .set_peaking(self.sample_rate, p.mid_freq_hz, p.mid_q, p.mid_boost_db);
            self.last_mid_db = p.mid_boost_db;
            self.last_mid_hz = p.mid_freq_hz;
            self.last_mid_q = p.mid_q;
        }
    }

    pub fn process_in_place(&mut self, buf: &mut [f32], p: &DspParams) {
        self.sync_filters(p);

        let drive_gain = db_to_linear(p.drive_db);
        let has_drive = p.drive_db > 0.1 || p.hard_clip > 0.01;
        let has_downsample = p.downsample_factor > 1.05;
        let has_bitcrush = p.bit_depth < 15.5;
        let quant_levels = 2.0_f32.powf((p.bit_depth - 1.0).max(2.0));
        let has_dropout = p.packet_dropout > 0.01;
        let has_static = p.radio_static > 0.001;
        let has_ring = p.ring_mod_hz > 1.0 && p.ring_mod_mix > 0.01;
        let ring_inc = 2.0 * PI * p.ring_mod_hz / self.sample_rate;
        let has_comb = p.comb_delay_ms > 0.2 && p.comb_feedback > 0.01;
        let comb_delay_samples = ((p.comb_delay_ms * 0.001 * self.sample_rate) as usize)
            .clamp(4, COMB_BUF_LEN - 2);
        let has_reverb = p.reverb_mix > 0.005;
        let post_gain = db_to_linear(p.output_gain_db);

        for sample in buf.iter_mut() {
            let mut x = *sample;

            // Track speech envelope for gated radio static & dropout triggering
            let abs_x = x.abs();
            let env_coeff = if abs_x > self.speech_env { 0.02 } else { 0.0008 };
            self.speech_env += env_coeff * (abs_x - self.speech_env);

            // 1. Pre-EQ bandwidth & resonance shaping
            x = self.hp.process(x);
            x = self.lp_pre.process(x);
            x = self.mid_eq.process(x);

            // 2. Overdrive + blended soft/hard Xbox-360 clipping
            if has_drive {
                let driven = x * drive_gain;
                let soft = driven.tanh();
                // Slight asymmetric hard clip mimics cheap headset mic preamp saturation
                let hard = (driven + 0.08 * driven * driven.abs()).clamp(-0.85, 0.85) / 0.85;
                x = soft * (1.0 - p.hard_clip) + hard * p.hard_clip;
                // Normalize loudness back so high drive sounds crunchy instead of overly loud
                let makeup = 1.0 / (1.0 + p.drive_db * 0.045);
                x *= makeup.max(0.45);
            }

            // 3. Fractional sample-and-hold downsampling (codec crunch)
            if has_downsample {
                self.hold_phase += 1.0;
                if self.hold_phase >= p.downsample_factor {
                    self.hold_phase -= p.downsample_factor;
                    self.hold_sample = x;
                }
                x = self.hold_sample;
            }

            // 4. Bit-depth quantization grit
            if has_bitcrush {
                x = (x * quant_levels).round() / quant_levels;
            }

            // 5. 2014 VoIP micro-packet stutter/dropout when talking
            if has_dropout {
                if self.dropout_remaining > 0 {
                    self.dropout_remaining -= 1;
                    x = self.dropout_hold * 0.35;
                } else if self.speech_env > 0.015 {
                    let r = self.next_rand_01();
                    // Roughly 2-12 short micro-glitches per second at max setting
                    if r < p.packet_dropout * 0.00035 {
                        self.dropout_remaining = (140.0 + self.next_rand_01() * 340.0) as u32;
                        self.dropout_hold = x;
                    }
                }
            }

            // 6. Gated comms noise floor (active only while talking so idle mic is dead quiet)
            if has_static && self.speech_env > 0.008 {
                let gate = ((self.speech_env - 0.008) * 18.0).min(1.0);
                let noise = (self.next_rand_01() * 2.0 - 1.0) * p.radio_static * gate;
                x += noise;
            }

            // 7. Post-distortion lowpass keeps aliasing musical & speaker-friendly
            if has_drive || has_downsample || has_bitcrush {
                x = self.lp_post.process(x);
            }

            // 8. Ring modulation (Android / Robot)
            if has_ring {
                let carrier = self.ring_phase.sin();
                self.ring_phase += ring_inc;
                if self.ring_phase > 2.0 * PI {
                    self.ring_phase -= 2.0 * PI;
                }
                let modded = x * carrier;
                x = x * (1.0 - p.ring_mod_mix) + modded * p.ring_mod_mix;
            }

            // 9. Short metallic / bullhorn comb resonator
            if has_comb {
                let read_idx = (self.comb_idx + COMB_BUF_LEN - comb_delay_samples) % COMB_BUF_LEN;
                let delayed = self.comb_buf[read_idx];
                let out = x + delayed * p.comb_feedback;
                self.comb_buf[self.comb_idx] = out.clamp(-2.0, 2.0);
                self.comb_idx = (self.comb_idx + 1) % COMB_BUF_LEN;
                x = out * 0.72;
            }

            // 10. Schroeder Cavern Reverb (Demon / Megaphone)
            if has_reverb {
                let wet = self.process_reverb(x, p.reverb_room_size);
                x = x * (1.0 - p.reverb_mix) + wet * p.reverb_mix;
            }

            *sample = x * post_gain;
        }
    }

    #[inline(always)]
    fn process_reverb(&mut self, input: f32, room_size: f32) -> f32 {
        let feedback = 0.55 + room_size * 0.36; // 0.58 .. 0.89
        let damp = 0.35;
        let mut sum = 0.0;

        for i in 0..4 {
            let pos = self.rev_comb_pos[i];
            let delayed = self.rev_combs[i][pos];
            // One-pole lowpass damping inside feedback loop for dark natural tail
            self.rev_comb_lp[i] = delayed * (1.0 - damp) + self.rev_comb_lp[i] * damp;
            let mut next = input * 0.35 + self.rev_comb_lp[i] * feedback;
            if next.abs() < 1e-24 {
                next = 0.0;
            }
            self.rev_combs[i][pos] = next;
            self.rev_comb_pos[i] = (pos + 1) % REV_COMB_LENS[i];
            sum += delayed;
        }

        let mut y = sum * 0.25;
        for i in 0..2 {
            let pos = self.rev_ap_pos[i];
            let buf_val = self.rev_allpass[i][pos];
            let g = 0.5;
            let out = -y + buf_val;
            let mut store = y + buf_val * g;
            if store.abs() < 1e-24 {
                store = 0.0;
            }
            self.rev_allpass[i][pos] = store;
            self.rev_ap_pos[i] = (pos + 1) % REV_AP_LENS[i];
            y = out;
        }

        y
    }

    #[inline(always)]
    fn next_rand_01(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x as f32) * (1.0 / u32::MAX as f32)
    }
}
