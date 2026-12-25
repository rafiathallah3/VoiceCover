//! Zero-allocation real-time Acoustic Echo Canceller (AEC) + Playback-Aware
//! Residual Echo Suppressor for laptop speakers + built-in microphone setups.
//!
//! Uses a 12-partition Frequency-Domain Block NLMS filter (120 ms echo tail at
//! 48 kHz, exact 480-sample overlap-save matching `FRAME_SIZE` with 0 ms extra
//! mic latency) paired with a smooth double-talk-aware residual echo gate so
//! Discord friends playing through laptop speakers never bleed into RVC AI.

use std::sync::Arc;

use rustfft::{Fft, FftPlanner, num_complex::Complex};

use crate::dsp::FRAME_SIZE;

const BLOCK: usize = FRAME_SIZE; // 480 samples (10 ms @ 48 kHz)
const FFT_LEN: usize = BLOCK * 2; // 960 samples (50% overlap-save)
const PARTITIONS: usize = 12; // 120 ms acoustic echo tail

pub struct AcousticEchoCanceller {
    fft_fwd: Arc<dyn Fft<f32>>,
    fft_inv: Arc<dyn Fft<f32>>,

    far_prev: [f32; BLOCK],
    /// Ring buffer of `PARTITIONS` far-end spectra `[PARTITIONS][FFT_LEN]`.
    x_hist: Vec<Vec<Complex<f32>>>,
    /// Adaptive frequency-domain weights `[PARTITIONS][FFT_LEN]`.
    weights: Vec<Vec<Complex<f32>>>,
    x_head: usize,

    // Pre-allocated scratch buffers (zero per-frame heap allocations)
    fft_buf: Vec<Complex<f32>>,
    y_spec: Vec<Complex<f32>>,
    e_spec: Vec<Complex<f32>>,
    power_ema: Vec<f32>,
    err_buf: [f32; BLOCK],

    // Playback-aware residual echo suppressor state
    far_env: f32,
    coupling_est: f32,
    res_gain: f32,
}

impl AcousticEchoCanceller {
    pub fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft_fwd = planner.plan_fft_forward(FFT_LEN);
        let fft_inv = planner.plan_fft_inverse(FFT_LEN);

        let zero = Complex::new(0.0f32, 0.0f32);
        Self {
            fft_fwd,
            fft_inv,
            far_prev: [0.0; BLOCK],
            x_hist: vec![vec![zero; FFT_LEN]; PARTITIONS],
            weights: vec![vec![zero; FFT_LEN]; PARTITIONS],
            x_head: 0,
            fft_buf: vec![zero; FFT_LEN],
            y_spec: vec![zero; FFT_LEN],
            e_spec: vec![zero; FFT_LEN],
            power_ema: vec![1e-4; FFT_LEN],
            err_buf: [0.0; BLOCK],
            far_env: 0.0,
            coupling_est: 0.45,
            res_gain: 1.0,
        }
    }

    pub fn reset(&mut self) {
        self.far_prev.fill(0.0);
        let zero = Complex::new(0.0f32, 0.0f32);
        for x in &mut self.x_hist {
            x.fill(zero);
        }
        for w in &mut self.weights {
            w.fill(zero);
        }
        self.x_head = 0;
        self.power_ema.fill(1e-4);
        self.far_env = 0.0;
        self.coupling_est = 0.45;
        self.res_gain = 1.0;
    }

    /// Cancels speaker playback echo (`far`) from microphone capture (`near`) in-place.
    /// When `far` is silent, this is a click-free 100% transparent passthrough.
    pub fn process_frame(&mut self, near: &mut [f32; BLOCK], far: &[f32; BLOCK]) {
        // Compute frame RMS energies
        let mut far_sq = 0.0f32;
        let mut near_sq = 0.0f32;
        for i in 0..BLOCK {
            let f = if far[i].is_finite() { far[i] } else { 0.0 };
            let n = if near[i].is_finite() { near[i] } else { 0.0 };
            far_sq += f * f;
            near_sq += n * n;
        }
        let far_rms = (far_sq / BLOCK as f32).sqrt();
        let near_rms = (near_sq / BLOCK as f32).sqrt();

        // Fast attack (5 ms), ~60 ms release on far-end playback envelope (covers laptop room reverb
        // while releasing back to 1.0 cleanly within ~250 ms when friends stop talking)
        if far_rms > self.far_env {
            self.far_env = self.far_env * 0.25 + far_rms * 0.75;
        } else {
            self.far_env = self.far_env * 0.85 + far_rms * 0.15;
        }

        // Fast path when speakers have been silent -> keep history fresh with zeros & release gain smoothly
        if self.far_env < 0.0008 && far_rms < 0.0005 {
            self.far_prev.fill(0.0);
            if self.res_gain < 0.999 {
                for s in near.iter_mut() {
                    self.res_gain = (self.res_gain + 0.004).min(1.0);
                    *s *= self.res_gain;
                }
            }
            return;
        }

        // 1. Build 960-sample overlap-save block [far_prev, far] and compute FFT
        for i in 0..BLOCK {
            self.fft_buf[i] = Complex::new(self.far_prev[i], 0.0);
            let f = if far[i].is_finite() { far[i] } else { 0.0 };
            self.fft_buf[BLOCK + i] = Complex::new(f, 0.0);
            self.far_prev[i] = f;
        }
        self.fft_fwd.process(&mut self.fft_buf);

        // Push spectrum into partition ring buffer
        self.x_head = (self.x_head + PARTITIONS - 1) % PARTITIONS;
        self.x_hist[self.x_head].copy_from_slice(&self.fft_buf);

        // 2. Predict echo spectrum Y_hat[k] = sum_p W[p][k] * X[p][k]
        let zero = Complex::new(0.0f32, 0.0f32);
        self.y_spec.fill(zero);
        for p in 0..PARTITIONS {
            let x_idx = (self.x_head + p) % PARTITIONS;
            let x_p = &self.x_hist[x_idx];
            let w_p = &self.weights[p];
            for k in 0..FFT_LEN {
                self.y_spec[k] += w_p[k] * x_p[k];
            }
        }

        // 3. Inverse FFT -> second half is linear convolution echo estimate y_hat[0..BLOCK]
        self.fft_inv.process(&mut self.y_spec);
        let inv_scale = 1.0 / FFT_LEN as f32;

        let mut err_sq = 0.0f32;
        for i in 0..BLOCK {
            let y_hat = (self.y_spec[BLOCK + i].re * inv_scale).clamp(-1.5, 1.5);
            let e = near[i] - y_hat;
            self.err_buf[i] = e;
            err_sq += e * e;
        }
        let mut err_rms = (err_sq / BLOCK as f32).sqrt();

        // Divergence safety guard: never let adaptive subtraction make the signal louder than input
        let diverged = err_rms > near_rms * 1.25 + 1e-4;
        if diverged {
            self.err_buf.copy_from_slice(near);
            err_rms = near_rms;
            for w_p in &mut self.weights {
                for w in w_p.iter_mut() {
                    *w *= 0.85;
                }
            }
        }

        // 4. Update frequency-domain NLMS weights when far-end is active
        if far_rms > 0.0015 && !diverged {
            // Update per-bin far-end power across all partitions
            let x0 = &self.x_hist[self.x_head];
            for k in 0..FFT_LEN {
                let p_inst = x0[k].norm_sqr();
                self.power_ema[k] = self.power_ema[k] * 0.85 + p_inst * 0.15;
            }

            // Compute error spectrum E = FFT([0; BLOCK], err_buf)
            for i in 0..BLOCK {
                self.e_spec[i] = zero;
                self.e_spec[BLOCK + i] = Complex::new(self.err_buf[i], 0.0);
            }
            self.fft_fwd.process(&mut self.e_spec);

            // Slow step size during double-talk so the user's own voice never corrupts the filter
            let is_double_talk = near_rms > self.far_env * (self.coupling_est * 1.9 + 0.08);
            let mu = if is_double_talk {
                0.03 / PARTITIONS as f32
            } else {
                0.28 / PARTITIONS as f32
            };
            let leak = 0.9994f32;
            let eps = 1e-2f32; // Regularizer scaled for unnormalized 960-pt FFT magnitudes

            for p in 0..PARTITIONS {
                let x_idx = (self.x_head + p) % PARTITIONS;
                let x_p = &self.x_hist[x_idx];
                let w_p = &mut self.weights[p];
                for k in 0..FFT_LEN {
                    let denom = self.power_ema[k] * PARTITIONS as f32 + eps;
                    let grad = x_p[k].conj() * self.e_spec[k];
                    let next = w_p[k] * leak + grad * (mu / denom);
                    // Clamp filter gain to keep stability rock-solid
                    let mag2 = next.norm_sqr();
                    w_p[k] = if mag2 > 16.0 {
                        next * (4.0 / mag2.sqrt())
                    } else {
                        next
                    };
                }
            }

            // Gently adapt acoustic coupling ratio during single-talk far-end playback
            if !is_double_talk && self.far_env > 0.008 && near_rms > 0.001 {
                let obs_ratio = (near_rms / self.far_env).clamp(0.08, 1.8);
                self.coupling_est = self.coupling_est * 0.97 + obs_ratio * 0.03;
            }
        }

        // 5. Playback-Aware Residual Echo Suppressor (kills non-linear laptop speaker distortion
        //    and reverb tails that linear NLMS cannot fully cancel, preventing RVC from ever
        //    amplifying a friend's Discord voice!)
        let target_gain = if self.far_env > 0.0025 {
            // Expected residual echo level proportional to speaker loudness & learned coupling
            let expected_res = (self.far_env * self.coupling_est * 0.72).max(0.003);
            let lo = expected_res * 1.10;
            let hi = expected_res * 2.10;
            if err_rms <= lo {
                0.005 // ~ -46 dB suppression -> cleanly below RVC speech floor
            } else if err_rms >= hi {
                1.0 // User is clearly speaking over the speakers
            } else {
                let t = (err_rms - lo) / (hi - lo);
                0.005 + 0.995 * t * t
            }
        } else {
            1.0
        };

        // Smooth per-sample slew (snappy ~4 ms open for speech onset, ~25 ms close for echo duck)
        let open_step = 1.0 / (0.004 * 48_000.0);
        let close_step = 1.0 / (0.025 * 48_000.0);
        for i in 0..BLOCK {
            if target_gain > self.res_gain {
                self.res_gain = (self.res_gain + open_step).min(target_gain);
            } else {
                self.res_gain = (self.res_gain - close_step).max(target_gain);
            }
            near[i] = self.err_buf[i] * self.res_gain;
        }
    }
}

impl Default for AcousticEchoCanceller {
    fn default() -> Self {
        Self::new()
    }
}
