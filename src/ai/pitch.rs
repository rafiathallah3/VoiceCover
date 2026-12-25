/* DEV DIARY
 * [23/12/2026 19:07] Previous MPM energy cutoff (1e-4 -> -40 dBFS) starved pitch detection
 * whenever mic gain was turned down (e.g. -11.9 dB), turning speech into unvoiced static.
 * Lowered to -62 dBFS + added exact pure-Rust RMVPE 128-bin HTK mel-spectrogram + 360-bin
 * local-weighted-average F0 decoder so rmvpe_q8.onnx runs natively on CUDA or CPU.
 * [24/12/2026 11:16] Fixed subtle ContentVec <-> RMVPE time drift: instead of stretching
 * RMVPE's (n/160 + 1) frames onto ContentVec's valid-conv up_len, align every upsampled
 * frame to its exact 16 kHz sample center (160*t + 200) and tighten unvoiced gap bridging
 * so voiceless consonants aren't falsely voiced.
 */

use std::f32::consts::PI;
use std::sync::Arc;

use rustfft::{Fft, FftPlanner, num_complex::Complex};

/// RVC v2 pitch bounds in Hz.
pub const F0_MIN_HZ: f32 = 50.0;
pub const F0_MAX_HZ: f32 = 1_100.0;

/// Natural warm conversational young-adult female fundamental frequency target (Hz).
/// Matches VCTK p231/p280/p340 natural speaking range (~185-205 Hz) without sounding squeaky.
pub const TARGET_FEMALE_F0_HZ: f32 = 192.0;

const RMVPE_SR: f32 = 16_000.0;
const RMVPE_N_FFT: usize = 1024;
const RMVPE_HOP: usize = 160;
const RMVPE_N_MELS: usize = 128;
const RMVPE_FMIN: f32 = 30.0;
const RMVPE_FMAX: f32 = 8_000.0;
const RMVPE_N_CLASS: usize = 360;
const RMVPE_CENTS_BASE: f32 = 1997.3794;
const RMVPE_CENTS_STEP: f32 = 20.0;

/// Reusable RMVPE 128-bin HTK Mel-Spectrogram preprocessor (zero per-call filterbank rebuilds).
pub struct RmvpePreproc {
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    /// Sparse per-mel-bin `(fft_bin, weight)` entries for fast O(N_FFT) projection.
    mel_filters: Vec<Vec<(usize, f32)>>,
    fft_buf: Vec<Complex<f32>>,
    mag_buf: Vec<f32>,
}

impl RmvpePreproc {
    pub fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(RMVPE_N_FFT);

        // Periodic Hann window matching `torch.hann_window(1024, periodic=True)`
        let window: Vec<f32> = (0..RMVPE_N_FFT)
            .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / RMVPE_N_FFT as f32).cos())
            .collect();

        // Librosa HTK mel filterbank with Slaney area normalization
        let n_bins = RMVPE_N_FFT / 2 + 1;
        let mel_min = hz_to_mel_htk(RMVPE_FMIN);
        let mel_max = hz_to_mel_htk(RMVPE_FMAX);
        let mut f_pts = Vec::with_capacity(RMVPE_N_MELS + 2);
        for i in 0..(RMVPE_N_MELS + 2) {
            let m = mel_min + (mel_max - mel_min) * (i as f32) / ((RMVPE_N_MELS + 1) as f32);
            f_pts.push(mel_to_hz_htk(m));
        }

        let mut mel_filters = Vec::with_capacity(RMVPE_N_MELS);
        for m in 0..RMVPE_N_MELS {
            let f_left = f_pts[m];
            let f_center = f_pts[m + 1];
            let f_right = f_pts[m + 2];
            let enorm = 2.0 / (f_right - f_left).max(1e-6);

            let mut sparse = Vec::new();
            for k in 0..n_bins {
                let freq = k as f32 * RMVPE_SR / RMVPE_N_FFT as f32;
                let lower = (freq - f_left) / (f_center - f_left).max(1e-6);
                let upper = (f_right - freq) / (f_right - f_center).max(1e-6);
                let w = lower.min(upper).max(0.0) * enorm;
                if w > 1e-8 {
                    sparse.push((k, w));
                }
            }
            mel_filters.push(sparse);
        }

        Self {
            fft,
            window,
            mel_filters,
            fft_buf: vec![Complex::new(0.0, 0.0); RMVPE_N_FFT],
            mag_buf: vec![0.0; n_bins],
        }
    }

    /// Computes RMVPE's `[1, 128, padded_t]` log-mel spectrogram (padded to a multiple of 32 frames).
    /// Returns `(original_frames, padded_frames, row_major_data)`.
    pub fn compute_log_mel(&mut self, audio_16k: &[f32]) -> (usize, usize, Vec<f32>) {
        let n = audio_16k.len();
        if n == 0 {
            return (0, 32, vec![-11.512925; RMVPE_N_MELS * 32]);
        }

        let pad = RMVPE_N_FFT / 2;
        let orig_frames = n / RMVPE_HOP + 1;
        let padded_frames = orig_frames.div_ceil(32) * 32;
        let mut mel = vec![0.0f32; RMVPE_N_MELS * padded_frames];

        for t in 0..orig_frames {
            let center = (t * RMVPE_HOP) as isize;
            for i in 0..RMVPE_N_FFT {
                let idx = reflect_index(center + i as isize - pad as isize, n);
                self.fft_buf[i] = Complex::new(audio_16k[idx] * self.window[i], 0.0);
            }
            self.fft.process(&mut self.fft_buf);

            for k in 0..self.mag_buf.len() {
                let c = self.fft_buf[k];
                self.mag_buf[k] = (c.re * c.re + c.im * c.im + 1e-9).sqrt();
            }

            for (m, filter) in self.mel_filters.iter().enumerate() {
                let mut acc = 0.0f32;
                for &(k, w) in filter {
                    acc += self.mag_buf[k] * w;
                }
                mel[m * padded_frames + t] = acc.max(1e-5).ln();
            }
        }

        // Reflect-pad the right edge up to a multiple of 32 for RMVPE's 5-level U-Net
        for t in orig_frames..padded_frames {
            let src_t = reflect_index(t as isize, orig_frames);
            for m in 0..RMVPE_N_MELS {
                mel[m * padded_frames + t] = mel[m * padded_frames + src_t];
            }
        }

        (orig_frames, padded_frames, mel)
    }
}

impl Default for RmvpePreproc {
    fn default() -> Self {
        Self::new()
    }
}

/// Decodes RMVPE's `[1, padded_frames, 360]` pitch salience output into Hz (`0.0` = unvoiced)
/// using the standard 9-bin local weighted average around each frame's peak.
pub fn decode_rmvpe_salience(salience: &[f32], orig_frames: usize, threshold: f32) -> Vec<f32> {
    let available = salience.len() / RMVPE_N_CLASS;
    let count = orig_frames.min(available);
    let mut f0 = Vec::with_capacity(count);

    for t in 0..count {
        let row = &salience[t * RMVPE_N_CLASS..(t + 1) * RMVPE_N_CLASS];
        let mut peak_bin = 0usize;
        let mut peak_val = 0.0f32;
        for (k, &v) in row.iter().enumerate() {
            if v > peak_val {
                peak_val = v;
                peak_bin = k;
            }
        }

        if peak_val < threshold {
            f0.push(0.0);
            continue;
        }

        let start = peak_bin.saturating_sub(4);
        let end = (peak_bin + 4).min(RMVPE_N_CLASS - 1);
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for (k, &v) in row[start..=end].iter().enumerate() {
            let bin = start + k;
            let cents = RMVPE_CENTS_BASE + RMVPE_CENTS_STEP * bin as f32;
            num += v * cents;
            den += v;
        }

        if den > 1e-8 {
            let cents = num / den;
            let hz = 10.0 * 2.0_f32.powf(cents / 1200.0);
            f0.push(if hz.is_finite() && hz >= 32.0 { hz } else { 0.0 });
        } else {
            f0.push(0.0);
        }
    }

    f0
}

/// Converts raw extracted `f0_hz` (at 10 ms hop) into RVC v2's exact `(pitch: Vec<i64>, pitchf: Vec<f32>)`
/// of length `num_frames`, transposed by `pitch_transpose_semitones`.
/// Uses `frame_offset` to sample `raw_f0` at exact ContentVec frame centers (1.25 frames for
/// center-padded RMVPE vs ContentVec's 400-sample valid-conv receptive field; 0.0 for pre-aligned MPM).
pub fn f0_hz_to_rvc_tensors_aligned(
    raw_f0: &[f32],
    num_frames: usize,
    pitch_transpose_semitones: f32,
    frame_offset: f32,
) -> (Vec<i64>, Vec<f32>) {
    let transpose_ratio = 2.0_f32.powf(pitch_transpose_semitones / 12.0);
    let f0_mel_min = 1127.0 * (1.0 + F0_MIN_HZ / 700.0).ln();
    let f0_mel_max = 1127.0 * (1.0 + F0_MAX_HZ / 700.0).ln();

    // Sample `raw_f0` at true 1:1 10 ms positions (no stretching/drift relative to ContentVec!)
    let mut aligned = vec![0.0f32; num_frames];
    if !raw_f0.is_empty() && num_frames > 0 {
        let last = raw_f0.len() - 1;
        for i in 0..num_frames {
            let pos = (i as f32 + frame_offset).clamp(0.0, last as f32);
            let i0 = (pos.floor() as usize).min(last);
            let i1 = (i0 + 1).min(last);
            let frac = pos - i0 as f32;
            let f0 = raw_f0[i0];
            let f1 = raw_f0[i1];
            aligned[i] = if f0 > 1.0 && f1 > 1.0 {
                f0 + (f1 - f0) * frac
            } else if frac < 0.5 {
                f0
            } else {
                f1
            };
        }
    }

    // 3-frame median despike for isolated single-frame octave jumps or 10 ms vowel dropouts.
    // Only bridge a 1-frame unvoiced gap when both neighbors are consistent (within ~4 semitones)
    // so short voiceless consonants ('t', 'p', 'k', 's') stay cleanly unvoiced.
    let mut smooth = aligned.clone();
    if num_frames >= 3 {
        for i in 1..(num_frames - 1) {
            let a = aligned[i - 1];
            let b = aligned[i];
            let c = aligned[i + 1];
            if a > 1.0 && c > 1.0 {
                if b <= 1.0 {
                    let ratio = (a / c).max(c / a);
                    if ratio < 1.26 {
                        smooth[i] = 0.5 * (a + c);
                    }
                } else {
                    let mut tri = [a, b, c];
                    tri.sort_by(|x, y| x.total_cmp(y));
                    smooth[i] = tri[1];
                }
            }
        }
    }

    let mut pitch = Vec::with_capacity(num_frames);
    let mut pitchf = Vec::with_capacity(num_frames);

    for &hz in &smooth {
        let shifted = if hz > 1.0 {
            let mut f = (hz * transpose_ratio).clamp(F0_MIN_HZ, F0_MAX_HZ);
            // Smooth soft-knee ceiling above 250 Hz on upward female conversion so
            // excited inflections or RMVPE high harmonics never sound squeaky/chipmunky.
            if pitch_transpose_semitones > 1.0 && f > 250.0 {
                f = 250.0 + 55.0 * ((f - 250.0) / 55.0).tanh();
            }
            f
        } else {
            0.0
        };
        pitchf.push(shifted);

        let coarse = if shifted > 1.0 {
            let mel = 1127.0 * (1.0 + shifted / 700.0).ln();
            let norm = (mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0;
            (norm.round() as i64).clamp(1, 255)
        } else {
            0
        };
        pitch.push(coarse);
    }

    (pitch, pitchf)
}

/// Backward-compatible wrapper using exact 1:1 alignment (0.0 offset).
pub fn f0_hz_to_rvc_tensors(
    raw_f0: &[f32],
    num_frames: usize,
    pitch_transpose_semitones: f32,
) -> (Vec<i64>, Vec<f32>) {
    f0_hz_to_rvc_tensors_aligned(raw_f0, num_frames, pitch_transpose_semitones, 0.0)
}

/// Computes the robust median voiced fundamental frequency (Hz) from collected F0 frames,
/// filtering out unvoiced zeros and extreme non-speech outliers.
pub fn median_voiced_f0(f0_samples: &[f32]) -> Option<f32> {
    let mut voiced: Vec<f32> = f0_samples
        .iter()
        .copied()
        .filter(|&hz| hz.is_finite() && (55.0..=500.0).contains(&hz))
        .collect();
    if voiced.len() < 12 {
        return None;
    }
    voiced.sort_by(|a, b| a.total_cmp(b));
    Some(voiced[voiced.len() / 2])
}

/// Computes the ideal semitone transpose from the user's median natural vocal pitch
/// to land smoothly in a natural conversational female range (~220 Hz), rounded to 0.5 st.
pub fn recommended_female_transpose(median_f0_hz: f32) -> f32 {
    let safe_f0 = median_f0_hz.clamp(65.0, 420.0);
    let raw_st = 12.0 * (TARGET_FEMALE_F0_HZ / safe_f0).log2();
    let clamped = raw_st.clamp(-4.0, 14.0);
    (clamped * 2.0).round() / 2.0
}

/// Pure-Rust ultra-fast McLeod Pitch Method (MPM / NSDF) pitch tracker for RVC v2.
/// Returns raw F0 in Hz centered at exact ContentVec upsampled frame positions (`160*t + 200`).
pub fn extract_mpm_f0_raw(audio_16k: &[f32], num_frames: usize) -> Vec<f32> {
    const SR: f32 = 16_000.0;
    const HOP: usize = 160; // 10 ms at 16 kHz
    const WIN: usize = 640; // 40 ms analysis window (covers down to 50 Hz cleanly)
    const CONTENTVEC_CENTER_OFFSET: usize = 200; // Half of ContentVec 400-sample conv receptive field

    let min_lag = (SR / F0_MAX_HZ).floor() as usize; // ~14
    let max_lag = ((SR / F0_MIN_HZ).ceil() as usize).min(WIN / 2); // 320
    let mut nsdf = vec![0.0f32; max_lag + 1];
    let mut raw = Vec::with_capacity(num_frames);

    for frame_idx in 0..num_frames {
        let center = frame_idx * HOP + CONTENTVEC_CENTER_OFFSET;
        let start = center.saturating_sub(WIN / 2);
        let end = (start + WIN).min(audio_16k.len());

        let raw_f0 = if end > start + max_lag + 4 {
            detect_mpm_f0(&audio_16k[start..end], SR, min_lag, max_lag, &mut nsdf)
        } else {
            0.0
        };
        raw.push(raw_f0);
    }

    raw
}

/// Pure-Rust ultra-fast McLeod Pitch Method (MPM / NSDF) pitch tracker returning RVC tensors.
pub fn extract_rvc_f0(
    audio_16k: &[f32],
    num_frames: usize,
    pitch_transpose_semitones: f32,
) -> (Vec<i64>, Vec<f32>) {
    let raw = extract_mpm_f0_raw(audio_16k, num_frames);
    f0_hz_to_rvc_tensors_aligned(&raw, num_frames, pitch_transpose_semitones, 0.0)
}

fn detect_mpm_f0(
    window: &[f32],
    sample_rate: f32,
    min_lag: usize,
    max_lag: usize,
    nsdf: &mut [f32],
) -> f32 {
    let n = window.len();
    // Skip only genuine silence (below ~ -62 dBFS RMS) so quiet mics still track pitch cleanly
    let energy: f32 = window.iter().map(|s| s * s).sum();
    if energy < 6e-7 * n as f32 {
        return 0.0;
    }

    let limit = max_lag.min(n - 2);
    for tau in min_lag..=limit {
        let len = n - tau;
        let mut acf = 0.0f32;
        let mut m = 0.0f32;
        for i in 0..len {
            let a = window[i];
            let b = window[i + tau];
            acf += a * b;
            m += a * a + b * b;
        }
        nsdf[tau] = if m > 1e-12 { (2.0 * acf) / m } else { 0.0 };
    }

    // Find key maxima after the first positive-going zero crossing
    let mut peaks: [(usize, f32); 8] = [(0, 0.0); 8];
    let mut peak_count = 0usize;
    let mut passed_zero = false;
    let mut cur_best_tau = 0usize;
    let mut cur_best_val = 0.0f32;

    for tau in min_lag..=limit {
        let v = nsdf[tau];
        if !passed_zero {
            if v <= 0.0 {
                passed_zero = true;
            }
            continue;
        }
        if v > 0.0 {
            if v > cur_best_val {
                cur_best_val = v;
                cur_best_tau = tau;
            }
        } else if cur_best_tau > 0 {
            if peak_count < peaks.len() {
                peaks[peak_count] = (cur_best_tau, cur_best_val);
                peak_count += 1;
            }
            cur_best_tau = 0;
            cur_best_val = 0.0;
        }
    }
    if cur_best_tau > 0 && peak_count < peaks.len() {
        peaks[peak_count] = (cur_best_tau, cur_best_val);
        peak_count += 1;
    }

    if peak_count == 0 {
        return 0.0;
    }

    let max_val = peaks[..peak_count]
        .iter()
        .map(|p| p.1)
        .fold(0.0f32, f32::max);
    // Slightly stricter periodicity threshold (0.44) prevents unvoiced fricatives from buzzing
    if max_val < 0.44 {
        return 0.0; // Unvoiced consonant / noise
    }

    let threshold = max_val * 0.82;
    let &(best_tau, _) = peaks[..peak_count]
        .iter()
        .find(|p| p.1 >= threshold)
        .unwrap_or(&peaks[0]);

    // Parabolic interpolation for sub-sample frequency precision
    let refined_tau = if best_tau > min_lag && best_tau < limit {
        let y0 = nsdf[best_tau - 1];
        let y1 = nsdf[best_tau];
        let y2 = nsdf[best_tau + 1];
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-6 {
            best_tau as f32 + 0.5 * (y0 - y2) / denom
        } else {
            best_tau as f32
        }
    } else {
        best_tau as f32
    };

    if refined_tau > 1.0 {
        sample_rate / refined_tau
    } else {
        0.0
    }
}

#[inline]
fn hz_to_mel_htk(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

#[inline]
fn mel_to_hz_htk(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}

#[inline]
fn reflect_index(mut idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let last = (len - 1) as isize;
    while idx < 0 || idx > last {
        if idx < 0 {
            idx = -idx;
        } else if idx > last {
            idx = 2 * last - idx;
        }
    }
    idx as usize
}
