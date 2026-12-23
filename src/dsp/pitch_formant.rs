use rustfft::{Fft, FftPlanner, num_complex::Complex};
use std::f32::consts::PI;
use std::sync::Arc;

const FFT_SIZE: usize = 1024;
const HALF_BINS: usize = FFT_SIZE / 2 + 1;
const HOP_SIZE: usize = 256; // 4x overlap -> 5.33 ms step at 48 kHz
const RING_SIZE: usize = FFT_SIZE * 4;
const RING_MASK: usize = RING_SIZE - 1;

/// Pure-Rust real-time STFT phase vocoder with cepstral formant envelope warping
/// and harmonic sub-octave synthesis. All FFT scratch buffers and delay rings are
/// pre-allocated in `new()` so `process_block` performs zero heap allocations.
pub struct PitchFormantShifter {
    fft: Arc<dyn Fft<f32>>,
    ifft: Arc<dyn Fft<f32>>,

    // Pre-allocated I/O rings (power-of-two size for bitmask wrap)
    in_ring: Box<[f32; RING_SIZE]>,
    in_write: usize,
    in_read: usize,
    in_available: usize,

    out_ring: Box<[f32; RING_SIZE]>,
    out_write: usize,
    out_read: usize,
    out_available: usize,

    // Analysis & synthesis pre-allocated buffers
    window: Box<[f32; FFT_SIZE]>,
    fft_buf: Box<[Complex<f32>; FFT_SIZE]>,
    fft_scratch: Box<[Complex<f32>]>,
    ifft_scratch: Box<[Complex<f32>]>,

    prev_phase: Box<[f32; HALF_BINS]>,
    sum_phase: Box<[f32; HALF_BINS]>,
    mag: Box<[f32; HALF_BINS]>,
    true_freq: Box<[f32; HALF_BINS]>,

    syn_mag: Box<[f32; HALF_BINS]>,
    syn_freq: Box<[f32; HALF_BINS]>,

    // Cepstral formant envelope buffers
    cepstrum_buf: Box<[Complex<f32>; FFT_SIZE]>,
    env: Box<[f32; HALF_BINS]>,

    // Warm-up state for clean bypass transition
    was_active: bool,
}

impl PitchFormantShifter {
    pub fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(FFT_SIZE);
        let ifft = planner.plan_fft_inverse(FFT_SIZE);
        let fft_scratch_len = fft.get_inplace_scratch_len();
        let ifft_scratch_len = ifft.get_inplace_scratch_len();

        let mut window = Box::new([0.0f32; FFT_SIZE]);
        for (i, w) in window.iter_mut().enumerate() {
            *w = 0.5 - 0.5 * (2.0 * PI * i as f32 / FFT_SIZE as f32).cos();
        }

        Self {
            fft,
            ifft,
            in_ring: Box::new([0.0; RING_SIZE]),
            in_write: 0,
            in_read: 0,
            in_available: 0,
            out_ring: Box::new([0.0; RING_SIZE]),
            out_write: 0,
            out_read: 0,
            out_available: 0,
            window,
            fft_buf: Box::new([Complex::new(0.0, 0.0); FFT_SIZE]),
            fft_scratch: vec![Complex::new(0.0, 0.0); fft_scratch_len].into_boxed_slice(),
            ifft_scratch: vec![Complex::new(0.0, 0.0); ifft_scratch_len].into_boxed_slice(),
            prev_phase: Box::new([0.0; HALF_BINS]),
            sum_phase: Box::new([0.0; HALF_BINS]),
            mag: Box::new([0.0; HALF_BINS]),
            true_freq: Box::new([0.0; HALF_BINS]),
            syn_mag: Box::new([0.0; HALF_BINS]),
            syn_freq: Box::new([0.0; HALF_BINS]),
            cepstrum_buf: Box::new([Complex::new(0.0, 0.0); FFT_SIZE]),
            env: Box::new([1.0; HALF_BINS]),
            was_active: false,
        }
    }

    pub fn reset(&mut self) {
        self.in_ring.fill(0.0);
        self.out_ring.fill(0.0);
        self.in_write = 0;
        self.in_read = 0;
        self.in_available = 0;
        self.out_write = 0;
        self.out_read = 0;
        self.out_available = 0;
        self.prev_phase.fill(0.0);
        self.sum_phase.fill(0.0);
        self.was_active = false;
    }

    /// Processes `buf` in-place. Zero-latency passthrough when pitch/formant/sub are neutral.
    pub fn process_in_place(
        &mut self,
        buf: &mut [f32],
        pitch_semitones: f32,
        formant_shift: f32,
        sub_octave_mix: f32,
    ) {
        let active = pitch_semitones.abs() > 0.04
            || formant_shift.abs() > 0.01
            || sub_octave_mix > 0.01;

        if !active {
            if self.was_active {
                self.reset();
            }
            return;
        }

        if !self.was_active {
            // Prime with one window of silence so the first frame aligns cleanly.
            self.reset();
            self.in_write = FFT_SIZE - HOP_SIZE;
            self.in_available = FFT_SIZE - HOP_SIZE;
            self.was_active = true;
        }

        let pitch_ratio = 2.0_f32.powf(pitch_semitones / 12.0);
        // Formant ratio > 1.0 shifts vocal-tract resonances UP (kid/girl),
        // < 1.0 shifts vocal-tract resonances DOWN (deep/giant).
        let formant_ratio = (1.0 + formant_shift).clamp(0.60, 1.50);

        for sample in buf.iter_mut() {
            self.in_ring[self.in_write] = *sample;
            self.in_write = (self.in_write + 1) & RING_MASK;
            self.in_available += 1;

            if self.in_available >= FFT_SIZE {
                self.process_frame(pitch_ratio, formant_ratio, sub_octave_mix);
                self.in_read = (self.in_read + HOP_SIZE) & RING_MASK;
                self.in_available -= HOP_SIZE;
            }

            if self.out_available > 0 {
                let y = self.out_ring[self.out_read];
                self.out_ring[self.out_read] = 0.0;
                self.out_read = (self.out_read + 1) & RING_MASK;
                self.out_available -= 1;
                *sample = y;
            } else {
                *sample = 0.0;
            }
        }
    }

    fn process_frame(&mut self, pitch_ratio: f32, formant_ratio: f32, sub_octave_mix: f32) {
        // 1. Windowed analysis frame -> FFT
        for i in 0..FFT_SIZE {
            let s = self.in_ring[(self.in_read + i) & RING_MASK];
            self.fft_buf[i] = Complex::new(s * self.window[i], 0.0);
        }
        self.fft
            .process_with_scratch(&mut self.fft_buf[..], &mut self.fft_scratch);

        // 2. Magnitude & instantaneous frequency extraction
        let expected_phase_step = 2.0 * PI * HOP_SIZE as f32 / FFT_SIZE as f32;
        let bin_scale = FFT_SIZE as f32 / (2.0 * PI * HOP_SIZE as f32);

        for k in 0..HALF_BINS {
            let c = self.fft_buf[k];
            let m = c.norm();
            let phase = c.im.atan2(c.re);

            let mut delta = phase - self.prev_phase[k] - k as f32 * expected_phase_step;
            self.prev_phase[k] = phase;

            // Wrap delta phase into [-PI, PI]
            delta -= (delta / (2.0 * PI)).round() * 2.0 * PI;
            let bin_dev = delta * bin_scale;

            self.mag[k] = m;
            self.true_freq[k] = k as f32 + bin_dev;
        }

        // 3. Voiced/Unvoiced Consonant Detector:
        // Sibilants ('s', 'sh', 'f', 't') have most energy above 3.5 kHz and high
        // spectral flatness; shifting them upward causes harsh "chipmunk" lisping.
        // We smoothly blend pitch shifting down on unvoiced fricatives while keeping
        // full formant/pitch shifting on voiced vowels!
        let mut low_e = 1e-12f32;
        let mut high_e = 1e-12f32;
        // 3.5 kHz at 48 kHz / 1024 FFT is bin ~75
        for k in 2..75 {
            low_e += self.mag[k] * self.mag[k];
        }
        for k in 75..(HALF_BINS - 1) {
            high_e += self.mag[k] * self.mag[k];
        }
        let high_ratio = high_e / (low_e + high_e);
        // 1.0 = clearly voiced vowel, 0.0 = unvoiced consonant ('s'/'t'/'f')
        let voicedness = (1.0 - ((high_ratio - 0.35) * 3.0)).clamp(0.0, 1.0);
        let eff_pitch = 1.0 + (pitch_ratio - 1.0) * (0.25 + 0.75 * voicedness);
        let eff_formant = 1.0 + (formant_ratio - 1.0) * (0.35 + 0.65 * voicedness);

        // 4. Extract smooth vocal-tract spectral envelope via real cepstrum liftering.
        // Future Rafi: keeping lifter cutoff around 26 quefrency bins cleanly separates
        // human vocal formants from F0 harmonics at 48 kHz / 1024 FFT 23/12/2026 14:16
        let use_formant = (eff_formant - eff_pitch).abs() > 0.02 || (eff_formant - 1.0).abs() > 0.01;
        if use_formant {
            self.compute_cepstral_envelope();
        }

        // 5. Resample harmonic excitation by eff_pitch with peak-guided frequency tracking
        self.syn_mag.fill(0.0);
        self.syn_freq.fill(0.0);

        for k in 1..(HALF_BINS - 1) {
            let dst_f = k as f32 * eff_pitch;
            let dst = dst_f.round() as usize;
            if dst > 0 && dst < HALF_BINS - 1 {
                let m = self.mag[k];
                if m > self.syn_mag[dst] {
                    self.syn_freq[dst] = self.true_freq[k] * eff_pitch;
                }
                self.syn_mag[dst] += m;
            }
        }
        self.syn_mag[0] = self.mag[0];

        // 6. Apply formant envelope warping (remove shifted source envelope, imprint warped envelope)
        if use_formant {
            for k in 1..(HALF_BINS - 1) {
                let src_for_pitch = ((k as f32) / eff_pitch).clamp(0.0, (HALF_BINS - 1) as f32);
                let src_for_formant = ((k as f32) / eff_formant).clamp(0.0, (HALF_BINS - 1) as f32);

                let old_env = sample_linear(&self.env[..], src_for_pitch).max(1e-5);
                let new_env = sample_linear(&self.env[..], src_for_formant).max(1e-5);
                let correction = (new_env / old_env).clamp(0.20, 4.5);
                self.syn_mag[k] *= correction;
            }
        }

        // 7. Optional sub-octave reinforcement for Deep Giant / Demon presets
        if sub_octave_mix > 0.01 {
            let sub_gain = sub_octave_mix * 0.65;
            for k in 1..(HALF_BINS / 2) {
                let src = k * 2;
                let added = self.mag[src] * sub_gain;
                if added > self.syn_mag[k] * 0.35 && self.syn_freq[k] == 0.0 {
                    self.syn_freq[k] = self.true_freq[src] * 0.5;
                }
                self.syn_mag[k] += added;
            }
        }

        // 8. Identity Phase-Locking (Laroche & Dolson): lock neighboring side-bins to the
        // phase of local spectral peaks to eliminate metallic/phasiness on Girl & Kid voices!
        for k in 0..HALF_BINS {
            let freq = if self.syn_freq[k] > 0.0 {
                self.syn_freq[k]
            } else {
                k as f32
            };
            self.sum_phase[k] += freq * expected_phase_step;
            if self.sum_phase[k] > 1_000.0 * PI || self.sum_phase[k] < -1_000.0 * PI {
                self.sum_phase[k] = self.sum_phase[k].rem_euclid(2.0 * PI);
            }
        }

        for k in 2..(HALF_BINS - 2) {
            let is_peak = self.syn_mag[k] >= self.syn_mag[k - 1]
                && self.syn_mag[k] >= self.syn_mag[k + 1]
                && self.syn_mag[k] > 1e-4;
            if is_peak {
                let peak_phase = self.sum_phase[k];
                // Lock immediate sidebins cleanly to the peak's phase coherence
                self.sum_phase[k - 1] = peak_phase;
                self.sum_phase[k + 1] = peak_phase;
            }
        }

        for k in 0..HALF_BINS {
            let m = self.syn_mag[k];
            let p = self.sum_phase[k];
            self.fft_buf[k] = Complex::new(m * p.cos(), m * p.sin());
        }

        // Mirror conjugate symmetry for real-valued time-domain signal
        for k in 1..(HALF_BINS - 1) {
            self.fft_buf[FFT_SIZE - k] = self.fft_buf[k].conj();
        }
        self.fft_buf[0].im = 0.0;
        self.fft_buf[HALF_BINS - 1].im = 0.0;

        self.ifft
            .process_with_scratch(&mut self.fft_buf[..], &mut self.ifft_scratch);

        // 8. Overlap-add with unity-gain Hann normalization (4x overlap sum(w^2) = 1.5)
        let norm = 1.0 / (FFT_SIZE as f32 * 1.5);
        for i in 0..FFT_SIZE {
            let idx = (self.out_write + i) & RING_MASK;
            let sample = self.fft_buf[i].re * self.window[i] * norm;
            self.out_ring[idx] += if sample.is_finite() { sample } else { 0.0 };
        }
        self.out_write = (self.out_write + HOP_SIZE) & RING_MASK;
        self.out_available += HOP_SIZE;
    }

    fn compute_cepstral_envelope(&mut self) {
        for k in 0..HALF_BINS {
            let log_m = self.mag[k].max(1e-6).ln();
            self.cepstrum_buf[k] = Complex::new(log_m, 0.0);
        }
        for k in 1..(HALF_BINS - 1) {
            self.cepstrum_buf[FFT_SIZE - k] = self.cepstrum_buf[k];
        }

        self.ifft
            .process_with_scratch(&mut self.cepstrum_buf[..], &mut self.ifft_scratch);

        // Low-time liftering with smooth raised-cosine rolloff (quefrencies 18..28)
        let low = 18usize;
        let high = 28usize;
        let inv_n = 1.0 / FFT_SIZE as f32;
        self.cepstrum_buf[0] *= inv_n;
        for q in 1..(FFT_SIZE / 2) {
            let gain = if q <= low {
                1.0
            } else if q < high {
                let t = (q - low) as f32 / (high - low) as f32;
                0.5 * (1.0 + (PI * t).cos())
            } else {
                0.0
            };
            let scaled = gain * inv_n;
            self.cepstrum_buf[q] *= scaled;
            self.cepstrum_buf[FFT_SIZE - q] *= scaled;
        }
        self.cepstrum_buf[FFT_SIZE / 2] = Complex::new(0.0, 0.0);

        self.fft
            .process_with_scratch(&mut self.cepstrum_buf[..], &mut self.fft_scratch);

        for k in 0..HALF_BINS {
            self.env[k] = self.cepstrum_buf[k].re.clamp(-14.0, 14.0).exp();
        }
    }
}

impl Default for PitchFormantShifter {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn sample_linear(slice: &[f32], pos: f32) -> f32 {
    let max_idx = slice.len() - 1;
    let i0 = (pos.floor() as usize).min(max_idx);
    let i1 = (i0 + 1).min(max_idx);
    let frac = pos - i0 as f32;
    slice[i0] + (slice[i1] - slice[i0]) * frac
}
