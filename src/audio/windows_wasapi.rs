//! Windows WASAPI audio backend powered by `cpal`, with automatic VB-Cable
//! virtual audio cable detection and dedicated lock-free DSP + Hear Myself routing.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{Device, SampleFormat, Stream, StreamConfig};
use rtrb::RingBuffer;
use tracing::{info, warn};

use crate::audio::{AudioDeviceInfo, AudioDeviceList, AudioRoutingConfig, SharedAudioState};
use crate::dsp::{FRAME_SIZE, SAMPLE_RATE_U32, VoicePipeline};

const RING_CAPACITY: usize = FRAME_SIZE * 16;

/// Lock-free fractional-phase linear resampler for non-48 kHz WASAPI input devices
/// (e.g. 44.1 kHz USB mics or 16 kHz Bluetooth headsets).
struct InputResampler {
    step: f64,
    phase: f64,
    prev: f32,
    initialized: bool,
}

impl InputResampler {
    fn new(in_rate: u32) -> Self {
        Self {
            step: in_rate as f64 / SAMPLE_RATE_U32 as f64,
            phase: 0.0,
            prev: 0.0,
            initialized: false,
        }
    }

    #[inline]
    fn push_sample(&mut self, cur: f32, tx: &mut rtrb::Producer<f32>, shared: &SharedAudioState) {
        if (self.step - 1.0).abs() < 1e-4 {
            if tx.push(cur).is_err() {
                shared.xruns.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        if !self.initialized {
            self.prev = cur;
            self.initialized = true;
            if tx.push(cur).is_err() {
                shared.xruns.fetch_add(1, Ordering::Relaxed);
            }
            return;
        }
        while self.phase < 1.0 {
            let out = self.prev + (cur - self.prev) * self.phase as f32;
            if tx.push(out).is_err() {
                shared.xruns.fetch_add(1, Ordering::Relaxed);
            }
            self.phase += self.step;
        }
        self.phase -= 1.0;
        self.prev = cur;
    }
}

/// Lock-free fractional-phase linear resampler for non-48 kHz WASAPI output devices
/// (e.g. 44.1 kHz headphones/speakers so Hear Myself stays at exact 1:1 speed and pitch).
struct OutputResampler {
    step: f64,
    phase: f64,
    prev: f32,
    cur: f32,
    initialized: bool,
}

impl OutputResampler {
    fn new(out_rate: u32) -> Self {
        Self {
            step: SAMPLE_RATE_U32 as f64 / out_rate.max(8_000) as f64,
            phase: 0.0,
            prev: 0.0,
            cur: 0.0,
            initialized: false,
        }
    }

    #[inline]
    fn next_sample(&mut self, rx: &mut rtrb::Consumer<f32>) -> f32 {
        if (self.step - 1.0).abs() < 1e-4 {
            return rx.pop().unwrap_or(0.0);
        }
        if !self.initialized {
            self.prev = rx.pop().unwrap_or(0.0);
            self.cur = rx.pop().unwrap_or(self.prev);
            self.initialized = true;
        }
        let out = self.prev + (self.cur - self.prev) * self.phase as f32;
        self.phase += self.step;
        while self.phase >= 1.0 {
            self.phase -= 1.0;
            self.prev = self.cur;
            self.cur = rx.pop().unwrap_or(0.0);
        }
        out
    }
}

fn is_vb_cable_name(name: &str) -> bool {
    let l = name.to_lowercase();
    l.contains("cable input")
        || l.contains("vb-audio")
        || l.contains("virtual cable")
        || l.contains("voicecover")
}

fn device_name(d: &Device) -> Option<String> {
    d.description().ok().map(|desc| desc.name().to_string())
}

pub fn enumerate_devices() -> AudioDeviceList {
    let host = cpal::default_host();
    let default_in = host
        .default_input_device()
        .and_then(|d| device_name(&d))
        .unwrap_or_default();
    let default_out = host
        .default_output_device()
        .and_then(|d| device_name(&d))
        .unwrap_or_default();

    let mut inputs = Vec::new();
    if let Ok(devs) = host.input_devices() {
        for d in devs {
            if let Some(name) = device_name(&d) {
                let lower = name.to_lowercase();
                let is_virtual = lower.contains("cable output")
                    || lower.contains("vb-audio")
                    || lower.contains("virtual");
                inputs.push(AudioDeviceInfo {
                    is_default: name == default_in,
                    id: name.clone(),
                    name,
                    is_virtual,
                    is_vb_cable: lower.contains("cable output"),
                    is_monitor: false,
                    is_speaker_like: false,
                });
            }
        }
    }

    let mut all_outputs = Vec::new();
    if let Ok(devs) = host.output_devices() {
        for d in devs {
            if let Some(name) = device_name(&d) {
                let lower = name.to_lowercase();
                let is_vb = is_vb_cable_name(&name);
                let is_speaker_like = lower.contains("speaker") || lower.contains("realtek");
                all_outputs.push(AudioDeviceInfo {
                    is_default: name == default_out,
                    id: name.clone(),
                    name,
                    is_virtual: is_vb,
                    is_vb_cable: is_vb,
                    is_monitor: false,
                    is_speaker_like,
                });
            }
        }
    }

    let vb_cable_detected = all_outputs.iter().any(|d| d.is_vb_cable);
    let monitor_outputs = all_outputs
        .iter()
        .filter(|d| !d.is_vb_cable)
        .cloned()
        .collect();

    AudioDeviceList {
        inputs,
        virtual_outputs: all_outputs,
        monitor_outputs,
        vb_cable_detected,
    }
}

pub struct WindowsWasapiBackend {
    shared: Arc<SharedAudioState>,
    stop_flag: Arc<AtomicBool>,
    dsp_thread: Option<JoinHandle<()>>,
    _streams: Vec<Stream>,
    active_input: Option<String>,
    active_virtual_out: Option<String>,
    active_monitor: Option<String>,
}

impl WindowsWasapiBackend {
    pub fn start(shared: Arc<SharedAudioState>, routing: AudioRoutingConfig) -> Result<Self> {
        let mut backend = Self {
            shared,
            stop_flag: Arc::new(AtomicBool::new(false)),
            dsp_thread: None,
            _streams: Vec::new(),
            active_input: None,
            active_virtual_out: None,
            active_monitor: None,
        };
        backend.reconfigure(routing)?;
        Ok(backend)
    }

    pub fn active_input_id(&self) -> Option<String> {
        self.active_input.clone()
    }

    pub fn active_monitor_id(&self) -> Option<String> {
        self.active_monitor.clone()
    }

    pub fn active_virtual_output_id(&self) -> Option<String> {
        self.active_virtual_out.clone()
    }

    pub fn virtual_mic_display_name(&self) -> String {
        self.active_virtual_out
            .clone()
            .unwrap_or_else(|| "VB-Cable Input (Not Detected)".to_string())
    }

    pub fn set_auto_default_mic(&mut self, _enabled: bool) {
        // On Windows, users select "CABLE Output (VB-Audio Virtual Cable)" in Discord/Windows Sound Settings.
    }

    pub fn reconfigure(&mut self, routing: AudioRoutingConfig) -> Result<()> {
        self.shutdown();

        let host = cpal::default_host();
        let devices = enumerate_devices();

        let input_id = routing
            .input_device_id
            .filter(|id| devices.inputs.iter().any(|d| &d.id == id))
            .or_else(|| devices.preferred_hardware_input().map(|d| d.id.clone()));

        let vout_id = routing
            .virtual_output_device_id
            .filter(|id| devices.virtual_outputs.iter().any(|d| &d.id == id))
            .or_else(|| devices.preferred_virtual_output().map(|d| d.id.clone()));

        let mon_id = routing
            .monitor_output_device_id
            .filter(|id| devices.monitor_outputs.iter().any(|d| &d.id == id))
            .or_else(|| devices.preferred_monitor_output().map(|d| d.id.clone()));

        self.active_input = input_id.clone();
        self.active_virtual_out = vout_id.clone();
        self.active_monitor = mon_id.clone();

        let stop = Arc::new(AtomicBool::new(false));
        self.stop_flag = stop.clone();

        let (mut cap_tx, mut cap_rx) = RingBuffer::<f32>::new(RING_CAPACITY);
        let (mut far_tx, mut far_rx) = RingBuffer::<f32>::new(RING_CAPACITY);
        let (mut vmic_tx, mut vmic_rx) = RingBuffer::<f32>::new(RING_CAPACITY);
        let (mut mon_tx, mut mon_rx) = RingBuffer::<f32>::new(RING_CAPACITY);

        let mut streams = Vec::new();

        // 1. Input Capture Stream
        if let Some(in_dev) = find_input_device(&host, input_id.as_deref()) {
            let cfg = in_dev.default_input_config()?;
            let channels = cfg.channels() as usize;
            let in_rate = cfg.sample_rate();
            let stream_cfg: StreamConfig = cfg.clone().into();
            let shared = self.shared.clone();
            let mut resampler = InputResampler::new(in_rate);

            let stream = match cfg.sample_format() {
                SampleFormat::F32 => in_dev.build_input_stream(
                    stream_cfg,
                    move |data: &[f32], _| {
                        let ch = channels.max(1);
                        for frame in data.chunks(ch) {
                            let mono = frame.iter().copied().sum::<f32>() / ch as f32;
                            resampler.push_sample(mono, &mut cap_tx, &shared);
                        }
                    },
                    move |err| warn!("WASAPI input stream error: {err}"),
                    None,
                )?,
                SampleFormat::I16 => in_dev.build_input_stream(
                    stream_cfg,
                    move |data: &[i16], _| {
                        let ch = channels.max(1);
                        for frame in data.chunks(ch) {
                            let mono = frame.iter().map(|&s| s as f32 / 32768.0).sum::<f32>()
                                / ch as f32;
                            resampler.push_sample(mono, &mut cap_tx, &shared);
                        }
                    },
                    move |err| warn!("WASAPI input stream error: {err}"),
                    None,
                )?,
                other => return Err(anyhow!("Unsupported input sample format: {other:?}")),
            };
            stream.play()?;
            streams.push(stream);
            info!(rate = in_rate, channels, "Opened WASAPI input stream on {:?}", input_id);
        }

        // 2. Virtual Mic Output Stream (VB-Cable Input)
        let mut has_vmic_stream = false;
        if let Some(out_dev) = find_output_device(&host, vout_id.as_deref()) {
            if let Ok(cfg) = out_dev.default_output_config() {
                let channels = cfg.channels() as usize;
                let out_rate = cfg.sample_rate();
                let stream_cfg: StreamConfig = cfg.clone().into();
                let mut resampler = OutputResampler::new(out_rate);
                if cfg.sample_format() == SampleFormat::F32 {
                    if let Ok(stream) = out_dev.build_output_stream(
                        stream_cfg,
                        move |data: &mut [f32], _| {
                            for frame in data.chunks_mut(channels) {
                                let s = resampler.next_sample(&mut vmic_rx);
                                for ch in frame.iter_mut() {
                                    *ch = s;
                                }
                            }
                        },
                        move |err| warn!("WASAPI virtual output stream error: {err}"),
                        None,
                    ) {
                        if stream.play().is_ok() {
                            streams.push(stream);
                            has_vmic_stream = true;
                            info!(rate = out_rate, channels, "Opened WASAPI virtual output on {:?}", vout_id);
                        }
                    }
                }
            }
        }

        self.shared
            .virtual_mic_active
            .store(has_vmic_stream && devices.vb_cable_detected, Ordering::Relaxed);

        // 3. Hear Myself Monitor Output Stream (writes silence when Hear Myself is OFF)
        if let Some(mon_dev) = find_output_device(&host, mon_id.as_deref()) {
            if let Ok(cfg) = mon_dev.default_output_config() {
                let channels = cfg.channels() as usize;
                let mon_rate = cfg.sample_rate();
                let stream_cfg: StreamConfig = cfg.clone().into();
                let shared = self.shared.clone();
                let mut resampler = OutputResampler::new(mon_rate);
                if cfg.sample_format() == SampleFormat::F32 {
                    if let Ok(stream) = mon_dev.build_output_stream(
                        stream_cfg,
                        move |data: &mut [f32], _| {
                            let active = shared.hear_myself.load(Ordering::Relaxed);
                            let vol = shared.monitor_volume();
                            for frame in data.chunks_mut(channels) {
                                let raw = resampler.next_sample(&mut mon_rx);
                                let s = if active {
                                    (raw * vol).clamp(-0.98, 0.98)
                                } else {
                                    0.0
                                };
                                for ch in frame.iter_mut() {
                                    *ch = s;
                                }
                            }
                        },
                        move |err| warn!("WASAPI monitor stream error: {err}"),
                        None,
                    ) {
                        if stream.play().is_ok() {
                            streams.push(stream);
                            info!(rate = mon_rate, channels, "Opened WASAPI monitor stream on {:?}", mon_id);
                        }
                    }
                }
            }
        }

        // 3b. WASAPI Speaker Loopback Stream for Acoustic Echo Cancellation (AEC)
        // Captures system speaker output (e.g. Discord friends on laptop speakers) so
        // `AcousticEchoCanceller` can remove speaker echo BEFORE RNNoise & RVC AI.
        let mut has_loopback_stream = false;
        if let Some(lb_dev) = find_output_device(&host, mon_id.as_deref()) {
            let lb_name = device_name(&lb_dev).unwrap_or_default();
            if !is_vb_cable_name(&lb_name) {
                if let Ok(cfg) = lb_dev.default_output_config() {
                    let channels = cfg.channels() as usize;
                    let lb_rate = cfg.sample_rate();
                    let stream_cfg: StreamConfig = cfg.clone().into();
                    let shared = self.shared.clone();
                    let mut resampler = InputResampler::new(lb_rate);
                    let lb_stream = match cfg.sample_format() {
                        SampleFormat::F32 => lb_dev.build_input_stream(
                            stream_cfg,
                            move |data: &[f32], _| {
                                let ch = channels.max(1);
                                for frame in data.chunks(ch) {
                                    let mono = frame.iter().copied().sum::<f32>() / ch as f32;
                                    resampler.push_sample(mono, &mut far_tx, &shared);
                                }
                            },
                            move |err| warn!("WASAPI loopback AEC stream error: {err}"),
                            None,
                        ),
                        SampleFormat::I16 => lb_dev.build_input_stream(
                            stream_cfg,
                            move |data: &[i16], _| {
                                let ch = channels.max(1);
                                for frame in data.chunks(ch) {
                                    let mono = frame
                                        .iter()
                                        .map(|&s| s as f32 / 32768.0)
                                        .sum::<f32>()
                                        / ch as f32;
                                    resampler.push_sample(mono, &mut far_tx, &shared);
                                }
                            },
                            move |err| warn!("WASAPI loopback AEC stream error: {err}"),
                            None,
                        ),
                        other => Err(cpal::Error::with_message(
                            cpal::ErrorKind::UnsupportedConfig,
                            format!("Unsupported loopback format: {other:?}"),
                        )),
                    };
                    if let Ok(stream) = lb_stream {
                        if stream.play().is_ok() {
                            streams.push(stream);
                            has_loopback_stream = true;
                            info!(
                                rate = lb_rate,
                                channels,
                                device = %lb_name,
                                "Opened WASAPI speaker loopback stream for AEC"
                            );
                        }
                    }
                }
            }
        }

        // 4. Real-Time DSP Thread
        let shared = self.shared.clone();
        let stop_clone = stop.clone();
        let dsp_thread = thread::Builder::new()
            .name("vc-dsp".into())
            .spawn(move || {
                crate::dsp::enable_realtime_ftz_daz();
                let (_ai_worker, mut ai_bridge) =
                    crate::ai::worker::AiWorkerHandle::spawn(shared.ai.clone());
                let mut pipeline = VoicePipeline::new();
                let mut aec = crate::dsp::aec::AcousticEchoCanceller::new();
                let mut aec_was_enabled = false;
                let mut frame = [0.0f32; FRAME_SIZE];
                let mut far_frame = [0.0f32; FRAME_SIZE];

                while !stop_clone.load(Ordering::Relaxed) {
                    if cap_rx.slots() < FRAME_SIZE {
                        thread::sleep(Duration::from_millis(2));
                        continue;
                    }
                    while cap_rx.slots() > FRAME_SIZE * 3 {
                        if let Ok(chunk) = cap_rx.read_chunk(FRAME_SIZE) {
                            chunk.commit_all();
                        } else {
                            break;
                        }
                    }
                    if let Ok(chunk) = cap_rx.read_chunk(FRAME_SIZE) {
                        let (s1, s2) = chunk.as_slices();
                        let n1 = s1.len();
                        frame[..n1].copy_from_slice(s1);
                        if !s2.is_empty() {
                            frame[n1..].copy_from_slice(s2);
                        }
                        chunk.commit_all();
                    }

                    // Drain matching speaker loopback frame (or zeros when speakers are silent)
                    far_frame.fill(0.0);
                    if has_loopback_stream {
                        while far_rx.slots() > FRAME_SIZE * 3 {
                            if let Ok(chunk) = far_rx.read_chunk(FRAME_SIZE) {
                                chunk.commit_all();
                            } else {
                                break;
                            }
                        }
                        if far_rx.slots() >= FRAME_SIZE {
                            if let Ok(chunk) = far_rx.read_chunk(FRAME_SIZE) {
                                let (s1, s2) = chunk.as_slices();
                                let n1 = s1.len();
                                far_frame[..n1].copy_from_slice(s1);
                                if !s2.is_empty() {
                                    far_frame[n1..].copy_from_slice(s2);
                                }
                                chunk.commit_all();
                            }
                        }
                    }

                    let preamp = shared.preamp.load();
                    let params = shared.dsp_params.load();

                    // Run Acoustic Echo Cancellation BEFORE RNNoise & RVC AI so speaker bleed
                    // from Discord friends is stripped before voice conversion ever sees it.
                    if has_loopback_stream && preamp.echo_cancel_enabled {
                        aec.process_frame(&mut frame, &far_frame);
                        aec_was_enabled = true;
                    } else if aec_was_enabled {
                        aec.reset();
                        aec_was_enabled = false;
                    }

                    let metrics = if preamp.voice_changer_enabled
                        && !preamp.mic_muted
                        && shared.ai.is_ai_requested()
                    {
                        // Keep the user's Noise Gate active with a gentle -4 dB margin in AI mode
                        // so soft consonants pass cleanly while speaker bleed & room hiss below
                        // threshold are never 4.5x amplified into RVC.
                        let mut clean_preamp = (**preamp).clone();
                        clean_preamp.voice_changer_enabled = false;
                        clean_preamp.noise_gate_enabled = preamp.noise_gate_enabled;
                        clean_preamp.noise_gate_threshold_db =
                            (preamp.noise_gate_threshold_db - 4.0).max(-68.0);
                        let mut m = pipeline.process_frame(&mut frame, &clean_preamp, &params);
                        if ai_bridge.process_frame(&mut frame) {
                            let mut sq = 0.0f32;
                            let mut pk = 0.0f32;
                            for s in frame.iter_mut() {
                                let v = s.clamp(-0.98, 0.98);
                                *s = v;
                                let a = v.abs();
                                if a > pk {
                                    pk = a;
                                }
                                sq += v * v;
                            }
                            m.output_rms = (sq / FRAME_SIZE as f32).sqrt();
                            m.output_peak = pk;
                        }
                        m
                    } else {
                        pipeline.process_frame(&mut frame, &preamp, &params)
                    };
                    shared.publish_metrics(metrics);

                    if has_vmic_stream && vmic_tx.slots() >= FRAME_SIZE {
                        if let Ok(out) = vmic_tx.write_chunk_uninit(FRAME_SIZE) {
                            out.fill_from_iter(frame.iter().copied());
                        }
                    }
                    if shared.hear_myself.load(Ordering::Relaxed) && mon_tx.slots() >= FRAME_SIZE {
                        if let Ok(out) = mon_tx.write_chunk_uninit(FRAME_SIZE) {
                            out.fill_from_iter(frame.iter().copied());
                        }
                    }
                }
            })?;

        self._streams = streams;
        self.dsp_thread = Some(dsp_thread);
        self.shared.engine_running.store(true, Ordering::Relaxed);
        Ok(())
    }

    pub fn shutdown(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        self._streams.clear();
        if let Some(h) = self.dsp_thread.take() {
            let _ = h.join();
        }
        self.shared.engine_running.store(false, Ordering::Relaxed);
        self.shared.virtual_mic_active.store(false, Ordering::Relaxed);
    }
}

impl Drop for WindowsWasapiBackend {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn find_input_device(host: &cpal::Host, id: Option<&str>) -> Option<Device> {
    if let Some(target) = id {
        if let Ok(devs) = host.input_devices() {
            for d in devs {
                if device_name(&d).as_deref() == Some(target) {
                    return Some(d);
                }
            }
        }
    }
    host.default_input_device()
}

fn find_output_device(host: &cpal::Host, id: Option<&str>) -> Option<Device> {
    if let Some(target) = id {
        if let Ok(devs) = host.output_devices() {
            for d in devs {
                if device_name(&d).as_deref() == Some(target) {
                    return Some(d);
                }
            }
        }
    }
    host.default_output_device()
}
