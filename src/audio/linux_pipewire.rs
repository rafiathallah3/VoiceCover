/* DEV DIARY
 * [23/12/2026 14:18] Using libpulse-simple directly instead of ALSA/cpal on Linux because
 * PipeWire speaks PulseAudio natively and lets us target `voicecover_sink` + exact hardware
 * mic sources by name without ALSA device-routing guesswork.
 */

use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use libpulse_binding::def::BufferAttr;
use libpulse_binding::sample::{Format, Spec};
use libpulse_binding::stream::Direction;
use libpulse_simple_binding::Simple;
use rtrb::RingBuffer;
use serde_json::Value;
use tracing::{error, info, warn};

use crate::audio::{AudioDeviceInfo, AudioDeviceList, AudioRoutingConfig, SharedAudioState};
use crate::dsp::{FRAME_SIZE, SAMPLE_RATE_U32, VoicePipeline};

pub const VOICECOVER_SINK_NAME: &str = "voicecover_sink";
pub const VOICECOVER_MIC_NAME: &str = "voicecover_mic";
pub const VOICECOVER_MIC_DESC: &str = "VoiceCover Virtual Mic";

const CAPTURE_CHUNK: usize = 240; // 5 ms at 48 kHz
const RING_CAPACITY: usize = FRAME_SIZE * 8; // 80 ms bounded cap -> zero drift, zero leaks

/// RAII guard for the managed PipeWire virtual sink + virtual microphone source.
/// Cleans up orphaned modules from any prior crash on creation and unloads our
/// exact module IDs on Drop.
pub struct VirtualMicGuard {
    sink_module_id: Option<u32>,
    source_module_id: Option<u32>,
    previous_default_source: Option<String>,
    set_as_default: bool,
}

impl VirtualMicGuard {
    pub fn create(auto_set_default: bool) -> Result<Self> {
        cleanup_stale_voicecover_modules();

        let previous_default = pactl_output(&["get-default-source"])
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && s != VOICECOVER_MIC_NAME);

        let sink_out = pactl_output(&[
            "load-module",
            "module-null-sink",
            &format!("sink_name={VOICECOVER_SINK_NAME}"),
            "sink_properties=device.description=\"VoiceCover\\ Internal\\ Sink\"",
            &format!("rate={SAMPLE_RATE_U32}"),
            "channels=1",
        ])
        .context("Failed to create PipeWire virtual sink via pactl")?;

        let sink_module_id = sink_out
            .trim()
            .parse::<u32>()
            .map_err(|_| anyhow!("Unexpected pactl sink module id: {sink_out}"))?;

        let source_out = match pactl_output(&[
            "load-module",
            "module-remap-source",
            &format!("master={VOICECOVER_SINK_NAME}.monitor"),
            &format!("source_name={VOICECOVER_MIC_NAME}"),
            "source_properties=device.description=\"VoiceCover\\ Virtual\\ Mic\"",
            &format!("rate={SAMPLE_RATE_U32}"),
            "channels=1",
        ]) {
            Ok(out) => out,
            Err(e) => {
                let _ = pactl_output(&["unload-module", &sink_module_id.to_string()]);
                return Err(e).context("Failed to create VoiceCover Virtual Mic source");
            }
        };

        let source_module_id = source_out
            .trim()
            .parse::<u32>()
            .map_err(|_| anyhow!("Unexpected pactl source module id: {source_out}"))?;

        info!(
            sink_module_id,
            source_module_id, "Created PipeWire VoiceCover Virtual Mic"
        );

        let mut guard = Self {
            sink_module_id: Some(sink_module_id),
            source_module_id: Some(source_module_id),
            previous_default_source: previous_default,
            set_as_default: false,
        };

        if auto_set_default {
            guard.set_as_default_source(true);
        }

        // Give PipeWire a brief moment to register the new sink node before opening playback.
        thread::sleep(Duration::from_millis(80));
        Ok(guard)
    }

    pub fn set_as_default_source(&mut self, enabled: bool) {
        if enabled && !self.set_as_default {
            if let Err(e) = pactl_output(&["set-default-source", VOICECOVER_MIC_NAME]) {
                warn!("Could not set VoiceCover Virtual Mic as default source: {e}");
            } else {
                self.set_as_default = true;
            }
        } else if !enabled && self.set_as_default {
            if let Some(prev) = &self.previous_default_source {
                let _ = pactl_output(&["set-default-source", prev]);
            }
            self.set_as_default = false;
        }
    }

    pub fn teardown(&mut self) {
        if self.set_as_default {
            if let Some(prev) = &self.previous_default_source {
                let _ = pactl_output(&["set-default-source", prev]);
            }
            self.set_as_default = false;
        }
        if let Some(id) = self.source_module_id.take() {
            let _ = pactl_output(&["unload-module", &id.to_string()]);
            info!(source_module_id = id, "Unloaded VoiceCover Virtual Mic module");
        }
        if let Some(id) = self.sink_module_id.take() {
            let _ = pactl_output(&["unload-module", &id.to_string()]);
            info!(sink_module_id = id, "Unloaded VoiceCover Virtual Sink module");
        }
    }
}

impl Drop for VirtualMicGuard {
    fn drop(&mut self) {
        self.teardown();
    }
}

/// Removes any leftover `voicecover_sink` / `voicecover_mic` modules if a prior
/// VoiceCover instance was SIGKILL'd before running Drop.
pub fn cleanup_stale_voicecover_modules() {
    let Ok(out) = pactl_output(&["list", "short", "modules"]) else {
        return;
    };
    let mut ids_to_unload = Vec::new();
    for line in out.lines() {
        if line.contains(VOICECOVER_MIC_NAME) || line.contains(VOICECOVER_SINK_NAME) {
            if let Some(id_str) = line.split_whitespace().next() {
                if let Ok(id) = id_str.parse::<u32>() {
                    ids_to_unload.push(id);
                }
            }
        }
    }
    // Unload in reverse order so remap-source unloads before null-sink.
    ids_to_unload.sort_unstable();
    for id in ids_to_unload.into_iter().rev() {
        let _ = pactl_output(&["unload-module", &id.to_string()]);
    }
}

pub fn enumerate_devices() -> AudioDeviceList {
    let default_source = pactl_output(&["get-default-source"])
        .ok()
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    let default_sink = pactl_output(&["get-default-sink"])
        .ok()
        .map(|s| s.trim().to_string())
        .unwrap_or_default();

    let inputs = parse_pactl_devices("sources", &default_source, true);
    let sinks = parse_pactl_devices("sinks", &default_sink, false);

    let monitor_outputs = sinks
        .into_iter()
        .filter(|s| s.id != VOICECOVER_SINK_NAME)
        .collect();

    let virtual_outputs = vec![AudioDeviceInfo {
        id: VOICECOVER_SINK_NAME.to_string(),
        name: VOICECOVER_MIC_DESC.to_string(),
        is_default: true,
        is_virtual: true,
        is_vb_cable: false,
        is_monitor: false,
        is_speaker_like: false,
    }];

    AudioDeviceList {
        inputs,
        virtual_outputs,
        monitor_outputs,
        vb_cable_detected: true, // Linux natively provisions virtual mic via PipeWire
    }
}

fn parse_pactl_devices(kind: &str, default_id: &str, is_source: bool) -> Vec<AudioDeviceInfo> {
    if let Ok(json_str) = pactl_output(&["-f", "json", "list", kind]) {
        if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&json_str) {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let id = item
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                if id.is_empty() || id == VOICECOVER_MIC_NAME || id == format!("{VOICECOVER_SINK_NAME}.monitor") {
                    continue;
                }

                let is_monitor = is_source && id.ends_with(".monitor");
                if is_monitor {
                    // Never list sink monitors as microphone inputs (prevents instant feedback loops)
                    continue;
                }

                let desc = item
                    .get("description")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&id)
                    .to_string();

                let driver = item
                    .get("driver")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_lowercase();
                let lower_id = id.to_lowercase();
                let lower_desc = desc.to_lowercase();

                let is_virtual = lower_id.contains("rnnoise")
                    || lower_id.contains("xbox360")
                    || lower_id.contains("kid_source")
                    || lower_id.contains("voicecover")
                    || lower_id.contains("virtual")
                    || lower_id.contains("null")
                    || driver.contains("filter-chain")
                    || driver.contains("null")
                    || driver.contains("remap");

                let is_speaker_like = !is_source
                    && (lower_id.contains("speaker")
                        || lower_desc.contains("speaker")
                        || lower_id.contains("hdmi"));

                out.push(AudioDeviceInfo {
                    is_default: id == default_id,
                    id,
                    name: desc,
                    is_virtual,
                    is_vb_cable: false,
                    is_monitor,
                    is_speaker_like,
                });
            }
            if !out.is_empty() {
                return out;
            }
        }
    }

    // Fallback: parse `pactl list short`
    let mut out = Vec::new();
    if let Ok(short) = pactl_output(&["list", "short", kind]) {
        for line in short.lines() {
            let mut cols = line.split('\t');
            let _idx = cols.next();
            let Some(name) = cols.next() else {
                continue;
            };
            if name == VOICECOVER_MIC_NAME
                || name == VOICECOVER_SINK_NAME
                || name.ends_with(".monitor")
            {
                continue;
            }
            let lower = name.to_lowercase();
            let is_virtual = lower.contains("rnnoise")
                || lower.contains("xbox360")
                || lower.contains("kid_source")
                || lower.contains("virtual");
            out.push(AudioDeviceInfo {
                is_default: name == default_id,
                id: name.to_string(),
                name: name.to_string(),
                is_virtual,
                is_vb_cable: false,
                is_monitor: false,
                is_speaker_like: !is_source && (lower.contains("speaker") || lower.contains("hdmi")),
            });
        }
    }
    out
}

pub struct LinuxPipeWireBackend {
    shared: Arc<SharedAudioState>,
    virtual_mic: Option<VirtualMicGuard>,
    stop_flag: Arc<AtomicBool>,
    workers: Vec<JoinHandle<()>>,
    active_input: Option<String>,
    active_monitor: Option<String>,
}

impl LinuxPipeWireBackend {
    pub fn start(shared: Arc<SharedAudioState>, routing: AudioRoutingConfig) -> Result<Self> {
        let virtual_mic = match VirtualMicGuard::create(routing.auto_set_default_mic) {
            Ok(guard) => {
                shared.virtual_mic_active.store(true, Ordering::Relaxed);
                Some(guard)
            }
            Err(e) => {
                warn!("Virtual mic creation failed (continuing without virtual mic): {e:#}");
                shared.virtual_mic_active.store(false, Ordering::Relaxed);
                None
            }
        };

        let mut backend = Self {
            shared,
            virtual_mic,
            stop_flag: Arc::new(AtomicBool::new(false)),
            workers: Vec::new(),
            active_input: None,
            active_monitor: None,
        };

        backend.spawn_workers(routing)?;
        Ok(backend)
    }

    fn spawn_workers(&mut self, routing: AudioRoutingConfig) -> Result<()> {
        self.stop_workers();

        let devices = enumerate_devices();
        let chosen_input = routing
            .input_device_id
            .filter(|id| devices.inputs.iter().any(|d| &d.id == id))
            .or_else(|| devices.preferred_hardware_input().map(|d| d.id.clone()));

        let chosen_monitor = routing
            .monitor_output_device_id
            .filter(|id| devices.monitor_outputs.iter().any(|d| &d.id == id))
            .or_else(|| devices.preferred_monitor_output().map(|d| d.id.clone()));

        self.active_input = chosen_input.clone();
        self.active_monitor = chosen_monitor.clone();

        let stop = Arc::new(AtomicBool::new(false));
        self.stop_flag = stop.clone();

        let (mut cap_tx, mut cap_rx) = RingBuffer::<f32>::new(RING_CAPACITY);
        let (mut vmic_tx, mut vmic_rx) = RingBuffer::<f32>::new(RING_CAPACITY);
        let (mut mon_tx, mut mon_rx) = RingBuffer::<f32>::new(RING_CAPACITY);

        let vmic_enabled = self.virtual_mic.is_some();

        // 3. Virtual Mic Playback Thread (writes straight into `voicecover_sink`)
        let vmic_thread = if vmic_enabled {
            let stop = stop.clone();
            let shared = self.shared.clone();
            let h = thread::Builder::new()
                .name("vc-vmic-out".into())
                .spawn(move || {
                    run_vmic_playback_thread(&mut vmic_rx, stop, shared);
                })?;
            let t = h.thread().clone();
            self.workers.push(h);
            Some(t)
        } else {
            None
        };

        // 4. On-Demand Monitor ("Hear Myself") Playback Thread
        let mon_thread = {
            let stop = stop.clone();
            let shared = self.shared.clone();
            let mon_dev = chosen_monitor.clone();
            let h = thread::Builder::new()
                .name("vc-monitor-out".into())
                .spawn(move || {
                    run_monitor_playback_thread(mon_dev, &mut mon_rx, stop, shared);
                })?;
            let t = h.thread().clone();
            self.workers.push(h);
            t
        };

        // 2. Real-Time DSP Thread (zero-allocation steady state, woken by capture thread)
        let dsp_thread = {
            let stop = stop.clone();
            let shared = self.shared.clone();
            let h = thread::Builder::new()
                .name("vc-dsp".into())
                .spawn(move || {
                    run_dsp_thread(
                        &mut cap_rx,
                        &mut vmic_tx,
                        &mut mon_tx,
                        vmic_thread,
                        mon_thread,
                        vmic_enabled,
                        stop,
                        shared,
                    );
                })?;
            let t = h.thread().clone();
            self.workers.push(h);
            t
        };

        // 1. Capture Thread
        {
            let stop = stop.clone();
            let shared = self.shared.clone();
            let input_dev = chosen_input.clone();
            self.workers.push(
                thread::Builder::new()
                    .name("vc-capture".into())
                    .spawn(move || {
                        run_capture_thread(input_dev, &mut cap_tx, dsp_thread, stop, shared);
                    })?,
            );
        }

        self.shared.engine_running.store(true, Ordering::Relaxed);
        Ok(())
    }

    fn stop_workers(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        self.shared.engine_running.store(false, Ordering::Relaxed);
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }

    pub fn active_input_id(&self) -> Option<String> {
        self.active_input.clone()
    }

    pub fn active_monitor_id(&self) -> Option<String> {
        self.active_monitor.clone()
    }

    pub fn active_virtual_output_id(&self) -> Option<String> {
        Some(VOICECOVER_SINK_NAME.to_string())
    }

    pub fn virtual_mic_display_name(&self) -> String {
        VOICECOVER_MIC_DESC.to_string()
    }

    pub fn reconfigure(&mut self, routing: AudioRoutingConfig) -> Result<()> {
        if let Some(guard) = &mut self.virtual_mic {
            guard.set_as_default_source(routing.auto_set_default_mic);
        }
        self.spawn_workers(routing)
    }

    pub fn set_auto_default_mic(&mut self, enabled: bool) {
        if let Some(guard) = &mut self.virtual_mic {
            guard.set_as_default_source(enabled);
        }
    }

    pub fn shutdown(&mut self) {
        self.stop_workers();
        if let Some(mut guard) = self.virtual_mic.take() {
            guard.teardown();
        }
        self.shared.virtual_mic_active.store(false, Ordering::Relaxed);
    }
}

impl Drop for LinuxPipeWireBackend {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn pulse_spec() -> Spec {
    Spec {
        format: Format::FLOAT32NE,
        channels: 1,
        rate: SAMPLE_RATE_U32,
    }
}

const APP_NAME_CAPTURE: &str = "VoiceCover-Capture";
const APP_NAME_VMIC: &str = "VoiceCover-VirtualMic";
const APP_NAME_MONITOR: &str = "VoiceCover-Monitor";

fn run_capture_thread(
    device: Option<String>,
    tx: &mut rtrb::Producer<f32>,
    dsp_thread: thread::Thread,
    stop: Arc<AtomicBool>,
    shared: Arc<SharedAudioState>,
) {
    crate::dsp::enable_realtime_ftz_daz();
    let spec = pulse_spec();
    let attr = BufferAttr {
        maxlength: (FRAME_SIZE * 4 * 4) as u32,
        tlength: u32::MAX,
        prebuf: u32::MAX,
        minreq: u32::MAX,
        fragsize: (CAPTURE_CHUNK * 4) as u32,
    };

    let mut buf = [0.0f32; CAPTURE_CHUNK];
    while !stop.load(Ordering::Relaxed) {
        let simple = match Simple::new(
            None,
            APP_NAME_CAPTURE,
            Direction::Record,
            device.as_deref(),
            "Microphone Input",
            &spec,
            None,
            Some(&attr),
        ) {
            Ok(s) => s,
            Err(e) => {
                error!("PipeWire capture open failed ({device:?}): {e}");
                thread::sleep(Duration::from_millis(400));
                continue;
            }
        };

        info!("Opened PipeWire capture stream on {:?}", device);
        if let Some(target) = device.clone() {
            spawn_source_pin_check(APP_NAME_CAPTURE, target);
        }
        while !stop.load(Ordering::Relaxed) {
            let byte_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    buf.as_mut_ptr() as *mut u8,
                    CAPTURE_CHUNK * std::mem::size_of::<f32>(),
                )
            };
            if let Err(e) = simple.read(byte_slice) {
                warn!("PipeWire capture read error (reconnecting): {e}");
                break;
            }
            let slots = tx.slots();
            if slots >= CAPTURE_CHUNK {
                if let Ok(chunk) = tx.write_chunk_uninit(CAPTURE_CHUNK) {
                    chunk.fill_from_iter(buf.iter().copied());
                }
                dsp_thread.unpark();
            } else {
                shared.xruns.fetch_add(1, Ordering::Relaxed);
                dsp_thread.unpark();
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_dsp_thread(
    cap_rx: &mut rtrb::Consumer<f32>,
    vmic_tx: &mut rtrb::Producer<f32>,
    mon_tx: &mut rtrb::Producer<f32>,
    vmic_thread: Option<thread::Thread>,
    mon_thread: thread::Thread,
    vmic_enabled: bool,
    stop: Arc<AtomicBool>,
    shared: Arc<SharedAudioState>,
) {
    crate::dsp::enable_realtime_ftz_daz();
    let (_ai_worker, mut ai_bridge) = crate::ai::worker::AiWorkerHandle::spawn(shared.ai.clone());
    let mut pipeline = VoicePipeline::new();
    let mut frame = [0.0f32; FRAME_SIZE];

    while !stop.load(Ordering::Relaxed) {
        if cap_rx.slots() < FRAME_SIZE {
            thread::park_timeout(Duration::from_millis(12));
            continue;
        }

        // If capture fell way behind (> 3 frames queued), skip stale backlog to keep latency crisp.
        while cap_rx.slots() > FRAME_SIZE * 3 {
            if let Ok(chunk) = cap_rx.read_chunk(FRAME_SIZE) {
                chunk.commit_all();
                shared.xruns.fetch_add(1, Ordering::Relaxed);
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
        } else {
            continue;
        }

        let preamp = shared.preamp.load();
        let params = shared.dsp_params.load();
        let metrics = if preamp.voice_changer_enabled && !preamp.mic_muted && shared.ai.is_ai_requested() {
            // Run preamp + optional RNNoise cleanly, but bypass the harsh pre-gate before AI
            // so soft word starts ('p', 't', 'k', 'f', 's', 'h') reach ContentVec intact;
            // silence suppression is handled smoothly by RVC's RMS envelope + silence-floor gate.
            let mut clean_preamp = (**preamp).clone();
            clean_preamp.voice_changer_enabled = false;
            clean_preamp.noise_gate_enabled = false;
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

        if vmic_enabled && vmic_tx.slots() >= FRAME_SIZE {
            if let Ok(out) = vmic_tx.write_chunk_uninit(FRAME_SIZE) {
                out.fill_from_iter(frame.iter().copied());
            }
            if let Some(t) = &vmic_thread {
                t.unpark();
            }
        }

        if shared.hear_myself.load(Ordering::Relaxed) && mon_tx.slots() >= FRAME_SIZE {
            let vol = shared.monitor_volume();
            if let Ok(out) = mon_tx.write_chunk_uninit(FRAME_SIZE) {
                out.fill_from_iter(frame.iter().map(|s| (*s * vol).clamp(-0.98, 0.98)));
            }
            mon_thread.unpark();
        }
    }
}

fn run_vmic_playback_thread(
    rx: &mut rtrb::Consumer<f32>,
    stop: Arc<AtomicBool>,
    _shared: Arc<SharedAudioState>,
) {
    let spec = pulse_spec();
    let attr = BufferAttr {
        maxlength: (FRAME_SIZE * 4 * 4) as u32,
        tlength: (FRAME_SIZE * 2 * 4) as u32,
        prebuf: (FRAME_SIZE * 4) as u32,
        minreq: (CAPTURE_CHUNK * 4) as u32,
        fragsize: u32::MAX,
    };

    let mut frame = [0.0f32; FRAME_SIZE];

    while !stop.load(Ordering::Relaxed) {
        // Future Rafi: WirePlumber's stream-restore previously hijacked this stream onto Speakers
        // when it shared application.name="VoiceCover" with Hear Myself. Using a dedicated
        // application.name + async pin check guarantees audio always reaches voicecover_sink 23/12/2026 14:49
        let simple = match Simple::new(
            None,
            APP_NAME_VMIC,
            Direction::Playback,
            Some(VOICECOVER_SINK_NAME),
            "Virtual Microphone Output",
            &spec,
            None,
            Some(&attr),
        ) {
            Ok(s) => s,
            Err(e) => {
                error!("Failed to open PipeWire virtual sink playback: {e}");
                thread::sleep(Duration::from_millis(400));
                continue;
            }
        };

        info!("Connected DSP output to {VOICECOVER_SINK_NAME}");
        spawn_sink_pin_check(APP_NAME_VMIC, VOICECOVER_SINK_NAME.to_string());
        let mut frames_since_pin_check: u32 = 0;

        while !stop.load(Ordering::Relaxed) {
            if rx.slots() < FRAME_SIZE {
                thread::park_timeout(Duration::from_millis(12));
                continue;
            }
            if let Ok(chunk) = rx.read_chunk(FRAME_SIZE) {
                let (s1, s2) = chunk.as_slices();
                let n1 = s1.len();
                frame[..n1].copy_from_slice(s1);
                if !s2.is_empty() {
                    frame[n1..].copy_from_slice(s2);
                }
                chunk.commit_all();
            } else {
                continue;
            }

            let byte_slice = unsafe {
                std::slice::from_raw_parts(
                    frame.as_ptr() as *const u8,
                    FRAME_SIZE * std::mem::size_of::<f32>(),
                )
            };
            if let Err(e) = simple.write(byte_slice) {
                warn!("Virtual sink write error (reconnecting): {e}");
                break;
            }

            // Lightweight routing watchdog (~every 4 seconds) recovers automatically if
            // WirePlumber re-routes streams after plugging/unplugging headphones.
            frames_since_pin_check += 1;
            if frames_since_pin_check >= 400 {
                frames_since_pin_check = 0;
                spawn_sink_pin_check_once(APP_NAME_VMIC, VOICECOVER_SINK_NAME.to_string());
            }
        }
    }
}

fn run_monitor_playback_thread(
    device: Option<String>,
    rx: &mut rtrb::Consumer<f32>,
    stop: Arc<AtomicBool>,
    shared: Arc<SharedAudioState>,
) {
    let spec = pulse_spec();
    let attr = BufferAttr {
        maxlength: (FRAME_SIZE * 4 * 4) as u32,
        tlength: (FRAME_SIZE * 2 * 4) as u32,
        prebuf: (FRAME_SIZE * 4) as u32,
        minreq: (CAPTURE_CHUNK * 4) as u32,
        fragsize: u32::MAX,
    };

    let mut frame = [0.0f32; FRAME_SIZE];
    let mut stream: Option<Simple> = None;

    while !stop.load(Ordering::Relaxed) {
        let want_monitor = shared.hear_myself.load(Ordering::Relaxed);
        if !want_monitor {
            // Close monitor stream completely when Hear Myself is OFF (zero idle overhead)
            if let Some(s) = stream.take() {
                let _ = s.flush();
            }
            // Drain any residual samples
            let avail = rx.slots();
            if avail > 0 {
                if let Ok(chunk) = rx.read_chunk(avail) {
                    chunk.commit_all();
                }
            }
            thread::sleep(Duration::from_millis(20));
            continue;
        }

        if stream.is_none() {
            match Simple::new(
                None,
                APP_NAME_MONITOR,
                Direction::Playback,
                device.as_deref(),
                "Hear Myself Monitor",
                &spec,
                None,
                Some(&attr),
            ) {
                Ok(s) => {
                    info!("Opened Hear Myself monitor on {:?}", device);
                    if let Some(target) = device.clone() {
                        spawn_sink_pin_check(APP_NAME_MONITOR, target);
                    }
                    stream = Some(s);
                }
                Err(e) => {
                    warn!("Failed to open monitor output ({device:?}): {e}");
                    thread::sleep(Duration::from_millis(300));
                    continue;
                }
            }
        }

        if rx.slots() < FRAME_SIZE {
            thread::park_timeout(Duration::from_millis(12));
            continue;
        }

        // Drop stale backlog if monitor lagged
        while rx.slots() > FRAME_SIZE * 3 {
            if let Ok(chunk) = rx.read_chunk(FRAME_SIZE) {
                chunk.commit_all();
            } else {
                break;
            }
        }

        if let Ok(chunk) = rx.read_chunk(FRAME_SIZE) {
            let (s1, s2) = chunk.as_slices();
            let n1 = s1.len();
            frame[..n1].copy_from_slice(s1);
            if !s2.is_empty() {
                frame[n1..].copy_from_slice(s2);
            }
            chunk.commit_all();
        } else {
            continue;
        }

        if let Some(s) = &stream {
            let byte_slice = unsafe {
                std::slice::from_raw_parts(
                    frame.as_ptr() as *const u8,
                    FRAME_SIZE * std::mem::size_of::<f32>(),
                )
            };
            if let Err(e) = s.write(byte_slice) {
                warn!("Monitor stream write error: {e}");
                stream = None;
            }
        }
    }

    if let Some(s) = stream.take() {
        let _ = s.flush();
    }
}

fn spawn_sink_pin_check(app_name: &'static str, target_sink: String) {
    let _ = thread::Builder::new()
        .name("vc-pin-sink".into())
        .spawn(move || {
            for delay_ms in [40u64, 250u64] {
                thread::sleep(Duration::from_millis(delay_ms));
                pin_sink_input_now(app_name, &target_sink);
            }
        });
}

fn spawn_sink_pin_check_once(app_name: &'static str, target_sink: String) {
    let _ = thread::Builder::new()
        .name("vc-pin-sink".into())
        .spawn(move || {
            pin_sink_input_now(app_name, &target_sink);
        });
}

fn spawn_source_pin_check(app_name: &'static str, target_source: String) {
    let _ = thread::Builder::new()
        .name("vc-pin-src".into())
        .spawn(move || {
            for delay_ms in [40u64, 250u64] {
                thread::sleep(Duration::from_millis(delay_ms));
                pin_source_output_now(app_name, &target_source);
            }
        });
}

/// Ensures our process's playback stream (`app_name`) is actually linked to
/// `target_sink` even if WirePlumber's stream-restore attempted to redirect it.
fn pin_sink_input_now(app_name: &str, target_sink: &str) {
    let pid_str = std::process::id().to_string();
    let Ok(sinks_json) = pactl_output(&["-f", "json", "list", "sinks"]) else {
        return;
    };
    let Ok(Value::Array(sinks)) = serde_json::from_str::<Value>(&sinks_json) else {
        return;
    };
    let Some(target_idx) = sinks
        .iter()
        .find(|s| s.get("name").and_then(|v| v.as_str()) == Some(target_sink))
        .and_then(|s| s.get("index").and_then(|v| v.as_u64()))
    else {
        return;
    };

    let Ok(inputs_json) = pactl_output(&["-f", "json", "list", "sink-inputs"]) else {
        return;
    };
    let Ok(Value::Array(inputs)) = serde_json::from_str::<Value>(&inputs_json) else {
        return;
    };

    for item in inputs {
        let props = item.get("properties");
        let item_app = props
            .and_then(|p| p.get("application.name"))
            .and_then(|v| v.as_str());
        let item_pid = props
            .and_then(|p| p.get("application.process.id"))
            .and_then(|v| v.as_str());

        if item_app == Some(app_name) && item_pid == Some(pid_str.as_str()) {
            let current_sink = item.get("sink").and_then(|v| v.as_u64());
            let idx = item.get("index").and_then(|v| v.as_u64());
            if let (Some(stream_idx), Some(cur)) = (idx, current_sink) {
                if cur != target_idx {
                    info!(
                        stream_idx,
                        from_sink = cur,
                        to_sink = target_sink,
                        app_name,
                        "Re-pinning PipeWire playback stream back to target sink"
                    );
                    let _ = pactl_output(&[
                        "move-sink-input",
                        &stream_idx.to_string(),
                        target_sink,
                    ]);
                }
            }
        }
    }
}

/// Ensures our process's capture stream (`app_name`) is actually linked to `target_source`.
fn pin_source_output_now(app_name: &str, target_source: &str) {
    let pid_str = std::process::id().to_string();
    let Ok(sources_json) = pactl_output(&["-f", "json", "list", "sources"]) else {
        return;
    };
    let Ok(Value::Array(sources)) = serde_json::from_str::<Value>(&sources_json) else {
        return;
    };
    let Some(target_idx) = sources
        .iter()
        .find(|s| s.get("name").and_then(|v| v.as_str()) == Some(target_source))
        .and_then(|s| s.get("index").and_then(|v| v.as_u64()))
    else {
        return;
    };

    let Ok(outputs_json) = pactl_output(&["-f", "json", "list", "source-outputs"]) else {
        return;
    };
    let Ok(Value::Array(outputs)) = serde_json::from_str::<Value>(&outputs_json) else {
        return;
    };

    for item in outputs {
        let props = item.get("properties");
        let item_app = props
            .and_then(|p| p.get("application.name"))
            .and_then(|v| v.as_str());
        let item_pid = props
            .and_then(|p| p.get("application.process.id"))
            .and_then(|v| v.as_str());

        if item_app == Some(app_name) && item_pid == Some(pid_str.as_str()) {
            let current_src = item.get("source").and_then(|v| v.as_u64());
            let idx = item.get("index").and_then(|v| v.as_u64());
            if let (Some(stream_idx), Some(cur)) = (idx, current_src) {
                if cur != target_idx {
                    info!(
                        stream_idx,
                        from_source = cur,
                        to_source = target_source,
                        app_name,
                        "Re-pinning PipeWire capture stream back to target source"
                    );
                    let _ = pactl_output(&[
                        "move-source-output",
                        &stream_idx.to_string(),
                        target_source,
                    ]);
                }
            }
        }
    }
}

fn pactl_output(args: &[&str]) -> Result<String> {
    let output = Command::new("pactl")
        .args(args)
        .output()
        .with_context(|| format!("Failed to invoke pactl {args:?}"))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(anyhow!("pactl {:?} failed: {}", args, stderr.trim()));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}
