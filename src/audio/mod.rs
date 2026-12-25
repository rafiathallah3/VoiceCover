use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use anyhow::Result;
use arc_swap::ArcSwap;

use crate::ai::worker::AiSharedState;
use crate::ai::{AiRuntimeStatus, AiVoiceParams, PitchCalibrationState};
use crate::dsp::{DspParams, GlobalPreampParams, PipelineMetrics};

#[cfg(target_os = "linux")]
pub mod linux_pipewire;

#[cfg(target_os = "windows")]
pub mod windows_wasapi;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub is_default: bool,
    pub is_virtual: bool,
    pub is_vb_cable: bool,
    pub is_monitor: bool,
    pub is_speaker_like: bool,
}

#[derive(Clone, Debug, Default)]
pub struct AudioDeviceList {
    pub inputs: Vec<AudioDeviceInfo>,
    pub virtual_outputs: Vec<AudioDeviceInfo>,
    pub monitor_outputs: Vec<AudioDeviceInfo>,
    pub vb_cable_detected: bool,
}

impl AudioDeviceList {
    /// Picks the best real hardware microphone first (avoiding existing PipeWire
    /// filter chains or monitor sources that would cause double-filtering/feedback).
    pub fn preferred_hardware_input(&self) -> Option<&AudioDeviceInfo> {
        self.inputs
            .iter()
            .find(|d| !d.is_virtual && !d.is_monitor && d.is_default)
            .or_else(|| self.inputs.iter().find(|d| !d.is_virtual && !d.is_monitor))
            .or_else(|| self.inputs.first())
    }

    pub fn preferred_monitor_output(&self) -> Option<&AudioDeviceInfo> {
        self.monitor_outputs
            .iter()
            .find(|d| d.is_default && !d.is_virtual)
            .or_else(|| self.monitor_outputs.iter().find(|d| !d.is_virtual))
            .or_else(|| self.monitor_outputs.first())
    }

    pub fn preferred_virtual_output(&self) -> Option<&AudioDeviceInfo> {
        self.virtual_outputs
            .iter()
            .find(|d| d.is_vb_cable && d.name.to_lowercase().contains("cable input"))
            .or_else(|| self.virtual_outputs.iter().find(|d| d.is_vb_cable))
            .or_else(|| self.virtual_outputs.first())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AudioMeters {
    pub input_rms: f32,
    pub input_peak: f32,
    pub output_rms: f32,
    pub output_peak: f32,
    pub vad_prob: f32,
    pub xruns: u64,
    pub virtual_mic_active: bool,
    pub engine_running: bool,
}

/// Lock-free shared audio engine state exchanged between the GPUI thread and
/// real-time audio threads without blocking mutexes.
pub struct SharedAudioState {
    pub dsp_params: ArcSwap<DspParams>,
    pub preamp: ArcSwap<GlobalPreampParams>,
    pub ai: Arc<AiSharedState>,
    pub hear_myself: AtomicBool,
    monitor_volume_bits: AtomicU32,

    input_rms_bits: AtomicU32,
    input_peak_bits: AtomicU32,
    output_rms_bits: AtomicU32,
    output_peak_bits: AtomicU32,
    vad_prob_bits: AtomicU32,

    pub xruns: AtomicU64,
    pub virtual_mic_active: AtomicBool,
    pub engine_running: AtomicBool,
}

impl SharedAudioState {
    pub fn new(initial_params: DspParams, initial_preamp: GlobalPreampParams) -> Self {
        Self {
            dsp_params: ArcSwap::from_pointee(initial_params.sanitized()),
            preamp: ArcSwap::from_pointee(initial_preamp),
            ai: Arc::new(AiSharedState::new(AiVoiceParams::default())),
            hear_myself: AtomicBool::new(false),
            monitor_volume_bits: AtomicU32::new(0.75f32.to_bits()),
            input_rms_bits: AtomicU32::new(0),
            input_peak_bits: AtomicU32::new(0),
            output_rms_bits: AtomicU32::new(0),
            output_peak_bits: AtomicU32::new(0),
            vad_prob_bits: AtomicU32::new(0),
            xruns: AtomicU64::new(0),
            virtual_mic_active: AtomicBool::new(false),
            engine_running: AtomicBool::new(false),
        }
    }

    pub fn set_monitor_volume(&self, vol: f32) {
        self.monitor_volume_bits
            .store(vol.clamp(0.0, 1.5).to_bits(), Ordering::Relaxed);
    }

    pub fn monitor_volume(&self) -> f32 {
        f32::from_bits(self.monitor_volume_bits.load(Ordering::Relaxed))
    }

    pub fn publish_metrics(&self, m: PipelineMetrics) {
        self.input_rms_bits
            .store(m.input_rms.to_bits(), Ordering::Relaxed);
        self.input_peak_bits
            .store(m.input_peak.to_bits(), Ordering::Relaxed);
        self.output_rms_bits
            .store(m.output_rms.to_bits(), Ordering::Relaxed);
        self.output_peak_bits
            .store(m.output_peak.to_bits(), Ordering::Relaxed);
        self.vad_prob_bits
            .store(m.vad_prob.to_bits(), Ordering::Relaxed);
    }

    pub fn read_meters(&self) -> AudioMeters {
        AudioMeters {
            input_rms: f32::from_bits(self.input_rms_bits.load(Ordering::Relaxed)),
            input_peak: f32::from_bits(self.input_peak_bits.load(Ordering::Relaxed)),
            output_rms: f32::from_bits(self.output_rms_bits.load(Ordering::Relaxed)),
            output_peak: f32::from_bits(self.output_peak_bits.load(Ordering::Relaxed)),
            vad_prob: f32::from_bits(self.vad_prob_bits.load(Ordering::Relaxed)),
            xruns: self.xruns.load(Ordering::Relaxed),
            virtual_mic_active: self.virtual_mic_active.load(Ordering::Relaxed),
            engine_running: self.engine_running.load(Ordering::Relaxed),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct AudioRoutingConfig {
    pub input_device_id: Option<String>,
    pub virtual_output_device_id: Option<String>,
    pub monitor_output_device_id: Option<String>,
    pub auto_set_default_mic: bool,
}

pub struct AudioEngine {
    shared: Arc<SharedAudioState>,
    #[cfg(target_os = "linux")]
    backend: linux_pipewire::LinuxPipeWireBackend,
    #[cfg(target_os = "windows")]
    backend: windows_wasapi::WindowsWasapiBackend,
}

impl AudioEngine {
    pub fn start(
        initial_params: DspParams,
        initial_preamp: GlobalPreampParams,
        routing: AudioRoutingConfig,
    ) -> Result<Self> {
        let shared = Arc::new(SharedAudioState::new(initial_params, initial_preamp));

        #[cfg(target_os = "linux")]
        let backend = linux_pipewire::LinuxPipeWireBackend::start(shared.clone(), routing)?;

        #[cfg(target_os = "windows")]
        let backend = windows_wasapi::WindowsWasapiBackend::start(shared.clone(), routing)?;

        Ok(Self { shared, backend })
    }

    pub fn enumerate_devices() -> AudioDeviceList {
        #[cfg(target_os = "linux")]
        {
            linux_pipewire::enumerate_devices()
        }
        #[cfg(target_os = "windows")]
        {
            windows_wasapi::enumerate_devices()
        }
    }

    pub fn shared(&self) -> Arc<SharedAudioState> {
        self.shared.clone()
    }

    pub fn set_dsp_params(&self, params: DspParams) {
        self.shared.dsp_params.store(Arc::new(params.sanitized()));
    }

    pub fn set_preamp(&self, preamp: GlobalPreampParams) {
        self.shared.preamp.store(Arc::new(preamp));
    }

    pub fn set_ai_model(&self, model_id: Option<String>) {
        self.shared.ai.active_model_id.store(Arc::new(model_id));
    }

    pub fn reload_ai_model(&self) {
        self.shared.ai.request_reload();
    }

    pub fn set_ai_params(&self, params: AiVoiceParams) {
        self.shared.ai.params.store(Arc::new(params));
    }

    pub fn ai_status(&self) -> AiRuntimeStatus {
        (**self.shared.ai.status.load()).clone()
    }

    pub fn ai_status_slot(&self) -> Arc<ArcSwap<AiRuntimeStatus>> {
        self.shared.ai.status.clone()
    }

    pub fn start_pitch_calibration(&self) {
        self.shared.ai.start_pitch_calibration();
    }

    pub fn calibration_state(&self) -> PitchCalibrationState {
        self.shared.ai.calibration_state()
    }

    pub fn clear_calibration(&self) {
        self.shared.ai.clear_calibration();
    }

    pub fn set_hear_myself(&self, enabled: bool) {
        self.shared.hear_myself.store(enabled, Ordering::Relaxed);
    }

    pub fn hear_myself(&self) -> bool {
        self.shared.hear_myself.load(Ordering::Relaxed)
    }

    pub fn set_monitor_volume(&self, volume: f32) {
        self.shared.set_monitor_volume(volume);
    }

    pub fn read_meters(&self) -> AudioMeters {
        self.shared.read_meters()
    }

    pub fn active_input_id(&self) -> Option<String> {
        self.backend.active_input_id()
    }

    pub fn active_monitor_id(&self) -> Option<String> {
        self.backend.active_monitor_id()
    }

    pub fn active_virtual_output_id(&self) -> Option<String> {
        self.backend.active_virtual_output_id()
    }

    pub fn virtual_mic_display_name(&self) -> String {
        self.backend.virtual_mic_display_name()
    }

    pub fn reconfigure(&mut self, routing: AudioRoutingConfig) -> Result<()> {
        self.backend.reconfigure(routing)
    }

    pub fn set_auto_default_mic(&mut self, enabled: bool) {
        self.backend.set_auto_default_mic(enabled);
    }

    pub fn shutdown(&mut self) {
        self.backend.shutdown();
    }
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}
