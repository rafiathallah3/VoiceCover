pub mod autostart;
pub mod hotkeys;
pub mod ipc;
pub mod tray;

use serde::{Deserialize, Serialize};
use std::sync::mpsc::Sender;

/// Snapshot serialized for `voicecover ctl status` and Waybar integration.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StatusSnapshot {
    pub active_preset_id: String,
    pub active_preset_name: String,
    pub voice_changer_enabled: bool,
    pub hear_myself: bool,
    pub denoise_enabled: bool,
    pub mic_muted: bool,
    pub virtual_mic_active: bool,
    pub virtual_mic_name: String,
    pub engine_running: bool,
}

/// Control messages sent from the System Tray, IPC CLI (`voicecover ctl`),
/// and Global Hotkeys to the GPUI app loop.
pub enum ControlEvent {
    ToggleVoiceChanger,
    ToggleHearMyself,
    ToggleDenoise,
    ToggleMute,
    SelectPreset(String),
    ReloadAiModel(Option<String>),
    ShowWindow,
    HideWindow,
    Quit,
    GetStatus(Sender<StatusSnapshot>),
}
