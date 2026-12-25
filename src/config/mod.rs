use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use directories::ProjectDirs;
use serde::{Deserialize, Serialize};

use crate::ai::AiVoiceParams;
use crate::audio::AudioRoutingConfig;
use crate::dsp::{DspParams, GlobalPreampParams, VoiceCategory, VoicePreset, builtin_presets};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct HotkeyConfig {
    pub toggle_voice_changer: String,
    pub toggle_hear_myself: String,
    pub toggle_mute: String,
    pub preset_lobby_2014: String,
    pub preset_clean: String,
}

impl Default for HotkeyConfig {
    fn default() -> Self {
        Self {
            toggle_voice_changer: "Ctrl+Shift+V".into(),
            toggle_hear_myself: "Ctrl+Shift+H".into(),
            toggle_mute: "Ctrl+Shift+M".into(),
            preset_lobby_2014: "Ctrl+Shift+1".into(),
            preset_clean: "Ctrl+Shift+0".into(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub active_preset_id: String,
    pub favorite_ids: Vec<String>,

    // Global audio toggles (note: hear_myself intentionally always starts OFF on launch!)
    pub voice_changer_enabled: bool,
    pub denoise_enabled: bool,
    pub noise_gate_enabled: bool,
    pub echo_cancel_enabled: bool,
    pub noise_gate_threshold_db: f32,
    pub input_gain_db: f32,
    pub monitor_volume: f32,

    // Device routing preferences
    pub input_device_id: Option<String>,
    pub virtual_output_device_id: Option<String>,
    pub monitor_output_device_id: Option<String>,
    pub auto_set_default_mic: bool,

    // Desktop integration
    pub close_to_tray: bool,
    pub autostart_enabled: bool,

    // User presets & per-preset live slider overrides
    pub custom_presets: Vec<VoicePreset>,
    pub preset_overrides: HashMap<String, DspParams>,
    pub ai_params: AiVoiceParams,
    pub hotkeys: HotkeyConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            active_preset_id: "clean".into(),
            favorite_ids: vec![
                "lobby-2014".into(),
                "kid".into(),
                "girl".into(),
                "deep-giant".into(),
            ],
            voice_changer_enabled: true,
            denoise_enabled: true,
            noise_gate_enabled: true,
            echo_cancel_enabled: true,
            noise_gate_threshold_db: -48.0,
            input_gain_db: 0.0,
            monitor_volume: 0.75,
            input_device_id: None,
            virtual_output_device_id: None,
            monitor_output_device_id: None,
            auto_set_default_mic: false,
            close_to_tray: true,
            autostart_enabled: false,
            custom_presets: Vec::new(),
            preset_overrides: HashMap::new(),
            ai_params: AiVoiceParams::default(),
            hotkeys: HotkeyConfig::default(),
        }
    }
}

impl AppConfig {
    pub fn config_path() -> PathBuf {
        if let Some(proj) = ProjectDirs::from("com", "voicecover", "VoiceCover") {
            proj.config_dir().join("config.json")
        } else {
            PathBuf::from("voicecover-config.json")
        }
    }

    pub fn load() -> Self {
        Self::load_from(&Self::config_path())
    }

    pub fn load_from(path: &Path) -> Self {
        match fs::read_to_string(path) {
            Ok(raw) => serde_json::from_str(&raw).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    pub fn save(&self) -> Result<()> {
        self.save_to(&Self::config_path())
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create config dir {}", parent.display()))?;
        }
        let json = serde_json::to_string_pretty(self)?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn preamp_params(&self, mic_muted: bool) -> GlobalPreampParams {
        GlobalPreampParams {
            voice_changer_enabled: self.voice_changer_enabled,
            mic_muted,
            denoise_enabled: self.denoise_enabled,
            noise_gate_enabled: self.noise_gate_enabled,
            echo_cancel_enabled: self.echo_cancel_enabled,
            noise_gate_threshold_db: self.noise_gate_threshold_db,
            input_gain_db: self.input_gain_db,
        }
    }

    pub fn routing_config(&self) -> AudioRoutingConfig {
        AudioRoutingConfig {
            input_device_id: self.input_device_id.clone(),
            virtual_output_device_id: self.virtual_output_device_id.clone(),
            monitor_output_device_id: self.monitor_output_device_id.clone(),
            auto_set_default_mic: self.auto_set_default_mic,
        }
    }

    pub fn all_presets(&self) -> Vec<VoicePreset> {
        let mut all = builtin_presets();
        all.extend(crate::ai::catalog::discover_custom_ai_presets());
        all.extend(self.custom_presets.iter().cloned());
        all
    }

    pub fn find_preset(&self, id: &str) -> Option<VoicePreset> {
        self.all_presets().into_iter().find(|p| p.id == id)
    }

    pub fn effective_params(&self, preset_id: &str) -> DspParams {
        if let Some(ov) = self.preset_overrides.get(preset_id) {
            return ov.sanitized();
        }
        self.find_preset(preset_id)
            .map(|p| p.params.sanitized())
            .unwrap_or_default()
    }

    pub fn update_active_params(&mut self, params: DspParams) {
        let sanitized = params.sanitized();
        if let Some(custom) = self
            .custom_presets
            .iter_mut()
            .find(|p| p.id == self.active_preset_id)
        {
            custom.params = sanitized;
        } else {
            self.preset_overrides
                .insert(self.active_preset_id.clone(), sanitized);
        }
    }

    pub fn reset_preset_to_factory(&mut self, preset_id: &str) -> DspParams {
        self.preset_overrides.remove(preset_id);
        self.effective_params(preset_id)
    }

    pub fn is_favorite(&self, preset_id: &str) -> bool {
        self.favorite_ids.iter().any(|id| id == preset_id)
    }

    pub fn toggle_favorite(&mut self, preset_id: &str) -> bool {
        if let Some(pos) = self.favorite_ids.iter().position(|id| id == preset_id) {
            self.favorite_ids.remove(pos);
            false
        } else {
            self.favorite_ids.push(preset_id.to_string());
            true
        }
    }

    pub fn save_as_custom_preset(&mut self, base_name: &str, params: DspParams) -> VoicePreset {
        let existing_ids: HashSet<String> = self.all_presets().into_iter().map(|p| p.id).collect();
        let slug_base: String = base_name
            .to_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
            .collect::<String>()
            .trim_matches('-')
            .to_string();
        let slug_base = if slug_base.is_empty() {
            "custom-voice".to_string()
        } else {
            format!("custom-{slug_base}")
        };

        let mut id = slug_base.clone();
        let mut suffix = 2usize;
        while existing_ids.contains(&id) {
            id = format!("{slug_base}-{suffix}");
            suffix += 1;
        }

        let preset = VoicePreset {
            id: id.clone(),
            name: base_name.trim().to_string(),
            tagline: "Custom user voice rack".into(),
            category: VoiceCategory::Custom,
            icon: "icons/sliders.svg".into(),
            is_custom: true,
            ai_model_id: None,
            params: params.sanitized(),
        };
        self.custom_presets.push(preset.clone());
        self.active_preset_id = id;
        preset
    }

    pub fn delete_custom_preset(&mut self, preset_id: &str) -> bool {
        let before = self.custom_presets.len();
        self.custom_presets.retain(|p| p.id != preset_id);
        self.favorite_ids.retain(|id| id != preset_id);
        self.preset_overrides.remove(preset_id);
        if self.active_preset_id == preset_id {
            self.active_preset_id = "clean".into();
        }
        self.custom_presets.len() < before
    }
}
