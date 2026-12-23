use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use tracing::{info, warn};

use crate::config::HotkeyConfig;
use crate::platform::ControlEvent;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HotkeyPlatformMode {
    WaylandHyprlandIpc,
    NativeGlobalHotkeys,
}

pub fn detect_hotkey_mode() -> HotkeyPlatformMode {
    #[cfg(target_os = "linux")]
    {
        if std::env::var_os("WAYLAND_DISPLAY").is_some()
            || std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some()
        {
            return HotkeyPlatformMode::WaylandHyprlandIpc;
        }
    }
    HotkeyPlatformMode::NativeGlobalHotkeys
}

pub fn hyprland_snippet() -> String {
    [
        "# VoiceCover Hyprland keybinds (~/.config/hypr/hyprland.conf)",
        "bind = SUPER SHIFT, V, exec, voicecover ctl toggle",
        "bind = SUPER SHIFT, H, exec, voicecover ctl hear",
        "bind = SUPER SHIFT, M, exec, voicecover ctl mute",
        "bind = SUPER SHIFT, N, exec, voicecover ctl denoise",
        "bind = SUPER SHIFT, 1, exec, voicecover ctl preset lobby-2014",
        "bind = SUPER SHIFT, 2, exec, voicecover ctl preset kid",
        "bind = SUPER SHIFT, 3, exec, voicecover ctl preset girl",
        "bind = SUPER SHIFT, 0, exec, voicecover ctl preset clean",
    ]
    .join("\n")
}

#[derive(Clone)]
enum HotkeyAction {
    ToggleVoiceChanger,
    ToggleHearMyself,
    ToggleMute,
    SelectPreset(String),
}

/// Manages OS-native global hotkeys on Windows and Linux X11.
/// On Wayland/Hyprland, global grabs are intentionally skipped so the app never
/// fails or warns; Hyprland binds use `voicecover ctl ...` over the Unix socket.
pub struct HotkeyManagerHandle {
    _manager: Option<GlobalHotKeyManager>,
    stop: Arc<AtomicBool>,
    listener: Option<JoinHandle<()>>,
}

impl HotkeyManagerHandle {
    pub fn start(cfg: &HotkeyConfig, tx: Sender<ControlEvent>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        if detect_hotkey_mode() == HotkeyPlatformMode::WaylandHyprlandIpc {
            info!("Wayland session detected — global hotkeys served via `voicecover ctl` IPC");
            return Self {
                _manager: None,
                stop,
                listener: None,
            };
        }

        let manager = match GlobalHotKeyManager::new() {
            Ok(m) => m,
            Err(e) => {
                warn!("Could not initialize GlobalHotKeyManager: {e}");
                return Self {
                    _manager: None,
                    stop,
                    listener: None,
                };
            }
        };

        let mut map: HashMap<u32, HotkeyAction> = HashMap::new();
        let bindings = [
            (&cfg.toggle_voice_changer, HotkeyAction::ToggleVoiceChanger),
            (&cfg.toggle_hear_myself, HotkeyAction::ToggleHearMyself),
            (&cfg.toggle_mute, HotkeyAction::ToggleMute),
            (
                &cfg.preset_lobby_2014,
                HotkeyAction::SelectPreset("lobby-2014".into()),
            ),
            (
                &cfg.preset_clean,
                HotkeyAction::SelectPreset("clean".into()),
            ),
        ];

        for (combo, action) in bindings {
            if let Some(hk) = parse_hotkey(combo) {
                if manager.register(hk).is_ok() {
                    map.insert(hk.id(), action);
                } else {
                    warn!("Failed to register global hotkey '{combo}'");
                }
            }
        }

        if map.is_empty() {
            return Self {
                _manager: Some(manager),
                stop,
                listener: None,
            };
        }

        let stop_clone = stop.clone();
        let listener = thread::Builder::new()
            .name("vc-hotkeys".into())
            .spawn(move || {
                let rx = GlobalHotKeyEvent::receiver();
                while !stop_clone.load(Ordering::Relaxed) {
                    if let Ok(ev) = rx.recv_timeout(Duration::from_millis(80)) {
                        if ev.state == HotKeyState::Pressed {
                            if let Some(action) = map.get(&ev.id) {
                                let ctrl = match action {
                                    HotkeyAction::ToggleVoiceChanger => {
                                        ControlEvent::ToggleVoiceChanger
                                    }
                                    HotkeyAction::ToggleHearMyself => {
                                        ControlEvent::ToggleHearMyself
                                    }
                                    HotkeyAction::ToggleMute => ControlEvent::ToggleMute,
                                    HotkeyAction::SelectPreset(id) => {
                                        ControlEvent::SelectPreset(id.clone())
                                    }
                                };
                                let _ = tx.send(ctrl);
                            }
                        }
                    }
                }
            })
            .ok();

        Self {
            _manager: Some(manager),
            stop,
            listener,
        }
    }
}

impl Drop for HotkeyManagerHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.listener.take() {
            let _ = h.join();
        }
    }
}

fn parse_hotkey(spec: &str) -> Option<HotKey> {
    let mut mods = Modifiers::empty();
    let mut code = None;

    for raw in spec.split('+') {
        match raw.trim().to_ascii_lowercase().as_str() {
            "ctrl" | "control" => mods |= Modifiers::CONTROL,
            "shift" => mods |= Modifiers::SHIFT,
            "alt" => mods |= Modifiers::ALT,
            "super" | "meta" | "win" => mods |= Modifiers::META,
            "a" => code = Some(Code::KeyA),
            "b" => code = Some(Code::KeyB),
            "c" => code = Some(Code::KeyC),
            "d" => code = Some(Code::KeyD),
            "e" => code = Some(Code::KeyE),
            "f" => code = Some(Code::KeyF),
            "g" => code = Some(Code::KeyG),
            "h" => code = Some(Code::KeyH),
            "i" => code = Some(Code::KeyI),
            "j" => code = Some(Code::KeyJ),
            "k" => code = Some(Code::KeyK),
            "l" => code = Some(Code::KeyL),
            "m" => code = Some(Code::KeyM),
            "n" => code = Some(Code::KeyN),
            "o" => code = Some(Code::KeyO),
            "p" => code = Some(Code::KeyP),
            "q" => code = Some(Code::KeyQ),
            "r" => code = Some(Code::KeyR),
            "s" => code = Some(Code::KeyS),
            "t" => code = Some(Code::KeyT),
            "u" => code = Some(Code::KeyU),
            "v" => code = Some(Code::KeyV),
            "w" => code = Some(Code::KeyW),
            "x" => code = Some(Code::KeyX),
            "y" => code = Some(Code::KeyY),
            "z" => code = Some(Code::KeyZ),
            "0" => code = Some(Code::Digit0),
            "1" => code = Some(Code::Digit1),
            "2" => code = Some(Code::Digit2),
            "3" => code = Some(Code::Digit3),
            "4" => code = Some(Code::Digit4),
            "5" => code = Some(Code::Digit5),
            "6" => code = Some(Code::Digit6),
            "7" => code = Some(Code::Digit7),
            "8" => code = Some(Code::Digit8),
            "9" => code = Some(Code::Digit9),
            _ => {}
        }
    }

    code.map(|c| HotKey::new(if mods.is_empty() { None } else { Some(mods) }, c))
}
