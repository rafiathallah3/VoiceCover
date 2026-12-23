use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;

use crate::platform::ControlEvent;

const TRAY_ICON_PNG: &[u8] = include_bytes!("../../assets/icon-64.png");

#[derive(Clone)]
pub struct TrayState {
    pub voice_changer_enabled: Arc<AtomicBool>,
    pub hear_myself: Arc<AtomicBool>,
    pub denoise_enabled: Arc<AtomicBool>,
    pub mic_muted: Arc<AtomicBool>,
}

impl Default for TrayState {
    fn default() -> Self {
        Self {
            voice_changer_enabled: Arc::new(AtomicBool::new(true)),
            hear_myself: Arc::new(AtomicBool::new(false)),
            denoise_enabled: Arc::new(AtomicBool::new(true)),
            mic_muted: Arc::new(AtomicBool::new(false)),
        }
    }
}

pub struct TrayHandle {
    state: TrayState,
    #[cfg(target_os = "linux")]
    handle: Option<ksni::blocking::Handle<LinuxTray>>,
    #[cfg(target_os = "windows")]
    _tray: Option<tray_icon::TrayIcon>,
}

impl TrayHandle {
    pub fn start(tx: Sender<ControlEvent>, initial_voice_changer: bool, initial_denoise: bool) -> Self {
        let state = TrayState::default();
        state
            .voice_changer_enabled
            .store(initial_voice_changer, Ordering::Relaxed);
        state
            .denoise_enabled
            .store(initial_denoise, Ordering::Relaxed);

        #[cfg(target_os = "linux")]
        {
            use ksni::blocking::TrayMethods;
            let icon = decode_argb32_icon();
            let tray = LinuxTray {
                tx,
                state: state.clone(),
                icon,
            };
            let handle = match tray.spawn() {
                Ok(h) => {
                    tracing::info!("Started Linux StatusNotifierItem system tray");
                    Some(h)
                }
                Err(e) => {
                    tracing::warn!("System tray unavailable on this session: {e}");
                    None
                }
            };
            Self { state, handle }
        }

        #[cfg(target_os = "windows")]
        {
            let tray = spawn_windows_tray(tx, state.clone());
            Self { state, _tray: tray }
        }
    }

    pub fn sync_state(
        &self,
        voice_changer: bool,
        hear_myself: bool,
        denoise: bool,
        mic_muted: bool,
    ) {
        self.state
            .voice_changer_enabled
            .store(voice_changer, Ordering::Relaxed);
        self.state
            .hear_myself
            .store(hear_myself, Ordering::Relaxed);
        self.state
            .denoise_enabled
            .store(denoise, Ordering::Relaxed);
        self.state.mic_muted.store(mic_muted, Ordering::Relaxed);

        #[cfg(target_os = "linux")]
        if let Some(h) = &self.handle {
            let _ = h.update(|_| {});
        }
    }

    pub fn shutdown(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(h) = self.handle.take() {
            h.shutdown();
        }
        #[cfg(target_os = "windows")]
        {
            self._tray = None;
        }
    }
}

impl Drop for TrayHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(target_os = "linux")]
struct LinuxTray {
    tx: Sender<ControlEvent>,
    state: TrayState,
    icon: Option<ksni::Icon>,
}

#[cfg(target_os = "linux")]
fn decode_argb32_icon() -> Option<ksni::Icon> {
    let img = image::load_from_memory(TRAY_ICON_PNG).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    // StatusNotifierItem expects network-byte-order ARGB32
    let mut argb = Vec::with_capacity((w * h * 4) as usize);
    for px in img.pixels() {
        let [r, g, b, a] = px.0;
        argb.push(a);
        argb.push(r);
        argb.push(g);
        argb.push(b);
    }
    Some(ksni::Icon {
        width: w as i32,
        height: h as i32,
        data: argb,
    })
}

#[cfg(target_os = "linux")]
impl ksni::Tray for LinuxTray {
    fn id(&self) -> String {
        "voicecover".into()
    }

    fn title(&self) -> String {
        "VoiceCover".into()
    }

    fn icon_pixmap(&self) -> Vec<ksni::Icon> {
        self.icon.clone().into_iter().collect()
    }

    fn icon_name(&self) -> String {
        if self.icon.is_some() {
            String::new()
        } else {
            "audio-input-microphone".into()
        }
    }

    fn activate(&mut self, _x: i32, _y: i32) {
        let _ = self.tx.send(ControlEvent::ShowWindow);
    }

    fn menu(&self) -> Vec<ksni::MenuItem<Self>> {
        use ksni::menu::*;
        let vc = self.state.voice_changer_enabled.load(Ordering::Relaxed);
        let hear = self.state.hear_myself.load(Ordering::Relaxed);
        let denoise = self.state.denoise_enabled.load(Ordering::Relaxed);
        let muted = self.state.mic_muted.load(Ordering::Relaxed);

        let quick_presets: &[(&str, &str)] = &[
            ("clean", "Clean Studio"),
            ("lobby-2014", "2014 Lobby Mic"),
            ("kid", "Kid Voice"),
            ("girl", "Girl Voice"),
            ("deep-giant", "Deep Giant"),
            ("robot", "Android / Robot"),
            ("demon-cave", "Demon / Cave"),
        ];

        let preset_items = quick_presets
            .iter()
            .map(|(id, label)| {
                let id_owned = (*id).to_string();
                StandardItem {
                    label: (*label).into(),
                    activate: Box::new(move |this: &mut Self| {
                        let _ = this.tx.send(ControlEvent::SelectPreset(id_owned.clone()));
                    }),
                    ..Default::default()
                }
                .into()
            })
            .collect();

        vec![
            StandardItem {
                label: "Open VoiceCover".into(),
                activate: Box::new(|this: &mut Self| {
                    let _ = this.tx.send(ControlEvent::ShowWindow);
                }),
                ..Default::default()
            }
            .into(),
            MenuItem::Separator,
            CheckmarkItem {
                label: "Voice Changer".into(),
                checked: vc,
                activate: Box::new(|this: &mut Self| {
                    let _ = this.tx.send(ControlEvent::ToggleVoiceChanger);
                }),
                ..Default::default()
            }
            .into(),
            CheckmarkItem {
                label: "Hear Myself".into(),
                checked: hear,
                activate: Box::new(|this: &mut Self| {
                    let _ = this.tx.send(ControlEvent::ToggleHearMyself);
                }),
                ..Default::default()
            }
            .into(),
            CheckmarkItem {
                label: "Noise Cancellation (RNNoise)".into(),
                checked: denoise,
                activate: Box::new(|this: &mut Self| {
                    let _ = this.tx.send(ControlEvent::ToggleDenoise);
                }),
                ..Default::default()
            }
            .into(),
            CheckmarkItem {
                label: "Mute Microphone".into(),
                checked: muted,
                activate: Box::new(|this: &mut Self| {
                    let _ = this.tx.send(ControlEvent::ToggleMute);
                }),
                ..Default::default()
            }
            .into(),
            SubMenu {
                label: "Quick Voices".into(),
                submenu: preset_items,
                ..Default::default()
            }
            .into(),
            MenuItem::Separator,
            StandardItem {
                label: "Quit VoiceCover".into(),
                activate: Box::new(|this: &mut Self| {
                    let _ = this.tx.send(ControlEvent::Quit);
                }),
                ..Default::default()
            }
            .into(),
        ]
    }
}

#[cfg(target_os = "windows")]
fn spawn_windows_tray(tx: Sender<ControlEvent>, _state: TrayState) -> Option<tray_icon::TrayIcon> {
    use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
    use tray_icon::{Icon, TrayIconBuilder};

    let img = image::load_from_memory(TRAY_ICON_PNG).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    let icon = Icon::from_rgba(img.into_raw(), w, h).ok()?;

    let menu = Menu::new();
    let show_item = MenuItem::new("Open VoiceCover", true, None);
    let vc_item = MenuItem::new("Toggle Voice Changer", true, None);
    let hear_item = MenuItem::new("Toggle Hear Myself", true, None);
    let denoise_item = MenuItem::new("Toggle Noise Cancellation", true, None);
    let mute_item = MenuItem::new("Toggle Mute Mic", true, None);
    let quit_item = MenuItem::new("Quit VoiceCover", true, None);

    let show_id = show_item.id().clone();
    let vc_id = vc_item.id().clone();
    let hear_id = hear_item.id().clone();
    let denoise_id = denoise_item.id().clone();
    let mute_id = mute_item.id().clone();
    let quit_id = quit_item.id().clone();

    let _ = menu.append(&show_item);
    let _ = menu.append(&PredefinedMenuItem::separator());
    let _ = menu.append(&vc_item);
    let _ = menu.append(&hear_item);
    let _ = menu.append(&denoise_item);
    let _ = menu.append(&mute_item);
    let _ = menu.append(&PredefinedMenuItem::separator());
    let _ = menu.append(&quit_item);

    let tray = TrayIconBuilder::new()
        .with_tooltip("VoiceCover")
        .with_icon(icon)
        .with_menu(Box::new(menu))
        .build()
        .ok()?;

    std::thread::Builder::new()
        .name("vc-win-tray".into())
        .spawn(move || {
            let rx = MenuEvent::receiver();
            while let Ok(ev) = rx.recv() {
                if ev.id == show_id {
                    let _ = tx.send(ControlEvent::ShowWindow);
                } else if ev.id == vc_id {
                    let _ = tx.send(ControlEvent::ToggleVoiceChanger);
                } else if ev.id == hear_id {
                    let _ = tx.send(ControlEvent::ToggleHearMyself);
                } else if ev.id == denoise_id {
                    let _ = tx.send(ControlEvent::ToggleDenoise);
                } else if ev.id == mute_id {
                    let _ = tx.send(ControlEvent::ToggleMute);
                } else if ev.id == quit_id {
                    let _ = tx.send(ControlEvent::Quit);
                    break;
                }
            }
        })
        .ok();

    Some(tray)
}
