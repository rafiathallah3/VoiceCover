/* DEV DIARY
 * [23/12/2026 14:22] Keeping AudioEngine + Tray + IPC inside a GPUI Global (`SharedRuntime`)
 * so closing the main window tears down GPU surfaces completely (0% idle GPU) while the
 * audio DSP + PipeWire virtual mic keep running silently in the tray, and clicking Open in
 * tray spawns a fresh window bound to the exact same live runtime.
 */

use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use gpui::prelude::*;
use gpui::{
    AnyWindowHandle, App, ClipboardItem, Context, FocusHandle, FontWeight, Global,
    InteractiveElement, IntoElement, KeyDownEvent, MouseButton, ParentElement, PathPromptOptions,
    Render, SharedString, StatefulInteractiveElement, Styled, Window, WindowBounds, WindowOptions,
    div, px, size, svg,
};
use tracing::{info, warn};

use crate::ai::catalog::{
    builtin_model_info, custom_models_dir, is_base_encoder_installed,
    is_cuda_runtime_available, is_model_index_installed, is_model_ready, is_rmvpe_installed,
};
use crate::ai::downloader::{
    open_custom_models_folder, spawn_download_model_index, spawn_download_rmvpe,
    spawn_download_voice_model, spawn_import_local_model, spawn_import_model_url,
    spawn_install_linux_cuda_runtime,
};
use crate::ai::{AiLatencyMode, AiRuntimeStatus, PitchCalibrationState};
use crate::audio::{AudioDeviceList, AudioEngine, AudioMeters};
use crate::config::AppConfig;
use crate::dsp::{DspParams, VoiceCategory, VoicePreset};
use crate::platform::autostart::set_autostart;
use crate::platform::hotkeys::{HotkeyManagerHandle, HotkeyPlatformMode, detect_hotkey_mode, hyprland_snippet};
use crate::platform::ipc::IpcServer;
use crate::platform::tray::TrayHandle;
use crate::platform::{ControlEvent, StatusSnapshot};
use crate::ui::components::{render_fader, render_vu_meter};
use crate::ui::theme::Theme;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NavTab {
    Voicebox,
    Favorites,
    Custom,
    AudioSetup,
    Hotkeys,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextFieldFocus {
    None,
    Search,
    CustomPresetName,
    ModelUrl,
}

/// Process-wide live runtime owned outside any individual window so close-to-tray
/// keeps the virtual mic & DSP running seamlessly.
pub struct RuntimeCore {
    pub config: AppConfig,
    pub engine: Option<AudioEngine>,
    pub devices: AudioDeviceList,
    pub mic_muted: bool,
    pub tray: TrayHandle,
    pub ipc: Option<IpcServer>,
    pub hotkeys: HotkeyManagerHandle,
    pub tx: Sender<ControlEvent>,
    pub rx: Receiver<ControlEvent>,
    pub window_handle: Option<AnyWindowHandle>,
    pub quit_requested: bool,
    pub toast: Option<String>,
}

impl RuntimeCore {
    pub fn active_preset(&self) -> VoicePreset {
        self.config
            .find_preset(&self.config.active_preset_id)
            .unwrap_or_else(|| self.config.all_presets().remove(0))
    }

    pub fn active_params(&self) -> DspParams {
        self.config.effective_params(&self.config.active_preset_id)
    }

    pub fn push_dsp_state(&self) {
        let active = self.active_preset();
        if let Some(engine) = &self.engine {
            engine.set_dsp_params(self.active_params());
            engine.set_preamp(self.config.preamp_params(self.mic_muted));
            engine.set_monitor_volume(self.config.monitor_volume);
            engine.set_ai_params(self.config.ai_params.clone());
            engine.set_ai_model(active.ai_model_id.clone());
        }
        let hear = self.engine.as_ref().map(|e| e.hear_myself()).unwrap_or(false);
        self.tray.sync_state(
            self.config.voice_changer_enabled,
            hear,
            self.config.denoise_enabled,
            self.mic_muted,
        );
    }

    pub fn select_preset(&mut self, id: &str) {
        if self.config.find_preset(id).is_some() {
            self.config.active_preset_id = id.to_string();
            // Auto-enable voice changer when picking a non-clean voice
            if id != "clean" && !self.config.voice_changer_enabled {
                self.config.voice_changer_enabled = true;
            }
            self.push_dsp_state();
            let _ = self.config.save();
        }
    }

    pub fn toggle_voice_changer(&mut self) {
        self.config.voice_changer_enabled = !self.config.voice_changer_enabled;
        self.push_dsp_state();
        let _ = self.config.save();
    }

    pub fn toggle_hear_myself(&mut self) {
        if let Some(engine) = &self.engine {
            let next = !engine.hear_myself();
            engine.set_hear_myself(next);
        }
        self.push_dsp_state();
    }

    pub fn toggle_denoise(&mut self) {
        self.config.denoise_enabled = !self.config.denoise_enabled;
        self.push_dsp_state();
        let _ = self.config.save();
    }

    pub fn toggle_mute(&mut self) {
        self.mic_muted = !self.mic_muted;
        self.push_dsp_state();
    }

    pub fn status_snapshot(&self) -> StatusSnapshot {
        let preset = self.active_preset();
        let meters = self.meters();
        let hear = self.engine.as_ref().map(|e| e.hear_myself()).unwrap_or(false);
        let vmic_name = self
            .engine
            .as_ref()
            .map(|e| e.virtual_mic_display_name())
            .unwrap_or_else(|| "Unavailable".into());
        StatusSnapshot {
            active_preset_id: preset.id,
            active_preset_name: preset.name,
            voice_changer_enabled: self.config.voice_changer_enabled,
            hear_myself: hear,
            denoise_enabled: self.config.denoise_enabled,
            mic_muted: self.mic_muted,
            virtual_mic_active: meters.virtual_mic_active,
            virtual_mic_name: vmic_name,
            engine_running: meters.engine_running,
        }
    }

    pub fn meters(&self) -> AudioMeters {
        self.engine
            .as_ref()
            .map(|e| e.read_meters())
            .unwrap_or_default()
    }

    pub fn refresh_devices(&mut self) {
        self.devices = AudioEngine::enumerate_devices();
    }

    pub fn reconfigure_audio(&mut self) {
        let routing = self.config.routing_config();
        if let Some(engine) = &mut self.engine {
            if let Err(e) = engine.reconfigure(routing) {
                warn!("Audio reconfigure error: {e:#}");
                self.toast = Some(format!("Audio switch warning: {e}"));
            }
        }
        let _ = self.config.save();
    }

    pub fn shutdown(&mut self) {
        let _ = self.config.save();
        if let Some(engine) = &mut self.engine {
            engine.shutdown();
        }
        self.engine = None;
        if let Some(ipc) = &mut self.ipc {
            ipc.shutdown();
        }
        self.ipc = None;
        self.tray.shutdown();
    }
}

#[derive(Clone)]
pub struct SharedRuntime(pub Arc<Mutex<RuntimeCore>>);

impl Global for SharedRuntime {}

/// Opens (or focuses) the main VoiceCover studio window.
pub fn open_or_focus_main_window(cx: &mut App) {
    let runtime = cx.global::<SharedRuntime>().0.clone();

    // If window is already open, activate it
    if let Ok(guard) = runtime.lock() {
        if let Some(handle) = guard.window_handle {
            let _ = handle.update(cx, |_, window, _| {
                window.activate_window();
            });
            cx.activate(true);
            return;
        }
    }

    let bounds = gpui::Bounds::centered(None, size(px(1200.0), px(750.0)), cx);
    let options = WindowOptions {
        window_bounds: Some(WindowBounds::Windowed(bounds)),
        window_min_size: Some(size(px(940.0), px(620.0))),
        titlebar: Some(gpui::TitlebarOptions {
            title: Some(SharedString::from("VoiceCover")),
            ..Default::default()
        }),
        app_id: Some("voicecover".into()),
        ..Default::default()
    };

    let runtime_for_open = runtime.clone();
    let open_task = cx.open_window(options, move |window, cx| {
        let runtime_close = runtime.clone();
        window.on_window_should_close(cx, move |_window, cx| {
            let (close_to_tray, quit_req) = runtime_close
                .lock()
                .map(|r| (r.config.close_to_tray, r.quit_requested))
                .unwrap_or((false, true));

            if quit_req || !close_to_tray {
                if let Ok(mut r) = runtime_close.lock() {
                    r.window_handle = None;
                    r.shutdown();
                }
                cx.quit();
                true
            } else {
                // Close window surface to save GPU/CPU while audio keeps running in system tray
                if let Ok(mut r) = runtime_close.lock() {
                    r.window_handle = None;
                }
                info!("Window hidden to system tray (audio engine stays active)");
                true
            }
        });

        cx.new(|cx| VoiceCoverApp::new(runtime.clone(), cx))
    });

    cx.spawn(async move |cx| match open_task.await {
        Ok(win_handle) => {
            if let Ok(mut r) = runtime_for_open.lock() {
                r.window_handle = Some(win_handle.into());
            }
            let _ = cx.update(|cx| cx.activate(true));
        }
        Err(e) => {
            warn!("Failed to open VoiceCover window: {e:#}");
        }
    })
    .detach();
}

/// Spawns a background GPUI task that polls `ControlEvent`s from the tray,
/// `voicecover ctl` IPC, and OS hotkeys even while the window is hidden to tray.
pub fn spawn_control_event_loop(cx: &mut App) {
    let runtime = cx.global::<SharedRuntime>().0.clone();
    cx.spawn(async move |cx| {
        loop {
            cx.background_executor()
                .timer(Duration::from_millis(45))
                .await;

            let mut events = Vec::new();
            if let Ok(r) = runtime.lock() {
                while let Ok(ev) = r.rx.try_recv() {
                    events.push(ev);
                }
            }

            if events.is_empty() {
                continue;
            }

            let mut should_show = false;
            let mut should_hide = false;
            let mut should_quit = false;

            for ev in events {
                match ev {
                    ControlEvent::ToggleVoiceChanger => {
                        if let Ok(mut r) = runtime.lock() {
                            r.toggle_voice_changer();
                        }
                    }
                    ControlEvent::ToggleHearMyself => {
                        if let Ok(mut r) = runtime.lock() {
                            r.toggle_hear_myself();
                        }
                    }
                    ControlEvent::ToggleDenoise => {
                        if let Ok(mut r) = runtime.lock() {
                            r.toggle_denoise();
                        }
                    }
                    ControlEvent::ToggleMute => {
                        if let Ok(mut r) = runtime.lock() {
                            r.toggle_mute();
                        }
                    }
                    ControlEvent::SelectPreset(id) => {
                        if let Ok(mut r) = runtime.lock() {
                            r.select_preset(&id);
                        }
                    }
                    ControlEvent::ReloadAiModel(model_id) => {
                        if let Ok(r) = runtime.lock() {
                            if let Some(eng) = &r.engine {
                                if let Some(id) = model_id {
                                    if r.active_preset().ai_model_id.as_deref() == Some(id.as_str()) {
                                        eng.set_ai_model(Some(id));
                                    }
                                }
                                eng.reload_ai_model();
                            }
                        }
                    }
                    ControlEvent::ShowWindow => {
                        should_show = true;
                    }
                    ControlEvent::HideWindow => {
                        should_hide = true;
                    }
                    ControlEvent::Quit => {
                        should_quit = true;
                    }
                    ControlEvent::GetStatus(reply) => {
                        if let Ok(r) = runtime.lock() {
                            let _ = reply.send(r.status_snapshot());
                        }
                    }
                }
            }

            let _ = cx.update(|cx| {
                if should_quit {
                    if let Ok(mut r) = runtime.lock() {
                        r.quit_requested = true;
                        r.shutdown();
                    }
                    cx.quit();
                    return;
                }
                if should_show {
                    open_or_focus_main_window(cx);
                }
                if should_hide {
                    if let Ok(mut r) = runtime.lock() {
                        if let Some(handle) = r.window_handle.take() {
                            let _ = handle.update(cx, |_, window, _| {
                                window.remove_window();
                            });
                        }
                    }
                }
                // Notify open window to repaint immediately after external tray/IPC state change
                if let Ok(r) = runtime.lock() {
                    if let Some(handle) = r.window_handle {
                        let _ = handle.update(cx, |_, window, _| {
                            window.refresh();
                        });
                    }
                }
            });
        }
    })
    .detach();
}

pub struct VoiceCoverApp {
    runtime: Arc<Mutex<RuntimeCore>>,
    nav: NavTab,
    category_filter: Option<VoiceCategory>,
    search_query: String,
    custom_name_input: String,
    model_url_input: String,
    saving_custom: bool,
    focused_field: TextFieldFocus,
    focus_handle: FocusHandle,
    copied_hyprland: bool,
    last_applied_cal_f0: Option<f32>,
    meters: AudioMeters,
}

impl VoiceCoverApp {
    pub fn new(runtime: Arc<Mutex<RuntimeCore>>, cx: &mut Context<Self>) -> Self {
        let focus_handle = cx.focus_handle();

        // 30 Hz live meter refresh ONLY while this view/window exists;
        // automatically stops when the window closes to system tray (zero leaks).
        let rt_poll = runtime.clone();
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(50))
                    .await;
                let (meters, cal_done) = rt_poll
                    .lock()
                    .map(|r| {
                        let m = r.meters();
                        let cal = r.engine.as_ref().map(|e| e.calibration_state());
                        (m, cal)
                    })
                    .unwrap_or((AudioMeters::default(), None));
                let alive = this
                    .update(cx, |view, cx| {
                        view.meters = meters;
                        if let Some(PitchCalibrationState::Done {
                            detected_f0_hz,
                            recommended_st,
                        }) = cal_done
                        {
                            let already_applied = view
                                .last_applied_cal_f0
                                .map(|prev| (prev - detected_f0_hz).abs() < 0.05)
                                .unwrap_or(false);
                            if !already_applied {
                                view.last_applied_cal_f0 = Some(detected_f0_hz);
                                if let Ok(mut r) = view.runtime.lock() {
                                    r.config.ai_params.pitch_transpose = recommended_st;
                                    r.push_dsp_state();
                                    let _ = r.config.save();
                                }
                            }
                        } else if matches!(cal_done, Some(PitchCalibrationState::Recording { .. })) {
                            view.last_applied_cal_f0 = None;
                        }
                        cx.notify();
                    })
                    .is_ok();
                if !alive {
                    break;
                }
            }
        })
        .detach();

        let initial_nav = match std::env::var("VOICECOVER_START_NAV").as_deref() {
            Ok("setup") => NavTab::AudioSetup,
            Ok("hotkeys") => NavTab::Hotkeys,
            _ => NavTab::Voicebox,
        };
        let initial_category = match std::env::var("VOICECOVER_START_CATEGORY").as_deref() {
            Ok("retro") => Some(VoiceCategory::RetroComms),
            Ok("studio") => Some(VoiceCategory::Clean),
            Ok("scifi") => Some(VoiceCategory::SciFiFx),
            _ => None,
        };

        Self {
            runtime,
            nav: initial_nav,
            category_filter: initial_category,
            search_query: String::new(),
            custom_name_input: String::new(),
            model_url_input: String::new(),
            saving_custom: false,
            focused_field: TextFieldFocus::None,
            focus_handle,
            copied_hyprland: false,
            last_applied_cal_f0: None,
            meters: AudioMeters::default(),
        }
    }

    fn handle_key_down(&mut self, ev: &KeyDownEvent, _window: &mut Window, cx: &mut Context<Self>) {
        if self.focused_field == TextFieldFocus::None {
            return;
        }

        let key = ev.keystroke.key.as_str();

        // Support Ctrl+V / Cmd+V paste for Model URL input
        if (ev.keystroke.modifiers.control || ev.keystroke.modifiers.platform)
            && key.eq_ignore_ascii_case("v")
        {
            if let Some(item) = cx.read_from_clipboard() {
                if let Some(text) = item.text() {
                    let clean = text.trim();
                    match self.focused_field {
                        TextFieldFocus::ModelUrl => {
                            let rem = 512usize.saturating_sub(self.model_url_input.len());
                            self.model_url_input.push_str(&clean.chars().take(rem).collect::<String>());
                        }
                        TextFieldFocus::Search => {
                            let rem = 36usize.saturating_sub(self.search_query.len());
                            self.search_query.push_str(&clean.chars().take(rem).collect::<String>());
                        }
                        TextFieldFocus::CustomPresetName => {
                            let rem = 36usize.saturating_sub(self.custom_name_input.len());
                            self.custom_name_input.push_str(&clean.chars().take(rem).collect::<String>());
                        }
                        TextFieldFocus::None => {}
                    }
                }
            }
            cx.notify();
            return;
        }

        let (target, max_len) = match self.focused_field {
            TextFieldFocus::Search => (&mut self.search_query, 36usize),
            TextFieldFocus::CustomPresetName => (&mut self.custom_name_input, 36usize),
            TextFieldFocus::ModelUrl => (&mut self.model_url_input, 512usize),
            TextFieldFocus::None => return,
        };

        match key {
            "backspace" => {
                target.pop();
            }
            "escape" => {
                if self.focused_field == TextFieldFocus::Search {
                    self.search_query.clear();
                } else if self.focused_field == TextFieldFocus::CustomPresetName {
                    self.saving_custom = false;
                }
                self.focused_field = TextFieldFocus::None;
            }
            "enter" => {
                if self.focused_field == TextFieldFocus::CustomPresetName {
                    self.commit_save_custom();
                } else if self.focused_field == TextFieldFocus::ModelUrl {
                    self.trigger_import_model_url(cx);
                }
                self.focused_field = TextFieldFocus::None;
            }
            "space" => {
                if target.len() < max_len && self.focused_field != TextFieldFocus::ModelUrl {
                    target.push(' ');
                }
            }
            _ => {
                if let Some(ch) = &ev.keystroke.key_char {
                    if !ev.keystroke.modifiers.control && !ev.keystroke.modifiers.platform {
                        for c in ch.chars() {
                            if !c.is_control() && target.len() < max_len {
                                target.push(c);
                            }
                        }
                    }
                }
            }
        }
        cx.notify();
    }

    fn trigger_import_local_model(&mut self, cx: &mut Context<Self>) {
        let rt = self.runtime.clone();
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: false,
            prompt: Some("Select RVC v2 Model (.pth, .zip, or .onnx)".into()),
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                if let Some(path) = paths.into_iter().next() {
                    if let Ok(r) = rt.lock() {
                        if let Some(eng) = &r.engine {
                            let slot = eng.ai_status_slot();
                            let tx_cb = r.tx.clone();
                            spawn_import_local_model(path, slot, move |new_id| {
                                let _ = tx_cb.send(ControlEvent::SelectPreset(new_id));
                            });
                        }
                    }
                    let _ = this.update(cx, |_, cx| cx.notify());
                }
            }
        })
        .detach();
    }

    fn trigger_import_model_url(&mut self, cx: &mut Context<Self>) {
        let url = self.model_url_input.trim().to_string();
        if url.is_empty() {
            return;
        }
        let rt = self.runtime.clone();
        if let Ok(r) = rt.lock() {
            if let Some(eng) = &r.engine {
                let slot = eng.ai_status_slot();
                let tx_cb = r.tx.clone();
                self.model_url_input.clear();
                spawn_import_model_url(url, slot, move |new_id| {
                    let _ = tx_cb.send(ControlEvent::SelectPreset(new_id));
                });
            }
        }
        cx.notify();
    }

    fn commit_save_custom(&mut self) {
        let name = self.custom_name_input.trim().to_string();
        if name.is_empty() {
            return;
        }
        if let Ok(mut r) = self.runtime.lock() {
            let params = r.active_params();
            r.config.save_as_custom_preset(&name, params);
            r.push_dsp_state();
            let _ = r.config.save();
        }
        self.custom_name_input.clear();
        self.saving_custom = false;
    }

    fn update_param(&mut self, mutate: impl FnOnce(&mut DspParams), cx: &mut Context<Self>) {
        if let Ok(mut r) = self.runtime.lock() {
            let mut p = r.active_params();
            mutate(&mut p);
            r.config.update_active_params(p);
            r.push_dsp_state();
        }
        cx.notify();
    }

    fn render_header(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (vmic_active, vmic_name) = self
            .runtime
            .lock()
            .map(|r| {
                let m = r.meters();
                let name = r
                    .engine
                    .as_ref()
                    .map(|e| e.virtual_mic_display_name())
                    .unwrap_or_else(|| "Audio Offline".into());
                (m.virtual_mic_active, name)
            })
            .unwrap_or((false, "Audio Offline".into()));

        let search_focused = self.focused_field == TextFieldFocus::Search;
        let search_display = if self.search_query.is_empty() {
            "Search voices (2014 lobby, kid, girl, robot...)".to_string()
        } else {
            self.search_query.clone()
        };
        let search_is_empty = self.search_query.is_empty();

        div()
            .h(px(58.0))
            .w_full()
            .px(px(18.0))
            .bg(Theme::surface())
            .border_b_1()
            .border_color(Theme::border())
            .flex()
            .items_center()
            .justify_between()
            .gap(px(16.0))
            // Brand: Acoustic Veil two-tone vector stack + wordmark
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.0))
                    .child(
                        div()
                            .relative()
                            .w(px(32.0))
                            .h(px(32.0))
                            .child(
                                svg()
                                    .path("logo_base.svg")
                                    .size(px(32.0))
                                    .text_color(Theme::ink()),
                            )
                            .child(
                                svg()
                                    .path("logo_accent.svg")
                                    .size(px(32.0))
                                    .text_color(Theme::accent())
                                    .absolute()
                                    .inset_0(),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(Theme::ink())
                                    .child("VoiceCover"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(Theme::ink_muted())
                                    .child("REAL-TIME STUDIO"),
                            ),
                    ),
            )
            // Center Search bar
            .child(
                div()
                    .id("search-box")
                    .w(px(340.0))
                    .h(px(34.0))
                    .px(px(10.0))
                    .rounded(px(8.0))
                    .bg(Theme::surface_alt())
                    .border_1()
                    .border_color(if search_focused {
                        Theme::accent()
                    } else {
                        Theme::border()
                    })
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .cursor_text()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, window, cx| {
                            this.focused_field = TextFieldFocus::Search;
                            this.nav = NavTab::Voicebox;
                            window.focus(&this.focus_handle, cx);
                            cx.notify();
                        }),
                    )
                    .child(
                        svg()
                            .path("icons/search.svg")
                            .size(px(14.0))
                            .text_color(Theme::ink_muted()),
                    )
                    .child(
                        div()
                            .flex_1()
                            .text_xs()
                            .text_color(if search_is_empty {
                                Theme::ink_muted()
                            } else {
                                Theme::ink()
                            })
                            .child(if search_focused && !search_is_empty {
                                format!("{search_display}|")
                            } else {
                                search_display
                            }),
                    )
                    .when(!search_is_empty, |el| {
                        el.child(
                            div()
                                .id("clear-search")
                                .px(px(6.0))
                                .py(px(2.0))
                                .rounded(px(4.0))
                                .text_xs()
                                .text_color(Theme::ink_muted())
                                .hover(|s| s.bg(Theme::border()).text_color(Theme::ink()))
                                .cursor_pointer()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, _, _, cx| {
                                        this.search_query.clear();
                                        cx.notify();
                                    }),
                                )
                                .child("Clear"),
                        )
                    }),
            )
            // Right Virtual Mic status pill
            .child(
                div()
                    .id("vmic-status-pill")
                    .px(px(10.0))
                    .py(px(6.0))
                    .rounded(px(999.0))
                    .bg(if vmic_active {
                        Theme::emerald_soft()
                    } else {
                        Theme::amber_soft()
                    })
                    .border_1()
                    .border_color(if vmic_active {
                        Theme::emerald()
                    } else {
                        Theme::amber()
                    })
                    .flex()
                    .items_center()
                    .gap(px(7.0))
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.nav = NavTab::AudioSetup;
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .w(px(7.0))
                            .h(px(7.0))
                            .rounded_full()
                            .bg(if vmic_active {
                                Theme::emerald()
                            } else {
                                Theme::amber()
                            }),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(Theme::ink())
                            .child(if vmic_active {
                                format!("{vmic_name} Ready")
                            } else {
                                "Virtual Mic Setup Needed".to_string()
                            }),
                    ),
            )
    }

    fn render_sidebar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let nav_item = |id: &'static str,
                        tab: NavTab,
                        icon: &'static str,
                        label: &'static str,
                        cx: &mut Context<Self>| {
            let active = self.nav == tab;
            div()
                .id(id)
                .w_full()
                .px(px(11.0))
                .py(px(9.0))
                .rounded(px(8.0))
                .bg(if active {
                    Theme::surface()
                } else {
                    Theme::sidebar()
                })
                .border_1()
                .border_color(if active {
                    Theme::border()
                } else {
                    Theme::sidebar()
                })
                .hover(|s| s.bg(Theme::surface_hover()))
                .flex()
                .items_center()
                .gap(px(9.0))
                .cursor_pointer()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        this.nav = tab;
                        this.focused_field = TextFieldFocus::None;
                        cx.notify();
                    }),
                )
                .child(
                    svg()
                        .path(icon)
                        .size(px(15.0))
                        .text_color(if active {
                            Theme::accent()
                        } else {
                            Theme::ink_secondary()
                        }),
                )
                .child(
                    div()
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(if active {
                            Theme::ink()
                        } else {
                            Theme::ink_secondary()
                        })
                        .child(label),
                )
        };

        div()
            .w(px(196.0))
            .h_full()
            .bg(Theme::sidebar())
            .border_r_1()
            .border_color(Theme::border())
            .p(px(12.0))
            .flex()
            .flex_col()
            .justify_between()
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .child(
                        div()
                            .px(px(10.0))
                            .pb(px(4.0))
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(Theme::ink_muted())
                            .child("VOICES"),
                    )
                    .child(nav_item(
                        "nav-voicebox",
                        NavTab::Voicebox,
                        "icons/wave.svg",
                        "Voicebox",
                        cx,
                    ))
                    .child(nav_item(
                        "nav-favorites",
                        NavTab::Favorites,
                        "icons/star.svg",
                        "Favorites",
                        cx,
                    ))
                    .child(nav_item(
                        "nav-custom",
                        NavTab::Custom,
                        "icons/sliders.svg",
                        "Custom Racks",
                        cx,
                    ))
                    .child(
                        div()
                            .h(px(1.0))
                            .w_full()
                            .my(px(10.0))
                            .bg(Theme::border()),
                    )
                    .child(
                        div()
                            .px(px(10.0))
                            .pb(px(4.0))
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(Theme::ink_muted())
                            .child("STUDIO"),
                    )
                    .child(nav_item(
                        "nav-audio",
                        NavTab::AudioSetup,
                        "icons/settings.svg",
                        "Audio & Setup",
                        cx,
                    ))
                    .child(nav_item(
                        "nav-hotkeys",
                        NavTab::Hotkeys,
                        "icons/keyboard.svg",
                        "Hotkeys & IPC",
                        cx,
                    )),
            )
            // Bottom Quit button so users always have an explicit clean exit in-app too
            .child(
                div()
                    .id("sidebar-quit")
                    .w_full()
                    .px(px(11.0))
                    .py(px(8.0))
                    .rounded(px(8.0))
                    .border_1()
                    .border_color(Theme::border())
                    .bg(Theme::surface())
                    .hover(|s| s.bg(Theme::danger_soft()).border_color(Theme::danger()))
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            if let Ok(mut r) = this.runtime.lock() {
                                r.quit_requested = true;
                                r.shutdown();
                            }
                            cx.quit();
                        }),
                    )
                    .child(
                        svg()
                            .path("icons/power.svg")
                            .size(px(14.0))
                            .text_color(Theme::ink_secondary()),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(Theme::ink_secondary())
                            .child("Quit VoiceCover"),
                    ),
            )
    }

    fn render_voice_grid(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (all_presets, active_id, favorites) = self
            .runtime
            .lock()
            .map(|r| {
                (
                    r.config.all_presets(),
                    r.config.active_preset_id.clone(),
                    r.config.favorite_ids.clone(),
                )
            })
            .unwrap_or_default();

        let query = self.search_query.trim().to_lowercase();
        let filtered: Vec<VoicePreset> = all_presets
            .into_iter()
            .filter(|p| match self.nav {
                NavTab::Favorites => favorites.iter().any(|f| f == &p.id),
                NavTab::Custom => p.is_custom,
                _ => true,
            })
            .filter(|p| {
                if self.nav == NavTab::Voicebox {
                    self.category_filter.map(|c| p.category == c).unwrap_or(true)
                } else {
                    true
                }
            })
            .filter(|p| {
                if query.is_empty() {
                    true
                } else {
                    p.name.to_lowercase().contains(&query)
                        || p.tagline.to_lowercase().contains(&query)
                        || p.category.label().to_lowercase().contains(&query)
                }
            })
            .collect();

        let title = match self.nav {
            NavTab::Voicebox => "Voicebox",
            NavTab::Favorites => "Favorite Voices",
            NavTab::Custom => "Custom Voice Racks",
            _ => "Voicebox",
        };

        // Category pills row
        let mut pills = div().flex().items_center().gap(px(6.0)).flex_wrap();
        if self.nav == NavTab::Voicebox {
            let all_active = self.category_filter.is_none();
            pills = pills.child(
                div()
                    .id("cat-all")
                    .px(px(10.0))
                    .py(px(5.0))
                    .rounded(px(999.0))
                    .bg(if all_active {
                        Theme::ink()
                    } else {
                        Theme::surface()
                    })
                    .border_1()
                    .border_color(if all_active {
                        Theme::ink()
                    } else {
                        Theme::border()
                    })
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(if all_active {
                        Theme::ink_on_dark()
                    } else {
                        Theme::ink_secondary()
                    })
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(|this, _, _, cx| {
                            this.category_filter = None;
                            cx.notify();
                        }),
                    )
                    .child("All"),
            );

            for cat in VoiceCategory::ALL_FILTERS {
                let is_active = self.category_filter == Some(cat);
                pills = pills.child(
                    div()
                        .id(SharedString::from(format!("cat-{:?}", cat)))
                        .px(px(10.0))
                        .py(px(5.0))
                        .rounded(px(999.0))
                        .bg(if is_active {
                            Theme::ink()
                        } else {
                            Theme::surface()
                        })
                        .border_1()
                        .border_color(if is_active {
                            Theme::ink()
                        } else {
                            Theme::border()
                        })
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(if is_active {
                            Theme::ink_on_dark()
                        } else {
                            Theme::ink_secondary()
                        })
                        .cursor_pointer()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                this.category_filter = Some(cat);
                                cx.notify();
                            }),
                        )
                        .child(cat.short_label()),
                );
            }
        }

        // Voice cards grid
        let mut grid = div().flex().flex_wrap().gap(px(12.0)).w_full();
        for preset in filtered {
            let is_selected = preset.id == active_id;
            let is_fav = favorites.iter().any(|f| f == &preset.id);
            let preset_id_click = preset.id.clone();
            let preset_id_fav = preset.id.clone();
            let preset_id_del = preset.id.clone();
            let is_custom = preset.is_custom;
            let is_ai = preset.ai_model_id.is_some();
            let ai_ready = preset
                .ai_model_id
                .as_deref()
                .map(is_model_ready)
                .unwrap_or(false);

            grid = grid.child(
                div()
                    .id(SharedString::from(format!("card-{}", preset.id)))
                    .w(px(176.0))
                    .h(px(136.0))
                    .p(px(14.0))
                    .rounded(px(12.0))
                    .bg(if is_selected {
                        Theme::accent_soft()
                    } else {
                        Theme::surface()
                    })
                    .border_1()
                    .border_color(if is_selected {
                        Theme::accent()
                    } else {
                        Theme::border()
                    })
                    .hover(|s| {
                        s.border_color(if is_selected {
                            Theme::accent()
                        } else {
                            Theme::border_strong()
                        })
                    })
                    .flex()
                    .flex_col()
                    .justify_between()
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            if let Ok(mut r) = this.runtime.lock() {
                                r.select_preset(&preset_id_click);
                            }
                            cx.notify();
                        }),
                    )
                    // Top row: Icon badge + Favorite/Delete actions
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .w(px(36.0))
                                    .h(px(36.0))
                                    .rounded(px(9.0))
                                    .bg(if is_selected {
                                        Theme::accent()
                                    } else {
                                        Theme::surface_alt()
                                    })
                                    .border_1()
                                    .border_color(if is_selected {
                                        Theme::accent()
                                    } else {
                                        Theme::border()
                                    })
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .child(
                                        svg()
                                            .path(SharedString::from(preset.icon.clone()))
                                            .size(px(17.0))
                                            .text_color(if is_selected {
                                                Theme::surface()
                                            } else {
                                                Theme::ink()
                                            }),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(4.0))
                                    .when(is_ai, |el| {
                                        el.child(
                                            div()
                                                .px(px(6.0))
                                                .py(px(2.0))
                                                .rounded(px(999.0))
                                                .bg(if ai_ready {
                                                    Theme::emerald_soft()
                                                } else {
                                                    Theme::accent_soft()
                                                })
                                                .border_1()
                                                .border_color(if ai_ready {
                                                    Theme::emerald()
                                                } else {
                                                    Theme::accent_border()
                                                })
                                                .text_xs()
                                                .font_weight(FontWeight::BOLD)
                                                .text_color(Theme::ink())
                                                .child(if ai_ready { "AI" } else { "AI ↓" }),
                                        )
                                    })
                                    .when(is_custom, |el| {
                                        el.child(
                                            div()
                                                .id(SharedString::from(format!(
                                                    "del-{}",
                                                    preset.id
                                                )))
                                                .p(px(4.0))
                                                .rounded(px(6.0))
                                                .hover(|s| s.bg(Theme::danger_soft()))
                                                .cursor_pointer()
                                                .on_mouse_down(
                                                    MouseButton::Left,
                                                    cx.listener(move |this, _, _, cx| {
                                                        if let Ok(mut r) = this.runtime.lock() {
                                                            r.config
                                                                .delete_custom_preset(&preset_id_del);
                                                            r.push_dsp_state();
                                                            let _ = r.config.save();
                                                        }
                                                        cx.notify();
                                                    }),
                                                )
                                                .child(
                                                    svg()
                                                        .path("icons/trash.svg")
                                                        .size(px(13.0))
                                                        .text_color(Theme::danger()),
                                                ),
                                        )
                                    })
                                    .child(
                                        div()
                                            .id(SharedString::from(format!("fav-{}", preset.id)))
                                            .p(px(4.0))
                                            .rounded(px(6.0))
                                            .hover(|s| s.bg(Theme::surface_hover()))
                                            .cursor_pointer()
                                            .on_mouse_down(
                                                MouseButton::Left,
                                                cx.listener(move |this, _, _, cx| {
                                                    if let Ok(mut r) = this.runtime.lock() {
                                                        r.config.toggle_favorite(&preset_id_fav);
                                                        let _ = r.config.save();
                                                    }
                                                    cx.notify();
                                                }),
                                            )
                                            .child(
                                                svg()
                                                    .path(if is_fav {
                                                        "icons/star_filled.svg"
                                                    } else {
                                                        "icons/star.svg"
                                                    })
                                                    .size(px(14.0))
                                                    .text_color(if is_fav {
                                                        Theme::amber()
                                                    } else {
                                                        Theme::ink_muted()
                                                    }),
                                            ),
                                    ),
                            ),
                    )
                    // Bottom text block
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .child(
                                        div()
                                            .text_sm()
                                            .font_weight(FontWeight::BOLD)
                                            .text_color(Theme::ink())
                                            .child(preset.name),
                                    )
                                    .when(is_selected, |el| {
                                        el.child(
                                            div()
                                                .w(px(7.0))
                                                .h(px(7.0))
                                                .rounded_full()
                                                .bg(Theme::accent()),
                                        )
                                    }),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(Theme::ink_secondary())
                                    .child(preset.tagline),
                            ),
                    ),
            );
        }

        div()
            .id("voicebox-scroll")
            .flex_1()
            .h_full()
            .overflow_y_scroll()
            .p(px(20.0))
            .bg(Theme::canvas())
            .flex()
            .flex_col()
            .gap(px(16.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .child(
                        div()
                            .text_lg()
                            .font_weight(FontWeight::BOLD)
                            .text_color(Theme::ink())
                            .child(title),
                    )
                    .child(pills),
            )
            .child(grid)
    }

    fn render_inspector_rack(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (preset, params, ai_params, ai_status) = self
            .runtime
            .lock()
            .map(|r| {
                (
                    r.active_preset(),
                    r.active_params(),
                    r.config.ai_params.clone(),
                    r.engine
                        .as_ref()
                        .map(|e| e.ai_status())
                        .unwrap_or(AiRuntimeStatus::Unloaded),
                )
            })
            .unwrap_or_else(|_| {
                (
                    crate::dsp::builtin_presets().remove(0),
                    DspParams::default(),
                    crate::ai::AiVoiceParams::default(),
                    AiRuntimeStatus::Unloaded,
                )
            });

        if let Some(model_id) = preset.ai_model_id.clone() {
            return self
                .render_ai_inspector_rack(preset, model_id, ai_params, ai_status, cx)
                .into_any_element();
        }

        let preset_id_reset = preset.id.clone();

        let make_slider = |id: &'static str,
                           label: &'static str,
                           readout: String,
                           val: f32,
                           min: f32,
                           max: f32,
                           accent: bool,
                           updater: fn(&mut DspParams, f32),
                           cx: &mut Context<Self>| {
            let view = cx.entity().clone();
            render_fader(id, label, readout, val, min, max, accent, move |next, _, cx| {
                view.update(cx, |this, cx| {
                    this.update_param(|p| updater(p, next), cx);
                });
            })
        };

        let mut rack = div()
            .id("inspector-scroll")
            .w(px(306.0))
            .h_full()
            .overflow_y_scroll()
            .bg(Theme::surface())
            .border_l_1()
            .border_color(Theme::border())
            .p(px(16.0))
            .flex()
            .flex_col()
            .gap(px(14.0));

        // Header
        rack = rack.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .pb(px(10.0))
                .border_b_1()
                .border_color(Theme::border())
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::BOLD)
                                .text_color(Theme::accent())
                                .child("LIVE VOICE RACK"),
                        )
                        .child(
                            div()
                                .text_base()
                                .font_weight(FontWeight::BOLD)
                                .text_color(Theme::ink())
                                .child(preset.name),
                        ),
                )
                .child(
                    div()
                        .id("reset-preset-btn")
                        .px(px(8.0))
                        .py(px(5.0))
                        .rounded(px(6.0))
                        .bg(Theme::surface_alt())
                        .border_1()
                        .border_color(Theme::border())
                        .hover(|s| s.bg(Theme::surface_hover()))
                        .flex()
                        .items_center()
                        .gap(px(5.0))
                        .cursor_pointer()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                if let Ok(mut r) = this.runtime.lock() {
                                    r.config.reset_preset_to_factory(&preset_id_reset);
                                    r.push_dsp_state();
                                    let _ = r.config.save();
                                }
                                cx.notify();
                            }),
                        )
                        .child(
                            svg()
                                .path("icons/rotate_ccw.svg")
                                .size(px(12.0))
                                .text_color(Theme::ink_secondary()),
                        )
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(Theme::ink_secondary())
                                .child("Reset"),
                        ),
                ),
        );

        // Pitch & Formant Section
        rack = rack.child(
            div()
                .flex()
                .flex_col()
                .gap(px(10.0))
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(Theme::ink_muted())
                        .child("VOICE CHARACTER"),
                )
                .child(make_slider(
                    "sl-pitch",
                    "Pitch Shift",
                    format!("{:+.1} st", params.pitch_semitones),
                    params.pitch_semitones,
                    -12.0,
                    12.0,
                    true,
                    |p, v| p.pitch_semitones = (v * 2.0).round() / 2.0,
                    cx,
                ))
                .child(make_slider(
                    "sl-formant",
                    "Formant Shift (Vocal Tract)",
                    format!("{:+.0}%", params.formant_shift * 100.0),
                    params.formant_shift,
                    -0.35,
                    0.35,
                    true,
                    |p, v| p.formant_shift = v,
                    cx,
                ))
                .child(make_slider(
                    "sl-sub",
                    "Sub-Octave Layer",
                    format!("{:.0}%", params.sub_octave_mix * 100.0),
                    params.sub_octave_mix,
                    0.0,
                    0.8,
                    false,
                    |p, v| p.sub_octave_mix = v,
                    cx,
                )),
        );

        // Distortion / 2014 Lobby Mic Section
        rack = rack.child(
            div()
                .pt(px(10.0))
                .border_t_1()
                .border_color(Theme::border())
                .flex()
                .flex_col()
                .gap(px(10.0))
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(Theme::ink_muted())
                        .child("DISTORTION & 2014 LOBBY CRUNCH"),
                )
                .child(make_slider(
                    "sl-drive",
                    "Mic Overdrive",
                    format!("+{:.1} dB", params.drive_db),
                    params.drive_db,
                    0.0,
                    36.0,
                    true,
                    |p, v| p.drive_db = v,
                    cx,
                ))
                .child(make_slider(
                    "sl-clip",
                    "Hard Clip Harshness",
                    format!("{:.0}%", params.hard_clip * 100.0),
                    params.hard_clip,
                    0.0,
                    1.0,
                    false,
                    |p, v| p.hard_clip = v,
                    cx,
                ))
                .child(make_slider(
                    "sl-downsample",
                    "Codec Crunch (Sample Rate)",
                    format!("{:.0} Hz", 48_000.0 / params.downsample_factor.max(1.0)),
                    params.downsample_factor,
                    1.0,
                    10.0,
                    false,
                    |p, v| p.downsample_factor = v,
                    cx,
                ))
                .child(make_slider(
                    "sl-bits",
                    "Bit Depth",
                    format!("{:.1} bit", params.bit_depth),
                    params.bit_depth,
                    4.0,
                    16.0,
                    false,
                    |p, v| p.bit_depth = v,
                    cx,
                ))
                .child(make_slider(
                    "sl-dropout",
                    "VoIP Packet Grit",
                    format!("{:.0}%", params.packet_dropout * 100.0),
                    params.packet_dropout,
                    0.0,
                    1.0,
                    false,
                    |p, v| p.packet_dropout = v,
                    cx,
                )),
        );

        // Bandwidth, Space & Output Section
        rack = rack.child(
            div()
                .pt(px(10.0))
                .border_t_1()
                .border_color(Theme::border())
                .flex()
                .flex_col()
                .gap(px(10.0))
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(Theme::ink_muted())
                        .child("TONE, SPACE & MIX"),
                )
                .child(make_slider(
                    "sl-hp",
                    "High-Pass Cut",
                    format!("{:.0} Hz", params.highpass_hz),
                    params.highpass_hz,
                    20.0,
                    1200.0,
                    false,
                    |p, v| p.highpass_hz = v,
                    cx,
                ))
                .child(make_slider(
                    "sl-lp",
                    "Low-Pass Cut",
                    format!("{:.0} Hz", params.lowpass_hz),
                    params.lowpass_hz,
                    1400.0,
                    19000.0,
                    false,
                    |p, v| p.lowpass_hz = v,
                    cx,
                ))
                .child(make_slider(
                    "sl-ring",
                    "Robot Ring Mod",
                    format!("{:.0}%", params.ring_mod_mix * 100.0),
                    params.ring_mod_mix,
                    0.0,
                    1.0,
                    false,
                    |p, v| {
                        p.ring_mod_mix = v;
                        if v > 0.02 && p.ring_mod_hz < 10.0 {
                            p.ring_mod_hz = 95.0;
                        }
                    },
                    cx,
                ))
                .child(make_slider(
                    "sl-reverb",
                    "Cave Reverb",
                    format!("{:.0}%", params.reverb_mix * 100.0),
                    params.reverb_mix,
                    0.0,
                    0.75,
                    false,
                    |p, v| p.reverb_mix = v,
                    cx,
                ))
                .child(make_slider(
                    "sl-mix",
                    "Effect Dry / Wet",
                    format!("{:.0}%", params.dry_wet * 100.0),
                    params.dry_wet,
                    0.0,
                    1.0,
                    true,
                    |p, v| p.dry_wet = v,
                    cx,
                ))
                .child(make_slider(
                    "sl-outgain",
                    "Makeup Gain",
                    format!("{:+.1} dB", params.output_gain_db),
                    params.output_gain_db,
                    -12.0,
                    12.0,
                    false,
                    |p, v| p.output_gain_db = v,
                    cx,
                )),
        );

        // Save as Custom Preset footer
        rack = rack.child(
            div()
                .pt(px(10.0))
                .border_t_1()
                .border_color(Theme::border())
                .flex()
                .flex_col()
                .gap(px(8.0))
                .child(if self.saving_custom {
                    let display = if self.custom_name_input.is_empty() {
                        "Type custom preset name...".to_string()
                    } else {
                        format!("{}|", self.custom_name_input)
                    };
                    let empty = self.custom_name_input.is_empty();
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .child(
                            div()
                                .id("custom-name-input")
                                .w_full()
                                .px(px(10.0))
                                .py(px(7.0))
                                .rounded(px(7.0))
                                .bg(Theme::surface_alt())
                                .border_1()
                                .border_color(Theme::accent())
                                .text_xs()
                                .text_color(if empty {
                                    Theme::ink_muted()
                                } else {
                                    Theme::ink()
                                })
                                .cursor_text()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, _, window, cx| {
                                        this.focused_field = TextFieldFocus::CustomPresetName;
                                        window.focus(&this.focus_handle, cx);
                                        cx.notify();
                                    }),
                                )
                                .child(display),
                        )
                        .child(
                            div()
                                .flex()
                                .gap(px(6.0))
                                .child(
                                    div()
                                        .id("confirm-save-custom")
                                        .flex_1()
                                        .py(px(7.0))
                                        .rounded(px(7.0))
                                        .bg(Theme::accent())
                                        .hover(|s| s.bg(Theme::accent_hover()))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .text_xs()
                                        .font_weight(FontWeight::BOLD)
                                        .text_color(Theme::surface())
                                        .cursor_pointer()
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(|this, _, _, cx| {
                                                this.commit_save_custom();
                                                this.focused_field = TextFieldFocus::None;
                                                cx.notify();
                                            }),
                                        )
                                        .child("Save Preset"),
                                )
                                .child(
                                    div()
                                        .id("cancel-save-custom")
                                        .px(px(10.0))
                                        .py(px(7.0))
                                        .rounded(px(7.0))
                                        .bg(Theme::surface_alt())
                                        .border_1()
                                        .border_color(Theme::border())
                                        .text_xs()
                                        .text_color(Theme::ink_secondary())
                                        .cursor_pointer()
                                        .on_mouse_down(
                                            MouseButton::Left,
                                            cx.listener(|this, _, _, cx| {
                                                this.saving_custom = false;
                                                this.focused_field = TextFieldFocus::None;
                                                cx.notify();
                                            }),
                                        )
                                        .child("Cancel"),
                                ),
                        )
                        .into_any_element()
                } else {
                    div()
                        .id("open-save-custom")
                        .w_full()
                        .py(px(9.0))
                        .rounded(px(8.0))
                        .bg(Theme::ink())
                        .hover(|s| s.bg(Theme::accent()))
                        .flex()
                        .items_center()
                        .justify_center()
                        .gap(px(6.0))
                        .cursor_pointer()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(|this, _, window, cx| {
                                this.saving_custom = true;
                                this.custom_name_input.clear();
                                this.focused_field = TextFieldFocus::CustomPresetName;
                                window.focus(&this.focus_handle, cx);
                                cx.notify();
                            }),
                        )
                        .child(
                            svg()
                                .path("icons/plus.svg")
                                .size(px(14.0))
                                .text_color(Theme::ink_on_dark()),
                        )
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::BOLD)
                                .text_color(Theme::ink_on_dark())
                                .child("Save as Custom Preset"),
                        )
                        .into_any_element()
                }),
        );

        rack.into_any_element()
    }

    fn render_ai_inspector_rack(
        &self,
        preset: VoicePreset,
        model_id: String,
        ai_params: crate::ai::AiVoiceParams,
        ai_status: AiRuntimeStatus,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let ready = is_model_ready(&model_id);
        let base_installed = is_base_encoder_installed();
        let rmvpe_installed = is_rmvpe_installed();
        let index_installed = is_model_index_installed(&model_id);
        let has_index_url = builtin_model_info(&model_id)
            .and_then(|m| m.index_url)
            .is_some();
        let dl_mb = builtin_model_info(&model_id).map(|m| m.approx_mb).unwrap_or(53)
            + if base_installed { 0 } else { 91 }
            + if rmvpe_installed { 0 } else { 94 };

        let cal_state = self
            .runtime
            .lock()
            .ok()
            .and_then(|r| r.engine.as_ref().map(|e| e.calibration_state()))
            .unwrap_or(PitchCalibrationState::Idle);

        let (status_text, status_ok) = match &ai_status {
            AiRuntimeStatus::Active {
                provider,
                pitch_method,
                model_sr,
                has_index,
                last_infer_ms,
                budget_ms,
                underruns,
                ..
            } => {
                let is_slow = *last_infer_ms > 0 && (*last_infer_ms * 100) >= (*budget_ms * 85);
                let sr_khz = *model_sr / 1_000;
                let idx_tag = if *has_index { " • Index" } else { "" };
                if is_slow {
                    (
                        format!(
                            "Slow: {last_infer_ms} ms / {budget_ms} ms ({provider}) — Switch to 140ms/240ms or enable CUDA"
                        ),
                        false,
                    )
                } else if *underruns > 2 {
                    (
                        format!(
                            "Active • {provider} • {pitch_method} • {sr_khz}kHz{idx_tag} • {last_infer_ms}/{budget_ms}ms ({underruns} drops)"
                        ),
                        false,
                    )
                } else {
                    (
                        format!(
                            "Active • {provider} • {pitch_method} • {sr_khz}kHz{idx_tag} • {last_infer_ms}/{budget_ms} ms"
                        ),
                        true,
                    )
                }
            }
            AiRuntimeStatus::Downloading { label, percent } => {
                (format!("Downloading {label}: {percent}%"), false)
            }
            AiRuntimeStatus::Converting { label } => (label.clone(), false),
            AiRuntimeStatus::Loading { .. } => ("Loading ONNX neural model...".to_string(), false),
            AiRuntimeStatus::ModelMissing { .. } => {
                ("Model not downloaded yet".to_string(), false)
            }
            AiRuntimeStatus::Error(e) => (format!("Error: {e}"), false),
            AiRuntimeStatus::Unloaded => (
                if ready {
                    "Ready (activates when speaking)".to_string()
                } else {
                    "Download required to activate".to_string()
                },
                ready,
            ),
        };

        let is_busy = matches!(
            ai_status,
            AiRuntimeStatus::Downloading { .. } | AiRuntimeStatus::Converting { .. }
        );
        let model_id_dl = model_id.clone();
        let model_id_idx = model_id.clone();
        let view_pitch = cx.entity().clone();
        let view_formant = cx.entity().clone();
        let view_rms = cx.entity().clone();
        let view_protect = cx.entity().clone();
        let view_idx = cx.entity().clone();
        let view_mix = cx.entity().clone();

        let mut latency_pills = div().flex().gap(px(5.0)).w_full();
        for mode in [
            AiLatencyMode::Low,
            AiLatencyMode::Balanced,
            AiLatencyMode::High,
            AiLatencyMode::CpuSafe,
        ] {
            let active = ai_params.latency_mode == mode;
            latency_pills = latency_pills.child(
                div()
                    .id(SharedString::from(format!("ai-lat-{:?}", mode)))
                    .flex_1()
                    .py(px(6.0))
                    .rounded(px(7.0))
                    .bg(if active {
                        Theme::ink()
                    } else {
                        Theme::surface_alt()
                    })
                    .border_1()
                    .border_color(if active {
                        Theme::ink()
                    } else {
                        Theme::border()
                    })
                    .flex()
                    .items_center()
                    .justify_center()
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(if active {
                        Theme::ink_on_dark()
                    } else {
                        Theme::ink_secondary()
                    })
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            if let Ok(mut r) = this.runtime.lock() {
                                r.config.ai_params.latency_mode = mode;
                                r.push_dsp_state();
                                let _ = r.config.save();
                            }
                            cx.notify();
                        }),
                    )
                    .child(match mode {
                        AiLatencyMode::Low => "60ms",
                        AiLatencyMode::Balanced => "90ms",
                        AiLatencyMode::High => "140ms",
                        AiLatencyMode::CpuSafe => "240ms",
                    }),
            );
        }

        let (cal_label, cal_active) = match &cal_state {
            PitchCalibrationState::Idle => ("Auto-Calibrate Pitch (Speak 3s)".to_string(), false),
            PitchCalibrationState::Recording {
                remaining_ms,
                voiced_frames,
            } => (
                format!(
                    "Speak naturally... {:.1}s ({voiced_frames} frames)",
                    *remaining_ms as f32 / 1000.0
                ),
                true,
            ),
            PitchCalibrationState::Done {
                detected_f0_hz,
                recommended_st,
            } => (
                format!(
                    "Calibrated: {:.0} Hz → {:+.1} st (Recalibrate)",
                    detected_f0_hz, recommended_st
                ),
                false,
            ),
            PitchCalibrationState::Failed(msg) => (format!("{msg} (Retry)"), false),
        };

        // Display Voice Dynamics Match intuitively: 100% = strict source envelope (rms_mix_rate = 0.0)
        let dynamics_match = (1.0 - ai_params.rms_mix_rate).clamp(0.0, 1.0);

        div()
            .id("ai-inspector-scroll")
            .w(px(306.0))
            .h_full()
            .overflow_y_scroll()
            .bg(Theme::surface())
            .border_l_1()
            .border_color(Theme::border())
            .p(px(16.0))
            .flex()
            .flex_col()
            .gap(px(12.0))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .pb(px(10.0))
                    .border_b_1()
                    .border_color(Theme::border())
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(Theme::accent())
                            .child("NEURAL AI VOICE RACK (RVC v2)"),
                    )
                    .child(
                        div()
                            .text_base()
                            .font_weight(FontWeight::BOLD)
                            .text_color(Theme::ink())
                            .child(preset.name),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(Theme::ink_secondary())
                            .child("VRAM auto-frees to 0 MB when you switch to any DSP voice."),
                    ),
            )
            // Live AI Engine status badge
            .child(
                div()
                    .p(px(10.0))
                    .rounded(px(8.0))
                    .bg(if status_ok {
                        Theme::emerald_soft()
                    } else {
                        Theme::amber_soft()
                    })
                    .border_1()
                    .border_color(if status_ok {
                        Theme::emerald()
                    } else {
                        Theme::amber()
                    })
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(Theme::ink())
                    .child(status_text),
            )
            // 1-Click Download button if model not yet installed
            .when(!ready && !is_busy, |el| {
                el.child(
                    div()
                        .id("btn-dl-ai-model")
                        .w_full()
                        .py(px(10.0))
                        .rounded(px(8.0))
                        .bg(Theme::accent())
                        .hover(|s| s.bg(Theme::accent_hover()))
                        .flex()
                        .items_center()
                        .justify_center()
                        .text_xs()
                        .font_weight(FontWeight::BOLD)
                        .text_color(Theme::surface())
                        .cursor_pointer()
                        .on_mouse_down(
                            MouseButton::Left,
                            cx.listener(move |this, _, _, cx| {
                                let rt = this.runtime.clone();
                                if let Ok(r) = rt.lock() {
                                    if let Some(eng) = &r.engine {
                                        let slot = eng.ai_status_slot();
                                        let id_cb = model_id_dl.clone();
                                        let tx_cb = r.tx.clone();
                                        spawn_download_voice_model(
                                            model_id_dl.clone(),
                                            slot,
                                            move || {
                                                // Trigger worker reload now that files exist
                                                let _ = tx_cb.send(ControlEvent::ReloadAiModel(Some(id_cb)));
                                            },
                                        );
                                    }
                                }
                                cx.notify();
                            }),
                        )
                        .child(format!("Download & Setup AI Model (~{dl_mb} MB)")),
                )
            })
            // AI Voice Accuracy & Realism Parameters
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(11.0))
                    .child(render_fader(
                        "sl-ai-pitch",
                        "Pitch Transpose (Target ~192 Hz Realistic Female)",
                        format!("{:+.1} st", ai_params.pitch_transpose),
                        ai_params.pitch_transpose,
                        -12.0,
                        16.0,
                        true,
                        move |next, _, cx| {
                            view_pitch.update(cx, |this, cx| {
                                if let Ok(mut r) = this.runtime.lock() {
                                    r.config.ai_params.pitch_transpose = (next * 2.0).round() / 2.0;
                                    r.push_dsp_state();
                                    let _ = r.config.save();
                                }
                                cx.notify();
                            });
                        },
                    ))
                    .child(
                        div()
                            .id("btn-ai-calibrate-pitch")
                            .px(px(10.0))
                            .py(px(7.0))
                            .rounded(px(7.0))
                            .bg(if cal_active {
                                Theme::accent()
                            } else {
                                Theme::surface_alt()
                            })
                            .border_1()
                            .border_color(if cal_active {
                                Theme::accent()
                            } else {
                                Theme::border()
                            })
                            .hover(|s| {
                                if cal_active {
                                    s
                                } else {
                                    s.bg(Theme::surface_hover())
                                }
                            })
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(if cal_active {
                                Theme::surface()
                            } else {
                                Theme::ink()
                            })
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    if let Ok(r) = this.runtime.lock() {
                                        if let Some(eng) = &r.engine {
                                            eng.start_pitch_calibration();
                                        }
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(cal_label),
                    )
                    .child(render_fader(
                        "sl-ai-formant",
                        "Formant Brightness (Vocal Tract)",
                        format!("{:+.1} st", ai_params.formant_shift),
                        ai_params.formant_shift,
                        -3.0,
                        3.0,
                        false,
                        move |next, _, cx| {
                            view_formant.update(cx, |this, cx| {
                                if let Ok(mut r) = this.runtime.lock() {
                                    r.config.ai_params.formant_shift = (next * 10.0).round() / 10.0;
                                    r.push_dsp_state();
                                    let _ = r.config.save();
                                }
                                cx.notify();
                            });
                        },
                    ))
                    .child(render_fader(
                        "sl-ai-rms",
                        "Voice Dynamics Match (Anti-Babble)",
                        format!("{:.0}%", dynamics_match * 100.0),
                        dynamics_match,
                        0.0,
                        1.0,
                        false,
                        move |next, _, cx| {
                            view_rms.update(cx, |this, cx| {
                                if let Ok(mut r) = this.runtime.lock() {
                                    r.config.ai_params.rms_mix_rate = (1.0 - next).clamp(0.0, 1.0);
                                    r.push_dsp_state();
                                    let _ = r.config.save();
                                }
                                cx.notify();
                            });
                        },
                    ))
                    .child(render_fader(
                        "sl-ai-protect",
                        "Consonant Protection (s / sh / t / k)",
                        format!("{:.0}%", ai_params.consonant_protect * 100.0),
                        ai_params.consonant_protect,
                        0.0,
                        1.0,
                        false,
                        move |next, _, cx| {
                            view_protect.update(cx, |this, cx| {
                                if let Ok(mut r) = this.runtime.lock() {
                                    r.config.ai_params.consonant_protect = next.clamp(0.0, 1.0);
                                    r.push_dsp_state();
                                    let _ = r.config.save();
                                }
                                cx.notify();
                            });
                        },
                    ))
                    .when(index_installed, |el| {
                        el.child(render_fader(
                            "sl-ai-index",
                            "Timbre Index Blend (.vcindex)",
                            format!("{:.0}%", ai_params.index_rate * 100.0),
                            ai_params.index_rate,
                            0.0,
                            1.0,
                            false,
                            move |next, _, cx| {
                                view_idx.update(cx, |this, cx| {
                                    if let Ok(mut r) = this.runtime.lock() {
                                        r.config.ai_params.index_rate = next.clamp(0.0, 1.0);
                                        r.push_dsp_state();
                                        let _ = r.config.save();
                                    }
                                    cx.notify();
                                });
                            },
                        ))
                    })
                    .when(ready && !index_installed && has_index_url && !is_busy, |el| {
                        el.child(
                            div()
                                .id("btn-dl-ai-index")
                                .px(px(10.0))
                                .py(px(7.0))
                                .rounded(px(7.0))
                                .bg(Theme::surface_alt())
                                .border_1()
                                .border_color(Theme::border())
                                .hover(|s| s.bg(Theme::surface_hover()))
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(Theme::ink_secondary())
                                .cursor_pointer()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(move |this, _, _, cx| {
                                        let rt = this.runtime.clone();
                                        if let Ok(r) = rt.lock() {
                                            if let Some(eng) = &r.engine {
                                                let slot = eng.ai_status_slot();
                                                let tx_cb = r.tx.clone();
                                                spawn_download_model_index(
                                                    model_id_idx.clone(),
                                                    slot,
                                                    move || {
                                                        let _ = tx_cb.send(ControlEvent::ReloadAiModel(None));
                                                    },
                                                );
                                            }
                                        }
                                        cx.notify();
                                    }),
                                )
                                .child("+ Download Optional Timbre Index (.vcindex)"),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::MEDIUM)
                                    .text_color(Theme::ink_secondary())
                                    .child("Latency / Quality Mode"),
                            )
                            .child(latency_pills),
                    )
                    .child(render_fader(
                        "sl-ai-mix",
                        "AI Dry / Wet Mix",
                        format!("{:.0}%", ai_params.dry_wet * 100.0),
                        ai_params.dry_wet,
                        0.0,
                        1.0,
                        true,
                        move |next, _, cx| {
                            view_mix.update(cx, |this, cx| {
                                if let Ok(mut r) = this.runtime.lock() {
                                    r.config.ai_params.dry_wet = next;
                                    r.push_dsp_state();
                                    let _ = r.config.save();
                                }
                                cx.notify();
                            });
                        },
                    )),
            )
            // RMVPE neural pitch extractor toggle (default ON)
            .child(
                div()
                    .pt(px(10.0))
                    .border_t_1()
                    .border_color(Theme::border())
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(Theme::ink_muted())
                            .child("PITCH TRACKER"),
                    )
                    .child(
                        div()
                            .id("btn-rmvpe-toggle")
                            .px(px(10.0))
                            .py(px(8.0))
                            .rounded(px(8.0))
                            .bg(Theme::surface_alt())
                            .border_1()
                            .border_color(Theme::border())
                            .hover(|s| s.bg(Theme::surface_hover()))
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(Theme::ink())
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(move |this, _, _, cx| {
                                    if !rmvpe_installed {
                                        if let Ok(r) = this.runtime.lock() {
                                            if let Some(eng) = &r.engine {
                                                spawn_download_rmvpe(eng.ai_status_slot());
                                            }
                                        }
                                    } else if let Ok(mut r) = this.runtime.lock() {
                                        r.config.ai_params.use_rmvpe = !r.config.ai_params.use_rmvpe;
                                        r.push_dsp_state();
                                        let _ = r.config.save();
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(if !rmvpe_installed {
                                "Download RMVPE Neural Pitch (Recommended)"
                            } else if ai_params.use_rmvpe {
                                "RMVPE Neural Pitch: ON (Click for Fast MPM)"
                            } else {
                                "Fast Rust MPM: ON (Click to Enable RMVPE)"
                            }),
                    ),
            )
            // Quick Custom Model Import link
            .child(
                div()
                    .pt(px(8.0))
                    .border_t_1()
                    .border_color(Theme::border())
                    .flex()
                    .gap(px(6.0))
                    .child(
                        div()
                            .id("btn-rack-import-model")
                            .flex_1()
                            .py(px(7.0))
                            .rounded(px(7.0))
                            .bg(Theme::surface_alt())
                            .border_1()
                            .border_color(Theme::border())
                            .hover(|s| s.bg(Theme::surface_hover()))
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(Theme::ink())
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    this.trigger_import_local_model(cx);
                                }),
                            )
                            .child("Import .pth / .zip"),
                    )
                    .child(
                        div()
                            .id("btn-rack-open-folder")
                            .px(px(10.0))
                            .py(px(7.0))
                            .rounded(px(7.0))
                            .bg(Theme::surface_alt())
                            .border_1()
                            .border_color(Theme::border())
                            .hover(|s| s.bg(Theme::surface_hover()))
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(Theme::ink_secondary())
                            .cursor_pointer()
                            .on_mouse_down(MouseButton::Left, |_, _, _| {
                                open_custom_models_folder();
                            })
                            .child("Folder"),
                    ),
            )
    }

    fn render_audio_setup(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (
            devices,
            active_in,
            active_mon,
            active_vout,
            cfg,
            hear_myself,
            vmic_active,
            vmic_name,
        ) = self
            .runtime
            .lock()
            .map(|r| {
                let m = r.meters();
                (
                    r.devices.clone(),
                    r.engine.as_ref().and_then(|e| e.active_input_id()),
                    r.engine.as_ref().and_then(|e| e.active_monitor_id()),
                    r.engine.as_ref().and_then(|e| e.active_virtual_output_id()),
                    r.config.clone(),
                    r.engine.as_ref().map(|e| e.hear_myself()).unwrap_or(false),
                    m.virtual_mic_active,
                    r.engine
                        .as_ref()
                        .map(|e| e.virtual_mic_display_name())
                        .unwrap_or_else(|| "VoiceCover Virtual Mic".into()),
                )
            })
            .unwrap_or_default();

        let monitor_is_speaker = active_mon
            .as_ref()
            .and_then(|id| devices.monitor_outputs.iter().find(|d| &d.id == id))
            .map(|d| d.is_speaker_like)
            .unwrap_or(false);

        let view_gain = cx.entity().clone();
        let view_gate = cx.entity().clone();

        let mut input_list = div().flex().flex_col().gap(px(6.0));
        for dev in devices.inputs {
            let selected = active_in.as_deref() == Some(dev.id.as_str());
            let id_clone = dev.id.clone();
            input_list = input_list.child(
                div()
                    .id(SharedString::from(format!("in-dev-{}", dev.id)))
                    .px(px(12.0))
                    .py(px(9.0))
                    .rounded(px(8.0))
                    .bg(if selected {
                        Theme::accent_soft()
                    } else {
                        Theme::surface_alt()
                    })
                    .border_1()
                    .border_color(if selected {
                        Theme::accent()
                    } else {
                        Theme::border()
                    })
                    .flex()
                    .items_center()
                    .justify_between()
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            if let Ok(mut r) = this.runtime.lock() {
                                r.config.input_device_id = Some(id_clone.clone());
                                r.reconfigure_audio();
                            }
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(Theme::ink())
                            .child(dev.name),
                    )
                    .child(
                        div()
                            .px(px(7.0))
                            .py(px(2.0))
                            .rounded(px(999.0))
                            .bg(if dev.is_virtual {
                                Theme::amber_soft()
                            } else {
                                Theme::emerald_soft()
                            })
                            .text_xs()
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(Theme::ink_secondary())
                            .child(if dev.is_virtual { "Virtual" } else { "Hardware" }),
                    ),
            );
        }

        let mut mon_list = div().flex().flex_col().gap(px(6.0));
        for dev in devices.monitor_outputs {
            let selected = active_mon.as_deref() == Some(dev.id.as_str());
            let id_clone = dev.id.clone();
            mon_list = mon_list.child(
                div()
                    .id(SharedString::from(format!("mon-dev-{}", dev.id)))
                    .px(px(12.0))
                    .py(px(9.0))
                    .rounded(px(8.0))
                    .bg(if selected {
                        Theme::accent_soft()
                    } else {
                        Theme::surface_alt()
                    })
                    .border_1()
                    .border_color(if selected {
                        Theme::accent()
                    } else {
                        Theme::border()
                    })
                    .flex()
                    .items_center()
                    .justify_between()
                    .cursor_pointer()
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |this, _, _, cx| {
                            if let Ok(mut r) = this.runtime.lock() {
                                r.config.monitor_output_device_id = Some(id_clone.clone());
                                r.reconfigure_audio();
                            }
                            cx.notify();
                        }),
                    )
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(Theme::ink())
                            .child(dev.name),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(Theme::ink_muted())
                            .child(if dev.is_speaker_like {
                                "Speaker"
                            } else {
                                "Headphones / Output"
                            }),
                    ),
            );
        }

        let toggle_row = |id: &'static str,
                          title: &'static str,
                          desc: &'static str,
                          checked: bool,
                          on_toggle: Box<dyn Fn(&mut VoiceCoverApp, &mut Context<VoiceCoverApp>)>,
                          cx: &mut Context<Self>| {
            div()
                .id(id)
                .px(px(12.0))
                .py(px(10.0))
                .rounded(px(8.0))
                .bg(Theme::surface_alt())
                .border_1()
                .border_color(Theme::border())
                .flex()
                .items_center()
                .justify_between()
                .cursor_pointer()
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(move |this, _, _, cx| {
                        on_toggle(this, cx);
                        cx.notify();
                    }),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::BOLD)
                                .text_color(Theme::ink())
                                .child(title),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(Theme::ink_secondary())
                                .child(desc),
                        ),
                )
                .child(
                    div()
                        .w(px(38.0))
                        .h(px(22.0))
                        .rounded_full()
                        .p(px(2.0))
                        .bg(if checked {
                            Theme::accent()
                        } else {
                            Theme::border_strong()
                        })
                        .flex()
                        .items_center()
                        .justify_end()
                        .when(!checked, |el| el.justify_start())
                        .child(
                            div()
                                .w(px(18.0))
                                .h(px(18.0))
                                .rounded_full()
                                .bg(Theme::surface()),
                        ),
                )
        };

        div()
            .id("audio-setup-scroll")
            .flex_1()
            .h_full()
            .overflow_y_scroll()
            .p(px(24.0))
            .bg(Theme::canvas())
            .flex()
            .flex_col()
            .gap(px(18.0))
            // Title + Refresh Devices button
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(
                                div()
                                    .text_lg()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(Theme::ink())
                                    .child("Audio Routing & Studio Setup"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(Theme::ink_secondary())
                                    .child("Configure your hardware microphone, virtual mic output, and monitor headphones."),
                            ),
                    )
                    .child(
                        div()
                            .id("refresh-devices")
                            .px(px(12.0))
                            .py(px(7.0))
                            .rounded(px(8.0))
                            .bg(Theme::surface())
                            .border_1()
                            .border_color(Theme::border())
                            .hover(|s| s.bg(Theme::surface_hover()))
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(Theme::ink())
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    if let Ok(mut r) = this.runtime.lock() {
                                        r.refresh_devices();
                                    }
                                    cx.notify();
                                }),
                            )
                            .child("Refresh Devices"),
                    ),
            )
            // Virtual Mic Routing Status Banner
            .child(
                div()
                    .p(px(16.0))
                    .rounded(px(12.0))
                    .bg(Theme::surface())
                    .border_1()
                    .border_color(if vmic_active {
                        Theme::emerald()
                    } else {
                        Theme::amber()
                    })
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .w(px(9.0))
                                    .h(px(9.0))
                                    .rounded_full()
                                    .bg(if vmic_active {
                                        Theme::emerald()
                                    } else {
                                        Theme::amber()
                                    }),
                            )
                            .child(
                                div()
                                    .text_sm()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(Theme::ink())
                                    .child(if cfg!(target_os = "linux") {
                                        format!("PipeWire Virtual Microphone: {vmic_name}")
                                    } else if devices.vb_cable_detected {
                                        format!("Windows Virtual Cable Active: {vmic_name}")
                                    } else {
                                        "Windows VB-Cable Setup Required".to_string()
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(Theme::ink_secondary())
                            .child(if cfg!(target_os = "linux") {
                                format!(
                                    "In Discord, Steam, CS2, or calls, select \"{vmic_name}\" as your Input Device. Tip: set Discord Input Profile to Studio (or disable Krisp) so effects like 2014 Lobby Mic and Robot pass through untouched."
                                )
                            } else if devices.vb_cable_detected {
                                format!(
                                    "VoiceCover is feeding \"{}\". In Discord, games, or Windows Sound Settings, select \"CABLE Output (VB-Audio Virtual Cable)\" as your microphone. Tip: set Discord Input Profile to Studio for heavy FX.",
                                    active_vout.as_deref().unwrap_or("CABLE Input")
                                )
                            } else {
                                "Windows requires a signed virtual audio cable driver (free VB-Cable from vb-audio.com/Cable/). Install VB-Cable, restart VoiceCover, and select CABLE Output in Discord/games.".to_string()
                            }),
                    ),
            )
            // Speaker Feedback Caution Banner
            .when(hear_myself && monitor_is_speaker, |el| {
                el.child(
                    div()
                        .p(px(12.0))
                        .rounded(px(10.0))
                        .bg(Theme::amber_soft())
                        .border_1()
                        .border_color(Theme::amber())
                        .flex()
                        .items_center()
                        .gap(px(10.0))
                        .child(
                            svg()
                                .path("icons/alert.svg")
                                .size(px(16.0))
                                .text_color(Theme::amber()),
                        )
                        .child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(Theme::ink())
                                .child("Hear Myself is active while monitoring through Speakers — use headphones to avoid microphone feedback echo."),
                        ),
                )
            })
            // Input & Monitor Device Pickers side by side
            .child(
                div()
                    .flex()
                    .gap(px(16.0))
                    .child(
                        div()
                            .flex_1()
                            .p(px(16.0))
                            .rounded(px(12.0))
                            .bg(Theme::surface())
                            .border_1()
                            .border_color(Theme::border())
                            .flex()
                            .flex_col()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(Theme::ink_muted())
                                    .child("INPUT MICROPHONE"),
                            )
                            .child(input_list),
                    )
                    .child(
                        div()
                            .flex_1()
                            .p(px(16.0))
                            .rounded(px(12.0))
                            .bg(Theme::surface())
                            .border_1()
                            .border_color(Theme::border())
                            .flex()
                            .flex_col()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(Theme::ink_muted())
                                    .child("HEAR MYSELF MONITOR OUTPUT"),
                            )
                            .child(mon_list),
                    ),
            )
            // Preamp & Noise Gate Controls
            .child(
                div()
                    .p(px(16.0))
                    .rounded(px(12.0))
                    .bg(Theme::surface())
                    .border_1()
                    .border_color(Theme::border())
                    .flex()
                    .flex_col()
                    .gap(px(12.0))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(Theme::ink_muted())
                            .child("PREAMP & GLOBAL NOISE GATE"),
                    )
                    .child(render_fader(
                        "sl-input-gain",
                        "Microphone Input Gain",
                        format!("{:+.1} dB", cfg.input_gain_db),
                        cfg.input_gain_db,
                        -18.0,
                        18.0,
                        false,
                        move |next, _, cx| {
                            view_gain.update(cx, |this, cx| {
                                if let Ok(mut r) = this.runtime.lock() {
                                    r.config.input_gain_db = next;
                                    r.push_dsp_state();
                                    let _ = r.config.save();
                                }
                                cx.notify();
                            });
                        },
                    ))
                    .child(render_fader(
                        "sl-gate-thresh",
                        "Noise Gate Threshold",
                        format!("{:.0} dB", cfg.noise_gate_threshold_db),
                        cfg.noise_gate_threshold_db,
                        -70.0,
                        -15.0,
                        true,
                        move |next, _, cx| {
                            view_gate.update(cx, |this, cx| {
                                if let Ok(mut r) = this.runtime.lock() {
                                    r.config.noise_gate_threshold_db = next;
                                    r.push_dsp_state();
                                    let _ = r.config.save();
                                }
                                cx.notify();
                            });
                        },
                    ))
                    .child(toggle_row(
                        "tog-noise-gate",
                        "Enable Noise Gate",
                        "Silences keyboard clicks and room rumble below the threshold before RNNoise.",
                        cfg.noise_gate_enabled,
                        Box::new(|this, _| {
                            if let Ok(mut r) = this.runtime.lock() {
                                r.config.noise_gate_enabled = !r.config.noise_gate_enabled;
                                r.push_dsp_state();
                                let _ = r.config.save();
                            }
                        }),
                        cx,
                    ))
                    .child(toggle_row(
                        "tog-echo-cancel",
                        "Speaker Echo Cancellation (AEC)",
                        "Captures Windows speaker loopback to cancel Discord friends' voices before AI/DSP filtering (essential when using laptop speakers).",
                        cfg.echo_cancel_enabled,
                        Box::new(|this, _| {
                            if let Ok(mut r) = this.runtime.lock() {
                                r.config.echo_cancel_enabled = !r.config.echo_cancel_enabled;
                                r.push_dsp_state();
                                let _ = r.config.save();
                            }
                        }),
                        cx,
                    )),
            )
            // AI Neural Engine & GPU Acceleration Card
            .child({
                let cuda_ready = is_cuda_runtime_available();
                let custom_dir = custom_models_dir().display().to_string();
                let ai_status = self
                    .runtime
                    .lock()
                    .ok()
                    .and_then(|r| r.engine.as_ref().map(|e| e.ai_status()))
                    .unwrap_or(AiRuntimeStatus::Unloaded);
                let cuda_busy = matches!(
                    ai_status,
                    AiRuntimeStatus::Downloading { .. } | AiRuntimeStatus::Converting { .. }
                );
                let inline_status = match &ai_status {
                    AiRuntimeStatus::Downloading { label, percent } => {
                        Some((format!("{label} ({percent}%)..."), false))
                    }
                    AiRuntimeStatus::Converting { label } => Some((label.clone(), false)),
                    AiRuntimeStatus::Error(e) => Some((format!("Error: {e}"), false)),
                    AiRuntimeStatus::Active {
                        provider,
                        pitch_method,
                        model_sr,
                        has_index,
                        last_infer_ms,
                        budget_ms,
                        ..
                    } => Some((
                        format!(
                            "Running on {provider} • {pitch_method} • {}kHz{} ({last_infer_ms} ms / {budget_ms} ms)",
                            *model_sr / 1_000,
                            if *has_index { " • Index" } else { "" }
                        ),
                        true,
                    )),
                    _ => None,
                };
                let url_focused = self.focused_field == TextFieldFocus::ModelUrl;
                let url_display = if self.model_url_input.is_empty() {
                    "Paste Hugging Face .pth / .zip / .onnx URL (Ctrl+V)...".to_string()
                } else {
                    self.model_url_input.clone()
                };
                let url_is_empty = self.model_url_input.is_empty();
                div()
                    .p(px(16.0))
                    .rounded(px(12.0))
                    .bg(Theme::surface())
                    .border_1()
                    .border_color(Theme::border())
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(Theme::ink_muted())
                                    .child("AI NEURAL ENGINE & GPU ACCELERATION"),
                            )
                            .child(
                                div()
                                    .px(px(8.0))
                                    .py(px(3.0))
                                    .rounded(px(999.0))
                                    .bg(if cuda_ready {
                                        Theme::emerald_soft()
                                    } else {
                                        Theme::amber_soft()
                                    })
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(Theme::ink())
                                    .child(if cuda_ready {
                                        "NVIDIA CUDA 13 Ready"
                                    } else if cfg!(target_os = "windows") {
                                        "DirectML Only (Install CUDA 13 for ~25x Speedup)"
                                    } else {
                                        "CPU Fallback (CUDA 13 Not Installed)"
                                    }),
                            ),
                    )
                    .when_some(inline_status, |el, (msg, ok)| {
                        el.child(
                            div()
                                .px(px(10.0))
                                .py(px(7.0))
                                .rounded(px(8.0))
                                .bg(if ok {
                                    Theme::emerald_soft()
                                } else {
                                    Theme::amber_soft()
                                })
                                .border_1()
                                .border_color(if ok {
                                    Theme::emerald()
                                } else {
                                    Theme::amber()
                                })
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(Theme::ink())
                                .child(msg),
                        )
                    })
                    .when((cfg!(target_os = "linux") || cfg!(target_os = "windows")) && !cuda_ready && !cuda_busy, |el| {
                        el.child(
                            div()
                                .id("btn-enable-cuda")
                                .px(px(12.0))
                                .py(px(8.0))
                                .rounded(px(8.0))
                                .bg(Theme::ink())
                                .hover(|s| s.bg(Theme::accent()))
                                .text_xs()
                                .font_weight(FontWeight::BOLD)
                                .text_color(Theme::ink_on_dark())
                                .cursor_pointer()
                                .on_mouse_down(
                                    MouseButton::Left,
                                    cx.listener(|this, _, _, cx| {
                                        let rt = this.runtime.clone();
                                        if let Ok(r) = rt.lock() {
                                            if let Some(eng) = &r.engine {
                                                let tx_cb = r.tx.clone();
                                                spawn_install_linux_cuda_runtime(
                                                    eng.ai_status_slot(),
                                                    move || {
                                                        // Hot-reload active AI model onto GPU without restarting!
                                                        let _ = tx_cb.send(ControlEvent::ReloadAiModel(None));
                                                    },
                                                );
                                            }
                                        }
                                        cx.notify();
                                    }),
                                )
                                .child("Enable NVIDIA CUDA 13 Acceleration (via uv)"),
                        )
                    })
                    .child(
                        div()
                            .flex()
                            .gap(px(8.0))
                            .child(
                                div()
                                    .id("btn-setup-import-model")
                                    .px(px(12.0))
                                    .py(px(8.0))
                                    .rounded(px(8.0))
                                    .bg(Theme::ink())
                                    .hover(|s| s.bg(Theme::accent()))
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(Theme::ink_on_dark())
                                    .cursor_pointer()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.trigger_import_local_model(cx);
                                        }),
                                    )
                                    .child("Import Model (.pth / .zip / .onnx)"),
                            )
                            .child(
                                div()
                                    .id("btn-setup-open-models")
                                    .px(px(12.0))
                                    .py(px(8.0))
                                    .rounded(px(8.0))
                                    .bg(Theme::surface_alt())
                                    .border_1()
                                    .border_color(Theme::border())
                                    .hover(|s| s.bg(Theme::surface_hover()))
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(Theme::ink())
                                    .cursor_pointer()
                                    .on_mouse_down(MouseButton::Left, |_, _, _| {
                                        open_custom_models_folder();
                                    })
                                    .child("Open Models Folder"),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(8.0))
                            .items_center()
                            .child(
                                div()
                                    .id("input-model-url")
                                    .flex_1()
                                    .px(px(10.0))
                                    .py(px(7.0))
                                    .rounded(px(8.0))
                                    .bg(Theme::surface_alt())
                                    .border_1()
                                    .border_color(if url_focused {
                                        Theme::accent()
                                    } else {
                                        Theme::border()
                                    })
                                    .text_xs()
                                    .text_color(if url_is_empty {
                                        Theme::ink_muted()
                                    } else {
                                        Theme::ink()
                                    })
                                    .overflow_hidden()
                                    .cursor_text()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, window, cx| {
                                            this.focused_field = TextFieldFocus::ModelUrl;
                                            window.focus(&this.focus_handle, cx);
                                            cx.notify();
                                        }),
                                    )
                                    .child(url_display),
                            )
                            .child(
                                div()
                                    .id("btn-import-model-url")
                                    .px(px(12.0))
                                    .py(px(7.0))
                                    .rounded(px(8.0))
                                    .bg(Theme::accent())
                                    .hover(|s| s.bg(Theme::accent_hover()))
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(Theme::surface())
                                    .cursor_pointer()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(|this, _, _, cx| {
                                            this.trigger_import_model_url(cx);
                                        }),
                                    )
                                    .child("Import URL"),
                            ),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(Theme::ink_secondary())
                            .child(format!(
                                "Custom RVC v2 folder: {custom_dir}  (auto-converts .pth & .zip + .index via uv)"
                            )),
                    )
            })
            // Desktop & Lifecycle Preferences
            .child(
                div()
                    .p(px(16.0))
                    .rounded(px(12.0))
                    .bg(Theme::surface())
                    .border_1()
                    .border_color(Theme::border())
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(Theme::ink_muted())
                            .child("SYSTEM & LIFECYCLE"),
                    )
                    .child(toggle_row(
                        "tog-close-tray",
                        "Minimize to System Tray on Close",
                        "Keeps audio filtering and Virtual Mic active in the background when you close the window.",
                        cfg.close_to_tray,
                        Box::new(|this, _| {
                            if let Ok(mut r) = this.runtime.lock() {
                                r.config.close_to_tray = !r.config.close_to_tray;
                                let _ = r.config.save();
                            }
                        }),
                        cx,
                    ))
                    .when(cfg!(target_os = "linux"), |el| {
                        el.child(toggle_row(
                            "tog-default-mic",
                            "Auto-set VoiceCover as Default System Mic",
                            "Automatically switches PipeWire's default input to VoiceCover Virtual Mic while running and restores your previous mic on quit.",
                            cfg.auto_set_default_mic,
                            Box::new(|this, _| {
                                if let Ok(mut r) = this.runtime.lock() {
                                    r.config.auto_set_default_mic = !r.config.auto_set_default_mic;
                                    let val = r.config.auto_set_default_mic;
                                    if let Some(eng) = &mut r.engine {
                                        eng.set_auto_default_mic(val);
                                    }
                                    let _ = r.config.save();
                                }
                            }),
                            cx,
                        ))
                    })
                    .child(toggle_row(
                        "tog-autostart",
                        "Launch VoiceCover at Login",
                        "Starts minimized in the system tray when you sign into your desktop.",
                        cfg.autostart_enabled,
                        Box::new(|this, _| {
                            if let Ok(mut r) = this.runtime.lock() {
                                let next = !r.config.autostart_enabled;
                                if set_autostart(next).is_ok() {
                                    r.config.autostart_enabled = next;
                                    let _ = r.config.save();
                                }
                            }
                        }),
                        cx,
                    )),
            )
    }

    fn render_hotkeys(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mode = detect_hotkey_mode();
        let snippet = hyprland_snippet();
        let hotkeys = self
            .runtime
            .lock()
            .map(|r| r.config.hotkeys.clone())
            .unwrap_or_default();

        let rows = [
            ("Toggle Voice Changer", hotkeys.toggle_voice_changer, "voicecover ctl toggle"),
            ("Toggle Hear Myself", hotkeys.toggle_hear_myself, "voicecover ctl hear"),
            ("Toggle Mic Mute", hotkeys.toggle_mute, "voicecover ctl mute"),
            ("Switch to 2014 Lobby Mic", hotkeys.preset_lobby_2014, "voicecover ctl preset lobby-2014"),
            ("Switch to Clean Studio", hotkeys.preset_clean, "voicecover ctl preset clean"),
        ];

        let mut table = div().flex().flex_col().gap(px(8.0));
        for (action, combo, cmd) in rows {
            table = table.child(
                div()
                    .px(px(14.0))
                    .py(px(10.0))
                    .rounded(px(8.0))
                    .bg(Theme::surface_alt())
                    .border_1()
                    .border_color(Theme::border())
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(Theme::ink())
                            .child(action),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .px(px(8.0))
                                    .py(px(3.0))
                                    .rounded(px(6.0))
                                    .bg(Theme::surface())
                                    .border_1()
                                    .border_color(Theme::border())
                                    .text_xs()
                                    .text_color(Theme::ink_secondary())
                                    .child(cmd),
                            )
                            .when(mode == HotkeyPlatformMode::NativeGlobalHotkeys, |el| {
                                el.child(
                                    div()
                                        .px(px(9.0))
                                        .py(px(3.0))
                                        .rounded(px(6.0))
                                        .bg(Theme::ink())
                                        .text_xs()
                                        .font_weight(FontWeight::BOLD)
                                        .text_color(Theme::ink_on_dark())
                                        .child(combo),
                                )
                            }),
                    ),
            );
        }

        div()
            .id("hotkeys-scroll")
            .flex_1()
            .h_full()
            .overflow_y_scroll()
            .p(px(24.0))
            .bg(Theme::canvas())
            .flex()
            .flex_col()
            .gap(px(18.0))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .child(
                        div()
                            .text_lg()
                            .font_weight(FontWeight::BOLD)
                            .text_color(Theme::ink())
                            .child("Global Hotkeys & Hyprland IPC"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(Theme::ink_secondary())
                            .child(if mode == HotkeyPlatformMode::WaylandHyprlandIpc {
                                "Wayland / Hyprland session detected. Bind native compositor shortcuts using `voicecover ctl` for zero-latency mid-game switching."
                            } else {
                                "Native OS global hotkeys are active while VoiceCover runs in the foreground or system tray."
                            }),
                    ),
            )
            .child(
                div()
                    .p(px(16.0))
                    .rounded(px(12.0))
                    .bg(Theme::surface())
                    .border_1()
                    .border_color(Theme::border())
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(
                        div()
                            .text_xs()
                            .font_weight(FontWeight::BOLD)
                            .text_color(Theme::ink_muted())
                            .child("CONTROL ACTIONS"),
                    )
                    .child(table),
            )
            .child(
                div()
                    .p(px(16.0))
                    .rounded(px(12.0))
                    .bg(Theme::surface())
                    .border_1()
                    .border_color(Theme::border())
                    .flex()
                    .flex_col()
                    .gap(px(10.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(Theme::ink_muted())
                                    .child("HYPRLAND.CONF SNIPPET"),
                            )
                            .child(
                                div()
                                    .id("copy-hypr-btn")
                                    .px(px(10.0))
                                    .py(px(5.0))
                                    .rounded(px(6.0))
                                    .bg(if self.copied_hyprland {
                                        Theme::emerald_soft()
                                    } else {
                                        Theme::ink()
                                    })
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .cursor_pointer()
                                    .on_mouse_down(
                                        MouseButton::Left,
                                        cx.listener(move |this, _, _, cx| {
                                            cx.write_to_clipboard(ClipboardItem::new_string(
                                                hyprland_snippet(),
                                            ));
                                            this.copied_hyprland = true;
                                            cx.notify();
                                        }),
                                    )
                                    .child(
                                        svg()
                                            .path(if self.copied_hyprland {
                                                "icons/check.svg"
                                            } else {
                                                "icons/copy.svg"
                                            })
                                            .size(px(12.0))
                                            .text_color(if self.copied_hyprland {
                                                Theme::emerald()
                                            } else {
                                                Theme::ink_on_dark()
                                            }),
                                    )
                                    .child(
                                        div()
                                            .text_xs()
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_color(if self.copied_hyprland {
                                                Theme::ink()
                                            } else {
                                                Theme::ink_on_dark()
                                            })
                                            .child(if self.copied_hyprland {
                                                "Copied!"
                                            } else {
                                                "Copy Binds"
                                            }),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .p(px(12.0))
                            .rounded(px(8.0))
                            .bg(Theme::surface_alt())
                            .border_1()
                            .border_color(Theme::border())
                            .text_xs()
                            .text_color(Theme::ink())
                            .child(snippet),
                    ),
            )
    }

    fn render_bottom_bar(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let (vc_on, hear_on, denoise_on, muted, mon_vol, preset_name) = self
            .runtime
            .lock()
            .map(|r| {
                (
                    r.config.voice_changer_enabled,
                    r.engine.as_ref().map(|e| e.hear_myself()).unwrap_or(false),
                    r.config.denoise_enabled,
                    r.mic_muted,
                    r.config.monitor_volume,
                    r.active_preset().name,
                )
            })
            .unwrap_or((true, false, true, false, 0.75, "Clean Studio".into()));

        let view_vol = cx.entity().clone();

        div()
            .h(px(74.0))
            .w_full()
            .px(px(18.0))
            .bg(Theme::surface())
            .border_t_1()
            .border_color(Theme::border())
            .flex()
            .items_center()
            .justify_between()
            .gap(px(14.0))
            // Left Master Controls: Voice Changer + Hear Myself + Noise Cancel + Mute
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    // 1. Voice Changer Master Toggle
                    .child(
                        div()
                            .id("btn-voice-changer")
                            .px(px(14.0))
                            .py(px(9.0))
                            .rounded(px(10.0))
                            .bg(if vc_on {
                                Theme::ink()
                            } else {
                                Theme::surface_alt()
                            })
                            .border_1()
                            .border_color(if vc_on {
                                Theme::ink()
                            } else {
                                Theme::border()
                            })
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    if let Ok(mut r) = this.runtime.lock() {
                                        r.toggle_voice_changer();
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(
                                div()
                                    .w(px(8.0))
                                    .h(px(8.0))
                                    .rounded_full()
                                    .bg(if vc_on {
                                        Theme::accent()
                                    } else {
                                        Theme::ink_muted()
                                    }),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(if vc_on {
                                        Theme::ink_on_dark()
                                    } else {
                                        Theme::ink_secondary()
                                    })
                                    .child(if vc_on {
                                        "VOICE CHANGER ON"
                                    } else {
                                        "BYPASSED"
                                    }),
                            ),
                    )
                    // 2. Prominent HEAR MYSELF Monitor Toggle
                    .child(
                        div()
                            .id("btn-hear-myself")
                            .px(px(14.0))
                            .py(px(9.0))
                            .rounded(px(10.0))
                            .bg(if hear_on {
                                Theme::accent()
                            } else {
                                Theme::surface_alt()
                            })
                            .border_1()
                            .border_color(if hear_on {
                                Theme::accent()
                            } else {
                                Theme::border()
                            })
                            .hover(|s| {
                                s.bg(if hear_on {
                                    Theme::accent_hover()
                                } else {
                                    Theme::surface_hover()
                                })
                            })
                            .flex()
                            .items_center()
                            .gap(px(7.0))
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    if let Ok(mut r) = this.runtime.lock() {
                                        r.toggle_hear_myself();
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(
                                svg()
                                    .path("icons/headphones.svg")
                                    .size(px(15.0))
                                    .text_color(if hear_on {
                                        Theme::surface()
                                    } else {
                                        Theme::ink()
                                    }),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(if hear_on {
                                        Theme::surface()
                                    } else {
                                        Theme::ink()
                                    })
                                    .child(if hear_on {
                                        "HEAR MYSELF ON"
                                    } else {
                                        "HEAR MYSELF"
                                    }),
                            ),
                    )
                    // 3. Global RNNoise Noise Cancellation Toggle
                    .child(
                        div()
                            .id("btn-denoise")
                            .px(px(12.0))
                            .py(px(9.0))
                            .rounded(px(10.0))
                            .bg(if denoise_on {
                                Theme::emerald_soft()
                            } else {
                                Theme::surface_alt()
                            })
                            .border_1()
                            .border_color(if denoise_on {
                                Theme::emerald()
                            } else {
                                Theme::border()
                            })
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    if let Ok(mut r) = this.runtime.lock() {
                                        r.toggle_denoise();
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(
                                svg()
                                    .path("icons/sparkles.svg")
                                    .size(px(14.0))
                                    .text_color(if denoise_on {
                                        Theme::emerald()
                                    } else {
                                        Theme::ink_muted()
                                    }),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(Theme::ink())
                                    .child(if denoise_on {
                                        "NOISE CANCEL ON"
                                    } else {
                                        "NOISE CANCEL"
                                    }),
                            ),
                    )
                    // 4. Mic Mute Button
                    .child(
                        div()
                            .id("btn-mute")
                            .w(px(36.0))
                            .h(px(36.0))
                            .rounded(px(10.0))
                            .bg(if muted {
                                Theme::danger_soft()
                            } else {
                                Theme::surface_alt()
                            })
                            .border_1()
                            .border_color(if muted {
                                Theme::danger()
                            } else {
                                Theme::border()
                            })
                            .flex()
                            .items_center()
                            .justify_center()
                            .cursor_pointer()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, _, _, cx| {
                                    if let Ok(mut r) = this.runtime.lock() {
                                        r.toggle_mute();
                                    }
                                    cx.notify();
                                }),
                            )
                            .child(
                                svg()
                                    .path(if muted {
                                        "icons/mic_off.svg"
                                    } else {
                                        "icons/mic.svg"
                                    })
                                    .size(px(16.0))
                                    .text_color(if muted {
                                        Theme::danger()
                                    } else {
                                        Theme::ink()
                                    }),
                            ),
                    ),
            )
            // Center Inline Monitor Volume Fader
            .child(
                div().w(px(138.0)).child(render_fader(
                    "sl-monitor-vol",
                    "Monitor Vol",
                    format!("{:.0}%", mon_vol * 100.0),
                    mon_vol,
                    0.0,
                    1.3,
                    hear_on,
                    move |next, _, cx| {
                        view_vol.update(cx, |this, cx| {
                            if let Ok(mut r) = this.runtime.lock() {
                                r.config.monitor_volume = next;
                                r.push_dsp_state();
                                let _ = r.config.save();
                            }
                            cx.notify();
                        });
                    },
                )),
            )
            // Right Live Dual Hardware VU Meters + Active Voice Tag
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(14.0))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.0))
                            .child(render_vu_meter(
                                "IN",
                                self.meters.input_rms,
                                self.meters.input_peak,
                            ))
                            .child(render_vu_meter(
                                "OUT",
                                self.meters.output_rms,
                                self.meters.output_peak,
                            )),
                    )
                    .child(
                        div()
                            .w(px(124.0))
                            .flex()
                            .flex_col()
                            .items_end()
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(Theme::ink_muted())
                                    .child("ACTIVE"),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::BOLD)
                                    .text_color(Theme::ink())
                                    .child(preset_name),
                            ),
                    ),
            )
    }
}

impl Render for VoiceCoverApp {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let show_voice_workspace = matches!(
            self.nav,
            NavTab::Voicebox | NavTab::Favorites | NavTab::Custom
        );

        div()
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::handle_key_down))
            .size_full()
            .bg(Theme::canvas())
            .text_color(Theme::ink())
            .flex()
            .flex_col()
            .child(self.render_header(cx))
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .flex()
                    .child(self.render_sidebar(cx))
                    .when(show_voice_workspace, |el| {
                        el.child(self.render_voice_grid(cx))
                            .child(self.render_inspector_rack(cx))
                    })
                    .when(self.nav == NavTab::AudioSetup, |el| {
                        el.child(self.render_audio_setup(cx))
                    })
                    .when(self.nav == NavTab::Hotkeys, |el| {
                        el.child(self.render_hotkeys(cx))
                    }),
            )
            .child(self.render_bottom_bar(cx))
    }
}
