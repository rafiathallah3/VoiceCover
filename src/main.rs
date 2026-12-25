#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use gpui::{App, QuitMode};
use tracing::{info, warn};
use tracing_subscriber::EnvFilter;

use voicecover::audio::AudioEngine;
use voicecover::config::AppConfig;
use voicecover::platform::ControlEvent;
use voicecover::platform::hotkeys::HotkeyManagerHandle;
use voicecover::platform::ipc::{IpcServer, send_ctl_command};
use voicecover::platform::tray::TrayHandle;
use voicecover::ui::app::{
    RuntimeCore, SharedRuntime, open_or_focus_main_window, spawn_control_event_loop,
};
use voicecover::ui::EmbeddedAssets;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();

    // Fast-path CLI control subcommand: `voicecover ctl <toggle|hear|denoise|mute|preset <id>|status|show|quit>`
    if args.first().map(|s| s.as_str()) == Some("ctl") {
        match send_ctl_command(&args[1..]) {
            Ok(resp) => {
                println!("{resp}");
                std::process::exit(0);
            }
            Err(e) => {
                eprintln!("voicecover ctl error: {e:#}");
                std::process::exit(1);
            }
        }
    }

    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "VoiceCover — Native low-latency real-time voice filter studio\n\n\
             Usage:\n  \
             voicecover                  Launch VoiceCover studio window\n  \
             voicecover --minimized      Start directly in the system tray\n  \
             voicecover ctl <cmd>        Control a running instance:\n    \
               toggle | hear | denoise | mute | preset <id> | status | show | hide | quit"
        );
        return;
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("voicecover=info")),
        )
        .init();

    let start_minimized = args.iter().any(|a| a == "--minimized");

    // If another VoiceCover instance is already running, focus it instead of spawning duplicates.
    if !start_minimized && send_ctl_command(&["show".into()]).is_ok() {
        info!("VoiceCover is already running — focused existing instance");
        return;
    }

    let config = AppConfig::load();
    let devices = AudioEngine::enumerate_devices();
    let initial_params = config.effective_params(&config.active_preset_id);
    let initial_preamp = config.preamp_params(false);
    let routing = config.routing_config();

    let engine = match AudioEngine::start(initial_params, initial_preamp, routing) {
        Ok(eng) => {
            eng.set_monitor_volume(config.monitor_volume);
            eng.set_ai_params(config.ai_params.clone());
            // Restore saved AI voice immediately on launch instead of waiting for first UI click 23/12/2026 20:03
            if let Some(active) = config.find_preset(&config.active_preset_id) {
                eng.set_ai_model(active.ai_model_id);
            }
            Some(eng)
        }
        Err(e) => {
            warn!("AudioEngine failed to start on launch: {e:#}");
            None
        }
    };

    let (tx, rx) = mpsc::channel::<ControlEvent>();

    // Ensure Ctrl+C / SIGTERM cleanly tears down PipeWire virtual mic & IPC socket!
    let tx_signal = tx.clone();
    let _ = ctrlc::set_handler(move || {
        let _ = tx_signal.send(ControlEvent::Quit);
    });

    let ipc = match IpcServer::start(tx.clone()) {
        Ok(server) => Some(server),
        Err(e) => {
            warn!("IPC server unavailable: {e:#}");
            None
        }
    };

    let tray = TrayHandle::start(
        tx.clone(),
        config.voice_changer_enabled,
        config.denoise_enabled,
    );
    let hotkeys = HotkeyManagerHandle::start(&config.hotkeys, tx.clone());

    let runtime = Arc::new(Mutex::new(RuntimeCore {
        config,
        engine,
        devices,
        mic_muted: false,
        tray,
        ipc,
        hotkeys,
        tx,
        rx,
        window_handle: None,
        quit_requested: false,
        toast: None,
    }));

    let runtime_for_exit = runtime.clone();

    gpui_platform::application()
        .with_assets(EmbeddedAssets)
        .with_quit_mode(QuitMode::Explicit)
        .run(move |cx: &mut App| {
            cx.set_global(SharedRuntime(runtime.clone()));
            spawn_control_event_loop(cx);

            if !start_minimized {
                open_or_focus_main_window(cx);
            }
        });

    // Final RAII safety net in case the event loop exited abnormally
    if let Ok(mut r) = runtime_for_exit.lock() {
        r.shutdown();
    }
}
