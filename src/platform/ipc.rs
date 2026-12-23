use std::io::{BufRead, BufReader, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use tracing::{info, warn};

use crate::platform::ControlEvent;

#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
#[cfg(unix)]
use std::path::PathBuf;

#[cfg(windows)]
use std::net::{TcpListener, TcpStream};

#[cfg(unix)]
pub fn socket_path() -> PathBuf {
    if let Ok(dir) = std::env::var("XDG_RUNTIME_DIR") {
        PathBuf::from(dir).join("voicecover.sock")
    } else {
        PathBuf::from("/tmp/voicecover.sock")
    }
}

#[cfg(windows)]
const WINDOWS_IPC_ADDR: &str = "127.0.0.1:47821";

/// Background IPC server handling `voicecover ctl <cmd>` calls from Hyprland
/// keybinds, Waybar, or scripts. Cleans up its socket cleanly on Drop.
pub struct IpcServer {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    #[cfg(unix)]
    sock_path: PathBuf,
}

impl IpcServer {
    pub fn start(tx: Sender<ControlEvent>) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = stop.clone();

        #[cfg(unix)]
        {
            let path = socket_path();
            let _ = std::fs::remove_file(&path);
            let listener = UnixListener::bind(&path)
                .with_context(|| format!("Failed to bind IPC socket at {}", path.display()))?;
            listener.set_nonblocking(true)?;
            info!("IPC server listening on {}", path.display());

            let handle = thread::Builder::new()
                .name("vc-ipc".into())
                .spawn(move || {
                    while !stop_clone.load(Ordering::Relaxed) {
                        match listener.accept() {
                            Ok((stream, _)) => {
                                handle_unix_client(stream, &tx);
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                                thread::sleep(Duration::from_millis(25));
                            }
                            Err(e) => {
                                warn!("IPC accept error: {e}");
                                thread::sleep(Duration::from_millis(100));
                            }
                        }
                    }
                })?;

            Ok(Self {
                stop,
                handle: Some(handle),
                sock_path: path,
            })
        }

        #[cfg(windows)]
        {
            let listener = TcpListener::bind(WINDOWS_IPC_ADDR)
                .with_context(|| format!("Failed to bind Windows IPC on {WINDOWS_IPC_ADDR}"))?;
            listener.set_nonblocking(true)?;
            info!("IPC server listening on {WINDOWS_IPC_ADDR}");

            let handle = thread::Builder::new()
                .name("vc-ipc".into())
                .spawn(move || {
                    while !stop_clone.load(Ordering::Relaxed) {
                        match listener.accept() {
                            Ok((stream, _)) => {
                                handle_tcp_client(stream, &tx);
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                                thread::sleep(Duration::from_millis(25));
                            }
                            Err(e) => {
                                warn!("IPC accept error: {e}");
                                thread::sleep(Duration::from_millis(100));
                            }
                        }
                    }
                })?;

            Ok(Self {
                stop,
                handle: Some(handle),
            })
        }
    }

    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        #[cfg(unix)]
        {
            let _ = std::fs::remove_file(&self.sock_path);
        }
    }
}

impl Drop for IpcServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(unix)]
fn handle_unix_client(mut stream: UnixStream, tx: &Sender<ControlEvent>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let mut line = String::new();
    let mut reader = BufReader::new(&stream);
    if reader.read_line(&mut line).is_ok() {
        let reply = dispatch_command(line.trim(), tx);
        let _ = writeln!(stream, "{reply}");
    }
}

#[cfg(windows)]
fn handle_tcp_client(mut stream: TcpStream, tx: &Sender<ControlEvent>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let mut line = String::new();
    let mut reader = BufReader::new(&stream);
    if reader.read_line(&mut line).is_ok() {
        let reply = dispatch_command(line.trim(), tx);
        let _ = writeln!(stream, "{reply}");
    }
}

fn dispatch_command(cmd: &str, tx: &Sender<ControlEvent>) -> String {
    let mut parts = cmd.split_whitespace();
    let Some(action) = parts.next() else {
        return r#"{"ok":false,"error":"empty command"}"#.to_string();
    };

    match action {
        "toggle" => {
            let _ = tx.send(ControlEvent::ToggleVoiceChanger);
            r#"{"ok":true,"action":"toggle"}"#.to_string()
        }
        "hear" => {
            let _ = tx.send(ControlEvent::ToggleHearMyself);
            r#"{"ok":true,"action":"hear"}"#.to_string()
        }
        "denoise" => {
            let _ = tx.send(ControlEvent::ToggleDenoise);
            r#"{"ok":true,"action":"denoise"}"#.to_string()
        }
        "mute" => {
            let _ = tx.send(ControlEvent::ToggleMute);
            r#"{"ok":true,"action":"mute"}"#.to_string()
        }
        "show" => {
            let _ = tx.send(ControlEvent::ShowWindow);
            r#"{"ok":true,"action":"show"}"#.to_string()
        }
        "hide" => {
            let _ = tx.send(ControlEvent::HideWindow);
            r#"{"ok":true,"action":"hide"}"#.to_string()
        }
        "quit" => {
            let _ = tx.send(ControlEvent::Quit);
            r#"{"ok":true,"action":"quit"}"#.to_string()
        }
        "preset" => {
            if let Some(id) = parts.next() {
                let _ = tx.send(ControlEvent::SelectPreset(id.to_string()));
                format!(r#"{{"ok":true,"action":"preset","id":"{id}"}}"#)
            } else {
                r#"{"ok":false,"error":"missing preset id"}"#.to_string()
            }
        }
        "status" => {
            let (reply_tx, reply_rx) = mpsc::channel();
            if tx.send(ControlEvent::GetStatus(reply_tx)).is_err() {
                return r#"{"ok":false,"error":"app shutting down"}"#.to_string();
            }
            match reply_rx.recv_timeout(Duration::from_millis(800)) {
                Ok(snapshot) => serde_json::to_string(&snapshot)
                    .unwrap_or_else(|_| r#"{"ok":false}"#.to_string()),
                Err(_) => r#"{"ok":false,"error":"status timeout"}"#.to_string(),
            }
        }
        other => format!(r#"{{"ok":false,"error":"unknown command: {other}"}}"#),
    }
}

/// Client entry point invoked by `voicecover ctl <command> [args...]`.
pub fn send_ctl_command(args: &[String]) -> Result<String> {
    if args.is_empty() {
        return Err(anyhow!(
            "Usage: voicecover ctl <toggle|hear|denoise|mute|preset <id>|show|hide|status|quit>"
        ));
    }
    let payload = args.join(" ");

    #[cfg(unix)]
    {
        let path = socket_path();
        let mut stream = UnixStream::connect(&path).with_context(|| {
            format!(
                "VoiceCover does not appear to be running (could not connect to {})",
                path.display()
            )
        })?;
        stream.set_read_timeout(Some(Duration::from_secs(2)))?;
        writeln!(stream, "{payload}")?;
        stream.flush()?;
        let mut response = String::new();
        let mut reader = BufReader::new(stream);
        reader.read_line(&mut response)?;
        Ok(response.trim().to_string())
    }

    #[cfg(windows)]
    {
        let mut stream = TcpStream::connect(WINDOWS_IPC_ADDR).with_context(|| {
            "VoiceCover does not appear to be running (could not connect to local IPC)"
        })?;
        stream.set_read_timeout(Some(Duration::from_secs(2)))?;
        writeln!(stream, "{payload}")?;
        stream.flush()?;
        let mut response = String::new();
        let mut reader = BufReader::new(stream);
        reader.read_line(&mut response)?;
        Ok(response.trim().to_string())
    }
}
