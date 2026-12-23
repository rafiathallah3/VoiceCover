use anyhow::Result;

#[cfg(target_os = "linux")]
pub fn set_autostart(enabled: bool) -> Result<()> {
    use std::fs;
    let Some(base) = directories::BaseDirs::new() else {
        return Ok(());
    };
    let dir = base.config_dir().join("autostart");
    let desktop_path = dir.join("voicecover.desktop");

    if enabled {
        fs::create_dir_all(&dir)?;
        let exe = std::env::current_exe()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| "voicecover".to_string());
        let content = format!(
            "[Desktop Entry]\n\
             Type=Application\n\
             Version=1.0\n\
             Name=VoiceCover\n\
             Comment=Real-time voice filter studio\n\
             Exec={exe} --minimized\n\
             Icon=voicecover\n\
             Terminal=false\n\
             X-GNOME-Autostart-enabled=true\n"
        );
        fs::write(&desktop_path, content)?;
    } else if desktop_path.exists() {
        let _ = fs::remove_file(&desktop_path);
    }
    Ok(())
}

#[cfg(target_os = "windows")]
pub fn set_autostart(enabled: bool) -> Result<()> {
    use winreg::RegKey;
    use winreg::enums::*;

    let hkcu = RegKey::predef(HKEY_CURRENT_USER);
    let (key, _) = hkcu.create_subkey("Software\\Microsoft\\Windows\\CurrentVersion\\Run")?;
    if enabled {
        let exe = std::env::current_exe()
            .map(|p| format!("\"{}\" --minimized", p.display()))
            .unwrap_or_else(|_| "voicecover.exe --minimized".to_string());
        key.set_value("VoiceCover", &exe)?;
    } else {
        let _ = key.delete_value("VoiceCover");
    }
    Ok(())
}
