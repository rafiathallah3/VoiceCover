use std::borrow::Cow;

use anyhow::Result;
use gpui::{AssetSource, SharedString};

/// Self-contained embedded SVG asset source so installed Linux & Windows binaries
/// never depend on external relative file paths.
pub struct EmbeddedAssets;

impl AssetSource for EmbeddedAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        let bytes: Option<&'static [u8]> = match path {
            "logo.svg" => Some(include_bytes!("../../assets/logo.svg")),
            "logo_base.svg" => Some(include_bytes!("../../assets/logo_base.svg")),
            "logo_accent.svg" => Some(include_bytes!("../../assets/logo_accent.svg")),
            "icons/alert.svg" => Some(include_bytes!("../../assets/icons/alert.svg")),
            "icons/check.svg" => Some(include_bytes!("../../assets/icons/check.svg")),
            "icons/copy.svg" => Some(include_bytes!("../../assets/icons/copy.svg")),
            "icons/cpu.svg" => Some(include_bytes!("../../assets/icons/cpu.svg")),
            "icons/flame.svg" => Some(include_bytes!("../../assets/icons/flame.svg")),
            "icons/gamepad.svg" => Some(include_bytes!("../../assets/icons/gamepad.svg")),
            "icons/headphones.svg" => Some(include_bytes!("../../assets/icons/headphones.svg")),
            "icons/keyboard.svg" => Some(include_bytes!("../../assets/icons/keyboard.svg")),
            "icons/megaphone.svg" => Some(include_bytes!("../../assets/icons/megaphone.svg")),
            "icons/mic.svg" => Some(include_bytes!("../../assets/icons/mic.svg")),
            "icons/mic_off.svg" => Some(include_bytes!("../../assets/icons/mic_off.svg")),
            "icons/phone.svg" => Some(include_bytes!("../../assets/icons/phone.svg")),
            "icons/plus.svg" => Some(include_bytes!("../../assets/icons/plus.svg")),
            "icons/power.svg" => Some(include_bytes!("../../assets/icons/power.svg")),
            "icons/radio.svg" => Some(include_bytes!("../../assets/icons/radio.svg")),
            "icons/rotate_ccw.svg" => Some(include_bytes!("../../assets/icons/rotate_ccw.svg")),
            "icons/search.svg" => Some(include_bytes!("../../assets/icons/search.svg")),
            "icons/settings.svg" => Some(include_bytes!("../../assets/icons/settings.svg")),
            "icons/sliders.svg" => Some(include_bytes!("../../assets/icons/sliders.svg")),
            "icons/sparkles.svg" => Some(include_bytes!("../../assets/icons/sparkles.svg")),
            "icons/star.svg" => Some(include_bytes!("../../assets/icons/star.svg")),
            "icons/star_filled.svg" => Some(include_bytes!("../../assets/icons/star_filled.svg")),
            "icons/trash.svg" => Some(include_bytes!("../../assets/icons/trash.svg")),
            "icons/user.svg" => Some(include_bytes!("../../assets/icons/user.svg")),
            "icons/volume.svg" => Some(include_bytes!("../../assets/icons/volume.svg")),
            "icons/wave.svg" => Some(include_bytes!("../../assets/icons/wave.svg")),
            _ => None,
        };
        Ok(bytes.map(Cow::Borrowed))
    }

    fn list(&self, _path: &str) -> Result<Vec<SharedString>> {
        Ok(Vec::new())
    }
}
