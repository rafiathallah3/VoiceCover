use gpui::{Rgba, rgb, rgba};

/// Studio Hardware Light palette — inspired by Teenage Engineering / Braun audio hardware.
pub struct Theme;

impl Theme {
    // Surfaces
    pub const CANVAS: u32 = 0xF7F7F5;       // Warm off-white chassis
    pub const SIDEBAR: u32 = 0xEFEFEA;      // Tactile light stone rail
    pub const SURFACE: u32 = 0xFFFFFF;      // Pure crisp cards & inspector
    pub const SURFACE_ALT: u32 = 0xF3F3EF;  // Subtle recessed well
    pub const SURFACE_HOVER: u32 = 0xECECE6;

    // Borders
    pub const BORDER: u32 = 0xE2E2DC;
    pub const BORDER_STRONG: u32 = 0xD0D0C8;

    // Ink
    pub const INK: u32 = 0x18181B;          // Deep studio graphite
    pub const INK_SECONDARY: u32 = 0x52525B;
    pub const INK_MUTED: u32 = 0x8A8A94;
    pub const INK_ON_DARK: u32 = 0xF7F7F5;

    // Signal Accents
    pub const ACCENT: u32 = 0xFF4D2E;       // Signal Vermilion
    pub const ACCENT_HOVER: u32 = 0xE63E20;
    pub const ACCENT_SOFT: u32 = 0xFFF0EC;  // Warm blush tint for active badges/cards
    pub const ACCENT_BORDER: u32 = 0xFFC2B5;

    // Audio Status / LEDs
    pub const EMERALD: u32 = 0x10B981;      // Ready / Active Virtual Mic / Healthy VU
    pub const EMERALD_SOFT: u32 = 0xE8F9F2;
    pub const AMBER: u32 = 0xF59E0B;        // High VU / Speaker feedback caution
    pub const AMBER_SOFT: u32 = 0xFEF6E7;
    pub const DANGER: u32 = 0xEF4444;       // Peak clip / Muted
    pub const DANGER_SOFT: u32 = 0xFEECEC;

    pub fn canvas() -> Rgba {
        rgb(Self::CANVAS)
    }
    pub fn sidebar() -> Rgba {
        rgb(Self::SIDEBAR)
    }
    pub fn surface() -> Rgba {
        rgb(Self::SURFACE)
    }
    pub fn surface_alt() -> Rgba {
        rgb(Self::SURFACE_ALT)
    }
    pub fn surface_hover() -> Rgba {
        rgb(Self::SURFACE_HOVER)
    }
    pub fn border() -> Rgba {
        rgb(Self::BORDER)
    }
    pub fn border_strong() -> Rgba {
        rgb(Self::BORDER_STRONG)
    }
    pub fn ink() -> Rgba {
        rgb(Self::INK)
    }
    pub fn ink_secondary() -> Rgba {
        rgb(Self::INK_SECONDARY)
    }
    pub fn ink_muted() -> Rgba {
        rgb(Self::INK_MUTED)
    }
    pub fn ink_on_dark() -> Rgba {
        rgb(Self::INK_ON_DARK)
    }
    pub fn accent() -> Rgba {
        rgb(Self::ACCENT)
    }
    pub fn accent_hover() -> Rgba {
        rgb(Self::ACCENT_HOVER)
    }
    pub fn accent_soft() -> Rgba {
        rgb(Self::ACCENT_SOFT)
    }
    pub fn accent_border() -> Rgba {
        rgb(Self::ACCENT_BORDER)
    }
    pub fn emerald() -> Rgba {
        rgb(Self::EMERALD)
    }
    pub fn emerald_soft() -> Rgba {
        rgb(Self::EMERALD_SOFT)
    }
    pub fn amber() -> Rgba {
        rgb(Self::AMBER)
    }
    pub fn amber_soft() -> Rgba {
        rgb(Self::AMBER_SOFT)
    }
    pub fn danger() -> Rgba {
        rgb(Self::DANGER)
    }
    pub fn danger_soft() -> Rgba {
        rgb(Self::DANGER_SOFT)
    }
    pub fn led_off() -> Rgba {
        rgba(0x18181B22)
    }
}
