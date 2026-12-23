use gpui::{FontWeight, IntoElement, ParentElement, Styled, div, px};

use crate::ui::theme::Theme;

/// Hardware-style 16-segment LED VU meter (Emerald -> Amber -> Danger Peak).
pub fn render_vu_meter(label: &'static str, rms: f32, peak: f32) -> impl IntoElement {
    const SEGMENTS: usize = 16;
    // Perceptual dB mapping (-54 dB .. 0 dB) so quiet speech still gives lively feedback
    let db = if rms > 1e-5 {
        20.0 * rms.log10()
    } else {
        -60.0
    };
    let norm = ((db + 54.0) / 54.0).clamp(0.0, 1.0);
    let lit_count = (norm * SEGMENTS as f32).round() as usize;

    let peak_db = if peak > 1e-5 {
        20.0 * peak.log10()
    } else {
        -60.0
    };
    let peak_idx = (((peak_db + 54.0) / 54.0).clamp(0.0, 1.0) * (SEGMENTS - 1) as f32).round() as usize;
    let show_peak = peak > 0.008;

    let mut bars = div().flex().items_center().gap(px(2.0));
    for i in 0..SEGMENTS {
        let is_lit = i < lit_count || (show_peak && i == peak_idx);
        let color = if !is_lit {
            Theme::led_off()
        } else if i >= 14 {
            Theme::danger()
        } else if i >= 11 {
            Theme::amber()
        } else {
            Theme::emerald()
        };

        bars = bars.child(
            div()
                .w(px(4.0))
                .h(px(14.0))
                .rounded(px(1.5))
                .bg(color),
        );
    }

    div()
        .flex()
        .items_center()
        .gap(px(6.0))
        .child(
            div()
                .text_xs()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(Theme::ink_muted())
                .w(px(30.0))
                .whitespace_nowrap()
                .child(label),
        )
        .child(bars)
}
