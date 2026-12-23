use std::cell::Cell;
use std::rc::Rc;

use gpui::{
    App, Bounds, ElementId, FontWeight, InteractiveElement, IntoElement, MouseButton,
    MouseDownEvent, MouseMoveEvent, ParentElement, Pixels, Styled, Window, canvas, div, px,
    relative,
};

use crate::ui::theme::Theme;

/// Tactile Studio Hardware horizontal fader with pixel-accurate click & drag
/// tracking via a lightweight prepaint bounds capture (zero external widgets).
#[allow(clippy::too_many_arguments)]
pub fn render_fader(
    id: impl Into<ElementId>,
    label: impl Into<String>,
    readout: impl Into<String>,
    value: f32,
    min: f32,
    max: f32,
    accent: bool,
    on_change: impl Fn(f32, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    let pct = if (max - min).abs() > 1e-6 {
        ((value - min) / (max - min)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let bounds_cell = Rc::new(Cell::new(Bounds::<Pixels>::default()));
    let bounds_for_canvas = bounds_cell.clone();
    let bounds_for_down = bounds_cell.clone();
    let bounds_for_move = bounds_cell;

    let cb = Rc::new(on_change);
    let cb_down = cb.clone();
    let cb_move = cb;

    let fill_color = if accent { Theme::accent() } else { Theme::ink() };
    let label_str: String = label.into();
    let readout_str: String = readout.into();

    let compute_val = move |pos_x: Pixels, bounds: Bounds<Pixels>| -> f32 {
        let width_f: f32 = bounds.size.width.into();
        if width_f <= 1.0 {
            return value;
        }
        let left_f: f32 = bounds.origin.x.into();
        let x_f: f32 = pos_x.into();
        let ratio = ((x_f - left_f) / width_f).clamp(0.0, 1.0);
        min + ratio * (max - min)
    };

    div()
        .flex()
        .flex_col()
        .gap(px(5.0))
        .w_full()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(Theme::ink_secondary())
                        .child(label_str),
                )
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(Theme::ink())
                        .child(readout_str),
                ),
        )
        .child(
            div()
                .id(id.into())
                .relative()
                .h(px(22.0))
                .w_full()
                .flex()
                .items_center()
                .cursor_pointer()
                .on_mouse_down(MouseButton::Left, move |ev: &MouseDownEvent, window, cx| {
                    let b = bounds_for_down.get();
                    let next = compute_val(ev.position.x, b);
                    cb_down(next, window, cx);
                })
                .on_mouse_move(move |ev: &MouseMoveEvent, window, cx| {
                    if ev.pressed_button == Some(MouseButton::Left) {
                        let b = bounds_for_move.get();
                        let next = compute_val(ev.position.x, b);
                        cb_move(next, window, cx);
                    }
                })
                // Background track
                .child(
                    div()
                        .relative()
                        .w_full()
                        .h(px(6.0))
                        .rounded(px(3.0))
                        .bg(Theme::border())
                        .child(
                            div()
                                .h_full()
                                .w(relative(pct))
                                .rounded(px(3.0))
                                .bg(fill_color),
                        ),
                )
                // Tactile hardware knob aligned to pct
                .child(
                    div()
                        .absolute()
                        .left(relative(pct))
                        .ml(px(-7.0))
                        .w(px(14.0))
                        .h(px(14.0))
                        .rounded_full()
                        .bg(Theme::surface())
                        .border_2()
                        .border_color(fill_color),
                )
                // Invisible zero-cost bounds sensor
                .child(
                    canvas(
                        move |bounds, _, _| {
                            bounds_for_canvas.set(bounds);
                        },
                        |_, _, _, _| {},
                    )
                    .absolute()
                    .inset_0(),
                ),
        )
}
