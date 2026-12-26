//! The game's hint boxes, at the upper right of its interface: moved as the HUD's settings have it (`sizes::hud_shift`), to the edge of a wider picture and away from the edges.
//!
//! One task keeps and draws them all (0x90fdf0), piece by piece by one function (0xd30100): while it runs, that function's pieces are moved. So they move at once, those that are there already too, and
//! nothing the game itself goes by is changed.
//!
//! *Not done yet:* the picture's whole width (`hud_width`, which waits in the table). The boxes go there, but the card clips the interface's draws at its 16:9 area, whatever the scissor says (`layer::interface`
//! gives them that area as their viewport). Their own draws need an area moved with them instead, so the drawing side has to tell them apart: each box begins lists of its own (0xd2fd30, 0x90 bytes each).

use super::patch::own;
use std::cell::Cell;

own! {
    boxes(also): 0x90fdf0 0x0, fn(u64), boxes;
    piece(also): 0xd30100 0x0, fn(f32, f32, f32, f32, f32, f32, f32, f32, u64, u32), piece;
}

thread_local! {
    /// How far the pieces this thread draws are moved, in units of the interface.
    static MOVED: Cell<(f32, f32)> = const { Cell::new((0.0, 0.0)) };
}

extern "sysv64" fn boxes(o: u64) {
    MOVED.set(crate::sizes::hud_shift());
    own::boxes()(o);
    MOVED.set((0.0, 0.0));
}

/// A piece of a texture into a rectangle, in points of the picture.
#[allow(clippy::too_many_arguments)]
extern "sysv64" fn piece(x: f32, y: f32, w: f32, h: f32, u0: f32, v0: f32, u1: f32, v1: f32, on: u64, color: u32) {
    let (dx, dy) = MOVED.get();
    let (dx, dy) = if (dx, dy) == (0.0, 0.0) { (0.0, 0.0) } else { let (w, h) = crate::sizes::picture_size(); (dx * w / 1920.0, dy * h / 1080.0) };
    own::piece()(x + dx, y + dy, w, h, u0, v0, u1, v1, on, color);
}
