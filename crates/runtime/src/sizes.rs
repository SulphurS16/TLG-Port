//! The sizes things are drawn at: the picture's, the scene's (smaller while an upscaler scales it), the area of the menus and prompts,
//! and the scene's shift by parts of a texel that upscalers work with.

/// The game's 2D interface area (menus, subtitles): its size in
/// percent of the screen's height (PC Settings `menu_size`) and, on pictures
/// wider than 16:9, a 16:9 area in the middle. f32 bits; 0: not set.
static UI_SCALE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The menus' size changed (percent).
pub fn set_ui_scale(pct: u32) {
    UI_SCALE.store((pct.clamp(50, 150) as f32 / 100.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
}

fn ui_scale() -> f32 {
    match UI_SCALE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => 1.0,
        b => f32::from_bits(b),
    }
}

/// The game renders a picture wider or taller than 16:9 (its interface then
/// keeps a 16:9 area).
pub static UI_NOT_16_9: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The game's render size (width << 32 | height; 0 before the executable
/// loads).
pub static RENDER_SIZE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The size the game renders its scene at (width << 32 | height): the render
/// size, or below it while upscaling (`native::upscaling::render_scale`); 0 before the
/// game's display mode is set (then RENDER_SIZE).
pub static SCENE_SIZE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The scene's size (`SCENE_SIZE`, else the render size).
pub fn scene_size() -> (u32, u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let s = match SCENE_SIZE.load(Relaxed) {
        0 => RENDER_SIZE.load(Relaxed),
        s => s,
    };
    ((s >> 32) as u32, s as u32)
}

/// The scene's sub-pixel jitter for the upscalers, in pixels of the render
/// size (x and y as f32 bits; 0: none): `scene_jitter`.
pub static JITTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The `jitter` control command set JITTER (applied without an upscaler).
pub static JITTER_DEBUG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The viewport offset that jitters a draw: the scene's draws only - those
/// that test depth into a viewport of the whole render size or half of it
/// (the game's half-size transparents), at that viewport's scale. Shadow
/// maps, full-screen passes and the interface keep theirs. Debug:
/// TLG_JITTER_TEST=<x>,<y> (pixels) holds a fixed offset.
pub fn scene_jitter(vp_w: f32, vp_h: f32, depth_test: bool) -> Option<(f32, f32)> {
    use std::sync::atomic::Ordering::Relaxed;
    static TEST: std::sync::OnceLock<Option<(f32, f32)>> = std::sync::OnceLock::new();
    let test = *TEST.get_or_init(|| {
        let v = std::env::var("TLG_JITTER_TEST").ok()?;
        let (x, y) = v.split_once(',')?;
        Some((x.trim().parse().ok()?, y.trim().parse().ok()?))
    });
    let bits = JITTER.load(Relaxed);
    let (jx, jy) = match test {
        Some(t) => t,
        // (No upscaler now: no jitter, whatever the last one left.)
        None if bits == 0 || (!crate::native::upscaling::active() && !JITTER_DEBUG.load(Relaxed)) => return None,
        None => (f32::from_bits((bits >> 32) as u32), f32::from_bits(bits as u32)),
    };
    if !depth_test {
        return None;
    }
    let (rw, rh) = scene_size();
    let (rw, rh) = (rw as f32, rh as f32);
    if rw <= 0.0 || rh <= 0.0 {
        return None;
    }
    let near = |a: f32, b: f32| (a - b).abs() <= 1.0;
    let k = if near(vp_w, rw) && near(vp_h.abs(), rh) {
        1.0
    } else if near(vp_w, rw / 2.0) && near(vp_h.abs(), rh / 2.0) {
        0.5
    } else {
        return None;
    };
    Some((jx * k, jy * k))
}

/// Whether anything of the interface is drawn anywhere but in the whole picture (a draw's
/// target size decides the 16:9 part: `ui_area`).
pub fn ui_area_active() -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    ui_scale() != 1.0 || UI_NOT_16_9.load(Relaxed) || HUD.load(Relaxed) & 0xFF_FEFF != 100 << 16
}

/// The hints in play, where they are and how large (PC Settings `hud_width`, `hud_margin`, `hud_scale`): how far from the edges in percent, 256 for the
/// picture's whole width, and from 65536 on the size in percent.
static HUD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(100 << 16);

/// All three as the settings have them.
pub fn set_hud() {
    let of = |k: &str, no: u32| crate::pc_settings::get(k).trim().parse::<u32>().unwrap_or(no);
    let wide = (crate::pc_settings::get("hud_width") == "full") as u32;
    HUD.store(of("hud_margin", 0).min(20) | wide << 8 | of("hud_scale", 100).clamp(50, 150) << 16, std::sync::atomic::Ordering::Relaxed);
}

/// The area of the hints in a `w` x `h` target: x, y, width, height, all of it as if the whole interface were as large as they are. The game has them in its upper right corner, so that corner lies on the
/// upper right one of the 16:9 area in the middle, or of the whole picture.
pub fn hud_area(w: f32, h: f32) -> (f32, f32, f32, f32) {
    let hud = HUD.load(std::sync::atomic::Ordering::Relaxed);
    hud_in(w, h, (hud >> 16) as f32 / 100.0, hud & 256 != 0, (hud & 255) as f32 / 100.0)
}
fn hud_in(w: f32, h: f32, size: f32, wide: bool, margin: f32) -> (f32, f32, f32, f32) {
    let (bw, bh) = frame_in(w, h);
    let right = if wide { w } else { (w + bw) / 2.0 };
    (right - bw * (size + margin), (h - bh) / 2.0 + bh * margin, bw * size, bh * size)
}

/// The largest 16:9 area's size in a target.
fn frame_in(w: f32, h: f32) -> (f32, f32) {
    if w * 9.0 > h * 16.0 { (h * 16.0 / 9.0, h) } else { (w, w * 9.0 / 16.0) }
}

/// A point of the picture, as parts of its width and height, in the menus' own units: 1920x1080 over the area they are drawn in.
pub fn on_menus(x: f32, y: f32) -> (f32, f32) {
    let r = RENDER_SIZE.load(std::sync::atomic::Ordering::Relaxed);
    let (w, h) = if r == 0 { (1920.0, 1080.0) } else { ((r >> 32) as f32, r as u32 as f32) };
    let (left, top, wide, high) = ui_area(w, h);
    ((x * w - left) / wide * 1920.0, (y * h - top) / high * 1080.0)
}

/// The interface area in a `w` x `h` target: x, y, width, height - the
/// largest 16:9 area in the middle, at the menus and HUD size.
pub fn ui_area(w: f32, h: f32) -> (f32, f32, f32, f32) {
    let s = ui_scale();
    let (bw, bh) = frame_in(w, h);
    let (aw, ah) = (bw * s, bh * s);
    ((w - aw) / 2.0, (h - ah) / 2.0, aw, ah)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hud_keeps_its_corner() {
        // 21:9: the 16:9 area is 1920 wide with 320 at each side.
        assert_eq!(hud_in(2560.0, 1080.0, 1.0, false, 0.0), (320.0, 0.0, 1920.0, 1080.0));
        assert_eq!(hud_in(2560.0, 1080.0, 1.0, true, 0.0), (640.0, 0.0, 1920.0, 1080.0));
        // Smaller, and a tenth of the width and height away from the edges: the corner moves, not the middle.
        assert_eq!(hud_in(2560.0, 1080.0, 0.5, true, 0.1), (2560.0 - 960.0 - 192.0, 108.0, 960.0, 540.0));
        // Taller than 16:9: its top stays the 16:9 area's.
        assert_eq!(hud_in(1920.0, 1200.0, 1.0, true, 0.0), (0.0, 60.0, 1920.0, 1080.0));
    }
}
