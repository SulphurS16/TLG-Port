//! For tests (`native eyes on`, `native eyes off <name>`): where each picture that was shown looks and from where, when it was handed over and when it was on the screen, and all movement of the
//! mouse meanwhile. `tools/native/shake.py` says by that how evenly the view turns under a hand.

use super::view::View;
use parking_lot::Mutex;
use std::fmt::Write;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::time::Instant;

static ON: AtomicBool = AtomicBool::new(false);
pub fn on() -> bool {
    ON.load(Relaxed)
}

struct Picture {
    id: u64,
    handed: f64,
    planned: f64,
    seen: f64,
    /// How far on from the frame before it is (1: the frame's own), of how many pictures.
    part: f32,
    of: u32,
    look: [f64; 2],
    at: [f32; 3],
    /// Where it has the mouse (`turn::had`), and when it was told so.
    had: Option<(Instant, [f64; 2])>,
}
#[derive(Default)]
struct Eyes {
    pictures: Vec<Picture>,
    mouse: Vec<(f64, [f64; 2])>,
}
static EYES: Mutex<Eyes> = Mutex::new(Eyes { pictures: Vec::new(), mouse: Vec::new() });

fn ms(t: Instant) -> f64 {
    t.saturating_duration_since(crate::log::start_instant()).as_secs_f64() * 1e3
}

/// A picture goes to the window.
pub fn shows(id: u64, planned: Option<Instant>, part: f32, of: u32, view: Option<&View>, had: Option<(Instant, [f64; 2])>) {
    let Some(v) = view.filter(|_| on()) else { return };
    // (Ahead, by the axes of the camera in the world: the same for the engine's own numbers and for those of a picture in between.)
    let a: [f64; 3] = std::array::from_fn(|r| v.to_camera[r][2] as f64);
    let look = [a[0].atan2(a[2]).to_degrees(), a[1].clamp(-1.0, 1.0).asin().to_degrees()];
    let now = ms(Instant::now());
    EYES.lock().pictures.push(Picture { id, handed: now, planned: planned.map_or(now, ms), seen: 0.0, part, of, look, at: v.at, had });
}
/// It is on the screen.
pub fn seen(id: u64, now: Instant) {
    if on() {
        EYES.lock().pictures.iter_mut().rev().take(32).filter(|p| p.id == id).for_each(|p| p.seen = ms(now));
    }
}
/// All turning the mouse asked for so far, in radians.
pub fn mouse(now: Instant, total: [f64; 2]) {
    if on() {
        EYES.lock().mouse.push((ms(now), total.map(f64::to_degrees)));
    }
}

pub fn command(s: &str, name: Option<&str>) -> Result<(), String> {
    match (s, name) {
        ("on", _) => {
            *EYES.lock() = Eyes::default();
            ON.store(true, Relaxed);
            Ok(())
        }
        ("off", name) => {
            ON.store(false, Relaxed);
            let e = std::mem::take(&mut *EYES.lock());
            let mut t = String::new();
            for p in &e.pictures {
                let (told, had) = p.had.map_or((0.0, [0.0; 2]), |h| (ms(h.0), h.1.map(f64::to_degrees)));
                let _ = write!(t, "p {:.3} {:.3} {:.3} {:.3} {} {:.4} {:.4} {:.4} {:.4} {:.4}", p.handed, p.planned, p.seen, p.part, p.of, p.look[0], p.look[1], p.at[0], p.at[1], p.at[2]);
                let _ = writeln!(t, " {told:.3} {:.4} {:.4}", had[0], had[1]);
            }
            for (at, m) in &e.mouse {
                let _ = writeln!(t, "m {at:.3} {:.4} {:.4}", m[0], m[1]);
            }
            let f = crate::run_dir().ok_or("no folder")?.join(format!("eyes-{}.txt", name.unwrap_or("x")));
            std::fs::write(&f, t).map_err(|e| e.to_string())?;
            crate::info!("native: {} pictures and {} movements of the mouse in {}", e.pictures.len(), e.mouse.len(), f.display());
            Ok(())
        }
        _ => Err("native eyes on | off <name>".into()),
    }
}
