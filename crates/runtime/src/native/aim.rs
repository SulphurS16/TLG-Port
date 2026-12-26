//! The mirror held up (and whatever else the boy points with) is aimed with the mouse.
//!
//! The game turns that aim with the left stick, and its camera follows the boy meanwhile, locked: the mouse, which turns the camera itself (`title_patches::patch_mouse_camera`), did nothing there, and only the
//! keys for walking could aim. The boy's pointing (`PlayerAi2Instruction`) has angles of its own, and one function adds the stick to them once a step (0x498630). The mouse's turn is added to the same angles
//! right before it, count by count as everywhere else, without the stick's soft start. How far the aim goes up, down and to the sides, and the boy turning along with it, stay the game's, and a hand on the mouse
//! counts as one on the stick: the aim isn't drawn to what is near it.

use super::patch::{own, rd, wr};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

own! {
    aim(also): 0x498630 0x0, fn(u64), aim;
}

/// Of the pointing: the step's length, its angles in degrees (up and down, to the sides), how far up and down, how long it takes no stick yet, the stick (up and down, to the sides), what it does (8, 16: aims by itself).
const STEP: u64 = 0x38;
const ANGLES: [u64; 2] = [0xA0, 0xA4];
const RANGE: u64 = 0x268;
const WAITS: u64 = 0x27C;
const STICK: [u64; 2] = [0x280, 0x284];
const DOES: u64 = 0x28C;
const BY_ITSELF: u32 = 0x18;
/// The least the function takes for a stick that's held.
const HELD: f32 = 1.5e-5;

/// What the mouse has turned since the last step, in degrees (left, up), and when somebody last pointed (process ms, as f64 bits).
static TURN: Mutex<[f32; 2]> = Mutex::new([0.0; 2]);
static POINTED: AtomicU64 = AtomicU64::new(0);
/// Tests: what the aim does goes into the log.
pub static TELL: AtomicBool = AtomicBool::new(false);

/// The mouse moved while playing (radians, positive to the left and up). True: somebody points, and it's theirs.
pub fn moved(left: f32, up: f32) -> bool {
    if crate::log::elapsed_ms() - f64::from_bits(POINTED.load(Relaxed)) > 100.0 {
        return false;
    }
    let mut t = TURN.lock();
    for (t, v) in t.iter_mut().zip([left, up]) {
        *t = (*t + v.to_degrees()).clamp(-90.0, 90.0);
    }
    true
}

extern "sysv64" fn aim(o: u64) {
    POINTED.store(crate::log::elapsed_ms().to_bits(), Relaxed);
    let [left, up] = std::mem::take(&mut *TURN.lock());
    // SAFETY: the engine's own object, on the thread that works on it.
    unsafe {
        let free = rd::<f32>(o + STEP) != 0.0 && rd::<f32>(o + WAITS) <= 0.0 && rd::<u32>(o + DOES) & BY_ITSELF == 0;
        let stick = STICK.map(|s| rd::<f32>(o + s));
        let held = stick.iter().any(|v| v.abs() > 1e-5);
        if free && (left != 0.0 || up != 0.0) {
            let range = rd::<f32>(o + RANGE);
            wr(o + ANGLES[0], (rd::<f32>(o + ANGLES[0]) - up).clamp(-range, range));
            wr(o + ANGLES[1], rd::<f32>(o + ANGLES[1]) + left);
            if !held {
                wr(o + STICK[1], HELD);
            }
        }
        own::aim()(o);
        if free && !held {
            wr(o + STICK[1], stick[1]);
        }
        if TELL.load(Relaxed) && free && (held || left != 0.0 || up != 0.0) {
            crate::info!("aim: stick {stick:?} mouse {:?} angles {:?}", [left, up], ANGLES.map(|a| rd::<f32>(o + a)));
        }
    }
}
