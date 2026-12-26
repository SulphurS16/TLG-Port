//! Bodies come to rest after as long as on the console, at every frame rate.
//!
//! The physics library (Havok's newer kind) lets a body sleep once it has hardly moved for a while, and it counts that in its passes, not in time (0x66920, asked once a pass for each body that is
//! awake): the body has to stay about where it is for a window of 4 passes and then for four each of 4, 8, 16 and 32, 244 in all. The console has 60 passes a second, so that takes four seconds. Above
//! 60 frames a second every frame is a pass here (`steps.rs`): one second at 240, half of one at 450, and what moved slowly enough passed for lying still. Whatever slid, rolled, swung or tipped
//! over slowly stopped dead on its way.
//!
//! So only as many passes count as the console has. (The owner's ports of other ports found and mended the same; that a body's turning is compared from one pass that
//! counts to the next is from another port's `physics.rs`.)

use super::patch::{own, rd};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, Ordering::Relaxed};

own! {
    rests(also): 0x66920 0x0, fn(u64, u64, u64, u64) -> i32, rests;
}

/// A pass of the console's, in seconds.
const PASS: f32 = 1.0 / 60.0;

/// Whether the pass at hand counts, and in the upper byte whether the frame's second one does (`steps.rs` moves it down in between).
pub static COUNTS: AtomicU16 = AtomicU16::new(EACH | EACH << 8);
const NO: u16 = 0;
/// It does, but the one before didn't.
const AGAIN: u16 = 1;
/// So did the one before: all is as the library has it.
const EACH: u16 = 2;

/// How long ago the last pass that counted was, in seconds, as bits.
static SINCE: AtomicU32 = AtomicU32::new(0);
/// `pretend rests off`: each pass counts, as the game has it by itself.
static OFF: AtomicBool = AtomicBool::new(false);

/// Whether a pass of so many seconds counts, so long after the last that did, and how long ago that is then.
fn counts(pass: f32, since: f32) -> (bool, f32) {
    let since = since + pass;
    // (No other pass is nearer to the time.)
    if since >= PASS - pass / 2.0 { (true, (since - PASS).clamp(-PASS, PASS / 2.0)) } else { (false, since) }
}

/// A frame's physics begin: how long its two passes are, in seconds (0: there is no second one).
pub fn passes(first: f32, second: f32) {
    let mut since = f32::from_bits(SINCE.load(Relaxed));
    let mut before = COUNTS.load(Relaxed) & 0xFF;
    let mut next = |pass: f32| {
        let (yes, s) = counts(pass, since);
        since = s;
        before = if OFF.load(Relaxed) { EACH } else if !yes { NO } else if before == NO { AGAIN } else { EACH };
        before
    };
    let a = next(first);
    let b = if second > 0.0 { next(second) } else { NO };
    COUNTS.store(a | b << 8, Relaxed);
    SINCE.store(since.to_bits(), Relaxed);
    note(first + second);
}

pub fn command(s: &[&str]) -> Result<(), String> {
    match s {
        ["on"] => OFF.store(false, Relaxed),
        ["off"] => OFF.store(true, Relaxed),
        ["tell", name, seconds] => {
            *TOLD.lock() = Some(Told { name: name.to_string(), left: seconds.parse().map_err(|_| "seconds")?, since: 0.0, frames: 0, awake: 0, all: Vec::new() });
            return Ok(());
        }
        _ => return Err("pretend rests on|off | rests tell <name> <seconds>".into()),
    }
    crate::info!("bodies at rest: {}", if OFF.load(Relaxed) { "every pass counts" } else { "as many passes count as on the console" });
    Ok(())
}

// Of what the library keeps for a body (16 bytes): how many windows it came through, 0xFF for one that never sleeps. Of its motion: which kind it is of, how it turns. Of a kind (0x40 bytes): a quarter
// of the windows it takes, less one.
const THROUGH: u64 = 0xB;
const KIND: u64 = 0x38;
const TURNS: u64 = 0x60;
const WANTED: u64 = 0x38;

/// How each body turned in the last pass that counted, by the place of what is kept for it (a list without gaps).
#[repr(C, align(16))]
struct Turn(UnsafeCell<[f32; 4]>);
// SAFETY: a body is one thread's in each pass.
unsafe impl Sync for Turn {}
static TURNED: [Turn; 0x4000] = [const { Turn(UnsafeCell::new([0.0; 4])) }; 0x4000];

/// The end of a pass for one body: all bits set if it may sleep, else 0.
extern "sysv64" fn rests(kept: u64, motion: u64, kinds: u64, before: u64) -> i32 {
    // SAFETY: the library's own records, on the one thread that is at this body.
    unsafe {
        AWAKE.fetch_add((rd::<u8>(kept + THROUGH) != 0xFF) as u32, Relaxed);
        match COUNTS.load(Relaxed) & 0xFF {
            NO => answer(rd(kept + THROUGH), rd(kinds + rd::<u16>(motion + KIND) as u64 * 0x40 + WANTED)),
            c => {
                let turned = &TURNED[(kept >> 4) as usize % TURNED.len()];
                let last = Turn(UnsafeCell::new(turned.0.get().replace(rd(motion + TURNS))));
                own::rests()(kept, motion, kinds, if c == EACH { before } else { last.0.get() as u64 })
            }
        }
    }
}
/// What it said when it last looked.
fn answer(through: u8, wanted: u8) -> i32 {
    if through != 0xFF && through as u32 > wanted as u32 * 4 { -1 } else { 0 }
}

// --- For development ---------------------------------------------------------------------------------------------------------------

/// How often the library asked since the last frame, once a pass for each body that is awake (those that never sleep left out).
static AWAKE: AtomicU32 = AtomicU32::new(0);
struct Told {
    name: String,
    left: f32,
    since: f32,
    frames: u32,
    awake: u32,
    all: Vec<u32>,
}
/// `pretend rests tell <name> <seconds>`: how many are awake, every quarter of a second of the game's time, for so long.
static TOLD: parking_lot::Mutex<Option<Told>> = parking_lot::Mutex::new(None);

fn note(seconds: f32) {
    let n = AWAKE.swap(0, Relaxed);
    let mut told = TOLD.lock();
    let Some(t) = told.as_mut() else { return };
    // (A frame longer than one of the console's passes had two of them.)
    let n = if seconds > PASS * 1.02 { n / 2 } else { n };
    (t.since, t.frames, t.awake, t.left) = (t.since + seconds, t.frames + 1, t.awake + n, t.left - seconds);
    if t.since >= 0.25 {
        t.all.push(t.awake / t.frames);
        (t.since, t.frames, t.awake) = (t.since - 0.25, 0, 0);
    }
    if t.left <= 0.0 {
        crate::info!("rests {}: bodies awake, every quarter of a second: {:?}", t.name, t.all);
        *told = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_many_passes_count_as_on_the_console() {
        // (Passes a second: two a frame up to 60 frames a second, one above.)
        for (rate, want) in [(50.0f32, 50.0f32), (60.0, 60.0), (80.0, 60.0), (90.0, 60.0), (100.0, 60.0), (120.0, 60.0), (165.0, 60.0), (240.0, 60.0), (450.0, 60.0), (1000.0, 60.0)] {
            let (mut since, mut n) = (0.0, 0);
            for _ in 0..(10.0 * rate) as u32 {
                let (yes, s) = counts(1.0 / rate, since);
                (since, n) = (s, n + yes as u32);
            }
            assert!((n as f32 / 10.0 - want).abs() <= want * 0.02, "{rate}: {n} in ten seconds");
        }
    }

    #[test]
    fn at_the_consoles_rate_all_is_the_librarys_own() {
        for _ in 0..10 {
            passes(PASS, PASS);
            assert_eq!(COUNTS.load(Relaxed), EACH | EACH << 8);
        }
        let mut l = Vec::new();
        for _ in 0..240 {
            passes(1.0 / 240.0, 0.0);
            l.push(COUNTS.load(Relaxed) & 0xFF);
        }
        assert!((59..=61).contains(&l.iter().filter(|c| **c == AGAIN).count()) && l.iter().skip(4).all(|c| *c != EACH), "{l:?}");
    }

    #[test]
    fn between_two_that_count_the_answer_stays() {
        assert_eq!([(0, 4), (16, 4), (17, 4), (254, 4), (255, 4), (1, 0)].map(|(t, w)| answer(t, w)), [0, 0, -1, -1, 0, -1]);
    }
}
