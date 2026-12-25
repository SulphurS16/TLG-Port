//! Things that put themselves on one of the engine's lists before they are finished.
//!
//! Its managers keep what they look after in lists: what is new, what only they still hold, what is in use. Once a frame each takes in what is new, and has it worked on by jobs.
//!
//! Two classes put themselves on such a list in the middle of their own constructor, on a thread that loads: the motions of characters (0x5a8090, 20 KB with some thirty lists of their own, by
//! 0xca4a80) and the things scripts look after (0xe333c0). From there on it is a race: the next frame may take the thing in and work on it while it is still being made. On the console a frame is
//! 33 ms long and that hardly ever happened. A loading screen here has 700 frames a second: about one start or area in a hundred ended with memory that wasn't what it seemed (found 2026-12-25).
//!
//! So a new one stays with us until its constructor is through and somebody holds it.

use super::patch::own;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, Ordering::*};
use std::time::{Duration, Instant};

own! {
    motion_made(also): 0x5a7f20 0x0, fn(u64, u64, u64) -> u64, motion_made;
    motion_joins(also): 0xca9f30 0x0, fn(u64, *const u64), motion_joins;
    motions(also): 0xd0ded0 0x0, fn(u64, u64) -> u64, motions;
    state_made(also): 0x5a9080 0x0, fn(u64), state_made;
    scripted_made(also): 0xe33250 0x0, fn(u64, u64, u64) -> u64, scripted_made;
    scripted_made_other(also): 0xc06560 0x0, fn(u64, u64, u64) -> u64, scripted_made_other;
    scripted_joins(also): 0xe40810 0x0, fn(u64, *const u64), scripted_joins;
    scripted(also): 0xe3ae90 0x0, fn(u64, u64) -> u64, scripted;
}

struct New {
    manager: u64,
    thing: u64,
    since: Instant,
    /// Its constructor is through.
    finished: bool,
}
/// Of each kind those not handed to their manager yet, in their order. We hold each of them.
static MOTIONS: Mutex<Vec<New>> = Mutex::new(Vec::new());
static SCRIPTED: Mutex<Vec<New>> = Mutex::new(Vec::new());
/// One that nobody holds goes to its manager after two frames of the console, which destroys it.
const GRACE: Duration = Duration::from_millis(66);
/// Hands a thing that nobody holds any more to whoever destroys those.
const LAST: u64 = 0xcd54c0;

/// How many hold a thing.
fn holders(thing: u64) -> &'static AtomicU32 {
    // SAFETY: the engine's own count, which it changes with locked instructions too; the thing is held while this is used.
    unsafe { AtomicU32::from_ptr((thing + 8) as *mut u32) }
}

type Joins = extern "sysv64" fn(u64, *const u64);

thread_local!(static MAKING: std::cell::Cell<u32> = const { std::cell::Cell::new(0) });

/// For tests (`TLG_NEWBORN`): `own` leaves it to the engine, `late` makes the motions' constructor three milliseconds longer where it is half through. With `own,late` the first area ends the game,
/// with `late` alone nothing may happen.
fn asked(what: &str) -> bool {
    static ASKED: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| std::env::var("TLG_NEWBORN").unwrap_or_default());
    ASKED.split(',').any(|x| x == what)
}

fn joins(new: &Mutex<Vec<New>>, own: Joins, manager: u64, at: *const u64) {
    // (One that comes back is finished.)
    if MAKING.get() == 0 || asked("own") {
        return own(manager, at);
    }
    // SAFETY: the caller's own place with the thing in it.
    let thing = unsafe { *at };
    holders(thing).fetch_add(1, AcqRel);
    new.lock().push(New { manager, thing, since: Instant::now(), finished: false });
}
/// Runs what makes a thing and says when it is through.
fn making(new: &Mutex<Vec<New>>, make: impl FnOnce() -> u64) -> u64 {
    MAKING.set(MAKING.get() + 1);
    let thing = make();
    MAKING.set(MAKING.get() - 1);
    if let Some(n) = new.lock().iter_mut().rev().find(|n| n.thing == thing) {
        n.finished = true;
    }
    thing
}
/// The manager is about to take in what is new.
fn take_in(new: &Mutex<Vec<New>>, own: Joins) {
    let ready: Vec<New> = {
        let mut l = new.lock();
        if l.is_empty() {
            return;
        }
        l.extract_if(.., |n| n.finished && (holders(n.thing).load(Acquire) > 1 || n.since.elapsed() > GRACE)).collect()
    };
    for n in ready {
        HELD_BACK.fetch_add(1, Relaxed);
        LEFT.fetch_add((holders(n.thing).load(Relaxed) == 1) as u32, Relaxed);
        own(n.manager, &n.thing);
        if holders(n.thing).fetch_sub(1, AcqRel) == 1 {
            // SAFETY: the engine's own way for the last one that lets go.
            unsafe { std::mem::transmute::<u64, extern "sysv64" fn(u64)>(super::patch::base() + LAST)(n.thing) };
        }
    }
}

extern "sysv64" fn motion_made(a: u64, b: u64, c: u64) -> u64 {
    making(&MOTIONS, || own::motion_made()(a, b, c))
}
/// The lists of a motion, the longest part of its constructor.
extern "sysv64" fn state_made(a: u64) {
    if asked("late") {
        std::thread::sleep(Duration::from_millis(3));
    }
    own::state_made()(a);
}
extern "sysv64" fn motion_joins(manager: u64, at: *const u64) {
    joins(&MOTIONS, own::motion_joins(), manager, at);
}
extern "sysv64" fn motions(a: u64, b: u64) -> u64 {
    take_in(&MOTIONS, own::motion_joins());
    own::motions()(a, b)
}
extern "sysv64" fn scripted_made(a: u64, b: u64, c: u64) -> u64 {
    making(&SCRIPTED, || own::scripted_made()(a, b, c))
}
extern "sysv64" fn scripted_made_other(a: u64, b: u64, c: u64) -> u64 {
    making(&SCRIPTED, || own::scripted_made_other()(a, b, c))
}
extern "sysv64" fn scripted_joins(manager: u64, at: *const u64) {
    joins(&SCRIPTED, own::scripted_joins(), manager, at);
}
extern "sysv64" fn scripted(a: u64, b: u64) -> u64 {
    take_in(&SCRIPTED, own::scripted_joins());
    own::scripted()(a, b)
}

/// How many were held back so far, how many of them nobody had asked for in time, and how many wait now.
pub fn told() -> String {
    format!("{} new things held back until they were finished, {} of them held by nobody in time, {} waiting", HELD_BACK.load(Relaxed), LEFT.load(Relaxed), MOTIONS.lock().len() + SCRIPTED.lock().len())
}
static HELD_BACK: AtomicU32 = AtomicU32::new(0);
static LEFT: AtomicU32 = AtomicU32::new(0);
