//! For development: who did what when, over a few frames, to be looked at as a picture (`spans <name> [<frames>]` on the control channel, `tools/native/spans.py`). While it is off a
//! note costs one look at a flag. (After another port, `crates/sys/src/spans.rs`.)
//!
//! Told are the game's calls of the system that took longer than a moment (its waits, with where in the game they are), its jobs by their function, the parts of the recording thread's
//! frame, what the port's own threads do, and the card's work.

use parking_lot::Mutex;
use std::cell::Cell;
use std::fmt::Write;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::time::Instant;

static ON: AtomicBool = AtomicBool::new(false);
/// A thread's number, what it did, a number that says more, from when to when.
type Note = (u32, &'static str, u64, u64, u64);
#[derive(Default)]
struct Notes {
    l: Vec<Note>,
    names: Vec<String>,
    /// The file's name, how many frames still, the processor's clock beside the system's when it began.
    name: String,
    left: u32,
    at: Option<(Instant, u64)>,
}
static NOTES: Mutex<Notes> = Mutex::new(Notes { l: Vec::new(), names: Vec::new(), name: String::new(), left: 0, at: None });
/// So many at most.
const MOST: usize = 1 << 21;
/// Who has no thread here.
const CARD: u32 = u32::MAX;
const BESIDE: u32 = u32::MAX - 1;

#[inline]
pub fn on() -> bool {
    ON.load(Relaxed)
}
#[inline]
pub fn ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: every x86-64 processor has it.
    unsafe {
        core::arch::x86_64::_rdtsc()
    }
    #[cfg(not(target_arch = "x86_64"))]
    0
}
fn hz() -> f64 {
    crate::hle::kernel::time::tsc_hz_or(1_000_000_000) as f64
}

fn me(n: &mut Notes) -> u32 {
    thread_local!(static ME: Cell<u32> = const { Cell::new(u32::MAX) });
    ME.with(|m| {
        if m.get() == u32::MAX {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            m.set(NEXT.fetch_add(1, Relaxed));
            n.names.resize_with((m.get() as usize + 1).max(n.names.len()), String::new);
            n.names[m.get() as usize] = crate::log::thread_name();
        }
        m.get()
    })
}
/// The calling thread did this.
pub fn note(what: &'static str, which: u64, from: u64, to: u64) {
    let mut n = NOTES.lock();
    let who = me(&mut n);
    if n.l.len() < MOST {
        n.l.push((who, what, which, from, to));
    }
}
/// The same with the system's clock.
pub fn note_at(what: &'static str, which: u64, from: Instant, to: Instant) {
    let mut n = NOTES.lock();
    let who = me(&mut n);
    push(&mut n, who, what, which, from, to);
}
/// The card did it, on its first queue or the one beside it.
pub fn card(beside: bool, what: &'static str, which: u64, from: Instant, to: Instant) {
    push(&mut NOTES.lock(), if beside { BESIDE } else { CARD }, what, which, from, to);
}
fn push(n: &mut Notes, who: u32, what: &'static str, which: u64, from: Instant, to: Instant) {
    let Some((i, t)) = n.at else { return };
    let of = |x: Instant| {
        let d = if x >= i { (x - i).as_secs_f64() } else { -(i - x).as_secs_f64() };
        (t as i64 + (d * hz()) as i64) as u64
    };
    let (from, to) = (of(from), of(to));
    if n.l.len() < MOST {
        n.l.push((who, what, which, from, to));
    }
}
/// Until it goes out of use.
pub struct Span(&'static str, u64, u64);
impl Drop for Span {
    fn drop(&mut self) {
        note(self.0, self.1, self.2, ticks());
    }
}
/// The calling thread does this from now until the answer goes.
#[inline]
pub fn span(what: &'static str, which: u64) -> Option<Span> {
    on().then(|| Span(what, which, ticks()))
}

/// Notes the next `frames` frames.
pub fn begin(name: &str, frames: u32) {
    let mut n = NOTES.lock();
    n.l.clear();
    (n.name, n.left, n.at) = (name.to_string(), frames + 1, Some((Instant::now(), ticks())));
    ON.store(true, Relaxed);
}
/// The recording thread is done with a frame.
pub fn frame_over() {
    if !on() {
        return;
    }
    let mut n = NOTES.lock();
    let who = me(&mut n);
    let t = ticks();
    n.l.push((who, "the frame's end", 0, t, t));
    n.left = n.left.saturating_sub(1);
    // (The card tells its times a few frames late.)
    if n.left == 0 {
        ON.store(false, Relaxed);
        std::thread::spawn(|| {
            std::thread::sleep(std::time::Duration::from_millis(100));
            write();
        });
    }
}
fn write() {
    let mut n = NOTES.lock();
    let first = n.l.iter().map(|x| x.3).min().unwrap_or(0);
    let us = |t: u64| t.wrapping_sub(first) as i64 as f64 * 1e6 / hz();
    let mut s = String::new();
    for x in &n.l {
        let who = match x.0 {
            CARD => "card",
            BESIDE => "card beside",
            i => n.names.get(i as usize).map_or("?", |s| s),
        };
        let _ = writeln!(s, "{who}\t{}\t{:x}\t{:.1}\t{:.1}", x.1, x.2, us(x.3), us(x.4));
    }
    let Some(p) = crate::run_dir().map(|d| d.join(format!("{}-spans.txt", n.name))) else { return };
    let r = std::fs::write(&p, s);
    crate::info!("spans: {} notes in {} ({r:?})", n.l.len(), p.display());
    n.l = Vec::new();
}
