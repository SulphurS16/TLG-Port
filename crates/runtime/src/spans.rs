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
    /// `catch`: a frame of so many ticks is wanted; where among the notes the last frames ended; how many were caught, and whether one was just now.
    long: u64,
    ends: Vec<(usize, u64)>,
    caught: u32,
    just: bool,
}
static NOTES: Mutex<Notes> = Mutex::new(Notes { l: Vec::new(), names: Vec::new(), name: String::new(), left: 0, at: None, long: 0, ends: Vec::new(), caught: 0, just: false });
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
/// Notes all the time from now on, and keeps what was done around each frame that takes `ms` or longer, the first sixteen (`<name><n>-spans.txt`, three frames before it and one after); 0: no more.
pub fn catch(name: &str, ms: f64) {
    let mut n = NOTES.lock();
    n.l.clear();
    n.ends.clear();
    (n.name, n.left, n.at) = (name.to_string(), 0, Some((Instant::now(), ticks())));
    (n.long, n.caught, n.just) = ((ms / 1e3 * hz()) as u64, 0, false);
    ON.store(ms > 0.0, Relaxed);
}
/// A picture was on the screen for so long (ms): that is caught as well, whoever held it up.
pub fn stood(ms: f64) {
    if on() {
        let mut n = NOTES.lock();
        n.just |= n.long != 0 && ms / 1e3 * hz() >= n.long as f64;
    }
}
/// The same for a frame that has just ended at `t`.
fn catches(n: &mut Notes, t: u64) {
    let len = n.l.len();
    let before = n.ends.last().map(|e| e.1);
    n.ends.push((len, t));
    if std::mem::take(&mut n.just) {
        n.caught += 1;
        let (name, l, names, at) = (format!("{}{}", n.name, n.caught), n.l.clone(), n.names.clone(), n.at);
        // (Copied, and written by somebody else: the game goes on.)
        std::thread::spawn(move || write_out(&name, &l, &names, at));
        if n.caught >= 16 {
            ON.store(false, Relaxed);
            n.long = 0;
        }
    } else if before.is_some_and(|b| t - b >= n.long) {
        n.just = true;
        return;
    }
    if n.ends.len() > 4 {
        let gone = n.ends[n.ends.len() - 4].0;
        n.l.drain(..gone);
        let k = n.ends.len() - 4;
        n.ends.drain(..k);
        n.ends.iter_mut().for_each(|e| e.0 -= gone);
    }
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
    if n.long != 0 {
        return catches(&mut n, t);
    }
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
    let (l, name, at) = (std::mem::take(&mut n.l), n.name.clone(), n.at);
    write_out(&name, &l, &n.names, at);
}
fn write_out(name: &str, l: &[Note], names: &[String], at: Option<(Instant, u64)>) {
    let first = l.iter().map(|x| x.3).min().unwrap_or(0);
    let us = |t: u64| t.wrapping_sub(first) as i64 as f64 * 1e6 / hz();
    let mut s = String::new();
    for x in l {
        let who = match x.0 {
            CARD => "card",
            BESIDE => "card beside",
            i => names.get(i as usize).map_or("?", |s| s),
        };
        let _ = writeln!(s, "{who}\t{}\t{:x}\t{:.1}\t{:.1}", x.1, x.2, us(x.3), us(x.4));
    }
    let Some(p) = crate::run_dir().map(|d| d.join(format!("{name}-spans.txt"))) else { return };
    let r = std::fs::write(&p, s);
    // (When it began, by the log's clock.)
    let began = at.map_or(0.0, |(i, t)| i.saturating_duration_since(crate::log::start_instant()).as_secs_f64() * 1e3 + first.wrapping_sub(t) as i64 as f64 * 1e3 / hz());
    crate::info!("spans: {} notes from {began:.1} ms on in {} ({r:?})", l.len(), p.display());
}
