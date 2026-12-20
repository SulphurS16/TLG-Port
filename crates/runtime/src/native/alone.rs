//! What the engine's frame needs around its drawing when nothing of the PS4's library runs: frames handed over, shown and limited,
//! work whose results the processor waits for, and the bookkeeping the engine itself goes on with.

use super::layer::{self, Counts};
use super::patch::{base, rd, wr};
use super::{device, frames, look, screen, things};
use crate::gpu::{FLIPS_QUEUED, FRAMES};
use crate::hle::libs::videoout;
use gpu::Access;
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::Ordering::*;
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Words the engine waits on: its work is under way, or done.
const UNDER_WAY: u64 = 0x11;
const DONE: u64 = 0x10;

struct Flow {
    /// The recordings of the last two frames.
    frames: [u64; 2],
    /// When the next frame may be shown at the earliest.
    next: Option<Instant>,
}
static FLOW: Mutex<Flow> = Mutex::new(Flow { frames: [0; 2], next: None });

/// Work whose results the processor wants, to the thread that says when it is done: the engine's word for it, its submission.
static RESULTS: Mutex<Option<mpsc::Sender<(u64, u64)>>> = Mutex::new(None);
/// Told whenever such a word turns to `DONE`.
static WORD: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Starts that thread. The engine's jobs look at the words themselves, so they have to turn as soon as the device is through.
pub fn start() -> Result<(), String> {
    let (tx, rx) = mpsc::channel();
    *RESULTS.lock() = Some(tx);
    std::thread::Builder::new()
        .name("native results".into())
        .spawn(move || {
            crate::log::set_thread_name("native results");
            crate::thread::raise_priority();
            while let Ok((word, submission)) = rx.recv() {
                device().gpu.wait(submission);
                turn(word, DONE);
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn turn(word: u64, to: u64) {
    let _g = WORD.0.lock();
    // SAFETY: the engine's word, which lies on eight bytes of its own.
    unsafe { std::sync::atomic::AtomicU64::from_ptr(word as *mut u64) }.store(to, Release);
    WORD.1.notify_all();
}

/// The engine hands compute work over, with a word that is to say when it is done. Work whose results the processor reads goes to
/// the device at once. Everything else needs no waiting: whatever uses it comes after it in the same recording, or a later one.
pub fn submit(context: u64, word: u64) {
    // SAFETY: the context's list, where words for work that only moves things lie themselves.
    let (from, to): (u64, u64) = unsafe { (rd(context + 0x60), rd(context + 0x68)) };
    if (from..to).contains(&word) {
        return turn(word, DONE);
    }
    let tell = move |submission| {
        if let Some(t) = RESULTS.lock().as_ref() {
            let _ = t.send((word, submission));
        }
    };
    turn(word, UNDER_WAY);
    if !layer::with(|l| l.read_back && l.hand_over(Some(Box::new(tell))) != 0).unwrap_or(false) {
        turn(word, DONE);
    }
}

/// The engine waits for such a word. (The work may not even have been handed over yet, which another thread does.)
pub fn wait(word: u64) {
    let t = Instant::now();
    let mut g = WORD.0.lock();
    // SAFETY: as above.
    while unsafe { std::sync::atomic::AtomicU64::from_ptr(word as *mut u64) }.load(Acquire) != DONE {
        WORD.1.wait(&mut g);
    }
    WAITED[0].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
}

/// Nanoseconds waited: for results (whoever takes them back), for the frame before and for the limit (the thread that records).
pub static WAITED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// How late a frame may be and still keep the limit's even steps (the next one then comes that much sooner).
const LATE: Duration = Duration::from_millis(4);

/// When the frame that is finished now is to be shown, by the limit in force.
fn due(f: &mut Flow, now: Instant) -> Instant {
    let step = videoout::frame_interval();
    let at = f.next.filter(|t| *t > now).unwrap_or(now);
    f.next = step.map(|s| match f.next {
        Some(t) if now < t + LATE => t + s,
        _ => now + s,
    });
    at
}

/// The engine's frame is recorded (on its render thread).
pub fn present(renderer: u64, scene: u64) {
    // SAFETY: the renderer keeps its swap chain there, which counts what it shows.
    let chain: u64 = unsafe { rd(renderer + 0x2D0) };
    unsafe { wr(chain + 0x534, rd::<u32>(chain + 0x534).wrapping_add(1)) };
    let picture = things::back_buffer(chain).and_then(|o| match &things::of(o).what {
        things::What::Resource(h) => h.get(),
        _ => None,
    });
    let t0 = Instant::now();
    let mut f = FLOW.lock();
    let at = due(&mut f, t0);
    let dump = look::DUMP.lock().take();
    let handed: Option<(u64, (usize, usize, usize, usize), Counts)> = layer::with(|l| {
        let shots = picture.map_or(Vec::new(), |r| screen::shots(l, r));
        let taken = dump.map(|(name, ..)| (look::take(l), name));
        if let Some(r) = picture {
            l.rec.other(&[(r, Access::CopyFrom)], |_| {});
        }
        let (counts, lines, frame) = (l.counts, l.next_trace(), l.frame);
        l.frame += 1;
        let steps = l.rec.counts();
        let n = l.hand_over(Some(Box::new(move |submission| {
            screen::write(shots, submission);
            if let Some(lines) = lines {
                look::trace(lines, frame, taken.as_ref().map(|t| t.1.as_str()));
            }
            if let Some((shots, name)) = taken {
                device().gpu.wait(submission);
                look::write(shots, &name, 0);
            }
            shown(picture, at, t0);
        })));
        (n, steps, counts)
    });
    FLIPS_QUEUED.fetch_add(1, Relaxed);
    device().end_frame();
    let Some((n, steps, counts)) = handed else { return };
    // Two frames are under way at most: one being made into commands and shown, one on the device.
    let [before, last] = f.frames;
    f.frames = [last, n];
    drop(f);
    let t1 = Instant::now();
    frames::through(last);
    if before != 0 {
        frames::finished(before);
    }
    let t2 = Instant::now();
    screen::until(at);
    WAITED[1].fetch_add((t2 - t1).as_nanos() as u64, Relaxed);
    WAITED[2].fetch_add(t2.elapsed().as_nanos() as u64, Relaxed);
    look::report(counts, steps);

    // What the engine's own function goes on with: the next frame's context, objects that go, its memory for a frame.
    // SAFETY: the engine's functions and fields, as its own does it.
    unsafe {
        std::mem::transmute::<u64, extern "sysv64" fn(u64)>(base() + BEGIN_FRAME)(chain);
        wr(scene + 0x31EF8, 3u32);
        wr(base() + 0x589_EED4, 0u8);
        let left = rd::<u32>(renderer + 0x3D8).saturating_sub(1);
        wr(renderer + 0x3D8, left);
        wr(renderer + 0x284, (left != 0) as u32);
    }
}
const BEGIN_FRAME: u64 = 0x1495480;

/// The frame has been handed to the device: it is shown when its time comes. (On the thread for frames.)
fn shown(picture: Option<&'static frame::Resource>, at: Instant, recorded: Instant) {
    let ready = Instant::now();
    screen::until(at);
    let t = Instant::now();
    let seen = picture.is_some_and(screen::show);
    let n = FRAMES.fetch_add(1, AcqRel) + 1;
    crate::title_patches::camlog_tick(n);
    if !seen && crate::gpu::vk::window::get().is_some() {
        crate::pacing::not_displayed();
    }
    let timing = crate::pacing::FlipTiming { submitted: recorded, queue: Duration::ZERO, process: ready - recorded };
    crate::pacing::presented(n, Duration::ZERO, t.elapsed(), None, crate::title_patches::guest_frame_ms(), Some(timing), t - ready);
}
