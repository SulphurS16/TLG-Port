//! What the engine's frame needs around its drawing: frames handed over, shown and limited, work whose results the processor waits for,
//! and the bookkeeping the engine itself goes on with.

use super::layer::{self, Counts};
use super::patch::{base, rd, wr};
use super::{between, device, frames, look, screen, things, watching};
use crate::pacing::{self, FRAMES};
use gpu::Access;
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicU64, Ordering::*};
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

/// Work whose results the processor wants, to the thread that says when it is done: the engine's word for it, its submission,
/// when it was handed over.
static RESULTS: Mutex<Option<mpsc::Sender<(u64, u64, Instant)>>> = Mutex::new(None);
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
            while let Ok((word, submission, at)) = rx.recv() {
                super::done(submission);
                look::note(|| format!("results of submission {submission} are there"));
                turn(word, DONE);
                TIMES[6].add(at.elapsed());
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn turn(word: u64, to: u64) {
    let _g = WORD.0.lock();
    // SAFETY: the engine's word, which lies on eight bytes of its own.
    unsafe { AtomicU64::from_ptr(word as *mut u64) }.store(to, Release);
    WORD.1.notify_all();
}

/// The engine hands compute work over that it did outside of a frame, with a word that is to say when it is done. It runs beside the
/// drawing. Where the processor reads nothing of it, nobody has to wait: whatever uses it comes after it on the device too.
pub fn submit(context: u64, word: u64) {
    // SAFETY: the context's list, where words for work that only moves things lie themselves.
    let (from, to): (u64, u64) = unsafe { (rd(context + 0x60), rd(context + 0x68)) };
    let asked = !(from..to).contains(&word);
    let at = Instant::now();
    if asked {
        turn(word, UNDER_WAY);
    }
    let tell = move |submission| {
        if let Some(t) = RESULTS.lock().as_ref() {
            let _ = t.send((word, submission, at));
        }
    };
    let told = layer::with_beside(|l| {
        let told = asked && l.read_back;
        if l.rec.counts().2 != 0 {
            let n = l.hand_over(told.then(|| Box::new(tell) as frames::After));
            look::note(|| format!("compute work handed over as {:x}, read back {told}", n));
        }
        told
    });
    if told != Some(true) {
        turn(word, DONE);
    }
}

/// The engine waits for such a word. (The work may not even have been handed over yet, which another thread does.)
pub fn wait(word: u64) {
    let t = Instant::now();
    let mut g = WORD.0.lock();
    // SAFETY: as above.
    while unsafe { AtomicU64::from_ptr(word as *mut u64) }.load(Acquire) != DONE {
        WORD.1.wait(&mut g);
    }
    TIMES[7].add(t.elapsed());
}

/// Where the time of the thread that records goes, and of results: nanoseconds altogether, how often.
pub static TIMES: [Time; 8] = [const { Time(AtomicU64::new(0), AtomicU64::new(0)) }; 8];
pub struct Time(pub AtomicU64, pub AtomicU64);
impl Time {
    pub fn add(&self, t: Duration) {
        self.0.fetch_add(t.as_nanos() as u64, Relaxed);
        self.1.fetch_add(1, Relaxed);
    }
}
pub const TIME_NAMES: [&str; 8] = ["waiting for the game", "compute work before", "the frame", "waiting for the last frame", "waiting for the device", "waiting for the limit", "results there after", "waited for results"];
/// When the thread that records began and ended its last part.
static LAST: Mutex<Option<Instant>> = Mutex::new(None);
/// A part of its frame has ended now.
fn part(i: usize) {
    let now = Instant::now();
    if let Some(t) = LAST.lock().replace(now) {
        TIMES[i].add(now - t);
    }
}
/// The engine begins its frame with compute work.
pub fn begins() {
    part(0);
}

/// How late a frame may be and still keep the limit's even steps (the next one then comes that much sooner).
const LATE: Duration = Duration::from_millis(4);

/// When the pictures of the frame that is finished now are to be shown, by the limit in force: the first one, and the time from one to the next. `apart`: that time without
/// a limit, for so many pictures.
fn due(f: &mut Flow, now: Instant, pictures: u32, apart: Duration) -> (Instant, Duration) {
    let step = pacing::frame_interval();
    let at = f.next.filter(|t| *t > now).unwrap_or(now);
    let next = match f.next {
        Some(t) if now < t + LATE => t + step,
        _ => now + step,
    };
    let even = step / pictures;
    let apart = if apart < even + even / 25 { even } else { apart };
    f.next = Some(if pictures > 1 { next.max(at + apart * pictures) } else { next });
    (at, apart)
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
    part(2);
    look::note(|| format!("present, scene {scene:x}"));
    let hdr = screen::is_hdr(renderer);
    let t0 = Instant::now();
    let mut f = FLOW.lock();
    let dump = look::DUMP.lock().take();
    let beside = layer::with_beside(|l| (l.counts, l.trace.take())).unwrap_or_default();
    // (When its first picture is due; the number of its last recording; what that was made of.)
    let handed: Option<(Instant, u64, (usize, usize, usize, usize), Counts)> = layer::with(|l| {
        super::finishing::give(l);
        let pictures = between::frame_ends(l);
        let many = pictures.as_ref().map_or(1, |p| p.n);
        let (first, apart) = due(&mut f, t0, many, Duration::from_secs_f64(pictures.as_ref().map_or(0.0, |p| p.apart)));
        // What all of them name goes when the last one has run.
        let mut hold = between::hold(l);
        if pictures.is_some() {
            // (What the engine did before its scene.)
            l.hand_over_as(None, |t| hold.iter_mut().for_each(|h| t.lend_memory(h)));
        }
        let (mut n, mut steps) = (0, Default::default());
        let mut counts = l.counts;
        for i in 1..=many {
            if let Some(p) = &pictures {
                p.record(l, i);
            }
            let (last, at) = (i == many, first + apart * (i - 1));
            let shots = picture.map_or(Vec::new(), |r| screen::shots(l, r, hdr));
            // (For the watch over the pictures: how the points of this one moved.)
            let (motion, mut view) = if watching::on() { super::upscaling::motion(l).unzip() } else { (None, None) };
            if let Some(p) = pictures.as_ref().filter(|_| view.is_some()) {
                view = Some(p.view(i));
            }
            let (view, between) = (view.flatten(), (!last).then_some(i as f32 / many as f32));
            if let Some(r) = picture {
                let mut uses = vec![(r, Access::CopyFrom)];
                uses.extend(motion.map(|m| (m, Access::Read)));
                l.rec.other(&uses, |_| {});
            }
            let mut told = None;
            if last {
                let taken = dump.as_ref().map(|(name, ..)| (look::take(l), name.clone()));
                counts = l.counts.and(&beside.0);
                let mut lines = l.next_trace();
                if let (Some(l), Some(b)) = (&mut lines, &beside.1) {
                    l.extend(b.iter().map(|x| format!("{x} [beside]")));
                }
                told = Some((taken, lines, l.frame));
                l.frame += 1;
                super::upscaling::next_frame(l, hdr);
            }
            steps = l.rec.counts();
            let hold = if last { hold.take() } else { None };
            let after = move |submission| {
                screen::write(shots, submission);
                if let Some((taken, lines, frame)) = told {
                    if let Some(lines) = lines {
                        look::trace(lines, frame, taken.as_ref().map(|t| t.1.as_str()));
                    }
                    if let Some((shots, name)) = taken {
                        device().gpu.wait(submission);
                        look::write(shots, &name);
                    }
                }
                if let Some(p) = picture {
                    watching::shown(p, motion, between, view);
                }
                shown(picture, hdr, at, t0);
            };
            n = l.hand_over_as(Some(Box::new(after)), |t| hold.into_iter().for_each(|h| t.give_memory(h)));
        }
        if let Some(p) = pictures {
            p.done(l);
        }
        between::frame_begins(l);
        (first, n, steps, counts)
    });
    if layer::with(|l| l.trace.is_some()).unwrap_or(false) {
        layer::with_beside(|l| l.trace = Some(Vec::new()));
    }
    layer::look_at_met();
    device().end_frame();
    let Some((at, n, steps, counts)) = handed else { return };
    // Two frames are under way at most: one being made into commands and shown, one on the device.
    let [before, last] = f.frames;
    f.frames = [last, n];
    drop(f);
    frames::through(last);
    part(3);
    if before != 0 {
        frames::finished(before);
    }
    part(4);
    screen::until(at);
    part(5);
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
fn shown(picture: Option<&'static frame::Resource>, hdr: bool, at: Instant, recorded: Instant) {
    let ready = Instant::now();
    screen::until(at);
    let t = Instant::now();
    let seen = picture.is_some_and(|p| screen::show(p, hdr));
    let n = FRAMES.fetch_add(1, AcqRel) + 1;
    crate::title_patches::camlog_tick(n);
    if !seen && crate::window::get().is_some() {
        pacing::not_displayed();
    }
    pacing::presented(n, pacing::Way { recorded, made: ready - recorded, held: t - ready, shown: t.elapsed() });
}
