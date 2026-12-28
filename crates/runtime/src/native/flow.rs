//! What the engine's frame needs around its drawing: frames handed over, shown and limited, work whose results the processor waits for,
//! and the bookkeeping the engine itself goes on with.

use super::layer::{self, Counts};
use super::patch::{base, rd, wr};
use super::room::{Room, Work};
use super::{between, device, eyes, frames, latency, look, screen, showing, things, watching};
use crate::{pacing, spans};
use gpu::Access;
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Words the engine waits on: its work is under way, or done.
const UNDER_WAY: u64 = 0x11;
const DONE: u64 = 0x10;

#[derive(Default)]
struct Flow {
    /// The last recordings of the last two frames.
    frames: [u64; 2],
    /// When the engine may go on with its next frame at the earliest.
    next: Option<Instant>,
    /// When the next frame's first picture is to be shown, where frames have several, and the time from frame to frame, smoothed.
    show: Option<Instant>,
    each: Duration,
    /// When the last frame was done, and how long the engine was held back after it.
    done: Option<Instant>,
    held: Duration,
    /// How many pictures the frame under way gets, and the least time from it to the next.
    room: Option<Room>,
    pictures: u32,
    step: Duration,
    /// How a whole frame's work divides into what the engine does once and a picture, on the card and in the making of commands: as it was last.
    shares: [(f64, f64); 2],
}
static FLOW: Mutex<Option<Flow>> = Mutex::new(None);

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
                {
                    let _s = spans::span("waits for results", 0);
                    super::done(submission);
                }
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
    let _s = spans::span("waits for results", 0);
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
        if spans::on() {
            spans::note_at(TIME_NAMES[i], 0, t, now);
        }
    }
}
/// The engine begins its frame with compute work.
pub fn begins() {
    part(0);
    frame::TIME_ALL.store(spans::on(), Relaxed);
    // (A frame that was held back at its beginning kept this thread waiting: that isn't time the engine needs.)
    let held = latency::taken();
    if !held.is_zero() {
        if let Some(f) = FLOW.lock().as_mut() {
            f.held += held;
        }
    }
    *BEGAN.lock() = Some(Instant::now());
}
static BEGAN: Mutex<Option<Instant>> = Mutex::new(None);
/// It is through with that. From here on it goes by the scene alone, and the game may begin with its next frame: the engine says so in the scene right after this (0xc54bbd), and whoever waits
/// for it is told at once.
pub fn began(scene: u64) {
    part(1);
    // SAFETY: the engine's scene; its own code writes the same number next.
    unsafe { std::sync::atomic::AtomicU32::from_ptr((scene + 0x31EF8) as *mut u32) }.store(2, Release);
    crate::title_patches::kicked();
}

/// How late a frame may be and still keep the limit's even steps (the next one then comes that much sooner).
const LATE: Duration = Duration::from_millis(4);

/// The time from frame to frame, smoothed, once another came `gap` after the one before. Single long ones hardly count: until 2026-12-28 three of 50 ms had the forty behind them shown as slowly, a third of
/// a second behind the engine, which had long caught up.
fn usual(each: Duration, gap: Duration) -> Duration {
    const MOST: Duration = Duration::from_millis(50);
    match each {
        Duration::ZERO => gap.min(MOST),
        _ => (each * 11 + gap.min(each * 3 / 2).min(MOST)) / 12,
    }
}
/// When a frame's first picture is to be shown: in even steps from frame to frame (`planned`: an `each` after the one before), as far behind the engine as they need (`soonest`). At once later where that is too
/// little, only bit by bit sooner where it is more, and never further behind than one frame.
fn moment(planned: Option<Instant>, soonest: Instant, each: Duration) -> Instant {
    match planned {
        Some(t) if t > soonest => (t - (t - soonest).min(each / 14)).min(soonest + each),
        _ => soonest,
    }
}

impl Flow {
    /// The frame that is done now, at `now`, with so many pictures: when the engine may go on, when the first one is to be shown, and the time from one to the next.
    fn moments(&mut self, now: Instant, pictures: u32) -> (Instant, Instant, Duration) {
        let step = if pictures > 1 { self.step } else { pacing::frame_interval() };
        let gate = self.next.filter(|t| *t > now).unwrap_or(now);
        self.next = Some(match self.next {
            Some(t) if now < t + LATE => t + step,
            _ => now + step,
        });
        let gap = self.done.replace(now).map_or(Duration::ZERO, |t| now - t);
        self.each = usual(self.each, gap);
        // (One by itself without a limit is shown as soon as it is done.)
        if pictures == 1 && pacing::limit().is_none() {
            self.show = None;
            return (gate, now, Duration::ZERO);
        }
        let each = if self.each < step + step / 25 { step.max(self.each) } else { self.each };
        let first = moment(self.show, now + showing::lead(), each);
        self.show = Some(first + each);
        (gate, first, each / pictures)
    }

    /// How many pictures the next frame gets, by what there is room for.
    fn plan(&mut self) {
        let wanted = between::wanted();
        let limit = pacing::limit();
        (self.pictures, self.step) = match wanted {
            0 => (1, Duration::ZERO),
            between::AUTO => {
                let mean = showing::mean;
                let or = |v: f64, guess: f64| if v > 0.0 { v } else { guess };
                // Whole frames are measured only while there are no pictures between, the engine's part and a picture only while there are: whichever isn't measured now is worked out from
                // the other, by how the work was divided last. (What was measured in another place used to count for good: once a picture was thought to cost too much, there never came
                // another one that could have shown otherwise.)
                let [card, made] = [0, 1].map(|what| {
                    if self.shares[what].0 == 0.0 {
                        self.shares[what] = [(0.35, 0.75), (0.6, 0.6)][what];
                    }
                    if self.pictures > 1 {
                        let (once, each) = (mean(ENGINES, what), mean(PICTURE, what));
                        let whole = once + each;
                        if whole > 0.0 && once > 0.0 && each > 0.0 {
                            self.shares[what] = (once / whole, each / whole);
                            showing::set_mean(WHOLE, what, whole);
                            return (once, each);
                        }
                    }
                    let whole = or(mean(WHOLE, what), [4.0, 2.0][what]);
                    let (once, each) = (whole * self.shares[what].0, whole * self.shares[what].1);
                    showing::set_mean(ENGINES, what, once);
                    showing::set_mean(PICTURE, what, each);
                    (once, each)
                });
                let card = Work { once: card.0, each: card.1 };
                let made = Work { once: made.0 + made.1, each: or(RUNNING.load(Relaxed) as f64 / 1e6, 0.2) };
                let recorded = Work { once: RECORDING.load(Relaxed) as f64 / 1e6 + or(between::recording(), 1.2), each: 0.0 };
                let (gap, held) = (GAP.load(Relaxed) as f64 / 1e6, self.held.as_secs_f64() * 1e3);
                self.room.get_or_insert_default().frame(Instant::now(), gap, held, &[card, made, recorded], limit, between::allowed(limit) + 1)
            }
            n => {
                let n = n.min(between::allowed(limit)) + 1;
                (n, limit.map_or(Duration::ZERO, |l| Duration::from_secs_f64(n as f64 / l)))
            }
        };
        between::next(self.pictures - 1);
    }
}
/// Kinds of recordings: a whole frame, what the engine does before its scene, a picture.
const WHOLE: u8 = 0;
const ENGINES: u8 = 1;
const PICTURE: u8 = 2;
/// Nanoseconds from the last frame's end to this one's, and the recording of the engine's own frame takes, smoothed.
static GAP: AtomicU64 = AtomicU64::new(0);
static RECORDING: AtomicU64 = AtomicU64::new(0);

/// A frame's picture, and what it takes to show it.
#[derive(Clone, Copy)]
struct Shown {
    picture: Option<&'static frame::Resource>,
    motion: Option<&'static frame::Resource>,
    hdr: bool,
    /// When the engine was done with the frame, and its number (`latency`).
    recorded: Instant,
    frame: u64,
}

impl Shown {
    /// At this place of the recording it lies ready to be copied, and the game's picture of its motion to be read.
    fn lies_ready(&self, l: &mut layer::Layer) {
        let uses: Vec<_> = self.picture.map(|r| (r, Access::CopyFrom)).into_iter().chain(self.motion.map(|m| (m, Access::Read))).collect();
        l.rec.other(&uses, |_| {});
    }
    /// It has been handed to the device: on its way to the window. (On the thread for frames.) `between`: how far on from the last frame it is, if it isn't the engine's own.
    fn send(&self, submission: u64, at: Option<(Instant, Duration)>, between: Option<Option<f32>>, view: Option<super::view::View>, of: u32) {
        if let Some(p) = self.picture {
            watching::shown(p, self.motion, between.flatten(), view);
        }
        // (As many images of the window as pictures between need, for as long as there may be some: to make them again takes a tenth of a second.)
        let ready = self.picture.and_then(|p| screen::put(p, self.hdr, if between::wanted() != 0 { 2 } else { 0 }));
        showing::coming(showing::Coming { ready, submission, at, frame: self.frame, last: !matches!(between, Some(Some(_))), recorded: self.recorded, handed: Instant::now(), part: (between.flatten().unwrap_or(1.0), of), view, had: super::turn::had() });
    }
}

/// Runs a frame's recording for each of its pictures. (On the thread for frames.)
fn run(m: &mut frame::Made, told: between::Many, shown: Shown, first: Instant, apart: Duration) -> Result<u64, String> {
    let (mut before, mut last) = (0, 0);
    for i in 1..=told.n {
        // (One is on the card, one waits for it: more would only be told their camera too early.)
        if before != 0 {
            let _s = spans::span("waits for the card", 0);
            super::done(before);
        }
        let t = Instant::now();
        let mut wrong = None;
        let behind = apart * (i - 1);
        let n = device().run_made(m, |c| wrong = told.tell(i, latency::on_screen(first + behind), apart, c).err())?;
        if let Some(e) = wrong {
            super::log(1, &format!("picture {i} between two frames: {e}"));
        }
        if let Some(p) = shown.picture {
            screen::shots_of(p, shown.hdr);
        }
        // (Without what the window takes to give an image: that is no work.)
        let took = t.elapsed().as_nanos() as u64;
        shown.send(n, Some((first + behind, behind)), Some((i < told.n).then_some(i as f32 / told.n as f32)), told.view(), told.n);
        let old = RUNNING.load(Relaxed);
        RUNNING.store((old * 31 + took.min(old * 4 + 300_000)) / 32, Relaxed);
        (before, last) = (last, n);
    }
    *super::upscaling::PICTURE.lock() = None;
    Ok(last)
}
/// Nanoseconds it takes to hand a picture over, smoothed.
static RUNNING: AtomicU64 = AtomicU64::new(0);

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
    if let Some(t) = BEGAN.lock().take() {
        let old = RECORDING.load(Relaxed);
        RECORDING.store((old * 15 + t.elapsed().as_nanos() as u64) / 16, Relaxed);
    }
    look::note(|| format!("present, scene {scene:x}"));
    latency::submitting(true);
    let hdr = screen::is_hdr(renderer);
    let t0 = Instant::now();
    let mut flow = FLOW.lock();
    let f = flow.get_or_insert_default();
    if let Some(d) = f.done {
        GAP.store((t0 - d).as_nanos() as u64, Relaxed);
    }
    let dump = look::DUMP.lock().take();
    let beside = layer::with_beside(|l| (l.counts, l.trace.take())).unwrap_or_default();
    // (When the engine may go on; the number of the frame's last recording; what that was made of.)
    let handed: Option<(Instant, u64, (usize, usize, usize, usize), Counts)> = layer::with(|l| {
        super::finishing::give(l);
        let mut pictures = between::frame_ends(l);
        if pictures.is_none() {
            super::rays::over(l, None);
        }
        // (For the watch over the pictures: how the points of this one moved.)
        let (motion, view) = if watching::on() || eyes::on() { super::upscaling::motion(l).unzip() } else { (None, None) };
        let shown = Shown { picture, motion, hdr, recorded: t0, frame: latency::recorded() };
        let late = if pictures.is_none() { between::late(l) } else { None };
        if super::turn::LOG.load(Relaxed) && pictures.is_none() {
            crate::info!("turn: a frame of one picture, to be turned late {}", late.is_some());
        }
        // What all recordings of the frame name goes when the last one has run.
        let mut hold = between::hold(l);
        let mut many = 1;
        let mut told = None;
        if let Some(p) = &mut pictures {
            // What the engine did before its scene goes first, and leaves the picture as each one finds it (`Recorder::close`).
            shown.lies_ready(l);
            l.hand_over_as(None, |t| {
                t.kind = ENGINES;
                hold.iter_mut().for_each(|h| t.lend_memory(h));
            });
            match p.record(l) {
                Ok(t) => {
                    many = p.n;
                    told = Some(t);
                }
                Err(e) => {
                    l.say(format!("no pictures between: {e}"));
                    p.record_whole(l);
                    super::rays::over(l, None);
                }
            }
        }
        let (gate, first, apart) = f.moments(t0, many);
        if let Some(told) = told {
            shown.lies_ready(l);
            l.hand_over_often(Box::new(move |m| run(m, told, shown, first, apart)), |t| t.kind = PICTURE);
        }
        if let Some(p) = pictures {
            p.done(l);
        }
        let shots = if many == 1 { picture.map_or(Vec::new(), |r| screen::shots(l, r, hdr)) } else { Vec::new() };
        if many == 1 {
            shown.lies_ready(l);
        }
        let taken = dump.map(|(name, ..)| (look::take(l), name));
        let (counts, mut lines, frame) = (l.counts.and(&beside.0), l.next_trace(), l.frame);
        if let (Some(l), Some(b)) = (&mut lines, beside.1) {
            l.extend(b.into_iter().map(|x| format!("{x} [beside]")));
        }
        l.frame += 1;
        super::upscaling::next_frame(l, hdr);
        let steps = l.rec.counts();
        let turned = late.is_some() && many == 1;
        let after = move |submission| {
            let view = if turned { between::Late::view() } else { view.flatten() };
            screen::write(shots, submission);
            if let Some(lines) = lines {
                look::trace(lines, frame, taken.as_ref().map(|t| t.1.as_str()));
            }
            if let Some((shots, name)) = taken {
                device().gpu.wait(submission);
                look::write(shots, &name);
            }
            if many == 1 {
                // (Without a limit it is shown as soon as it is done.)
                shown.send(submission, (first > t0).then_some((first, Duration::ZERO)), None, view, 1);
            }
        };
        let n = l.hand_over_as(Some(Box::new(after)), |t| {
            hold.into_iter().for_each(|h| t.give_memory(h));
            // (The newest movement of the mouse, right before the frame goes to the card.)
            if let Some(late) = late.filter(|_| many == 1) {
                let step = Duration::from_secs_f64((crate::shares::length() as f64 / 30.0).clamp(0.0, 0.2));
                t.last = Some(Box::new(move || late.tell(latency::on_screen(first.max(Instant::now())), step)));
            }
        });
        f.plan();
        between::frame_begins(l);
        super::rays::frame_begins(l);
        (gate, n, steps, counts)
    });
    if layer::with(|l| l.trace.is_some()).unwrap_or(false) {
        layer::with_beside(|l| l.trace = Some(Vec::new()));
    }
    layer::look_at_met();
    device().end_frame();
    latency::submitting(false);
    let Some((at, n, steps, counts)) = handed else { return };
    // Two frames are under way at most: one being made into commands and shown, one on the device.
    let [before, last] = f.frames;
    f.frames = [last, n];
    drop(flow);
    let waits = Instant::now();
    frames::through(last);
    part(3);
    if before != 0 {
        frames::finished(before);
    }
    part(4);
    screen::until(at);
    part(5);
    latency::free();
    spans::frame_over();
    if let Some(f) = FLOW.lock().as_mut() {
        f.held = waits.elapsed();
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames that are done `gaps` milliseconds after each other, one picture each: how far behind the engine each is shown (ms), and how long after the one before.
    fn shown(gaps: &[f64], step: f64) -> Vec<(f64, f64)> {
        let ms = |x: f64| Duration::from_secs_f64(x / 1e3);
        let mut now = Instant::now();
        let (mut each, mut planned, mut last, mut l) = (Duration::ZERO, None, now, vec![]);
        for g in gaps {
            now += ms(*g);
            each = usual(each, ms(*g));
            let e = if each < ms(step) + ms(step) / 25 { ms(step).max(each) } else { each };
            let first = moment(planned, now + ms(3.0), e);
            planned = Some(first + e);
            l.push(((first - now).as_secs_f64() * 1e3, first.saturating_duration_since(last).as_secs_f64() * 1e3));
            last = first;
        }
        l
    }

    #[test]
    fn a_few_long_frames_hold_none_up_behind_them() {
        let mut gaps = vec![6.06; 100];
        gaps.extend([49.0, 49.0, 49.0]);
        gaps.extend([5.0; 60]);
        let l = shown(&gaps, 6.06);
        // Before: in even steps. Behind them: no more than one frame in line, and no longer apart than it takes.
        assert!(l[20..100].iter().all(|x| (x.1 - 6.06).abs() < 0.5), "{:?}", &l[20..30]);
        assert!(l[104..].iter().all(|x| x.0 < 16.0 && x.1 < 9.5), "{:?}", &l[100..130]);
        // The same where the engine is slower for good: its pictures come as slowly after a while, evenly.
        let mut gaps = vec![6.06; 100];
        gaps.extend([12.0; 100]);
        assert!(shown(&gaps, 6.06)[160..].iter().all(|x| (x.1 - 12.0).abs() < 1.0));
    }

    #[test]
    fn uneven_frames_are_shown_evenly() {
        let gaps: Vec<f64> = (0..400).map(|i| [6.0, 8.0, 5.0, 9.0][i % 4]).collect();
        let l = shown(&gaps, 6.06);
        assert!(l[100..].iter().all(|x| (x.1 - 7.0).abs() < 1.0), "{:?}", &l[100..120]);
    }
}

/// In words: what a frame needs, and how many pictures it gets for that.
pub fn status() -> String {
    let g = FLOW.lock();
    let Some(f) = g.as_ref() else { return String::new() };
    let m = showing::mean;
    format!(
        "{} pictures a frame, {:.2} ms apart at least, frames {:.2} ms; the engine by itself {:.2}; the card {:.2} once and {:.2} each, commands {:.2} and {:.2} once and {:.3} each, recorded in {:.2} and {:.2}",
        f.pictures,
        f.step.as_secs_f64() * 1e3,
        f.each.as_secs_f64() * 1e3,
        f.room.as_ref().map_or(0.0, |r| r.own()),
        m(ENGINES, 0),
        m(PICTURE, 0),
        m(ENGINES, 1),
        m(PICTURE, 1),
        RUNNING.load(Relaxed) as f64 / 1e6,
        RECORDING.load(Relaxed) as f64 / 1e6,
        between::recording()
    )
}
