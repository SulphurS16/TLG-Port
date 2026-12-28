//! Finished pictures on their way to the display: a thread of its own shows each at its moment, so that the next one is made meanwhile.
//!
//! Pictures between two frames (`between`) all come at once, when the engine is done with the frame, and have moments an even step apart. The first one's is as far behind the engine
//! as the slowest of them needs to be done (`lead`), measured here.

use super::view::View;
use super::{device, eyes, latency, screen};
use crate::pacing::{self, FRAMES};
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

/// A picture that has been handed to the device.
pub struct Coming {
    /// Its copy in one of the window's images. None: there is no window, or it takes none now.
    pub ready: Option<screen::Ready>,
    /// The submission that makes it.
    pub submission: u64,
    /// When it is to be shown, and by how much that is behind the first picture of its frame. None: at once.
    pub at: Option<(Instant, Duration)>,
    /// The engine's frame it is of (`latency`), and whether it is that one's own, not one between it and the one before.
    pub frame: u64,
    pub last: bool,
    /// How far on from the frame before it is, of how many pictures, and its camera (for tests).
    pub part: (f32, u32),
    pub view: Option<View>,
    pub had: Option<(Instant, [f64; 2])>,
    /// When the engine was done with its frame, and when it was handed over.
    pub recorded: Instant,
    pub handed: Instant,
}

static QUEUE: (Mutex<VecDeque<Coming>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());

/// Nanoseconds from the engine's end of a frame until its pictures are done, less what their moments are apart: what nearly all of the last ones needed.
static LEAD: AtomicU64 = AtomicU64::new(0);
/// A little more, for a thread that is woken late.
const SPARE: Duration = Duration::from_micros(300);

/// How far behind the engine's end of a frame its first picture is to be shown.
pub fn lead() -> Duration {
    Duration::from_nanos(LEAD.load(Relaxed)) + SPARE
}
/// What the last pictures needed (ns). All of them but two are to be there in time: a single one that took long is late once, and has none behind it wait as long.
struct Needed([u64; 48], usize);
impl Needed {
    fn push(&mut self, ns: u64) -> u64 {
        self.0[self.1 % 48] = ns;
        self.1 += 1;
        let mut l = self.0;
        l.sort_unstable();
        l[45]
    }
}
static NEEDED: Mutex<Needed> = Mutex::new(Needed([0; 48], 0));

/// Pictures between shown at their moment, and those that were done later than that; nanoseconds they were late altogether.
pub static LATE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub fn start() -> Result<(), String> {
    std::thread::Builder::new()
        .name("native show".into())
        .spawn(|| {
            crate::log::set_thread_name("native show");
            crate::thread::raise_priority();
            loop {
                let c = {
                    let mut q = QUEUE.0.lock();
                    loop {
                        match q.pop_front() {
                            Some(c) => break c,
                            None => QUEUE.1.wait(&mut q),
                        }
                    }
                };
                show(c);
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

pub fn coming(c: Coming) {
    QUEUE.0.lock().push_back(c);
    QUEUE.1.notify_all();
}

fn show(c: Coming) {
    if let Some((at, behind)) = c.at {
        // (Shown before it is done, it would come whenever it is. Of one that is done already nobody knows since when: that only says that there is time to spare.)
        let already = device().gpu.over(c.submission);
        {
            let _s = crate::spans::span("waits for the card", 0);
            super::done(c.submission);
        }
        let now = Instant::now();
        let took = if already { 0 } else { now.saturating_duration_since(c.recorded).saturating_sub(behind).min(Duration::from_millis(60)).as_nanos() as u64 };
        // (Later at once, sooner bit by bit.)
        let (old, needed) = (LEAD.load(Relaxed), NEEDED.lock().push(took));
        LEAD.store(needed.max(old - old / 50), Relaxed);
        let late = now.saturating_duration_since(at);
        LATE[(late > Duration::from_micros(500)) as usize].fetch_add(1, Relaxed);
        LATE[2].fetch_add(late.as_nanos() as u64, Relaxed);
        screen::until(at);
    }
    let t = Instant::now();
    // (The numbers the window gets only ever rise. A frame's own picture has one known from its beginning on, which its steps are told to the driver by.)
    static NUMBER: AtomicU64 = AtomicU64::new(0);
    let id = if c.last { latency::id_of(c.frame) } else { (c.frame * latency::APART).max(NUMBER.load(Relaxed) + 1) };
    let id = id.max(NUMBER.load(Relaxed) + 1);
    NUMBER.store(id, Relaxed);
    let own = c.last.then_some(c.frame);
    let seen = {
        let _s = crate::spans::span("shows", 0);
        latency::presenting(own, true);
        let seen = c.ready.is_some_and(|r| screen::show(r, id));
        latency::presenting(own, false);
        seen
    };
    if seen {
        eyes::shows(id, c.at.map(|a| a.0), c.part.0, c.part.1, c.view.as_ref(), c.had);
        latency::handed(id, t);
    }
    let n = FRAMES.fetch_add(1, AcqRel) + 1;
    crate::title_patches::camlog_tick(n);
    if !seen && crate::window::get().is_some() {
        pacing::not_displayed();
    }
    pacing::presented(n, pacing::Way { recorded: c.recorded, made: c.handed - c.recorded, held: t.saturating_duration_since(c.handed), shown: t.elapsed() });
}

/// In words, counted anew after.
pub fn status() -> String {
    let l = LATE.each_ref().map(|x| x.swap(0, Relaxed));
    let n = (l[0] + l[1]).max(1);
    format!("{} pictures at their moment, {} late ({:.2} ms in the mean), {:.2} ms behind the engine", l[0], l[1], l[2] as f64 / n as f64 / 1e6, lead().as_secs_f64() * 1e3)
}

/// What that mean goes on from.
pub fn set_mean(kind: u8, what: usize, ms: f64) {
    device().stats.kinds[kind as usize][what].store((ms * 1e6) as u64, Relaxed);
}
/// The mean of a kind of recording, in milliseconds: on the device (0), in the making of its commands (1).
pub fn mean(kind: u8, what: usize) -> f64 {
    device().stats.kinds[kind as usize][what].load(Relaxed) as f64 / 1e6
}
