//! Frames begun just in time (the setting `low_latency`): what the player does reaches the screen sooner wherever something other than the engine's own work says how fast it goes, as a limit, the card, the
//! display or the recording.
//!
//! The engine begins a frame as soon as the one before has been taken by its recording thread, and reads the controls at its beginning. Where something behind it is slower, what it has made then waits in
//! line there, and the controls it went by get old: with a limit of 30 most of a thirtieth of a second, with a card that can't keep up two or three pictures. So each frame is held back at its beginning
//! (`begin`) for about as long as the last ones have waited altogether:
//! - for the recording thread (from the scene being ready to that thread taking it: `ready`, `taken`), where the limit's own wait and the window's show up as well,
//! - for the thread that makes commands, and for the card, from being handed over to its beginning with them, by the card's own clock (`timed`).
//!
//! What a frame could have begun later by is what it was held and waited, less what whoever comes last in line had nothing to do for if it waited nowhere. The least of that over the last half second counts,
//! less a part to spare: frames that need a little longer are still in time. Where the engine itself is the slowest nothing waits, and nothing is held back.
//!
//! *With V-Sync* no more pictures are made than the display shows (`pacing::frame_interval`), and they are handed over in its step: a thread of its own waits until each is on the screen, and how long that
//! takes says how much sooner or later in the display's own step the next ones may come (`Step`). So none waits in the window's line, and none comes too late for its turn.
//!
//! *NVIDIA's Reflex and AMD's Anti-Lag 2* are choices where the driver has them: then the driver says when a frame begins. (After another port, `native::latency`, which goes by the card alone.)

use super::{device, screen};
use crate::pacing;
use gpu::{Latency, Mark, Sleep};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::*};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// How frames begin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Way {
    Off,
    /// The port's own, for every card.
    Own,
    Reflex,
    /// The same, with the card's clock kept up.
    Boost,
    AntiLag,
}
impl Way {
    fn of(v: &str) -> Way {
        match v.trim() {
            "off" => Way::Off,
            "reflex" => Way::Reflex,
            "boost" => Way::Boost,
            "antilag" => Way::AntiLag,
            _ => Way::Own,
        }
    }
    pub fn name(self) -> &'static str {
        ["off", "the port's own", "Reflex", "Reflex with the card's clock kept up", "Anti-Lag 2"][self as usize]
    }
}
/// The one chosen; u8::MAX: not read from the settings yet.
static CHOSEN: AtomicU8 = AtomicU8::new(u8::MAX);
pub fn choose(v: &str) {
    CHOSEN.store(Way::of(v) as u8, Relaxed);
}
/// How frames begin now. (Another maker's way does as the port's own where the card hasn't got it. `TLG_LATENCY` at start for tests.)
pub fn way() -> Way {
    if CHOSEN.load(Relaxed) == u8::MAX {
        choose(&std::env::var("TLG_LATENCY").unwrap_or_else(|_| crate::pc_settings::get("low_latency")));
    }
    let caps = &device().gpu.caps;
    match CHOSEN.load(Relaxed) {
        0 => Way::Off,
        2 if caps.reflex => Way::Reflex,
        3 if caps.reflex => Way::Boost,
        4 if caps.anti_lag => Way::AntiLag,
        _ => Way::Own,
    }
}

// --- What became of the last frames ----------------------------------------------------------------------------------------------------

/// One of the engine's frames, from its beginning on.
#[derive(Clone, Copy)]
struct Frame {
    n: u64,
    begun: Instant,
    /// How long it was held back for that.
    held: f64,
    /// When it read the controls first.
    read: Option<Instant>,
    /// When its scene was ready, and the recording thread took it.
    ready: Option<Instant>,
    taken: Option<Instant>,
    /// How long it waited for the recording thread, or that for it (less than nothing).
    first: f64,
    timed: bool,
}

struct Line {
    frames: VecDeque<Frame>,
    n: u64,
    /// When the recording thread was through with the frame before.
    free: Option<Instant>,
    /// The end of the card's last piece of work, by its clock.
    over: u64,
    /// What it takes until the card begins with what it gets while it has nothing else (ms).
    floor: f64,
    /// What each of the last frames could have begun later by (ms).
    spare: VecDeque<(Instant, f64)>,
}
static LINE: Mutex<Line> = Mutex::new(Line { frames: VecDeque::new(), n: 0, free: None, over: 0, floor: 0.05, spare: VecDeque::new() });

/// So long what the last frames had to spare counts.
const LOOKED_BACK: Duration = Duration::from_millis(500);
/// What isn't used of it: a part, and so many milliseconds.
const PART: f64 = 0.1;
const SPARE: f64 = 0.4;
/// No frame is held back longer (ms).
const MOST: f64 = 45.0;
/// The card had nothing to do before a frame if it was for longer than this (ms): less is work that isn't timed.
const IDLE: f64 = 0.2;

impl Line {
    /// How long the next frame is held back (ms).
    fn hold(&mut self, now: Instant) -> f64 {
        while self.spare.front().is_some_and(|s| now - s.0 > LOOKED_BACK) {
            self.spare.pop_front();
        }
        if self.spare.len() < 4 {
            return 0.0;
        }
        let least = self.spare.iter().map(|s| s.1).fold(f64::MAX, f64::min);
        (least * (1.0 - PART) - SPARE).clamp(0.0, MOST)
    }
    fn of(&mut self, n: u64) -> Option<&mut Frame> {
        self.frames.iter_mut().rev().find(|f| f.n == n)
    }
}

/// What a frame could have begun later by, in milliseconds: `held` at its beginning; `first`: waited for the recording thread, or that for it (below 0); `lay`: before its commands were made; `card`:
/// waited for the card; `idle`: how long the card had nothing to do before.
fn spare(held: f64, first: f64, lay: f64, card: f64, idle: f64) -> f64 {
    let waited = first.max(0.0) + lay + card;
    if waited > 0.05 { held + waited } else { held - (-first).min(idle).max(0.0) }
}

/// The number the window gets for a frame's own picture; those between two come before it.
pub fn id_of(frame: u64) -> u64 {
    frame * APART + APART - 1
}
pub const APART: u64 = 64;

/// The engine's frame that is recorded now.
static RECORDED: AtomicU64 = AtomicU64::new(0);
pub fn recorded() -> u64 {
    RECORDED.load(Relaxed)
}

/// The engine's main thread is about to begin a frame: waits as long as it is to be held back.
pub fn begin() {
    if !super::usable() {
        return;
    }
    let way = way();
    tell_driver(way);
    let start = Instant::now();
    let (n, hold) = {
        let mut l = LINE.lock();
        // (Something was loaded, or the game stood still: what was isn't what comes.)
        if l.frames.back().is_none_or(|f| start - f.begun > Duration::from_millis(250)) {
            l.spare.clear();
        }
        l.n += 1;
        (l.n, if way == Way::Own { l.hold(start) } else { 0.0 })
    };
    match way {
        Way::Own if hold > 0.1 => screen::until(start + Duration::from_secs_f64(hold / 1e3)),
        Way::Reflex | Way::Boost => reflex_sleep(),
        Way::AntiLag => device().gpu.anti_lag(Some((gpu::LagStep::Input, id_of(n)))),
        _ => {}
    }
    let now = Instant::now();
    {
        let mut l = LINE.lock();
        l.frames.push_back(Frame { n, begun: now, held: (now - start).as_secs_f64() * 1e3, read: None, ready: None, taken: None, first: 0.0, timed: false });
        while l.frames.len() > 64 {
            l.frames.pop_front();
        }
    }
    if telling() {
        with_window(|w| {
            w.mark(id_of(n), Mark::Begin);
            w.mark(id_of(n), Mark::Input);
        });
    }
}

/// It reads the controls.
pub fn read() {
    let mut l = LINE.lock();
    if let Some(f) = l.frames.back_mut().filter(|f| f.read.is_none()) {
        f.read = Some(Instant::now());
    }
}

/// Its scene is ready for the recording thread. (On whichever thread hands it over; it waits there until it is taken.)
pub fn ready() {
    let n = {
        let mut l = LINE.lock();
        let Some(f) = l.frames.back_mut().filter(|f| f.ready.is_none()) else { return };
        f.ready = Some(Instant::now());
        f.n
    };
    if telling() {
        with_window(|w| w.mark(id_of(n), Mark::Ended));
    }
}

/// The recording thread takes it. Returns how long that thread was kept waiting by the frame being held back.
pub fn taken() -> Duration {
    let now = Instant::now();
    let mut l = LINE.lock();
    let free = l.free;
    let Some(f) = l.frames.iter_mut().rev().find(|f| f.ready.is_some()) else { return Duration::ZERO };
    if f.taken.is_some() {
        return Duration::ZERO;
    }
    f.taken = Some(now);
    let ready = f.ready.unwrap_or(now);
    f.first = match free {
        // (It was there first.)
        Some(t) if ready > t => -(ready - t).as_secs_f64() * 1e3,
        _ => (now - ready).as_secs_f64() * 1e3,
    };
    RECORDED.store(f.n, Relaxed);
    Duration::from_secs_f64((-f.first).min(f.held).max(0.0) / 1e3)
}
/// The recording thread is through with a frame, its waits behind it included.
pub fn free() {
    LINE.lock().free = Some(Instant::now());
}

/// The card is through with a recording.
pub fn timed(t: &frame::Timed) {
    let gpu = device().gpu;
    let ms = |ticks: u64| ticks as f64 * gpu.caps.timestamps_ns / 1e6;
    let mut l = LINE.lock();
    let idle = if l.over == 0 { 0.0 } else { ms(t.begun.saturating_sub(l.over)) };
    l.over = l.over.max(t.over);
    let floor = l.floor;
    let Some(f) = l.of(t.frame).copied() else { return };
    // The first one of a frame: what the card was doing when it got there.
    if !f.timed && f.taken.is_some() {
        if let Some(begun) = gpu.when(t.begun) {
            let waited = begun.saturating_duration_since(t.handed).as_secs_f64() * 1e3;
            let (card, idle) = if idle > IDLE {
                l.floor = floor * 0.95 + waited.min(1.0) * 0.05;
                (0.0, idle)
            } else {
                ((waited - floor).max(0.0), 0.0)
            };
            let s = spare(f.held, f.first, t.lay.as_secs_f64() * 1e3, card, idle);
            l.spare.push_back((Instant::now(), s));
            LAST.lock().push(f.held, f.first.max(0.0), t.lay.as_secs_f64() * 1e3, card);
        }
        l.of(t.frame).expect("just found").timed = true;
    }
    drop(l);
    // The last of a frame's: what it shows is there.
    if let (Some(read), Some(over)) = (f.read, gpu.when(t.over)) {
        measured(|m| m.done(f.n, over.saturating_duration_since(read)));
    }
}

/// Smoothed: how long frames are held back, wait for the recording, lie before their commands are made, wait for the card (ms).
struct Last([f64; 4]);
static LAST: Mutex<Last> = Mutex::new(Last([0.0; 4]));
impl Last {
    fn push(&mut self, a: f64, b: f64, c: f64, d: f64) {
        for (m, v) in self.0.iter_mut().zip([a, b, c, d]) {
            *m += (v - *m) * 0.05;
        }
    }
}

// --- What the drivers' own ways are told -----------------------------------------------------------------------------------------------

/// The window's images for these calls, once there are some.
static WINDOW: Mutex<Option<Latency>> = Mutex::new(None);
pub fn window(l: Latency) {
    *WINDOW.lock() = Some(l);
}
fn with_window(f: impl FnOnce(&Latency)) {
    if let Some(l) = WINDOW.lock().as_ref() {
        f(l);
    }
}
/// Reflex is told of each frame's steps only while it is chosen: else that would only cost time.
fn telling() -> bool {
    device().gpu.caps.reflex && matches!(way(), Way::Reflex | Way::Boost)
}

/// Whether the drivers' ways are on, as it is chosen now. (On the main thread.)
fn tell_driver(way: Way) {
    static TOLD: AtomicU8 = AtomicU8::new(u8::MAX);
    let before = TOLD.swap(way as u8, Relaxed);
    if before == way as u8 {
        return;
    }
    let gpu = device().gpu;
    if gpu.caps.reflex {
        let on = matches!(way, Way::Reflex | Way::Boost);
        if WINDOW.lock().is_none() {
            // (Once there is a window.)
            TOLD.store(u8::MAX, Relaxed);
            return;
        }
        with_window(|w| w.set_sleep(Sleep { on, boost: way == Way::Boost, interval_us: 0 }));
    }
    if gpu.caps.anti_lag && before == Way::AntiLag as u8 {
        gpu.anti_lag(None);
    }
    crate::info!("low latency: {}", way.name());
}
fn reflex_sleep() {
    // (Should the driver not answer, as when nothing is shown, the next frames don't wait for it.)
    static MISSED: AtomicU32 = AtomicU32::new(0);
    let Some(w) = WINDOW.lock().clone() else { return };
    if MISSED.load(Relaxed) > 0 {
        MISSED.fetch_sub(1, Relaxed);
    } else if !w.sleep(Duration::from_millis(100)) {
        MISSED.store(30, Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| crate::warn!("low latency: Reflex didn't say when to begin a frame within 100 ms"));
    }
}

/// The recordings of a frame are about to be handed over, or have been. (On the recording thread.)
pub fn submitting(begins: bool) {
    let gpu = device().gpu;
    if !gpu.caps.reflex {
        return;
    }
    let (n, tell) = (recorded(), telling());
    if begins {
        gpu.set_frame(if tell { id_of(n) } else { 0 });
    }
    if tell {
        with_window(|w| w.mark(id_of(n), if begins { Mark::SubmitBegin } else { Mark::SubmitEnd }));
    }
}

/// Around handing a picture to the window; `own`: the engine's frame it is of, if it isn't one between two.
pub fn presenting(own: Option<u64>, before: bool) {
    let Some(n) = own else { return };
    if before && way() == Way::AntiLag {
        device().gpu.anti_lag(Some((gpu::LagStep::Present, id_of(n))));
    }
    if telling() {
        with_window(|w| w.mark(id_of(n), if before { Mark::PresentBegin } else { Mark::PresentEnd }));
    }
}

// --- In the display's step -------------------------------------------------------------------------------------------------------------

/// Whether pictures are handed over in the display's own step: with V-Sync, where the limit lets as many through as it shows.
pub fn in_step() -> bool {
    device().gpu.caps.present_wait && pacing::turns().is_some()
}

/// How the time from one picture to the next is changed to come into the display's step: parts of a millionth, as i32 bits.
static TRIM: AtomicU32 = AtomicU32::new(0);
/// The time from one picture to the next so changed.
pub fn trimmed(step: Duration) -> Duration {
    match TRIM.load(Relaxed) as i32 {
        0 => step,
        ppm => step.mul_f64(1.0 + ppm as f64 * 1e-6),
    }
}

/// Where in the display's step pictures come, and how many it takes.
///
/// A picture that comes just before the display takes one is on the screen soonest, one that comes just after waits for nearly a whole step, and where they come right at that edge some take one turn more
/// than others, which is seen. How long before the edge they come is how long they take to the screen, less the shortest time that takes at all (`least`: next to nothing where the display takes the
/// window's image itself, a step or so where the system puts the desktop together first). They are brought to a third of a step before it, no less than a millisecond and no more than three.
///
/// A window may get fewer turns than the display has: the system puts the desktop together less often while the card is busy, half as often on this PC with other games beside. Then pictures would stand in
/// line for it, and what is seen would be tenths of a second old: so they come only as often as they are taken (`slower`). How often that is shows between two of which the second had to wait for the first.
struct Step {
    /// The time from handed over to on the screen, smoothed, and of how many.
    takes: f64,
    n: u32,
    least: f64,
    /// When the last one was seen and handed over.
    last: Option<(Instant, Instant)>,
    /// How long the window's turns are, by those that stood in line; how many of them in a row, and how many since the last.
    turn: f64,
    line: u32,
    free: u32,
    /// How many of the display's steps go by for each that the window gets.
    slower: f64,
}
impl Step {
    const fn new() -> Step {
        Step { takes: 0.0, n: 0, least: 0.0, last: None, turn: 0.0, line: 0, free: 0, slower: 1.0 }
    }
    /// A picture is on the screen now, `ms` after it was handed over; the display's step is `step` ms. Returns the change of the pictures' own step, in millionths.
    fn shown(&mut self, ms: f64, step: f64, now: Instant) -> i32 {
        let given = now - Duration::from_secs_f64(ms / 1e3);
        let since = |t: Instant, last: Instant| t.saturating_duration_since(last).as_secs_f64() * 1e3;
        let Some((seen, before)) = self.last.replace((now, given)) else { return 0 };
        let (apart, gap) = (since(now, seen), since(given, before));
        // (The window was made anew, or nothing was shown for a while.)
        if apart > step * 12.0 {
            *self = Step { least: self.least, last: self.last, ..Step::new() };
            return 0;
        }
        if since(seen, given) > self.least + step * 0.1 {
            self.turn = if self.turn == 0.0 { apart } else { self.turn + (apart - self.turn) * 0.15 };
            (self.line, self.free) = (self.line + 1, 0);
        } else {
            (self.line, self.free) = (0, self.free + 1);
        }
        self.slower = if self.line >= 4 && self.turn > step * 1.3 {
            // (A little less often than it takes them, until the line is gone.)
            (self.turn / step * 1.03).clamp(self.slower, 12.0)
        } else {
            (self.slower * if self.free < 150 { 0.9995 } else { 0.995 }).max(1.0)
        };
        if self.slower > 1.0 {
            (self.takes, self.n) = (ms, 0);
            return ((self.slower - 1.0) * 1e6) as i32;
        }
        let wanted = |least: f64| least + (step * 0.3).clamp(1.0, 3.0);
        if self.n >= 8 && gap < step * 1.3 && (0.6..1.4).contains(&((ms - self.takes) / step)) {
            // It was handed over in time and came a step later, so it is over the edge: what the ones before took is as little as it takes.
            self.least = (self.takes - 0.2).max(0.0);
            self.n = 0;
        }
        self.takes = if self.n < 8 { (self.takes * self.n as f64 + ms) / (self.n + 1) as f64 } else { self.takes + (ms - self.takes) * 0.1 };
        self.n += 1;
        // Less than that after all, for a good while: the window is shown another way now.
        if self.n > 200 && self.takes < self.least + 0.2 {
            self.least = (self.takes - 1.0).max(0.0);
        }
        let off = self.takes - wanted(self.least);
        // (Longer steps bring a picture nearer to the edge behind it.)
        if off.abs() < 0.15 { 0 } else { (off / step * 6000.0).clamp(-2500.0, 2500.0) as i32 }
    }
}

/// A picture has been handed to the window with this number, at this moment: seen by a thread of its own when it is on the screen.
pub fn handed(id: u64, at: Instant) {
    if !in_step() {
        TRIM.store(0, Relaxed);
        return;
    }
    static TO: OnceLock<mpsc::Sender<(u64, Instant)>> = OnceLock::new();
    let to = TO.get_or_init(|| {
        let (to, from) = mpsc::channel::<(u64, Instant)>();
        let _ = std::thread::Builder::new().name("native seen".into()).spawn(move || {
            crate::log::set_thread_name("native seen");
            let mut s = Step::new();
            while let Ok((id, at)) = from.recv() {
                let Some(w) = WINDOW.lock().clone() else { continue };
                if !w.wait_shown(id, Duration::from_millis(200)) {
                    s = Step::new();
                    TRIM.store(0, Relaxed);
                    continue;
                }
                let now = Instant::now();
                super::eyes::seen(id, now);
                let took = now.saturating_duration_since(at).as_secs_f64() * 1e3;
                EDGE.store(now.saturating_duration_since(crate::log::start_instant()).as_micros() as u64, Relaxed);
                // (By as much for a picture, however many of the display's steps it is there for.)
                TRIM.store((s.shown(took, 1e3 / crate::window::rate(), now) / pacing::turns().unwrap_or(1) as i32) as u32, Relaxed);
                SEEN.store((s.takes as f32).to_bits(), Relaxed);
                LEAST.store((s.least * 1e3) as u32, Relaxed);
                measured(|m| m.seen(took));
            }
        });
        to
    });
    let _ = to.send((id, at));
}
/// When a picture was last seen to come on the screen, in microseconds of the process, and how long one takes to there at the least (us).
static EDGE: AtomicU64 = AtomicU64::new(0);
static LEAST: AtomicU32 = AtomicU32::new(0);
/// When a picture that is handed to the window at `at` is really shown, less what that takes at the least: with V-Sync the display takes one only at its own steps, so one of a frame that takes one and a
/// half of them is there for one or two. What moves in it is to be where it is by then.
pub fn on_screen(at: Instant) -> Instant {
    let edge = EDGE.load(Relaxed);
    if edge == 0 || crate::native::screen::vsync() != crate::config::VSync::On {
        return at;
    }
    let start = crate::log::start_instant();
    let us = |t: Instant| t.saturating_duration_since(start).as_micros() as f64;
    let (edge, step, at_us) = (edge as f64 - LEAST.load(Relaxed) as f64, 1e6 / crate::window::rate(), us(at));
    // (Too long ago to tell where the display's steps are.)
    if step < 1000.0 || at_us - edge > 500e3 {
        return at;
    }
    let wait = (edge - at_us).rem_euclid(step);
    // (Right behind an edge: that was meant.)
    if wait > step * 0.92 { at } else { at + Duration::from_micros(wait as u64) }
}
/// Milliseconds from handed over to on the screen, smoothed.
static SEEN: AtomicU32 = AtomicU32::new(0);

// --- Measured --------------------------------------------------------------------------------------------------------------------------

#[derive(Default)]
struct Measured {
    name: String,
    /// From reading the controls to the card being done with what is shown for them (ms); the frame under way with what it has so far.
    done: Vec<f32>,
    last: (u64, f32),
    seen: Vec<f32>,
}
static MEASURED: Mutex<Option<Measured>> = Mutex::new(None);
fn measured<T>(f: impl FnOnce(&mut Measured) -> T) -> T {
    f(MEASURED.lock().get_or_insert_with(Default::default))
}
impl Measured {
    fn done(&mut self, n: u64, d: Duration) {
        let ms = d.as_secs_f32() * 1e3;
        // (Its last recording counts, and none that something was loaded in.)
        if self.last.0 != n && self.last.0 != 0 && self.last.1 < 500.0 && self.done.len() < 1 << 20 {
            self.done.push(self.last.1);
        }
        self.last = (n, ms);
    }
    fn seen(&mut self, ms: f64) {
        if ms < 500.0 && self.seen.len() < 1 << 20 {
            self.seen.push(ms as f32);
        }
    }
    fn say(&self) -> Option<String> {
        let q = |l: &[f32]| {
            let mut l = l.to_vec();
            l.sort_by(f32::total_cmp);
            let at = |f: f64| l[((l.len() - 1) as f64 * f).round() as usize];
            format!("mean {:.2} middle {:.2} 95 % {:.2} 99 % {:.2}", l.iter().sum::<f32>() / l.len() as f32, at(0.5), at(0.95), at(0.99))
        };
        if self.done.len() < 2 {
            return None;
        }
        let seen = if self.seen.len() < 2 { String::new() } else { format!("; from handed over to on the screen {}", q(&self.seen)) };
        Some(format!("latency [{}]: {} frames, from reading the controls to the picture done ms {}{seen}", self.name, self.done.len(), q(&self.done)))
    }
}

/// Ends what is measured now, with a line of it, and begins `name`.
pub fn mark(name: &str) {
    let old = MEASURED.lock().replace(Measured { name: name.into(), ..Default::default() });
    if let Some(s) = old.and_then(|m| m.say()) {
        crate::info!("{s}");
    }
}
/// From reading the controls to the picture being done, of the last frames (ms).
pub fn recent() -> Option<f32> {
    measured(|m| {
        let l = &m.done[m.done.len().saturating_sub(60)..];
        (!l.is_empty()).then(|| l.iter().sum::<f32>() / l.len() as f32)
    })
}

/// In words.
pub fn status() -> String {
    let l = LAST.lock().0;
    let step = if in_step() { format!("; in the display's step, {:.2} ms to the screen, {:+} millionths", f32::from_bits(SEEN.load(Relaxed)), TRIM.load(Relaxed) as i32) } else { String::new() };
    format!("low latency: {}; frames held back {:.2} ms, waited for the recording {:.2}, lay {:.2}, waited for the card {:.2}; {:.1} ms from the controls to the picture{step}", way().name(), l[0], l[1], l[2], l[3], recent().unwrap_or(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_frame_could_have_begun_later_by() {
        // A limit: it waited 20 ms for the recording thread.
        assert_eq!(spare(0.0, 20.0, 0.0, 0.0, 5.0), 20.0);
        // Held back for 18 of them it waits two.
        assert_eq!(spare(18.0, 2.0, 0.0, 0.0, 5.0), 20.0);
        // Held back too long: both had nothing to do for it, the card less long.
        assert_eq!(spare(22.0, -3.0, 0.0, 0.0, 2.0), 20.0);
        // A slow card: the recording thread waits for the frame, and it still waits for the card.
        assert_eq!(spare(10.0, -4.0, 1.0, 6.0, 0.0), 17.0);
        // The engine is the slowest: whoever is behind waits for it, and it is never held back.
        assert!(spare(0.0, -2.0, 0.0, 0.0, 3.0) < 0.0);
    }

    #[test]
    fn frames_are_held_back_by_the_least_there_was() {
        let mut l = Line { frames: VecDeque::new(), n: 0, free: None, over: 0, floor: 0.05, spare: VecDeque::new() };
        let t = Instant::now();
        assert_eq!(l.hold(t), 0.0);
        for (i, s) in [20.0, 21.0, 18.0, 22.0, 20.0].into_iter().enumerate() {
            l.spare.push_back((t + Duration::from_millis(i as u64 * 100), s));
        }
        let now = t + Duration::from_millis(450);
        assert!((l.hold(now) - (18.0 * 0.9 - 0.4)).abs() < 1e-9);
        // The least one is long ago.
        assert_eq!(l.hold(now + Duration::from_millis(260)), 0.0);
        l.spare.extend((0..4).map(|_| (now, 0.3)));
        assert_eq!(l.hold(now), 0.0);
    }

    /// A display that shows what is there at each of its steps, one after the other; `more`: the system puts the desktop together first, one step sooner; `every`: the window gets one of so many steps.
    /// Returns how long each picture took, and how many steps after the one before it was seen.
    fn play(rate: f64, off: f64, more: bool, every: i64) -> (Vec<f64>, Vec<i64>) {
        let step = 1e3 / rate;
        let start = Instant::now();
        let mut s = Step::new();
        let (mut at, mut ppm, mut last) = (0.37 * step, 0i32, -every);
        let (mut took, mut turns) = (Vec::new(), Vec::new());
        // (What is known of a picture is known once it is seen: those that come before that go by what was known then.)
        let mut coming: VecDeque<(f64, f64)> = VecDeque::new();
        for i in 0..20_000u64 {
            while coming.front().is_some_and(|c| c.1 <= at) {
                let (given, seen) = coming.pop_front().unwrap();
                ppm = s.shown(seen - given, step, start + Duration::from_secs_f64(seen / 1e3));
            }
            // (Handed over up to a tenth of a millisecond late.)
            let given = at + (i * 7919 % 100) as f64 * 1e-3;
            // The first step of the display's after that which nothing else has.
            let turn = (((given / step).ceil() as i64 + every - 1) / every * every).max(last + every);
            let seen = (turn + more as i64) as f64 * step + 0.15;
            turns.push(turn - last);
            last = turn;
            took.push(seen - given);
            coming.push_back((given, seen));
            at += step * (1.0 + off) * (1.0 + ppm as f64 * 1e-6);
        }
        (took, turns)
    }

    #[test]
    fn pictures_come_into_the_displays_step() {
        for rate in [60.0, 165.08, 240.0] {
            for off in [0.0, 2e-5, -2e-5, 3e-4] {
                for more in [false, true] {
                    let (took, turns) = play(rate, off, more, 1);
                    let step = 1e3 / rate;
                    // Each step of the display's gets its own picture from then on, and none waits a whole one.
                    assert!(turns[5000..].iter().all(|t| *t == 1), "{rate} {off} {more}: {:?}", turns[5000..].iter().filter(|t| **t != 1).count());
                    let mean = took[5000..].iter().sum::<f64>() / took[5000..].len() as f64;
                    assert!(mean < step * (0.75 + more as u8 as f64) + 0.4, "{rate} {off} {more}: {mean} of {step}");
                }
            }
        }
    }

    #[test]
    fn a_window_with_fewer_turns_gets_fewer_pictures() {
        for every in [2, 3] {
            let (took, turns) = play(165.08, 0.0, true, every);
            let step = 1e3 / 165.08;
            let mean = |l: &[f64]| l.iter().sum::<f64>() / l.len() as f64;
            // The line stays short, and nearly every turn of its own shows something new.
            assert!(mean(&took[1000..]) < step * (every as f64 * 2.0 + 1.5), "{every}: {}", mean(&took[1000..]) / step);
            let missed = turns[1000..].iter().filter(|t| **t != every).count();
            assert!(missed < 19_000 / 30, "{every}: {missed}");
        }
    }
}
