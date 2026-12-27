//! The mouse and the camera: straight into what is drawn, and the newest movement in every picture between two frames.
//!
//! The game's camera takes a turn of the mouse whole at its next update (`title_patches`). But what it comes to isn't what is drawn: the engine has the place and the look of
//! whichever camera is in force follow through two springs (at the end of 0x679e70: critically damped, some 40 a second), made for a stick. A turn was half there after 90 ms and nine tenths of it
//! after 170, until 2026-12-25. So the springs are turned along with the mouse, about the point the camera goes round: nothing of its turn is left to follow, and all else that moves the camera is as
//! smooth as it was.
//!
//! A picture between two frames is drawn from the cameras of both, which are one to two frames old by then, and a frame's own picture from one that is as old as the frame took. So each picture's
//! camera is turned by what the mouse has done since, right before the picture goes to the card (`between::Many`, `between::Late`), and as far as the game will turn it at its next update, which near
//! the highest and lowest look is less. The pictures of a frame go to the card one right after the other and are shown an even step apart. So that they turn evenly each has the mouse as it was the
//! same time before the picture is shown (`Clock`), which is as long as the longest of them waits.
//!
//! What a frame draws was picked by what its camera sees (`between::open`). That view is opened wider by the turning to be expected, and no picture is turned further than that. (For an evening some were,
//! by up to seven degrees: "nobody sees what is missing at the edge for one picture". The watch over a tour's pictures did, where walls were missing before a bright sky.) If a sudden turn is further than
//! all of it, the pictures of the frame go less far, evenly, and the next frame, picked wider, has the rest.
//!
//! **What was wrong until 2026-12-26** (the owner saw the view shake in quick turns): only pictures of frames with some in between were turned late, and "as many as there is room for" goes to and fro
//! between some and none; a turn past the opened edge was cut off, so that some pictures in a row stood still and the next one jumped (457 of 819 pictures while the owner moved the mouse quickly); and a
//! camera that moved a little by itself against the first count of the mouse was taken for one that something holds, which held the next pictures too. `tools/native/shake.py` measures it.
//!
//! **The eye goes around with the view** (2026-12-27). It circles the boy at three or four metres, and a view that turned while the eye came after, a frame or two later, had him swing aside with every
//! quick move of the hand: two to five degrees in the mean, up to twenty on a full PC. That was seen as the camera's shaking. What lies between the places where the game's camera stood in two frames is
//! free. How far the eye may go beyond is asked of the game's physics, as its own camera asks for its shaking, with the same small ball (`rooms`); where nobody asked it is `ASIDE`.
//!
//! Only the player's camera is turned, and only while it takes the mouse: the drawn camera has to stand where that one stood after one of its last updates, and has to be that one (`drawn`). Behind a
//! scene's own camera it goes on and takes the mouse as well, which nobody sees. (Until 2026-12-27 the scene's was turned by that, up to fifteen degrees, and jumped back with the next frame: a tour's
//! watch found it where the boy lies on the ground at the beginning of The Nest.)

use super::patch::{own, rd, wr};
use crate::title_patches;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

own! {
    camera_written(also): 0x6a98c0, fn(u64) -> u64, camera_written;
    camera_followed(also): 0x679e70, fn(u64) -> u64, camera_followed;
}

/// The game's camera after one of its updates. Angles in radians, first to the left, then up.
#[derive(Clone, Copy, Debug, Default)]
pub struct Update {
    /// Where it stands, and the point it goes round.
    pub eye: [f64; 3],
    pub about: [f64; 3],
    /// All turning by the mouse that is in it, since the start.
    taken: [f64; 2],
    /// It takes the mouse now.
    free: bool,
    /// How far up it looks, between which limits, and how far from them turning gets slower.
    up: f64,
    limits: [f64; 2],
    soft: f64,
    /// Its own number for how far to the left it looks.
    yaw: f64,
    /// How much of what the mouse asked for it last took: to the left and to the right, up and down.
    took: [[f64; 2]; 2],
    /// How far it has come from another camera's place: so much of its turn is in the picture.
    share: f64,
    /// How far the eye may go around with a view that turns to the left, to the right, up, down (metres).
    room: [f64; 4],
    /// It has come nearer to the point it goes round because of something that stands right behind it: no picture's eye may be farther off.
    pushed: bool,
}

impl Update {
    /// What it has of the mouse, and how far to the left it looks by its own number.
    pub fn say(&self) -> String {
        format!("{:.3} ({:.3})", self.taken[0].to_degrees(), self.yaw.to_degrees())
    }
    /// How far the eye is from the upright through the point it goes round, and from that point.
    fn reach(&self) -> [f64; 2] {
        let way: [f64; 3] = std::array::from_fn(|i| self.about[i] - self.eye[i]);
        [way[0].hypot(way[2]), way[0].hypot(way[1]).hypot(way[2])]
    }
    /// How much of a turn `v` about axis `k` it takes by its limits: less near its highest and lowest look.
    fn slower(&self, k: usize, v: f64) -> f64 {
        match if v > 0.0 { self.limits[1] - self.up } else { self.up - self.limits[0] } {
            _ if k == 0 => 1.0,
            left if left <= 0.0 => 0.0,
            left if self.soft > 0.0 => (left / self.soft).min(1.0),
            _ => 1.0,
        }
    }
    /// How much it is going to take: what its limits leave, and no more than something else that held it left last time.
    fn takes(&self, k: usize, v: f64) -> f64 {
        self.slower(k, v) * self.took[k][(v < 0.0) as usize] * self.share
    }
}

struct Turns {
    /// All turning asked for since the start.
    total: [f64; 2],
    /// What was asked for and how far the camera went with it, on one side and the other, since that was last judged.
    asked: [[[f64; 2]; 2]; 2],
    /// Where the last picture had the mouse, and when it is shown.
    shown: Option<(Instant, [f64; 2])>,
    /// How far the mouse went from the picture before that one to it.
    went: f64,
    /// The same after each of the last movements.
    past: VecDeque<(Instant, [f64; 2])>,
    /// What the camera was last, by its object; written, but not followed yet.
    written: Option<(u64, Update)>,
    fresh: bool,
    updates: VecDeque<Update>,
    /// By how much wider the last two scenes were picked: left, right, up, down.
    margins: [[f64; 4]; 2],
    clock: Clock,
}
static TURNS: Mutex<Turns> = Mutex::new(Turns { total: [0.0; 2], asked: [[[0.0; 2]; 2]; 2], shown: None, went: 0.0, past: VecDeque::new(), written: None, fresh: false, updates: VecDeque::new(), margins: [[0.0; 4]; 2], clock: Clock { ago: 0.0, waits: VecDeque::new(), last: None } });

impl Turns {
    /// All turning asked for until `t`. Of a moment that is still to come (`now` is it): as fast on as in the last fiftieth of a second.
    fn by(&self, t: Instant, now: Instant) -> [f64; 2] {
        let to_come = t.saturating_duration_since(now).as_secs_f64();
        if to_come == 0.0 {
            return self.until(t);
        }
        // (A mouse that tells its way 125 times a second: by its last three words at least.)
        let then = now.checked_sub(Duration::from_millis(20)).map_or(self.total, |t| self.until(t));
        std::array::from_fn(|k| self.total[k] + (self.total[k] - then[k]) / 0.02 * to_come)
    }
    fn until(&self, t: Instant) -> [f64; 2] {
        let i = self.past.partition_point(|p| p.0 <= t);
        match (i.checked_sub(1).map(|i| self.past[i]), self.past.get(i)) {
            (Some(a), Some(b)) => {
                let part = (t - a.0).as_secs_f64() / (b.0 - a.0).as_secs_f64().max(1e-9);
                std::array::from_fn(|k| a.1[k] + (b.1[k] - a.1[k]) * part)
            }
            (Some(a), None) => a.1,
            // (Longer ago than anybody asks for.)
            (None, Some(b)) => b.1,
            _ => self.total,
        }
    }
    /// How far apart the mouse's words are while it moves (seconds): 1 ms with most made for games, 8 with others.
    fn words(&self) -> f64 {
        let mut l: Vec<f64> = self.past.iter().zip(self.past.iter().skip(1)).rev().take(24).map(|(a, b)| (b.0 - a.0).as_secs_f64()).filter(|g| *g < 0.02).collect();
        if l.len() < 4 {
            return 0.0;
        }
        l.sort_by(f64::total_cmp);
        // (Those that come at once, held up on a busy PC, say nothing.)
        l[l.len() * 3 / 4]
    }
    /// How much further than now a scene that is picked next has to be open to the left, to the right, up and down.
    fn lead(&self) -> [f64; 4] {
        let (speed, most) = self.speed();
        // (The mean of the last frames; the console's take a thirtieth of a second.)
        let ahead = (crate::shares::length() as f64 / 30.0).clamp(0.002, 0.1) * AHEAD;
        // (A hand that turns back is as fast again soon.)
        let least = LEAST + if turning() { (0.5 * QUICKENS * ahead * ahead).min(FOR_THAT) } else { 0.0 };
        std::array::from_fn(|i| (least + ((if i % 2 == 0 { speed[i / 2] } else { -speed[i / 2] }).max(0.0) + 0.4 * most[i / 2]) * ahead).min(MOST))
    }
    /// How fast it turned in the last twentieth of a second, a second; and at most in the last quarter, to either side.
    fn speed(&self) -> ([f64; 2], [f64; 2]) {
        let now = Instant::now();
        let at = |ms: u64| now.checked_sub(Duration::from_millis(ms)).map_or(self.total, |t| self.until(t));
        let l: [[f64; 2]; 6] = std::array::from_fn(|i| at(50 * i as u64));
        let v = |i: usize, k: usize| (l[i][k] - l[i + 1][k]) / 0.05;
        (std::array::from_fn(|k| v(0, k)), std::array::from_fn(|k| (0..5).map(|i| v(i, k).abs()).fold(0.0, f64::max)))
    }
}

/// How long before it is shown a picture asks where the mouse is.
struct Clock {
    /// In seconds.
    ago: f64,
    /// How long the last pictures waited to be shown, by when they were.
    waits: VecDeque<(Instant, f64)>,
    /// When the last one is, and the moment of the mouse it had.
    last: Option<(Instant, Instant)>,
}
impl Clock {
    /// The moment of the mouse for a picture that goes to the card now and is shown at `at`. It never goes back, and follows how long pictures wait only bit by bit: where they suddenly
    /// wait longer it may be a little ahead. `words`: how far apart what the mouse says is: later than that before now it has said nothing yet, and of two pictures one would stand still.
    fn of(&mut self, now: Instant, at: Instant, words: f64) -> Instant {
        let waits = at.saturating_duration_since(now).as_secs_f64();
        let step = self.last.map_or(f64::MAX, |l| at.saturating_duration_since(l.0).as_secs_f64());
        if step > 0.25 {
            self.waits.clear();
        }
        self.waits.push_back((at, waits));
        while self.waits.front().is_some_and(|w| at.saturating_duration_since(w.0).as_secs_f64() > 0.5) {
            self.waits.pop_front();
        }
        let longest = self.waits.iter().fold(0.0, |m, w| w.1.max(m)).max(words);
        self.ago = if step > 0.25 { longest } else { self.ago + (longest - self.ago).clamp(-0.03 * step, 0.1 * step) };
        let t = at.checked_sub(Duration::from_secs_f64(self.ago)).unwrap_or(now).min(now + Duration::from_millis(12));
        let t = self.last.filter(|_| step <= 0.25).map_or(t, |l| t.max(l.1));
        self.last = Some((at, t));
        t
    }
}
static ON: AtomicBool = AtomicBool::new(true);
/// Pictures turned, those whose turn was cut short, and those with no camera of the game's.
pub static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The scene is always picked wider by this, and at most by that much.
const LEAST: f64 = 2.0 * PI / 180.0;
const MOST: f64 = 30.0 * PI / 180.0;
/// While the player looks about with the mouse a hand that rests may be quick a moment later: how much faster it gets in a second, and how much wider the scene is picked for that at most. (With short frames
/// that is little, with long ones the scene can't be picked wide enough for everything, or they get longer still.)
const QUICKENS: f64 = 5000.0 * PI / 180.0;
const FOR_THAT: f64 = 10.0 * PI / 180.0;
/// From where the scene is picked to where its last picture goes to the card, in frames, about; the mouse may get faster meanwhile.
const AHEAD: f64 = 3.5;
/// How far the eye itself goes along with a late turn where nobody has looked what stands there, in metres. (With 0.4 a pillar the game's camera goes around was in front of it for one picture.)
const ASIDE: f64 = 0.15;
/// How far that is asked for at most, and how much of what is free is left.
const REACH: f64 = 1.5;
const LEFT: f64 = 0.03;
/// It is asked for from so much nearer to the boy: the ball rests against the wall behind it often enough, and what it touches as it sets out counts as in its way.
const IN: f64 = 0.15;
/// So much further than its eye can follow a view is turned at most: the boy swings aside by that, and what is left of the turn comes with the next frame, whose eye is there.
const SWING: f64 = 5.0 * PI / 180.0;
/// So much has to be asked for before it says whether something holds the camera.
const TELLS: f64 = 1.5 * PI / 180.0;
/// When the mouse last asked for something (process ms), and for how long after that each picture is still made ready to be turned.
static ASKED: AtomicU64 = AtomicU64::new(u64::MAX);
const STILL: u64 = 3000;

/// The player looks about with the mouse.
pub fn turning() -> bool {
    let at = ASKED.load(Relaxed);
    at != u64::MAX && ON.load(Relaxed) && (crate::log::elapsed_ms() as u64).saturating_sub(at) < STILL
}
/// Each picture is told of in the log.
pub static LOG: AtomicBool = AtomicBool::new(false);
pub fn asked_so_far() -> String {
    let t = TURNS.lock().total.map(f64::to_degrees);
    format!("{:.3} {:.3}", t[0], t[1])
}

pub fn command(s: &str) -> Result<(), String> {
    if s == "log" {
        LOG.fetch_xor(true, Relaxed);
        return Ok(());
    }
    ON.store(s == "on", Relaxed);
    crate::info!("native: the newest movement of the mouse {} each picture", if s == "on" { "goes into" } else { "stays out of" });
    Ok(())
}

/// The mouse asks for a turn, which `give` puts where the game's camera is going to take it (`title_patches::add_camera_turn`).
pub fn asked(left: f32, up: f32, give: impl FnOnce()) {
    let mut t = TURNS.lock();
    give();
    let now = Instant::now();
    ASKED.store(crate::log::elapsed_ms() as u64, Relaxed);
    let by = [left as f64, up as f64];
    // (After a rest it begins to turn now, not where it last did.)
    if t.past.back().is_none_or(|p| (now - p.0).as_secs_f64() > 0.02) {
        let rest = (now.checked_sub(Duration::from_millis(1)).unwrap_or(now), t.total);
        t.past.push_back(rest);
    }
    (0..2).for_each(|k| t.total[k] += by[k]);
    let total = t.total;
    super::eyes::mouse(now, total);
    t.past.push_back((now, total));
    while t.past.len() > 2 && (now - t.past[1].0).as_secs_f64() > 0.35 {
        t.past.pop_front();
    }
}

/// Which of the engine's cameras is drawn is said by who has them all (0: the player's, 3: the one that points with the mirror, 4: a scene's own), with a flag that keeps the player's from being used.
///
/// # Safety
/// `all` is that object.
unsafe fn drawn(all: u64) -> bool {
    // SAFETY: the caller's.
    all != 0 && unsafe { rd::<u32>(all + 0x18c) == 0 && rd::<u32>(all + 0x1138) & 0x400 == 0 }
}

/// A scene's own camera is drawn, or a fixed one: nobody can turn that, on the console neither.
static SCENE: AtomicBool = AtomicBool::new(false);
pub fn a_scene() -> bool {
    SCENE.load(Relaxed)
}

/// How far the camera's eye may go around with the view to each side, from where it stands, and whether something behind it has pushed it nearer. Asked only while the hand is so quick that it matters.
fn rooms(camera: u64) -> ([f64; 4], bool) {
    if !turning() {
        return ([ASIDE; 4], false);
    }
    let (lead, last) = {
        let t = TURNS.lock();
        (t.lead(), t.updates.back().filter(|u| u.free).map(|u| u.reach()[1]))
    };
    // SAFETY: the game's camera, which this thread has just worked out.
    let (eye, about, w, seen) = unsafe {
        let at = |a: u64| rd::<[f32; 3]>(camera + a).map(|x| x as f64);
        (at(0x2370), at(0x23c0), rd::<f32>(camera + 0x237c), drawn(rd(camera + 0x28)))
    };
    let ahead: [f64; 3] = std::array::from_fn(|i| about[i] - eye[i]);
    let is = apart(&ahead, &[0.0; 3]);
    if !seen || !(is < 20.0) {
        return ([ASIDE; 4], false);
    }
    let pushed = last.is_some_and(|last| last > is * 1.02 && {
        let to: [f64; 3] = std::array::from_fn(|k| eye[k] - ahead[k] / is * (last - is + 0.1));
        // SAFETY: as below.
        unsafe { free(camera, &eye, &to, w) }.is_none_or(|part| part < 1.0)
    });
    // A place nearer to the boy by `IN`: on the way from where the eye stands turned by `a`, and as far as the eye may go.
    let place = |i: usize, a: f64| -> ([f64; 3], f64) {
        let from = between::turning(ahead, if i < 2 { a } else { 0.0 }, if i < 2 { 0.0 } else { a })(ahead);
        (std::array::from_fn(|k| about[k] - from[k] * (1.0 - IN / is)), apart(&ahead, &from))
    };
    // SAFETY: as above; the engine's physics is asked where its own camera asks it.
    let free = |from: &[f64; 3], to: &[f64; 3]| unsafe { free(camera, from, to, w) }.unwrap_or(0.0);
    let inner = place(0, 0.0).0;
    // (Whether he is in sight from where the eye stands. If not, where it goes to doesn't go by that.)
    let mut seen = None;
    let room = std::array::from_fn(|i| {
        let lead = lead[i].min(REACH / is) * if i % 2 == 0 { 1.0 } else { -1.0 };
        let (to, far) = place(i, lead);
        if far <= ASIDE {
            return ASIDE;
        }
        let long = (far * free(&inner, &to) - LEFT).max(ASIDE);
        if long == ASIDE || !*seen.get_or_insert_with(|| free(&about, &inner) == 1.0) {
            return long;
        }
        // Only as far as he stays in sight: something between the eye and him would hide him for a picture, until the game's camera has come in front of it.
        let looks = (long / A_LOOK).ceil().clamp(1.0, 5.0);
        let sees = (1..=looks as u32).map(|n| n as f64 / looks).find(|part| free(&about, &place(i, lead * long / far * part).0) < 1.0);
        sees.map_or(long, |part| (long * (part - 1.0 / looks)).max(ASIDE))
    });
    (room, pushed)
}
/// So far apart are the places on the way from which it is asked whether the boy is still in sight.
const A_LOOK: f64 = 0.3;
/// What part of the way from one place to another the camera's small ball goes until it meets something. (The camera's own way of asking, 0x67f0e0, with the thing it asks for its shaking by, whose answer
/// it has read by now and nobody else looks at.)
///
/// # Safety
/// The thread that works the camera out, right after it did.
unsafe fn free(camera: u64, from: &[f64; 3], to: &[f64; 3], w: f32) -> Option<f64> {
    const ASK: u64 = 0x67f0e0;
    let by = camera + 0x37c0;
    // SAFETY: the caller's; the engine's own function, told as it tells it.
    unsafe {
        let ball = rd::<u64>(by + 0x1e0);
        if ball == 0 || rd::<u64>(ball + 0xb8) == 0 {
            return None;
        }
        let place = |p: &[f64; 3]| [p[0] as f32, p[1] as f32, p[2] as f32, w];
        let (from, to, upright) = (place(from), place(to), [0.0f32, 0.0, 0.0, 1.0]);
        let t = Instant::now();
        std::mem::transmute::<u64, extern "sysv64" fn(u64, *const f32, *const f32, *const f32, u32, u64, i32, i32)>(super::patch::base() + ASK)(by, from.as_ptr(), to.as_ptr(), upright.as_ptr(), 0x400, 0, 0, 1);
        ASKED_FOR[2].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        let (part, met) = (rd::<f32>(by + 0x70), rd::<u64>(by + 0x88));
        ASKED_FOR[0].fetch_add(1, Relaxed);
        let stops = rd::<u32>(by + 0x1c4) == 0 && (0.0..=1.0).contains(&part) && met != 0 && rd::<u32>(met + 0x30) != 0;
        ASKED_FOR[1].fetch_add(stops as u64, Relaxed);
        Some(if stops { part as f64 } else { 1.0 })
    }
}
/// How often the physics was asked, how often something stood there, and the nanoseconds that took.
static ASKED_FOR: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The game's camera has worked out where it stands and looks, and written it where the springs take it from.
extern "sysv64" fn camera_written(camera: u64) -> u64 {
    let r = own::camera_written()(camera);
    // (Before the lock, which the thread that hears the mouse waits for.)
    let (room, pushed) = rooms(camera);
    let mut t = TURNS.lock();
    let Some((pending, _)) = title_patches::pending_turn() else { return r };
    // SAFETY: the game's camera, the three sets of parameters it looks at in its updates, and what it writes to.
    let (f, p, to) = unsafe { (|at: u64| rd::<f32>(camera + at) as f64, [0x60u64, 0x20e0, 0x20f8].map(|at| rd::<u64>(camera + at)), rd::<u64>(camera + 0x28)) };
    let taken = std::array::from_fn(|k| t.total[k] - pending[k] as f64);
    // (As the game asks itself at 0x6a58cf before it takes a turn: how fast the player may turn it, a flag that stops him, a time to wait. By whether it took the last turn it was seen only once it had
    // taken one, and the first pictures of every first movement stood still.)
    // SAFETY: as above.
    let (free, comes) = unsafe {
        let flags = rd::<u32>(camera + 0x2430);
        (p[2] != 0 && rd::<f32>(p[2] + 4) != 0.0 && flags & 0x80 == 0 && rd::<f32>(camera + 0x242c) <= 0.0 && drawn(to), flags & 8 != 0)
    };
    let share = if comes { f(0x2594).clamp(0.0, 1.0) } else { 1.0 };
    let mut u = Update { about: [f(0x23c0), f(0x23c4), f(0x23c8)], taken, free: free && !p.contains(&0), up: f(0x2240), yaw: f(0x2244), took: [[1.0; 2]; 2], share, room, pushed, ..Default::default() };
    if !p.contains(&0) {
        // SAFETY: as above.
        let g = |p: u64, at: u64| unsafe { rd::<f32>(p + at) } as f64 * PI / 180.0;
        u.limits = [g(p[0], 0x30).max(g(p[1], 0x2c)), g(p[0], 0x2c).min(f(0x31d8))];
        u.soft = g(p[2], 8);
    }
    // What of the mouse has come in since the last time, and how far it went with that: near its limits, or where something holds it, less than it was asked to.
    if let Some((_, old)) = t.written.filter(|w| w.0 == camera && u.free) {
        u.took = old.took;
        let went = [(u.yaw - old.yaw + PI).rem_euclid(2.0 * PI) - PI, u.up - old.up];
        let by: [f64; 2] = std::array::from_fn(|k| {
            let asked = (u.taken[k] - old.taken[k]) * old.slower(k, u.taken[k] - old.taken[k]);
            let side = (asked < 0.0) as usize;
            if asked != 0.0 {
                let so_far = &mut t.asked[k][side];
                (so_far[0], so_far[1]) = (so_far[0] + asked, so_far[1] + went[k]);
                if so_far[0].abs() > TELLS {
                    // (It moves by itself meanwhile, too: only far less than asked says that something holds it.)
                    let share = (so_far[1] / so_far[0]).clamp(0.0, 1.0);
                    u.took[k][side] = if share > 0.6 { 1.0 } else { share };
                    *so_far = [0.0; 2];
                }
                t.asked[k][1 - side] = [0.0; 2];
            }
            asked * u.took[k][side]
        });
        if by != [0.0; 2] && to != 0 && ON.load(Relaxed) {
            // SAFETY: what the springs keep, which this thread works on next.
            unsafe { turn_springs(to, u.about, by.map(|b| b * u.share)) };
        }
    }
    if LOG.load(Relaxed) {
        // SAFETY: as above.
        let (n, which) = unsafe { (|at: u64| rd::<u32>(camera + at), if to != 0 { rd::<u32>(to + 0x18c) } else { 9 }) };
        crate::info!(
            "turn: the game's camera: yaw {:.3} up {:.3}, has {}, free {free}, takes {:.2?}, limits {:.2?} soft {:.2}; drawn {} flags {:x} {:x} {:x}, waits {:.3}, comes from another {:.3} ({:.3} of {:.3} s); stands at {:.3?}, about {:.3?}",
            u.yaw.to_degrees(), u.up.to_degrees(), u.say(), u.took, u.limits.map(f64::to_degrees), u.soft.to_degrees(), which, n(0x2430), n(0x2440), n(0x2200), f(0x242c),
            f(0x2594), f(0x2598), f(0x259c), [f(0x2370), f(0x2374), f(0x2378)], u.about
        );
    }
    (t.written, t.fresh) = (Some((camera, u)), true);
    r
}

/// Where the springs keep how the camera stands and looks (as a way ahead): what they have come to, and how fast that changes.
const PLACE: [u64; 2] = [0xd0, 0xf0];
const LOOK: [u64; 2] = [0x110, 0x130];
/// Where they find what they are to come to.
const WANTED: u64 = 0xb0;

/// # Safety
/// `s` is what the engine's camera follows by, and nobody else is at it.
unsafe fn turn_springs(s: u64, about: [f64; 3], by: [f64; 2]) {
    // SAFETY: the caller's.
    unsafe {
        let v = |at: u64| rd::<[f32; 3]>(s + at).map(|x| x as f64);
        let set = |at: u64, v: [f64; 3]| wr(s + at, v.map(|x| x as f32));
        let ahead: [f64; 3] = {
            let to = v(WANTED);
            std::array::from_fn(|i| about[i] - to[i])
        };
        let turn = between::turning(ahead, by[0], by[1]);
        let from = v(PLACE[0]);
        let at = turn(std::array::from_fn(|i| from[i] - about[i]));
        set(PLACE[0], std::array::from_fn(|i| about[i] + at[i]));
        for at in [PLACE[1], LOOK[0], LOOK[1]] {
            set(at, turn(v(at)));
        }
    }
}

/// The springs have followed it: this is what is drawn.
extern "sysv64" fn camera_followed(s: u64) -> u64 {
    TURNS.lock().fresh = false;
    let r = own::camera_followed()(s);
    // SAFETY: who has all cameras, as above.
    SCENE.store(!matches!(unsafe { rd::<u32>(s + 0x18c) }, 0 | 3), Relaxed);
    let mut t = TURNS.lock();
    if let Some((_, mut u)) = t.written.filter(|_| t.fresh) {
        // SAFETY: the same.
        u.free &= unsafe { drawn(s) };
        // SAFETY: the engine's camera that is drawn with; it has just been given its place.
        u.eye = unsafe { rd::<[f32; 3]>(rd::<u64>(s + 0x98) + 0xf0) }.map(|x| x as f64);
        if t.updates.len() == 16 {
            t.updates.pop_front();
        }
        t.updates.push_back(u);
        t.fresh = false;
    }
    r
}

fn apart(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
}
/// How far from the game's camera a drawn one may stand and still be it. (By a matrix turned round it is a bit off.)
const NEAR: f64 = 0.05;
/// The last of them that stood there.
fn find(t: &Turns, at: &[f64; 3]) -> Option<Update> {
    let far = |u: &Update| apart(&u.eye, at);
    t.updates.iter().rev().min_by(|a, b| far(a).total_cmp(&far(b))).filter(|u| far(u) < NEAR && u.free && ON.load(Relaxed)).copied()
}

/// The scene is picked by a camera that stands at `at`: how much wider it is to look, left, right, up, down.
pub fn margins(at: &[f64; 3]) -> [f64; 4] {
    let mut t = TURNS.lock();
    let m = if find(&t, at).is_some() { t.lead() } else { [0.0; 4] };
    t.margins = [m, t.margins[0]];
    m
}
/// And how far a picture's eye may be from there then.
pub fn aside(at: &[f64; 3]) -> f64 {
    let t = TURNS.lock();
    find(&t, at).map_or(0.0, |u| (0..4).map(|i| (t.margins[0][i] * u.reach()[1]).min(u.room[i])).fold(ASIDE, f64::max))
}

/// The game's camera that stood at `at`, if it takes the mouse.
pub fn at(at: &[f64; 3]) -> Option<Update> {
    find(&TURNS.lock(), at)
}

/// Where a picture has the mouse that is to go on from `from` to `want`, and the last one of its frame, `more` after it, to `last`, where none may go past `least` and `most`: if the last one can't get
/// where it is to, what can be reached is gone to in even steps.
fn evenly(from: f64, want: f64, last: f64, more: u32, least: f64, most: f64) -> f64 {
    let end = last.clamp(least, most);
    let to = if end != last && (last - from) * (end - from) > 0.0 { from + (end - from) / (more + 1) as f64 } else { want };
    to.clamp(least, most)
}

/// Whether it is the game's own camera at both places, going on: however far a quick hand turned it from one frame to the next, that is no cut. None: at one of them it wasn't that camera.
pub fn goes_on(before: &[f64; 3], now: &[f64; 3]) -> Option<bool> {
    let t = TURNS.lock();
    find(&t, before).zip(find(&t, now)).map(|(a, b)| apart(&a.about, &b.about) < 2.0)
}

/// How far a picture `part` of the way from one update's frame to the next one's, which goes to the card now and is shown at `at`, has to be turned to look where the mouse has it: left,
/// up; how far its eye may go around with that, and how far off it may be at most (`Camera::turned`). `more`: so many of its frame come after it, each `apart` after the one before; `apart` 0: the frame has no other.
pub fn late(before: &Update, now: &Update, part: f64, at: Instant, more: u32, apart: Duration) -> ([f64; 2], [f64; 2]) {
    let mut g = TURNS.lock();
    let t = &mut *g;
    let clock = Instant::now();
    let words = t.words();
    let moment = t.clock.of(clock, at, words);
    let (total, last) = (t.by(moment, clock), t.by(moment + apart * more, clock));
    let m = t.margins;
    let far = now.reach();
    let [l, r, u, d]: [f64; 4] = std::array::from_fn(|i| {
        let open = if apart.is_zero() { m[0][i] } else { m[0][i].min(m[1][i]) };
        open.min(now.room[i] / far[i / 2].max(0.1) + SWING)
    });
    let from = t.shown.filter(|s| at.saturating_duration_since(s.0) < Duration::from_millis(100)).map(|s| s.1);
    let has: [f64; 2] = std::array::from_fn(|k| {
        let (least, most) = (now.taken[k] - [r, d][k], now.taken[k] + [l, u][k]);
        evenly(from.map_or(total[k], |f| f[k]), total[k], last[k], more, least, most)
    });
    t.went = t.shown.map_or(0.0, |s| (has[0] - s.1[0]).hypot(has[1] - s.1[1]));
    t.shown = Some((at, has));
    drop(g);
    *HAD.lock() = Some((clock, has));
    if (0..2).any(|k| (has[k] - total[k]).abs() > 1e-4) {
        COUNTS[1].fetch_add(1, Relaxed);
    }
    COUNTS[0].fetch_add(1, Relaxed);
    // (What the frame itself took is only partly in this picture's camera yet.)
    let by: [f64; 2] = std::array::from_fn(|k| has[k] - now.taken[k]);
    let rest: [f64; 2] = std::array::from_fn(|k| (now.taken[k] - before.taken[k]) * (1.0 - part));
    let (by, rest): ([f64; 2], [f64; 2]) = (std::array::from_fn(|k| by[k] * now.takes(k, by[k])), std::array::from_fn(|k| rest[k] * now.takes(k, rest[k])));
    (std::array::from_fn(|k| by[k] + rest[k]), [along(now, by, rest), if now.pushed { now.reach()[1] } else { f64::MAX }])
}
/// How far the eye may go around with a turn by `by` beyond where the frame has it, and by `rest` which that has and the picture's camera hasn't yet.
fn along(now: &Update, by: [f64; 2], rest: [f64; 2]) -> f64 {
    let far = now.reach();
    let on = |k: usize| (by[k].abs() * far[k]).min(now.room[2 * k + (by[k] < 0.0) as usize]);
    // (What the frame itself has lies between two places of the game's camera. The one before may have been farther off: a third more.)
    on(0).hypot(on(1)) + (rest[0] * far[0]).hypot(rest[1] * far[1]) * 1.33
}

/// How long the blur of a picture is whose view turned by `angle` (radians) since the one before, `since` ago, as a part of what the engine's shutter makes of it; pictures are `each` apart; `lens`: half the
/// picture's width in units of its distance.
///
/// The engine's shutter is open for a part of a thirtieth of a second, which is right for a stick. A hand turns the view several times as fast, and the whole picture was smeared. So what the mouse turns is
/// blurred for the time a picture is shown, and never far. (As in other ports, 2026-12-26.)
pub fn blur(angle: f64, since: Duration, each: Duration, lens: f64) -> f32 {
    let since = since.as_secs_f64().max(1e-4);
    // (By what it did from that picture to this one, or a moment ago: the camera is still on its way after a hand that has just come to rest, and follows the boy more quickly while it is turned. All
    // that was blurred the engine's way until 2026-12-27.)
    let hand = {
        let t = TURNS.lock();
        let lately = t.speed().1;
        (t.went / since).max(lately[0].hypot(lately[1]))
    };
    blurred(angle / since, hand, super::told::shutter() as f64, each.as_secs_f64(), lens)
}
/// The farthest the turning by mouse blurs, in parts of the picture's width.
const FAR: f64 = 0.005;
fn blurred(speed: f64, hand: f64, shutter: f64, each: f64, lens: f64) -> f32 {
    if hand <= 0.0 || speed <= 0.0 {
        return 1.0;
    }
    let short = (each * 30.0).clamp(0.05, 1.0);
    // (The engine's program, `ps_postprocess`, takes the way a point went in units of which the picture is two wide for parts of its width: sixteen samples along all of it.)
    let way = speed / 30.0 * short * shutter * lens;
    let short = short * (FAR / way.max(1e-9)).min(1.0);
    // (What the game's camera does by itself meanwhile keeps its part.)
    (1.0 + (hand / speed).min(1.0) * (short - 1.0)) as f32
}

static HAD: Mutex<Option<(Instant, [f64; 2])>> = Mutex::new(None);
/// Where the picture told last has the mouse, and when it was told so: once.
pub fn had() -> Option<(Instant, [f64; 2])> {
    HAD.lock().take()
}

/// Whether any picture was, or was to be, since this was last told.
pub fn turned() -> bool {
    COUNTS.iter().any(|c| c.load(Relaxed) != 0)
}
pub fn status() -> String {
    let c: [u64; 3] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let a = ASKED_FOR.each_ref().map(|x| x.swap(0, Relaxed));
    format!("{} pictures turned to where the mouse is, {} of them not all the way, {} without a camera of the game's; asked {} times what stands beside the eye, {} times something did, {:.1} us each", c[0], c[1], c[2], a[0], a[1], a[2] as f64 / 1e3 / a[0].max(1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_gets_what_its_frames_have_not() {
        let d = PI / 180.0;
        let u = |taken: f64| Update { taken: [taken, 0.0], free: true, limits: [-60.0 * d, 60.0 * d], soft: 5.0 * d, took: [[1.0; 2]; 2], share: 1.0, eye: [0.0, 0.0, -4.0], room: [4.0; 4], ..Default::default() };
        TURNS.lock().margins = [[10.0 * d; 4]; 2];
        TURNS.lock().total = [30.0 * d, 0.0];
        // The frame before had 10 degrees of the mouse in it, this one 20; the mouse is at 30.
        let (a, b) = (u(10.0 * d), u(20.0 * d));
        let (at, apart) = (Instant::now(), Duration::from_millis(5));
        for part in [0.0, 0.25, 1.0] {
            // (The picture's own camera has 10 + 10 x part.)
            assert!((late(&a, &b, part, at, 0, apart).0[0] - (20.0 - 10.0 * part) * d).abs() < 1e-9);
        }
        // Not much further than the scene was picked for.
        TURNS.lock().total = [45.0 * d, 0.0];
        assert!((late(&a, &b, 1.0, at, 0, apart).0[0] - 10.0 * d).abs() < 1e-9);
        (TURNS.lock().total, TURNS.lock().shown) = ([0.0; 2], None);
    }

    #[test]
    fn what_a_hand_turns_is_blurred_for_a_picture() {
        // At 30 pictures a second as the engine has it, at 150 a fifth of that, as long as it isn't far.
        let (slow, near) = (0.02, |a: f32, b: f64| (a as f64 - b).abs() < 1e-6);
        assert_eq!(blurred(slow, slow, 0.5, 1.0 / 30.0, 1.7), 1.0);
        assert!(near(blurred(slow, slow, 0.5, 1.0 / 150.0, 1.7), 0.2));
        // A quick hand, 400 degrees a second: half a hundredth of the picture's width and no more, however long a picture is shown.
        for each in [1.0 / 30.0, 1.0 / 60.0, 1.0 / 240.0] {
            let part = blurred(7.0, 7.0, 0.5, each, 1.7) as f64;
            assert!((7.0 / 30.0 * part * 0.5 * 1.7 - FAR).abs() < 1e-5, "{each} {part}");
        }
        // Half of the turning is the game's own; all of it.
        assert!(near(blurred(slow, slow / 2.0, 0.5, 1.0 / 150.0, 1.7), 0.6));
        assert_eq!((blurred(2.0, 0.0, 0.5, 1.0 / 150.0, 1.7), blurred(0.0, 1.0, 0.5, 1.0 / 150.0, 1.7)), (1.0, 1.0));
    }

    #[test]
    fn the_eye_goes_around_as_far_as_there_is_room() {
        let stands = |far: f64| Update { eye: [0.0, 0.0, -far], room: [1.0, 0.1, 0.15, 0.15], ..Default::default() };
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
        let u = stands(4.0);
        // To the left there is a metre, to the right hardly any; what the frame itself has is always free.
        assert!(near(along(&u, [0.2, 0.0], [0.0; 2]), 0.8) && near(along(&u, [0.5, 0.0], [0.0; 2]), 1.0) && near(along(&u, [-0.2, 0.0], [0.0; 2]), 0.1));
        assert!(near(along(&u, [0.2, 0.0], [0.3, 0.0]), 0.8 + 1.2 * 1.33));
    }

    #[test]
    fn what_cant_be_reached_is_gone_to_evenly() {
        // From 0 on, 4 a picture to 16, but no further than 8: 2 a picture.
        let mut from = 0.0;
        for i in 1..=4 {
            let to = evenly(from, 4.0 * i as f64, 16.0, 4 - i, -8.0, 8.0);
            assert!((to - 2.0 * i as f64).abs() < 1e-9, "{i}: {to}");
            from = to;
        }
        // Where everything can be reached nothing changes; the last picture's place alone says nothing about where this one may be.
        assert_eq!((evenly(1.0, 2.0, 5.0, 3, -8.0, 8.0), evenly(0.0, -3.0, -3.0, 0, -2.0, 9.0), evenly(5.0, 5.0, 5.0, 0, -2.0, 9.0)), (2.0, -2.0, 5.0));
    }

    #[test]
    fn pictures_that_go_together_turn_evenly() {
        let start = Instant::now();
        let ms = |x: f64| start + Duration::from_secs_f64(x / 1e3);
        let mut c = Clock { ago: 0.0, waits: VecDeque::new(), last: None };
        // Four pictures every 28 ms, handed over within 3 ms of each other, shown 7 ms apart from 8 ms after the first on.
        let mut had = Vec::new();
        for f in 0..200 {
            for i in 0..4 {
                let now = 100.0 + 28.0 * f as f64 + i as f64;
                let at = 108.0 + 28.0 * f as f64 + 7.0 * i as f64;
                had.push((c.of(ms(now), ms(at), 0.001) - start).as_secs_f64() * 1e3);
            }
        }
        let steps: Vec<f64> = had.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(steps.iter().all(|s| *s >= 0.0));
        // (In the long run each step is the 7 ms from picture to picture.)
        assert!(steps[600..].iter().all(|s| (s - 7.0).abs() < 0.3), "{:?}", &steps[780..]);
    }
}
