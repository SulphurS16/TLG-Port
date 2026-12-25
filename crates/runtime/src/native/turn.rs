//! The mouse and the camera: straight into what is drawn, and the newest movement in every picture between two frames.
//!
//! The game's camera takes a turn of the mouse whole at its next update (`title_patches`). But what it comes to isn't what is drawn: the engine has the place and the look of
//! whichever camera is in force follow through two springs (at the end of 0x679e70: critically damped, some 40 a second), made for a stick. A turn was half there after 90 ms and nine tenths of it
//! after 170, until 2026-12-25. So the springs are turned along with the mouse, about the point the camera goes round: nothing of its turn is left to follow, and all else that moves the camera is as
//! smooth as it was.
//!
//! A picture between two frames is drawn from the cameras of both, which are one to two frames old by then. So its camera is turned by what the mouse has done since, right before the picture goes to
//! the card, and as far as the game will turn it at its next update, which near the highest and lowest look is less. The pictures of a frame go to the card one right after the other and are shown an
//! even step apart. So that they turn evenly each has the mouse as it was the same time before the picture is shown (`Clock`), which is as long as the longest of them waits.
//!
//! What a frame draws was picked by what its camera sees (`between::open`). That view is opened wider by the turning to be expected, and no picture is turned further than that: there is
//! never a hole at the picture's edge, at worst the rest of a sudden turn comes with the next frame.
//!
//! Only the game's own camera is turned, and only while it takes the mouse: the drawn camera has to stand where that one stood after one of its last updates.

use super::patch::{own, rd, wr};
use crate::title_patches;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

own! {
    camera_written(also): 0x6a98c0 0x0, fn(u64) -> u64, camera_written;
    camera_followed(also): 0x679e70 0x0, fn(u64) -> u64, camera_followed;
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
}

impl Update {
    pub fn say(&self) -> String {
        format!("{:.3}", self.taken[0].to_degrees())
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
        self.slower(k, v) * self.took[k][(v < 0.0) as usize]
    }
}

struct Turns {
    /// All turning asked for since the start.
    total: [f64; 2],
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
static TURNS: Mutex<Turns> = Mutex::new(Turns { total: [0.0; 2], past: VecDeque::new(), written: None, fresh: false, updates: VecDeque::new(), margins: [[0.0; 4]; 2], clock: Clock { ago: 0.0, waits: VecDeque::new(), last: None } });

impl Turns {
    /// All turning asked for until `t`. Of a moment that is still to come (`now` is it): as fast on as in the last fiftieth of a second.
    fn by(&self, t: Instant, now: Instant) -> [f64; 2] {
        let to_come = t.saturating_duration_since(now).as_secs_f64();
        if to_come == 0.0 {
            return self.until(t);
        }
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
    /// wait longer it may be a little ahead.
    fn of(&mut self, now: Instant, at: Instant) -> Instant {
        let waits = at.saturating_duration_since(now).as_secs_f64();
        let step = self.last.map_or(f64::MAX, |l| at.saturating_duration_since(l.0).as_secs_f64());
        if step > 0.25 {
            self.waits.clear();
        }
        self.waits.push_back((at, waits));
        while self.waits.front().is_some_and(|w| at.saturating_duration_since(w.0).as_secs_f64() > 0.5) {
            self.waits.pop_front();
        }
        let longest = self.waits.iter().fold(0.0, |m, w| w.1.max(m));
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
const MOST: f64 = 25.0 * PI / 180.0;
/// From where the scene is picked to where its last picture goes to the card, in frames, about; the mouse may get faster meanwhile.
const AHEAD: f64 = 3.5;
/// How far the eye itself goes along with a late turn, in metres: nobody has looked what stands there.
pub const ASIDE: f64 = 0.15;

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
    let by = [left as f64, up as f64];
    // (After a rest it begins to turn now, not where it last did.)
    if t.past.back().is_none_or(|p| (now - p.0).as_secs_f64() > 0.02) {
        let rest = (now.checked_sub(Duration::from_millis(1)).unwrap_or(now), t.total);
        t.past.push_back(rest);
    }
    (0..2).for_each(|k| t.total[k] += by[k]);
    let total = t.total;
    t.past.push_back((now, total));
    while t.past.len() > 2 && (now - t.past[1].0).as_secs_f64() > 0.35 {
        t.past.pop_front();
    }
}

/// The game's camera has worked out where it stands and looks, and written it where the springs take it from.
extern "sysv64" fn camera_written(camera: u64) -> u64 {
    let r = own::camera_written()(camera);
    let mut t = TURNS.lock();
    let Some((pending, free)) = title_patches::pending_turn() else { return r };
    // SAFETY: the game's camera, the three sets of parameters it looks at in its updates, and what it writes to.
    let (f, p, to) = unsafe { (|at: u64| rd::<f32>(camera + at) as f64, [0x60u64, 0x20e0, 0x20f8].map(|at| rd::<u64>(camera + at)), rd::<u64>(camera + 0x28)) };
    let taken = std::array::from_fn(|k| t.total[k] - pending[k] as f64);
    let mut u = Update { about: [f(0x23c0), f(0x23c4), f(0x23c8)], taken, free: free && !p.contains(&0), up: f(0x2240), yaw: f(0x2244), took: [[1.0; 2]; 2], ..Default::default() };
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
            // (It moves by itself meanwhile, too: only far less than asked says that something holds it.)
            let share = if asked * went[k] > 0.0 { (went[k] / asked).min(1.0) } else { 0.0 };
            let share = if share > 0.6 { 1.0 } else { share };
            // (So little says nothing.)
            if asked.abs() > 3e-4 {
                u.took[k][(asked < 0.0) as usize] = share;
            }
            asked * share
        });
        if by != [0.0; 2] && to != 0 && ON.load(Relaxed) {
            // SAFETY: what the springs keep, which this thread works on next.
            unsafe { turn_springs(to, u.about, by) };
        }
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
    let mut t = TURNS.lock();
    if let Some((_, mut u)) = t.written.filter(|_| t.fresh) {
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
    let (speed, most) = t.speed();
    // (The mean of the last frames; the console's take a thirtieth of a second.)
    let ahead = (crate::shares::length() as f64 / 30.0).clamp(0.002, 0.1) * AHEAD;
    // (A hand that turns back is as fast again soon.)
    let one = |v: f64, most: f64| (LEAST + (v.max(0.0) + 0.4 * most) * ahead).min(MOST);
    let m = if find(&t, at).is_some() { [one(speed[0], most[0]), one(-speed[0], most[0]), one(speed[1], most[1]), one(-speed[1], most[1])] } else { [0.0; 4] };
    t.margins = [m, t.margins[0]];
    m
}

/// The game's camera that stood at `at`, if it takes the mouse.
pub fn at(at: &[f64; 3]) -> Option<Update> {
    find(&TURNS.lock(), at)
}

/// How far a picture `part` of the way from one update's frame to the next one's, which goes to the card now and is shown at `at`, has to be turned to look where the mouse has it: left,
/// up.
pub fn late(before: &Update, now: &Update, part: f64, at: Instant) -> [f64; 2] {
    let (total, [l, r, u, d]) = {
        let mut t = TURNS.lock();
        let now = Instant::now();
        let moment = t.clock.of(now, at);
        let m = t.margins;
        (t.by(moment, now), std::array::from_fn(|i| m[0][i].min(m[1][i])))
    };
    let mut by: [f64; 2] = std::array::from_fn(|k| total[k] - now.taken[k]);
    let wanted = by;
    by = [(by[0] * now.takes(0, by[0])).clamp(-r, l), (by[1] * now.takes(1, by[1])).clamp(-d, u)];
    if (0..2).any(|k| (by[k] - wanted[k]).abs() > 1e-4) {
        COUNTS[1].fetch_add(1, Relaxed);
    }
    COUNTS[0].fetch_add(1, Relaxed);
    // (What the frame itself took is only partly in this picture's camera yet.)
    let rest: [f64; 2] = std::array::from_fn(|k| (now.taken[k] - before.taken[k]) * (1.0 - part));
    std::array::from_fn(|k| by[k] + rest[k] * now.takes(k, rest[k]))
}

pub fn status() -> String {
    let c: [u64; 3] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    format!("{} pictures turned to where the mouse is, {} of them not all the way, {} without a camera of the game's", c[0], c[1], c[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_gets_what_its_frames_have_not() {
        let d = PI / 180.0;
        let u = |taken: f64| Update { taken: [taken, 0.0], free: true, limits: [-60.0 * d, 60.0 * d], soft: 5.0 * d, took: [[1.0; 2]; 2], ..Default::default() };
        TURNS.lock().margins = [[10.0 * d; 4]; 2];
        TURNS.lock().total = [30.0 * d, 0.0];
        // The frame before had 10 degrees of the mouse in it, this one 20; the mouse is at 30.
        let (a, b) = (u(10.0 * d), u(20.0 * d));
        let at = Instant::now();
        for part in [0.0, 0.25, 1.0] {
            // (The picture's own camera has 10 + 10 x part.)
            assert!((late(&a, &b, part, at)[0] - (20.0 - 10.0 * part) * d).abs() < 1e-9);
        }
        // No further than the scene was picked for.
        TURNS.lock().total = [45.0 * d, 0.0];
        assert!((late(&a, &b, 1.0, at)[0] - 10.0 * d).abs() < 1e-9);
        TURNS.lock().total = [0.0; 2];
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
                had.push((c.of(ms(now), ms(at)) - start).as_secs_f64() * 1e3);
            }
        }
        let steps: Vec<f64> = had.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(steps.iter().all(|s| *s >= 0.0));
        // (In the long run each step is the 7 ms from picture to picture.)
        assert!(steps[600..].iter().all(|s| (s - 7.0).abs() < 0.3), "{:?}", &steps[780..]);
    }
}
