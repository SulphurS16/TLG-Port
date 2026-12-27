//! What the game does by so much a frame, made so much a time.
//!
//! The game was made for thirty frames a second, and a good part of it takes, keeps or adds a fixed share once a frame: how fast a feather, a blade of
//! grass or a chain that swings slows down, how the camera sets out, how the wind catches a leaf, how a wet coat shows, how long the shutter of the
//! motion blur is open. At 240 frames a second the same share is taken eight times as often, and all of that is a different thing.
//!
//! Three ways to put it right, each keeping the game's own number at thirty frames a second:
//! - `SLOTS`: a number written into the game's program is read from a slot of ours, which each frame gets what it has to be;
//! - `PLACES`: a number the game reads from its own data is changed in the register that holds it, right before or after an instruction;
//! - functions that hand over a whole set of numbers are followed by ours (`own!`).
//!
//! How long a frame is counts by the clock, not by the game's step: in slow motion the console's frames still were a thirtieth of a second apart.
//!
//! Control command: `pretend shares on|off|tell` (`off`: a share a frame, as the game has it).

use crate::native::patch::{own, rd, wr};
use crate::patch::Patcher;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

/// What a number does once a frame.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Goes {
    /// So much of what there is stays.
    Keeps,
    /// So much of the way is gone.
    Takes,
    /// So much is added.
    Adds,
    /// So much a second is added to something that keeps this share of itself each frame.
    Pulls(f32),
    /// The way made in a frame, used as a speed: as long as it would have been in one of the console's.
    Way,
}
use Goes::*;

/// `v`, which a frame of the console's does, for one `k` times as long.
pub fn of(v: f32, goes: Goes, k: f32) -> f32 {
    match goes {
        _ if k == 1.0 || !v.is_finite() => v,
        Keeps => v.max(0.0).powf(k),
        // (All of it stays all of it. More than all of it, or less than nothing, isn't a share.)
        Takes if !(0.0..1.0).contains(&v) => v,
        Takes => 1.0 - (1.0 - v).powf(k),
        Adds => v * k,
        Pulls(keeps) => v * (1.0 - keeps.powf(k)) / ((1.0 - keeps) * k),
        Way => v / k,
    }
}

/// How many times the forces count at something that keeps the share `f` of its speed: v = f (v + dt a) becomes v = f^k (v + dt a x this), so that
/// the small steps add up to the console's one.
pub fn force(f: f32, k: f32) -> f32 {
    if k == 1.0 || !(0.0..0.9999).contains(&f) || f <= 0.0 {
        return 1.0;
    }
    let g = f.powf(k);
    f * (1.0 - g) / ((1.0 - f) * g * k)
}

// --- The frame's length ----------------------------------------------------------------------------------------------------------

/// The frame's length in the console's (1/30 s), as `f32` bits.
static LENGTH: AtomicU32 = AtomicU32::new(0x3f80_0000);
static ON: AtomicBool = AtomicBool::new(true);

/// The frame's length in the console's: 1 at thirty frames a second, 1/8 at 240.
pub fn length() -> f32 {
    f32::from_bits(LENGTH.load(Relaxed))
}

/// How many of the console's frames have gone by with the frame that begins: for what counts them. (At thirty a second one each time.)
static GONE: AtomicU32 = AtomicU32::new(1);
pub fn gone() -> i32 {
    GONE.load(Relaxed) as i32
}
/// The same in quarters of those.
static QUARTERS: AtomicU32 = AtomicU32::new(4);

/// A frame of the game's begins; how long it counts, in seconds.
pub fn begun(seconds: f32) {
    let k = if ON.load(Relaxed) && seconds > 0.0 { (seconds * 30.0).clamp(0.01, 4.0) } else { 1.0 };
    // (As long as one of the console's to a hundredth: the game's own numbers, to the last bit.)
    let k = if (k - 1.0).abs() < 0.01 { 1.0 } else { k };
    LENGTH.store(k.to_bits(), Relaxed);
    static OWED: Mutex<f32> = Mutex::new(0.0);
    let mut owed = OWED.lock();
    *owed += k;
    let n = (*owed + 1e-4).floor();
    *owed -= n;
    GONE.store(n as u32, Relaxed);
    static OWED_QUARTERS: Mutex<f32> = Mutex::new(0.0);
    let mut owed = OWED_QUARTERS.lock();
    *owed += k * 4.0;
    let n = (*owed + 1e-4).floor();
    *owed -= n;
    QUARTERS.store(n as u32, Relaxed);
    for s in FILLED.lock().iter() {
        // SAFETY: our own slots; the game reads them in the frame that follows.
        unsafe { *(s.at as *mut [f32; 4]) = s.own.map(|v| if v == 0.0 { v } else { of(v, s.goes, k) }) };
    }
}

// --- Counted frames ----------------------------------------------------------------------------------------------------------------

own! {
    stick(also): 0x730360, fn(f32, f32, f32, f32, u64, u64, i32, u64, u64, u64), stick;
    swing(also): 0xe68040, fn(f32, u64), swing;
    foresee(also): 0xb4cbc0, fn(u64), foresee;
}

/// The filter of a stick (0x730360, once a frame): how many frames it has been held, held one way and been changing, and the last ten samples of it.
/// The scripts ask for those: whoever runs against a wall for more than ten frames pushes it, five frames without the stick let go of a soldier.
/// So the counters go on by the console's frames, and the samples are a thirtieth of a second apart, but for the newest, which is always this
/// frame's: its speed is worked out from it and the one before, and that is right as it is.
extern "sysv64" fn stick(x: f32, y: f32, size: f32, step: f32, s: u64, a: u64, b: i32, c: u64, d: u64, e: u64) {
    let n = gone();
    // SAFETY: the stick's state, as the game's function is about to use it, and used it.
    unsafe {
        // (These it counts on from, and asks at once.)
        for o in [0x1e0, 0x1e4, 0x1e8, 0x1ec] {
            let v: i32 = rd(s + o);
            if v > 0 {
                wr(s + o, v + n - 1);
            }
        }
        const WAYS: [u64; 4] = [0x1d0, 0x1d4, 0x1d8, 0x1dc];
        let before: [i32; 4] = WAYS.map(|o| rd(s + o));
        own::stick()(x, y, size, step, s, a, b, c, d, e);
        for (o, v) in WAYS.into_iter().zip(before) {
            if v > 0 && rd::<i32>(s + o) == v + 1 {
                wr(s + o, v + n);
            }
        }
        if n == 0 {
            for (o, size) in [(0x08, 16), (0x20, 4), (0x38, 4), (0x50, 4), (0x68, 4), (0x80, 4)] {
                let (p, count): (u64, u32) = (rd(s + o), rd(s + o + 8));
                if p != 0 && (2..64).contains(&count) {
                    std::ptr::copy((p + 2 * size) as *const u8, (p + size) as *mut u8, (count as usize - 2) * size as usize);
                    wr(s + o + 8, count - 1);
                }
            }
        }
    }
}

/// What Trico and his rival foresee (0xb4cbc0, once a frame): where things will be, from the last nine frames. They choose an attack by it, and
/// whether to look after the running boy.
extern "sysv64" fn foresee(o: u64) {
    if gone() >= 1 {
        own::foresee()(o);
    }
}

/// The scripts' engine cleans its memory up for so long in each frame: 50 ns for each KiB there is, 2 ms for 40 MiB. That is a sixteenth of the time on
/// the console and half of it at 240 frames a second. So it gets its part of the time by the clock, and all of the frame's as soon as there is a
/// tenth more in memory than there has to be (scripts that run once a frame leave more behind).
///
/// It goes in steps, and looks at the clock between two of them. Each was a sixteenth of all there is, most of a millisecond while nearly every other task of the frame waits for it: now a
/// 256th (`FINER`).
fn clean(h: &Held, k: f32) {
    const EACH: f32 = 5e-8;
    /// The least there was lately, in KiB.
    static LEAST: AtomicU32 = AtomicU32::new(0);
    let there = h.get(X(0)) / EACH;
    let least = f32::from_bits(LEAST.load(Relaxed));
    // (It creeps up by a part in a hundred within some ten seconds: another place needs more.)
    let least = if least == 0.0 || there < least { there } else { least + (there - least) * (0.002 * k).min(1.0) };
    LEAST.store(least.to_bits(), Relaxed);
    if k < 1.0 && there < least * 1.1 + 1024.0 {
        h.set(X(0), h.get(X(0)) * k);
    }
}

// --- Blends -----------------------------------------------------------------------------------------------------------------------

/// The game's own step of the frame, in seconds.
fn step() -> f32 {
    crate::title_patches::frame_step().unwrap_or(1.0 / 30.0)
}

thread_local! {
    /// How long the blend at hand had run before it began anew.
    static EASED: std::cell::Cell<f32> = const { std::cell::Cell::new(0.0) };
}

/// How far such a blend is after a part `u` of its time (the curve of its node, as the game works it out: two pairs of numbers at `points`).
unsafe fn curve(points: u64, u: f32) -> f32 {
    // SAFETY: the caller's.
    let p: [f32; 4] = unsafe { rd(points) };
    let u = u.clamp(0.0, 1.0);
    let bent = |t: f32, a: f32, b: f32| 3.0 * (1.0 - t) * (t * t * b + (1.0 - t) * t * a) + t * t * t;
    bent(bent(u, p[0], p[2]), p[1], p[3])
}

/// A blend of the animation graphs (0x616ef0 for angles, 0xd2d9e0) begins anew whenever what it follows has changed, and its curve sets out flat. So
/// a direction or a speed that changes with every frame was followed the later, the shorter the frames: 75 ms behind on the console, 250 at 240
/// frames a second. With one that began anew within the last thirtieth of a second it goes on instead as if the console's frame were under way: this
/// frame's part of what that would have gained, and from there the same curve. Returns where from it is now to go, how far, and the time it has run.
unsafe fn eased(value: f32, way: f32, node: u64, step: f32, ran: f32) -> Option<(f32, f32, f32)> {
    let k = length();
    let whole = step / k;
    // SAFETY: the caller's.
    let time: f32 = unsafe { rd(node + 0x34) };
    if k >= 1.0 || !(step > 0.0) || !(time > whole) || ran > whole * 1.01 {
        return None;
    }
    // SAFETY: the caller's.
    let gain = unsafe { curve(node + 0x40, whole / time) }.clamp(0.0, 0.99);
    let left = way * (1.0 - gain).powf(k);
    Some((value + way - left - left * gain / (1.0 - gain), left / (1.0 - gain), whole - step))
}

/// In the blend for angles, where it begins anew: r15 its state (+4 the value, +8 from where, +0x10 how far, +0x14 the time), r12 the node, r14 the
/// graph's step at +0xc; xmm4 how far, xmm2 the time it goes on from.
fn ease_angle(h: &Held, _: f32) {
    let (s, node, graph) = (h.whole(15), h.whole(12), h.whole(14));
    // SAFETY: what the game's function is at work on.
    unsafe {
        if let Some((from, way, ran)) = eased(rd(s + 4), h.get(X(4)), node, rd(graph + 0xc), rd(s + 0x14)) {
            wr(s + 8, from);
            wr(s + 0x10, way);
            h.set(X(2), ran);
        }
    }
}

/// The same in the plain one: r15 its state (+4 the value, +8 what it goes to), r14 the node, r12 the graph; eax from where, xmm1 the time.
fn ease(h: &Held, _: f32) {
    let (s, node, graph) = (h.whole(15), h.whole(14), h.whole(12));
    // SAFETY: as above.
    unsafe {
        let value: f32 = rd(s + 4);
        if let Some((from, _, ran)) = eased(value, rd::<f32>(s + 8) - value, node, rd(graph + 0xc), EASED.get()) {
            h.set(G(0), from);
            h.set(X(1), ran);
        }
    }
}

/// The first of the clip's thirtieths this frame covers (`to`), from the time in the clip (`t`) and the step (`d`).
fn clip_from(h: &Held, t: Reg, d: Reg, to: Reg, k: f32) {
    if k < 1.0 {
        let (t, d) = (h.get(t), h.get(d));
        if t >= 0.0 && d > 0.0 {
            h.set(to, ((t + d - d / k).max(0.0) * 30.0 + 1e-5).floor());
        }
    }
}

/// An animation's expression on Trico's face (0x11800b0): how far it has come goes by time, but every frame that share is laid on what the last one
/// left. So the share itself is kept here, for each face (r10), and the game gets the one that comes to the same after a frame of the console's.
fn face(h: &Held, now: Option<f32>) {
    static HOW_FAR: Mutex<Option<std::collections::HashMap<u64, f32>>> = Mutex::new(None);
    let o = h.whole(10);
    let mut g = HOW_FAR.lock();
    let m = g.get_or_insert_default();
    match now {
        None => {
            // (Nothing there: a new one begins.)
            if let Some(p) = m.get(&o).copied().filter(|_| h.get(X(1)) > 0.0) {
                h.set(X(1), p);
            }
        }
        Some(k) => {
            let (p, time) = (h.get(X(0)), h.get(X(2)));
            if m.len() > 1000 {
                m.clear();
            }
            m.insert(o, p);
            if p < 1.0 && time > 0.0 {
                h.set(X(0), of((p + (step() / k - step()) / (2.0 * time)).min(1.0), Takes, k));
            }
        }
    }
}

/// The boy's own body while he drags something (0xbab6e0). It has a weight then, 130 kg, and what he holds brakes it. The game gives it the whole speed he wants anew once a frame, so the more
/// frames there are the stronger he pulls: a lever on a chain came at 0.37 m/s on the console, 0.52 at 60 frames a second and 0.67 at 240. Here a frame `k` times as long as the console's gives
/// back 2k / (1 + k) of what the thing has taken from it: against anything that brakes evenly he is as fast as there then, and what nothing brakes has its whole speed as before.
fn held_back(h: &Held, k: f32) {
    /// Bodies, the frame they were given a speed in, and which.
    static ASKED: Mutex<Vec<(u64, u64, [f32; 3])>> = Mutex::new(Vec::new());
    const SPEED: u64 = 0x130;
    const AT: [Reg; 3] = [X(0), X(1), X(2)];
    let (body, now) = (h.whole(0), crate::bytime::frames());
    let asked = AT.map(|r| h.get(r));
    let mut l = ASKED.lock();
    l.retain(|x| x.1 + 1 >= now);
    if let Some((_, _, before)) = l.iter().find(|x| x.0 == body && x.1 + 1 == now) {
        // SAFETY: the body the game's next instruction writes to; its speed as the last frame's physics left it.
        let left: [f32; 3] = unsafe { rd(body + SPEED) };
        let back = (2.0 * k / (1.0 + k)).min(1.0);
        for i in 0..3 {
            h.set(AT[i], asked[i] - (before[i] - left[i]) * (1.0 - back));
        }
    }
    l.retain(|x| x.0 != body);
    l.push((body, now, asked));
}

// --- What swings ------------------------------------------------------------------------------------------------------------------

thread_local! {
    /// The share of its speed that what swings on this thread just now keeps (told from within the game's function).
    static FRICTION: std::cell::Cell<f32> = const { std::cell::Cell::new(0.0) };
}

/// What swings on the processor (`SwingExt`, 0xe68040, once a frame for each): the boy's clothes, chains, vines, branches, planted feathers. The
/// game's v = f (v - s way + step x forces), x += step x v keeps the share f of the speed once a frame. For a frame `k` times as long it has to be
/// v = f^k (v - A s way + A step x forces) (`force` is A). The game's own function does exactly that with other numbers going in and coming out: with
/// q = f^k and b = sqrt((1 - q) / ((1 - f) k)), the speeds times q / (f b), s and the step times b before it, the speeds times b after it. What f is only
/// shows within it (it goes by the wind), so the last frame's is taken.
extern "sysv64" fn swing(step: f32, o: u64) {
    swings(step, o);
    if NOTES.load(Relaxed) {
        // SAFETY: the object the game's function has just worked on.
        note_swing(step, o, unsafe { [rd::<[f32; 3]>(o + 0x100), rd::<[f32; 3]>(o + 0x110)] });
    }
}

/// For tests (`pretend swings <seconds> <name>`): how fast what swings is, by half seconds of the game's time, into `swings-<name>.txt` of the run's folder: a line for each thing and half second, the time,
/// the thing (in the order they came), how many frames, its two speeds in the mean of the time and at most. The same scene at other rates has to look alike (`tools/native/clothes.py`).
static NOTES: AtomicBool = AtomicBool::new(false);
struct Notes {
    name: String,
    until: f64,
    /// The game's time since then, by the thing it was told of first in each frame.
    time: f64,
    frame: u64,
    things: std::collections::HashMap<u64, usize>,
    /// By half second and thing: frames, time, speeds times time, the most.
    sums: std::collections::BTreeMap<(u32, usize), (u32, f64, [f64; 2], [f32; 2])>,
}
static NOTED: Mutex<Option<Notes>> = Mutex::new(None);
impl Notes {
    fn write(self) {
        let mut t = String::new();
        for ((half, thing), (frames, time, sums, most)) in &self.sums {
            let mean = sums.map(|s| s / time.max(1e-9));
            t.push_str(&format!("{:.1} {thing} {frames} {:.5} {:.5} {:.5} {:.5}\n", *half as f64 / 2.0, mean[0], mean[1], most[0], most[1]));
        }
        if let Some(d) = crate::run_dir() {
            let f = d.join(format!("swings-{}.txt", self.name));
            let _ = std::fs::write(&f, t);
            crate::info!("shares: {} things that swing noted in {}", self.things.len(), f.display());
        }
    }
}
fn note_swing(step: f32, o: u64, v: [[f32; 3]; 2]) {
    let mut g = NOTED.lock();
    let Some(n) = g.as_mut() else { return };
    let now = crate::bytime::frames();
    if n.frame != now {
        (n.frame, n.time) = (now, n.time + step.max(0.0) as f64);
    }
    if n.time > n.until {
        NOTES.store(false, Relaxed);
        g.take().unwrap().write();
        return;
    }
    let count = n.things.len();
    let thing = *n.things.entry(o).or_insert(count);
    let e = n.sums.entry(((n.time * 2.0) as u32, thing)).or_default();
    let fast = v.map(|v| v.iter().map(|x| x * x).sum::<f32>().sqrt());
    (e.0, e.1) = (e.0 + 1, e.1 + step.max(0.0) as f64);
    for i in 0..2 {
        e.2[i] += (fast[i] * step.max(0.0)) as f64;
        e.3[i] = e.3[i].max(fast[i]);
    }
}
pub fn note_swings(seconds: f64, name: &str) {
    // (`pretend swings 0 x`: what there is by now is enough. Where nothing swings nobody would say so.)
    if let (true, Some(n)) = (seconds <= 0.0, NOTED.lock().take()) {
        NOTES.store(false, Relaxed);
        return n.write();
    }
    *NOTED.lock() = Some(Notes { name: name.to_string(), until: seconds, time: 0.0, frame: 0, things: Default::default(), sums: Default::default() });
    NOTES.store(true, Relaxed);
}

fn swings(step: f32, o: u64) {
    static KNOWN: Mutex<Option<std::collections::HashMap<u64, f32>>> = Mutex::new(None);
    /// Both speeds, a row each; how much the way of what it hangs on counts.
    const SPEEDS: [u64; 6] = [0x100, 0x104, 0x108, 0x110, 0x114, 0x118];
    const WAY: u64 = 0x1a0;
    let k = length();
    if k == 1.0 || !(step > 0.0) {
        return own::swing()(step, o);
    }
    let f = KNOWN.lock().as_ref().and_then(|m| m.get(&o).copied()).unwrap_or(0.0);
    FRICTION.set(0.0);
    if f > 0.01 && f < 0.999 {
        let q = f.powf(k);
        let b = ((1.0 - q) / ((1.0 - f) * k)).sqrt();
        // SAFETY: the object the game's function works on, before and after it.
        unsafe {
            let times = |by: f32| SPEEDS.iter().for_each(|at| wr(o + at, rd::<f32>(o + at) * by));
            times(q / (f * b));
            let way: f32 = rd(o + WAY);
            wr(o + WAY, way * b);
            own::swing()(step * b, o);
            times(b);
            // (It sets this itself for some, the first time.)
            if rd::<f32>(o + WAY) == way * b {
                wr(o + WAY, way);
            }
        }
    } else {
        own::swing()(step, o);
    }
    let now = FRICTION.get();
    if now != f && now > 0.0 {
        let mut g = KNOWN.lock();
        let m = g.get_or_insert_default();
        if m.len() > 20_000 {
            m.clear();
        }
        m.insert(o, now);
    }
}

// --- Numbers in the game's program -----------------------------------------------------------------------------------------------

/// A number in the game's program: the code from..to that reads it, where it lies, what it is, what it does.
struct Slot(u32, u32, u32, f32, Goes);
const SLOTS: &[Slot] = &[
    // The feathers' control: how long a part of Trico's body counts as opened.
    Slot(0x5b0464, 0x5b046c, 0x14ee1ec, 0.85, Keeps),
    // Grass coming and going with the distance.
    Slot(0xe67687, 0xe6768f, 0x14f1d18, 0.2, Takes),
    // Dust and sparks laid along a moving thing's way: from half a piece of it on there is one more.
    Slot(0x9b9b52, 0x9b9b5a, 0x14efe74, 0.5, Adds),
    // The core in the last tower: its colour, the marks of hits on it, its points, its light.
    Slot(0x8ce6c5, 0x8ce6cd, 0x14ef8b0, 0.1, Takes),
    Slot(0x8cedd1, 0x8cedd9, 0x14ef8c8, 0.9, Keeps),
    Slot(0x8ced87, 0x8ced8f, 0x14ef8b4, 0.5, Takes),
    Slot(0x8cedb3, 0x8cedbb, 0x14ef8c4, 0.95, Keeps),
    Slot(0x8cece9, 0x8cecf1, 0x14ef8c4, 0.95, Keeps),
    Slot(0x8cf1f6, 0x8cf1fe, 0x14ef8b0, 0.1, Takes),
    Slot(0x8cf147, 0x8cf14f, 0x14ef8c8, 0.9, Keeps),
    // The boy under water: how fast he turns up and down by the stick, how that dies away; the last of a turn to the side.
    Slot(0xbaf1f1, 0xbaf1f9, 0x14f0ed8, 5.0, Pulls(0.9)),
    Slot(0xbaf37a, 0xbaf382, 0x14f0ef4, 0.9, Keeps),
    Slot(0xbae5f2, 0xbae5fa, 0x14f0ea0, 0.05, Takes),
    // Trico's feet: what is left of the way between where a foot was let go and where it is set, how much each leg carries, how it is drawn to the
    // animated one.
    Slot(0x1167990, 0x1167998, 0x14f4878, 0.85, Keeps),
    Slot(0x115e324, 0x115e32c, 0x152eb00, 0.1, Takes),
    Slot(0x1167ace, 0x1167ad6, 0x14f47ec, 0.1, Takes),
    // Trico getting off a wall: two blends that lose so much a frame.
    Slot(0x11c69b5, 0x11c69bd, 0x14f54c0, -1.0 / 30.0, Adds),
    Slot(0x11c6fd5, 0x11c6fdd, 0x14f54c0, -1.0 / 30.0, Adds),
    // The boy pressed against a wall: how fast he gets to his place, turns to it (what is left of the turn, and what is taken), and back.
    Slot(0x83997a, 0x839982, 0x14ef584, 0.1, Takes),
    Slot(0x839bb8, 0x839bc0, 0x14ef59c, 0.4, Keeps),
    Slot(0x839be1, 0x839be9, 0x14ef590, 0.6, Takes),
    Slot(0x839c85, 0x839c8d, 0x14ef590, 0.6, Takes),
    Slot(0x839e8b, 0x839e93, 0x14ef590, 0.6, Takes),
    // The boy at something he drags or carries, on land and in water; small turns with it (`turn` has the others).
    Slot(0x7fc71b, 0x7fc723, 0x14ef14c, 0.5, Takes),
    Slot(0x7fc529, 0x7fc531, 0x14ef14c, 0.5, Takes),
    Slot(0x8375b4, 0x8375bc, 0x14ef554, 0.25, Takes),
    // Ground that moves under him slower than this in a frame isn't followed.
    Slot(0x8102ab, 0x8102b3, 0x14ef2b4, 0.00005, Adds),
    Slot(0x810645, 0x81064d, 0x14ef2c4, 0.00005, Adds),
    // Trico's posture: a speed, smoothed.
    Slot(0x12ca00d, 0x12ca015, 0x14f7de8, 0.4, Keeps),
    Slot(0x12ca015, 0x12ca01d, 0x14f7dec, 0.6, Takes),
    // The boy hanging: how his grip lies on what he holds, how he turns to an edge.
    Slot(0x102df9d, 0x102dfa5, 0x14f2b3c, 0.2, Takes),
    Slot(0x101d79e, 0x101d7a6, 0x14f2a30, 0.01, Takes),
    // Hands reaching for something, the boy's and the soldiers'.
    Slot(0xfdcd2e, 0xfdcd36, 0x14f2360, 0.5, Keeps),
    Slot(0x1359e1e, 0x1359e26, 0x14f9044, 0.5, Keeps),
    // Trico's face, and the light Trico's.
    Slot(0x1189cab, 0x1189cb3, 0x14f4b44, 0.5, Keeps),
    Slot(0x1427edb, 0x1427ee3, 0x14fa0ac, 0.5, Keeps),
    // What dangles on the boy.
    Slot(0x107969d, 0x10796a5, 0x14f3278, 0.5, Keeps),
    // Fish: how their speeds die away.
    Slot(0x569ecb, 0x569ed3, 0x14edcb8, 0.1, Keeps),
    Slot(0x56a090, 0x56a098, 0x14edcbc, 0.2, Keeps),
    Slot(0x56a0e1, 0x56a0e9, 0x14edcf8, 0.9, Keeps),
    // Soldiers setting out and slowing down.
    Slot(0x4c4e41, 0x4c4e49, 0x14ed020, 0.03, Adds),
    Slot(0x4c5007, 0x4c500f, 0x14ed024, -0.05, Adds),
    // Bats gliding. The letters over the screen while soldiers carry the boy off: how they come and go.
    Slot(0x541134, 0x54113c, 0x14ed834, 0.98, Keeps),
    Slot(0xafa200, 0xafa208, 0x14f0570, -0.05, Adds),
    Slot(0xc2daa6, 0xc2daae, 0x14f142c, 0.99, Keeps),
];

struct Filled {
    at: u64,
    own: [f32; 4],
    goes: Goes,
}
static FILLED: Mutex<Vec<Filled>> = Mutex::new(Vec::new());

// --- Numbers in registers --------------------------------------------------------------------------------------------------------

/// Where a number is held: the lowest of a vector register's, or the lower half of a whole one (in the processor's own numbering).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Reg {
    X(u8),
    G(u8),
    /// The upper half of a whole one.
    H(u8),
}
use Reg::*;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum When {
    Before,
    After,
}
use When::*;

/// The registers at a place.
pub struct Held {
    whole: *mut u64,
    vector: *mut [f32; 8],
}
impl Held {
    fn whole(&self, r: u8) -> u64 {
        // SAFETY: sixteen of them, as `common` put them down.
        unsafe { *self.whole.add(r as usize & 15) }
    }
    fn put(&self, r: u8, v: u64) {
        // SAFETY: as above.
        unsafe { *self.whole.add(r as usize & 15) = v }
    }
    fn get(&self, r: Reg) -> f32 {
        match r {
            // SAFETY: as above.
            X(r) => unsafe { (*self.vector.add(r as usize & 15))[0] },
            G(r) => f32::from_bits(self.whole(r) as u32),
            H(r) => f32::from_bits((self.whole(r) >> 32) as u32),
        }
    }
    fn set(&self, r: Reg, v: f32) {
        let bits = v.to_bits() as u64;
        match r {
            // SAFETY: as above.
            X(r) => unsafe { (*self.vector.add(r as usize & 15))[0] = v },
            G(r) => self.put(r, self.whole(r) & !0xffff_ffff | bits),
            H(r) => self.put(r, self.whole(r) & 0xffff_ffff | bits << 32),
        }
    }
    fn change(&self, r: Reg, goes: Goes, k: f32) {
        self.set(r, of(self.get(r), goes, k));
    }
    /// The first two numbers of a vector register.
    fn both(&self, r: u8, by: f32) {
        // SAFETY: as above.
        unsafe { (&mut *self.vector.add(r as usize & 15))[..2].iter_mut().for_each(|x| *x *= by) }
    }
    /// `r` holds something times a number that lies at a register's address + `off`: as if that number were right for the frame.
    fn times(&self, r: Reg, base: u8, off: u64, goes: Goes, k: f32) {
        // SAFETY: the game's instruction there has just read it.
        let m = unsafe { std::ptr::read_unaligned((self.whole(base) + off) as *const f32) };
        if m != 0.0 {
            self.set(r, self.get(r) * of(m, goes, k) / m);
        }
    }
}

/// What is changed at a place: registers with numbers, or something of its own.
pub enum Change {
    All(&'static [(Reg, Goes)]),
    Own(fn(&Held, f32)),
}
use Change::*;

/// A place in the game's code: the instruction there, and what is changed before or after it.
pub struct Place(pub u32, pub When, pub Change);

const PLACES: &[Place] = &[
    // How many frames each button has been held (the player's sensor, 0x72d170): a tap and a hold are told apart by it. One on the first frame.
    Place(0x72ea11, Before, Own(|h, _| {
        let n = h.whole(0) as i32;
        if n > 1 {
            h.put(0, (n - 1 + gone()) as u32 as u64);
        }
    })),
    // What swings on the processor (`swing`): the share of its speed it keeps, for ours; how fast it is shown.
    Place(0xe69710, After, Own(|h, _| FRICTION.set(h.get(X(3))))),
    Place(0xe6a31b, After, All(&[(X(1), Takes)])),
    // Leaves, plants and pieces of cloth of the places (`VertexCluster`): how fast they come and go. (The rest is in `native::leaves`.)
    Place(0xd7d705, After, Own(|h, k| h.times(X(1), 14, 0x60, Takes, k))),
    // What moves through grass, feathers and leaves pushes them by its way in a frame (`WindSendExt`).
    Place(0xe5662d, Before, All(&[(X(5), Way), (X(6), Way), (X(7), Way), (G(0), Way), (G(1), Way), (G(2), Way)])),
    Place(0xe1aadd, Before, All(&[(X(2), Way), (X(4), Way), (X(6), Way)])),
    // Blood, dirt and water it leaves there, so much a frame; what says so sends them once.
    Place(0xe566e5, Before, Own(|h, k| {
            if h.whole(2) & 0x1000 == 0 {
                [G(0), H(0), G(1)].into_iter().for_each(|r| h.change(r, Adds, k));
            }
        })),
    // The wind on skins, and on what receives it (the boy's head and clothes).
    Place(0xe2d4f9, After, All(&[(X(5), Takes)])),
    Place(0xe2d504, After, All(&[(X(5), Takes)])),
    Place(0xe1b428, After, Own(|h, k| h.times(X(1), 1, 0, Takes, k))),
    // What floats stirs up the water.
    Place(0x8e43b0, Before, All(&[(X(0), Adds)])),
    // The boy under water, turning to the side: how that dies away.
    Place(0xbae3f3, After, Own(|h, k| h.set(X(1), h.get(X(0)) * of(h.get(X(6)), Takes, k)))),
    // Trico's toes and claws, how fast they open and close.
    Place(0x119c48e, After, All(&[(X(2), Takes)])),
    // The boy's weight on Trico's skin and tail while he hangs on, and spears stuck there.
    Place(0x7f03ec, After, All(&[(X(4), Way)])),
    Place(0x7be2f8, After, All(&[(X(1), Adds)])),
    // The boy at something he drags: a turn, half of what is left on either side.
    Place(0x7fc494, Before, Own(|h, k| h.set(X(0), h.get(X(0)) * 2.0 * of(0.5, Keeps, k)))),
    Place(0x7fc4b5, After, Own(|h, k| h.set(X(0), h.get(X(0)) * 2.0 * of(0.5, Takes, k)))),
    // And in water, where it lies flat.
    Place(0x83713d, After, All(&[(X(0), Takes)])),
    // Sliding on Trico's back once the stick is let go.
    Place(0xbafb02, Before, All(&[(X(0), Keeps)])),
    // Steps and stairs: how fast he is lifted. The slope his walk is laid along.
    Place(0x781f79, After, All(&[(X(1), Takes)])),
    Place(0x8102ff, After, All(&[(X(3), Keeps)])),
    // The same slope while he carries something, and on what else gives way under him.
    Place(0x7fc845, After, All(&[(X(3), Keeps)])),
    Place(0x833084, After, All(&[(X(4), Keeps)])),
    // His own body while he drags or pushes something (`held_back`).
    Place(0xbabb70, Before, Own(held_back)),
    Place(0xbabd4f, Before, Own(held_back)),
    // On a chain: how his body comes to hang straight down from his hands, and to its place in the moment he takes hold.
    Place(0x8077e7, After, All(&[(X(0), Takes)])),
    Place(0x8080ad, After, All(&[(X(4), Takes)])),
    // The first fifth of a second in his other states, where he is drawn to his new place by a growing share of the way left. (Most keep where he came from and need none of this.)
    Place(0x7fa5c2, After, All(&[(X(2), Takes)])),
    Place(0x7fa606, After, All(&[(X(0), Takes)])),
    Place(0x7fad72, After, All(&[(X(2), Takes)])),
    Place(0x7fadb0, After, All(&[(X(0), Takes)])),
    Place(0x8130c6, After, All(&[(X(3), Takes)])),
    Place(0x82a890, After, All(&[(X(0), Takes)])),
    Place(0x82d732, After, All(&[(X(0), Takes)])),
    Place(0x838e23, After, All(&[(X(1), Takes)])),
    // Falling: the way of a frame goes by the speed at its end, so the console's long frames fall further. The rest of that is added.
    Place(0x7f8442, After, Own(|h, k| {
            let at = h.whole(14) + 0xf4;
            // SAFETY: the parameters the game's function has in this register.
            let more = h.get(X(7)) * unsafe { rd::<f32>(at) } * (step() / k - step()).max(0.0) / 2.0;
            h.set(X(3), h.get(X(3)) + more);
        })),
    // What dangles on the boy: its forces, and the way to its rest.
    Place(0x1079682, Before, Own(|h, k| [2, 3, 4].into_iter().for_each(|r| h.set(X(r), h.get(X(r)) * force(0.5, k))))),
    Place(0x10797f3, After, All(&[(X(0), Takes)])),
    // Blends of the animation graphs that begin anew with each new input (`ease`).
    Place(0x6170be, Before, Own(ease_angle)),
    Place(0xd2db3a, Before, Own(|h, _| {
            // SAFETY: the node's state, its time.
            EASED.set(unsafe { rd(h.whole(15) + 0x10) });
        })),
    Place(0xd2db51, After, Own(ease)),
    // Events within a clip count for a frame of the console's at least, as there: from a thirtieth of a second before the frame's end on.
    Place(0x60a292, Before, Own(|h, k| clip_from(h, X(1), X(0), X(3), k))),
    Place(0x60a2bf, Before, Own(|h, k| clip_from(h, X(3), X(0), X(5), k))),
    // The light Trico's toes.
    Place(0x143a48e, After, All(&[(X(2), Takes)])),
    // How an animation's expression comes into Trico's face and goes, and into the light Trico's (`face`).
    Place(0x1180fb5, After, Own(|h, _| face(h, None))),
    Place(0x141f1e5, After, Own(|h, _| face(h, None))),
    Place(0x11810a4, Before, Own(|h, k| face(h, Some(k)))),
    Place(0x141f2d4, Before, Own(|h, k| face(h, Some(k)))),
    // The last 25 places of Trico's neck: at most 120 a second of them, so that they reach back far enough.
    Place(0x1145ecd, After, Own(|h, _| {
            if QUARTERS.load(Relaxed) == 0 {
                h.put(6, h.whole(8));
            }
        })),
    // The camera: how the stick's turn sets out, how it dies away, how focus and all else is led to what a place asks for (shares made of the step).
    Place(0x6a5f3d, After, Own(|h, k| h.set(X(0), of((h.get(X(0)) / k).min(1.0), Takes, k)))),
    Place(0x707ca9, After, Own(|h, k| h.set(X(4), of((h.get(X(4)) / k).min(1.0), Takes, k)))),
    Place(0x707da1, After, Own(|h, k| h.set(X(3), of((h.get(X(3)) / k).min(1.0), Takes, k)))),
    Place(0x6a6e48, After, Own(|h, k| h.set(X(0), of((h.get(X(0)) / k).min(1.0), Takes, k)))),
    // The water's edge in the cave hall: its sound goes by how far the water rose in a frame.
    Place(0xc08f97, After, All(&[(X(2), Way)])),
    Place(0xc09adf, After, All(&[(X(7), Way)])),
    // Sounds whose maker is gone are taken away after three hundred frames.
    Place(0xc05e3d, After, Own(|h, _| {
            let n = h.whole(0) as i32;
            if n > 0 {
                h.put(0, h.whole(0) & !0xffff_ffff | (n + gone() - 1).clamp(0, 299) as u64);
            }
        })),
    // The runes of a spell (after a fall, in the opening): sixteen places push them about, each another way with every frame.
    Place(0xc1ed4e, Before, Own(|h, _| h.both(0, gone() as f32))),
    // Bats: a new way is steered in over so many frames.
    Place(0x5400c0, After, All(&[(X(0), Adds)])),
    Place(0x5400c8, After, All(&[(X(1), Adds)])),
    Place(0x5400d0, After, All(&[(X(2), Adds)])),
    Place(0x54009a, Before, Own(|h, _| {
            let at = h.whole(7) + 0x360;
            // SAFETY: the bat's count of frames left, which the game's next instructions count down.
            unsafe { wr(at, rd::<i32>(at) + 1 - gone()) };
        })),
    // The scripts' own cleaning up (`clean`).
    Place(0xd129f3, After, Own(clean)),
    // The blinking light of the core in the last tower.
    Place(0x8cf1d6, Before, All(&[(X(1), Takes)])),
    // The camera's springs: how fast it sets out (0xba2f70 for places, distance and view, 0xba3d90 for directions).
    Place(0xba3862, Before, All(&[(X(3), Takes)])),
    Place(0xba431b, Before, All(&[(X(3), Takes)])),
];

/// How often each place was passed since the last look.
static PASSED: [AtomicU32; 128] = [const { AtomicU32::new(0) }; 128];

/// The one way in for all places: `whole` holds the whole registers in their own order, `vector` the vector registers.
extern "sysv64" fn change(index: u32, whole: *mut u64, vector: *mut [f32; 8]) {
    let p = &PLACES[index as usize];
    PASSED[index as usize].fetch_add(1, Relaxed);
    let k = length();
    if k == 1.0 {
        return;
    }
    let h = Held { whole, vector };
    match p.2 {
        All(l) => l.iter().for_each(|(r, goes)| h.change(*r, *goes, k)),
        Own(f) => f(&h, k),
    }
}

/// Puts all registers down, calls `ours` with eax (the place's number), the whole registers and the vector ones, and takes them up again. On the
/// stack above the return address: the flags, then the red zone of the function it is in.
fn common(at: u64, ours: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let mut a = CodeAssembler::new(64).map_err(|e| e.to_string())?;
    let mut code = || -> Result<(), iced_x86::IcedError> {
        // (r15 first, so that rax lies lowest: the processor's own numbering.)
        for r in [r15, r14, r13, r12, r11, r10, r9, r8, rdi, rsi, rbp, rsp, rbx, rdx, rcx, rax] {
            a.push(r)?;
        }
        a.mov(rbp, rsp)?;
        a.sub(rsp, 16 * 32)?;
        a.and(rsp, -32)?;
        let v = [ymm0, ymm1, ymm2, ymm3, ymm4, ymm5, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11, ymm12, ymm13, ymm14, ymm15];
        for (i, r) in v.iter().enumerate() {
            a.vmovups(ymmword_ptr(rsp + 32 * i as i32), *r)?;
        }
        a.vzeroupper()?;
        a.cld()?;
        // (The place's number is above the return address.)
        a.mov(edi, dword_ptr(rbp + 16 * 8 + 8))?;
        a.mov(rsi, rbp)?;
        a.mov(rdx, rsp)?;
        a.mov(rax, ours)?;
        a.call(rax)?;
        for (i, r) in v.iter().enumerate() {
            a.vmovups(*r, ymmword_ptr(rsp + 32 * i as i32))?;
        }
        a.mov(rsp, rbp)?;
        for r in [rax, rcx, rdx, rbx] {
            a.pop(r)?;
        }
        // (The stack's own is where it is.)
        a.lea(rsp, ptr(rsp + 8))?;
        for r in [rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15] {
            a.pop(r)?;
        }
        a.ret()
    };
    code().map_err(|e| e.to_string())?;
    a.assemble(at).map_err(|e| e.to_string())
}

/// Leads the instruction at `off` through a trampoline that calls `common` with `index` before it or after it.
fn lead(p: &mut Patcher, off: usize, when: When, index: u32, common: u64) -> Result<(), String> {
    use iced_x86::code_asm::*;
    use iced_x86::{Decoder, DecoderOptions, FlowControl};
    let ip = p.base + off as u64;
    let mut dec = Decoder::with_ip(64, &p.image[off..off + 32], ip, DecoderOptions::NONE);
    let (mut moved, mut len) = (Vec::new(), 0);
    while len < 5 {
        let i = dec.decode();
        if i.is_invalid() || i.flow_control() != FlowControl::Next {
            return Err(format!("+{off:#x}: no room for a jump"));
        }
        len += i.len();
        moved.push(i);
    }
    let at = p.next_trampoline();
    let mut a = CodeAssembler::new(64).map_err(|e| e.to_string())?;
    let mut code = || -> Result<(), iced_x86::IcedError> {
        let call = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
            // (Not `sub`: the flags are the game's until they are put away.)
            a.lea(rsp, ptr(rsp - 128))?;
            a.pushfq()?;
            a.push(index as i32)?;
            a.call(common)?;
            a.lea(rsp, ptr(rsp + 8))?;
            a.popfq()?;
            a.lea(rsp, ptr(rsp + 128))
        };
        if when == Before {
            call(&mut a)?;
        }
        for (n, i) in moved.iter().enumerate() {
            a.add_instruction(*i)?;
            if n == 0 && when == After {
                call(&mut a)?;
            }
        }
        a.jmp(ip + len as u64)
    };
    code().map_err(|e| format!("+{off:#x}: {e}"))?;
    let code = a.assemble(at).map_err(|e| format!("+{off:#x}: {e}"))?;
    p.emit_trampoline(&code).ok_or("no room near the game's code")?;
    let way = i32::try_from(at as i64 - (ip as i64 + 5)).map_err(|_| "out of reach")?;
    p.image[off] = 0xE9;
    p.image[off + 1..off + 5].copy_from_slice(&way.to_le_bytes());
    // (Never run: what jumps between them was looked for when the place was chosen.)
    p.image[off + 5..off + len].fill(0xCC);
    Ok(())
}

/// How large a step of the scripts' cleaning up is (`clean`): what is there, shifted right by so many bits. (sar edx, 4)
const FINER: (usize, [u8; 3], u8) = (0xd12a52, [0xC1, 0xFA, 4], 8);

pub fn patch(p: &mut Patcher) {
    static COMMON: AtomicU64 = AtomicU64::new(0);
    if std::env::var("TLG_SHARES").is_ok_and(|v| v == "0") {
        ON.store(false, Relaxed);
    }
    match p.image.get_mut(FINER.0..FINER.0 + 3) {
        Some(b) if *b == FINER.1 => b[2] = std::env::var("TLG_CLEAN_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(FINER.2),
        _ => crate::warn!("shares: other code at +{:#x}; left as it is", FINER.0),
    }
    let mut done = 0;
    for &Slot(lo, hi, at, value, goes) in SLOTS {
        let Some(b) = p.image.get(at as usize..at as usize + 16) else { continue };
        let own: [f32; 4] = std::array::from_fn(|i| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()));
        // (Some are the last digit off what they are meant to be.)
        if (own[0] - value).abs() > value.abs() * 1e-6 {
            crate::warn!("shares: +{at:#x} holds {}, not {value}; left as it is", own[0]);
            continue;
        }
        let Some(slot) = p.alloc_data(&own.map(|v| v.to_le_bytes()).concat()) else { return crate::warn!("shares: no room for more") };
        if crate::native::patch::redirect(p, lo, hi, at as u64, slot - p.base) == 0 {
            crate::warn!("shares: +{lo:#x} doesn't read +{at:#x}; left as it is");
            continue;
        }
        // (Only what is one number is changed: the three beside it are there for code that reads four alike.)
        let own = if own.iter().all(|v| *v == own[0]) { own } else { [own[0], 0.0, 0.0, 0.0] };
        FILLED.lock().push(Filled { at: slot, own, goes });
        done += 1;
    }
    if let Err(e) = crate::native::patch::install(p, &[table()]) {
        return crate::warn!("shares: {e}");
    }
    let made = common(p.next_trampoline(), change as *const () as usize as u64).and_then(|c| p.emit_trampoline(&c).ok_or("no room near the game's code".into()));
    match made {
        Ok(at) => COMMON.store(at, Relaxed),
        Err(e) => return crate::warn!("shares: {e}"),
    }
    for (i, r) in PLACES.iter().enumerate() {
        let off = r.0 as usize;
        if !crate::native::patch::stands(p, r.0) {
            crate::warn!("shares: other code at +{off:#x}; left as it is");
            continue;
        }
        match lead(p, off, r.1, i as u32, COMMON.load(Relaxed)) {
            Ok(()) => done += 1,
            Err(e) => crate::warn!("shares: {e}; left as it is"),
        }
    }
    crate::info!("shares: {done} of {} numbers a frame made numbers a time", SLOTS.len() + PLACES.len());
}

pub fn command(s: &str) -> Result<(), String> {
    match s {
        "on" | "off" => {
            ON.store(s == "on", Relaxed);
            crate::info!("shares: {}", if s == "on" { "by time" } else { "a frame, as the game has them" });
        }
        "tell" => {
            let l: Vec<String> = PLACES.iter().zip(&PASSED).map(|(p, n)| (p, n.swap(0, Relaxed))).map(|(p, n)| format!("+{:x} {n}", p.0)).collect();
            crate::info!("shares: a frame is {:.4} of the console's; passed: {}", length(), l.join(", "));
        }
        _ => return Err("pretend shares on|off|tell".into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_add_up() {
        for k in [1.0f32 / 15.0, 0.125, 0.25, 0.5, 1.7] {
            // What is left after as many frames as make one of the console's.
            let n = 1.0 / k;
            assert!((of(0.9, Keeps, k).powf(n) - 0.9).abs() < 1e-4);
            assert!((1.0 - (1.0 - of(0.03, Takes, k)).powf(n) - 0.03).abs() < 1e-4);
            assert_eq!(of(1.0, Takes, k), 1.0);
        }
        // v = f (v + dt a), eight small steps for one.
        let (f, k, dt, a) = (0.9f32, 0.125f32, 1.0f32 / 30.0, 7.0f32);
        let big = f * (2.0 + dt * a);
        let mut v = 2.0f32;
        for _ in 0..8 {
            v = f.powf(k) * (v + dt * k * a * force(f, k));
        }
        assert!((v - big).abs() < 1e-3, "{v} {big}");
    }

    /// Code of the game's kind is led through `common`: the number changes, everything else stays.
    #[test]
    fn registers_stay() {
        use iced_x86::code_asm::*;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        static SEEN: Mutex<Option<(u32, [u64; 16], [f32; 8])>> = Mutex::new(None);
        extern "sysv64" fn ours(index: u32, whole: *mut u64, vector: *mut [f32; 8]) {
            // SAFETY: as `common` puts them down.
            unsafe {
                *SEEN.lock() = Some((index, std::array::from_fn(|i| *whole.add(i)), *vector.add(3)));
                (*vector.add(3))[0] = 42.0;
                *whole.add(7) = 77;
            }
        }
        const SIZE: usize = 0x20000;
        // SAFETY: memory of the test's own, for code.
        let m = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as u64;
        assert!(m != 0);
        let image = unsafe { std::slice::from_raw_parts_mut(m as *mut u8, 0x1000) };
        let tramp = unsafe { std::slice::from_raw_parts_mut((m + 0x1000) as *mut u8, SIZE - 0x1000) };
        // fn(out): fills registers, passes the place, writes them down.
        let mut a = CodeAssembler::new(64).unwrap();
        let mut constant = a.create_label();
        a.push(rbx).unwrap();
        a.push(rdi).unwrap();
        for (i, r) in [rax, rcx, rdx, rbx, rsi, r8, r9, r10, r11].iter().enumerate() {
            a.mov(*r, 0x1000 + i as i64).unwrap();
        }
        a.vmovups(ymm3, ymmword_ptr(constant)).unwrap();
        a.vmovups(ymm7, ymmword_ptr(constant)).unwrap();
        a.mov(qword_ptr(rsp - 8), 0x55).unwrap();
        a.stc().unwrap();
        let mut place = a.create_label();
        a.set_label(&mut place).unwrap();
        // (Four bytes, then three: both are moved. The flags go through.)
        a.vaddss(xmm5, xmm3, xmm3).unwrap();
        a.lea(rdx, ptr(rdx + 1)).unwrap();
        a.setc(al).unwrap();
        a.mov(rcx, qword_ptr(rsp - 8)).unwrap();
        a.mov(r11, rdi).unwrap();
        a.pop(rdi).unwrap();
        for (i, r) in [rax, rcx, rdx, rbx, rsi, r8, r9, r10, r11].iter().enumerate() {
            a.mov(qword_ptr(rdi + 8 * i as i32), *r).unwrap();
        }
        a.vmovups(ymmword_ptr(rdi + 0x80), ymm3).unwrap();
        a.vmovups(ymmword_ptr(rdi + 0xa0), ymm7).unwrap();
        a.vmovups(ymmword_ptr(rdi + 0xc0), ymm5).unwrap();
        a.pop(rbx).unwrap();
        a.vzeroupper().unwrap();
        a.ret().unwrap();
        a.set_label(&mut constant).unwrap();
        let bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        a.db(&bytes).unwrap();
        let r = a.assemble_options(m, iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
        let off = (r.label_ip(&place).unwrap() - m) as usize;
        image[..r.inner.code_buffer.len()].copy_from_slice(&r.inner.code_buffer);
        for when in [After, Before] {
            let mut p = Patcher { image: &mut *image, base: m, tls_slot_disp: 0, tramp_base: m + 0x1000, tramp: &mut *tramp, tramp_used: 0, data_used: 0 };
            p.image[..r.inner.code_buffer.len()].copy_from_slice(&r.inner.code_buffer);
            let c = common(p.next_trampoline(), ours as *const () as usize as u64).unwrap();
            let at = p.emit_trampoline(&c).unwrap();
            lead(&mut p, off, when, 9, at).unwrap();
            #[repr(align(32))]
            struct Out([u64; 32]);
            let mut out = Out([0; 32]);
            // SAFETY: the code just made.
            unsafe {
                let f: extern "sysv64" fn(*mut u64) = std::mem::transmute(m);
                f(out.0.as_mut_ptr());
            }
            let seen = SEEN.lock().take().unwrap();
            assert_eq!(seen.0, 9);
            assert_eq!((seen.1[0], seen.1[1], seen.1[2], seen.1[3], seen.1[6], seen.1[8]), (0x1000, 0x1001, 0x1002, 0x1003, 0x1004, 0x1005));
            assert_eq!(seen.2, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
            // (al: the carry that was set before; rcx: what lay in the red zone; rdx: counted on by the second moved instruction.)
            assert_eq!(out.0[..9], [0x1001, 0x55, 0x1003, 0x1003, 0x1004, 0x1005, 0x1006, 0x1007, 77]);
            let v = |i: usize| -> [f32; 8] { std::array::from_fn(|j| f32::from_bits((out.0[i / 8 + j / 2] >> (j % 2 * 32)) as u32)) };
            assert_eq!(v(0x80), [42.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
            assert_eq!(v(0xa0), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
            assert_eq!(v(0xc0)[0], if when == Before { 84.0 } else { 2.0 });
        }
    }
}
