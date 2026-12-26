//! The step the game takes each frame, and the physics' share in it.
//!
//! The game measures how long its last frame took and turns that into the frame's step (0xd16480). While its physics runs, the game itself rounds
//! the step down to whole ticks of 1/360 s, because its physics (0xf84b70) counts them: always two passes, one step of the solver a tick. On the
//! console that is right: 12 ticks a frame. At other rates the ticks come uneven (1, 2, 1, 2 at 240 frames a second), and everything on the screen
//! moves in jerks, however even the frames are.
//!
//! Here the step is what the last frames took on average (`Even`), and the physics takes any length: about as many steps of the solver as there are ticks in it, each as long as it has to be, up to
//! 1/60 s in one pass. A frame of 1/60 s does exactly what the console does twice in its frame, one of 1/30 s exactly what the console does.
//!
//! The solver itself goes by its steps, not by time: how stiff a joint is, how much of what slides is held back. So there are as many of them a second as on the console, 360 (at 240 frames a second one
//! and two in turns, above 360 one a frame), and what each takes back goes by how long it is (`shares`). Without that the boy on a chain swung a third too far at 240 and more than twice as far at 480.
//!
//! Control commands: `pretend ticks whole|any` (`whole`: the game's rounding, with what it leaves out carried over, as the port had it up to 0.8.3), `pretend ticks solver ours|own` (`own`: the nearest
//! number of steps, each taking back what one of the console's does).

use crate::patch::Patcher;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::time::Instant;

// --- How long a frame counts ----------------------------------------------------------------------------------------------------

/// Frames whose lengths go into the mean.
const EVEN: usize = 12;

/// The mean of the last frames, with what the clock and the steps have come apart by given back a tenth a frame: over any second the game goes as
/// far as the clock. (From another port, `bytime.rs` there.)
struct Even {
    last: Option<Instant>,
    lengths: [f64; EVEN],
    n: usize,
    /// Real time that wasn't stepped yet, seconds.
    owed: f64,
}

static STEPS: Mutex<Even> = Mutex::new(Even::new());

impl Even {
    const fn new() -> Even {
        Even { last: None, lengths: [0.0; EVEN], n: 0, owed: 0.0 }
    }

    /// The step for a frame begun `d` seconds after the last.
    fn step(&mut self, d: f64) -> f64 {
        let known = self.n.min(EVEN);
        let mean = self.lengths[..known].iter().sum::<f64>() / known.max(1) as f64;
        // (A break, not a rate: a loading screen, a save, a window moved.)
        if known == 0 || d > mean * 3.0 || d > 0.1 {
            (self.n, self.owed) = (0, 0.0);
            if d <= 0.05 {
                (self.lengths[0], self.n) = (d, 1);
            }
            return d;
        }
        self.lengths[self.n % EVEN] = d;
        self.n += 1;
        let known = self.n.min(EVEN);
        let mean = self.lengths[..known].iter().sum::<f64>() / known as f64;
        self.owed += d;
        let step = whole((mean + (self.owed - mean) * 0.1).clamp(mean * 0.8, mean * 1.2));
        self.owed -= step;
        step
    }
}

/// A step so close to whole ticks of 1/360 s that nobody could tell, at rates people play at, is exactly that: 30, 60, 72, 90, 120. (What it
/// leaves out stays owed.)
fn whole(step: f64) -> f64 {
    let t = (step * 360.0).round();
    if (3.0..=18.0).contains(&t) && (step * 360.0 - t).abs() < 0.006 * t { t / 360.0 } else { step }
}

/// How long the frame that begins now counts; `dt`: how long the last one took by the game's own clock, in seconds.
pub fn begun(dt: f32) -> f32 {
    let mut s = STEPS.lock();
    let now = Instant::now();
    let d = s.last.replace(now).map(|t| (now - t).as_secs_f64());
    // (0: time stands still for the game, as behind the system's screens.)
    if dt <= 0.0 || WHOLE.load(Relaxed) {
        (s.n, s.owed) = (0, 0.0);
        return dt;
    }
    s.step(d.unwrap_or(dt as f64)) as f32
}

// --- The game's step -------------------------------------------------------------------------------------------------------------

/// The game's own rounding instead (`pretend ticks whole`).
static WHOLE: AtomicBool = AtomicBool::new(false);
/// What the rounding left out, as a part of a tick.
static LEFT: AtomicU32 = AtomicU32::new(0);

pub fn command(s: &str) -> Result<(), String> {
    if let Some(w) = s.strip_prefix("solver ") {
        SOLVER_OWN.store(match w { "ours" => false, "own" => true, _ => return Err("pretend ticks solver ours|own".into()) }, Relaxed);
        crate::info!("the physics' solver: {w}");
        return Ok(());
    }
    WHOLE.store(match s { "whole" => true, "any" => false, _ => return Err("pretend ticks whole|any".into()) }, Relaxed);
    LEFT.store(0, Relaxed);
    crate::info!("the game's step: {}", if WHOLE.load(Relaxed) { "whole ticks of 1/360 s" } else { "any length" });
    Ok(())
}

/// The world step's rounding in the game's frame step (after a snap to 1/30 s and a filter: floor(t x 360 + 0.1) / 360 into the world's +39c and
/// the application's +19c).
const ROUND_SITE: usize = 0xd1664a;
const ROUND_BYTES: [u8; 30] = [
    0xC5, 0xFA, 0x59, 0x05, 0xBE, 0xB1, 0x7D, 0x00, // vmulss xmm0,xmm0,[14F1810h] (360)
    0xC5, 0xFA, 0x58, 0x05, 0xBA, 0xB1, 0x7D, 0x00, // vaddss xmm0,xmm0,[14F1814h] (0.1)
    0xC4, 0xE3, 0x79, 0x0A, 0xC0, 0x09, // vroundss xmm0,xmm0,xmm0,9 (floor)
    0xC5, 0xFA, 0x59, 0x05, 0xB0, 0xB1, 0x7D, 0x00, // vmulss xmm0,xmm0,[14F1818h] (1/360)
];
/// The application's step before the physics' rounding, and the game's speed (1 unless slowed).
const APP_STEP: u64 = 0x19c;
const APP_SPEED: u64 = 0x1b8;
/// The world's filtered step and the filter's own speed.
const FILTERED: u64 = 0x3a0;

/// The step of the frame that begins, in the place of the game's rounding.
extern "sysv64" fn taken(app: u64, world: u64, filtered: f32) -> f32 {
    // SAFETY: the two objects the game's function is at work on.
    let (asked, speed) = unsafe { (*((app + APP_STEP) as *const f32), *((app + APP_SPEED) as *const f32)) };
    let whole = WHOLE.load(Relaxed);
    let mut step = if whole { filtered } else { asked };
    // Slowed by a speed s, the console's step of s/30 is rounded down to floor(12 s + 0.1) ticks a frame: its slow motion is that much slower than
    // the scripts ask for (0.1: 1/12), and players know it so. The same here, at any rate.
    if speed > 0.0 && speed < 1.0 {
        step *= (12.0 * speed + 0.1).floor() / (12.0 * speed);
    }
    if whole {
        let ticks = step * 360.0 + f32::from_bits(LEFT.load(Relaxed));
        let n = (ticks + 0.001).floor();
        LEFT.store((ticks - n).to_bits(), Relaxed);
        return n / 360.0;
    }
    // (The filter has nothing to do: it begins with this if the rounding comes back.)
    // SAFETY: as above.
    unsafe { *((world + FILTERED) as *mut [f32; 2]) = [step, 0.0] };
    step
}

// --- The physics' passes ---------------------------------------------------------------------------------------------------------

/// In the physics' step (0xf84b70): `vmovss xmm0, [r14+39Ch]`, the beginning of its count of ticks; where it goes on with ebx = steps of the solver
/// in the first pass and r15d = in both.
const COUNT_SITE: usize = 0xf84c46;
const COUNT_BYTES: [u8; 9] = [0xC4, 0xC1, 0x7A, 0x10, 0x86, 0x9C, 0x03, 0x00, 0x00];
const COUNTED: u64 = 0xf84c83;
/// After the first pass: `vmovss [r12+5Ch], xmm0`; r15d + ebx are the second's steps. And past the second.
const SECOND_SITE: usize = 0xf84d87;
const SECOND_BYTES: [u8; 7] = [0xC4, 0xC1, 0x7A, 0x11, 0x44, 0x24, 0x5C];
const PAST_SECOND: u64 = 0xf84e91;
/// The function, and its own two constants for one step of the solver: a second in ticks, a tick in seconds.
const PHYSICS: std::ops::Range<u32> = 0xf84b70..0xf85180;
const A_SECOND: u64 = 0x14f1f2c;
const A_TICK: u64 = 0x14f1f38;

/// How long a step of the solver is in the frame's physics, and how many there are in a second: slots the physics reads instead of its constants.
static LENGTH: AtomicU64 = AtomicU64::new(0);

/// How the physics takes `step` seconds: the steps of its solver in the first pass, in the second, and how long each is.
fn passes(step: f32) -> (u32, u32, f32) {
    let ticks = step * 360.0;
    if WHOLE.load(Relaxed) {
        let n = (ticks + 0.1).floor();
        let first = (n * 0.5).round();
        return (first as u32, (n - first) as u32, 1.0 / 360.0);
    }
    let n = if SOLVER_OWN.load(Relaxed) { ticks.round().max(1.0) } else { in_turns(ticks) };
    // (Up to 1/60 s one pass, as long as one of the console's two.)
    let first = if step <= 1.02 / 60.0 { n } else { (n * 0.5).round() };
    (first as u32, (n - first) as u32, step / n)
}

/// How many steps of the solver a frame of so many ticks has: whole ones, but as many over several frames as there are ticks in them.
fn in_turns(ticks: f32) -> f32 {
    /// Steps still owed; less than none: taken ahead.
    static OWED: AtomicU32 = AtomicU32::new(0);
    let owed = f32::from_bits(OWED.load(Relaxed)) + ticks;
    // (The little more: halves that are a hair short go up all the same.)
    let n = (owed + 1e-3).round().max(1.0);
    OWED.store((owed - n).clamp(-0.5, 0.5).to_bits(), Relaxed);
    n
}

/// `pretend ticks solver own`.
static SOLVER_OWN: AtomicBool = AtomicBool::new(false);
/// What the solver takes back in one of its steps: the share of a joint's error, and of what a contact slid (`hknpSolverInfo`, at +0x390 of the library's world). One step of the console's is 1/360 s long.
const TAKES: [f32; 2] = [0.6, 0.3];
/// Where they stand, each of them itself and what one is divided by it.
const SOLVER: u64 = 0x390;

/// The solver takes steps of `length` seconds from here on.
///
/// # Safety
/// `world` is the library's.
unsafe fn shares(world: u64, length: f32) {
    let k = if SOLVER_OWN.load(Relaxed) { 1.0 } else { length * 360.0 };
    let [joint, slid] = TAKES.map(|t| if (k - 1.0).abs() < 1e-3 { t } else { 1.0 - (1.0 - t).powf(k) });
    let put = |at: u64, v: f32| unsafe { *((world + SOLVER + at) as *mut f32) = v };
    put(0, joint);
    put(4, slid);
    for i in 0..3 {
        put(0xf0 + i * 4, joint);
        put(0x100 + i * 4, 1.0 / joint);
    }
    put(0x130, 1.0 / joint);
    put(0x134, joint);
    put(0x138, 1.0 / slid);
    put(0x13c, slid);
    let a = STRENGTH.load(Relaxed);
    if a != 0 {
        // SAFETY: our slots beside the game's program.
        unsafe { *(a as *mut [f32; 4]) = [k; 4] };
    }
}

/// Where the library takes the strongest twist and pull of a joint, which it holds against one step of its solver, however long that is (0xc8710, `hkpSetupStabilizationAtom`: `vbroadcastss xmm4, [r12+8]` and
/// `xmm0, [r12+4]`). Most joints have none, but what brakes a chain that is pulled out of a wall is one that gives way (13.2 kg m/s a step): it braked a quarter stronger at 450 frames a second, and at 600 the
/// boy couldn't pull it any more.
const STRENGTHS: [(usize, [u8; 7]); 2] = [(0xca438, [0xC4, 0xC2, 0x79, 0x18, 0x64, 0x24, 0x08]), (0xca450, [0xC4, 0xC2, 0x79, 0x18, 0x44, 0x24, 0x04])];
/// Four times how long a step is in the console's: a slot the library multiplies them by.
static STRENGTH: AtomicU64 = AtomicU64::new(0);

/// The first pass's steps in the lower half, all in the upper one.
extern "sysv64" fn counted(step: f32, world: u64) -> u64 {
    let (first, second, length) = passes(step);
    // SAFETY: the library's world, about to be stepped.
    unsafe { shares(world, length) };
    crate::native::resting::passes(first as f32 * length, second as f32 * length);
    let a = LENGTH.load(Relaxed);
    if a != 0 {
        // SAFETY: our slots beside the game's program.
        unsafe { *(a as *mut [f32; 2]) = [length, 1.0 / length] };
    }
    first as u64 | ((first + second) as u64) << 32
}

pub fn patch(p: &mut Patcher) -> Result<(), String> {
    use iced_x86::code_asm::*;
    let same = |p: &Patcher, off: usize, b: &[u8]| p.image.get(off..off + b.len()) == Some(b);
    for (off, b) in [(ROUND_SITE, &ROUND_BYTES[..]), (COUNT_SITE, &COUNT_BYTES[..]), (SECOND_SITE, &SECOND_BYTES[..]), (A_SECOND as usize, &360.0f32.to_le_bytes()[..]), (A_TICK as usize, &(1.0f32 / 360.0).to_le_bytes()[..])] {
        if !same(p, off, b) {
            return Err(format!("unexpected code at +{off:#x} (not update 01.03?)"));
        }
    }
    let base = p.base;
    let length = p.alloc_data(&[1.0f32 / 360.0, 360.0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).ok_or("no room for its numbers")?;
    LENGTH.store(length, Relaxed);
    for (from, to, n) in [(A_TICK, length - base, 2), (A_SECOND, length - base + 4, 3)] {
        let found = crate::native::patch::redirect(p, PHYSICS.start, PHYSICS.end, from, to);
        if found != n {
            return Err(format!("the physics names +{from:#x} {found} times, not {n}"));
        }
    }
    let strength = p.alloc_data(&[1.0f32; 4].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).ok_or("no room for its numbers")?;
    STRENGTH.store(strength, Relaxed);
    for (n, (at, bytes)) in STRENGTHS.into_iter().enumerate() {
        p.detour(at, &bytes, |a, ins| {
            let r = [xmm4, xmm0][n];
            a.add_instruction(*ins)?;
            a.push(rax)?;
            a.mov(rax, strength)?;
            a.vmulps(r, r, xmmword_ptr(rax))?;
            a.pop(rax)?;
            a.jmp(base + (at + bytes.len()) as u64)
        })?;
    }
    p.detour(COUNT_SITE, &COUNT_BYTES, |a, ins| {
        // (The game calls roundf right here: nothing but what a call keeps is in use, and the stack is as calls want it.)
        a.add_instruction(*ins)?;
        a.mov(rdi, r13)?;
        a.mov(rax, counted as *const () as usize as u64)?;
        a.call(rax)?;
        a.mov(ebx, eax)?;
        a.shr(rax, 32)?;
        a.mov(r15d, eax)?;
        a.jmp(base + COUNTED)
    })?;
    p.detour(SECOND_SITE, &SECOND_BYTES, |a, ins| {
        let mut second = a.create_label();
        a.add_instruction(*ins)?;
        a.mov(eax, r15d)?;
        a.add(eax, ebx)?;
        a.jne(second)?;
        a.jmp(base + PAST_SECOND)?;
        a.set_label(&mut second)?;
        // (Whether the second one counts for what is at rest.)
        a.mov(rax, crate::native::resting::COUNTS.as_ptr() as u64)?;
        a.shr(word_ptr(rax), 8)?;
        a.jmp(base + (SECOND_SITE + SECOND_BYTES.len()) as u64)
    })?;
    p.detour(ROUND_SITE, &ROUND_BYTES[..8], |a, _| {
        // (xmm0: the filtered step, rdi: the application, rax: the world. The rest is written before it is read again, the stack below too; a
        // function without a frame of its own: 8 bytes off what calls want.)
        a.push(rax)?;
        a.push(rdi)?;
        a.sub(rsp, 8)?;
        a.mov(rsi, rax)?;
        a.mov(rax, taken as *const () as usize as u64)?;
        a.call(rax)?;
        a.add(rsp, 8)?;
        a.pop(rdi)?;
        a.pop(rax)?;
        a.jmp(base + (ROUND_SITE + ROUND_BYTES.len()) as u64)
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_are_even_and_keep_time() {
        let mut e = Even::new();
        let (mut clock, mut gone, mut before, mut most) = (0.0, 0.0, 0.0, 0.0f64);
        for i in 0..2000 {
            let d = if i % 2 == 0 { 0.0035 } else { 0.0061 };
            clock += d;
            let s = e.step(d);
            gone += s;
            if i > 40 {
                most = most.max((s - before).abs());
            }
            before = s;
        }
        assert!(most < 0.0005, "{most}");
        assert!((clock - gone).abs() < 0.01, "{clock} {gone}");
    }

    #[test]
    fn steady_rates_give_whole_ticks() {
        let mut e = Even::new();
        let (mut clock, mut gone, mut whole) = (0.0, 0.0, 0);
        for i in 0..6000 {
            // (59.94 pictures a second, off by up to 0.2 ms.)
            let d = 1.0 / 59.94 + [0.0002, -0.0002, 0.0001, -0.0001][i % 4];
            clock += d;
            let s = e.step(d);
            gone += s;
            whole += (s == 6.0 / 360.0) as i32;
        }
        assert!(whole > 4000, "{whole}");
        assert!((clock - gone).abs() < 0.004, "{clock} {gone}");
    }

    #[test]
    fn a_break_begins_anew() {
        let mut e = Even::new();
        for _ in 0..50 {
            e.step(0.004);
        }
        assert_eq!(e.step(0.3), 0.3);
        assert_eq!(e.step(0.02), 0.02);
        assert!((e.step(0.004) - 0.004).abs() < 0.0141);
    }

    #[test]
    fn the_console_takes_two_passes_of_six() {
        assert_eq!(passes(1.0 / 30.0).0, 6);
        assert_eq!(passes(1.0 / 30.0).1, 6);
        let (a, b, l) = passes(1.0 / 60.0);
        assert_eq!((a, b), (6, 0));
        assert!((l - 1.0 / 360.0).abs() < 1e-7);
        for rate in [450.0f32, 250.0, 240.0, 165.0, 144.0, 100.0, 50.0, 40.0, 25.0, 20.0] {
            let mut n = 0;
            for _ in 0..(rate * 10.0) as u32 {
                let (a, b, l) = passes(1.0 / rate);
                assert!(((a + b) as f32 * l * rate - 1.0).abs() < 1e-4, "{rate}");
                assert!(l < 2.0 / 360.0, "{rate} {l}");
                n += a + b;
            }
            // (One a frame at least.)
            let want = 3600.0f32.max(rate * 10.0);
            assert!((n as f32 - want).abs() <= 2.0, "{rate}: {n} in ten seconds");
        }
    }
}
