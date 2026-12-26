//! The game's own time: how long it is told that a frame lasts, and what finds and mends the things that go by the frame instead.
//!
//! Each frame the game measures how long the last one took and hands that to its application object (0xd16480), which keeps it to 1/20 s at most and
//! makes the frame's step of it (`steps`). A detour there asks `begun` first. For tests the game can be told any length
//! (`pretend`): the same scene then plays by its own clock at 30 and at 450 frames a second, however long the frames really take, and whatever
//! differs goes by the frame. (The method is from another port, `crates/runtime/src/bytime.rs` there.)
//!
//! Control commands: `pretend <rate>` (0 ends it), `pretend jitter <rate> <rate>...` (frames of these rates in turns), `pretend play <file>`
//! (`playing`), `pretend track <seconds> <name> [<of>,<of>...]` (`track`), `pretend steps <low> <high>` (every number in memory that grows steadily, at both
//! rates).

use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};

/// What the game is told: frames of these lengths in turns, in seconds.
static TOLD: Mutex<(Vec<f64>, usize)> = Mutex::new((Vec::new(), 0));
static TELLS: AtomicBool = AtomicBool::new(false);
/// The game's application object, once it has begun a frame.
static APP: AtomicU64 = AtomicU64::new(0);
/// Frames begun.
static FRAMES: AtomicU64 = AtomicU64::new(0);
/// Seconds of the game's time gone by, all steps together (as `f64` bits).
static GONE: AtomicU64 = AtomicU64::new(0);

/// The application object, 0 before the game's first frame.
pub fn app() -> u64 {
    APP.load(Relaxed)
}
pub fn frames() -> u64 {
    FRAMES.load(Relaxed)
}
pub fn gone() -> f64 {
    f64::from_bits(GONE.load(Relaxed))
}

/// The game begins a frame: `time` is its clock, `dt` how long the last frame took, in seconds. Returns both as they are to be taken, the length
/// in the upper half.
pub extern "sysv64" fn begun(app: u64, time: f32, dt: f32) -> u64 {
    /// The clock while the game is told lengths: it goes on from where it was.
    static CLOCK: Mutex<Option<f64>> = Mutex::new(None);
    APP.store(app, Relaxed);
    // (What the frame before took of it: written by the function this comes before.)
    let last = crate::title_patches::frame_step().unwrap_or(0.0).clamp(0.0, 1.0) as f64;
    GONE.store((gone() + last).to_bits(), Relaxed);
    FRAMES.fetch_add(1, Relaxed);
    let (time, dt) = if TELLS.load(Relaxed) {
        let mut g = TOLD.lock();
        let n = g.0.len().max(1);
        let d = g.0.get(g.1 % n).copied().unwrap_or(1.0 / 30.0);
        g.1 = (g.1 + 1) % n;
        let mut c = CLOCK.lock();
        let t = c.unwrap_or(time as f64) + d;
        *c = Some(t);
        (t as f32, d as f32)
    } else {
        *CLOCK.lock() = None;
        (time, crate::steps::begun(dt))
    };
    crate::shares::begun(dt);
    if ACTIVE.load(Relaxed) {
        frame(last as f32);
    }
    time.to_bits() as u64 | (dt.to_bits() as u64) << 32
}

/// Something looks at every frame (a track, played commands, a search).
static ACTIVE: AtomicBool = AtomicBool::new(false);
pub fn wake() {
    ACTIVE.store(true, Relaxed);
}

/// Told rates (frames a second) in turns; none: the measured lengths again.
pub fn pretend(rates: &[f64]) {
    let l: Vec<f64> = rates.iter().filter(|r| **r > 0.0).map(|r| 1.0 / r).collect();
    crate::info!("by time: the game is told {}", if l.is_empty() { "how long its frames take".into() } else { format!("frames of {}", l.iter().map(|d| format!("{:.3} ms", d * 1e3)).collect::<Vec<_>>().join(", ")) });
    let on = !l.is_empty();
    *TOLD.lock() = (l, 0);
    TELLS.store(on, Relaxed);
}

pub fn command(a: &[&str]) -> Result<(), String> {
    let n = |s: &str| s.parse::<f64>().map_err(|_| format!("{s}: a rate"));
    match a {
        ["play", file] => crate::playing::play(file)?,
        ["track", seconds, name] => crate::track::start(n(seconds)?, name, None)?,
        ["track", seconds, name, of] => crate::track::start(n(seconds)?, name, Some(of))?,
        ["who"] => crate::track::who(),
        ["ticks", how] => crate::steps::command(how)?,
        ["ticks", a, b] => crate::steps::command(&format!("{a} {b}"))?,
        ["shares", how] => crate::shares::command(how)?,
        ["swings", seconds, name] => crate::shares::note_swings(n(seconds)?, name),
        ["rests", how @ ..] => crate::native::resting::command(how)?,
        ["steps", low, high] => search(n(low)? as u32, n(high)? as u32),
        ["jitter", l @ ..] if !l.is_empty() => pretend(&l.iter().map(|s| n(s)).collect::<Result<Vec<_>, _>>()?),
        [rate] => pretend(&[n(rate)?]),
        _ => return Err("pretend <rate> | jitter <rate>... | play <file> | track <seconds> <name> | who | ticks whole|any | shares on|off|tell | rests on|off | steps <low> <high>".into()),
    }
    Ok(())
}

/// Once a frame, before the game takes its step; `last`: the one before.
fn frame(last: f32) {
    crate::playing::frame(last);
    crate::track::frame(last);
    searching();
}

// --- Every number in memory that grows steadily -------------------------------------------------------------------------------------

struct Search {
    low: u32,
    high: u32,
    frame: u32,
    stage: u8,
    first: Vec<(u64, Vec<u32>)>,
    /// Address, its value at three looks of the low rate, how much it grew a second.
    found: Vec<(u64, [f32; 3], f32)>,
    looks: Vec<[f32; 3]>,
}
static SEARCH: Mutex<Option<Search>> = Mutex::new(None);
/// Frames to settle after a change of the rate.
const SETTLE: u32 = 20;

fn search(low: u32, high: u32) {
    crate::info!("by time: searching the game's memory for what goes by the frame, at {low} and {high} frames a second");
    *SEARCH.lock() = Some(Search { low, high, frame: 0, stage: 0, first: Vec::new(), found: Vec::new(), looks: Vec::new() });
    wake();
}

/// The memory the game's code can write, where there is any behind it now.
fn ranges() -> Vec<(u64, u64)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    // (Direct memory, gigabytes of pictures and corners, only on request: `TLG_STEPS_DIRECT=1`.)
    let direct = std::env::var("TLG_STEPS_DIRECT").is_ok_and(|v| v == "1");
    let vmas: Vec<(u64, u64)> = crate::mem::map_read().vmas.values().filter(|v| v.prot & 2 != 0 && (direct || !format!("{:?}", v.kind).contains("Direct"))).map(|v| (v.start, v.end())).collect();
    let mut out = Vec::new();
    for (lo, hi) in vmas {
        let mut a = lo;
        while a < hi {
            // SAFETY: a question, nothing read.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            if unsafe { VirtualQuery(a as *const _, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
                break;
            }
            let end = (m.BaseAddress as u64 + m.RegionSize as u64).min(hi);
            if m.State == MEM_COMMIT && m.Protect != 0 && m.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0 {
                out.push((a, end));
            }
            a = end;
        }
    }
    out.sort();
    out
}
fn read(a: u64) -> f32 {
    // SAFETY: an address in a range just found readable; that the game may change it meanwhile is what is measured.
    unsafe { std::ptr::read_volatile(a as *const f32) }
}
fn inside(l: &[(u64, u64)], a: u64) -> bool {
    let i = l.partition_point(|r| r.1 <= a);
    i < l.len() && l[i].0 <= a
}
fn look(addresses: impl Iterator<Item = u64>) -> Vec<f32> {
    let now = ranges();
    addresses.map(|a| if inside(&now, a) { read(a) } else { f32::NAN }).collect()
}
/// How much a value changed each time, where both changes were alike and not too small.
fn steady(v: &[f32; 3]) -> Option<f32> {
    let (a, b) = (v[1] - v[0], v[2] - v[1]);
    (v.iter().all(|x| x.is_finite() && x.abs() < 1e7) && a.abs() > 1e-4 && (a - b).abs() <= 0.15 * a.abs()).then_some((a + b) / 2.0)
}

fn searching() {
    let mut g = SEARCH.lock();
    let Some(s) = g.as_mut() else { return };
    s.frame += 1;
    match s.stage {
        0 => {
            pretend(&[s.low as f64]);
            (s.stage, s.frame) = (1, 0);
        }
        1 if s.frame == SETTLE => {
            s.first = ranges().into_iter().map(|(lo, hi)| (lo, (lo..hi).step_by(4).map(|a| read(a).to_bits()).collect())).collect();
            crate::info!("by time: {} MiB of the game's memory looked at", s.first.iter().map(|r| r.1.len()).sum::<usize>() >> 18);
            (s.stage, s.frame) = (2, 0);
        }
        2 if s.frame == s.low => {
            let now = ranges();
            for (lo, words) in std::mem::take(&mut s.first) {
                let hi = lo + words.len() as u64 * 4;
                let i = now.partition_point(|r| r.1 <= lo);
                if i >= now.len() || now[i].0 > lo || now[i].1 < hi {
                    continue;
                }
                for (i, w) in words.into_iter().enumerate() {
                    let a = lo + i as u64 * 4;
                    let (v0, v1) = (f32::from_bits(w), read(a));
                    if v0 != v1 && v0.is_finite() && v1.is_finite() && (v1 - v0).abs() > 1e-4 && v0.abs() < 1e7 {
                        s.found.push((a, [v0, v1, 0.0], 0.0));
                    }
                }
            }
            crate::info!("by time: {} numbers changed in a second", s.found.len());
            (s.stage, s.frame) = (3, 0);
        }
        3 if s.frame == s.low => {
            let v = look(s.found.iter().map(|f| f.0));
            s.found.iter_mut().zip(v).for_each(|(f, v)| f.1[2] = v);
            s.found.retain_mut(|f| steady(&f.1).map(|d| f.2 = d).is_some());
            crate::info!("by time: {} of them changed steadily", s.found.len());
            pretend(&[s.high as f64]);
            (s.stage, s.frame) = (4, 0);
        }
        4 if s.frame == SETTLE => {
            s.looks = look(s.found.iter().map(|f| f.0)).into_iter().map(|v| [v, 0.0, 0.0]).collect();
            (s.stage, s.frame) = (5, 0);
        }
        5 | 6 if s.frame == s.high => {
            let k = (s.stage - 4) as usize;
            let v = look(s.found.iter().map(|f| f.0));
            s.looks.iter_mut().zip(v).for_each(|(h, v)| h[k] = v);
            (s.stage, s.frame) = (s.stage + 1, 0);
            if s.stage == 7 {
                write(s);
                pretend(&[]);
                *g = None;
            }
        }
        _ => {}
    }
}

fn write(s: &Search) {
    let k = s.high as f32 / s.low as f32;
    let mut l: Vec<(f32, String)> = Vec::new();
    for (f, h) in s.found.iter().zip(&s.looks) {
        let Some(d) = steady(h) else { continue };
        let r = d / f.2;
        let what = if (r - k).abs() < 0.2 * k { "BY FRAME" } else if (r - 1.0).abs() < 0.15 { "by time" } else { "other" };
        l.push((-(r.abs().max(1e-6).ln().abs()), format!("{} {what} ratio {r:.3} value {:.4} a second {:.6} / {d:.6}\n", crate::loader::describe_addr(f.0), f.1[2], f.2)));
    }
    l.sort_by(|a, b| a.0.total_cmp(&b.0));
    crate::info!("by time: of {} numbers that grew steadily at both rates {} go by the frame (steps.txt)", l.len(), l.iter().filter(|x| x.1.contains("BY FRAME")).count());
    if let Some(d) = crate::run_dir() {
        let _ = std::fs::write(d.join("steps.txt"), l.into_iter().map(|x| x.1).collect::<String>());
    }
}

