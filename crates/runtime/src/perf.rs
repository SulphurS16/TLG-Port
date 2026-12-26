//! The performance overlay (the setting `performance`), in the picture's upper right corner: pictures a second as they reach the window, and, in full, how many of them are the game's own, the lows of
//! the last ten seconds, each picture of the last two, how busy the processor and the graphics card are, and the card's memory. Drawn a few times a second, small; the draw that brings the picture
//! into the window lays it over (`native::screen`).
//!
//! (After another port, `crates/runtime/src/perf.rs`.)

use letters::paper::{Colour, Paper, Side};
use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// 0 off, 1 small, 2 full; else not asked yet.
static HOW: AtomicU8 = AtomicU8::new(u8::MAX);
pub fn choose(v: &str) {
    HOW.store(match v { "small" => 1, "full" => 2, _ => 0 }, Relaxed);
}
fn how() -> u8 {
    if HOW.load(Relaxed) == u8::MAX {
        choose(&crate::pc_settings::get("performance"));
    }
    HOW.load(Relaxed)
}

/// Nanoseconds this program's threads have run, altogether.
fn worked() -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    let mut t = [FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 }; 4];
    let [a, b, k, u] = &mut t;
    // SAFETY: four places for the answer.
    unsafe { GetProcessTimes(GetCurrentProcess(), a, b, k, u) };
    [t[2], t[3]].iter().map(|t| ((t.dwHighDateTime as u64) << 32 | t.dwLowDateTime as u64) * 100).sum()
}

struct Last {
    at: Instant,
    shown: u64,
    own: u64,
    worked: u64,
    card: u64,
    /// The numbers worked out from them, evened out a little so that they can be read.
    numbers: [f32; 4],
    picture: Option<Badge>,
}
static LAST: Mutex<Option<Last>> = Mutex::new(None);

/// A small picture, and where its upper left corner goes in the window.
#[derive(Clone)]
pub struct Badge {
    pub pixels: std::sync::Arc<Vec<u8>>,
    pub size: (u32, u32),
    pub at: (i32, i32),
    /// Changes with each new one.
    pub number: u64,
}

const PALE: Colour = [0.92, 0.92, 0.92, 1.0];
const DIM: Colour = [0.66, 0.66, 0.66, 1.0];
const LINE: Colour = [0.55, 0.78, 0.76, 1.0];
const RED: Colour = [0.90, 0.40, 0.34, 1.0];
/// How often it is drawn anew.
const EVERY: Duration = Duration::from_millis(125);

fn font() -> Option<&'static letters::ttf::Face> {
    static F: OnceLock<Option<letters::ttf::Face>> = OnceLock::new();
    F.get_or_init(|| letters::ttf::Face::new(letters::INTER, 0, 500.0).ok()).as_ref()
}

/// What lies over a picture shown at `at` (x, y, width, height in the window). Asked for with every picture.
pub fn badge(at: (i32, i32, u32, u32)) -> Option<Badge> {
    let how = how();
    if how == 0 {
        if let Some(mut l) = LAST.try_lock() {
            *l = None;
        }
        return None;
    }
    let now = Instant::now();
    let mut g = LAST.lock();
    if let Some(l) = g.as_ref().filter(|l| now - l.at < EVERY) {
        return l.picture.clone();
    }
    let d = crate::native::device();
    let (shown, own, ran, card) = (crate::pacing::FRAMES.load(Relaxed), d.stats.frames.load(Relaxed), worked(), d.stats.device_ns.load(Relaxed));
    let l = g.get_or_insert_with(|| Last { at: now, shown, own, worked: ran, card, numbers: [0.0; 4], picture: None });
    let s = (now - l.at).as_secs_f32();
    if s > 0.0 {
        static THREADS: OnceLock<f32> = OnceLock::new();
        let threads = *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1.0, |n| n.get() as f32));
        let new = [(shown - l.shown.min(shown)) as f32 / s, (own - l.own.min(own)) as f32 / s, (ran - l.worked.min(ran)) as f32 / 1e9 / s / threads, (card - l.card.min(card)) as f32 / 1e9 / s];
        for (n, v) in l.numbers.iter_mut().zip(new) {
            *n = if *n == 0.0 { v } else { *n * 0.6 + v * 0.4 };
        }
    }
    (l.at, l.shown, l.own, l.worked, l.card) = (now, shown, own, ran, card);
    let f = font()?;
    let k = (at.3 as f32 / 1080.0).max(0.6);
    let (w, h) = if how == 2 { ((258.0 * k) as u32, (142.0 * k) as u32) } else { ((112.0 * k) as u32, (40.0 * k) as u32) };
    let mut p = Paper::new(w, h);
    p.fill([0.0, 0.0, w as f32, h as f32], [0.0, 0.0, 0.0, 0.55]);
    let (x, small) = (w as f32 - 12.0 * k, 15.0 * k);
    let wide = p.text(f, "fps", x, 28.0 * k, small, Side::Right, DIM, 0.0);
    p.text(f, &format!("{:.0}", l.numbers[0]), x - wide - 6.0 * k, 29.0 * k, 25.0 * k, Side::Right, PALE, 0.0);
    if how == 2 {
        let recent = crate::pacing::recent(10.0);
        // The lows: what the slowest hundredth and thousandth of the last ten seconds' pictures come to.
        let mut sorted = recent.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let low = |part: usize| {
            let l = &sorted[..(sorted.len() / part).max(1).min(sorted.len())];
            if l.is_empty() { 0.0 } else { 1000.0 * l.len() as f32 / l.iter().sum::<f32>() }
        };
        p.text(f, &format!("Game {:.0}", l.numbers[1]), 12.0 * k, 28.0 * k, small, Side::Left, PALE, 0.0);
        p.text(f, &format!("Lows {:.0} and {:.0}", low(100), low(1000)), x, 51.0 * k, small, Side::Right, PALE, 0.0);
        // The last two seconds' pictures, each a line as high as it took; lines at 60 and 240 a second.
        let (gx0, gy0, gx1, gy1, most) = (12.0 * k, 59.0 * k, x, 95.0 * k, 20.0f32);
        let y = |ms: f32| gy1 - ms.min(most) / most * (gy1 - gy0);
        for (ms, a) in [(1000.0 / 60.0, 0.45), (1000.0 / 240.0, 0.25)] {
            p.fill([gx0, y(ms), gx1, y(ms) + 1.0], [0.6, 0.6, 0.6, a]);
        }
        let mut sum = 0.0;
        let last: Vec<f32> = recent.iter().rev().copied().take_while(|v| { sum += v; sum <= 2000.0 }).collect();
        let (step, usual) = ((gx1 - gx0) / last.len().max(1) as f32, last.iter().sum::<f32>() / last.len().max(1) as f32);
        // (Many to a pixel: the longest of them.)
        let mut columns = vec![0.0f32; (gx1 - gx0).ceil() as usize + 1];
        for (i, ms) in last.iter().enumerate() {
            let (a, b) = ((gx1 - gx0 - (i + 1) as f32 * step).max(0.0), gx1 - gx0 - i as f32 * step);
            for c in &mut columns[a as usize..=(b.ceil() as usize).saturating_sub(1).max(a as usize)] {
                *c = c.max(*ms);
            }
        }
        for (i, ms) in columns.iter().enumerate().filter(|c| *c.1 > 0.0) {
            p.fill([gx0 + i as f32, y(*ms), gx0 + i as f32 + 1.0, gy1], if *ms > 2.0 * usual { RED } else { LINE });
        }
        p.text(f, &format!("Processor {:.0} %   Card {:.0} %", (l.numbers[2] * 100.0).min(100.0), (l.numbers[3] * 100.0).min(100.0)), x, 114.0 * k, small, Side::Right, PALE, 0.0);
        if let Some((most, used)) = d.gpu.card_budget() {
            let gb = |b: u64| b as f32 / (1u64 << 30) as f32;
            p.text(f, &format!("Card memory {:.1} of {:.1} GB", gb(used), gb(most)), x, 133.0 * k, small, Side::Right, if used > most / 100 * 97 { RED } else { PALE }, 0.0);
        }
    }
    static NUMBER: AtomicU64 = AtomicU64::new(0);
    let edge = (14.0 * k) as i32;
    l.picture = Some(Badge { pixels: std::sync::Arc::new(p.pixels), size: (w, h), at: (at.0 + at.2 as i32 - w as i32 - edge, at.1 + edge), number: NUMBER.fetch_add(1, Relaxed) });
    l.picture.clone()
}
