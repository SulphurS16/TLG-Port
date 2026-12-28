//! How many frames a second there may be, and how evenly they came.
//!
//! The limit is what the player set (`frame_interval`). What was delivered is the time from
//! one picture's way to the window to the next one's: said for each phase (`mark <name>` begins one) and for the whole run at its end,
//! as percentiles, the slowest hundredth and thousandth, hitches and the worst frames. With `TLG_PERF` a line every second. Each hitch
//! (longer than `TLG_HITCH_MS`, 50 if not said, or one and a half frames of a lower limit) is said as it happens, with where its
//! time went. `TLG_FRAMETIMES=<file>` writes every frame as CSV.
//!
//! These are the PC's times when pictures are handed over: the display adds its own steps to them.

use crate::config::FrameCap;
use parking_lot::Mutex;
use std::io::Write;
use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant};

/// Pictures shown (or left out) since the start.
pub static FRAMES: AtomicU64 = AtomicU64::new(0);

// --- The limit ------------------------------------------------------------------------------------------------------------------

/// The limit the player set: `tune frame_cap` (0 none, 1 the game's 30, 2 the display's rate, else so many), or the settings' own.
pub fn frame_cap() -> FrameCap {
    match crate::tune::get(crate::tune::FRAME_CAP) {
        -1 => crate::config::settings().frame_cap,
        0 => FrameCap::Off,
        1 => FrameCap::Game,
        2 => FrameCap::Display,
        n => u16::try_from(n).ok().filter(|n| *n >= 10).map_or(FrameCap::Game, FrameCap::Fps),
    }
}

/// The shortest time from one frame to the next now; the game's own limit is its console's, a picture every n + 1 sixtieths of a second. Without a
/// limit there are at most a thousand a second. (`TLG_FPS_LIMIT=<n>` for tests: n where there is no limit.)
pub fn frame_interval() -> Duration {
    static TEST: OnceLock<Option<f64>> = OnceLock::new();
    let cap = frame_cap();
    // (Above 30 the frame's own time counts for what goes by the frame.)
    crate::title_patches::set_frame_steps(cap != FrameCap::Game);
    if let Some(n) = turns() {
        return crate::native::latency::trimmed(Duration::from_secs_f64(n as f64 / crate::window::rate()));
    }
    match cap {
        FrameCap::Game => Duration::from_nanos(16_666_667 * (crate::hle::libs::videoout::rate() as u64 + 1)),
        FrameCap::Display => Duration::from_secs_f64(1.0 / crate::window::rate()),
        FrameCap::Fps(n) => Duration::from_secs_f64(1.0 / n as f64),
        FrameCap::Off => Duration::from_secs_f64(1.0 / TEST.get_or_init(|| std::env::var("TLG_FPS_LIMIT").ok().and_then(|v| v.parse::<f64>().ok()).filter(|&f| f >= 10.0)).unwrap_or(1000.0)),
    }
}

/// The most pictures a second there are to be; None: as many as can be.
pub fn limit() -> Option<f64> {
    match frame_cap() {
        FrameCap::Off if std::env::var_os("TLG_FPS_LIMIT").is_none() && turns().is_none() => None,
        _ => Some(1.0 / frame_interval().as_secs_f64()),
    }
}

/// With V-Sync: how many of the display's own steps each picture is there for, where the limit is as many pictures as it shows, or every second, third... of them. More than it shows would only wait in
/// its line. None: it goes by the limit alone.
pub fn turns() -> Option<u32> {
    if crate::native::screen::vsync() != crate::config::VSync::On {
        return None;
    }
    let rate = crate::window::rate();
    turns_of(rate, match frame_cap() {
        FrameCap::Game => 60.0 / (crate::hle::libs::videoout::rate() as f64 + 1.0),
        FrameCap::Fps(n) => n as f64,
        FrameCap::Display | FrameCap::Off => rate,
    })
}
/// The same for a display of that rate and a limit.
fn turns_of(rate: f64, limit: f64) -> Option<u32> {
    let n = (rate / limit).round().max(1.0);
    // (Within a hundredth: 60 on a display of 59.94.)
    (limit >= rate || (rate / limit / n - 1.0).abs() < 0.01).then_some(n as u32)
}

// --- What was delivered ---------------------------------------------------------------------------------------------------------

/// A frame's way to the window.
#[derive(Clone, Copy, Debug)]
pub struct Way {
    /// When the engine had recorded it.
    pub recorded: Instant,
    /// Until its commands were made and handed to the card.
    pub made: Duration,
    /// Until its time by the limit came.
    pub held: Duration,
    /// Until the window had it.
    pub shown: Duration,
}

const WORST: usize = 5;

struct Phase {
    name: String,
    start: Instant,
    intervals: Vec<f32>,
    /// The worst intervals: (ms, seconds since the run started).
    worst: Vec<(f32, f64)>,
}

impl Phase {
    fn new(name: &str, start: Instant) -> Phase {
        Phase { name: name.to_string(), start, intervals: Vec::new(), worst: Vec::new() }
    }

    fn add(&mut self, ms: f32, t: f64) {
        self.intervals.push(ms);
        if self.worst.len() < WORST || ms > self.worst[WORST - 1].0 {
            self.worst.push((ms, t));
            self.worst.sort_by(|a, b| b.0.total_cmp(&a.0));
            self.worst.truncate(WORST);
        }
    }
}

struct State {
    run_start: Instant,
    /// The one before: when it was shown, its number, when it was recorded.
    last: Option<(Instant, u64, Instant)>,
    second_start: Instant,
    second: Vec<f32>,
    phase: Phase,
    run: Phase,
    csv: Option<std::io::BufWriter<std::fs::File>>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// From how many milliseconds on a frame is a hitch.
fn hitch_ms() -> f32 {
    static H: OnceLock<f32> = OnceLock::new();
    *H.get_or_init(|| {
        let cap = crate::title_patches::target_fps().filter(|&n| n > 0).unwrap_or(30);
        std::env::var("TLG_HITCH_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or((1500.0 / cap as f32).max(50.0))
    })
}

fn perf_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TLG_PERF").is_some())
}

fn ms(d: Duration) -> f32 {
    d.as_secs_f32() * 1000.0
}

impl State {
    fn new(now: Instant) -> State {
        let csv = std::env::var("TLG_FRAMETIMES").ok().and_then(|p| match std::fs::File::create(&p) {
            Ok(f) => {
                let mut w = std::io::BufWriter::new(f);
                let _ = writeln!(
                    w,
                    "t_s,interval_ms,flip,game_ms,recorded_interval_ms,made_ms,held_ms,shown_ms,phase,step_ms"
                );
                crate::info!("pacing: writing frame times to {p}");
                Some(w)
            }
            Err(e) => {
                crate::warn!("TLG_FRAMETIMES {p}: {e}");
                None
            }
        });
        State { run_start: now, last: None, second_start: now, second: Vec::new(), phase: Phase::new("start", now), run: Phase::new("run", now), csv }
    }
}

/// The last pictures: when each was handed over, and how long after the one before (ms).
static RECENT: Mutex<std::collections::VecDeque<(Instant, f32)>> = Mutex::new(std::collections::VecDeque::new());
/// How long after the one before each picture of the last so many seconds came.
pub fn recent(seconds: f32) -> Vec<f32> {
    let r = RECENT.lock();
    let Some(from) = r.back().and_then(|l| l.0.checked_sub(Duration::from_secs_f32(seconds))) else { return Vec::new() };
    r.iter().filter(|l| l.0 >= from).map(|l| l.1).collect()
}

/// Frame `n` was shown.
pub fn presented(n: u64, way: Way) {
    let now = Instant::now();
    let game = crate::title_patches::guest_frame_ms();
    let mut g = STATE.lock();
    let s = g.get_or_insert_with(|| State::new(now));
    if let Some((before, last, recorded)) = s.last {
        let interval = ms(now - before);
        {
            let mut r = RECENT.lock();
            r.push_back((now, interval));
            while r.front().is_some_and(|l| now - l.0 > Duration::from_secs(11)) {
                r.pop_front();
            }
        }
        let t = (now - s.run_start).as_secs_f64();
        s.second.push(interval);
        s.phase.add(interval, t);
        s.run.add(interval, t);
        let since = ms(way.recorded.saturating_duration_since(recorded));
        if interval > hitch_ms() {
            // (Tests with `TLG_SAMPLE`: what those threads were at meanwhile. The engine's part of it lies a little before.)
            crate::spans::stood(interval as f64);
            if crate::sampler::active() {
                crate::sampler::spike(way.recorded - Duration::from_secs_f32(since / 1e3), way.recorded, format!("frame {n}"));
            }
            crate::info!(
                "hitch: {interval:.1} ms before frame {n} at {t:.1} s (phase {}, {} frames since the last one shown): recorded {since:.1} ms after the one before, commands made in {:.1} ms, held {:.1} ms, shown in {:.1} ms; the game's own frame {} ms",
                s.phase.name,
                n.saturating_sub(last),
                ms(way.made),
                ms(way.held),
                ms(way.shown),
                game.map_or("?".into(), |v| format!("{v:.1}"))
            );
        }
        if let Some(w) = s.csv.as_mut() {
            let o3 = |v: Option<f32>| v.map_or(String::new(), |v| format!("{v:.3}"));
            let _ = writeln!(
                w,
                "{t:.4},{interval:.3},{n},{},{since:.3},{:.3},{:.3},{:.3},{},{}",
                o3(game),
                ms(way.made),
                ms(way.held),
                ms(way.shown),
                s.phase.name,
                o3(crate::title_patches::frame_step().map(|v| v * 1000.0))
            );
        }
    }
    s.last = Some((now, n, way.recorded));
    if now - s.second_start >= Duration::from_secs(1) {
        if perf_on() && !s.second.is_empty() {
            let v = &s.second;
            let mean = v.iter().sum::<f32>() / v.len() as f32;
            let max = v.iter().copied().fold(0.0f32, f32::max);
            let mut sorted = v.clone();
            sorted.sort_by(f32::total_cmp);
            let median = sorted[sorted.len() / 2];
            let stutters = v.iter().filter(|&&x| x > 2.0 * median).count();
            crate::info!("pacing/s: {} frames, frame ms mean {mean:.1} median {median:.1} max {max:.1}, over 2x median {stutters}", v.len());
        }
        s.second.clear();
        s.second_start = now;
    }
}

/// Frames the window didn't take (minimized), counted for the summary.
static NOT_DISPLAYED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn not_displayed() {
    if NOT_DISPLAYED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        crate::warn!("pacing: the window didn't take a frame (minimized?); frames are still counted");
    }
}

/// Frame-time statistics of `p` (seconds from its start to `end`).
fn summary(p: &Phase, end: Instant) -> String {
    let v = &p.intervals;
    if v.is_empty() {
        return format!("pacing [{}]: no frames", p.name);
    }
    let n = v.len();
    let mut s = v.clone();
    s.sort_by(f32::total_cmp);
    let pct = |q: f64| s[((n as f64 - 1.0) * q).round() as usize];
    let median = pct(0.5);
    let mean = v.iter().sum::<f32>() / n as f32;
    // "1% low": the frame rate over the slowest 1% of frames.
    let low = |frac: usize| {
        let k = (n / frac).max(1);
        1000.0 / (s[n - k..].iter().sum::<f32>() / k as f32)
    };
    let over = |t: f32| v.iter().filter(|&&x| x > t).count();
    let secs = (end - p.start).as_secs_f64().max(1e-3);
    let worst: Vec<String> = p.worst.iter().map(|(ms, t)| format!("{ms:.1} ms at {t:.1} s")).collect();
    format!(
        "pacing [{}]: {n} frames in {secs:.1} s ({:.1} fps); frame ms mean {mean:.2} p50 {median:.2} p95 {:.2} p99 {:.2} p99.9 {:.2} max {:.1}; 1% low {:.1} fps, 0.1% low {:.1} fps; over 2x median {}, over 34 ms {}, over 50 ms {}, over 100 ms {}; worst: {}",
        p.name,
        n as f64 / secs,
        pct(0.95),
        pct(0.99),
        pct(0.999),
        s[n - 1],
        low(100),
        low(1000),
        over(2.0 * median),
        over(34.0),
        over(50.0),
        over(100.0),
        worst.join(", ")
    )
}

/// Ends the current phase (logging its summary) and starts `name`.
pub fn mark(name: &str) {
    crate::native::latency::mark(name);
    let now = Instant::now();
    let mut g = STATE.lock();
    let s = g.get_or_insert_with(|| State::new(now));
    if !s.phase.intervals.is_empty() {
        crate::info!("{}", summary(&s.phase, now));
    }
    s.phase = Phase::new(name, now);
}

/// Logs the current phase's and the whole run's summaries (at exit).
pub fn finish() {
    let now = Instant::now();
    let Some(mut g) = STATE.try_lock_for(Duration::from_millis(200)) else { return };
    let Some(s) = g.as_mut() else { return };
    if !s.phase.intervals.is_empty() && s.phase.name != "start" {
        crate::info!("{}", summary(&s.phase, now));
    }
    crate::info!("{}", summary(&s.run, now));
    let hidden = NOT_DISPLAYED.load(std::sync::atomic::Ordering::Relaxed);
    if hidden > 0 {
        crate::info!("pacing: the window didn't take {hidden} frames (minimized)");
    }
    if let Some(w) = s.csv.as_mut() {
        let _ = w.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_v_sync_the_displays_steps_count() {
        assert_eq!([(60.0, 60.0), (59.94, 60.0), (60.0, 30.0), (165.08, 165.0), (165.08, 240.0), (120.0, 30.0), (143.98, 48.0)].map(|(r, l)| turns_of(r, l)), [1, 1, 2, 1, 1, 4, 3].map(Some));
        // Neither all of them nor every second one.
        assert_eq!([(165.08, 120.0), (144.0, 60.0), (165.08, 60.0)].map(|(r, l)| turns_of(r, l)), [None; 3]);
    }

    #[test]
    fn summary_percentiles_lows_and_hitches() {
        let start = Instant::now();
        let mut p = Phase::new("t", start);
        // 990 frames of 16.7 ms, 9 of 40 ms, one of 120 ms.
        for i in 0..1000 {
            let ms = if i == 500 { 120.0 } else if i % 100 == 7 && i < 900 { 40.0 } else { 16.7 };
            p.add(ms, i as f64);
        }
        let s = summary(&p, start + Duration::from_secs(20));
        assert!(s.contains("1000 frames"), "{s}");
        assert!(s.contains("p50 16.70"), "{s}");
        assert!(s.contains("max 120.0"), "{s}");
        // Slowest 10 frames: nine of 40 ms and the 120 ms one -> 48 ms -> 20.8 fps.
        assert!(s.contains("1% low 20.8 fps"), "{s}");
        assert!(s.contains("over 2x median 10, over 34 ms 10, over 50 ms 1, over 100 ms 1"), "{s}");
        assert!(s.starts_with("pacing [t]"), "{s}");
        assert_eq!(p.worst[0].0, 120.0);
        assert_eq!(p.worst.len(), WORST);
    }
}
