//! First start: settings that suit the PC (settings.txt `auto_settings = pending`, as a new file has it; an older file without the line, or with `done`, is left as it is).
//!
//! Before the window opens: how fast the graphics card is (a short measurement, `card_speed`) and what a frame of the game costs tell how large the picture can be drawn and how fine; the card's memory
//! says no to what it can't hold, and few processor threads to what they would have to work for. Estimates: one card is known (an RTX 4090), the others are told from it by one kind of work. Every
//! choice is a setting the game's pages and the launcher show and change. (After another port, `crates/config/src/auto.rs`.)

use crate::card_speed;
use parking_lot::Mutex;

/// What the choice goes by.
#[derive(Clone, Debug)]
struct Pc {
    name: String,
    vendor: u32,
    discrete: bool,
    /// MiB of the card's own memory.
    vram: u64,
    step_ms: Option<f32>,
    threads: usize,
    /// The screen's mode: width, height, refresh rate.
    screen: (u32, u32, u32),
    /// NVIDIA's file for DLSS is there, and it isn't known not to start.
    dlss: bool,
}

/// The primary monitor's mode: width, height, refresh rate.
fn monitor_mode() -> (u32, u32, u32) {
    use windows_sys::Win32::Graphics::Gdi::{DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW};
    // SAFETY: a plain question, into a struct of our own.
    unsafe {
        let mut dm: DEVMODEW = std::mem::zeroed();
        dm.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
        if EnumDisplaySettingsW(std::ptr::null(), ENUM_CURRENT_SETTINGS, &mut dm) != 0 {
            return (dm.dmPelsWidth, dm.dmPelsHeight, dm.dmDisplayFrequency);
        }
    }
    (1920, 1080, 60)
}

impl Pc {
    fn look() -> Pc {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let c = card_speed::look().unwrap_or(card_speed::Card { name: "unknown".into(), vendor: 0, discrete: false, vram: 0, step_ms: None });
        let dlss = crate::native::upscaling::library_folders().iter().any(|d| d.join("nvngx_dlss.dll").is_file()) && !crate::native::upscaling::paths().dlss_trials().failed();
        let screen = monitor_mode();
        Pc { name: c.name, vendor: c.vendor, discrete: c.discrete, vram: c.vram, step_ms: c.step_ms, threads, screen, dlss }
    }
    fn say(&self) -> String {
        let (w, h, hz) = self.screen;
        let step = self.step_ms.map_or("its speed not measured".to_string(), |s| format!("a step of work in {s:.2} ms"));
        format!("{} ({}, {} MiB, {step}), {} threads, monitor {w}x{h} {hz} Hz", self.name, if self.discrete { "discrete" } else { "integrated" }, self.vram, self.threads)
    }
    /// How many times as slow as the card that is known. (Not measured: by its memory and kind.)
    fn slower(&self) -> f32 {
        match self.step_ms {
            Some(ms) if ms > 0.0 => (ms / STEP).max(0.3),
            _ if !self.discrete => 20.0,
            _ if self.vram < 3500 => 10.0,
            _ if self.vram < 7500 => 6.0,
            _ => 3.0,
        }
    }
}

/// That step on the card the frames below were measured with.
const STEP: f32 = 0.17;
/// A frame on that card with everything as on the PS4: millions of points and milliseconds. (2026-12-26, the shortest of a hundred frames in the garden of First Antenna: 2.1 ms at 1280x720, 3.7 at
/// 2560x1440, 4.3 at 3840x2160; a third more for the heaviest of all places, which had 5.0 at 2560x1440 the day before.)
const FRAMES: [(f32, f32); 4] = [(0.92, 2.8), (2.07, 3.9), (3.69, 5.0), (8.29, 6.8)];
/// What a frame there may take, for sixty a second also where more goes on.
const GOAL: f32 = 13.5;
/// What of such a frame is work that takes a slower card longer: a part of its own and one by the points. The rest of a frame on that fast card is what lies between one piece of work and the next, and no
/// slower card takes more of it. (Told by the consoles: a PS4 is a forty-fifth of that card by its arithmetic and draws 1080 lines in 33 ms, a PS4 Pro a twentieth.)
const WORK: (f32, f32) = (0.3, 0.33);

/// Milliseconds a frame of so many million points takes on a card `slower` times as slow as that one.
fn frame_ms(points: f32, slower: f32) -> f32 {
    let i = FRAMES.iter().position(|f| points <= f.0).unwrap_or(FRAMES.len() - 1).max(1);
    let ((x0, y0), (x1, y1)) = (FRAMES[i - 1], FRAMES[i]);
    (y0 + (points - x0) * (y1 - y0) / (x1 - x0)).max(1.2) + (slower - 1.0) * (WORK.0 + WORK.1 * points)
}
/// Milliseconds it takes to bring a picture up to so many million points.
fn upscaled_ms(points: f32, slower: f32) -> f32 {
    0.3 + 0.035 * points * slower
}

/// What a first start sets on this PC, once it was measured in this run. (It takes a third of a second and some work of the card's: never while the game runs.)
static PICKS: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());
pub fn measure() {
    let pc = Pc::look();
    eprintln!("this PC: {}", pc.say());
    let l = picked(&pc);
    *PICKS.lock() = l;
}
/// That, or what was found when it last was. (The launcher shows it before the first start: `this-pc.txt`.)
pub fn known() -> Vec<(String, String)> {
    let l = PICKS.lock().clone();
    if !l.is_empty() {
        return l;
    }
    crate::config::try_paths().and_then(|p| files::read(&p.this_pc()).ok().flatten()).map_or(Vec::new(), |t| tlg_config::Here::read(&t).first)
}
fn picked(pc: &Pc) -> Vec<(String, String)> {
    let slow = pc.slower();
    let (dw, dh, _) = pc.screen;
    // Drawn as large as the screen where the card can; else smaller and brought up to it; on the slowest, up to less than the screen.
    // (No larger than leaves the card's memory room for the game's textures.)
    let most = match pc.vram {
        1..=5500 => 1080,
        5501..=7500 => 1440,
        _ => u32::MAX,
    };
    let lines = |n: u32| ((dw * n / dh.max(1)) & !15, n);
    let whole = if dh > most { lines(most) } else { (dw, dh) };
    let ms = |(w, h): (u32, u32), percent: u32| {
        let (points, s) = ((w * h) as f32 / 1e6, percent as f32 / 100.0);
        frame_ms(points * s * s, slow) + if percent < 100 { upscaled_ms(points, slow) } else { 0.0 }
    };
    let screens = [whole, lines(1080), lines(720)];
    // (Too slow at any size: 1080 lines brought up from half of them while that stays above 40 a second, a smaller picture for slower ones still.)
    let small = if dh <= 1080 { whole } else { screens[1] };
    let mut best = (if ms(small, 50) <= 25.0 { small } else { screens[2] }, 50);
    'all: for screen in screens[..2].iter().filter(|s| s.1 <= dh) {
        for percent in [100, 67, 58, 50] {
            if ms(*screen, percent) <= GOAL {
                best = (*screen, percent);
                break 'all;
            }
        }
    }
    let (screen, percent) = best;
    let size = if screen == (dw, dh) { "display".to_string() } else { format!("{}x{}", screen.0, screen.1) };
    let upscaler = match pc.vendor {
        _ if percent == 100 => "off",
        0x10de if pc.dlss => "dlss",
        0x8086 => "xess",
        _ => "fsr",
    };
    // Finer than the PS4 where there is room for it, coarser where the picture is brought up from half its size. (What is far away and still fine is work for the processor, too.)
    let level = match (percent, ms(screen, percent)) {
        (100, t) if t <= 5.5 && most > 1440 && pc.threads >= 12 => "max",
        (100, t) if t <= 9.0 && most > 1080 && pc.threads >= 8 => "high",
        (50, _) => "low",
        _ => "ps4",
    };
    let mut l: Vec<(String, String)> = [("display_mode", "borderless"), ("frame_cap", "display"), ("resolution", &size), ("upscaler", upscaler)].map(|(k, v)| (k.to_string(), v.to_string())).into();
    // (How much smaller the scene is drawn is the upscaler's quality.)
    if percent < 100 {
        l.push((tlg_config::table::QUALITY.into(), tlg_config::table::quality_of(percent as i32).into()));
    }
    l.extend(tlg_config::table::PRESETS.iter().filter(|p| p.0 == level).flat_map(|p| p.1).map(|(k, v)| (k.to_string(), v.to_string())));
    l
}

/// Picks the settings when due (before the settings are read, and before there is a log). What the log is to say of it.
pub fn first_start(paths: &tlg_config::paths::Paths, safe_mode: bool) -> Option<String> {
    let (mut v, _) = tlg_config::Values::read(paths).ok()?;
    if safe_mode || v.there && v.get("auto_settings") != "pending" {
        return None;
    }
    let pc = Pc::look();
    let (l, said) = (picked(&pc), pc.say());
    *PICKS.lock() = l.clone();
    let set = l.iter().map(|(k, v)| format!("{k} = {v}")).collect::<Vec<_>>().join(", ");
    // (Another value than at first is the player's own, set in the launcher or by hand before the game ever ran.)
    for (k, x) in l.iter().filter(|(k, _)| tlg_config::table::def(k).is_some_and(|d| v.get(k) == d.default)).cloned().collect::<Vec<_>>() {
        let _ = v.put(&k, &x);
    }
    let _ = v.put("auto_settings", "done");
    let r = v.write(paths).map_or_else(|e| format!(" (not written: {e})"), |()| String::new());
    Some(format!("first start: {said} - {set}{r}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pc(slow: f32, vendor: u32, screen: (u32, u32), vram: u64) -> Pc {
        Pc { name: "a card".into(), vendor, discrete: slow < 30.0, vram, step_ms: Some(STEP * slow), threads: 12, screen: (screen.0, screen.1, 60), dlss: false }
    }
    fn of(l: &[(String, String)], k: &str) -> String {
        l.iter().find(|x| x.0 == k).map_or(String::new(), |x| x.1.clone())
    }

    #[test]
    fn as_large_and_fine_as_the_card_can() {
        // (How many times as slow: by the makers' figures for each card's arithmetic.)
        let on = |slow: f32, vendor: u32, screen: (u32, u32)| {
            let l = picked(&pc(slow, vendor, screen, 8192));
            [of(&l, "resolution"), of(&l, "upscaling_quality"), of(&l, "upscaler"), of(&l, "shadows"), of(&l, "detail_distance")].join(" ")
        };
        // The one that is known, on its screen: everything. Slower ones the whole screen too, no finer than they bear.
        assert_eq!(on(1.0, 0x10de, (2560, 1440)), "display  off high 300");
        assert_eq!(on(2.8, 0x10de, (2560, 1440)), "display  off ps4 150");
        assert_eq!(on(6.5, 0x10de, (1920, 1080)), "display  off ps4 100");
        // Slower still: drawn smaller and brought up, with what each has for it.
        assert_eq!(on(27.0, 0x10de, (1920, 1080)).split(' ').nth(2), Some("fsr"));
        assert_eq!(on(37.0, 0x8086, (1920, 1080)).split(' ').nth(2), Some("xess"));
        assert!(on(27.0, 0x10de, (1920, 1080)).starts_with("display ") && on(90.0, 0x8086, (1920, 1080)).starts_with("1280x720 performance "));
        // Little memory: no larger than that holds, however fast the card is.
        assert_eq!(of(&picked(&pc(1.0, 0x10de, (3840, 2160), 4096)), "resolution"), "1920x1080");
        assert_eq!(of(&picked(&pc(1.0, 0x10de, (3840, 2160), 6144)), "resolution"), "2560x1440");
        // Few threads: no detail farther away than on the console.
        assert_eq!(of(&picked(&Pc { threads: 6, ..pc(1.0, 0x10de, (2560, 1440), 8192) }), "detail_distance"), "100");
    }

    /// Whatever the PC: settings there are, at values they take.
    #[test]
    fn a_first_start_picks_what_there_is() {
        for slow in [0.5, 1.0, 3.0, 8.0, 20.0, 60.0, 200.0] {
            for screen in [(1280, 720), (1920, 1080), (1920, 1200), (2560, 1440), (3440, 1440), (3840, 2160), (5120, 1440)] {
                for vram in [0, 2048, 4096, 6144, 16384] {
                    let l = picked(&pc(slow, 0x1002, screen, vram));
                    for (k, v) in &l {
                        let d = tlg_config::table::def(k).unwrap();
                        assert_eq!(tlg_config::table::normalize(d, v).as_ref(), Ok(v), "{k}");
                    }
                    assert_eq!(of(&l, "frame_cap"), "display");
                }
            }
        }
    }
}
