//! The settings as the runtime works with them: a view of `Values`, with types where it needs some; what follows from them, such as the size of the picture; and the game's languages. (What settings there
//! are, their names and what they may be: `table`.) They change presentation only, never the game's speed, physics or behaviour.

use crate::Values;
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayMode {
    Windowed,
    /// The monitor's full area without a mode change.
    Borderless,
    /// Exclusive: the monitor switches to `resolution` / `refresh_rate`.
    Fullscreen,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VSync {
    /// FIFO: no tearing.
    On,
    /// Immediate: lowest latency, tears.
    Off,
    /// Mailbox: no tearing, the newest frame shown (when the driver offers it).
    Fast,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scaling {
    /// The frame's 16:9 shape kept (black bars where the window differs).
    Fit,
    Stretch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Smooth,
    Sharp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hdr {
    /// The game's own HDR where Windows HDR is on for its monitor.
    On,
    /// SDR always.
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameCap {
    /// The game's own limit (its flip rate: 30 fps in update 01.03).
    Game,
    /// So many a second. Everything keeps its speed at any rate.
    Fps(u16),
    /// As many as the display shows.
    Display,
    /// No limit.
    Off,
}

/// The game's language: the system language the game is told. It loads that
/// language's archive (`trico_<code>.psarc`: menus, subtitles, voices); the
/// 01.03 program, the same in every region, names one for each system
/// language, but a release carries only some (the US one English (US),
/// Latin American Spanish, Canadian French and Brazilian Portuguese).
/// English, Spanish, French and Portuguese take whichever variant the game
/// files hold (`variant`); the others only exist where their archive does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Language {
    English,
    Spanish,
    French,
    Portuguese,
    German,
    Italian,
    Dutch,
    Russian,
    Polish,
    Finnish,
    Swedish,
    Danish,
    Norwegian,
    Turkish,
    Arabic,
    Japanese,
    Korean,
    ChineseTraditional,
    ChineseSimplified,
}

impl Language {
    pub const ALL: [Language; 19] = [
        Language::English,
        Language::Spanish,
        Language::French,
        Language::Portuguese,
        Language::German,
        Language::Italian,
        Language::Dutch,
        Language::Russian,
        Language::Polish,
        Language::Finnish,
        Language::Swedish,
        Language::Danish,
        Language::Norwegian,
        Language::Turkish,
        Language::Arabic,
        Language::Japanese,
        Language::Korean,
        Language::ChineseTraditional,
        Language::ChineseSimplified,
    ];

    /// By the setting's value.
    pub fn of(key: &str) -> Language {
        Self::ALL.into_iter().find(|l| l.key() == key).unwrap_or(Language::English)
    }

    /// The language of a PC (`pt`, `BR`). None: one the game has no words in.
    pub fn of_pc(language: &str, country: &str) -> Option<Language> {
        Some(match language.to_ascii_lowercase().as_str() {
            "en" => Language::English,
            "es" => Language::Spanish,
            "fr" => Language::French,
            "pt" => Language::Portuguese,
            "de" => Language::German,
            "it" => Language::Italian,
            "nl" => Language::Dutch,
            "ru" => Language::Russian,
            "pl" => Language::Polish,
            "fi" => Language::Finnish,
            "sv" => Language::Swedish,
            "da" => Language::Danish,
            "no" | "nb" | "nn" => Language::Norwegian,
            "tr" => Language::Turkish,
            "ar" => Language::Arabic,
            "ja" => Language::Japanese,
            "ko" => Language::Korean,
            "zh" if matches!(country.to_ascii_uppercase().as_str(), "TW" | "HK" | "MO" | "HANT") => Language::ChineseTraditional,
            "zh" => Language::ChineseSimplified,
            _ => return None,
        })
    }

    /// The settings.txt value.
    pub fn key(self) -> &'static str {
        match self {
            Language::English => "english",
            Language::Spanish => "spanish",
            Language::French => "french",
            Language::Portuguese => "portuguese",
            Language::German => "german",
            Language::Italian => "italian",
            Language::Dutch => "dutch",
            Language::Russian => "russian",
            Language::Polish => "polish",
            Language::Finnish => "finnish",
            Language::Swedish => "swedish",
            Language::Danish => "danish",
            Language::Norwegian => "norwegian",
            Language::Turkish => "turkish",
            Language::Arabic => "arabic",
            Language::Japanese => "japanese",
            Language::Korean => "korean",
            Language::ChineseTraditional => "chinese-traditional",
            Language::ChineseSimplified => "chinese-simplified",
        }
    }

    /// The game's variants of the language, preferred first: the console's
    /// system-language code and the code of its archive (the 01.03
    /// program's table, indexed by system-language code).
    pub fn variants(self) -> &'static [(i32, &'static str)] {
        match self {
            Language::English => &[(1, "enu"), (18, "ene"), (1, "ena")],
            Language::Spanish => &[(20, "esl"), (3, "ess")],
            Language::French => &[(22, "frc"), (2, "frf")],
            Language::Portuguese => &[(17, "ptb"), (7, "ptp")],
            Language::German => &[(4, "ger")],
            Language::Italian => &[(5, "ita")],
            Language::Dutch => &[(6, "dut")],
            Language::Russian => &[(8, "rus")],
            Language::Polish => &[(16, "pol")],
            Language::Finnish => &[(12, "fin")],
            Language::Swedish => &[(13, "swe")],
            Language::Danish => &[(14, "dan")],
            Language::Norwegian => &[(15, "nor")],
            Language::Turkish => &[(19, "tur")],
            Language::Arabic => &[(21, "ara")],
            Language::Japanese => &[(0, "jpn")],
            Language::Korean => &[(9, "kor")],
            Language::ChineseTraditional => &[(10, "zht")],
            Language::ChineseSimplified => &[(11, "zhc")],
        }
    }

    /// The variant the game files hold (`has`: whether they hold an
    /// archive code's `trico_<code>.psarc`), the preferred one first.
    pub fn variant(self, has: impl Fn(&str) -> bool) -> Option<(i32, &'static str)> {
        self.variants().iter().copied().find(|&(_, code)| has(code))
    }

    /// The languages the game files hold, each with its variant.
    pub fn available(has: impl Fn(&str) -> bool) -> Vec<(Language, i32, &'static str)> {
        Self::ALL.iter().filter_map(|&l| l.variant(&has).map(|(n, c)| (l, n, c))).collect()
    }

    /// The name shown to players, in that language (its preferred variant).
    pub fn label(self) -> &'static str {
        variant_label(self.variants()[0].1)
    }

    /// The console's system-language code of the preferred variant.
    pub fn system_code(self) -> i32 {
        self.variants()[0].0
    }
}

/// The name of a language variant (archive code), in that language.
pub fn variant_label(code: &str) -> &'static str {
    match code {
        // (Asia's own, which its program takes for any language it hasn't got.)
        "enu" | "ena" => "English",
        "ene" => "English (UK)",
        "esl" => "Español (Latinoamérica)",
        "ess" => "Español (España)",
        "frc" => "Français (Canada)",
        "frf" => "Français",
        "ptb" => "Português (Brasil)",
        "ptp" => "Português (Portugal)",
        "ger" => "Deutsch",
        "ita" => "Italiano",
        "dut" => "Nederlands",
        "rus" => "Русский",
        "pol" => "Polski",
        "fin" => "Suomi",
        "swe" => "Svenska",
        "dan" => "Dansk",
        "nor" => "Norsk",
        "tur" => "Türkçe",
        "ara" => "العربية",
        "jpn" => "日本語",
        "kor" => "한국어",
        "zht" => "繁體中文",
        "zhc" => "简体中文",
        _ => "?",
    }
}

/// Sizes of the picture accepted (the tested range): up to these sides
/// and at most 3840x2160's pixels (so 32:9 reaches 5120x1440).
pub const RENDER_MIN: (u32, u32) = (640, 360);
pub const RENDER_MAX: (u32, u32) = (7680, 2160);
pub const RENDER_MAX_PIXELS: u64 = 3840 * 2160;

pub fn render_size_ok((w, h): (u32, u32)) -> bool {
    (RENDER_MIN.0..=RENDER_MAX.0).contains(&w) && (RENDER_MIN.1..=RENDER_MAX.1).contains(&h) && w as u64 * h as u64 <= RENDER_MAX_PIXELS
}

/// Picture shapes the game is shown in: 4:3 to 32:9 (width / height).
const SHAPE_MIN: f64 = 4.0 / 3.0;
const SHAPE_MAX: f64 = 32.0 / 9.0;

/// The picture's shape for `aspect_ratio` (width, height), which files from
/// before 2026-12-28 may have: None for `auto`, the display area's own.
/// (21:9 is the 2560x1080 kind, 64:27.)
pub fn shape_of(setting: &str) -> Option<(u32, u32)> {
    match setting {
        "16:9" => Some((16, 9)),
        "16:10" => Some((16, 10)),
        "21:9" => Some((64, 27)),
        "32:9" => Some((32, 9)),
        _ => None,
    }
}
pub fn aspect_of(s: &Settings) -> Option<(u32, u32)> {
    shape_of(s.pc.get("aspect_ratio").map_or("", String::as_str))
}

/// A shape's ratio within the shapes shown; an area's own shape within 1%
/// of 16:9 counts as 16:9 (1366x768 and the like).
fn shape_ratio(shape: Option<(u32, u32)>, area: (u32, u32)) -> f64 {
    match shape {
        Some((x, y)) => (x as f64 / y.max(1) as f64).clamp(SHAPE_MIN, SHAPE_MAX),
        None => {
            let a = area.0.max(1) as f64 / area.1.max(1) as f64;
            if (a * 9.0 / 16.0 - 1.0).abs() < 0.01 { 16.0 / 9.0 } else { a.clamp(SHAPE_MIN, SHAPE_MAX) }
        }
    }
}

/// A size of ratio `a` at most `w` x `h`, in the accepted range: its width a
/// multiple of 16 and its height even (as in all the game's own display
/// modes); exactly 16:9 for 16:9.
fn sized(w: f64, h: f64, a: f64) -> (u32, u32) {
    let mut w = if w / h > a { h * a } else { w };
    // (At most the pixels allowed: w * w / a.)
    let max = RENDER_MAX_PIXELS as f64;
    if w * w / a > max {
        w = (max * a).sqrt();
    }
    // (1080 * 32 / 9 comes out a hair under 3840.)
    let w = (((w + 1e-6).floor() as u32) & !15).clamp(RENDER_MIN.0, RENDER_MAX.0);
    let h = if (a - 16.0 / 9.0).abs() < 1e-9 { w * 9 / 16 } else { (w as f64 / a).round() as u32 };
    (w, (h & !1).clamp(RENDER_MIN.1, RENDER_MAX.1))
}

/// The picture's size for a display area (Resolution on Automatic): the
/// largest size of the picture's shape (`aspect_of`; None: the area's own)
/// inside it.
pub fn render_size_for(w: u32, h: u32, shape: Option<(u32, u32)>) -> (u32, u32) {
    sized(w.max(1) as f64, h.max(1) as f64, shape_ratio(shape, (w, h)))
}

/// The size that a file from before 2026-12-28 means by `render_resolution`:
/// the 16:9 sizes (1280x720 ... 3840x2160) named a height, the width
/// following the picture's shape (`aspect_of`; None: the display area's);
/// other sizes were as written.
pub fn render_size_fixed((w, h): (u32, u32), shape: Option<(u32, u32)>, area: (u32, u32)) -> (u32, u32) {
    let a = shape_ratio(shape, area);
    if w * 9 != h * 16 || (a - 16.0 / 9.0).abs() < 1e-9 {
        return (w, h);
    }
    let (sw, sh) = sized(f64::MAX, h as f64, a);
    // (The preset's own height where the pixels allow.)
    if sw as u64 * h as u64 <= RENDER_MAX_PIXELS { (sw, h) } else { (sw, sh) }
}

/// The windowed client size on a monitor with work area `work`: the
/// picture's, or as much of it in its shape as there is room for with a
/// frame round it. Where that is automatic: as large as the player left the
/// window, else the largest size of the picture's shape (16:9 unless
/// `aspect_ratio` names one) within 3/4 of the work area (exactly 16:9,
/// width a multiple of 32: the picture's size is then the window's).
pub fn window_size(s: &Settings, work: (u32, u32)) -> (u32, u32) {
    let (ww, wh) = work;
    if let Some((w, h)) = s.resolution {
        let room = (ww.saturating_sub(16).max(320) as f64, wh.saturating_sub(40).max(180) as f64);
        let k = (room.0 / w.max(1) as f64).min(room.1 / h.max(1) as f64).min(1.0);
        return ((w as f64 * k) as u32 & !1, (h as f64 * k) as u32 & !1);
    }
    if s.window_width >= 320 && s.window_height >= 180 {
        return (s.window_width.min(ww), s.window_height.min(wh));
    }
    if let Some((x, y)) = aspect_of(s).filter(|&(x, y)| x * 9 != y * 16) {
        let w = ((ww as u64 * 3 / 4).min(wh as u64 * 3 / 4 * x as u64 / y as u64) as u32).max(320) & !31;
        return (w, (w as u64 * y as u64 / x as u64) as u32 & !1);
    }
    let w = ((ww as u64 * 3 / 4).min(wh as u64 * 3 / 4 * 16 / 9) as u32).max(320) & !31;
    (w, w * 9 / 16)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub display_mode: DisplayMode,
    /// "primary" or a monitor's device name (`\\.\DISPLAY2`).
    pub monitor: String,
    /// As large the player left the window; 0 = automatic.
    pub window_width: u32,
    pub window_height: u32,
    /// How large the picture is, a window with it, and the screen in fullscreen
    /// where it can be set to that. None: as the screen is, or the window.
    pub resolution: Option<(u32, u32)>,
    /// Exclusive fullscreen refresh rate in Hz; 0 = the current one.
    pub refresh_rate: u32,
    pub vsync: VSync,
    pub scaling: Scaling,
    pub filter: Filter,
    pub hdr: Hdr,
    pub frame_cap: FrameCap,
    /// "auto" or part of a GPU's name (or its index in the device list).
    pub gpu: String,
    /// Master volume 0-100.
    pub volume: u32,
    pub language: Language,
    pub game_dir: Option<PathBuf>,
    pub update_dir: Option<PathBuf>,
    /// Other programs' implicit Vulkan layers (overlays, capture hooks) load
    /// into the game (off: VK_LOADER_LAYERS_DISABLE=~implicit~).
    pub overlays: bool,
    /// Every setting of the table by its name, as text.
    pub pc: std::collections::BTreeMap<&'static str, String>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings::from_values(&Values::default())
    }
}

impl Settings {
    pub fn from_values(v: &Values) -> Settings {
        let (window_width, window_height) = crate::table::size(&v.get("window_size")).unwrap_or((0, 0));
        let folder = |k: &str| Some(v.get(k)).filter(|f| !f.is_empty()).map(PathBuf::from);
        Settings {
            display_mode: DisplayMode::of(&v.get("display_mode")),
            monitor: v.get("monitor"),
            window_width,
            window_height,
            resolution: crate::table::size(&v.get("resolution")),
            refresh_rate: v.get("refresh_rate").parse().unwrap_or(0),
            vsync: match v.get("vsync").as_str() {
                "off" => VSync::Off,
                "fast" => VSync::Fast,
                _ => VSync::On,
            },
            scaling: if v.get("scaling") == "stretch" { Scaling::Stretch } else { Scaling::Fit },
            filter: if v.get("filter") == "sharp" { Filter::Sharp } else { Filter::Smooth },
            hdr: if v.on("hdr") { Hdr::On } else { Hdr::Off },
            frame_cap: FrameCap::of(&v.get("frame_cap")),
            gpu: v.get("gpu"),
            volume: v.get("volume").parse().unwrap_or(100),
            language: Language::of(&v.get("language")),
            game_dir: folder("game_dir"),
            update_dir: folder("update_dir"),
            overlays: v.on("overlays"),
            pc: crate::table::DEFS.iter().map(|d| (d.key, v.get(d.key))).collect(),
        }
    }
}

impl DisplayMode {
    /// By the setting's value.
    pub fn of(v: &str) -> DisplayMode {
        match v {
            "borderless" => DisplayMode::Borderless,
            "fullscreen" => DisplayMode::Fullscreen,
            _ => DisplayMode::Windowed,
        }
    }
}

impl FrameCap {
    /// By the setting's value.
    pub fn of(v: &str) -> FrameCap {
        match v {
            "display" => FrameCap::Display,
            "off" => FrameCap::Off,
            v => v.parse().map_or(FrameCap::Game, FrameCap::Fps),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> (Settings, Vec<String>) {
        let (v, errs) = Values::parse(text, "");
        (Settings::from_values(&v), errs)
    }

    #[test]
    fn values_and_errors() {
        let (s, errs) = parse("display_mode = Borderless\nresolution = 2560x1440\nrefresh_rate = 144hz\nvsync = fast # tear-free\nvolume = 70\ngame_dir = D:\\Games #1\\TLG\nframe_cap = 10\nbogus = 1\nwindow_width = wide\n");
        assert_eq!(s.display_mode, DisplayMode::Borderless);
        assert_eq!(s.resolution, Some((2560, 1440)));
        assert_eq!(s.refresh_rate, 144);
        assert_eq!(s.vsync, VSync::Fast);
        assert_eq!(s.volume, 70);
        assert_eq!(s.game_dir, Some(PathBuf::from("D:\\Games #1\\TLG")));
        assert_eq!(s.frame_cap, FrameCap::Display);
        assert_eq!(errs.len(), 3, "{errs:?}");
        for (v, want) in [("60 # experimental", FrameCap::Fps(60)), ("display", FrameCap::Display), ("120", FrameCap::Fps(120)), ("off", FrameCap::Off), ("0", FrameCap::Off), ("30", FrameCap::Game), ("165", FrameCap::Fps(165))] {
            let (s, errs) = parse(&format!("frame_cap = {v}\n"));
            assert!(errs.is_empty() && s.frame_cap == want, "{v}: {errs:?}");
        }
    }

    #[test]
    fn hdr_settings() {
        assert_eq!(parse("hdr = off\n").0.hdr, Hdr::Off);
        // (Values and lines of older versions.)
        for text in ["hdr = on\nhdr_white = 0\n", "hdr = game\nnew_shaders = skip\n"] {
            let (s, errs) = parse(text);
            assert!(errs.is_empty() && s.hdr == Hdr::On, "{errs:?}");
        }
        assert_eq!(parse("hdr = maybe\n").1.len(), 1);
    }

    #[test]
    fn languages_and_their_variants() {
        // (The first four also by two letters: "po" is Portuguese, not Polish.)
        for (v, l) in [("sp", Language::Spanish), ("po", Language::Portuguese), ("german", Language::German), ("japanese", Language::Japanese), ("chinese-simplified", Language::ChineseSimplified)] {
            let (s, errs) = parse(&format!("language = {v}\n"));
            assert!(errs.is_empty(), "{v}: {errs:?}");
            assert_eq!(s.language, l, "{v}");
        }
        assert_eq!(parse("language = klingon\n").1.len(), 1);
        // US archives: the US variants; an English-only EU set: English (UK).
        let us = |c: &str| ["enu", "esl", "frc", "ptb"].contains(&c);
        assert_eq!(Language::English.variant(us), Some((1, "enu")));
        assert_eq!(Language::Spanish.variant(us), Some((20, "esl")));
        assert_eq!(Language::German.variant(us), None);
        assert_eq!(Language::available(us).len(), 4);
        let eu = |c: &str| c == "ene";
        assert_eq!(Language::English.variant(eu), Some((18, "ene")));
        assert_eq!(Language::available(eu), vec![(Language::English, 18, "ene")]);
        assert_eq!(variant_label("ene"), "English (UK)");
        // Every variant's code is a distinct system-language code.
        let mut codes: Vec<i32> = Language::ALL.iter().flat_map(|l| l.variants().iter().map(|v| v.0)).collect();
        codes.sort_unstable();
        codes.dedup();
        assert_eq!(codes, (0..=22).collect::<Vec<i32>>());
    }

    #[test]
    fn render_resolution() {
        let (s, errs) = parse("resolution = 2560x1440\n");
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(s.resolution, Some((2560, 1440)));
        let (s, errs) = parse("resolution = 8000x5000\n");
        assert_eq!((s.resolution, errs.len()), (None, 1));
        let (s, errs) = parse("resolution = 5120x1440\n");
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(s.resolution, Some((5120, 1440)));
        let (s, errs) = parse("resolution = 7680x2160\n");
        assert_eq!((s.resolution, errs.len()), (None, 1));
        // The display's own shape (`aspect_ratio = auto`).
        assert_eq!(render_size_for(1920, 1080, None), (1920, 1080));
        assert_eq!(render_size_for(1440, 810, None), (1440, 810));
        assert_eq!(render_size_for(1920, 1200, None), (1920, 1200));
        assert_eq!(render_size_for(3440, 1440, None), (3440, 1440));
        assert_eq!(render_size_for(2560, 1080, None), (2560, 1080));
        assert_eq!(render_size_for(5120, 1440, None), (5120, 1440));
        assert_eq!(render_size_for(1366, 768, None), (1360, 764));
        assert_eq!(render_size_for(5120, 2880, None), (3840, 2160));
        assert_eq!(render_size_for(300, 200, None), (640, 426));
        // A shape chosen.
        assert_eq!(render_size_for(1920, 1200, Some((16, 9))), (1920, 1080));
        assert_eq!(render_size_for(3440, 1440, Some((16, 9))), (2560, 1440));
        assert_eq!(render_size_for(2560, 1440, Some((64, 27))), (2560, 1080));
        assert_eq!(render_size_for(2560, 1440, Some((32, 9))), (2560, 720));
        assert_eq!(render_size_for(1920, 1080, Some((16, 10))), (1728, 1080));
        // The 16:9 presets name a height.
        assert_eq!(render_size_fixed((1920, 1080), None, (2560, 1440)), (1920, 1080));
        assert_eq!(render_size_fixed((1920, 1080), Some((64, 27)), (2560, 1440)), (2560, 1080));
        assert_eq!(render_size_fixed((1920, 1080), None, (3440, 1440)), (2576, 1080));
        assert_eq!(render_size_fixed((1920, 1080), Some((32, 9)), (2560, 1440)), (3840, 1080));
        assert_eq!(render_size_fixed((1920, 1080), Some((16, 10)), (2560, 1440)), (1728, 1080));
        assert_eq!(render_size_fixed((2560, 1080), Some((16, 9)), (2560, 1440)), (2560, 1080));
        let (w, h) = render_size_fixed((3840, 2160), Some((32, 9)), (2560, 1440));
        assert!(render_size_ok((w, h)) && w % 16 == 0 && h % 2 == 0, "{w}x{h}");
        // Automatic windows render 1:1 (work areas of 2560x1440, 1920x1080
        // and 1366x768 screens).
        let mut s = Settings::default();
        for work in [(2560, 1392), (1920, 1032), (1366, 728), (3840, 2112)] {
            let (w, h) = window_size(&s, work);
            assert_eq!(render_size_for(w, h, None), (w, h), "{work:?}");
        }
        assert_eq!(window_size(&s, (2560, 1392)), (1856, 1044));
        s.pc.insert("aspect_ratio", "21:9".into());
        let (w, h) = window_size(&s, (2560, 1392));
        assert_eq!((w, h), (1920, 810));
        assert_eq!(render_size_for(w, h, aspect_of(&s)), (1920, 810));
        // A window as large as the picture, or in its shape as large as the screen has room for.
        s.resolution = Some((1600, 900));
        assert_eq!(window_size(&s, (2560, 1392)), (1600, 900));
        s.resolution = Some((2560, 1440));
        let (w, h) = window_size(&s, (2560, 1392));
        assert!(w < 2560 && h <= 1352 && (w as f32 / h as f32 - 16.0 / 9.0).abs() < 0.01, "{w}x{h}");
    }

    #[test]
    fn every_setting_is_there_as_text() {
        let (s, errs) = parse("sharpening = 150\nshadows = High # sharper\naudio_device = Speakers (Realtek #2)\nmenu_size = 300\nspeakers = 9.1\n");
        assert_eq!((s.pc["sharpening"].as_str(), s.pc["shadows"].as_str()), ("150", "high"));
        assert_eq!(parse("shadows = Ultra").0.pc["shadows"], "high");
        assert_eq!(s.pc["audio_device"], "Speakers (Realtek #2)");
        assert_eq!((s.pc["menu_size"].as_str(), s.pc["speakers"].as_str()), ("100", "auto"));
        assert_eq!(errs.len(), 2, "{errs:?}");
        assert_eq!(s.pc.len(), crate::table::DEFS.len());
    }
}
