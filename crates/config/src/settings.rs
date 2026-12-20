//! Display, frame-rate, audio and game-file settings (`settings.txt` in the
//! user folder). Settings change presentation only - never the game's
//! speed, physics or behaviour. Unknown names and bad values are reported
//! and leave that setting at its default.

use crate::kv::{KvFile, strip_comment};
use std::path::{Path, PathBuf};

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
    /// HDR10 output where Windows HDR is on for the game's monitor (the
    /// game's SDR picture, converted).
    Auto,
    /// As Auto, with the game's own HDR rendering (the PS4 game's HDR mode,
    /// update 1.01; experimental).
    Game,
    /// SDR output always.
    Off,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameCap {
    /// The game's own limit (its flip rate: 30 fps in update 01.03).
    Game,
    /// Up to 60 fps: flips at up to 60 Hz and the game's time step snapped
    /// to 1/60 s near that rate instead of 1/30 s, so game speed stays real
    /// time (not yet played through at 60 fps).
    Fps60,
    /// Up to n fps, above 60 (`HIGH_FRAME_CAPS`): flips no closer than 1/n s,
    /// the game's step in whole 1/360 s ticks as without a limit (real time
    /// at any rate).
    Fps(u16),
    /// No limit (at most 360 fps; the game's step keeps real time at any
    /// rate).
    Off,
}

/// The limits above 60 fps offered (`FrameCap::Fps`).
pub const HIGH_FRAME_CAPS: &[u16] = &[90, 120, 144];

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
            Language::English => &[(1, "enu"), (18, "ene")],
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
        "enu" => "English",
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

/// Frame caps the launcher offers, in its order.
pub const OFFERED_FRAME_CAPS: &[FrameCap] = &[FrameCap::Game, FrameCap::Fps60, FrameCap::Fps(90), FrameCap::Fps(120), FrameCap::Fps(144), FrameCap::Off];

/// What a frame does with an effect whose shader is still being compiled
/// (the first time the game shows it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NewShaders {
    /// Waits for the compile: the game pauses for a moment.
    Wait,
    /// Draws the frame without that effect until its shader is ready: no
    /// pause, the effect may be missing for a moment. (Only effects that
    /// change nothing the game reads back: the rest are waited for.)
    Skip,
}

/// Render resolutions accepted (the tested range): sizes up to these sides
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

/// The picture's shape for PC Settings `aspect_ratio` (width, height):
/// None for `auto`, the display area's own. (21:9 is the 2560x1080 kind,
/// 64:27.)
pub fn aspect_of(s: &Settings) -> Option<(u32, u32)> {
    match s.pc.get("aspect_ratio").map(String::as_str) {
        Some("16:9") => Some((16, 9)),
        Some("16:10") => Some((16, 10)),
        Some("21:9") => Some((64, 27)),
        Some("32:9") => Some((32, 9)),
        _ => None,
    }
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

/// The render size for a display area (`render_resolution = display`): the
/// largest size of the picture's shape (`aspect_of`; None: the area's own)
/// inside it.
pub fn render_size_for(w: u32, h: u32, shape: Option<(u32, u32)>) -> (u32, u32) {
    sized(w.max(1) as f64, h.max(1) as f64, shape_ratio(shape, (w, h)))
}

/// The render size for a fixed `render_resolution`: the 16:9 sizes the
/// settings offer (1280x720 ... 3840x2160) name a height, the width
/// following the picture's shape (`aspect_of`; None: the display area's);
/// other sizes stay as written.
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
/// configured size (within the work area), else the largest size of the
/// picture's shape (16:9 unless `aspect_ratio` names one) within 3/4 of the
/// work area (exactly 16:9, width a multiple of 32: the display render size
/// is then the window's).
pub fn window_size(s: &Settings, work: (u32, u32)) -> (u32, u32) {
    let (ww, wh) = work;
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

/// The settings of the game's PC Settings pages (Options > PC Settings, or
/// F10, while playing; the launcher shows some): name, default and the
/// values accepted - `a|b|c`, `N-M` for a whole number in that range, or `*`
/// for any text. They change presentation only, never the game's speed,
/// physics or behaviour.
pub const PC: &[(&str, &str, &str)] = &[
    // Graphics
    ("upscaler", "off", "off|dlss|xess|fsr"),
    ("upscaling", "off", "off|quality|balanced|performance|ultra_performance"),
    ("sharpening", "100", "0-200"),
    ("shadows", "ps4", "low|ps4|high"),
    ("texture_filtering", "4x", "2x|4x|8x|16x"),
    ("ambient_occlusion", "half", "off|half|full"),
    ("reflections", "on", "on|off"),
    ("volumetric_fog", "on", "on|off"),
    ("light_shafts", "on", "on|off"),
    // Effects
    ("motion_blur", "on", "on|off"),
    ("depth_of_field", "on", "on|off"),
    ("bloom", "on", "on|off"),
    ("chromatic_aberration", "on", "on|off"),
    ("vignette", "on", "on|off"),
    // Display
    ("aspect_ratio", "auto", "auto|16:9|16:10|21:9|32:9"),
    // Interface
    ("button_prompts", "auto", "auto|playstation|xbox|keyboard|off"),
    ("hud_size", "100", "50-150"),
    ("menu_pointer", "on", "on|off"),
    ("skip_intro", "off", "on|off"),
    // Sound
    ("speakers", "auto", "auto|stereo|5.1|7.1|headphones"),
    ("audio_device", "default", "*"),
    // Saves
    ("save_folder", "default", "*"),
    // Extras: content cut from the game that its files still hold
    ("trico_drool", "off", "on|off"),
    ("cut_hints", "off", "on|off"),
    ("e3_slow_motion", "off", "on|off"),
    ("trico_play", "off", "on|off"),
    // First start: the game picks settings that suit the PC, then `done`.
    ("auto_settings", "pending", "pending|done"),
];

/// The PC setting's entry in `PC`.
pub fn pc_entry(key: &str) -> Option<&'static (&'static str, &'static str, &'static str)> {
    PC.iter().find(|e| e.0 == key)
}

/// Whether `value` is one `spec` (a `PC` entry's third field) accepts.
pub fn pc_value_ok(spec: &str, value: &str) -> bool {
    if spec == "*" {
        return !value.is_empty() && !value.contains(['\r', '\n']);
    }
    if let Some((a, b)) = spec.split_once('-').filter(|(a, _)| a.bytes().all(|c| c.is_ascii_digit()) && !a.is_empty()) {
        let (Ok(a), Ok(b), Ok(v)) = (a.parse::<i64>(), b.parse::<i64>(), value.parse::<i64>()) else { return false };
        return (a..=b).contains(&v);
    }
    spec.split('|').any(|v| v == value)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub display_mode: DisplayMode,
    /// "primary" or a monitor's device name (`\\.\DISPLAY2`).
    pub monitor: String,
    /// Windowed client size; 0 = automatic.
    pub window_width: u32,
    pub window_height: u32,
    /// Exclusive fullscreen mode; None = the monitor's current mode.
    pub resolution: Option<(u32, u32)>,
    /// Exclusive fullscreen refresh rate in Hz; 0 = the current one.
    pub refresh_rate: u32,
    /// The size the game renders at; None = the display's (16:9 inside the
    /// fullscreen mode, the monitor, or the window's client area).
    pub render_resolution: Option<(u32, u32)>,
    pub vsync: VSync,
    pub scaling: Scaling,
    pub filter: Filter,
    pub hdr: Hdr,
    /// The brightness of the game's white in HDR output (nits); 0 = Windows'
    /// SDR content brightness for that monitor.
    pub hdr_white: u32,
    pub frame_cap: FrameCap,
    pub new_shaders: NewShaders,
    /// "auto" or part of a GPU's name (or its index in the device list).
    pub gpu: String,
    /// Master volume 0-100.
    pub volume: u32,
    pub language: Language,
    pub game_dir: Option<PathBuf>,
    pub update_dir: Option<PathBuf>,
    /// The launcher closes when the game starts.
    pub close_launcher: bool,
    /// Other programs' implicit Vulkan layers (overlays, capture hooks) load
    /// into the game (off: VK_LOADER_LAYERS_DISABLE=~implicit~).
    pub overlays: bool,
    /// The PC Settings pages' values (`PC`), every one present.
    pub pc: std::collections::BTreeMap<&'static str, String>,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            display_mode: DisplayMode::Windowed,
            monitor: "primary".into(),
            window_width: 0,
            window_height: 0,
            resolution: None,
            refresh_rate: 0,
            render_resolution: None,
            vsync: VSync::On,
            scaling: Scaling::Fit,
            filter: Filter::Smooth,
            hdr: Hdr::Auto,
            hdr_white: 200,
            frame_cap: FrameCap::Game,
            new_shaders: NewShaders::Wait,
            gpu: "auto".into(),
            volume: 100,
            language: Language::English,
            game_dir: None,
            update_dir: None,
            close_launcher: false,
            overlays: true,
            pc: PC.iter().map(|&(k, d, _)| (k, d.to_string())).collect(),
        }
    }
}

/// The range of `hdr_white` (nits) besides 0.
pub const HDR_WHITE_MIN: u32 = 80;
pub const HDR_WHITE_MAX: u32 = 1000;

/// The commented file written on first use.
pub const TEMPLATE: &str = "\
# The Last Guardian (tlg): display and game settings. The launcher edits
# this file. Changes apply at the next start. Delete the file for defaults.

# windowed, borderless (whole monitor, no mode change) or fullscreen
# (exclusive, uses resolution and refresh_rate). Alt+Enter or F11 switches.
display_mode = windowed
# primary, or a monitor's device name such as \\\\.\\DISPLAY2.
monitor = primary
# Window size in pixels. 0 = automatic (16:9, about 3/4 of the screen).
window_width = 0
window_height = 0
# Exclusive fullscreen: WIDTHxHEIGHT and Hz, or desktop (the current mode).
resolution = desktop
refresh_rate = desktop
# The game's render size: display (the screen's or window's) or
# WIDTHxHEIGHT, e.g. 1280x720 (faster) or 3840x2160 (sharper).
render_resolution = display
# on (no tearing), fast (no tearing, less lag) or off (least lag, may tear).
vsync = on
# fit keeps the picture's shape (black bars), stretch fills the window.
scaling = fit
# smooth (bilinear) or sharp (nearest pixel) scaling.
filter = smooth
# auto = HDR10 when Windows HDR is on, game = also the game's own HDR
# rendering (experimental), off = always SDR.
hdr = auto
# HDR white in nits, 80-1000 (200 is a bright SDR screen). 0 = Windows' SDR
# content brightness.
hdr_white = 200
# game = the game's own 30 fps, 60, 90, 120 or 144 = up to that many fps
# (needs a fast PC, game speed stays the same), off = no limit (up to 360
# fps, played far less that way).
frame_cap = game
# Effects compile their shaders on first use. wait = a short pause, skip =
# no pause (the effect may be missing for a moment).
new_shaders = wait
# auto (a discrete GPU first) or part of the graphics card's name.
gpu = auto
# Master volume, 0-100.
volume = 100
# The game's language (one the game files hold): english, spanish, french,
# portuguese, german, italian, dutch, russian, polish, finnish, swedish,
# danish, norwegian, turkish, arabic, japanese, korean, chinese-traditional
# or chinese-simplified.
language = english
# The game folders (the launcher sets these).
game_dir =
update_dir =
# The launcher closes when the game starts (on/off).
close_launcher = off
# Other programs' overlays and capture hooks (Vulkan layers): on, or off if
# one of them crashes the game.
overlays = on

# The game's PC Settings (Options > PC Settings, or F10) change these.
# Anti-aliasing: off (the game's SMAA), dlss, xess or fsr.
upscaler = off
# Upscaling (at the next start): off, quality (67%), balanced (58%),
# performance (50%) or ultra_performance (33%).
upscaling = off
# Sharpening, 0-200 (100 is the game's own).
sharpening = 100
# Shadows (at the next start): low, ps4 or high.
shadows = ps4
# Texture filtering: 2x, 4x (PS4), 8x or 16x.
texture_filtering = 4x
# Ambient occlusion: off, half (PS4) or full.
ambient_occlusion = half
# Reflections, volumetric fog and light shafts (on/off).
reflections = on
volumetric_fog = on
light_shafts = on
# Camera effects (on/off).
motion_blur = on
depth_of_field = on
bloom = on
chromatic_aberration = on
vignette = on
# Aspect ratio: auto (the display's), 16:9, 16:10, 21:9 or 32:9.
aspect_ratio = auto
# Button prompts: auto (the device in use), playstation, xbox, keyboard or
# off (hidden).
button_prompts = auto
# Menu and HUD size, 50-150 (%).
hud_size = 100
# A mouse pointer in the menus (on/off).
menu_pointer = on
# Skip the intro logos (on/off).
skip_intro = off
# Speakers: auto (as in Windows), stereo, 5.1, 7.1 or headphones (Windows
# Sonic or Dolby Atmos for Headphones).
speakers = auto
# Sound device: default or a device's name.
audio_device = default
# Saved games folder: default or a folder.
save_folder = default
# Extras, cut from the game but still in its files (on/off): Trico's drool,
# cut narrator lines, the E3 demo's slow motion at the bridge jump, and
# Trico playing with the boy.
trico_drool = off
cut_hints = off
e3_slow_motion = off
trico_play = off
# pending: the game picks settings for this PC at the next start (then done).
auto_settings = pending
";

fn flag(v: &str) -> Option<bool> {
    match v.to_ascii_lowercase().as_str() {
        "on" | "true" | "yes" | "1" => Some(true),
        "off" | "false" | "no" | "0" => Some(false),
        _ => None,
    }
}

fn on_off(b: bool) -> &'static str {
    if b { "on" } else { "off" }
}

impl Settings {
    /// Settings from a file's text over the defaults, with a message per
    /// line that could not be used.
    pub fn parse(text: &str) -> (Settings, Vec<String>) {
        Self::from_kv(&KvFile::parse(text))
    }

    pub fn from_kv(f: &KvFile) -> (Settings, Vec<String>) {
        let mut s = Settings::default();
        let mut errs = Vec::new();
        for (_, k, raw) in f.entries() {
            // (Paths are taken as written: they may contain '#'.)
            let v = if k.ends_with("_dir") || k == "monitor" || pc_entry(&k).is_some_and(|e| e.2 == "*") { raw } else { strip_comment(raw) };
            let lv = v.to_ascii_lowercase();
            let bad = |what: &str| format!("settings.txt: '{k} = {v}': want {what}");
            let num = |v: &str| v.parse::<u32>().ok();
            match k.as_str() {
                "display_mode" => match lv.as_str() {
                    "windowed" | "window" => s.display_mode = DisplayMode::Windowed,
                    "borderless" => s.display_mode = DisplayMode::Borderless,
                    "fullscreen" | "exclusive" => s.display_mode = DisplayMode::Fullscreen,
                    _ => errs.push(bad("windowed, borderless or fullscreen")),
                },
                "monitor" => s.monitor = if v.is_empty() { "primary".into() } else { v.to_string() },
                "window_width" => match num(v) {
                    Some(n) => s.window_width = n,
                    None => errs.push(bad("a number of pixels")),
                },
                "window_height" => match num(v) {
                    Some(n) => s.window_height = n,
                    None => errs.push(bad("a number of pixels")),
                },
                "resolution" => {
                    if lv == "desktop" || lv.is_empty() {
                        s.resolution = None;
                    } else {
                        match lv.split_once('x').and_then(|(w, h)| Some((num(w.trim())?, num(h.trim())?))).filter(|&(w, h)| w >= 320 && h >= 200) {
                            Some(r) => s.resolution = Some(r),
                            None => errs.push(bad("WIDTHxHEIGHT or desktop")),
                        }
                    }
                }
                "refresh_rate" => {
                    if lv == "desktop" || lv.is_empty() {
                        s.refresh_rate = 0;
                    } else {
                        match num(lv.trim_end_matches("hz").trim()) {
                            Some(n) => s.refresh_rate = n,
                            None => errs.push(bad("a rate in Hz or desktop")),
                        }
                    }
                }
                "render_resolution" => {
                    if lv == "display" || lv == "auto" || lv.is_empty() {
                        s.render_resolution = None;
                    } else {
                        match lv.split_once('x').and_then(|(w, h)| Some((num(w.trim())?, num(h.trim())?))).filter(|&r| render_size_ok(r)) {
                            Some(r) => s.render_resolution = Some(r),
                            None => errs.push(bad(&format!(
                                "WIDTHxHEIGHT ({}x{} to {}x{}, at most 3840x2160's pixels) or display",
                                RENDER_MIN.0, RENDER_MIN.1, RENDER_MAX.0, RENDER_MAX.1
                            ))),
                        }
                    }
                }
                "vsync" => match lv.as_str() {
                    "on" | "fifo" => s.vsync = VSync::On,
                    "off" | "immediate" => s.vsync = VSync::Off,
                    "fast" | "mailbox" => s.vsync = VSync::Fast,
                    _ => errs.push(bad("on, off or fast")),
                },
                "scaling" => match lv.as_str() {
                    "fit" => s.scaling = Scaling::Fit,
                    "stretch" => s.scaling = Scaling::Stretch,
                    _ => errs.push(bad("fit or stretch")),
                },
                "filter" => match lv.as_str() {
                    "smooth" | "linear" => s.filter = Filter::Smooth,
                    "sharp" | "nearest" => s.filter = Filter::Sharp,
                    _ => errs.push(bad("smooth or sharp")),
                },
                "hdr" => match lv.as_str() {
                    "auto" | "on" => s.hdr = Hdr::Auto,
                    "game" => s.hdr = Hdr::Game,
                    "off" => s.hdr = Hdr::Off,
                    _ => errs.push(bad("auto, game or off")),
                },
                "hdr_white" => match num(lv.trim_end_matches("nits").trim()).filter(|&n| n == 0 || (HDR_WHITE_MIN..=HDR_WHITE_MAX).contains(&n)) {
                    Some(n) => s.hdr_white = n,
                    None => errs.push(bad(&format!("a brightness in nits, {HDR_WHITE_MIN}-{HDR_WHITE_MAX}, or 0 (Windows' SDR content brightness)"))),
                },
                "frame_cap" => match lv.as_str() {
                    "game" | "30" => s.frame_cap = FrameCap::Game,
                    "60" => s.frame_cap = FrameCap::Fps60,
                    "off" | "uncapped" | "0" => s.frame_cap = FrameCap::Off,
                    v => match v.parse::<u16>().ok().filter(|n| HIGH_FRAME_CAPS.contains(n)) {
                        Some(n) => s.frame_cap = FrameCap::Fps(n),
                        None => errs.push(bad("game, 60, 90, 120, 144 or off")),
                    },
                },
                "new_shaders" => match lv.as_str() {
                    "wait" => s.new_shaders = NewShaders::Wait,
                    "skip" => s.new_shaders = NewShaders::Skip,
                    _ => errs.push(bad("wait or skip")),
                },
                "gpu" => s.gpu = if v.is_empty() { "auto".into() } else { v.to_string() },
                "volume" => match num(v).filter(|&n| n <= 100) {
                    Some(n) => s.volume = n,
                    None => errs.push(bad("0-100")),
                },
                // (The first four also by their first two letters, as before.)
                "language" => match Language::ALL.iter().enumerate().find(|&(i, l)| l.key() == lv || (i < 4 && l.key()[..2] == lv)) {
                    Some((_, &l)) => s.language = l,
                    None => errs.push(bad("english, spanish, french, portuguese, german, italian, japanese, ... (see the launcher)")),
                },
                "game_dir" => s.game_dir = (!v.is_empty()).then(|| PathBuf::from(v)),
                "update_dir" => s.update_dir = (!v.is_empty()).then(|| PathBuf::from(v)),
                "close_launcher" => match flag(v) {
                    Some(b) => s.close_launcher = b,
                    None => errs.push(bad("on or off")),
                },
                "overlays" => match flag(v) {
                    Some(b) => s.overlays = b,
                    None => errs.push(bad("on or off")),
                },
                _ => match pc_entry(&k) {
                    // (Text values as written; the others in lower case.
                    // 0.8.0's Ultra shadows are High: its map did not fit
                    // the game's graphics memory - GitHub issue #12.)
                    Some(&(name, _, spec)) => {
                        let v = if spec == "*" { v.to_string() } else { lv.clone() };
                        let v = if name == "shadows" && v == "ultra" { "high".to_string() } else { v };
                        if pc_value_ok(spec, &v) {
                            s.pc.insert(name, v);
                        } else {
                            errs.push(bad(&spec.replace('|', ", ")));
                        }
                    }
                    None => errs.push(format!("settings.txt: unknown setting '{k}'")),
                },
            }
        }
        (s, errs)
    }

    /// Loads `path` (the defaults if it does not exist yet).
    pub fn load(path: &Path) -> (Settings, Vec<String>) {
        match KvFile::load(path) {
            Ok(f) => Self::from_kv(&f),
            Err(e) => (Settings::default(), vec![format!("{}: {e}", path.display())]),
        }
    }

    /// Writes every setting into `f` (other lines kept).
    pub fn store(&self, f: &mut KvFile) {
        let mode = match self.display_mode {
            DisplayMode::Windowed => "windowed",
            DisplayMode::Borderless => "borderless",
            DisplayMode::Fullscreen => "fullscreen",
        };
        f.set("display_mode", mode);
        f.set("monitor", &self.monitor);
        f.set("window_width", &self.window_width.to_string());
        f.set("window_height", &self.window_height.to_string());
        f.set("resolution", &self.resolution.map_or("desktop".to_string(), |(w, h)| format!("{w}x{h}")));
        f.set("refresh_rate", &if self.refresh_rate == 0 { "desktop".to_string() } else { self.refresh_rate.to_string() });
        f.set("render_resolution", &self.render_resolution.map_or("display".to_string(), |(w, h)| format!("{w}x{h}")));
        f.set("vsync", match self.vsync {
            VSync::On => "on",
            VSync::Off => "off",
            VSync::Fast => "fast",
        });
        f.set("scaling", match self.scaling {
            Scaling::Fit => "fit",
            Scaling::Stretch => "stretch",
        });
        f.set("filter", match self.filter {
            Filter::Smooth => "smooth",
            Filter::Sharp => "sharp",
        });
        f.set("hdr", match self.hdr {
            Hdr::Auto => "auto",
            Hdr::Game => "game",
            Hdr::Off => "off",
        });
        f.set("hdr_white", &self.hdr_white.to_string());
        f.set("frame_cap", &match self.frame_cap {
            FrameCap::Game => "game".to_string(),
            FrameCap::Fps60 => "60".to_string(),
            FrameCap::Fps(n) => n.to_string(),
            FrameCap::Off => "off".to_string(),
        });
        f.set("new_shaders", match self.new_shaders {
            NewShaders::Wait => "wait",
            NewShaders::Skip => "skip",
        });
        f.set("gpu", &self.gpu);
        f.set("volume", &self.volume.to_string());
        f.set("language", self.language.key());
        f.set("game_dir", &self.game_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_default());
        f.set("update_dir", &self.update_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_default());
        f.set("close_launcher", on_off(self.close_launcher));
        f.set("overlays", on_off(self.overlays));
        for (k, v) in &self.pc {
            f.set(k, v);
        }
    }

    /// Saves into `path`, keeping the file's comments (the commented
    /// template for a new file).
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut f = KvFile::load(path)?;
        if f.entries().next().is_none() {
            f = KvFile::parse(TEMPLATE);
        }
        self.store(&mut f);
        f.save(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_is_the_defaults() {
        let (s, errs) = Settings::parse(TEMPLATE);
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(s, Settings::default());
        assert_eq!(s.monitor, "primary");
    }

    #[test]
    fn values_and_errors() {
        let (s, errs) = Settings::parse(
            "display_mode = Borderless\nresolution = 2560x1440\nrefresh_rate = 144hz\nvsync = fast # tear-free\nvolume = 70\ngame_dir = D:\\Games #1\\TLG\nframe_cap = 45\nbogus = 1\nwindow_width = wide\n",
        );
        assert_eq!(s.display_mode, DisplayMode::Borderless);
        assert_eq!(s.resolution, Some((2560, 1440)));
        assert_eq!(s.refresh_rate, 144);
        assert_eq!(s.vsync, VSync::Fast);
        assert_eq!(s.volume, 70);
        assert_eq!(s.game_dir, Some(PathBuf::from("D:\\Games #1\\TLG")));
        assert_eq!(s.frame_cap, FrameCap::Game);
        assert_eq!(errs.len(), 3, "{errs:?}");
        let (s, errs) = Settings::parse("frame_cap = 60 # experimental\n");
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(s.frame_cap, FrameCap::Fps60);
        // The limits above 60 offered; others are refused (the default stays).
        let (s, errs) = Settings::parse("frame_cap = 120\n");
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(s.frame_cap, FrameCap::Fps(120));
        let (s, errs) = Settings::parse("frame_cap = 165\n");
        assert_eq!((s.frame_cap, errs.len()), (FrameCap::Game, 1));
    }

    #[test]
    fn hdr_settings() {
        let (s, errs) = Settings::parse("hdr = off\nhdr_white = 300 nits\n");
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!((s.hdr, s.hdr_white), (Hdr::Off, 300));
        let (s, errs) = Settings::parse("hdr = on\nhdr_white = 0\n");
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!((s.hdr, s.hdr_white), (Hdr::Auto, 0));
        assert_eq!(Settings::parse("hdr = game\n").0.hdr, Hdr::Game);
        assert_eq!(Settings::parse("hdr_white = 20\nhdr = maybe\n").1.len(), 2);
        // Written and read back.
        let mut f = KvFile::parse(TEMPLATE);
        Settings { hdr: Hdr::Off, hdr_white: 250, ..Settings::default() }.store(&mut f);
        let (s, _) = Settings::from_kv(&f);
        assert_eq!((s.hdr, s.hdr_white), (Hdr::Off, 250));
    }

    #[test]
    fn languages_and_their_variants() {
        // (The first four also by two letters: "po" is Portuguese, not Polish.)
        for (v, l) in [("sp", Language::Spanish), ("po", Language::Portuguese), ("german", Language::German), ("japanese", Language::Japanese), ("chinese-simplified", Language::ChineseSimplified)] {
            let (s, errs) = Settings::parse(&format!("language = {v}\n"));
            assert!(errs.is_empty(), "{v}: {errs:?}");
            assert_eq!(s.language, l, "{v}");
        }
        assert_eq!(Settings::parse("language = klingon\n").1.len(), 1);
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
        let (s, errs) = Settings::parse("render_resolution = 2560x1440\n");
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(s.render_resolution, Some((2560, 1440)));
        let (s, errs) = Settings::parse("render_resolution = 8000x5000\n");
        assert_eq!((s.render_resolution, errs.len()), (None, 1));
        let (s, errs) = Settings::parse("render_resolution = 5120x1440\n");
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(s.render_resolution, Some((5120, 1440)));
        let (s, errs) = Settings::parse("render_resolution = 7680x2160\n");
        assert_eq!((s.render_resolution, errs.len()), (None, 1));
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
    }

    #[test]
    fn pc_settings() {
        let (s, errs) = Settings::parse("sharpening = 150
shadows = High # sharper
audio_device = Speakers (Realtek #2)
hud_size = 300
speakers = 9.1
");
        assert_eq!(s.pc["sharpening"], "150");
        assert_eq!(s.pc["shadows"], "high");
        assert_eq!(Settings::parse("shadows = Ultra").0.pc["shadows"], "high");
        assert_eq!(s.pc["audio_device"], "Speakers (Realtek #2)");
        assert_eq!((s.pc["hud_size"].as_str(), s.pc["speakers"].as_str()), ("100", "auto"));
        assert_eq!(errs.len(), 2, "{errs:?}");
        assert!(PC.iter().all(|&(_, d, spec)| pc_value_ok(spec, d)));
        let mut f = KvFile::parse(TEMPLATE);
        s.store(&mut f);
        assert_eq!(Settings::from_kv(&f).0, s);
    }

    #[test]
    fn store_round_trips() {
        let s = Settings {
            display_mode: DisplayMode::Fullscreen,
            monitor: r"\\.\DISPLAY2".into(),
            resolution: Some((1920, 1080)),
            render_resolution: Some((1280, 720)),
            refresh_rate: 60,
            vsync: VSync::Off,
            filter: Filter::Sharp,
            frame_cap: FrameCap::Fps60,
            new_shaders: NewShaders::Skip,
            game_dir: Some(PathBuf::from(r"E:\TLG\CUSA03627")),
            close_launcher: true,
            overlays: false,
            ..Settings::default()
        };
        let mut f = KvFile::parse(TEMPLATE);
        s.store(&mut f);
        let (back, errs) = Settings::from_kv(&f);
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(back, s);
        assert!(f.text().starts_with("# The Last Guardian (tlg)"));
    }
}
