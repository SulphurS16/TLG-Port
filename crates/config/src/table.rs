//! Every PC setting once: the page it stands on, its name in the player's file, its name and help as the game's pages and the launcher show them, what it may be and what it is at first; the pages; and how
//! each value reads. **A new setting is one line in `DEFS`**: file, launcher and the game's pages follow.
//!
//! What the game's side can't do yet is here already and marked `.later()` (or stands in `LATER`, for single values): it is read and kept, but nobody is shown it. Whoever teaches the game takes the mark away.
//!
//! (After another port, `crates/config/src/table.rs`. Texts are short, without colons and semicolons: the owner, 2026-12-24. Their translations: `words`.)

use crate::Values;
use crate::bindings::LAYOUT;
use crate::screens::Screen;
use crate::settings::{self, Language};

/// Values and how each reads.
type Names = &'static [(&'static str, &'static str)];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Toggle,
    Choice(Names),
    /// A whole number: the lowest, the highest and the step offered, and what stands after it.
    Slider(i32, i32, i32, &'static str),
    /// The same in hundredths, which the file has as a part of one: 1.5 for 150 %.
    Share(i32, i32, i32),
    /// One of these words or a number between two.
    Number(Names, i32, i32),
    /// A word (and how it reads) or a size in points, `1920x1080`; the sizes offered.
    Size(&'static str, &'static str, &'static [&'static str]),
    /// A key's name.
    Key,
    /// What the PC has (`values`), a folder, a name.
    Text,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    Game,
    Display,
    Graphics,
    Image,
    Effects,
    Controls,
    General,
    Saves,
    Extras,
    /// No page: the port's own notes, and what has a place of its own.
    None,
}

/// Who shows a setting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shown {
    Both,
    Launcher,
    /// Nobody yet: the game can't do it so far.
    Later,
}

#[derive(Clone, Copy, Debug)]
pub struct Def {
    pub page: Page,
    pub key: &'static str,
    pub label: &'static str,
    pub help: &'static str,
    pub kind: Kind,
    pub default: &'static str,
    /// It stands in `input.txt`, not in `settings.txt`.
    pub input: bool,
    /// Changed while the game runs, it counts from the next start on.
    pub start: bool,
    pub shown: Shown,
}

const fn d(page: Page, key: &'static str, label: &'static str, help: &'static str, kind: Kind, default: &'static str) -> Def {
    Def { page, key, label, help, kind, default, input: false, start: false, shown: Shown::Both }
}
impl Def {
    const fn input(self) -> Def {
        Def { input: true, ..self }
    }
    const fn start(self) -> Def {
        Def { start: true, ..self }
    }
    const fn launcher(self) -> Def {
        Def { shown: Shown::Launcher, ..self }
    }
    const fn later(self) -> Def {
        Def { shown: Shown::Later, ..self }
    }
}

use Kind::{Choice, Key, Number, Share, Size, Slider, Text, Toggle};
use Page::{Controls, Display, Effects, Extras, Game, General, Graphics, Image, None as Nowhere, Saves};

const LATENCY: Names = &[("off", "Off"), ("on", "On"), ("reflex", "NVIDIA Reflex"), ("boost", "Reflex + Boost"), ("antilag", "AMD Anti-Lag 2")];
const SHAPES: Names = &[("auto", "Automatic"), ("16:9", "16 x 9"), ("16:10", "16 x 10"), ("21:9", "21 x 9 (Ultrawide)"), ("32:9", "32 x 9 (Super Ultrawide)")];
pub const SIZES: &[&str] = &["1280x720", "1600x900", "1920x1080", "2560x1440", "3200x1800", "3840x2160"];
const WHITES: Names = &[("0", "Same as Desktop"), ("150", "150"), ("200", "200"), ("250", "250"), ("300", "300 (PS4)"), ("400", "400"), ("500", "500")];
const CAPS: Names = &[("game", "30"), ("60", "60"), ("90", "90"), ("120", "120"), ("144", "144"), ("165", "165"), ("240", "240"), ("display", "Display"), ("off", "Unlimited")];
const SCALES: Names = &[("200", "200 % (Supersampling)"), ("150", "150 %"), ("125", "125 %"), ("100", "100 % (Native)"), ("77", "77 % (Ultra Quality)"), ("67", "67 % (Quality)"), ("58", "58 % (Balanced)"), ("50", "50 % (Performance)"), ("33", "33 % (Ultra Performance)")];
const DETAILS: Names = &[("50", "50 %"), ("75", "75 %"), ("100", "100 % (PS4)"), ("150", "150 %"), ("200", "200 %"), ("300", "300 %")];
const PROMPTS: Names = &[("auto", "Automatic"), ("keyboard", "Keyboard & Mouse"), ("xbox", "Xbox"), ("playstation", "PlayStation"), ("off", "Off")];
const SPEAKERS: Names = &[("auto", "Automatic"), ("stereo", "Stereo"), ("5.1", "5.1 Surround"), ("7.1", "7.1 Surround"), ("headphones", "Headphones")];

#[rustfmt::skip]
pub const DEFS: &[Def] = &[
    // (Pages, order, names and helps are another port's wherever both have the same: the owner, 2026-12-26. What only this port has stands behind them.)
    d(Display, "frame_cap", "Frame Rate Limit", "The most frames per second.", Number(CAPS, OWN_RATES.0, OWN_RATES.1), "game"),
    d(Display, "vsync", "V-Sync", "Stops tearing. Off has the least delay.", Choice(&[("on", "On"), ("fast", "Fast"), ("off", "Off")]), "on"),
    d(Display, "low_latency", "Low Latency", "Starts each frame as late as possible for faster response.", Choice(LATENCY), "on"),
    d(Display, "frames_between", "Frames In Between", "Draws more frames for smoother motion when the card has time.", Choice(&[("off", "Off"), ("auto", "Automatic"), ("1", "1"), ("2", "2"), ("3", "3")]), "auto"),
    d(Display, "render_resolution", "Resolution", "The size of the picture.", Size("display", "Automatic", SIZES), "display").start(),
    d(Display, "aspect_ratio", "Aspect Ratio", "A wider picture shows more to the sides.", Choice(SHAPES), "auto").start(),
    d(Display, "display_mode", "Window Mode", "Alt+Enter switches between a window and the whole screen.", Choice(&[("windowed", "Windowed"), ("borderless", "Borderless"), ("fullscreen", "Fullscreen")]), "windowed"),
    d(Display, "monitor", "Monitor", "The screen the game is on.", Text, "primary").start(),
    d(Display, "refresh_rate", "Refresh Rate", "The screen's rate in fullscreen.", Number(&[("desktop", "Automatic")], 1, 1000), "desktop").start(),
    d(Display, "resolution", "Fullscreen Resolution", "The screen's size in fullscreen.", Size("desktop", "Automatic", &[]), "desktop").start(),
    d(Display, "window_size", "Window Size", "The size of the window.", Size("auto", "Automatic", SIZES), "auto").start(),
    d(Display, "scaling", "Image Shape", "How the picture fits a window of another shape.", Choice(&[("fit", "Black Bars"), ("stretch", "Stretch")]), "fit").start(),
    d(Display, "filter", "Window Scaling", "How the picture is enlarged to the window.", Choice(&[("smooth", "Smooth"), ("sharp", "Sharp")]), "smooth"),
    d(Display, "gpu", "Graphics Card", "The card that draws the game.", Text, "auto").start(),
    d(Display, "performance", "Performance Overlay", "Shows the frame rate and more in the corner.", Choice(&[("off", "Off"), ("small", "Small"), ("full", "Full")]), "off"),

    d(Graphics, PRESET, "Quality Preset", "Sets filtering, shadows and detail together.", Choice(&[("custom", "Custom"), ("low", "Low"), ("ps4", "PS4"), ("high", "High"), ("max", "Max")]), "ps4"),
    d(Graphics, "texture_filtering", "Texture Filtering", "Keeps textures sharp at an angle.", Choice(&[("2x", "2x"), ("4x", "4x (PS4)"), ("8x", "8x"), ("16x", "16x")]), "4x"),
    d(Graphics, "shadows", "Shadow Quality", "How sharp shadows are.", Choice(&[("low", "Low"), ("ps4", "PS4"), ("high", "High")]), "ps4").start(),
    d(Graphics, "detail_distance", "Detail Distance", "How far away models keep their detail.", Number(DETAILS, 50, 400), "100"),
    d(Graphics, "ambient_occlusion", "Ambient Occlusion", "Soft shading in corners.", Choice(&[("off", "Off"), ("half", "Half Resolution"), ("full", "Full Resolution")]), "half"),
    d(Graphics, "ray_traced_ao", "Ray-Traced AO", "Truer shading in corners.", Choice(&[("off", "Off"), ("half", "Half Resolution"), ("on", "Full Resolution")]), "off"),
    d(Graphics, "ray_traced_shadows", "Ray-Traced Shadows", "Truer shadows of the sun.", Toggle, "off"),
    d(Graphics, "field_of_view", "Field of View", "How much you see at once.", Number(&[("0", "Default")], -10, 40), "0"),
    d(Graphics, "camera_distance", "Camera Distance", "How far the camera stays behind you.", Number(&[("100", "Default")], 60, 200), "100"),

    d(Image, "upscaler", "Anti-Aliasing", "Smooths edges. DLSS, FSR and XeSS also upscale at a lower Render Scale.", Choice(&[("off", "Game's Filter"), ("dlss", "NVIDIA DLSS"), ("fsr", "AMD FSR"), ("xess", "Intel XeSS")]), "off"),
    d(Image, "render_scale", "Render Scale", "Lower is faster. Higher is smoother.", Number(SCALES, 33, 200), "100").start(),
    d(Image, "sharpening", "Sharpening", "Makes the picture crisper.", Slider(0, 200, 10, " %"), "100"),
    d(Image, "hdr", "HDR", "Needs HDR turned on in the system.", Choice(&[("auto", "Automatic"), ("off", "Off")]), "auto"),
    d(Image, "hdr_white", "HDR Brightness", "How bright white is in HDR.", Number(WHITES, 80, 1000), "300"),
    d(Image, "hud_scale", "HUD Size", "The size of the HUD.", Slider(50, 150, 5, " %"), "100"),
    d(Image, "hud_margin", "HUD Edge Distance", "How far the HUD stays from the screen's edges.", Slider(0, 10, 2, " %"), "0"),
    d(Image, "hud_width", "HUD Width", "Where the HUD sits on wide screens.", Choice(&[("frame", "Centred"), ("full", "Full Width")]), "frame"),
    d(Image, "menu_size", "Menu Size", "The size of the menus.", Slider(60, 110, 5, " %"), "100"),

    d(Effects, "motion_blur", "Motion Blur", "Blurs fast movement.", Toggle, "on"),
    d(Effects, "depth_of_field", "Depth of Field", "Blurs what is out of focus.", Toggle, "on"),
    d(Effects, "bloom", "Bloom", "A glow around bright lights.", Toggle, "on"),
    d(Effects, "vignette", "Vignette", "Darker corners of the picture.", Toggle, "on"),
    d(Effects, "chromatic_aberration", "Chromatic Aberration", "Colour fringes in light shafts.", Toggle, "on"),
    d(Effects, "reflections", "Reflections", "Reflections on water and wet surfaces.", Toggle, "on"),
    d(Effects, "volumetric_fog", "Volumetric Fog", "Fog that light shines through.", Toggle, "on"),
    d(Effects, "light_shafts", "Light Shafts", "Rays of light through mist and gaps.", Toggle, "on"),

    d(Controls, "mouse_sensitivity_x", "Mouse Sensitivity", "How fast the mouse turns the camera.", Share(10, 300, 10), "1").input(),
    d(Controls, "mouse_sensitivity_y", "Vertical Sensitivity", "How fast the mouse turns the camera up and down.", Share(10, 300, 10), "1").input(),
    d(Controls, "mouse_invert_x", "Invert Mouse X", "Moving the mouse right looks left.", Toggle, "off").input(),
    d(Controls, "mouse_invert_y", "Invert Mouse Y", "Moving the mouse forward looks down.", Toggle, "off").input(),
    d(Controls, "button_prompts", "Button Prompts", "The buttons the game shows. Automatic follows the last device used.", Choice(PROMPTS), "auto"),
    d(Controls, "mouse_look", "Mouse Look", "The mouse turns the camera.", Toggle, "on").input(),
    d(Controls, LAYOUT, "Controller Layout", "What the controller's buttons do.", Choice(&[("custom", "Custom"), ("modern", "Modern"), ("ps4", "PS4")]), "modern").input(),
    d(Controls, "vibration", "Vibration", "How strongly the controller vibrates.", Slider(0, 100, 10, " %"), "100"),

    d(General, "speakers", "Speaker Setup", "Headphones needs Windows Sonic or Dolby Atmos.", Choice(SPEAKERS), "auto"),
    d(General, "audio_device", "Audio Device", "The device that plays the sound.", Text, "default"),
    d(General, "volume", "Volume", "How loud the game is.", Slider(0, 100, 5, " %"), "100"),
    d(General, "mute_in_background", "Mute in Background", "Mutes the game while another window is in front.", Toggle, "on"),
    d(General, "pause_in_background", "Pause in Background", "Pauses the game while another window is in front.", Toggle, "off"),
    d(General, "skip_intro", "Skip Intro Logos", "Starts at the title screen.", Toggle, "off").start(),
    d(General, "language", "Language", "The language of voices and texts.", Text, "english").start(),

    d(Saves, "save_folder", "Save Folder", "Where saves are kept.", Text, "default"),
    d(Saves, "save_backups", "Save Backups", "How many backups to keep.", Number(&[("0", "Off")], 1, 200), "20"),

    d(Extras, "trico_drool", "Trico's Drool", "Trico drools over the smell pots. Cut before release.", Toggle, "off"),
    d(Extras, "cut_hints", "Cut Narration", "Hints cut before release. They don't count for the hints trophy.", Toggle, "off"),
    d(Extras, "e3_slow_motion", "E3 Slow Motion", "The jump at the collapsing bridge slows down as in the E3 demo.", Toggle, "off"),
    d(Extras, "trico_play", "Trico Plays", "Trico now and then sniffs and paws the boy. Cut before release.", Toggle, "off"),

    d(Game, "game_dir", "Game Folder", "The folder of the game, version 01.00.", Text, "").launcher(),
    d(Game, "update_dir", "Update Folder", "The folder of update 01.03. Empty if the game folder holds it.", Text, "").launcher(),
    d(Game, "overlays", "Overlays", "Other programs draw over the game. Off helps if one crashes it.", Toggle, "on").launcher(),
    d(Game, "check_updates", "Check for Updates", "Looks for a new version at every start.", Toggle, "on").launcher(),

    d(Nowhere, "release_mouse", "Free the Mouse", "The key that lets go of the mouse.", Key, "F1").input(),
    d(Nowhere, "auto_settings", "First Start", "While it is pending, the first start picks what suits the PC.", Choice(&[("pending", "Pending"), ("done", "Done")]), "done"),
];

/// Values prepared here that the game can't do yet (`*`: a number of the player's own).
pub const LATER: &[(&str, &str)] = &[];

/// Settings of versions before that do nothing any more: their lines stay in the player's file as they are. (`upscaling`: `render_scale` says it now; `hud_size`: `menu_size` and `hud_scale`,
/// `values`; `menu_mouse` and `menu_pointer`: menus have the system's own pointer.)
pub const GONE: &[&str] = &["new_shaders", "close_launcher", "upscaling", "hud_size", "menu_mouse", "menu_pointer"];

/// How versions before, or players by hand, wrote a value: key, that, what it is now.
const OLD: &[(&str, &str, &str)] = &[
    ("display_mode", "window", "windowed"),
    ("display_mode", "exclusive", "fullscreen"),
    ("monitor", "", "primary"),
    ("resolution", "", "desktop"),
    ("refresh_rate", "", "desktop"),
    ("refresh_rate", "0", "desktop"),
    ("render_resolution", "", "display"),
    ("render_resolution", "auto", "display"),
    ("vsync", "fifo", "on"),
    ("vsync", "immediate", "off"),
    ("vsync", "mailbox", "fast"),
    ("filter", "linear", "smooth"),
    ("filter", "nearest", "sharp"),
    ("hdr", "on", "auto"),
    ("hdr", "game", "auto"),
    ("frame_cap", "30", "game"),
    ("frame_cap", "uncapped", "off"),
    ("frame_cap", "0", "off"),
    // (Until 0.8.3 and the first trials of 0.9.0: a switch.)
    ("frames_between", "on", "auto"),
    ("gpu", "", "auto"),
    // (0.8.0's Ultra: its map didn't fit the game's graphics memory, GitHub #12.)
    ("shadows", "ultra", "high"),
    ("language", "en", "english"),
    ("language", "sp", "spanish"),
    ("language", "fr", "french"),
    ("language", "po", "portuguese"),
    ("save_folder", "", "default"),
    ("audio_device", "", "default"),
];

pub fn def(key: &str) -> Option<&'static Def> {
    DEFS.iter().find(|d| d.key == key)
}

/// A page's name and what it is for, as the game's first page of settings lists them.
pub const PAGES: &[(Page, &str, &str)] = &[
    (Display, "Display", "Frame rate, resolution, screen and window."),
    (Graphics, "Graphics", "Quality, ray tracing and the camera."),
    (Image, "Image", "Anti-aliasing, upscaling, HUD and menus."),
    (Effects, "Effects", "Blur, glow and other effects."),
    (Controls, "Controls", "Mouse, button prompts, keys and buttons."),
    (General, "General", "Sound, language and more."),
    (Saves, "Saves", "Save folder, backups and PS4 saves."),
    (Extras, "Extras", "Cut content still in the game's files."),
];

/// A page's settings in order, those that are shown (`all`: also what waits for the game's side).
pub fn on(page: Page, all: bool) -> impl Iterator<Item = &'static Def> {
    DEFS.iter().filter(move |d| d.page == page && (all || d.shown != Shown::Later))
}

/// What a reset leaves: where the player's things are, and what isn't about how the game looks, sounds and plays.
pub const KEPT: &[&str] = &["game_dir", "update_dir", "save_folder", "save_backups", "language", "check_updates", "auto_settings"];

/// The settings of the picture, where another PC's trouble lies: what a safe start leaves out.
pub fn picture_keys() -> impl Iterator<Item = &'static str> {
    DEFS.iter().filter(|d| matches!(d.page, Display | Graphics | Image | Effects) && d.key != PRESET).map(|d| d.key)
}

// ---- The quality presets ---------------------------------------------------------------------------------------------------------------------------------

/// The preset: not in the file, the settings it sets say which one it is.
pub const PRESET: &str = "preset";
/// What each preset sets. The size of the picture, the anti-aliasing and the effects stay the player's: what the screen and the eye want, not what the card can.
pub const PRESETS: &[(&str, &[(&str, &str)])] = &[
    ("low", &[("texture_filtering", "4x"), ("shadows", "low"), ("detail_distance", "75"), ("ambient_occlusion", "off"), ("reflections", "off")]),
    ("ps4", &[("texture_filtering", "4x"), ("shadows", "ps4"), ("detail_distance", "100"), ("ambient_occlusion", "half"), ("reflections", "on")]),
    ("high", &[("texture_filtering", "16x"), ("shadows", "ps4"), ("detail_distance", "150"), ("ambient_occlusion", "half"), ("reflections", "on")]),
    ("max", &[("texture_filtering", "16x"), ("shadows", "high"), ("detail_distance", "300"), ("ambient_occlusion", "full"), ("reflections", "on")]),
];

// ---- What this PC offers ---------------------------------------------------------------------------------------------------------------------------------

/// What this PC offers, for the values that depend on it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Here {
    pub screens: Vec<Screen>,
    /// The languages the game's files hold, as `(value, name)`. None known: all of them.
    pub languages: Vec<(String, String)>,
    pub cards: Vec<String>,
    /// Devices that play sound.
    pub sound: Vec<String>,
    pub dlss: bool,
    /// The card could do DLSS, but NVIDIA's file isn't there.
    pub dlss_file: bool,
    pub fsr: bool,
    pub xess: bool,
    pub rays: bool,
    pub reflex: bool,
    pub anti_lag: bool,
    /// No card here can draw the game, and why (as the game itself says it).
    pub no_card: Option<String>,
    /// What a first start picks here.
    pub first: Vec<(String, String)>,
}

impl Here {
    /// As the game writes it down for the launcher (`this-pc.txt`).
    pub fn text(&self) -> String {
        let one = |t: &str| t.replace(['\r', '\n'], " ");
        let mut s = String::from("# What the game found on this PC, for the launcher.\n");
        for (k, v) in [("dlss", self.dlss), ("fsr", self.fsr), ("xess", self.xess), ("rays", self.rays), ("reflex", self.reflex), ("antilag", self.anti_lag)] {
            s.push_str(&format!("{k} = {}\n", if v { "on" } else if k == "dlss" && self.dlss_file { "file" } else { "off" }));
        }
        for (k, l) in [("card", &self.cards), ("sound", &self.sound)] {
            l.iter().for_each(|v| s.push_str(&format!("{k} = {}\n", one(v))));
        }
        if let Some(why) = &self.no_card {
            s.push_str(&format!("no-card = {}\n", one(why)));
        }
        self.first.iter().for_each(|(k, v)| s.push_str(&format!("first = {k} {v}\n")));
        s
    }
    /// The same read again. (The screens change too often to be in it, the languages are the game's files'.)
    pub fn read(text: &str) -> Here {
        let mut h = Here::default();
        for (k, v) in text.lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.split_once('=')).map(|(k, v)| (k.trim(), v.trim())) {
            let on = v == "on";
            match k {
                "dlss" => (h.dlss, h.dlss_file) = (on, v == "file"),
                "fsr" => h.fsr = on,
                "xess" => h.xess = on,
                "rays" => h.rays = on,
                "reflex" => h.reflex = on,
                "antilag" => h.anti_lag = on,
                "card" => h.cards.push(v.to_string()),
                "sound" => h.sound.push(v.to_string()),
                "no-card" => h.no_card = Some(v.to_string()),
                "first" => h.first.extend(v.split_once(' ').map(|(k, v)| (k.to_string(), v.to_string()))),
                _ => {}
            }
        }
        h
    }

    /// What a setting is at first here: as a first start picks it for this PC.
    pub fn at_first(&self, d: &'static Def) -> &str {
        self.first.iter().find(|f| f.0 == d.key).map_or(d.default, |f| f.1.as_str())
    }

    /// The screen the settings mean: the one named, else the main one.
    pub fn screen(&self, v: &Values) -> Option<&Screen> {
        let name = v.get("monitor");
        self.screens.iter().find(|s| s.key.eq_ignore_ascii_case(&name)).or_else(|| self.screens.iter().find(|s| s.primary)).or(self.screens.first())
    }
    /// The room the game's picture has: the screen, its size in fullscreen, or the window.
    pub fn room(&self, v: &Values) -> Option<(u32, u32)> {
        let s = self.screen(v)?;
        Some(match v.get("display_mode").as_str() {
            "fullscreen" => size(&v.get("resolution")).unwrap_or(s.size),
            "borderless" => s.size,
            _ => settings::window_size(&settings::Settings::from_values(v), s.work),
        })
    }
}

// ---- How the values read ---------------------------------------------------------------------------------------------------------------------------------

/// The value that stands for a number of the player's own, and what it may be.
pub const OWN: &str = "*";
pub const OWN_RATES: (i32, i32) = (20, 1000);

/// `1920x1080` as numbers.
pub fn size(v: &str) -> Option<(u32, u32)> {
    let (w, h) = v.split_once(['x', 'X'])?;
    Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
}
fn named((w, h): (u32, u32)) -> String {
    format!("{w} x {h}")
}

/// How the row for a number of the player's own reads.
fn own_rate(now: &str) -> String {
    match now.parse::<i32>() {
        Ok(n) if !CAPS.iter().any(|c| c.0 == now) => format!("{n} (Custom)"),
        _ => "Custom...".to_string(),
    }
}

/// What a setting can be set to here, and how each reads. What it is now is offered too, whatever it is. Empty for texts nobody can list.
pub fn values(key: &str, here: &Here, v: &Values) -> Vec<(String, String)> {
    let Some(d) = def(key) else { return Vec::new() };
    let now = v.get(key);
    let s = |a: &str, b: &str| (a.to_string(), b.to_string());
    let list = |l: Names| l.iter().map(|(a, b)| s(a, b)).collect::<Vec<_>>();
    // (What the PC has, by name, after a word for none of them; the one that is set also when it isn't there.)
    let names = |word: &str, l: &[String]| {
        let own = (!now.is_empty() && now != word && !l.contains(&now)).then(|| now.clone());
        std::iter::once(s(word, "Automatic")).chain(l.iter().cloned().chain(own).map(|n| (n.clone(), n))).collect::<Vec<_>>()
    };
    let numbers = |l: &[i32], after: &str, special: Names| {
        let mut l = l.to_vec();
        if let Ok(n) = now.parse::<i32>() && !l.contains(&n) {
            l.push(n);
            l.sort_unstable();
        }
        l.iter().map(|n| special.iter().find(|w| w.0 == n.to_string()).map_or_else(|| (n.to_string(), format!("{n}{after}")), |w| s(w.0, w.1))).collect::<Vec<_>>()
    };
    let mut out = match key {
        "low_latency" => {
            // (Another maker's way that is set, as by a file from another PC, does as On does, and reads so.)
            let has = |k: &str| match k {
                "reflex" | "boost" => here.reflex,
                "antilag" => here.anti_lag,
                _ => true,
            };
            LATENCY.iter().filter(|(k, _)| has(k)).map(|(k, n)| if *k == "on" && !has(&now) { s(&now, n) } else { s(k, n) }).collect()
        }
        "frame_cap" => {
            let hz = here.screen(v).map(|s| s.hz).filter(|n| *n > 0);
            let mut l = list(CAPS);
            l.iter_mut().filter(|e| e.0 == "display").for_each(|e| if let Some(hz) = hz { e.1 = format!("Display ({hz})") });
            l.push((OWN.to_string(), own_rate(&now)));
            l
        }
        "render_resolution" => {
            // (The sizes offered name a height: the width follows the shape of the picture.)
            let (shape, room) = (settings::shape_of(&v.get("aspect_ratio")), here.room(v));
            let mut l = vec![("display".to_string(), room.map_or("Automatic".to_string(), |r| format!("Automatic ({})", named(settings::render_size_for(r.0, r.1, shape)))))];
            let own = size(&now).filter(|_| !SIZES.contains(&now.as_str())).map(|_| now.as_str());
            l.extend(SIZES.iter().copied().chain(own).filter_map(|n| Some((n, size(n)?))).map(|(n, z)| (n.to_string(), named(settings::render_size_fixed(z, shape, room.unwrap_or(z))))));
            l
        }
        "monitor" => {
            let known: Vec<(String, String)> = here.screens.iter().map(|m| (m.key.clone(), m.name.clone())).collect();
            let own = (now != "primary" && !known.iter().any(|k| k.0.eq_ignore_ascii_case(&now))).then(|| (now.clone(), now.clone()));
            std::iter::once(s("primary", "Automatic")).chain(known).chain(own).collect()
        }
        "resolution" => {
            let mut l: Vec<(u32, u32)> = here.screen(v).map(|m| m.modes.iter().map(|m| (m.0, m.1)).collect()).unwrap_or_default();
            l.extend(size(&now));
            let mut seen = std::collections::HashSet::new();
            l.retain(|z| seen.insert(*z));
            std::iter::once(s("desktop", "Automatic")).chain(l.into_iter().map(|z| (format!("{}x{}", z.0, z.1), named(z)))).collect()
        }
        "refresh_rate" => {
            let mut l: Vec<u32> = here.screen(v).map(|m| { let z = size(&v.get("resolution")).unwrap_or(m.size); m.modes.iter().filter(|m| (m.0, m.1) == z).map(|m| m.2).collect() }).unwrap_or_default();
            l.extend(now.parse::<u32>().ok());
            l.sort_unstable_by(|a, b| b.cmp(a));
            l.dedup();
            std::iter::once(s("desktop", "Automatic")).chain(l.into_iter().map(|r| (r.to_string(), format!("{r} Hz")))).collect()
        }
        "window_size" => {
            let work = here.screen(v).map(|m| m.work);
            let own = size(&now).filter(|_| !SIZES.contains(&now.as_str())).map(|_| now.as_str());
            let fits = |z: (u32, u32)| work.is_none_or(|w| z.0 <= w.0 && z.1 <= w.1);
            std::iter::once(s("auto", "Automatic")).chain(SIZES.iter().copied().filter(|n| *n == now || size(n).is_some_and(fits)).chain(own).filter_map(|n| Some((n.to_string(), named(size(n)?))))).collect()
        }
        "gpu" => names("auto", &here.cards),
        "audio_device" => names("default", &here.sound),
        "language" => {
            let mut l = if here.languages.is_empty() { Language::ALL.iter().map(|l| s(l.key(), l.label())).collect() } else { here.languages.clone() };
            if !l.iter().any(|e| e.0 == now) {
                l.extend(Language::ALL.iter().find(|l| l.key() == now).map(|l| s(l.key(), l.label())));
            }
            l
        }
        "hdr_white" => numbers(&[0, 80, 100, 150, 200, 250, 300, 400], " nits", &[("0", "Same as Desktop")]),
        "field_of_view" => numbers(&[0, 5, 10, 15, 20, 25, 30], "", &[("0", "Default"), ("5", "+ 5"), ("10", "+ 10"), ("15", "+ 15"), ("20", "+ 20"), ("25", "+ 25"), ("30", "+ 30")]),
        "detail_distance" => numbers(&[50, 75, 100, 150, 200, 300], " %", &[("100", "100 % (PS4)")]),
        "camera_distance" => numbers(&[70, 80, 90, 100, 110, 120, 130, 140, 150, 175, 200], " %", &[("100", "Default")]),
        "save_backups" => numbers(&[0, 1, 3, 5, 10, 20, 50], "", &[("0", "Off")]),
        "sharpening" => numbers(&(0..=20).map(|k| k * 10).collect::<Vec<_>>(), " %", &[("0", "Off"), ("100", "100 % (PS4)")]),
        "upscaler" => {
            // (The makers' that this PC can run, and the one set if it can't.)
            let there = |k: &str| match k { "dlss" => here.dlss, "fsr" => here.fsr, "xess" => here.xess, _ => true };
            let Choice(l) = d.kind else { unreachable!() };
            list(l).into_iter().filter(|e| there(&e.0) || e.0 == now).collect()
        }
        "ray_traced_ao" | "ray_traced_shadows" if !here.rays => vec![s("off", "Off")],
        _ => match d.kind {
            Toggle => vec![s("on", "On"), s("off", "Off")],
            Choice(l) => list(l),
            Slider(lo, hi, step, after) => numbers(&(lo..=hi).step_by(step as usize).collect::<Vec<_>>(), after, &[]),
            Share(lo, hi, step) => {
                let mut l: Vec<i32> = (lo..=hi).step_by(step as usize).collect();
                let own = hundredths(&now);
                if !l.contains(&own) {
                    l.push(own);
                    l.sort_unstable();
                }
                // (A share between two hundredths keeps its own value.)
                l.into_iter().map(|n| (if n == own { now.clone() } else { share(n) }, format!("{n} %"))).collect()
            }
            Number(l, ..) => {
                let mut l = list(l);
                if !l.iter().any(|e| e.0 == now) {
                    l.push((now.clone(), format!("{now} %")));
                    l.sort_by_key(|e| std::cmp::Reverse(e.0.parse::<i32>().unwrap_or(0)));
                }
                l
            }
            _ => Vec::new(),
        },
    };
    out.retain(|e| shows_later() || e.0 == now || !LATER.contains(&(key, e.0.as_str())));
    out
}

/// For tests and pictures (`TLG_SHOW_LATER=1`): what waits for the game's side is shown too.
pub fn shows_later() -> bool {
    std::env::var_os("TLG_SHOW_LATER").is_some()
}

/// A share as the file has it, in hundredths; and back.
pub fn hundredths(v: &str) -> i32 {
    (v.parse::<f32>().unwrap_or(1.0) * 100.0).round() as i32
}
pub fn share(n: i32) -> String {
    format!("{}", n as f32 / 100.0)
}

/// Why a setting can't be changed here (None: it can).
pub fn lacks(key: &str, here: &Here) -> Option<&'static str> {
    (key.starts_with("ray_traced") && !here.rays).then_some("This graphics card has no ray tracing.")
}

/// Which of the values a setting is at: the same, else the player's own entry, else the nearest number.
pub fn index(values: &[(String, String)], now: &str) -> usize {
    if let Some(i) = values.iter().position(|(v, _)| v.eq_ignore_ascii_case(now)) {
        return i;
    }
    if now.parse::<i64>().is_ok() && let Some(i) = values.iter().position(|(v, _)| v == OWN) {
        return i;
    }
    let n: i64 = now.parse().unwrap_or(0);
    values.iter().enumerate().min_by_key(|(_, (v, _))| (v.parse::<i64>().unwrap_or(0) - n).abs()).map_or(0, |(i, _)| i)
}

/// A value as the table has it, or what is wrong with it (for the log).
pub fn normalize(d: &Def, value: &str) -> Result<String, String> {
    let v = value.trim();
    let low = v.to_ascii_lowercase();
    if let Some(o) = OLD.iter().find(|o| o.0 == d.key && o.1 == low) {
        return Ok(o.2.to_string());
    }
    let no = |what: String| Err(format!("{} is {what}, not '{v}'", d.key));
    let word = |l: Names| l.iter().find(|w| w.0 == low).map(|w| w.0.to_string());
    match d.kind {
        Toggle => match low.as_str() {
            "on" | "1" | "true" | "yes" => Ok("on".into()),
            "off" | "0" | "false" | "no" => Ok("off".into()),
            _ => no("on or off".into()),
        },
        Choice(l) => word(l).map_or_else(|| no(format!("one of {}", words(l))), Ok),
        Slider(lo, hi, ..) => {
            // (The size of menus and HUD was offered in less steps than the file took.)
            let (lo, hi) = if matches!(d.key, "menu_size" | "hud_scale") { (50, 150) } else { (lo, hi) };
            match low.trim_end_matches('%').trim().parse::<i32>() {
                Ok(n) if (lo..=hi).contains(&n) => Ok(n.to_string()),
                _ => no(format!("a number from {lo} to {hi}")),
            }
        }
        Share(..) => match low.parse::<f32>() {
            Ok(n) if n.is_finite() && n > 0.0 && n <= 100.0 => Ok(format!("{n}")),
            _ => no("a number above 0, up to 100".into()),
        },
        Number(l, lo, hi) => {
            let n = low.trim_end_matches("hz").trim_end_matches("nits").trim_end_matches('%').trim().parse::<i32>();
            match (word(l), n) {
                (Some(w), _) => Ok(w),
                (_, Ok(n)) if (lo..=hi).contains(&n) => Ok(n.to_string()),
                _ => no(format!("{} or a number from {lo} to {hi}", words(l))),
            }
        }
        Size(w, ..) if low == w => Ok(w.to_string()),
        Size(w, ..) => match size(&low) {
            Some(z) if d.key != "render_resolution" && z.0 >= 320 && z.1 >= 180 || settings::render_size_ok(z) => Ok(format!("{}x{}", z.0, z.1)),
            _ => no(format!("{w} or a size such as 1920x1080")),
        },
        Key => crate::bindings::key_code(v).map_or_else(|| no("a key's name".into()), |k| Ok(crate::bindings::key_name(k))),
        Text if d.key == "language" => Language::ALL.iter().find(|l| l.key() == low).map_or_else(|| no("a language's name, english for one".into()), |l| Ok(l.key().to_string())),
        Text => Ok(v.to_string()),
    }
}
fn words(l: Names) -> String {
    l.iter().map(|w| w.0).collect::<Vec<_>>().join(", ")
}

/// What a setting may be, for the remark over its line in the file.
pub fn may(d: &Def) -> String {
    let known = |l: Names| l.iter().map(|w| w.0).filter(|w| !LATER.contains(&(d.key, *w))).collect::<Vec<_>>().join(", ");
    match d.kind {
        Toggle => " (on, off)".into(),
        Choice(l) => format!(" ({})", known(l)),
        Slider(lo, hi, ..) => format!(" ({lo} to {hi})"),
        Share(..) => " (1 is 100 %)".into(),
        Number(l, ..) if d.key == "frame_cap" => format!(" ({})", known(l)),
        Number(l, lo, hi) => format!(" ({}, {lo} to {hi})", known(l)),
        // (Two lines in the file, its width and its height.)
        Size(..) if d.key == "window_size" => " (0 is automatic)".into(),
        Size(w, ..) => format!(" ({w}, 1920x1080)"),
        Text if d.key == "language" => format!(" ({})", Language::ALL.map(|l| l.key()).join(", ")),
        Key | Text => String::new(),
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn everything() -> Here {
        let screen = |key: &str, name: &str, primary, size, hz| Screen { key: key.into(), name: name.into(), primary, size, hz, work: (size.0, size.1 - 48), modes: vec![(size.0, size.1, hz), (size.0, size.1, 60), (1920, 1080, 60)] };
        Here {
            screens: vec![screen(r"\\.\DISPLAY1", "A", true, (2560, 1440), 165), screen(r"\\.\DISPLAY2", "B", false, (3440, 1440), 100)],
            cards: vec!["Card One".into()],
            sound: vec!["Speakers".into()],
            languages: vec![],
            dlss: true,
            dlss_file: false,
            fsr: true,
            xess: true,
            rays: true,
            reflex: true,
            anti_lag: false,
            no_card: None,
            first: vec![("frame_cap".into(), "60".into())],
        }
    }

    /// Each setting stands here once, its first value is one it takes, and every value offered is one it takes.
    #[test]
    fn every_setting_is_there_once_and_takes_what_is_offered() {
        let mut seen = std::collections::HashSet::new();
        for d in DEFS {
            assert!(seen.insert(d.key) && !GONE.contains(&d.key), "{} twice", d.key);
            assert_eq!(normalize(d, d.default).as_deref(), Ok(d.default), "{}", d.key);
        }
        let v = Values::default();
        for here in [everything(), Here::default()] {
            for d in DEFS {
                let l = values(d.key, &here, &v);
                assert_eq!(l.is_empty(), matches!(d.key, "game_dir" | "update_dir" | "save_folder" | "release_mouse"), "{}", d.key);
                for (value, name) in l.iter().filter(|(v, _)| v != OWN) {
                    assert!(normalize(d, value).as_deref() == Ok(value) && !name.is_empty(), "{} {value}", d.key);
                }
                if !l.is_empty() && lacks(d.key, &here).is_none() {
                    assert_eq!(l[index(&l, d.default)].0, d.default, "{}", d.key);
                }
            }
        }
    }

    /// The owner's wish: short, and no colon or semicolon, in no form of them.
    #[test]
    fn texts_are_short_and_plain() {
        let v = Values::default();
        let mut texts: Vec<String> = PAGES.iter().flat_map(|p| [p.1.to_string(), p.2.to_string()]).collect();
        for d in DEFS {
            assert!(d.label.chars().count() <= 26, "{}", d.label);
            texts.extend([d.label.to_string(), d.help.to_string()]);
            texts.extend(values(d.key, &everything(), &v).into_iter().map(|v| v.1));
        }
        for t in &texts {
            assert!(!t.contains([':', ';', '\u{2236}', '\u{ff1a}', '\u{ff1b}']) && t.chars().count() <= 75, "{t}");
        }
    }

    #[test]
    fn what_a_pc_offers_is_read_as_it_was_written() {
        let h = Here { screens: vec![], no_card: Some("Card One lacks this".into()), ..everything() };
        assert_eq!(Here::read(&h.text()), h);
        assert_eq!(Here::read(""), Here::default());
        assert!(Here::read("dlss = file\n").dlss_file);
    }

    /// What the game's side can't do yet nobody is shown, but it is read and kept.
    #[test]
    fn what_waits_is_kept_and_not_shown() {
        for d in DEFS.iter().filter(|d| d.shown == Shown::Later) {
            assert!(on(d.page, false).all(|x| x.key != d.key) && on(d.page, true).any(|x| x.key == d.key));
        }
        let offered = values("frame_cap", &everything(), &Values::default()).into_iter().map(|e| e.0).collect::<Vec<_>>();
        assert_eq!(offered, ["game", "60", "90", "120", "144", "165", "240", "display", "off", OWN]);
    }

    /// A number of the player's own, or one the lists don't have, is offered as well.
    #[test]
    fn a_value_of_the_players_own_has_its_entry() {
        let here = everything();
        let mut v = Values::default();
        let mut now = |k: &str, to: &str| {
            v.put(k, to).unwrap();
            let l = values(k, &here, &v);
            l[index(&l, &v.get(k))].clone()
        };
        assert_eq!(now("mouse_sensitivity_x", "0.37").1, "37 %");
        assert_eq!(now("mouse_sensitivity_x", "1.255"), ("1.255".into(), "126 %".into()));
        assert_eq!(now("menu_size", "130").1, "130 %");
        assert_eq!(now("audio_device", "Gone").1, "Gone");
        assert_eq!(now("render_resolution", "3440x1440").1, "3440 x 1440");
        assert_eq!(now("window_size", "1000x700").1, "1000 x 700");
        assert_eq!(now("save_backups", "12").1, "12");
        assert_eq!(now("save_backups", "0").1, "Off");
    }

    /// The picture's size reads as the game will work it out: by the screen, the window's kind and the shape.
    #[test]
    fn sizes_read_as_they_will_be() {
        let here = everything();
        let mut v = Values::default();
        let name = |v: &Values, k: &str| values("render_resolution", &here, v).into_iter().find(|e| e.0 == k).unwrap().1;
        v.put("display_mode", "borderless").unwrap();
        assert_eq!((name(&v, "display").as_str(), name(&v, "1920x1080").as_str()), ("Automatic (2560 x 1440)", "1920 x 1080"));
        v.put("monitor", r"\\.\DISPLAY2").unwrap();
        assert_eq!((name(&v, "display").as_str(), name(&v, "1920x1080").as_str()), ("Automatic (3440 x 1440)", "2576 x 1080"));
        v.put("aspect_ratio", "16:9").unwrap();
        assert_eq!((name(&v, "display").as_str(), name(&v, "1920x1080").as_str()), ("Automatic (2560 x 1440)", "1920 x 1080"));
        // The rates of the size chosen, on the screen chosen.
        let rates = |v: &Values| values("refresh_rate", &here, v).into_iter().map(|e| e.0).collect::<Vec<_>>();
        assert_eq!(rates(&v), ["desktop", "100", "60"]);
        v.put("resolution", "1920x1080").unwrap();
        assert_eq!(rates(&v), ["desktop", "60"]);
    }
}
