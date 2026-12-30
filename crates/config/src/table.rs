//! Every PC setting once: the page it stands on, its name in the player's file, its name and help as the game's pages and the launcher show them, what it may be and what it is at first; the pages; and how
//! each value reads. **A new setting is one line in `DEFS`**: file, launcher and the game's pages follow.
//!
//! **Pages, their order, names, help and values are those of another port** (`crates/config/src/list.rs` and `shown.rs` there), which all their ports take over (the owner, 2026-12-28); what only this
//! port has stands among them. All of it is short, without colons and semicolons, and reads like any PC game's settings (`docs/native/WORDS.md`). Translations: `words`.
//!
//! What the game's side can't do yet is here already and marked `.later()` (or stands in `LATER`, for single values): it is read and kept, but nobody is shown it. Whoever teaches the game takes the mark away.
//!
//! (The table itself is after another port, `crates/config/src/table.rs`.)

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
    /// A word (and how it reads) or a size in points, `1920x1080`.
    Size(&'static str, &'static str),
    /// A key's name.
    Key,
    /// What the PC has (`values`), a folder, a name.
    Text,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    /// The launcher's first page, which the game hasn't got.
    Game,
    Display,
    Graphics,
    Effects,
    Audio,
    Interface,
    Controls,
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
    /// Nobody: it counts for whoever has it in their file from a version before, and a new file hasn't got it.
    File,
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
    const fn file(self) -> Def {
        Def { shown: Shown::File, ..self }
    }
    #[allow(dead_code)]
    const fn later(self) -> Def {
        Def { shown: Shown::Later, ..self }
    }
}

use Kind::{Choice, Key, Number, Share, Size, Slider, Text, Toggle};
use Page::{Audio, Controls, Display, Effects, Extras, Game, Graphics, Interface, None as Nowhere, Saves};

const LATENCY: Names = &[("off", "Off"), ("on", "On"), ("reflex", "NVIDIA Reflex"), ("boost", "Reflex + Boost"), ("antilag", "AMD Anti-Lag 2")];
const SHAPES: Names = &[("auto", "Automatic"), ("16:9", "16 x 9"), ("16:10", "16 x 10"), ("21:9", "21 x 9"), ("32:9", "32 x 9")];
/// The usual sizes, offered on every screen beside its own: a picture may be larger than its screen, or of another shape.
pub const SIZES: &[(u32, u32)] = &[(1280, 720), (1280, 800), (1600, 900), (1920, 1080), (1920, 1200), (2560, 1080), (2560, 1440), (2560, 1600), (3440, 1440), (3840, 1080), (3840, 1600), (3840, 2160), (5120, 1440)];
const CAPS: Names = &[("game", "30"), ("60", "60"), ("90", "90"), ("120", "120"), ("144", "144"), ("165", "165"), ("240", "240"), ("display", "Match Screen"), ("off", "Unlimited")];
const PROMPTS: Names = &[("auto", "Automatic"), ("keyboard", "Keyboard & Mouse"), ("xbox", "Xbox"), ("playstation", "PlayStation"), ("off", "Off")];
// (The last one, as another port calls it: a stream for headphones, which one of the two has to make.)
const SPEAKERS: Names = &[("auto", "Automatic"), ("stereo", "Stereo"), ("5.1", "5.1 Surround"), ("7.1", "7.1 Surround"), ("headphones", "Sonic / Atmos")];
const BETWEEN: Names = &[("off", "Off"), ("auto", "Automatic"), ("2x", "2x"), ("3x", "3x"), ("4x", "4x")];
const RAYS_AO: Names = &[("off", "Off"), ("half", "Half Resolution"), ("on", "Full Resolution")];

#[rustfmt::skip]
pub const DEFS: &[Def] = &[
    d(Display, "display_mode", "Window Mode", "Alt+Enter switches between a window and the whole screen.", Choice(&[("windowed", "Windowed"), ("borderless", "Borderless"), ("fullscreen", "Fullscreen")]), "borderless"),
    d(Display, "monitor", "Monitor", "The screen the game is on.", Text, "primary").start(),
    // (One since 2026-12-28, for the picture, the window and the screen in fullscreen alike: `values::one_size` has what files from before say.)
    d(Display, "resolution", "Resolution", "Automatic matches your screen.", Size("display", "Automatic"), "display").start(),
    d(Display, "refresh_rate", "Refresh Rate", "How often your screen shows a new picture.", Number(&[("desktop", "Automatic")], 1, 1000), "desktop").start(),
    d(Display, "frame_cap", "Frame Rate Limit", "The highest FPS the game may reach, frames in between included.", Number(CAPS, OWN_RATES.0, OWN_RATES.1), "display"),
    d(Display, "vsync", "V-Sync", "Stops screen tearing. Off reacts fastest.", Choice(&[("on", "On"), ("fast", "Fast"), ("off", "Off")]), "off"),
    d(Display, "frames_between", "Frames In Between", "Extra real frames drawn by the graphics card. Automatic adds them when it has power to spare.", Choice(BETWEEN), "auto"),
    d(Display, "low_latency", "Low Latency", "Makes the game react faster to what you press.", Choice(LATENCY), "on"),
    d(Display, "hdr", "HDR", "Brighter lights and richer colors on an HDR screen.", Toggle, "on"),
    d(Display, "hdr_white", "HDR Brightness", "The brightness of white in HDR.", Number(&[("0", "Match Desktop")], 80, 1000), "300"),
    d(Display, "gpu", "Graphics Card", "The card that draws the game.", Text, "auto").start(),

    d(Graphics, "upscaler", "Upscaling", "Raises the FPS by rendering fewer pixels and filling in the rest. Also smooths edges.", Choice(&[("off", "Off"), ("dlss", "NVIDIA DLSS"), ("fsr", "AMD FSR"), ("xess", "Intel XeSS")]), "off"),
    d(Graphics, QUALITY, "Upscaling Quality", "Native AA renders at full resolution and looks best. Ultra Performance is fastest.", Choice(QUALITIES), "quality").start(),
    d(Graphics, "render_scale", "Render Scale", "Higher is sharper, lower is faster.", Number(&[], 33, 200), "100").start(),
    d(Graphics, PRESET, "Quality Preset", "Sets textures, shadows and detail together.", Choice(&[("low", "Low"), ("ps4", "Original (PS4)"), ("high", "High"), ("max", "Max"), ("custom", "Custom")]), "ps4"),
    d(Graphics, "texture_filtering", "Texture Filtering", "Keeps textures sharp at an angle.", Choice(&[("2x", "2x"), ("4x", "Original (PS4)"), ("8x", "8x"), ("16x", "16x")]), "4x"),
    d(Graphics, "shadows", "Shadow Quality", "How sharp shadows are.", Choice(&[("low", "Low"), ("ps4", "Original (PS4)"), ("high", "High")]), "ps4").start(),
    d(Graphics, "detail_distance", "Detail Distance", "How far away objects keep their detail.", Number(&[], 50, 400), "100"),
    d(Graphics, "ambient_occlusion", "Ambient Occlusion", "Soft shading in corners.", Choice(&[("off", "Off"), ("half", "Half Resolution"), ("full", "Full Resolution")]), "half"),
    d(Graphics, "ray_traced_shadows", "Ray-Traced Shadows", "More realistic shadows from the sun. Needs a fast graphics card.", Toggle, "off"),
    d(Graphics, "ray_traced_ao", "Ray-Traced AO", "More realistic shading in corners. Needs a fast graphics card.", Choice(RAYS_AO), "off"),
    // (In degrees from side to side, as the game's own camera has them. Until 2026-12-28 so many more or less than its 70.)
    d(Graphics, "field_of_view", "Field of View", "How much you see at once.", Number(&[], VIEW.0, VIEW.2), "70"),
    d(Graphics, "camera_distance", "Camera Distance", "How far the camera stays behind you.", Number(&[], 50, 200), "100"),

    d(Effects, "sharpening", "Sharpening", "Makes the picture crisper.", Slider(0, 200, 10, " %"), "100"),
    d(Effects, "motion_blur", "Motion Blur", "Blurs fast movement.", Toggle, "on"),
    d(Effects, "depth_of_field", "Depth of Field", "Blurs what is out of focus.", Toggle, "on"),
    d(Effects, "bloom", "Bloom", "A glow around bright lights.", Toggle, "on"),
    d(Effects, "vignette", "Vignette", "Darker corners of the picture.", Toggle, "on"),
    d(Effects, "chromatic_aberration", "Chromatic Aberration", "Color fringes in light shafts.", Toggle, "on"),
    d(Effects, "reflections", "Reflections", "Reflections on water and wet surfaces.", Toggle, "on"),
    d(Effects, "volumetric_fog", "Volumetric Fog", "Fog that light shines through.", Toggle, "on"),
    d(Effects, "light_shafts", "Light Shafts", "Rays of light through mist and gaps.", Toggle, "on"),

    d(Audio, "volume", "Volume", "How loud the game is.", Slider(0, 100, 5, " %"), "100"),
    d(Audio, "audio_device", "Audio Device", "Where the sound comes out.", Text, "default"),
    d(Audio, "speakers", "Speaker Setup", "Automatic matches your audio device.", Choice(SPEAKERS), "auto"),
    d(Audio, "mute_in_background", "Mute in Background", "Mutes the game while another window is in front.", Toggle, "on"),

    d(Interface, "hud_scale", "HUD Size", "The size of the HUD.", Slider(50, 150, 5, " %"), "100"),
    d(Interface, "hud_width", "HUD Width", "How far the HUD spreads out on an ultrawide screen.", Choice(&[("frame", "Centered"), ("full", "Full Width")]), "frame"),
    d(Interface, "hud_margin", "HUD Edge Distance", "How far the HUD stays from the edges of the screen.", Slider(0, 10, 2, " %"), "0"),
    d(Interface, "menu_size", "Menu Size", "The size of the menus.", Slider(60, 110, 5, " %"), "100"),
    d(Interface, "performance", "Performance Overlay", "Shows the FPS and more in the corner.", Choice(&[("off", "Off"), ("small", "FPS Only"), ("full", "Detailed")]), "off"),
    d(Interface, "language", "Language", "The language of voices, subtitles and menus.", Text, "english").start(),
    d(Interface, "skip_intro", "Skip Intro Logos", "Starts at the title screen.", Toggle, "off").start(),
    d(Interface, "pause_in_background", "Pause in Background", "Pauses the game while another window is in front.", Toggle, "off"),

    d(Controls, "mouse_sensitivity_x", "Mouse Sensitivity", "How fast the mouse turns the camera.", Share(10, 300, 10), "1").input(),
    d(Controls, "mouse_sensitivity_y", "Vertical Sensitivity", "How fast the mouse looks up and down.", Share(10, 300, 10), "1").input(),
    d(Controls, "mouse_invert_x", "Invert Mouse X", "Moving the mouse right looks left.", Toggle, "off").input(),
    d(Controls, "mouse_invert_y", "Invert Mouse Y", "Moving the mouse forward looks down.", Toggle, "off").input(),
    d(Controls, "button_prompts", "Button Prompts", "The buttons the game shows. Automatic follows what you play with.", Choice(PROMPTS), "auto"),
    d(Controls, "mouse_look", "Mouse Look", "The mouse turns the camera.", Toggle, "on").input(),
    d(Controls, LAYOUT, "Controller Layout", "What the controller's buttons do.", Choice(&[("modern", "Modern"), ("ps4", "PS4"), ("custom", "Custom")]), "modern").input(),
    d(Controls, "vibration", "Vibration", "How strongly the controller vibrates.", Slider(0, 100, 10, " %"), "100"),

    d(Saves, "save_folder", "Save Folder", "Where your saves are kept.", Text, "default"),
    d(Saves, "save_backups", "Backups to Keep", "How many backups to keep.", Number(&[("0", "Off")], 1, 200), "20"),

    d(Extras, "trico_drool", "Trico's Drool", "Trico drools over the smell pots. Cut before release.", Toggle, "off"),
    d(Extras, "cut_hints", "Cut Narration", "Hints cut before release. They don't count for the hints trophy.", Toggle, "off"),
    d(Extras, "e3_slow_motion", "E3 Slow Motion", "The jump at the collapsing bridge slows down as in the E3 demo.", Toggle, "off"),
    d(Extras, "trico_play", "Trico Plays", "Trico now and then sniffs and paws the boy. Cut before release.", Toggle, "off"),

    // (The folders have a place of their own in the launcher, without a help.)
    d(Game, "game_dir", "Game Folder", "The folder that holds the game, version 01.00.", Text, "").launcher(),
    d(Game, "update_dir", "Update Folder", "The folder of update 01.03. Empty if the game folder holds it.", Text, "").launcher(),
    d(Game, "overlays", "Allow Overlays (Discord, Steam)", "Other programs may draw over the game. Turn it off if the game crashes.", Toggle, "on").launcher(),
    d(Game, "check_updates", "Check for Updates", "Looks for a new version when the launcher starts.", Toggle, "on").launcher(),

    d(Nowhere, "release_mouse", "Free the Mouse", "The key that lets go of the mouse.", Key, "F1").input(),
    d(Nowhere, "auto_settings", "First Start", "While it is pending, the first start picks what suits the PC.", Choice(&[("pending", "Pending"), ("done", "Done")]), "done"),

    // What files from before may have. The one size says it all now, whatever shape and place it has; a picture is brought to the window evenly, as it is.
    d(Display, "aspect_ratio", "Aspect Ratio", "The shape of the picture where Resolution is automatic.", Choice(SHAPES), "auto").start().file(),
    d(Display, "scaling", "Image Shape", "How the picture fits a window of another shape.", Choice(&[("fit", "Black Bars"), ("stretch", "Stretch")]), "fit").start().file(),
    d(Display, "filter", "Window Scaling", "How the picture is enlarged to the window.", Choice(&[("smooth", "Smooth"), ("sharp", "Sharp")]), "smooth").file(),
    // (Where the player left the window at. Noted by the game, for a window whose size is automatic.)
    d(Nowhere, "window_size", "Window Size", "How large the window was last.", Size("auto", "Automatic"), "auto").file(),
];

/// The game's own field of view, in degrees, between the least and the most there may be.
pub const VIEW: (i32, i32, i32) = (60, 70, 110);

/// What an upscaler is to do: by it the scene is drawn smaller, by the makers' own shares.
pub const QUALITY: &str = "upscaling_quality";
const QUALITIES: Names = &[("native", "Native AA"), ("quality", "Quality"), ("balanced", "Balanced"), ("performance", "Performance"), ("ultra_performance", "Ultra Performance")];
/// How large the scene is drawn, over the picture's size each way: by the upscaler's quality, or without one by the render scale.
pub fn scene_share(v: &Values) -> f32 {
    if v.get("upscaler") == "off" {
        return v.get("render_scale").parse::<f32>().map_or(1.0, |n| (n / 100.0).clamp(1.0 / 3.0, 2.0));
    }
    share_of(&v.get(QUALITY))
}
pub fn share_of(quality: &str) -> f32 {
    match quality {
        "quality" => 2.0 / 3.0,
        "balanced" => 0.58,
        "performance" => 0.5,
        "ultra_performance" => 1.0 / 3.0,
        _ => 1.0,
    }
}
/// Which quality draws about so many percent: versions before had the render scale for both.
pub fn quality_of(percent: i32) -> &'static str {
    match percent {
        ..=41 => "ultra_performance",
        42..=53 => "performance",
        54..=62 => "balanced",
        63..=85 => "quality",
        _ => "native",
    }
}

/// Values prepared here that the game can't do yet (`*`: a number of the player's own).
pub const LATER: &[(&str, &str)] = &[];

/// Settings of versions before that do nothing any more: their lines stay in the player's file as they are. (`upscaling`: `upscaling_quality` says it now, or `render_scale`; `render_resolution`: `resolution`;
/// `hud_size`: `menu_size` and `hud_scale`, all three in `values`; `menu_mouse` and `menu_pointer`: menus have the system's own pointer.)
pub const GONE: &[&str] = &["new_shaders", "close_launcher", "upscaling", "render_resolution", "hud_size", "menu_mouse", "menu_pointer"];

/// How versions before, or players by hand, wrote a value: key, that, what it is now.
const OLD: &[(&str, &str, &str)] = &[
    ("display_mode", "window", "windowed"),
    ("display_mode", "exclusive", "fullscreen"),
    ("monitor", "", "primary"),
    ("resolution", "", "display"),
    ("resolution", "auto", "display"),
    ("resolution", "desktop", "display"),
    ("refresh_rate", "", "desktop"),
    ("refresh_rate", "0", "desktop"),
    ("vsync", "fifo", "on"),
    ("vsync", "immediate", "off"),
    ("vsync", "mailbox", "fast"),
    ("filter", "linear", "smooth"),
    ("filter", "nearest", "sharp"),
    ("hdr", "auto", "on"),
    ("hdr", "game", "on"),
    ("frame_cap", "30", "game"),
    ("frame_cap", "uncapped", "off"),
    ("frame_cap", "0", "off"),
    // (Until 0.8.3 and the first trials of 0.9.0 a switch, then the number of them.)
    ("frames_between", "on", "auto"),
    ("frames_between", "1", "2x"),
    ("frames_between", "2", "3x"),
    ("frames_between", "3", "4x"),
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

/// A page's name and what it is for, in the order both the game and the launcher have them.
pub const PAGES: &[(Page, &str, &str)] = &[
    (Display, "Display", "Window, resolution, frame rate and HDR."),
    (Graphics, "Graphics", "Upscaling, quality, ray tracing and the camera."),
    (Effects, "Effects", "Sharpening, blur, glow and other effects."),
    (Audio, "Audio", "Volume and speakers."),
    (Interface, "Interface", "HUD, menus, overlay and language."),
    (Controls, "Controls", "Mouse and button prompts."),
    (Saves, "Saves", "Save folder, backups and PS4 saves."),
    (Extras, "Extras", "Cut content still in the game's files."),
];
/// Keys and buttons have a page of their own, which isn't a list of settings: behind the page of controls.
pub const BINDINGS: (&str, &str) = ("Key Bindings", "Every key, mouse button and controller button.");
/// This one stands on the launcher's first page, where a new player looks for it.
pub const LANGUAGE: &str = "language";

/// A page's settings in order, those that are shown (`all`: also what waits for the game's side).
pub fn on(page: Page, all: bool) -> impl Iterator<Item = &'static Def> {
    DEFS.iter().filter(move |d| d.page == page && d.shown != Shown::File && (all || d.shown != Shown::Later))
}

/// What a reset leaves: where the player's things are, and what isn't about how the game looks, sounds and plays.
pub const KEPT: &[&str] = &["game_dir", "update_dir", "save_folder", "save_backups", "language", "check_updates", "auto_settings"];

/// The settings of the picture, where another PC's trouble lies: what a safe start leaves out.
pub fn picture_keys() -> impl Iterator<Item = &'static str> {
    DEFS.iter().filter(|d| (matches!(d.page, Display | Graphics | Effects) || d.key == "window_size") && d.key != PRESET).map(|d| d.key)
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
    /// The card could do DLSS, but it couldn't start the last time (`trials`).
    pub dlss_failed: bool,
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
            let not = if k != "dlss" { "off" } else if self.dlss_file { "file" } else if self.dlss_failed { "failed" } else { "off" };
            s.push_str(&format!("{k} = {}\n", if v { "on" } else { not }));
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
                "dlss" => (h.dlss, h.dlss_file, h.dlss_failed) = (on, v == "file", v == "failed"),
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

    /// The card can do DLSS, whatever is still in its way.
    pub fn does_dlss(&self) -> bool {
        self.dlss || self.dlss_file || self.dlss_failed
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
    /// The room the picture has where its size is automatic: the screen, or the window.
    pub fn room(&self, v: &Values) -> Option<(u32, u32)> {
        let s = self.screen(v)?;
        Some(if v.get("display_mode") == "windowed" { settings::window_size(&settings::Settings::from_values(v), s.work) } else { s.size })
    }
    /// How large the picture is as things are, as far as that is known.
    pub fn picture(&self, v: &Values) -> Option<(u32, u32)> {
        size(&v.get("resolution")).or_else(|| Some(settings::render_size_for(self.room(v)?.0, self.room(v)?.1, settings::shape_of(&v.get("aspect_ratio")))))
    }
}

/// Why a setting does nothing as things are: it is greyed out then, and says so. None: it counts. (The owner's wish, 2026-12-28.)
pub fn idle(key: &str, here: &Here, v: &Values) -> Option<&'static str> {
    let upscales = v.get("upscaler") != "off";
    let hdr = here.screen(v).and_then(|s| s.hdr);
    match key {
        "monitor" if here.screens.len() == 1 => Some("You have only one screen."),
        "refresh_rate" if v.get("display_mode") != "fullscreen" => Some("Only used in Fullscreen."),
        "hdr" if hdr == Some(false) => Some("Turn on HDR in your system's display settings first."),
        "hdr_white" if hdr == Some(false) || !v.on("hdr") => Some("Only used with HDR."),
        QUALITY if !upscales => Some("Only used with Upscaling."),
        "render_scale" if upscales => Some("Only used without Upscaling."),
        k if k.starts_with("ray_traced") && !here.rays => Some("This graphics card has no ray tracing."),
        "hud_width" if here.picture(v).is_some_and(|(w, h)| w as f32 / h.max(1) as f32 <= 1.8) => Some("Only used on an ultrawide screen."),
        "mute_in_background" if v.on("pause_in_background") => Some("The game already pauses in the background."),
        _ => None,
    }
}
/// A setting this PC has no use for isn't shown at all: which card, where there is one.
pub fn is_offered(key: &str, here: &Here, v: &Values) -> bool {
    key != "gpu" || here.cards.len() > 1 || v.get(key) != "auto"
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
/// The same with the name of its shape, where it is wider than most screens.
fn shaped(z: (u32, u32)) -> String {
    match z.0 as f32 / z.1.max(1) as f32 {
        r if r > 3.2 => format!("{} (Super Ultrawide)", named(z)),
        r if r > 2.2 => format!("{} (Ultrawide)", named(z)),
        _ => named(z),
    }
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
            l.iter_mut().filter(|e| e.0 == "display").for_each(|e| if let Some(hz) = hz { e.1 = format!("Match Screen ({hz})") });
            l.push((OWN.to_string(), own_rate(&now)));
            l
        }
        "resolution" => {
            // (What the screen can show, but for the smallest, and the usual ones; the player's own among them.)
            let own = here.screen(v).into_iter().flat_map(|m| m.modes.iter().map(|m| (m.0, m.1))).filter(|z| z.0 >= 1280 && z.1 >= 720 && z.0 % 2 == 0 && z.1 % 2 == 0);
            let mut l: Vec<(u32, u32)> = own.chain(SIZES.iter().copied()).filter(|z| settings::render_size_ok(*z)).chain(size(&now)).collect();
            l.sort_unstable_by_key(|z| (z.0 as u64 * z.1 as u64, z.0));
            l.dedup();
            let auto = here.room(v).map(|r| settings::render_size_for(r.0, r.1, settings::shape_of(&v.get("aspect_ratio"))));
            let auto = ("display".to_string(), auto.map_or("Automatic".to_string(), |z| format!("Automatic ({})", named(z))));
            std::iter::once(auto).chain(l.into_iter().map(|z| (format!("{}x{}", z.0, z.1), shaped(z)))).collect()
        }
        "monitor" => {
            let known: Vec<(String, String)> = here.screens.iter().map(|m| (m.key.clone(), m.name.clone())).collect();
            // (A screen that isn't there, or that Windows numbers otherwise by now, has no name that says anything, and the main one stands in for it: that is Automatic. The file keeps
            // it until another is chosen, it may come back.)
            let gone = now != "primary" && !known.iter().any(|k| k.0.eq_ignore_ascii_case(&now));
            std::iter::once(s(if gone { &now } else { "primary" }, "Automatic")).chain(known).collect()
        }
        "refresh_rate" => {
            // (Of the size the screen will be set to: the picture's where it can show that, else its own.)
            let rates = |m: &Screen| {
                let of = |z: (u32, u32)| m.modes.iter().filter(|m| (m.0, m.1) == z).map(|m| m.2).collect::<Vec<_>>();
                size(&v.get("resolution")).map(&of).filter(|l| !l.is_empty()).unwrap_or_else(|| of(m.size))
            };
            let mut l: Vec<u32> = here.screen(v).map(rates).unwrap_or_default();
            l.extend(now.parse::<u32>().ok());
            l.sort_unstable();
            l.dedup();
            std::iter::once(s("desktop", "Automatic")).chain(l.into_iter().map(|r| (r.to_string(), format!("{r} Hz")))).collect()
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
        "hdr_white" => numbers(&[0, 100, 150, 200, 250, 300, 400, 500], " nits", &[("0", "Match Desktop"), ("300", "300 nits (Original)")]),
        "render_scale" => {
            let mut l = numbers(&[33, 50, 60, 70, 80, 90, 100, 125, 150, 200], " %", &[("100", "100 % (Native)"), ("200", "200 % (Supersampling)")]);
            // (The best first.)
            l.reverse();
            l
        }
        "field_of_view" => numbers(&(VIEW.0..=VIEW.2).step_by(5).collect::<Vec<_>>(), "", &[("70", "70 (Original)")]),
        "detail_distance" => numbers(&[50, 75, 100, 150, 200, 250, 300], " %", &[("100", "100 % (Original)")]),
        "camera_distance" => numbers(&[50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 175, 200], " %", &[("100", "100 % (Original)")]),
        "save_backups" => numbers(&[0, 5, 10, 20, 50, 100], "", &[("0", "Off")]),
        "sharpening" => numbers(&(0..=20).map(|k| k * 10).collect::<Vec<_>>(), " %", &[("0", "Off"), ("100", "100 % (Original)")]),
        "upscaler" => {
            // (The makers' that this PC can run, and the one set if it can't. DLSS on every card that could do it: whoever chooses it without NVIDIA's file for it is asked whether to fetch that, and one that couldn't start is
            // tried once more.)
            let there = |k: &str| match k { "dlss" => here.does_dlss(), "fsr" => here.fsr, "xess" => here.xess, _ => true };
            let Choice(l) = d.kind else { unreachable!() };
            list(l).into_iter().filter(|e| there(&e.0) || e.0 == now).collect()
        }
        // (Coarser than on the PS4 only for whoever has it so.)
        "texture_filtering" => {
            let Choice(l) = d.kind else { unreachable!() };
            list(l).into_iter().filter(|e| e.0 != "2x" || now == "2x").collect()
        }
        "ray_traced_ao" | "ray_traced_shadows" if !here.rays => vec![s("off", "Off")],
        _ => match d.kind {
            Toggle => vec![s("on", "On"), s("off", "Off")],
            // (What the player put together says so, and can't be chosen.)
            Choice(l) => list(l).into_iter().filter(|e| e.0 != "custom" || now == "custom").collect(),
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
/// What a setting is for, as a page says it: with that it needs a restart, or why it does nothing here. (Each part in the player's language, `say`.)
pub fn help(d: &Def, here: &Here, say: impl Fn(&str) -> String) -> String {
    if d.key.starts_with("ray_traced") && !here.rays {
        return say("This graphics card has no ray tracing.");
    }
    if d.key == "upscaler" && here.dlss_failed {
        return say(DLSS_FAILED);
    }
    if d.start { format!("{} {}", say(d.help), say(RESTART)) } else { say(d.help) }
}
pub const RESTART: &str = "Needs a game restart.";
/// Said where Upscaling is chosen.
pub const DLSS_FAILED: &str = "DLSS couldn't start. Choose it again to try it once more.";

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
            // (The field of view was so many degrees more or less than the game's own until 2026-12-28.)
            let n = n.map(|n| if d.key == "field_of_view" && (-10..=40).contains(&n) { n + VIEW.1 } else { n });
            match (word(l), n) {
                (Some(w), _) => Ok(w),
                (_, Ok(n)) if (lo..=hi).contains(&n) => Ok(n.to_string()),
                _ => no(format!("{} or a number from {lo} to {hi}", words(l))),
            }
        }
        Size(w, _) if low == w => Ok(w.to_string()),
        Size(w, _) => match size(&low) {
            Some(z) if d.key != "resolution" && z.0 >= 320 && z.1 >= 180 || settings::render_size_ok(z) => Ok(format!("{}x{}", z.0, z.1)),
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
        Number(l, lo, hi) if l.is_empty() => format!(" ({lo} to {hi})"),
        Number(l, lo, hi) => format!(" ({}, {lo} to {hi})", known(l)),
        // (Two lines in the file, its width and its height.)
        Size(..) if d.key == "window_size" => " (0 is automatic)".into(),
        Size(w, _) => format!(" ({w}, 1920x1080)"),
        Text if d.key == "language" => format!(" ({})", Language::ALL.map(|l| l.key()).join(", ")),
        Key | Text => String::new(),
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub fn everything() -> Here {
        let screen = |key: &str, name: &str, primary, size: (u32, u32), hz| Screen { key: key.into(), name: name.into(), primary, size, hz, work: (size.0, size.1 - 48), modes: vec![(size.0, size.1, hz), (size.0, size.1, 60), (1920, 1080, 60)], hdr: Some(false) };
        Here {
            screens: vec![screen(r"\\.\DISPLAY1", "A", true, (2560, 1440), 165), screen(r"\\.\DISPLAY2", "B", false, (3440, 1440), 100)],
            cards: vec!["Card One".into()],
            sound: vec!["Speakers".into()],
            languages: vec![],
            dlss: true,
            dlss_file: false,
            dlss_failed: false,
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
                assert_eq!(l.is_empty(), matches!(d.key, "game_dir" | "update_dir" | "save_folder" | "release_mouse" | "window_size"), "{}", d.key);
                for (value, name) in l.iter().filter(|(v, _)| v != OWN) {
                    assert!(normalize(d, value).as_deref() == Ok(value) && !name.is_empty(), "{} {value}", d.key);
                }
                if !l.is_empty() && (here.rays || !d.key.starts_with("ray_traced")) {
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
            assert!(d.label.chars().count() <= 31, "{}", d.label);
            texts.extend([d.label.to_string(), d.help.to_string()]);
            texts.extend(values(d.key, &everything(), &v).into_iter().map(|v| v.1));
        }
        texts.extend([BINDINGS.0.to_string(), BINDINGS.1.to_string(), RESTART.to_string()]);
        for t in &texts {
            assert!(!t.contains([':', ';', '\u{2236}', '\u{ff1a}', '\u{ff1b}']) && t.chars().count() <= 100, "{t}");
        }
    }

    #[test]
    fn what_a_pc_offers_is_read_as_it_was_written() {
        let h = Here { screens: vec![], no_card: Some("Card One lacks this".into()), ..everything() };
        assert_eq!(Here::read(&h.text()), h);
        assert_eq!(Here::read(""), Here::default());
        assert!(Here::read("dlss = file\n").dlss_file && !Here::read("dlss = file\n").dlss_failed);
        let failed = Here { dlss: false, dlss_failed: true, ..h };
        assert_eq!(Here::read(&failed.text()), failed);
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
        assert_eq!(now("resolution", "3440x1440").1, "3440 x 1440 (Ultrawide)");
        assert_eq!(now("resolution", "2048x1152").1, "2048 x 1152");
        assert_eq!(now("save_backups", "12").1, "12");
        assert_eq!(now("save_backups", "0").1, "Off");
        assert_eq!((now("field_of_view", "73").1, now("field_of_view", "70").1, now("field_of_view", "10").1), ("73".into(), "70 (Original)".into(), "80".into()));
        assert_eq!((now("render_scale", "77").1, now("hdr_white", "300").1), ("77 %".into(), "300 nits (Original)".into()));
        assert_eq!((now("frames_between", "3").0, now("frame_cap", "157").1), ("4x".into(), "157 (Custom)".into()));
    }

    /// Settings from 0.8.3 named `\\.\DISPLAY6`, which was DISPLAY1 by then, and the list said just that (2026-12-28).
    #[test]
    fn a_screen_that_is_gone_reads_as_the_one_that_counts() {
        let here = everything();
        let mut v = Values::default();
        let list = |v: &Values| values("monitor", &here, v);
        let named = |v: &Values| list(v)[index(&list(v), &v.get("monitor"))].1.clone();
        assert_eq!((list(&v).len(), named(&v)), (3, "Automatic".to_string()));
        v.put("monitor", r"\\.\DISPLAY6").unwrap();
        assert_eq!(list(&v).into_iter().map(|e| e.1).collect::<Vec<_>>(), ["Automatic", "A", "B"]);
        assert_eq!((named(&v), here.screen(&v).map(|s| s.name.as_str())), ("Automatic".to_string(), Some("A")));
        v.put("monitor", r"\\.\DISPLAY2").unwrap();
        assert_eq!((list(&v)[0].0.as_str(), named(&v)), ("primary", "B".to_string()));
    }
    /// The picture's size reads as the game will work it out: by the screen or the window; the others are what they say.
    #[test]
    fn sizes_read_as_they_will_be() {
        let here = everything();
        let mut v = Values::default();
        let list = |v: &Values| values("resolution", &here, v);
        assert_eq!(list(&v)[0].1, "Automatic (2560 x 1440)");
        assert!(list(&v).iter().any(|e| e.1 == "1920 x 1080") && list(&v).windows(2).skip(1).all(|w| size(&w[0].0).map(|z| z.0 * z.1) <= size(&w[1].0).map(|z| z.0 * z.1)));
        v.put("monitor", r"\\.\DISPLAY2").unwrap();
        assert_eq!(list(&v)[0].1, "Automatic (3440 x 1440)");
        v.put("display_mode", "windowed").unwrap();
        assert_eq!(list(&v)[0].1, "Automatic (1856 x 1044)");
        // The rates of the size chosen, on the screen chosen; its own where it can't be set to that.
        let rates = |v: &Values| values("refresh_rate", &here, v).into_iter().map(|e| e.0).collect::<Vec<_>>();
        assert_eq!(rates(&v), ["desktop", "60", "100"]);
        v.put("resolution", "1920x1080").unwrap();
        assert_eq!(rates(&v), ["desktop", "60"]);
        v.put("resolution", "1600x900").unwrap();
        assert_eq!(rates(&v), ["desktop", "60", "100"]);
    }

    /// What does nothing as things are says why, and what a PC has no use for isn't there. (The owner's wish, 2026-12-28.)
    #[test]
    fn what_does_nothing_says_why() {
        let (mut here, mut v) = (everything(), Values::default());
        let of = |here: &Here, v: &Values| ["monitor", "refresh_rate", "hdr", "hdr_white", QUALITY, "render_scale", "ray_traced_ao", "hud_width", "mute_in_background"].map(|k| idle(k, here, v).is_some());
        assert_eq!(of(&here, &v), [false, true, true, true, true, false, false, true, false]);
        here.screens.pop();
        here.screens[0].hdr = Some(true);
        here.rays = false;
        for (k, x) in [("display_mode", "fullscreen"), ("upscaler", "fsr"), ("resolution", "3440x1440"), ("pause_in_background", "on")] {
            v.put(k, x).unwrap();
        }
        assert_eq!(of(&here, &v), [true, false, false, false, false, true, true, false, true]);
        assert!(!is_offered("gpu", &here, &v) && is_offered("vsync", &here, &v));
        here.cards.push("Card Two".into());
        assert!(is_offered("gpu", &here, &v));
        // Every RTX card has DLSS in its list, with NVIDIA's file for it or without, and so has one it couldn't start on.
        let dlss = |h: &Here| values("upscaler", h, &Values::default()).iter().any(|e| e.0 == "dlss");
        let failed = Here { dlss_failed: true, ..Here::default() };
        assert_eq!([dlss(&Here { dlss: true, ..Here::default() }), dlss(&Here { dlss_file: true, ..Here::default() }), dlss(&failed), dlss(&Here::default())], [true, true, true, false]);
        let said = |h: &Here| help(def("upscaler").unwrap(), h, |t| t.to_string());
        assert_eq!((said(&failed).as_str(), said(&Here::default()) == DLSS_FAILED), (DLSS_FAILED, false));
    }
}
