//! The files of every released version (0.4.0 to 0.8.3; those between had the same as the one before): read whole, with everything a player could have set in them, and left as they are but for what is
//! changed. (`old/`: the files each version made at its first start.)

use tlg_config::bindings::{Bindings, CONTROLS, Input, input_name};
use tlg_config::kv::KvFile;
use tlg_config::paths::{Layout, Paths};
use tlg_config::settings::{DisplayMode, FrameCap, Language, Settings};
use tlg_config::table::{self, DEFS, GONE};
use tlg_config::{Values, values};

const SETTINGS: [(&str, &str); 9] = [
    ("0.4.0", include_str!("old/settings-0.4.0.txt")),
    ("0.5.0", include_str!("old/settings-0.5.0.txt")),
    ("0.6.0", include_str!("old/settings-0.6.0.txt")),
    ("0.7.0", include_str!("old/settings-0.7.0.txt")),
    ("0.7.1", include_str!("old/settings-0.7.1.txt")),
    ("0.8.0", include_str!("old/settings-0.8.0.txt")),
    ("0.8.1", include_str!("old/settings-0.8.1.txt")),
    ("0.8.2", include_str!("old/settings-0.8.2.txt")),
    ("0.8.3", include_str!("old/settings-0.8.3.txt")),
];
const KEYS: [(&str, &str); 2] = [("0.4.0", include_str!("old/input-0.4.0.txt")), ("0.8.2", include_str!("old/input-0.8.2.txt"))];

/// What the versions took, as it could be written, and what it is now.
const SET: &[(&str, &str, &str)] = &[
    ("display_mode", "Borderless", "borderless"),
    ("display_mode", "window", "windowed"),
    ("display_mode", "exclusive # the real one", "fullscreen"),
    ("monitor", r"\\.\DISPLAY2", r"\\.\DISPLAY2"),
    ("monitor", "", "primary"),
    ("refresh_rate", "144hz", "144"),
    ("refresh_rate", "60 Hz # calm", "60"),
    ("refresh_rate", "0", "desktop"),
    ("vsync", "fifo", "on"),
    ("vsync", "immediate", "off"),
    ("vsync", "mailbox", "fast"),
    ("vsync", "FAST", "fast"),
    ("scaling", "stretch", "stretch"),
    ("filter", "nearest", "sharp"),
    ("filter", "linear", "smooth"),
    ("frame_cap", "30", "game"),
    ("frame_cap", "60", "60"),
    ("frame_cap", "120", "120"),
    ("frame_cap", "uncapped", "off"),
    ("frame_cap", "0", "off"),
    ("gpu", "RTX 4090 # the good one", "RTX 4090"),
    ("gpu", "", "auto"),
    ("volume", "35", "35"),
    ("game_dir", r"D:\Games #1\CUSA03627", r"D:\Games #1\CUSA03627"),
    ("update_dir", r"D:\Games #1\CUSA03627-patch", r"D:\Games #1\CUSA03627-patch"),
    // From 0.5.0 on.
    ("language", "sp", "spanish"),
    ("language", "Chinese-Traditional # home", "chinese-traditional"),
    // From 0.7.1 on.
    ("hdr", "on", "on"),
    ("hdr", "auto", "on"),
    ("hdr", "game", "on"),
    ("hdr", "off", "off"),
    ("hdr_white", "250 nits", "250"),
    ("hdr_white", "0", "0"),
    // From 0.8.0 on.
    ("shadows", "ultra", "high"),
    ("shadows", "low", "low"),
    ("upscaler", "dlss", "dlss"),
    ("sharpening", "0", "0"),
    ("texture_filtering", "16x", "16x"),
    ("ambient_occlusion", "full", "full"),
    ("bloom", "off", "off"),
    ("aspect_ratio", "32:9", "32:9"),
    ("button_prompts", "playstation", "playstation"),
    ("skip_intro", "on", "on"),
    ("speakers", "7.1", "7.1"),
    ("audio_device", "Speakers (Realtek #2)", "Speakers (Realtek #2)"),
    ("save_folder", r"E:\Saves #2", r"E:\Saves #2"),
    ("auto_settings", "done", "done"),
    // From 0.8.2 on.
    ("overlays", "off", "off"),
    ("trico_play", "on", "on"),
];

fn line_of(text: &str, key: &str) -> Option<String> {
    text.lines().find(|l| l.trim_start().starts_with(key) && l[key.len()..].trim_start().starts_with('=')).map(str::to_string)
}

/// Every line they were made with is known, and says what it always said.
#[test]
fn every_versions_file_is_read_whole() {
    for (version, text) in SETTINGS {
        let (v, errors) = Values::parse(text, "");
        assert!(errors.is_empty(), "{version}: {errors:?}");
        for (_, k, raw) in KvFile::parse(text).entries() {
            if GONE.contains(&k.as_str()) || k.starts_with("window_") {
                continue;
            }
            let d = table::def(&k).unwrap_or_else(|| panic!("{version}: {k}"));
            assert_eq!(v.get(&k), table::normalize(d, raw).unwrap(), "{version}: {k}");
        }
        // (All at first as they are now, but for a first start still to come and what has another first value now, which stays for who has that in the file: white in HDR was as bright as the desktop's, the
        // game was in a window at 30 pictures a second with V-Sync on.)
        const THEN: [(&str, &str); 3] = [("display_mode", "windowed"), ("frame_cap", "game"), ("vsync", "on")];
        assert!(DEFS.iter().filter(|d| !["auto_settings", "hdr_white"].contains(&d.key)).all(|d| v.get(d.key) == THEN.iter().find(|t| t.0 == d.key).map_or(d.default, |t| t.1)), "{version}");
        assert_eq!(v.get("auto_settings"), if text.contains("auto_settings = pending") { "pending" } else { "done" }, "{version}");
        let now = Settings::default();
        assert_eq!(Settings { pc: now.pc.clone(), display_mode: now.display_mode, frame_cap: now.frame_cap, vsync: now.vsync, ..Settings::from_values(&v) }, now, "{version}");
    }
    for (version, text) in KEYS {
        let (b, errors) = Bindings::parse(text);
        assert!(errors.is_empty() && b == Bindings::default(), "{version}: {errors:?}");
        for (_, k, raw) in KvFile::parse(text).entries() {
            let Some(c) = CONTROLS.iter().find(|c| c.name == k) else { continue };
            assert_eq!(b.inputs(c.control).iter().map(|i| input_name(*i)).collect::<Vec<_>>().join(", "), raw, "{version}: {k}");
        }
    }
}

/// Whatever a player set in them counts, in whatever way it could be written.
#[test]
fn everything_a_player_could_set_counts() {
    for (version, text) in SETTINGS {
        let mut tried = 0;
        for (key, written, now) in SET {
            let Some(line) = line_of(text, key) else { continue };
            let (v, errors) = Values::parse(&text.replace(&format!("{line}\n"), &format!("{key} = {written}\n")), "");
            assert!(errors.is_empty() && v.get(key) == *now, "{version}: {key} = {written} is {} ({errors:?})", v.get(key));
            tried += 1;
        }
        assert!(tried >= 24, "{version}: {tried}");
        // (How much the picture was enlarged is the render scale now, until that is set, or the upscaler's quality.)
        if let Some(line) = line_of(text, "upscaling") {
            let old = text.replace(&format!("{line}\n"), "upscaling = performance # faster\n");
            assert_eq!(Values::parse(&old, "").0.get("render_scale"), "50", "{version}");
            assert_eq!(Values::parse(&format!("{old}render_scale = 100\n"), "").0.get("render_scale"), "100", "{version}");
            let with = Values::parse(&old.replace("upscaler = off\n", "upscaler = fsr\n"), "").0;
            assert_eq!(["upscaler", "upscaling_quality", "render_scale"].map(|k| with.get(k)), ["fsr", "performance", "100"], "{version}");
        }
        // (And the three sizes are one.)
        for (mode, key, size) in [("borderless", "render_resolution", "2560x1440"), ("fullscreen", "resolution", "1920 x 1080"), ("windowed", "render_resolution", "3440x1440")] {
            let (a, b) = (line_of(text, "display_mode").unwrap(), line_of(text, key).unwrap());
            let v = Values::parse(&text.replace(&format!("{a}\n"), &format!("display_mode = {mode}\n")).replace(&format!("{b}\n"), &format!("{key} = {size}\n")), "").0;
            assert_eq!(v.get("resolution"), size.replace(' ', ""), "{version}: {mode}");
        }
        // (And the one size of menus and hints is that of each, until its own is set.)
        if let Some(line) = line_of(text, "hud_size") {
            let old = text.replace(&format!("{line}\n"), "hud_size = 80 # smaller\n");
            let both = |t: &str| ["menu_size", "hud_scale"].map(|k| Values::parse(t, "").0.get(k));
            assert_eq!(both(&old), ["80", "80"], "{version}");
            assert_eq!(both(&format!("{old}hud_scale = 120\n")), ["80", "120"], "{version}");
        }
    }
    let text = SETTINGS[8].1.replace("window_width = 0", "window_width = 1600").replace("window_height = 0", "window_height = 900").replace("frame_cap = game", "frame_cap = 60").replace("display_mode = windowed", "display_mode = fullscreen");
    let s = Settings::from_values(&Values::parse(&text.replace("language = english", "language = japanese"), "").0);
    assert_eq!((s.window_width, s.window_height, s.frame_cap, s.display_mode, s.language), (1600, 900, FrameCap::Fps(60), DisplayMode::Fullscreen, Language::Japanese));
    // The keys, and the mouse's one line of before.
    let text = KEYS[0].1.replace("circle = E, MouseLeft", "circle = Q, vk7C, WheelUp # grab").replace("l3 = B", "l3 = none").replace("mouse_sensitivity_x = 1.0\nmouse_sensitivity_y = 1.0\n", "mouse_sensitivity = 2.5 # faster\n").replace("release_mouse = F1", "release_mouse = Grave").replace("menu_mouse = on", "menu_mouse = no");
    let (b, errors) = Bindings::parse(&text);
    let of = |name: &str| b.inputs(CONTROLS.iter().find(|c| c.name == name).unwrap().control).to_vec();
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!((of("circle"), of("l3")), (vec![Input::Key(b'Q'), Input::Key(0x7C), Input::WheelUp], vec![]));
    assert_eq!((b.sensitivity_x, b.sensitivity_y, b.release_key), (2.5, 2.5, 0xC0));
}

/// A change in the launcher or in the game changes that line and no other; what wasn't in the file yet comes after it.
#[test]
fn a_change_leaves_the_rest_of_the_file() {
    for (version, text) in SETTINGS {
        let d = std::env::temp_dir().join(format!("tlg-config-old-{version}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let p = Paths { layout: Layout::Portable, exe_dir: d.clone(), user: d.join("user"), cache: d.join("user"), game_root: d.join("user").join("game") };
        std::fs::create_dir_all(&p.user).unwrap();
        // (As Windows' programs of then wrote them.)
        std::fs::write(p.settings_file(), text.replace('\n', "\r\n")).unwrap();
        std::fs::write(p.input_file(), KEYS[0].1.replace('\n', "\r\n")).unwrap();
        let (mut v, _) = Values::read(&p).unwrap();
        for (k, x) in [("frame_cap", "60"), ("volume", "40"), ("window_size", "1600x900"), ("trico_drool", "on"), ("mouse_sensitivity_x", "1.5")] {
            v.put(k, x).unwrap();
        }
        v.write(&p).unwrap();
        let now = files::read(&p.settings_file()).unwrap().unwrap().replace("\r\n", "\n");
        let mut want = text.replace("frame_cap = game\n", "frame_cap = 60\n").replace("volume = 100\n", "volume = 40\n").replace("window_width = 0\n", "window_width = 1600\n").replace("window_height = 0\n", "window_height = 900\n");
        if text.contains("\ntrico_drool = ") {
            want = want.replace("trico_drool = off\n", "trico_drool = on\n");
            assert_eq!(now, want, "{version}");
        } else {
            assert!(now.starts_with(&want) && now.lines().last() == Some("trico_drool = on") && now.lines().count() == want.lines().count() + 2, "{version}");
        }
        assert_eq!(files::read(&p.input_file()).unwrap().unwrap().replace("\r\n", "\n"), KEYS[0].1.replace("mouse_sensitivity_x = 1.0", "mouse_sensitivity_x = 1.5"), "{version}");
        // A key: that line alone.
        let mut b = Bindings::load(&p.input_file()).0;
        b.set_slot(CONTROLS[0].control, 0, Some(Input::Key(b'Z')));
        b.save(&p.input_file()).unwrap();
        assert_eq!(files::read(&p.input_file()).unwrap().unwrap().replace("\r\n", "\n"), KEYS[0].1.replace("mouse_sensitivity_x = 1.0", "mouse_sensitivity_x = 1.5").replace("ls_up = W", "ls_up = Z"), "{version}");
        // Kept before a reset, and the reset leaves lines nobody knows any more.
        values::keep(&p).unwrap();
        DEFS.iter().for_each(|d| v.clear(d.key));
        v.write(&p).unwrap();
        let (again, errors) = Values::read(&p).unwrap();
        assert!(errors.is_empty() && again == Values::default() && !files::read(&p.settings_file()).unwrap().unwrap().contains("render_resolution"), "{version}: {errors:?}");
        assert!(files::read(&p.settings_file()).unwrap().unwrap().contains("close_launcher = off"));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
