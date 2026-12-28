//! The settings as they are: what the player's two files say (`settings.txt`; `input.txt` for the mouse's), and what they are at first for the rest. The files are the player's own: every line of them
//! stays as it is, remarks and what this version doesn't know included, but the value of what is changed. A file that is there and can't be read is never written over.
//!
//! `window_size` is two lines there, `window_width` and `window_height`; the quality preset is none, the settings it sets say which one it is, and the controller's layout is its buttons.
//!
//! **What versions before had otherwise** is understood as it was meant, and written anew once the player changes it: three sizes (`one_size`), the upscalers' part of them, one speed of the mouse for both ways.

use crate::bindings::{Bindings, LAYOUT, LAYOUTS, layout_of};
use crate::kv::{KvFile, strip_comment};
use crate::paths::Paths;
use crate::settings::{render_size_fixed, render_size_ok, shape_of};
use crate::table::{self, DEFS, Def, GONE, PAGES, PRESET, PRESETS, Page, QUALITY, Shown, def, normalize};
use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};

/// The two lines of the window's size.
const WINDOW: [&str; 2] = ["window_width", "window_height"];
/// The mouse's speed as versions before had it: one line for both ways.
const BOTH_WAYS: &str = "mouse_sensitivity";
const WAYS: [&str; 2] = ["mouse_sensitivity_x", "mouse_sensitivity_y"];
/// How much the picture was enlarged, as versions up to 0.8.3 had it, with an upscaler or without one: that one's quality now, or the render scale.
const UPSCALING: &str = "upscaling";
const SCALE: &str = "render_scale";
const UPSCALER: &str = "upscaler";
fn scale_of(upscaling: &str) -> Option<&'static str> {
    [("quality", "67"), ("balanced", "58"), ("performance", "50"), ("ultra_performance", "33")].iter().find(|x| x.0 == upscaling.trim().to_ascii_lowercase()).map(|x| x.1)
}
/// The picture's own size, as versions before 2026-12-28 had it: beside it stood that of the screen in fullscreen (`resolution`, which is the one there is now) and that of the window.
const PICTURE: &str = "render_resolution";
const RESOLUTION: &str = "resolution";
/// The one size that those said together. In fullscreen the screen's counted where the picture's went by it. The usual sizes of the picture named a height: how wide it was went by its shape, or by the
/// `screen`'s.
fn one_size(mode: &str, picture: &str, full: &str, shape: Option<(u32, u32)>, screen: impl Fn() -> Option<(u32, u32)>) -> String {
    let named = |z: (u32, u32)| format!("{}x{}", z.0, z.1);
    if let Some(z) = table::size(picture).filter(|z| render_size_ok(*z)) {
        let z = if z.0 * 9 != z.1 * 16 { z } else { render_size_fixed(z, shape, if shape.is_some() { z } else { screen().unwrap_or(z) }) };
        return named(z);
    }
    if mode == "fullscreen" { full.to_string() } else { "display".into() }
}

/// The size of menus and hints together, as versions before had it: each has its own now.
const BOTH_SIZES: &str = "hud_size";
const SIZES: [&str; 2] = ["menu_size", "hud_scale"];

#[derive(Clone, Debug, Default)]
pub struct Values {
    set: BTreeMap<&'static str, String>,
    /// What `write` has to put into the files; false: only where a line of it is there (back to what it is at first).
    changed: BTreeMap<&'static str, bool>,
    /// There is a settings file.
    pub there: bool,
    /// It has the three sizes of before.
    sizes: bool,
}
impl PartialEq for Values {
    fn eq(&self, o: &Values) -> bool {
        DEFS.iter().all(|d| self.get(d.key) == o.get(d.key))
    }
}

/// Whether a value may hold the sign of a remark itself: folders, and names Windows gives.
fn whole(d: &Def) -> bool {
    matches!(d.key, "game_dir" | "update_dir" | "save_folder" | "monitor" | "audio_device")
}
/// A setting's value as its line has it, without a remark behind it.
fn said<'a>(d: &Def, raw: &'a str) -> &'a str {
    if whole(d) { raw } else { strip_comment(raw) }
}

impl Values {
    /// From the texts of both files, and what in the settings couldn't be taken (for the log).
    pub fn parse(settings: &str, input: &str) -> (Values, Vec<String>) {
        Values::of(&KvFile::parse(settings), &KvFile::parse(input), || None)
    }

    fn of(settings: &KvFile, input: &KvFile, screen: impl Fn() -> Option<(u32, u32)>) -> (Values, Vec<String>) {
        let (mut v, mut errors) = (Values::default(), Vec::new());
        let mut window = [0u32; 2];
        let (mut before, mut size, mut picture) = (None, None, None);
        for (_, k, raw) in settings.entries() {
            if k == UPSCALING {
                before = scale_of(strip_comment(raw));
            }
            if k == BOTH_SIZES {
                size = Some(strip_comment(raw).to_string());
            }
            if k == PICTURE {
                picture = Some(strip_comment(raw).to_string());
            }
            if let Some(i) = WINDOW.iter().position(|w| *w == k) {
                match strip_comment(raw).parse() {
                    Ok(n) => window[i] = n,
                    Err(_) => errors.push(format!("settings.txt: {k} is a number of points, not '{raw}'")),
                }
                continue;
            }
            match def(&k).filter(|d| !d.input && d.key != PRESET && d.key != "window_size") {
                Some(d) => match normalize(d, said(d, raw)) {
                    Ok(value) => drop(v.set.insert(d.key, value)),
                    Err(e) => errors.push(format!("settings.txt: {e}")),
                },
                None if GONE.contains(&k.as_str()) => {}
                None => errors.push(format!("settings.txt: unknown setting '{k}'")),
            }
        }
        if let Some(s) = before.filter(|_| !v.says(SCALE)) {
            v.set.insert(SCALE, s.to_string());
        }
        // (With an upscaler the scale was that one's: it has its quality for it now.)
        if v.get(UPSCALER) != "off" && !v.says(QUALITY) {
            v.set.insert(QUALITY, table::quality_of(v.get(SCALE).parse().unwrap_or(100)).to_string());
            v.set.remove(SCALE);
        }
        if let Some(p) = picture {
            let one = one_size(&v.get("display_mode"), &p, &v.get(RESOLUTION), shape_of(&v.get("aspect_ratio")), screen);
            v.set.insert(RESOLUTION, one);
            v.sizes = true;
        }
        for d in SIZES.into_iter().filter_map(def) {
            if let Some(value) = size.as_ref().filter(|_| !v.says(d.key)).and_then(|s| normalize(d, s).ok()) {
                v.set.insert(d.key, value);
            }
        }
        if window[0] >= 320 && window[1] >= 180 {
            v.set.insert("window_size", format!("{}x{}", window[0], window[1]));
        }
        v.know_layout(if input.entries().next().is_none() { LAYOUTS[0].0 } else { layout_of(&input.text()) });
        // (The controls' lines there are `bindings`' to read, and to complain about.)
        for (_, k, raw) in input.entries() {
            let keys: Vec<&str> = if k == BOTH_WAYS { WAYS.to_vec() } else { vec![k.as_str()] };
            for d in keys.into_iter().filter_map(def).filter(|d| d.input) {
                if let Ok(value) = normalize(d, said(d, raw)) {
                    v.set.insert(d.key, value);
                }
            }
        }
        (v, errors)
    }

    /// Both files' settings. An error: one is there that can't be read now.
    pub fn read(p: &Paths) -> io::Result<(Values, Vec<String>)> {
        let (settings, input) = (KvFile::load(&p.settings_file())?, KvFile::load(&p.input_file())?);
        let (mut v, errors) = Values::of(&settings, &input, || crate::screens::list().first().map(|s| s.size));
        v.there = settings.entries().next().is_some();
        Ok((v, errors))
    }

    pub fn get(&self, key: &str) -> String {
        if key == PRESET {
            return PRESETS.iter().find(|p| p.1.iter().all(|(k, v)| self.get(k) == *v)).map_or("custom", |p| p.0).to_string();
        }
        self.set.get(key).cloned().or_else(|| def(key).map(|d| d.default.to_string())).unwrap_or_default()
    }
    pub fn on(&self, key: &str) -> bool {
        self.get(key) == "on"
    }
    /// A button of the controller was changed by itself: the layout they are in now.
    pub fn know_layout(&mut self, layout: &str) {
        self.set.insert(LAYOUT, layout.to_string());
    }
    /// Whether the files say anything about it.
    pub fn says(&self, key: &str) -> bool {
        self.set.contains_key(key)
    }

    /// Sets one (a preset: all that it sets), and what goes with it.
    pub fn put(&mut self, key: &str, value: &str) -> Result<(), String> {
        let d = def(key).ok_or_else(|| format!("unknown setting '{key}'"))?;
        let value = normalize(d, value)?;
        if key == PRESET {
            return PRESETS.iter().filter(|p| p.0 == value).flat_map(|p| p.1).try_for_each(|(k, v)| self.put(k, v));
        }
        // (The sizes and rates are another screen's now, the rates another size's.)
        let with: &[&str] = match key {
            "monitor" => &[RESOLUTION, "refresh_rate"],
            RESOLUTION => &["refresh_rate", "aspect_ratio"],
            _ => &[],
        };
        if self.get(key) != value {
            with.iter().for_each(|k| self.clear(k));
        }
        // (What is worked out from lines of before is written with what it hangs on, or it would be another the next time.)
        match key {
            "display_mode" if self.sizes => _ = self.changed.insert(RESOLUTION, true),
            UPSCALER => {
                let quality = self.get(QUALITY);
                self.set.insert(QUALITY, quality);
                self.changed.insert(QUALITY, true);
            }
            _ => {}
        }
        self.set.insert(d.key, value);
        self.changed.insert(d.key, true);
        Ok(())
    }
    /// For one start only: nothing of it is written.
    pub fn for_now(&mut self, key: &str, value: &str) {
        if let Some((d, v)) = def(key).and_then(|d| Some((d, normalize(d, value).ok()?))) {
            self.set.insert(d.key, v);
        }
    }
    /// As if the files said nothing of these. Nothing of it is written: for one start only.
    pub fn leave_out(&mut self, keys: impl IntoIterator<Item = &'static str>) {
        keys.into_iter().for_each(|k| drop(self.set.remove(k)));
    }
    /// Back to what it is at first.
    pub fn clear(&mut self, key: &str) {
        if key == LAYOUT {
            self.know_layout(LAYOUTS[0].0);
            self.changed.insert(LAYOUT, true);
        } else if let Some(d) = def(key) {
            self.set.remove(d.key);
            self.changed.insert(d.key, false);
        }
    }

    /// Takes what isn't in the files yet along, for whoever writes it: here it counts as written.
    pub fn split(&mut self) -> Values {
        let c = self.clone();
        self.changed.clear();
        c
    }
    /// That one has tried: what it couldn't write is to be written again.
    pub fn back(&mut self, c: Values) {
        self.there |= c.there;
        c.changed.into_iter().for_each(|(k, v)| _ = self.changed.entry(k).or_insert(v));
    }

    /// Whether something was changed that isn't in the files yet.
    pub fn unwritten(&self) -> bool {
        !self.changed.is_empty()
    }

    /// Puts what was changed into the files, read anew for it: whatever else came into them meanwhile stays.
    pub fn write(&mut self, p: &Paths) -> io::Result<()> {
        for input in [false, true] {
            let mine: Vec<(&'static str, bool)> = self.changed.iter().filter(|(k, _)| def(k).is_some_and(|d| d.input == input)).map(|(k, v)| (*k, *v)).collect();
            if mine.is_empty() {
                continue;
            }
            let file = if input { p.input_file() } else { p.settings_file() };
            let mut f = KvFile::load(&file)?;
            if f.entries().next().is_none() {
                f = KvFile::parse(&if input { crate::bindings::first_file() } else { first_file() });
                // (What suits this PC is still to be picked, and what is known here says so too: the launcher shows the picks as soon as it knows the PC.)
                if !input {
                    self.set.entry("auto_settings").or_insert_with(|| "pending".to_string());
                }
            }
            for (k, always) in mine {
                if k == LAYOUT {
                    let mut b = Bindings::parse(&f.text()).0;
                    b.lay_out(&self.get(LAYOUT));
                    b.store(&mut f);
                    continue;
                }
                self.put_line(&mut f, k, always);
            }
            f.save(&file)?;
            self.there |= !input;
            self.changed.retain(|k, _| def(k).is_some_and(|d| d.input != input));
        }
        Ok(())
    }
    fn put_line(&self, f: &mut KvFile, key: &'static str, always: bool) {
        let Some(d) = def(key) else { return };
        let value = self.get(key);
        let mut line = |k: &str, value: &str| {
            if f.get(k).is_some() {
                f.put(k, value, !whole(d));
            } else if always {
                f.add(&remark(d), k, value);
            }
        };
        if key == "window_size" {
            let (w, h) = table::size(&value).unwrap_or((0, 0));
            line(WINDOW[0], &w.to_string());
            return line(WINDOW[1], &h.to_string());
        }
        line(key, &value);
        // (What says the same in a version before's words goes: this one says it now.)
        if [SCALE, QUALITY].contains(&key) && f.get(UPSCALING).is_some() {
            f.remove(UPSCALING);
            f.set(key, &value);
        }
        if key == RESOLUTION && f.get(PICTURE).is_some() {
            f.remove(PICTURE);
            f.set(RESOLUTION, &value);
        }
        if SIZES.contains(&key) && f.get(BOTH_SIZES).is_some() {
            f.remove(BOTH_SIZES);
            SIZES.iter().for_each(|k| f.set(k, &self.get(k)));
        }
        // (The one line of versions before says it for both ways: each gets its own instead.)
        if WAYS.contains(&key) && f.get(BOTH_WAYS).is_some() {
            f.remove(BOTH_WAYS);
            WAYS.iter().for_each(|k| f.set(k, &self.get(k)));
        }
    }

    /// The settings of `keys` whose value is another in `before`, as `key = value`.
    pub fn changes<'a>(&self, before: &Values, keys: impl IntoIterator<Item = &'a str>) -> Vec<String> {
        keys.into_iter().filter(|k| self.get(k) != before.get(k)).map(|k| format!("{k} = {}", self.get(k))).collect()
    }
}

/// What stands over a setting's line in a file.
fn remark(d: &Def) -> String {
    format!("# {}. {}{}", d.label, d.help, table::may(d))
}

/// The settings of a page or a file with their remarks, at what they are at first. (What the game can't do yet isn't in it, nor what only files from before have.)
pub fn commented(input: bool) -> String {
    let mut s = String::new();
    let pages = [Page::Game].into_iter().chain(PAGES.iter().map(|p| p.0)).chain([Page::None]);
    for page in pages {
        for d in DEFS.iter().filter(|d| d.page == page && d.input == input && !matches!(d.shown, Shown::Later | Shown::File) && d.key != PRESET && d.key != LAYOUT) {
            let lines = match d.key {
                // (A file just made is one whose first start is still to come.)
                "auto_settings" => "auto_settings = pending\n".to_string(),
                k => format!("{k} = {}\n", d.default).replace(" = \n", " =\n"),
            };
            s.push_str(&format!("{}\n{lines}", remark(d)));
        }
    }
    s
}

/// The settings file as it is made at first.
pub fn first_file() -> String {
    format!("# The Last Guardian, settings. The launcher and the game's menu change these too.\n# Changes made here count from the next start. Delete the file for defaults.\n\n{}", commented(false))
}

// ---- Copies kept before a reset --------------------------------------------------------------------------------------------------------------------------

/// Keeps both files as they are, before a reset: `settings-backups/<file>-<UTC time>.txt`, the newest ten of each.
pub fn keep(p: &Paths) -> io::Result<()> {
    let (dir, stamp) = (p.settings_backups(), crate::time::stamp());
    for (file, name) in [(p.settings_file(), "settings"), (p.input_file(), "input")] {
        if let Some(b) = files::there(&file)? {
            files::replace(&dir.join(format!("{name}-{stamp}.txt")), &b)?;
            let mut old = kept(&dir, name);
            while old.len() > 10 {
                let _ = std::fs::remove_file(old.remove(0));
            }
        }
    }
    Ok(())
}
fn kept(dir: &Path, name: &str) -> Vec<PathBuf> {
    let ours = |p: &PathBuf| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(&format!("{name}-")) && n.ends_with(".txt"));
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(ours).collect();
    v.sort();
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paths::Layout;

    fn place(name: &str) -> Paths {
        let d = std::env::temp_dir().join(format!("tlg-config-values-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        Paths { layout: Layout::Portable, exe_dir: d.clone(), user: d.join("user"), cache: d.join("user"), game_root: d.join("user").join("game") }
    }

    /// The first file says what the settings are at first, every setting that counts, and nothing else.
    #[test]
    fn what_somebody_else_writes_counts_as_written() {
        let mut v = Values::default();
        v.put("vsync", "off").unwrap();
        let taken = v.split();
        assert!(!v.unwritten() && taken.unwritten() && taken.get("vsync") == "off");
        // It couldn't be written, and has changed since.
        v.put("vsync", "fast").unwrap();
        v.back(taken);
        assert!(v.unwritten() && v.get("vsync") == "fast");
    }

    #[test]
    fn the_first_file_says_what_is() {
        let (v, errors) = Values::parse(&first_file(), &crate::bindings::first_file());
        assert!(errors.is_empty(), "{errors:?}");
        for d in DEFS {
            assert_eq!(v.get(d.key), if d.key == "auto_settings" { "pending" } else { d.default }, "{}", d.key);
            assert_eq!(v.says(d.key), !matches!(d.shown, Shown::Later | Shown::File) && d.key != PRESET, "{}", d.key);
        }
        assert!(first_file().lines().all(|l| l.is_ascii()));
    }

    /// Only the value that was changed is another afterwards: order, remarks, spelling and lines nobody knows stay.
    #[test]
    fn the_players_file_stays_the_players() {
        let p = place("lines");
        let own = "# my settings\nVSync=on   # as I like it\n\nnew_shaders = skip\ntomorrow = 5\nwindow_width = 0\nsave_folder = D:\\Saves #1\nhdr_white = 250\n";
        files::replace(&p.settings_file(), own.as_bytes()).unwrap();
        let (mut v, errors) = Values::read(&p).unwrap();
        assert_eq!((v.there, errors.len()), (true, 1), "{errors:?}");
        assert_eq!((v.get("save_folder").as_str(), v.get("hdr_white").as_str()), ("D:\\Saves #1", "250"));
        v.put("vsync", "fast").unwrap();
        v.put("window_size", "1600x900").unwrap();
        v.put("save_folder", "E:\\More #2").unwrap();
        // The game wrote something meanwhile.
        let mut f = KvFile::load(&p.settings_file()).unwrap();
        f.set("volume", "40");
        f.save(&p.settings_file()).unwrap();
        v.write(&p).unwrap();
        let now = files::read(&p.settings_file()).unwrap().unwrap().replace("\r\n", "\n");
        let (kept, more) = now.split_at(now.find("volume").unwrap());
        assert_eq!(kept, own.replace("VSync=on ", "VSync=fast ").replace("window_width = 0", "window_width = 1600").replace("D:\\Saves #1", "E:\\More #2"));
        assert_eq!(more, "volume = 40\n# Window Size. How large the window was last. (0 is automatic)\nwindow_height = 900\n");
        // Read again it is the same, and nothing is left to write.
        let (again, _) = Values::read(&p).unwrap();
        assert!(again.get("window_size") == "1600x900" && again.get("volume") == "40" && v.changed.is_empty());
        std::fs::remove_dir_all(&p.exe_dir).unwrap();
    }

    #[test]
    fn a_change_makes_the_file_when_there_is_none() {
        let p = place("new");
        let (mut v, _) = Values::read(&p).unwrap();
        assert!(!v.there && v == Values::default());
        v.put("mouse_sensitivity_x", "0.5").unwrap();
        v.write(&p).unwrap();
        assert!(!p.settings_file().exists() && p.input_file().exists());
        assert_eq!(v.get("auto_settings"), "done");
        v.put("bloom", "off").unwrap();
        v.write(&p).unwrap();
        // (Known at once, not only when the files are read again.)
        assert_eq!(v.get("auto_settings"), "pending");
        let (v, _) = Values::read(&p).unwrap();
        assert!(v.there && !v.on("bloom") && v.get("mouse_sensitivity_x") == "0.5" && v.get("auto_settings") == "pending");
        // The keys came along with their first ones.
        assert_eq!(crate::bindings::Bindings::load(&p.input_file()).0.map, crate::bindings::Bindings::default().map);
        std::fs::remove_dir_all(&p.exe_dir).unwrap();
    }

    /// What can't be read is not taken for an empty file. (A folder in its place stands for a file somebody holds.)
    #[test]
    fn a_file_that_cant_be_read_is_never_written_over() {
        let p = place("held");
        std::fs::create_dir_all(p.settings_file()).unwrap();
        assert!(Values::read(&p).is_err());
        let mut v = Values::default();
        v.put("bloom", "off").unwrap();
        assert!(v.write(&p).is_err() && p.settings_file().is_dir());
        std::fs::remove_dir_all(&p.exe_dir).unwrap();
    }

    #[test]
    fn one_line_for_both_ways_becomes_two() {
        let p = place("ways");
        files::replace(&p.input_file(), b"mouse_sensitivity = 2 # quick\nls_up = Up\n").unwrap();
        let (mut v, _) = Values::read(&p).unwrap();
        assert_eq!((v.get(WAYS[0]).as_str(), v.get(WAYS[1]).as_str()), ("2", "2"));
        v.put(WAYS[1], "0.5").unwrap();
        v.write(&p).unwrap();
        let (v, _) = Values::read(&p).unwrap();
        assert_eq!((v.get(WAYS[0]).as_str(), v.get(WAYS[1]).as_str()), ("2", "0.5"));
        let f = KvFile::load(&p.input_file()).unwrap();
        assert!(f.get(BOTH_WAYS).is_none() && f.get("ls_up") == Some("Up"));
        std::fs::remove_dir_all(&p.exe_dir).unwrap();
    }

    #[test]
    fn a_preset_sets_its_settings_and_follows_them() {
        for (name, l) in PRESETS {
            let mut v = Values::default();
            v.put(PRESET, name).unwrap();
            assert!(l.iter().all(|(k, x)| v.get(k) == *x) && v.get(PRESET) == *name, "{name}");
        }
        let mut v = Values::default();
        assert_eq!(v.get(PRESET), "ps4");
        v.put("shadows", "high").unwrap();
        assert_eq!(v.get(PRESET), "custom");
        assert!(v.put(PRESET, "best").is_err() && v.put("nothing", "1").is_err());
    }

    /// The three sizes of before say what they always said, as one; once that is changed only it is left.
    #[test]
    fn three_sizes_are_one() {
        let of = |t: &str| Values::parse(t, "").0;
        let one = |mode: &str, picture: &str, full: &str, more: &str| of(&format!("display_mode = {mode}\nresolution = {full}\nrender_resolution = {picture}\n{more}")).get(RESOLUTION);
        assert_eq!([one("borderless", "display", "desktop", ""), one("borderless", "display", "1920x1080", ""), one("windowed", "display", "1920x1080", "")], ["display"; 3]);
        assert_eq!([one("borderless", "1920x1080", "desktop", ""), one("fullscreen", "display", "1920x1080", ""), one("fullscreen", "1600x900", "2560x1440", "")], ["1920x1080", "1920x1080", "1600x900"]);
        // A height, in the picture's own shape or the screen's.
        assert_eq!(one("borderless", "1920x1080", "desktop", "aspect_ratio = 21:9\n"), "2560x1080");
        assert_eq!((one_size("borderless", "1920x1080", "display", None, || Some((3440, 1440))), one_size("borderless", "2560x1080", "display", None, || Some((3440, 1440)))), ("2576x1080".into(), "2560x1080".into()));
        // A file of now says one itself, whatever the window's kind.
        assert_eq!(of("display_mode = windowed\nresolution = 1280x720\n").get(RESOLUTION), "1280x720");
        let p = place("sizes");
        files::replace(&p.settings_file(), b"display_mode = borderless\nresolution = 2560x1440\nrender_resolution = 1600x900 # quick\nwindow_width = 0\n").unwrap();
        let (mut v, _) = Values::read(&p).unwrap();
        v.put("display_mode", "fullscreen").unwrap();
        v.write(&p).unwrap();
        assert_eq!(files::read(&p.settings_file()).unwrap().unwrap().replace("\r\n", "\n"), "display_mode = fullscreen\nresolution = 1600x900\nwindow_width = 0\n");
        assert_eq!(Values::read(&p).unwrap().0.get(RESOLUTION), "1600x900");
        std::fs::remove_dir_all(&p.exe_dir).unwrap();
    }

    /// What the upscalers enlarged stood in the render scale, or in a line of its own.
    #[test]
    fn an_upscaler_has_its_quality() {
        let of = |t: &str| { let v = Values::parse(t, "").0; [UPSCALER, QUALITY, SCALE].map(|k| v.get(k)) };
        assert_eq!(of("upscaler = dlss\nrender_scale = 58\n"), ["dlss", "balanced", "100"]);
        assert_eq!(of("upscaler = fsr\nupscaling = performance\n"), ["fsr", "performance", "100"]);
        assert_eq!(of("upscaler = dlss\nupscaling = off\n"), ["dlss", "native", "100"]);
        assert_eq!(of("upscaler = off\nupscaling = quality\n"), ["off", "quality", "67"]);
        assert_eq!(of("upscaler = xess\nupscaling_quality = quality\nrender_scale = 80\n"), ["xess", "quality", "80"]);
        // Chosen now in a file of before, it is what the page showed, the next time too.
        let p = place("quality");
        files::replace(&p.settings_file(), b"upscaler = off\nupscaling = off\n").unwrap();
        let (mut v, _) = Values::read(&p).unwrap();
        v.put(UPSCALER, "fsr").unwrap();
        v.write(&p).unwrap();
        assert_eq!((v.get(QUALITY), Values::read(&p).unwrap().0.get(QUALITY)), ("quality".into(), "quality".into()));
        assert!(!files::read(&p.settings_file()).unwrap().unwrap().contains("upscaling = "));
        std::fs::remove_dir_all(&p.exe_dir).unwrap();
        assert_eq!((table::scene_share(&Values::parse("render_scale = 50\n", "").0), table::scene_share(&Values::parse("upscaler = dlss\nupscaling_quality = native\nrender_scale = 50\n", "").0)), (0.5, 1.0));
    }

    /// Another screen has other sizes and rates; a safe start leaves things out and writes nothing of it.
    #[test]
    fn what_goes_with_a_setting_follows_it() {
        let p = place("follow");
        files::replace(&p.settings_file(), b"monitor = primary\nresolution = 1920x1080\nrefresh_rate = 120\nshadows = high\n").unwrap();
        let (mut v, _) = Values::read(&p).unwrap();
        v.put("monitor", "primary").unwrap();
        assert_eq!((v.get("resolution").as_str(), v.get("refresh_rate").as_str()), ("1920x1080", "120"));
        v.put("resolution", "2560x1440").unwrap();
        assert_eq!((v.get("resolution").as_str(), v.get("refresh_rate").as_str()), ("2560x1440", "desktop"));
        v.put("refresh_rate", "60").unwrap();
        v.put("monitor", "Another").unwrap();
        assert_eq!((v.get("resolution").as_str(), v.get("refresh_rate").as_str()), ("display", "desktop"));
        let (mut v, _) = Values::read(&p).unwrap();
        v.leave_out(table::picture_keys());
        v.for_now("display_mode", "windowed");
        assert!(v.get("shadows") == "ps4" && v.get("display_mode") == "windowed" && !v.unwritten());
        v.put("volume", "40").unwrap();
        v.write(&p).unwrap();
        assert_eq!(files::read(&p.settings_file()).unwrap().unwrap().lines().next_back(), Some("volume = 40"));
        assert_eq!(Values::read(&p).unwrap().0.get("shadows"), "high");
        std::fs::remove_dir_all(&p.exe_dir).unwrap();
    }

    #[test]
    fn settings_are_kept_before_a_reset() {
        let p = place("reset");
        files::replace(&p.settings_file(), b"bloom = off\nmine = 1\n").unwrap();
        for _ in 0..2 {
            keep(&p).unwrap();
        }
        assert_eq!(files::read(&kept(&p.settings_backups(), "settings")[0]).unwrap().unwrap(), "bloom = off\nmine = 1\n");
        // Back to the first ones: lines that are there change, none is added.
        let (mut v, _) = Values::read(&p).unwrap();
        DEFS.iter().for_each(|d| v.clear(d.key));
        v.write(&p).unwrap();
        assert_eq!(files::read(&p.settings_file()).unwrap().unwrap(), "bloom = on\r\nmine = 1\r\n");
        std::fs::remove_dir_all(&p.exe_dir).unwrap();
    }
}
