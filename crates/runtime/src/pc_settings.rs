//! The PC Settings pages of the game's own menus: what each page holds, the settings as they are now, and what applies them. The
//! settings themselves (pages, names, helps, values, defaults) are `tlg_config::table`'s, the same the launcher and the player's files have; a
//! new line there is a new row here. Changes are in force at once and written to the player's files. (Pages and their order are those of the
//! another port, `crates/iss/src/pages.rs`: 2026-12-28.)
//!
//! Where the game itself holds a setting, its own object does the work:
//! the engine's post-processing (`_default_env_pp`), render (`_rcfg`) and
//! camera objects, changed by the port's game script (`engine`: overrides
//! it keeps in force each frame - the game's scripts change some of these
//! fields as they go, and an override remembers the game's own value to
//! put back when it is lifted). The others apply here: the presenter, the
//! frame-rate limit, the sound output, the button prompts.
//!
//! A setting that cannot change while the game runs (the render size and
//! shape: the game allocates its render targets once) is marked as taking
//! effect at the next start, and the page says so.

use crate::pc_menu::tr;
use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use tlg_config::bindings::{CONTROLS, Input, PADS, input_label, pad_label};
use tlg_config::table::{self, BINDINGS, Def, KEPT, Kind, OWN, PAGES, Page, Shown, def};
use tlg_config::Values;

/// The Extras page's settings and the globals that switch them on in the
/// game's scripts (script_fixes' EXTRAS).
const EXTRAS: &[(&str, &str)] = &[("trico_drool", "TLG_X_DROOL"), ("cut_hints", "TLG_X_HINTS"), ("e3_slow_motion", "TLG_X_E3"), ("trico_play", "TLG_X_PLAY")];

/// For the script: per Extras setting its global and whether it is on.
pub fn extras() -> Vec<String> {
    EXTRAS.iter().flat_map(|&(k, g)| [g.to_string(), if get(k) == "on" { "1".to_string() } else { String::new() }]).collect()
}

/// What the script calls a page.
fn id_of(name: &str) -> String {
    name.to_ascii_lowercase()
}
fn page_of(id: &str) -> Option<Page> {
    PAGES.iter().find(|p| id_of(p.1) == id).map(|p| p.0)
}
/// A page's settings, in order. (Not the launcher's own.)
fn settings_on(page: Page) -> impl Iterator<Item = &'static Def> {
    let (here, v) = (crate::pc_here::here(), crate::config::values());
    table::on(page, table::shows_later()).filter(move |d| d.shown != Shown::Launcher && table::is_offered(d.key, &here, &v))
}
/// What decides how large the scene is drawn: that counts from the next start, whichever of them it is by.
fn is_scale(key: &str) -> bool {
    [table::QUALITY, "upscaler", "render_scale"].contains(&key)
}
/// A change of this waits for the next start.
fn waits(d: &Def, v: &Values) -> bool {
    if is_scale(d.key) { table::scene_share(v) != table::scene_share(started()) } else { d.start && v.get(d.key) != started().get(d.key) }
}

/// The settings the game started with (for those that count from a start on).
fn started() -> &'static Values {
    static V: OnceLock<Values> = OnceLock::new();
    V.get_or_init(crate::config::values)
}
/// Changes with every engine override change (the script refetches).
static ENGINE_GEN: AtomicU32 = AtomicU32::new(1);

pub fn get(key: &str) -> String {
    crate::config::values().get(key)
}

/// `Documents\The Last Guardian (tlg)\Saves`.
fn documents_saves() -> Option<std::path::PathBuf> {
    let home = std::env::var_os("USERPROFILE")?;
    Some(std::path::PathBuf::from(home).join("Documents").join("The Last Guardian (tlg)").join("Saves"))
}
fn short_path(p: &str) -> String {
    if p.chars().count() <= 40 {
        return p.to_string();
    }
    let tail: String = p.chars().rev().take(37).collect::<Vec<_>>().into_iter().rev().collect();
    format!("...{tail}")
}

/// What a setting can be set to here, and how each reads.
fn choices(d: &Def, v: &Values) -> Vec<(String, String)> {
    let now = v.get(d.key);
    if d.key == "save_folder" {
        let mut l = vec![("default".to_string(), tr("Default"))];
        l.extend(documents_saves().map(|p| (p.display().to_string(), tr("Documents"))));
        if !l.iter().any(|e| e.0 == now) {
            l.push((now.clone(), short_path(&now)));
        }
        return l;
    }
    let mut here = crate::pc_here::here();
    if d.key == "audio_device" {
        here.sound = crate::audio::devices();
    }
    let mut l = table::values(d.key, &here, v);
    // (A number of the player's own is written in the launcher: here it is one of the values, once there is one.)
    if let Some(i) = l.iter().position(|e| e.0 == OWN) {
        if now.parse::<u32>().is_ok() && !l.iter().any(|e| e.0 == now) { l[i] = (now.clone(), now) } else { drop(l.remove(i)) }
    }
    l.into_iter().map(|(v, n)| (v, tr(&n))).collect()
}

/// A row for the script: kind, key, label, value, options, help, flags.
type Row = [String; 7];
fn row(kind: &str, key: &str, label: &str, value: String, options: String, help: &str, flags: &str) -> Row {
    said(kind, key, label, value, options, tr(help), flags)
}
/// The same with a help that is in the player's language already.
fn said(kind: &str, key: &str, label: &str, value: String, options: String, help: String, flags: &str) -> Row {
    [kind.into(), key.into(), tr(label), value, options, help, flags.into()]
}

/// A setting's row.
fn setting(d: &'static Def, v: &Values) -> Row {
    let now = v.get(d.key);
    let (kind, value, options) = match d.kind {
        Kind::Slider(lo, hi, step, unit) => ("slider", now.clone(), format!("{lo}\t{hi}\t{step}\t{unit}")),
        Kind::Share(lo, hi, step) => ("slider", table::hundredths(&now).to_string(), format!("{lo}\t{hi}\t{step}\t %")),
        _ => {
            let l = choices(d, v);
            // (Monitors by name and the like may be written in more than one way.)
            let at = l.get(table::index(&l, &now)).map_or(now.clone(), |e| e.0.clone());
            ("choice", at, l.iter().flat_map(|(v, n)| [v.as_str(), n.as_str()]).collect::<Vec<_>>().join("\t"))
        }
    };
    let here = crate::pc_here::here();
    // (What does nothing as things are is grey, and says why.)
    let idle = table::idle(d.key, &here, v);
    let help = idle.map_or_else(|| table::help(d, &here, tr), tr);
    said(kind, d.key, d.label, value, options, help, if idle.is_some() { "d" } else if waits(d, v) { "p" } else { "" })
}

/// One page for the script: title, row count, then per row kind, key,
/// label, value, options (choices: value and label pairs; sliders: min,
/// max, step, unit; tab-separated), help and flags (`d`: it does nothing as
/// things are, `p`: a change waits for the next start).
pub fn page_rows(id: &str) -> Vec<String> {
    if id == "achievements" {
        return crate::achievements::page_rows();
    }
    let v = crate::config::values();
    let to = |id: &str, name: &str, help: &str| row("page", id, name, String::new(), id.into(), help, "");
    let (title, rows): (&str, Vec<Row>) = match (id, page_of(id)) {
        ("main", _) => {
            // (Screens and sound devices may have come or gone.)
            crate::pc_here::look();
            let mut l: Vec<Row> = PAGES.iter().map(|p| to(&id_of(p.1), p.1, p.2)).collect();
            // (Keys and buttons behind the page of controls, as in the launcher.)
            let at = PAGES.iter().position(|p| p.0 == Page::Controls).map_or(l.len(), |i| i + 1);
            l.insert(at, to("bindings", BINDINGS.0, BINDINGS.1));
            let (earned, all) = crate::achievements::earned();
            l.push(to("achievements", "Trophies", &format!("{earned} of {all} trophies earned.")));
            // (An action's options: the question asked first, Yes or No, if any.)
            l.push(row("action", "quit_game", "Quit Game", String::new(), tr("Quit the game?"), "Back to the desktop. Unsaved progress is lost.", ""));
            ("PC Settings", l)
        }
        ("bindings", _) => (BINDINGS.0, vec![to("keys", "Keyboard & Mouse", BIND_KEYS), to("buttons", "Controller", BIND_BUTTONS)]),
        ("keys", _) => ("Keyboard & Mouse", keys_rows()),
        ("buttons", _) => ("Controller", buttons_rows()),
        (_, Some(p)) => {
            let mut l: Vec<Row> = settings_on(p).map(|d| setting(d, &v)).collect();
            match p {
                Page::Saves => l.splice(1..1, [row("action", "choose_folder", "Choose Folder", String::new(), String::new(), "Another folder for saves. An empty one gets a copy of them.", ""), row("action", "open_folder", "Open Folder", String::new(), String::new(), "Shows the save folder.", "")]).for_each(drop),
                _ => {}
            }
            (PAGES.iter().find(|x| x.0 == p).map_or("", |x| x.1), l)
        }
        _ => return vec![],
    };
    [tr(title), rows.len().to_string()].into_iter().chain(rows.into_iter().flatten()).collect()
}

const BIND_KEYS: &str = "Choose an action, then press its new key or mouse button.";
const BIND_BUTTONS: &str = "Choose an action, then press its new controller button.";

/// How a control's inputs read.
fn named(l: &[Input]) -> String {
    if l.is_empty() { "-".to_string() } else { l.iter().map(|&i| tr(&input_label(i))).collect::<Vec<_>>().join(", ") }
}

/// The Keys and Buttons page's rows: per control its label and keys, then the key that lets go of the mouse.
fn keys_rows() -> Vec<Row> {
    let b = crate::input::bindings();
    let mut l: Vec<Row> = CONTROLS.iter().map(|c| row("bind", &format!("bind:{}", c.name), c.label, named(b.inputs(c.control)), String::new(), BIND_KEYS, "")).collect();
    let free = def("release_mouse").expect("in the table");
    l.push(row("bind", "bind:release_mouse", free.label, named(&[Input::Key(b.release_key)]), String::new(), free.help, ""));
    l
}

/// The Controller Buttons page's rows: what each of the game's buttons does, and what of the controller gives it.
fn buttons_rows() -> Vec<Row> {
    let b = crate::input::bindings();
    PADS.iter().filter_map(|(name, _)| CONTROLS.iter().find(|c| c.name == *name)).map(|c| row("bind", &format!("pad:{}", c.name), c.label, buttons_named(b.pad(c.name)), String::new(), BIND_BUTTONS, "")).collect()
}
fn buttons_named(l: &[u8]) -> String {
    let sony = crate::controllers::is_sony();
    if l.is_empty() { "-".to_string() } else { l.iter().map(|&i| tr(pad_label(i, sony))).collect::<Vec<_>>().join(", ") }
}

/// A key or mouse button being chosen: for which row (`bind:<name>`), and the keys held when the choice began.
static CAPTURE: Mutex<Option<(String, [bool; 256])>> = Mutex::new(None);
pub fn chooses() -> bool {
    CAPTURE.lock().is_some()
}

/// Starts choosing a control's key (`bind:<name>`): "ok" and what the page says meanwhile.
pub fn bind_start(key: &str) -> Vec<String> {
    if let Some(c) = key.strip_prefix("pad:").and_then(|n| CONTROLS.iter().find(|c| c.name == n)) {
        *CAPTURE.lock() = Some((key.to_string(), std::array::from_fn(|k| crate::window::key_down(k as u8))));
        *WAITS.lock() = Some(std::time::Instant::now());
        crate::controllers::catch(true);
        return vec!["ok".into(), tr(&format!("Press the new button for {}. Esc keeps {}.", tr(c.label), buttons_named(crate::input::bindings().pad(c.name))))];
    }
    let name = key.strip_prefix("bind:").unwrap_or("");
    let label = match CONTROLS.iter().find(|c| c.name == name) {
        Some(c) => c.label,
        None if name == "release_mouse" => def(name).expect("in the table").label,
        None => return vec!["unknown".into()],
    };
    let held = std::array::from_fn(|k| crate::window::key_down(k as u8));
    crate::pc_menu::take_mouse_presses();
    crate::pc_menu::take_wheel();
    *CAPTURE.lock() = Some((name.to_string(), held));
    vec!["ok".into(), tr(&format!("Press the new key for {}. Backspace clears it, Escape keeps it.", tr(label)))]
}

/// Since when a button of a controller is waited for: with nothing but that controller in hand there is no other way out than time.
static WAITS: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// The same for a controller's button.
fn button_poll(name: &str) -> String {
    let done = |r: String| {
        crate::controllers::catch(false);
        *CAPTURE.lock() = None;
        r
    };
    if let Some(i) = crate::controllers::caught() {
        let mut b = crate::input::bindings().clone();
        let other = b.pads.iter().find(|p| p.0 != name && p.1.contains(&i)).map(|p| p.0);
        b.set_pad(name, Some(i));
        crate::info!("pc settings: pad_{name} = {}", tlg_config::bindings::PAD_NAMES[i as usize]);
        apply_bindings(b);
        let label = |n: &str| CONTROLS.iter().find(|c| c.name == n).map_or(String::new(), |c| tr(c.label));
        return done(other.map_or("done".to_string(), |o| tr(&format!("{} is now {}. {} has it no longer.", label(name), buttons_named(&[i]), label(o)))));
    }
    if crate::window::key_down(0x1B) || WAITS.lock().is_none_or(|t| t.elapsed().as_secs() >= 6) {
        return done("cancel".into());
    }
    "wait".into()
}

/// While choosing: "wait", "done" (bound), "cleared", "cancel", or a note.
pub fn bind_poll() -> String {
    let pad = CAPTURE.lock().as_ref().and_then(|c| c.0.strip_prefix("pad:").map(str::to_string));
    if let Some(name) = pad {
        return button_poll(&name);
    }
    let mut cap = CAPTURE.lock();
    let Some((name, held)) = cap.as_ref() else { return "cancel".into() };
    let down = |k: usize| crate::window::key_down(k as u8);
    // (A key newly down; Shift, Ctrl and Alt by their left/right codes.)
    let key = (8..256usize).find(|&k| !matches!(k, 0x10 | 0x11 | 0x12) && down(k) && !held[k]);
    let (mouse, wheel) = (crate::pc_menu::take_mouse_presses(), crate::pc_menu::take_wheel());
    let input = match key {
        Some(0x1B) => {
            *cap = None;
            return "cancel".into();
        }
        Some(0x08) => None,
        Some(k) => Some(Input::Key(k as u8)),
        None if mouse != 0 => Some(Input::Mouse(mouse.trailing_zeros() as u8)),
        None if wheel != 0 => Some(if wheel > 0 { Input::WheelUp } else { Input::WheelDown }),
        None => return "wait".into(),
    };
    let name = name.clone();
    *cap = None;
    drop(cap);
    let mut b = crate::input::bindings().clone();
    let info = CONTROLS.iter().find(|c| c.name == name);
    let cant = |i: Input| {
        let (label, now) = match info {
            Some(c) => (c.label, named(b.inputs(c.control))),
            None => (def("release_mouse").expect("in the table").label, named(&[Input::Key(b.release_key)])),
        };
        tr(&format!("{} can't be used. {} stays {now}.", tr(&input_label(i)), tr(label)))
    };
    // (F10 opens these pages, F11 switches to the whole screen.)
    if let Some(i @ Input::Key(0x79 | 0x7A)) = input {
        return cant(i);
    }
    let Some(info) = info else {
        return match input {
            Some(Input::Key(k)) => {
                set("release_mouse", &tlg_config::bindings::key_name(k));
                "done".into()
            }
            Some(i) => cant(i),
            None => "cancel".into(),
        };
    };
    let note = match input {
        Some(i) => {
            let other = b.bound_to(i).into_iter().find(|c| *c != info.control).and_then(tlg_config::bindings::control_info);
            b.unbind_elsewhere(i, info.control);
            b.set_slot(info.control, 0, Some(i));
            crate::info!("pc settings: {} = {}", info.name, tlg_config::bindings::input_name(i));
            other.map_or("done".to_string(), |o| tr(&format!("{} is now {}. {} has it no longer.", tr(info.label), tr(&input_label(i)), tr(o.label))))
        }
        None => {
            while !b.inputs(info.control).is_empty() {
                b.set_slot(info.control, 0, None);
            }
            crate::info!("pc settings: {} cleared", info.name);
            "cleared".to_string()
        }
    };
    apply_bindings(b);
    note
}

/// New bindings: in force at once, written to input.txt, the prompts' key
/// pictures drawn again.
fn apply_bindings(b: tlg_config::bindings::Bindings) {
    if let Some(p) = crate::config::try_paths()
        && let Err(e) = b.save(&p.input_file())
    {
        crate::warn!("pc settings: writing {}: {e}", p.input_file().display());
    }
    crate::config::know_layout(b.layout());
    crate::input::set_bindings(b);
    crate::pc_prompts::bindings_changed();
}

/// Sets a setting from the pages: checks the value, keeps it, writes it to
/// its file and applies it. Returns "ok", "start" (takes effect at the next
/// start), "failed" (it stays as it was), "dlss" (NVIDIA's file for it is to be
/// fetched first: the page asks), "dlss_failed" (it couldn't start: the page asks
/// whether the next start is to try it again) or an error text.
pub fn set(key: &str, value: &str) -> String {
    let Some(d) = def(key) else { return format!("unknown setting {key}") };
    // (The sliders' whole numbers, which the file has as shares.)
    let value = match d.kind {
        Kind::Share(..) if value.parse::<i32>().is_ok() => table::share(value.parse().unwrap_or(100)),
        _ => value.to_string(),
    };
    let value = match table::normalize(d, &value) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let old = get(key);
    if old == value {
        return "ok".into();
    }
    if key == "upscaler" && value == "dlss" {
        let here = crate::pc_here::here();
        if here.dlss_file {
            return "dlss".into();
        }
        // (The device was made without what it needs. Where it was made with that, it is tried again at once.)
        if here.dlss_failed && !crate::native::opening::ready_for_dlss() {
            return "dlss_failed".into();
        }
    }
    if key == "save_folder"
        && let Err(e) = crate::hle::libs::savedata::move_saves(&old, &value)
    {
        crate::warn!("pc settings: save folder: {e}");
        return "failed".into();
    }
    if key == "display_mode"
        && let Err(e) = crate::window::request_mode(Some(crate::config::DisplayMode::of(&value)))
    {
        crate::warn!("pc settings: display mode: {e}");
        return "failed".into();
    }
    crate::info!("pc settings: {key} = {value} (was {old})");
    crate::config::persist(key, &value);
    if key == table::PRESET {
        table::PRESETS.iter().filter(|p| p.0 == value).flat_map(|p| p.1).for_each(|(k, v)| apply(k, v));
        // (Among what it sets is what waits for the next start.)
        return if get("shadows") != started().get("shadows") { "start".into() } else { "ok".into() };
    }
    apply(key, &value);
    let later = key == "upscaler" && value == "dlss" && !crate::native::opening::ready_for_dlss();
    if later || waits(d, &crate::config::values()) { "start".into() } else { "ok".into() }
}
/// DLSS from now on, whatever was in its way before. "ok", or "start" where only the next start can try it.
pub fn dlss() -> String {
    crate::native::opening::dlss_again();
    if get("upscaler") == "dlss" {
        // (It was chosen all the time, and FSR works in its place.)
        crate::native::upscaling::choose("dlss");
        return if crate::native::opening::ready_for_dlss() { "ok".into() } else { "start".into() };
    }
    set("upscaler", "dlss")
}

/// Applies a changed setting, where that isn't done as it is set.
fn apply(key: &str, value: &str) {
    match key {
        "frame_cap" => {
            // (The tune's values: 1 the game's 30, 2 the display's rate, 0 none, else so many.)
            let n = match value {
                "off" => "0",
                "display" => "2",
                v if v.parse::<u16>().is_ok() => v,
                _ => "1",
            };
            let _ = crate::tune::set("frame_cap", n);
            crate::title_patches::set_frame_steps(value != "game");
        }
        "frames_between" => drop(crate::native::between::switch(value)),
        "vsync" => crate::native::screen::set_vsync(value),
        "low_latency" => crate::native::latency::choose(value),
        "hdr" => crate::native::screen::set_hdr(value),
        "performance" => crate::perf::choose(value),
        "mute_in_background" => crate::window::MUTES.store((value == "on") as u8, Ordering::Relaxed),
        "pause_in_background" => crate::window::PAUSES.store((value == "on") as u8, Ordering::Relaxed),
        "vibration" => crate::controllers::set_strength(value),
        "volume" => crate::audio::set_master_volume(value.parse().unwrap_or(100)),
        "speakers" | "audio_device" => crate::audio::reopen(),
        "button_prompts" => crate::pc_prompts::changed(),
        "menu_size" => crate::sizes::set_ui_scale(value.parse().unwrap_or(100)),
        "field_of_view" | "camera_distance" => crate::native::lens::set(),
        "detail_distance" => crate::native::detail::set(),
        "hud_scale" | "hud_width" | "hud_margin" => crate::sizes::set_hud(),
        "upscaler" => crate::native::upscaling::choose(value),
        "ray_traced_shadows" | "ray_traced_ao" => crate::native::rays::choose(),
        tlg_config::bindings::LAYOUT => {
            let mut b = crate::input::bindings().clone();
            b.lay_out(value);
            crate::input::set_bindings(b);
            crate::pc_prompts::bindings_changed();
        }
        // (The mouse's.)
        k if def(k).is_some_and(|d| d.input) => {
            let mut b = crate::input::bindings().clone();
            b.mouse(&crate::config::values());
            crate::input::set_bindings(b);
        }
        _ => {}
    }
    if engine_keys().contains(&key) || EXTRAS.iter().any(|&(k, _)| k == key) {
        ENGINE_GEN.fetch_add(1, Ordering::Relaxed);
    }
}

/// Runs a page action. Returns what the page shows next: "ok", "reload"
/// (the page's values changed) or a message.
pub fn act(key: &str) -> String {
    match key {
        // (As the window's close: the main loop shuts down, a save being
        // written finishing first. GitHub issue #23.)
        "quit_game" => {
            crate::info!("pc settings: Quit Game");
            crate::window::CLOSED.store(true, std::sync::atomic::Ordering::SeqCst);
            "ok".into()
        }
        "choose_folder" => match crate::window::pick_folder(&tr("Choose Folder")) {
            Some(dir) => match set("save_folder", &dir.display().to_string()).as_str() {
                "ok" => "reload".into(),
                _ => tr("That can't be changed right now."),
            },
            None => "ok".into(),
        },
        "trophy_key" => crate::achievements::paste_key(),
        "fetch_dlss" => {
            crate::fetch::begin();
            "ok".into()
        }
        "retry_dlss" => {
            crate::info!("DLSS: it is tried again at the next start");
            dlss()
        }
        "open_folder" => {
            let dir = crate::hle::libs::savedata::save_root();
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::process::Command::new("explorer.exe").arg(&dir).spawn();
            "ok".into()
        }
        _ => format!("unknown action {key}"),
    }
}

/// Puts a page's settings back to what they are at first on this PC.
pub fn reset_page(id: &str) {
    if id == "bindings" {
        return ["keys", "buttons"].into_iter().for_each(reset_page);
    }
    if id == "keys" || id == "buttons" {
        let first = tlg_config::bindings::Bindings::first();
        let mut b = crate::input::bindings().clone();
        if id == "keys" { b.map = first.map } else { b.pads = first.pads }
        apply_bindings(b);
        if id == "keys" {
            set("release_mouse", def("release_mouse").expect("in the table").default);
        }
        return;
    }
    let here = crate::pc_here::here();
    for d in page_of(id).into_iter().flat_map(settings_on).filter(|d| !KEPT.contains(&d.key) && d.key != table::PRESET) {
        let _ = set(d.key, here.at_first(d));
    }
}

fn engine_keys() -> &'static [&'static str] {
    &["sharpening", "shadows", "texture_filtering", "ambient_occlusion", "ray_traced_ao", "reflections", "volumetric_fog", "light_shafts", "motion_blur", "depth_of_field", "bloom", "chromatic_aberration", "vignette"]
}

pub fn engine_gen() -> u32 {
    ENGINE_GEN.load(Ordering::Relaxed)
}

/// The engine overrides in force, for the script: per override its object,
/// field, mode (`set`: this value; `mul`: the game's value times this;
/// `flag`: the named flag of a flags field on or off, as `name=on`) and
/// value.
pub fn engine_overrides() -> Vec<String> {
    let v = |k: &str| get(k);
    let mut out: Vec<[String; 4]> = Vec::new();
    let mut ov = |obj: &str, field: &str, mode: &str, val: String| out.push([obj.into(), field.into(), mode.into(), val]);
    const PP: &str = "_default_env_pp";
    const RC: &str = "_rcfg";
    if let Ok(p) = v("sharpening").parse::<i32>() {
        if p != 100 {
            ov(PP, "sharpenScale", "mul", format!("{}", p as f32 / 100.0));
        }
    }
    // (The shadow map's size as decided at start with the graphics heap:
    // title_patches::SHADOW_MAP. Resized in play, the game found no block
    // that large and crashed - GitHub issue #12.)
    match crate::title_patches::SHADOW_MAP.load(Ordering::Relaxed) {
        0 | 2048 => {}
        n => ov(RC, "shadowMapSize", "set", n.to_string()),
    }
    let aniso = match v("texture_filtering").as_str() {
        "2x" => Some("2"),
        "8x" => Some("8"),
        "16x" => Some("16"),
        _ => None,
    };
    if let Some(a) = aniso {
        ov(RC, "normalMaxAniso", "set", a.into());
        ov(RC, "materialMaxAniso", "set", a.into());
    }
    // (What rays find goes into the game's own step: with those on it is never off.)
    let occlusion = match v("ambient_occlusion").as_str() {
        "off" if v("ray_traced_ao") != "off" && crate::native::rays::can() => "half".into(),
        o => o.to_string(),
    };
    match occlusion.as_str() {
        "off" => ov(PP, "features", "flag", "SSAO=off".into()),
        "full" => ov(PP, "ssaoResType", "set", "Full".into()),
        _ => {}
    }
    for (key, flag) in [("reflections", "SSR"), ("volumetric_fog", "FogVolume"), ("light_shafts", "LightVolume"), ("motion_blur", "CameraBlur"), ("bloom", "Bloom")] {
        if v(key) == "off" {
            ov(PP, "features", "flag", format!("{flag}=off"));
        }
    }
    if v("depth_of_field") == "off" {
        ov(PP, "cameraMaxDOFScale", "set", "0".into());
    }
    if v("chromatic_aberration") == "off" {
        ov(PP, "lightVolumeChromaticAberration", "set", "0 0 0 0".into());
        ov(PP, "chromaticAberrationAmount", "set", "0".into());
    }
    if v("vignette") == "off" {
        ov(PP, "vignetteParams", "set", "0 0 0 0".into());
    }
    let mut flat = vec![out.len().to_string()];
    for o in out {
        flat.extend(o);
    }
    flat
}

/// At start: the settings applied outside the game's objects.
pub fn init() {
    let _ = started();
    crate::pc_menu::know_language();
    crate::sizes::set_ui_scale(get("menu_size").parse().unwrap_or(100));
    crate::sizes::set_hud();
    crate::native::detail::set();
    crate::native::rays::choose();
    crate::pc_here::look();
}

/// How many backups of a save are kept.
pub fn backups() -> usize {
    get("save_backups").parse().unwrap_or(20)
}
