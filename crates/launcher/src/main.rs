//! The port's launcher: the game's folders and what may be wrong with them, every PC setting, keys and buttons, saves and their backups, updates, a link, and help when the game ended other than it should. A
//! plain window drawn by the processor, so that it opens where the game itself can't; mouse, keyboard or controller each do for all of it. (After another port, `crates/launcher`.)
//!
//!   tlg-launcher                  the window
//!   tlg-launcher --updated        the same, after an update (the launcher before waits for its window)
//!   tlg-launcher --play           the same, as if Play had been pressed (the game's program opens it so when it was started by itself and isn't prepared yet)
//!   tlg-launcher --fetch-dlss     without a window: fetches NVIDIA's file for DLSS, for the game's own page (how far it is in percent, a line each, then `ready`, or what is wrong)
//!   tlg-launcher --script FILE    for tests, without a window: see `script`
//!
//! For tests besides: `TLG_LAUNCHER_ROOT=<folder>` (the package's folder, instead of the program's own), `TLG_LAUNCHER_QUIET=1` (the window is made and never shown, nobody's controllers are read),
//! `TLG_LAUNCHER_ENDS=<seconds>` (it closes by itself), `TLG_SHOW_LATER=1` (settings the game can't do yet are shown). With any of the first two, or a script, whoever uses the PC is left alone: their
//! installed profile, desktop and menu are a folder of the test's (`TLG_LAUNCHER_PROFILE=<folder>`, else `nobody` in the package's folder).

#![cfg_attr(windows, windows_subsystem = "windows")]

mod app;
mod dlss;
mod icon;
mod remove;
mod shortcuts;
mod ui;
mod update;
mod words;
mod work;

use app::{Act, App, Got};
use letters::paper::Paper;
use sdl::pads::{Kind, Pads, State, button};
use sdl::window::{Event, Options, Window, keys};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tlg_config::NAME;
use tlg_config::bindings::{Input as Bound, PAD_NAMES, parse_input};
use tlg_config::paths::{LAUNCHER, Paths, program};
use tlg_config::screens::{Screen, tell_apart};
use ui::{Input, Key, Stay, Ui};
use words::Words;
use work::{Told, Work};

/// The window's size, in ninety-sixths of an inch.
const SIZE: (f32, f32) = (780.0, 600.0);

fn main() {
    tlg_config::bindings::know_keyboard();
    let own = std::env::current_exe().unwrap_or_default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    // (A test's package lies where the test says.)
    let own = std::env::var_os("TLG_LAUNCHER_ROOT").map_or(own, |r| program(&PathBuf::from(r), LAUNCHER));
    if args.first() == Some(&"--script") || ["TLG_LAUNCHER_ROOT", "TLG_LAUNCHER_QUIET"].iter().any(|n| std::env::var_os(n).is_some()) {
        let to = std::env::var_os("TLG_LAUNCHER_PROFILE").map_or_else(|| own.with_file_name("nobody"), PathBuf::from);
        for (n, d) in [("APPDATA", "Roaming"), ("LOCALAPPDATA", "Local"), ("HOME", "home"), ("XDG_DATA_HOME", "home/data"), ("XDG_CACHE_HOME", "home/cache"), ("TLG_SHORTCUTS", "shortcuts")] {
            // SAFETY: the program has this one thread so far.
            unsafe { std::env::set_var(n, to.join(d)) };
        }
    }
    match args[..] {
        ["--script", file] => return script(own, Path::new(file)),
        ["--fetch-dlss"] => return fetch_dlss(&Paths::for_exe(&own)),
        _ => {}
    }
    if let Err(e) = window(&own, args == ["--updated"], args == ["--play"]) {
        tell(&own, &format!("The launcher can't open its window. {e}"));
        std::process::exit(1);
    }
}

/// For the game, which reaches no network itself.
fn fetch_dlss(p: &Paths) {
    use std::io::Write;
    let tell = |t: &str| {
        let mut o = std::io::stdout();
        let _ = writeln!(o, "{t}").and_then(|()| o.flush());
    };
    let last = std::cell::Cell::new(u32::MAX);
    let r = dlss::fetch(&p.upscalers(), |f| {
        let n = (f * 100.0) as u32;
        if last.replace(n) != n {
            tell(&n.to_string());
        }
    });
    match r {
        Ok(()) => {
            dlss::noted(p);
            tell("ready");
        }
        Err(e) => tell(&e),
    }
}

/// Says something without a window of ours: in a box of the system's, else in a file beside the program.
fn tell(own: &Path, text: &str) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_OK, MessageBoxW};
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        // (Never where somebody is testing: nobody would close it.)
        if std::env::var_os("TLG_LAUNCHER_QUIET").is_none() {
            // SAFETY: two texts ending in 0, no window.
            unsafe { MessageBoxW(std::ptr::null_mut(), wide(text).as_ptr(), wide(NAME).as_ptr(), MB_OK | MB_ICONERROR) };
            return;
        }
    }
    if !sdl::get().is_some_and(|s| s.say(NAME, text, true)) {
        let _ = std::fs::write(own.with_file_name("launcher-error.txt"), text);
    }
}

/// The screens as SDL knows them, for systems on which `tlg_config::screens` doesn't.
fn screens(s: &sdl::Sdl) -> Vec<Screen> {
    let known = tlg_config::screens::list();
    if !known.is_empty() {
        return known;
    }
    let whole = |r: f32| r.round() as u32;
    let mut l: Vec<Screen> = s
        .displays()
        .into_iter()
        .map(|d| {
            let mut modes: Vec<(u32, u32, u32)> = d.modes.iter().map(|m| (m.size.0, m.size.1, whole(m.rate))).collect();
            modes.dedup();
            Screen { key: String::new(), name: d.name, primary: d.primary, size: d.desktop.size, hz: whole(d.desktop.rate), work: d.size, modes, hdr: None }
        })
        .collect();
    l.sort_by_key(|s| !s.primary);
    tell_apart(&mut l);
    l.iter_mut().for_each(|s| s.key = s.name.clone());
    l
}

/// The window's frame is as light as what is in it, whatever the system's own colours are.
fn light_frame(w: &Window) {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Graphics::Dwm::{DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute};
        let dark = 0i32;
        // SAFETY: the program's own window; a number as large as it is said to be.
        unsafe { DwmSetWindowAttribute(w.raw() as _, DWMWA_USE_IMMERSIVE_DARK_MODE as u32, &dark as *const i32 as *const _, 4) };
    }
    #[cfg(not(windows))]
    let _ = w;
}

/// The key at a place of the keyboard, as the port's settings and Windows' programs call it: by the player's own layout where that decides, as the game reads it.
fn key_at(place: u16) -> Option<u8> {
    // (By where SDL says it sits, and the number of a US keyboard's key there.)
    #[rustfmt::skip]
    const PLACES: &[(u16, u8)] = &[
        (4, b'A'), (5, b'B'), (6, b'C'), (7, b'D'), (8, b'E'), (9, b'F'), (10, b'G'), (11, b'H'), (12, b'I'), (13, b'J'), (14, b'K'), (15, b'L'), (16, b'M'), (17, b'N'), (18, b'O'), (19, b'P'), (20, b'Q'),
        (21, b'R'), (22, b'S'), (23, b'T'), (24, b'U'), (25, b'V'), (26, b'W'), (27, b'X'), (28, b'Y'), (29, b'Z'), (30, b'1'), (31, b'2'), (32, b'3'), (33, b'4'), (34, b'5'), (35, b'6'), (36, b'7'), (37, b'8'),
        (38, b'9'), (39, b'0'), (40, 0x0D), (41, 0x1B), (42, 0x08), (43, 0x09), (44, 0x20), (45, 0xBD), (46, 0xBB), (47, 0xDB), (48, 0xDD), (49, 0xDC), (50, 0xDC), (51, 0xBA), (52, 0xDE), (53, 0xC0),
        (54, 0xBC), (55, 0xBE), (56, 0xBF), (57, 0x14), (58, 0x70), (59, 0x71), (60, 0x72), (61, 0x73), (62, 0x74), (63, 0x75), (64, 0x76), (65, 0x77), (66, 0x78), (67, 0x79), (68, 0x7A), (69, 0x7B),
        (70, 0x2C), (71, 0x91), (72, 0x13), (73, 0x2D), (74, 0x24), (75, 0x21), (76, 0x2E), (77, 0x23), (78, 0x22), (79, 0x27), (80, 0x25), (81, 0x28), (82, 0x26), (83, 0x90), (84, 0x6F), (85, 0x6A),
        (86, 0x6D), (87, 0x6B), (88, 0x0D), (89, 0x61), (90, 0x62), (91, 0x63), (92, 0x64), (93, 0x65), (94, 0x66), (95, 0x67), (96, 0x68), (97, 0x69), (98, 0x60), (99, 0x6E), (100, 0xE2), (101, 0x5D),
        (104, 0x7C), (105, 0x7D), (106, 0x7E), (107, 0x7F), (108, 0x80), (109, 0x81), (110, 0x82), (111, 0x83), (112, 0x84), (113, 0x85), (114, 0x86), (115, 0x87), (135, 0xC1), (137, 0xC2),
        (224, 0xA2), (225, 0xA0), (226, 0xA4), (227, 0x5B), (228, 0xA3), (229, 0xA1), (230, 0xA5), (231, 0x5C),
    ];
    #[cfg(windows)]
    {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{MAPVK_VSC_TO_VK_EX, MapVirtualKeyW};
        // (The keys that write: another one on another layout. Their numbers in a PC keyboard's own code, from SDL's 4 on.)
        #[rustfmt::skip]
        const CODES: [u8; 36] = [0x1E, 0x30, 0x2E, 0x20, 0x12, 0x21, 0x22, 0x23, 0x17, 0x24, 0x25, 0x26, 0x32, 0x31, 0x18, 0x19, 0x10, 0x13, 0x1F, 0x14, 0x16, 0x2F, 0x11, 0x2D, 0x15, 0x2C, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        const SIGNS: [(u16, u8); 15] = [(45, 0x0C), (46, 0x0D), (47, 0x1A), (48, 0x1B), (49, 0x2B), (50, 0x2B), (51, 0x27), (52, 0x28), (53, 0x29), (54, 0x33), (55, 0x34), (56, 0x35), (100, 0x56), (135, 0x73), (137, 0x7D)];
        let code = CODES.get((place as usize).wrapping_sub(4)).copied().or_else(|| SIGNS.iter().find(|s| s.0 == place).map(|s| s.1));
        if let Some(c) = code {
            // SAFETY: a plain question.
            let vk = unsafe { MapVirtualKeyW(c as u32, MAPVK_VSC_TO_VK_EX) };
            if (1..256).contains(&vk) {
                return Some(vk as u8);
            }
        }
    }
    PLACES.iter().find(|p| p.0 == place).map(|p| p.1)
}

/// Waits for a controller's button that a control is to have.
#[derive(Default)]
struct Catch {
    /// What the controller held when it began.
    held: Option<(u32, [bool; 2])>,
}
impl Catch {
    fn pad(&mut self, s: &State) -> Option<u8> {
        let now = (s.buttons, s.triggers.map(|t| t > 16000));
        let Some(held) = self.held else {
            self.held = Some(now);
            return None;
        };
        // (In the order of `PAD_NAMES`.)
        const BITS: [u32; 20] = [button::A, button::B, button::X, button::Y, button::LB, button::RB, button::LS, button::RS, button::START, button::BACK, button::UP, button::DOWN, button::LEFT, button::RIGHT, button::TOUCHPAD, button::MISC, button::PADDLE1, button::PADDLE2, button::PADDLE3, button::PADDLE4];
        let new = now.0 & !held.0;
        let hit = BITS.iter().position(|b| new & b != 0).or_else(|| (0..2).find(|&i| now.1[i] && !held.1[i]).map(|i| 20 + i));
        self.held = Some((held.0 & now.0, [held.1[0] && now.1[0], held.1[1] && now.1[1]]));
        hit.map(|i| i as u8)
    }
}

fn window(own: &Path, updated: bool, plays: bool) -> Result<(), String> {
    let paths = Paths::for_exe(own);
    let quiet = std::env::var_os("TLG_LAUNCHER_QUIET").is_some();
    // (Beside the program, as in a download; in a build where `tools/sdl/build.sh` puts it.)
    let exe = std::env::current_exe().unwrap_or_default();
    let beside = exe.parent().map(Path::to_path_buf).unwrap_or_default();
    let mut folders = vec![paths.exe_dir.clone(), beside.clone()];
    folders.extend(beside.ancestors().flat_map(|d| [d.join("sdl3").join("out"), d.join("local").join("native").join("sdl3").join("out")]));
    if cfg!(any(windows, target_os = "macos")) && !folders.iter().any(|d| d.join(sdl::LIBRARY).is_file()) {
        return Err(format!("{} is missing. Unzip the whole download again.", sdl::LIBRARY));
    }
    let s = sdl::load(&folders)?;
    let recovered = !updated && update::recover(&paths.exe_dir);
    let pc = s.languages().into_iter().next();
    s.hint("SDL_VIDEO_ALLOW_SCREENSAVER", "1");
    let w = Window::open(s, &Options { title: &format!("{NAME} {}", tlg_config::VERSION), size: (SIZE.0 as u32, SIZE.1 as u32), quiet, on_top: false, plain: true }, |_, _| {})?;
    let mut k = w.scale();
    // (Never larger than the screen.)
    let most = s.displays().iter().find(|d| d.id == w.display()).map_or((1920, 1080), |d| d.size);
    k = k.min(most.0 as f32 * 0.95 / SIZE.0).min(most.1 as f32 * 0.88 / SIZE.1).max(0.7);
    w.resize((SIZE.0 * k) as u32, (SIZE.1 * k) as u32);
    w.at_least((SIZE.0 * k) as u32, (SIZE.1 * k) as u32);
    // (Windows takes the sizes it needs from the program itself; elsewhere a window has the picture it is given.)
    #[cfg(not(windows))]
    if let Some((px, a, b)) = icon::picture() {
        w.icon(&px, a, b);
    }
    light_frame(&w);
    let waker = w.waker();
    let mut app = App::new(paths, own.to_path_buf(), None, pc, Work::new(Arc::new(move || waker.wake())));
    app.screens(screens(s));
    if recovered {
        app.recovered();
    }
    if plays {
        app.play_soon();
    }
    let mut pads = if quiet { None } else { Pads::start(s, true, None).ok() };
    // (Of the language its texts are in, which the player may change on the first page.)
    let mut spoken = app.language();
    let mut fonts = words::best(spoken);
    let mut paper = Paper::new(1, 1);
    let mut stay = Stay::default();
    let (mut pointer, mut held, mut shown, mut hidden, mut writing) = (None, false, false, false, false);
    // Since when the window is to go: once the game's is in front. (Gone before that, another program's would be, and the game's comes up behind it, with a mouse nobody hears.)
    let mut leaves = None::<Instant>;
    let (mut catch, mut shift, mut ctrl) = (None::<Catch>, false, false);
    let mut before = State::default();
    // When a direction held on a controller goes on.
    let mut goes = Instant::now();
    let mut dirty = true;
    // (A test's window closes by itself.)
    let ends = std::env::var("TLG_LAUNCHER_ENDS").ok().and_then(|v| v.parse().ok()).map(|s| Instant::now() + Duration::from_secs_f32(s));
    loop {
        if ends.is_some_and(|e| Instant::now() > e) {
            return Ok(());
        }
        let mut inputs = Vec::new();
        let mut next = w.next(if dirty { 0 } else if hidden { 500 } else if pads.as_ref().is_some_and(|p| p.each().next().is_some()) { 16 } else { 250 });
        while let Some(e) = next {
            dirty = true;
            let mut i = Input::default();
            // (What a control waits for: the first key, mouse button or turn of the wheel. Escape leaves it as it was.)
            let waited = catch.is_some() && app.catching() == Some(false);
            match e {
                Event::Close => {
                    if app.closing() {
                        return Ok(());
                    }
                }
                Event::Key { key, down: true, again: false } if catch.is_some() => {
                    let vk = key_at(key).filter(|_| waited && key != keys::ESCAPE);
                    if vk.is_some() || key == keys::ESCAPE {
                        app.caught(vk.map(|k| Got::Input(Bound::Key(k))));
                        catch = None;
                    }
                }
                Event::Key { key, down, .. } if matches!(key, 224 | 225 | 228 | 229) => *(if matches!(key, 225 | 229) { &mut shift } else { &mut ctrl }) = down,
                Event::Key { .. } if catch.is_some() => {}
                Event::Key { key, down: true, .. } => {
                    i.key = match key {
                        keys::ENTER | keys::ENTER2 => Some(Key::Ok),
                        keys::SPACE if !stay.writing() => Some(Key::Ok),
                        keys::ESCAPE => Some(Key::Back),
                        keys::BACKSPACE => Some(Key::Erase),
                        keys::UP => Some(Key::Up),
                        keys::DOWN => Some(Key::Down),
                        keys::LEFT => Some(Key::Left),
                        keys::RIGHT => Some(Key::Right),
                        keys::TAB if ctrl => Some(if shift { Key::PreviousTab } else { Key::NextTab }),
                        keys::TAB => Some(if shift { Key::Previous } else { Key::Next }),
                        75 => Some(Key::PreviousTab),
                        78 => Some(Key::NextTab),
                        // (Ctrl and V.)
                        25 if ctrl && stay.writing() => {
                            i.text = s.clipboard();
                            None
                        }
                        _ => None,
                    }
                }
                Event::Text(t) => i.text = t,
                Event::Pointer { x, y } => (pointer, i.moved) = (Some((x / k, y / k)), true),
                Event::Button { button, down: true, .. } if catch.is_some() => {
                    if waited {
                        // (SDL counts the middle one second and the right one third.)
                        app.caught(Some(Got::Input(Bound::Mouse(match button { 1 => 0, 2 => 2, 3 => 1, b => b.clamp(4, 5) - 1 }))));
                        catch = None;
                    }
                }
                Event::Button { button: 1, down, x, y } => {
                    (pointer, held, i.click) = (Some((x / k, y / k)), down, down);
                }
                Event::Wheel { y, .. } if catch.is_some() => {
                    if waited && y != 0 {
                        app.caught(Some(Got::Input(if y > 0 { Bound::WheelUp } else { Bound::WheelDown })));
                        catch = None;
                    }
                }
                Event::Wheel { y, .. } => i.wheel = y as f32,
                Event::Displays => app.screens(screens(s)),
                // (The game may have changed its settings meanwhile.)
                Event::Focus(true) => {
                    app.read_again();
                    light_frame(&w);
                }
                Event::Focus(false) => {
                    (shift, ctrl) = (false, false);
                    if leaves.take().is_some() {
                        hidden = true;
                        w.hide();
                    }
                }
                _ => {}
            }
            inputs.push(i);
            next = w.next(0);
        }
        if let Some(p) = pads.as_mut().filter(|_| !hidden) {
            p.poll();
            let sony = p.last().or(p.each().next().map(|c| c.0)).is_some_and(|i| i.kind == Kind::PlayStation);
            dirty |= std::mem::replace(&mut app.sony, sony) != sony;
            let mut now = State::default();
            for (_, st) in p.each() {
                now.buttons |= st.buttons;
                for (a, b) in now.sticks.iter_mut().zip(st.sticks) {
                    if b.unsigned_abs() > a.unsigned_abs() { *a = b }
                }
                for (a, b) in now.triggers.iter_mut().zip(st.triggers) {
                    *a = (*a).max(b);
                }
            }
            if let Some(c) = catch.as_mut() {
                if app.catching() == Some(true) && let Some(n) = c.pad(&now) {
                    app.caught(Some(Got::Pad(n)));
                    catch = None;
                    dirty = true;
                }
            } else {
                inputs.extend(steered(&mut now, &before, &mut goes));
                dirty |= !inputs.is_empty();
            }
            before = now;
        }
        while let Some(t) = app.work.next() {
            app.told(t);
            dirty = true;
        }
        dirty |= app.busy();
        if leaves.is_some_and(|l| l.elapsed() > Duration::from_secs(10)) {
            (leaves, hidden) = (None, true);
            w.hide();
        }
        if !dirty && !hidden {
            continue;
        }
        // (Each input has a picture of its own: what one of them opens, the next one is for.)
        if inputs.is_empty() {
            inputs.push(Input::default());
        }
        if app.language() != spoken {
            spoken = app.language();
            fonts = words::best(spoken);
        }
        if !hidden {
            let (pw, ph) = w.pixels();
            for mut i in inputs {
                (i.pointer, i.held) = (pointer, held);
                dirty = picture(&mut app, &mut paper, &*fonts, (pw, ph), k, i, &mut stay);
            }
            if pw > 0 && ph > 0 {
                w.picture(&paper.pixels, pw, ph);
            }
            if app.catching().is_some() && catch.is_none() {
                catch = Some(Catch::default());
            }
            if stay.writing() != writing {
                writing = !writing;
                w.text(writing.then_some((0, 0, 10, 10)));
            }
        }
        if !std::mem::replace(&mut shown, true) {
            if !quiet {
                w.show();
            }
            light_frame(&w);
            // (Shown it wants its picture once more.)
            dirty = true;
            if updated {
                app.updated();
            }
        }
        for a in std::mem::take(&mut app.acts) {
            match a {
                Act::Close => return Ok(()),
                // (A test's window is never in front.)
                Act::Hide if quiet => {
                    hidden = true;
                    w.hide();
                }
                Act::Hide => leaves = Some(Instant::now()),
                Act::Show if leaves.take().is_some() && !hidden => {}
                Act::Show if hidden => {
                    (hidden, dirty) = (false, true);
                    if !quiet {
                        w.raise();
                    }
                }
                Act::Show => {}
                Act::Open(to) => {
                    s.open_url(&to);
                }
                Act::Pick(what, from) => {
                    let tell = app.work.tell.clone();
                    w.pick_folder(from.as_deref(), move |p| tell.tell(Told::Picked(what, p)));
                }
            }
        }
    }
}

/// What a controller does in the launcher: directions (its sticks are some too, and one held goes on), choose, back, pages.
fn steered(now: &mut State, before: &State, goes: &mut Instant) -> Vec<Input> {
    let far = 18000;
    for (n, less, more) in [(0, button::LEFT, button::RIGHT), (1, button::UP, button::DOWN)] {
        if now.sticks[n] > far { now.buttons |= more }
        if now.sticks[n] < -far { now.buttons |= less }
    }
    let new = now.buttons & !before.buttons;
    let ways = [(button::UP, Key::Up), (button::DOWN, Key::Down), (button::LEFT, Key::Left), (button::RIGHT, Key::Right)];
    let goes_on = now.buttons & ways.iter().fold(0, |m, w| m | w.0) != 0 && Instant::now() >= *goes;
    if new != 0 {
        *goes = Instant::now() + Duration::from_millis(400);
    } else if goes_on {
        *goes = Instant::now() + Duration::from_millis(90);
    }
    let pressed = |b: u32| new & b != 0 || goes_on && ways.iter().any(|w| w.0 == b) && now.buttons & b != 0;
    ways.into_iter().chain([(button::A, Key::Ok), (button::START, Key::Ok), (button::B, Key::Back), (button::LB, Key::PreviousTab), (button::RB, Key::NextTab)]).filter(|(b, _)| pressed(*b)).map(|(_, key)| Input { key: Some(key), ..Input::default() }).collect()
}

/// One picture of the window, after one input. Whether another has to follow.
fn picture(app: &mut App, paper: &mut Paper, fonts: &dyn Words, (w, h): (u32, u32), k: f32, i: Input, stay: &mut Stay) -> bool {
    if (paper.width, paper.height) != (w.max(1), h.max(1)) {
        *paper = Paper::new(w.max(1), h.max(1));
    }
    let again = app.draw(Ui::new(paper, fonts, k, i, stay));
    let turned = std::mem::take(&mut app.turned);
    if turned {
        stay.turn();
    }
    again || turned
}

/// The same without a window, by a file's lines, for tests: `size W H SCALE`, `language CODE`, `pc LANGUAGE COUNTRY`, `at X Y`, `click X Y`, `wheel N`, `key NAME`, `text ...`, `page NAME`, `catch INPUT`
/// (given to the control that waits; `none`: Escape), `choose KEY VALUE` (from its list), `picked game|update|saves|import PATH`, `wait MS [NAME...]` (what comes until then, or until one of these came), `ended CODE`, `value KEY`, `said`, `hint` (what stands above the buttons in the picture as it is),
/// `wrong`, `saves` (how many backups, and what the save is), `shot FILE`. What it finds goes to `FILE.out`. Only on a folder of the test's own: never on the settings and saves of whoever uses the PC.
fn script(own: PathBuf, file: &Path) {
    let text = files::read(file).ok().flatten().unwrap_or_default();
    let mut to = file.as_os_str().to_os_string();
    to.push(".out");
    // (Whoever uses the PC has their installed profile elsewhere by now: `main`. A project's own is another matter.)
    let paths = Paths::for_exe(&own);
    if paths.layout == tlg_config::paths::Layout::Dev {
        let _ = std::fs::write(to, "a test needs a folder of its own: TLG_LAUNCHER_ROOT or TLG_HOME\n");
        std::process::exit(2);
    }
    let words = |name: &str| text.lines().find_map(|l| l.strip_prefix(name)).map(str::trim);
    let language = words("language ").map(|l| &*l.to_string().leak()).filter(|l| words::writes(l));
    let pc = words("pc ").and_then(|l| l.split_once(' ')).map(|(l, c)| (l.to_string(), c.to_string()));
    let recovered = update::recover(&paths.exe_dir);
    let mut app = App::new(paths, own, language, pc, Work::new(Arc::new(|| {})));
    // (Screens nobody has, so that the pictures are the same on every PC.)
    let screen = |key: &str, name: &str, primary, size: (u32, u32), hz| Screen { key: key.into(), name: name.into(), primary, size, hz, work: (size.0, size.1 - 48), modes: [(size, hz), (size, 60), ((1920, 1080), 60)].map(|(z, r)| (z.0, z.1, r)).into(), hdr: Some(true) };
    app.screens(vec![screen(r"\\.\DISPLAY1", "A Screen", true, (2560, 1440), 165), screen(r"\\.\DISPLAY2", "Another", false, (3440, 1440), 100)]);
    if recovered {
        app.recovered();
    }
    let fonts = words::best(app.language());
    let (mut paper, mut stay) = (Paper::new(1, 1), Stay::default());
    let (mut size, mut k, mut pointer) = ((SIZE.0 as u32, SIZE.1 as u32), 1.0f32, None);
    let mut out = String::new();
    for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let (what, rest) = l.split_once(' ').unwrap_or((l, ""));
        let n: Vec<f32> = rest.split_whitespace().filter_map(|v| v.parse().ok()).collect();
        let mut i = Input::default();
        match what {
            "language" | "pc" => continue,
            "size" if n.len() == 3 => (size, k) = (((n[0] * n[2]) as u32, (n[1] * n[2]) as u32), n[2]),
            "at" | "click" if n.len() == 2 => (pointer, i.moved, i.click) = (Some((n[0], n[1])), true, what == "click"),
            "wheel" => i.wheel = n.first().copied().unwrap_or(1.0),
            "key" => {
                i.key = Some(match rest { "up" => Key::Up, "down" => Key::Down, "left" => Key::Left, "right" => Key::Right, "ok" => Key::Ok, "back" => Key::Back, "next" => Key::Next, "previous" => Key::Previous, "tab" => Key::NextTab, _ => Key::Erase });
            }
            "text" => i.text = rest.to_string(),
            "page" => app.turn_to(rest),
            "catch" => app.caught(match app.catching() {
                Some(true) => PAD_NAMES.iter().position(|p| *p == rest).map(|p| Got::Pad(p as u8)),
                _ => parse_input(rest).map(Got::Input),
            }),
            "picked" => {
                let (w, p) = rest.split_once(' ').unwrap_or((rest, ""));
                app.told(Told::Picked(match w { "saves" => work::For::Saves, "import" => work::For::Import, "update" => work::For::Update, _ => work::For::Game }, Some(p.into())));
            }
            "preparing" => app.told(Told::Preparing(n.first().copied().unwrap_or(0.0))),
            "choose" => {
                let (k, v) = rest.split_once(' ').unwrap_or((rest, ""));
                app.choose(k, v);
            }
            "ended" => app.told(Told::Ended(rest.parse().or_else(|_| u32::from_str_radix(rest.trim_start_matches("0x"), 16)).unwrap_or(1))),
            "wait" => {
                let (ms, names) = rest.split_once(' ').unwrap_or((rest, "-"));
                let end = Instant::now() + Duration::from_millis(ms.parse().unwrap_or(1000));
                while let Some(t) = app.work.wait(end.saturating_duration_since(Instant::now()).as_millis() as u64) {
                    let said = format!("{t:?}");
                    if !matches!(t, Told::Far(_) | Told::Preparing(_)) {
                        out += &format!("told: {}\n", said.chars().take(160).collect::<String>());
                    }
                    app.told(t);
                    if names.split(' ').any(|n| said.starts_with(n) || said.contains(&format!(", {n}"))) {
                        break;
                    }
                }
            }
            "value" => out += &format!("{rest} = {}\n", app.value(rest)),
            "said" => out += &format!("said: {}\n", app.said()),
            "hint" => out += &format!("hint: {}\n", app.above),
            "wrong" => out += &format!("wrong: {}\n", app.wrong()),
            "saves" => out += &format!("saves: {}\n", app.saves_there()),
            "shot" => {
                // (What came of the line before is seen.)
                while picture(&mut app, &mut paper, &*fonts, size, k, Input { pointer, ..Input::default() }, &mut stay) {}
                let _ = std::fs::write(rest, icon::png(paper.width as usize, &paper.pixels));
                continue;
            }
            o => out += &format!("?? {o}\n"),
        }
        i.pointer = pointer;
        let mut again = picture(&mut app, &mut paper, &*fonts, size, k, i, &mut stay);
        for _ in 0..3 {
            if again {
                again = picture(&mut app, &mut paper, &*fonts, size, k, Input { pointer, ..Input::default() }, &mut stay);
            }
        }
        for a in app.acts.drain(..) {
            out += &format!("-> {a:?}\n");
        }
    }
    let _ = std::fs::write(to, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_have_the_games_numbers() {
        // (Keys that write nothing are the same on every layout.)
        assert_eq!((key_at(40), key_at(44), key_at(58), key_at(79), key_at(224), key_at(229), key_at(89)), (Some(0x0D), Some(0x20), Some(0x70), Some(0x27), Some(0xA2), Some(0xA1), Some(0x61)));
        assert_eq!((key_at(0), key_at(300)), (None, None));
        // The rest is some key's on this PC's own layout, each another one.
        let l: std::collections::HashSet<u8> = (4..=39).filter_map(key_at).collect();
        assert_eq!(l.len(), 36);
    }

    #[test]
    fn a_controllers_button_is_caught_once_it_is_pressed() {
        let s = |b: u32, r: i16| State { buttons: b, triggers: [0, r], ..State::default() };
        // What was held already doesn't count.
        let mut c = Catch::default();
        assert_eq!((c.pad(&s(button::A, 0)), c.pad(&s(button::A, 0)), c.pad(&s(0, 0)), c.pad(&s(button::A, 0))), (None, None, None, Some(0)));
        let mut c = Catch::default();
        assert_eq!((c.pad(&s(0, 0)), c.pad(&s(0, 30000)).map(|i| PAD_NAMES[i as usize])), (None, Some("RT")));
        let mut c = Catch::default();
        assert_eq!((c.pad(&s(0, 0)), c.pad(&s(button::TOUCHPAD, 0)).map(|i| PAD_NAMES[i as usize])), (None, Some("Touchpad")));
    }

    #[test]
    fn a_controller_steers_and_goes_on() {
        let mut goes = Instant::now();
        let rest = State::default();
        let step = |now: &mut State, before: &State, goes: &mut Instant| steered(now, before, goes).into_iter().map(|i| i.key.unwrap()).collect::<Vec<_>>();
        let mut down = State { sticks: [0, 20000, 0, 0], ..State::default() };
        assert_eq!(step(&mut down, &rest, &mut goes), [Key::Down]);
        // Held: nothing at first, then again and again.
        let mut still = State { sticks: [0, 20000, 0, 0], ..State::default() };
        assert!(step(&mut still, &down, &mut goes).is_empty());
        goes = Instant::now();
        assert_eq!(step(&mut still, &down, &mut goes), [Key::Down]);
        let mut a = State { buttons: button::A | button::RB, ..State::default() };
        assert_eq!(step(&mut a, &rest, &mut goes), [Key::Ok, Key::NextTab]);
    }
}
