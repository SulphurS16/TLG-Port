//! The build's paths and the player's settings (crate tlg-config), read once at startup; what the player is told when something is
//! wrong; and how this run goes, for the launcher (`last-run.txt`, docs/native/STARTING.md).

use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use tlg_config::Values;
pub use tlg_config::paths::{Layout, Paths};
pub use tlg_config::settings::{DisplayMode, Filter, FrameCap, Hdr, Scaling, Settings, VSync};

static PATHS: OnceLock<Paths> = OnceLock::new();
static SETTINGS: OnceLock<Settings> = OnceLock::new();
/// The settings as they are now: those of the start, and what was changed since.
static VALUES: Mutex<Option<Values>> = Mutex::new(None);
static DIALOGS: AtomicBool = AtomicBool::new(false);
/// The launcher started the game, and tells the player what there is to say.
static LAUNCHED: AtomicBool = AtomicBool::new(false);

/// Reads the settings for `paths`. A safe start has the picture's as at first, in a window, and no overlays; nothing of that is written. Returns the
/// messages about lines that could not be used.
pub fn init(paths: Paths, safe_mode: bool, dialogs: bool, launched: bool) -> Vec<String> {
    DIALOGS.store(dialogs, Ordering::Relaxed);
    LAUNCHED.store(launched, Ordering::Relaxed);
    let file = paths.settings_file();
    let (mut v, errs) = match Values::read(&paths) {
        Ok(r) => r,
        Err(e) => (Values::default(), vec![format!("the settings can't be read now ({e})")]),
    };
    if safe_mode {
        v.leave_out(tlg_config::table::picture_keys());
        v.for_now("display_mode", "windowed");
    } else if !file.exists() {
        // (A commented file to edit.)
        let _ = files::replace(&file, tlg_config::values::first_file().replace('\n', "\r\n").as_bytes());
    }
    let mut s = Settings::from_values(&v);
    s.overlays &= !safe_mode;
    PATHS.set(paths).ok();
    SETTINGS.set(s).ok();
    *VALUES.lock() = Some(v);
    errs
}

pub fn paths() -> &'static Paths {
    PATHS.get().expect("config::init")
}

pub fn try_paths() -> Option<&'static Paths> {
    PATHS.get()
}

/// The settings the game started with.
pub fn settings() -> &'static Settings {
    SETTINGS.get_or_init(Settings::default)
}

/// The settings as they are now.
pub fn values() -> Values {
    VALUES.lock().get_or_insert_with(Values::default).clone()
}

/// The layout the controller's buttons are in, after one of them was changed.
pub fn know_layout(layout: &str) {
    VALUES.lock().get_or_insert_with(Values::default).know_layout(layout);
}

/// Player-facing message boxes (off in development runs, which are driven
/// by scripts, and where the launcher started the game).
pub fn dialogs() -> bool {
    DIALOGS.load(Ordering::Relaxed)
}

/// Sets a setting and writes its line in the player's file, e.g. the display mode after Alt+Enter.
pub fn persist(key: &str, value: &str) {
    // (The window's size is one setting, said in two calls.)
    static WIDTH: Mutex<String> = Mutex::new(String::new());
    let (key, value) = match key {
        "window_width" => return *WIDTH.lock() = value.to_string(),
        "window_height" => ("window_size", format!("{}x{value}", WIDTH.lock())),
        k => (k, value.to_string()),
    };
    let mut g = VALUES.lock();
    let v = g.get_or_insert_with(Values::default);
    if let Err(e) = v.put(key, &value) {
        return crate::warn!("settings: {e}");
    }
    drop(g);
    // (Written a moment later, by a thread of its own: a slider that is dragged changes twenty times a second, and each time the menu would wait for the disk.)
    static WRITER: std::sync::OnceLock<Option<std::sync::mpsc::Sender<()>>> = std::sync::OnceLock::new();
    let writer = WRITER.get_or_init(|| {
        let (to, from) = std::sync::mpsc::channel::<()>();
        let write = move || {
            while from.recv().is_ok() {
                std::thread::sleep(std::time::Duration::from_millis(150));
                while from.try_recv().is_ok() {}
                write_settings();
            }
        };
        std::thread::Builder::new().name("keeps settings".into()).spawn(write).ok().map(|_| to)
    });
    if writer.as_ref().is_none_or(|w| w.send(()).is_err()) {
        write_settings();
    }
}
/// What was changed goes into the player's files now. (The end of the program asks for it.)
pub fn write_settings() {
    static ONE: Mutex<()> = Mutex::new(());
    let patience = std::time::Duration::from_millis(500);
    let Some(_one) = ONE.try_lock_for(patience) else { return };
    let Some(p) = try_paths() else { return };
    let Some(mut v) = VALUES.try_lock_for(patience).and_then(|mut g| g.as_mut().filter(|v| v.unwritten()).map(|v| v.split())) else { return };
    if let Err(e) = v.write(p) {
        crate::warn!("settings: not written: {e}");
    }
    if let Some(mut g) = VALUES.try_lock_for(patience) {
        g.get_or_insert_with(Values::default).back(v);
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// What the player was told last, for `last-run.txt`.
static SAID: Mutex<String> = Mutex::new(String::new());

/// Tells the player what is wrong, in their language: in a message box (waits until it is closed), or through the launcher where that
/// started the game. `text`: English, in the word lists, two parts with an empty line between them at most; `what`: for the log alone.
pub fn user_error(what: &str, text: &str) {
    crate::error!("{what}: {text}");
    crate::log::try_flush();
    *SAID.lock() = crate::log::redact(text).into_owned();
    if dialogs() {
        let own = |t: &str| t.split("\n\n").map(crate::pc_menu::tr).collect::<Vec<_>>().join("\n\n");
        let (t, m) = (wide(tlg_config::NAME), wide(&crate::log::redact(&own(text))));
        unsafe {
            use windows_sys::Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_OK, MB_SETFOREGROUND, MessageBoxW};
            MessageBoxW(std::ptr::null_mut(), m.as_ptr(), t.as_ptr(), MB_OK | MB_ICONERROR | MB_SETFOREGROUND);
        }
    }
}

/// This run's state for the launcher and the next start: `running <process>` once it has begun, then `ended` or `fault` with what the
/// player was told. (Before it has begun nothing is written: another run may be the one that is noted there.)
pub fn note_run(how: &str) {
    static BEGUN: AtomicBool = AtomicBool::new(false);
    let Some(p) = try_paths() else { return };
    let begins = how.starts_with("running");
    if !BEGUN.fetch_or(begins, Ordering::Relaxed) && !begins {
        return;
    }
    let said = if how == "fault" { SAID.try_lock().map_or(String::new(), |s| s.clone()) } else { String::new() };
    if let Err(e) = files::replace(&p.last_run(), format!("{how}\n{said}").trim_end().as_bytes()) {
        crate::warn!("{}: {e}", p.last_run().display());
    }
}

/// Whether the launcher started the game.
pub fn launched() -> bool {
    LAUNCHED.load(Ordering::Relaxed)
}
