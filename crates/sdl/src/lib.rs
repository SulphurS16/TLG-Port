//! SDL 3 (libsdl.org, zlib license): window, displays, keyboard, mouse, text, controllers and sound of every system behind one interface. Its own library
//! is loaded when the program starts (`SDL3.dll`, `libSDL3.so.0`, `libSDL3.0.dylib`), so nothing has to be compiled in, and a player can put a newer one in its place.
//! Only what a game's port needs is here, and nothing in it knows a game. (From another port, `crates/sdl`, 2026-12-24, whole.)

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub mod pads;
pub mod sound;
pub mod window;

type P = *mut c_void;
type S = *const c_char;

/// The functions used, by their names without `SDL_`.
macro_rules! functions {
    ($($name:ident($($p:ty),*) $(-> $r:ty)?;)*) => {
        #[allow(non_snake_case)]
        pub(crate) struct Api { $(pub $name: unsafe extern "C" fn($($p),*) $(-> $r)?,)* }
        impl Api {
            /// `get`: a function's address by its name.
            fn new(get: impl Fn(&CStr) -> *const c_void) -> Result<Api, String> {
                Ok(Api { $($name: {
                    let p = get(CStr::from_bytes_with_nul(concat!("SDL_", stringify!($name), "\0").as_bytes()).unwrap());
                    if p.is_null() { return Err(format!("it has no SDL_{}: too old?", stringify!($name))); }
                    // SAFETY: the function of that name, declared below as SDL's headers (3.4) have it.
                    unsafe { std::mem::transmute::<*const c_void, unsafe extern "C" fn($($p),*) $(-> $r)?>(p) }
                },)* })
            }
        }
    };
}

functions! {
    GetVersion() -> c_int;
    GetError() -> S;
    free(P);
    SetHint(S, S) -> bool;
    InitSubSystem(u32) -> bool;
    GetPreferredLocales(*mut c_int) -> *mut *mut [S; 2];

    // Properties
    CreateProperties() -> u32;
    DestroyProperties(u32);
    SetNumberProperty(u32, S, i64) -> bool;
    SetBooleanProperty(u32, S, bool) -> bool;
    SetStringProperty(u32, S, S) -> bool;
    GetPointerProperty(u32, S, P) -> P;
    GetBooleanProperty(u32, S, bool) -> bool;
    GetFloatProperty(u32, S, f32) -> f32;

    // The window
    CreateWindowWithProperties(u32) -> P;
    GetWindowProperties(P) -> u32;
    GetWindowFlags(P) -> u64;
    GetWindowSize(P, *mut c_int, *mut c_int) -> bool;
    GetWindowSizeInPixels(P, *mut c_int, *mut c_int) -> bool;
    SetWindowSize(P, c_int, c_int) -> bool;
    SetWindowPosition(P, c_int, c_int) -> bool;
    SetWindowFullscreenMode(P, *const window::RawMode) -> bool;
    SetWindowFullscreen(P, bool) -> bool;
    SyncWindow(P) -> bool;
    ShowWindow(P) -> bool;
    HideWindow(P) -> bool;
    RaiseWindow(P) -> bool;
    RestoreWindow(P) -> bool;
    SetWindowMinimumSize(P, c_int, c_int) -> bool;
    SetWindowIcon(P, P) -> bool;
    GetWindowDisplayScale(P) -> f32;
    Vulkan_CreateSurface(P, *mut c_void, *const c_void, *mut u64) -> bool;

    // Pictures made by the processor
    CreateSurfaceFrom(c_int, c_int, u32, *const c_void, c_int) -> P;
    DestroySurface(P);
    GetWindowSurface(P) -> P;
    BlitSurface(P, *const c_void, P, *const c_void) -> bool;
    UpdateWindowSurface(P) -> bool;

    // Displays
    GetDisplays(*mut c_int) -> *mut u32;
    GetPrimaryDisplay() -> u32;
    GetDisplayForWindow(P) -> u32;
    GetDisplayName(u32) -> S;
    GetDisplayBounds(u32, *mut window::RawRect) -> bool;
    GetDesktopDisplayMode(u32) -> *const window::RawMode;
    GetCurrentDisplayMode(u32) -> *const window::RawMode;
    GetFullscreenDisplayModes(u32, *mut c_int) -> *mut *mut window::RawMode;
    GetClosestFullscreenDisplayMode(u32, c_int, c_int, f32, bool, *mut window::RawMode) -> bool;
    DisableScreenSaver() -> bool;

    // Events, mouse, keyboard, text
    WaitEventTimeout(*mut window::RawEvent, i32) -> bool;
    PollEvent(*mut window::RawEvent) -> bool;
    PushEvent(*mut window::RawEvent) -> bool;
    AddEventWatch(unsafe extern "C" fn(P, *mut window::RawEvent) -> bool, P) -> bool;
    SetWindowRelativeMouseMode(P, bool) -> bool;
    SetWindowMouseGrab(P, bool) -> bool;
    WarpMouseInWindow(P, f32, f32);
    ShowCursor() -> bool;
    HideCursor() -> bool;
    GetKeyFromScancode(c_int, u16, bool) -> u32;
    GetKeyName(u32) -> S;
    StartTextInput(P) -> bool;
    StopTextInput(P) -> bool;
    SetTextInputArea(P, *const window::RawRect, c_int) -> bool;
    GetClipboardText() -> *mut c_char;
    SetClipboardText(S) -> bool;
    ShowSimpleMessageBox(u32, S, S, P) -> bool;
    ShowMessageBox(*const window::RawBox, *mut c_int) -> bool;
    ShowOpenFolderDialog(unsafe extern "C" fn(P, *const S, c_int), P, P, S, bool);
    OpenURL(S) -> bool;

    // Controllers
    GetGamepads(*mut c_int) -> *mut u32;
    OpenGamepad(u32) -> P;
    CloseGamepad(P);
    GamepadConnected(P) -> bool;
    GetGamepadName(P) -> S;
    GetGamepadType(P) -> c_int;
    GetGamepadVendor(P) -> u16;
    GetGamepadProduct(P) -> u16;
    GetGamepadButton(P, c_int) -> bool;
    GetGamepadAxis(P, c_int) -> i16;
    GetNumGamepadTouchpads(P) -> c_int;
    GetGamepadTouchpadFinger(P, c_int, c_int, *mut bool, *mut f32, *mut f32, *mut f32) -> bool;
    GamepadHasSensor(P, c_int) -> bool;
    SetGamepadSensorEnabled(P, c_int, bool) -> bool;
    GetGamepadSensorData(P, c_int, *mut f32, c_int) -> bool;
    RumbleGamepad(P, u16, u16, u32) -> bool;
    SetGamepadLED(P, u8, u8, u8) -> bool;
    UpdateGamepads();
    SetGamepadEventsEnabled(bool);
    SetJoystickEventsEnabled(bool);
    AddGamepadMappingsFromFile(S) -> c_int;
    AttachVirtualJoystick(*const pads::RawVirtual) -> u32;
    DetachVirtualJoystick(u32) -> bool;
    OpenJoystick(u32) -> P;
    CloseJoystick(P);
    SetJoystickVirtualAxis(P, c_int, i16) -> bool;
    SetJoystickVirtualButton(P, c_int, bool) -> bool;
    SetJoystickVirtualTouchpad(P, c_int, c_int, bool, f32, f32, f32) -> bool;
    SendJoystickVirtualSensorData(P, c_int, u64, *const f32, c_int) -> bool;

    // Sound
    GetAudioPlaybackDevices(*mut c_int) -> *mut u32;
    GetAudioDeviceName(u32) -> S;
    GetAudioDeviceFormat(u32, *mut sound::RawSpec, *mut c_int) -> bool;
    OpenAudioDeviceStream(u32, *const sound::RawSpec, Option<unsafe extern "C" fn(P, P, c_int, c_int)>, P) -> P;
    GetAudioStreamDevice(P) -> u32;
    ResumeAudioStreamDevice(P) -> bool;
    PutAudioStreamData(P, *const c_void, c_int) -> bool;
    DestroyAudioStream(P);
}

pub struct Sdl {
    pub(crate) api: Api,
    /// 3.4.22 as (3, 4, 22).
    pub version: (u32, u32, u32),
    /// Where its library was found.
    pub file: PathBuf,
}

static SDL: OnceLock<Sdl> = OnceLock::new();

/// What its library is called on this system.
pub const LIBRARY: &str = if cfg!(windows) {
    "SDL3.dll"
} else if cfg!(target_os = "macos") {
    "libSDL3.0.dylib"
} else {
    "libSDL3.so.0"
};

/// The first one that was loaded.
pub fn get() -> Option<&'static Sdl> {
    SDL.get()
}

/// Loads the library from the first of these folders that has it; on Linux the system's own as a last try. An error says what is missing, for the player.
pub fn load(folders: &[PathBuf]) -> Result<&'static Sdl, String> {
    if let Some(s) = SDL.get() {
        return Ok(s);
    }
    let file = folders.iter().map(|d| d.join(LIBRARY)).find(|f| f.is_file());
    let file = match file {
        Some(f) => f,
        None if cfg!(all(unix, not(target_os = "macos"))) => PathBuf::from(LIBRARY),
        None => return Err(format!("{LIBRARY} is missing: it belongs in the folder of the program")),
    };
    let handle = system::open(&file).map_err(|e| format!("{} can't be loaded: {e}", file.display()))?;
    let api = Api::new(|n| system::symbol(handle, n)).map_err(|e| format!("{}: {e}", file.display()))?;
    // SAFETY: no conditions.
    let v = unsafe { (api.GetVersion)() } as u32;
    let version = (v / 1_000_000, v / 1000 % 1000, v % 1000);
    if version < (3, 4, 0) {
        return Err(format!("{} is SDL {}.{}.{}, 3.4 or newer is needed", file.display(), version.0, version.1, version.2));
    }
    let _ = SDL.set(Sdl { api, version, file });
    Ok(SDL.get().unwrap())
}

impl Sdl {
    /// What went wrong last (on this thread).
    pub fn error(&self) -> String {
        // SAFETY: SDL's own text, valid until the next error on this thread.
        unsafe { text((self.api.GetError)()) }
    }
    /// One of SDL's settings, before the part of it that reads it is started.
    pub fn hint(&self, name: &str, value: &str) {
        let (n, v) = (c(name), c(value));
        // SAFETY: two texts that end in 0; SDL copies them.
        unsafe { (self.api.SetHint)(n.as_ptr(), v.as_ptr()) };
    }
    pub(crate) fn start(&self, part: u32) -> Result<(), String> {
        // SAFETY: the part's number.
        if unsafe { (self.api.InitSubSystem)(part) } { Ok(()) } else { Err(self.error()) }
    }
    /// A list of numbers SDL made, freed.
    pub(crate) unsafe fn list(&self, p: *mut u32, n: c_int) -> Vec<u32> {
        if p.is_null() {
            return Vec::new();
        }
        unsafe {
            let v = std::slice::from_raw_parts(p, n.max(0) as usize).to_vec();
            (self.api.free)(p as P);
            v
        }
    }
    /// The languages the user set in the system, the wanted first: `("pt", "BR")`, the country empty where none is said. Not to be called by two threads at once.
    pub fn languages(&self) -> Vec<(String, String)> {
        // SAFETY: a list of pointers to pairs of texts, ending in a null one, in one piece of memory to free.
        unsafe {
            let (mut n, mut out) = (0, Vec::new());
            let l = (self.api.GetPreferredLocales)(&mut n);
            if l.is_null() { return out; }
            for i in 0..n.max(0) as usize {
                let p = *l.add(i);
                if p.is_null() { break; }
                out.push((text((*p)[0]), text((*p)[1])));
            }
            (self.api.free)(l as P);
            out
        }
    }
    /// Opens an address of the web, or a file or folder (`file://...`), with what the player uses for it.
    pub fn open_url(&self, address: &str) -> bool {
        let a = c(address);
        // SAFETY: a text ending in 0.
        unsafe { (self.api.OpenURL)(a.as_ptr()) }
    }
    /// What is on the clipboard.
    pub fn clipboard(&self) -> String {
        // SAFETY: a text of ours to free.
        unsafe {
            let p = (self.api.GetClipboardText)();
            let t = text(p);
            (self.api.free)(p as P);
            t
        }
    }
    pub fn set_clipboard(&self, t: &str) -> bool {
        let t = c(t);
        // SAFETY: a text ending in 0.
        unsafe { (self.api.SetClipboardText)(t.as_ptr()) }
    }
}

pub(crate) fn c(s: &str) -> CString {
    CString::new(s.replace('\0', "")).unwrap_or_default()
}

pub(crate) unsafe fn text(p: S) -> String {
    if p.is_null() { String::new() } else { unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned() }
}

#[cfg(windows)]
mod system {
    use super::*;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW};
    pub fn open(f: &Path) -> Result<*mut c_void, String> {
        let f = std::path::absolute(f).map_err(|e| e.to_string())?;
        let w: Vec<u16> = f.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: a path ending in 0.
        let h = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) };
        if h.is_null() { Err(std::io::Error::last_os_error().to_string()) } else { Ok(h as _) }
    }
    pub fn symbol(h: *mut c_void, n: &CStr) -> *const c_void {
        // SAFETY: a loaded library and a name ending in 0.
        unsafe { GetProcAddress(h as _, n.as_ptr() as _).map_or(std::ptr::null(), |f| f as *const c_void) }
    }
}

#[cfg(unix)]
mod system {
    use super::*;
    use std::os::unix::ffi::OsStrExt;
    unsafe extern "C" {
        fn dlopen(file: S, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: S) -> *mut c_void;
        fn dlerror() -> S;
    }
    const NOW: c_int = 2;
    pub fn open(f: &Path) -> Result<*mut c_void, String> {
        let p = CString::new(f.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: a path ending in 0.
        unsafe {
            let h = dlopen(p.as_ptr(), NOW);
            if h.is_null() { Err(text(dlerror())) } else { Ok(h) }
        }
    }
    pub fn symbol(h: *mut c_void, n: &CStr) -> *const c_void {
        // SAFETY: a loaded library and a name ending in 0.
        unsafe { dlsym(h, n.as_ptr()) }
    }
}
