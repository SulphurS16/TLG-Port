//! Output window (Win32) running its own message loop thread.
//!
//! Display modes (settings.txt, `config`): windowed (resizable), borderless
//! (the monitor's whole area, no mode change) and fullscreen (exclusive:
//! the monitor switches to the chosen resolution and refresh rate while the
//! window is active; the desktop mode comes back on Alt+Tab and at exit).
//! Alt+Enter or F11 switches between windowed and full screen (borderless,
//! or exclusive when that is the configured mode); the choice is kept in
//! settings.txt. The process is per-monitor DPI aware (main.rs): sizes are
//! physical pixels, and a window moved to a monitor of another scale takes
//! the size Windows suggests. Display changes (resolution, monitors added or
//! removed) refit full-screen windows to their monitor.
//!
//! Keyboard state comes from key messages (left/right modifiers kept apart).
//! The mouse is read as raw input (relative counts, no pointer acceleration)
//! while it is captured: a click into the window captures it (cursor hidden
//! and confined), losing focus or the release key (`input.txt`) frees it.

use crate::config::DisplayMode;
use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, Ordering};
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::UI::HiDpi::{AdjustWindowRectExForDpi, GetDpiForWindow};
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{MAPVK_VSC_TO_VK_EX, MapVirtualKeyW};
use windows_sys::Win32::UI::Input::{GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER, RID_INPUT, RIM_TYPEMOUSE, RegisterRawInputDevices};
use windows_sys::Win32::UI::WindowsAndMessaging::*;

pub struct Window {
    pub hwnd: isize,
    pub hinstance: isize,
}

static WINDOW: OnceLock<Window> = OnceLock::new();
pub static CLOSED: AtomicBool = AtomicBool::new(false);
pub static RESIZED: AtomicBool = AtomicBool::new(false);
pub static CLIENT_W: AtomicU32 = AtomicU32::new(1280);
pub static CLIENT_H: AtomicU32 = AtomicU32::new(720);
/// Virtual-key states (true = down). Shift, Ctrl and Alt are recorded as
/// their left/right codes (VK_LSHIFT...); the generic codes are set too.
pub static KEYS: [AtomicBool; 256] = [const { AtomicBool::new(false) }; 256];
/// Those that went down since the game last looked, mouse buttons too: a tap between two of its looks isn't lost (`take_taps`).
static KEY_TAPS: [AtomicBool; 256] = [const { AtomicBool::new(false) }; 256];
static MOUSE_TAPS: AtomicU32 = AtomicU32::new(0);

/// The mouse is captured (raw counts and buttons go to the game).
pub static CAPTURED: AtomicBool = AtomicBool::new(false);
/// Raw mouse counts accumulated while captured (taken by `take_mouse`).
static MOUSE_DX: AtomicI64 = AtomicI64::new(0);
static MOUSE_DY: AtomicI64 = AtomicI64::new(0);
/// Wheel notches (WHEEL_DELTA units / 120) accumulated while captured.
static WHEEL: AtomicI32 = AtomicI32::new(0);
/// Mouse buttons down while captured: bit 0 left, 1 right, 2 middle, 3/4 side buttons.
pub static MOUSE_BUTTONS: AtomicU32 = AtomicU32::new(0);
/// Virtual key that releases the captured mouse (set from `input.txt`).
pub static RELEASE_KEY: AtomicU32 = AtomicU32::new(0x70); // F1

/// The window's display state (the ui thread changes it).
struct Display {
    mode: DisplayMode,
    /// The full-screen mode Alt+Enter switches to.
    full: DisplayMode,
    /// The windowed placement to return to from full screen.
    windowed: Option<RECT>,
    /// Exclusive mode: (width, height, refresh Hz; 0 = current).
    exclusive: (u32, u32, u32),
}

static DISPLAY: Mutex<Display> = Mutex::new(Display { mode: DisplayMode::Windowed, full: DisplayMode::Borderless, windowed: None, exclusive: (0, 0, 0) });

/// Posted to the window: switch the display mode (WPARAM 0 toggle, 1
/// windowed, 2 borderless, 3 fullscreen).
const WM_APP_DISPLAY: u32 = WM_APP + 10;

/// Switches the display mode from another thread (control `display`):
/// None toggles as Alt+Enter does.
pub fn request_mode(m: Option<DisplayMode>) -> Result<(), String> {
    let w = WINDOW.get().ok_or("no window (headless run)")?;
    let code = match m {
        None => 0,
        Some(DisplayMode::Windowed) => 1,
        Some(DisplayMode::Borderless) => 2,
        Some(DisplayMode::Fullscreen) => 3,
    };
    unsafe { PostMessageW(w.hwnd as HWND, WM_APP_DISPLAY, code, 0) };
    Ok(())
}

/// Windows' folder picker over the game's window (the PC Settings pages'
/// save folder); None when cancelled. Exclusive full screen gives way to
/// borderless meanwhile. The caller waits until it is closed.
pub fn pick_folder(title: &str) -> Option<std::path::PathBuf> {
    let owner = WINDOW.get()?.hwnd;
    let full = current_mode() == DisplayMode::Fullscreen;
    if full {
        let _ = request_mode(Some(DisplayMode::Borderless));
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    let title = title.to_string();
    // (On a thread of its own: the dialog wants a single-threaded COM apartment.)
    let r = std::thread::spawn(move || unsafe {
        use windows::Win32::System::Com::*;
        use windows::Win32::UI::Shell::*;
        let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
        let r = (|| -> windows::core::Result<std::path::PathBuf> {
            let dlg: IFileOpenDialog = CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
            dlg.SetOptions(dlg.GetOptions()? | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST)?;
            dlg.SetTitle(&windows::core::HSTRING::from(title.as_str()))?;
            dlg.Show(Some(windows::Win32::Foundation::HWND(owner as _)))?;
            let p = dlg.GetResult()?.GetDisplayName(SIGDN_FILESYSPATH)?;
            let s = p.to_string().unwrap_or_default();
            CoTaskMemFree(Some(p.0 as _));
            Ok(std::path::PathBuf::from(s))
        })();
        CoUninitialize();
        r.ok().filter(|p| p.is_absolute())
    })
    .join()
    .ok()
    .flatten();
    if full {
        let _ = request_mode(Some(DisplayMode::Fullscreen));
    }
    r
}

/// The monitor whose display mode was switched (device name, NUL-terminated).
static SWITCHED: Mutex<Option<Vec<u16>>> = Mutex::new(None);

/// The window's display mode now.
pub fn current_mode() -> DisplayMode {
    DISPLAY.lock().mode
}

pub fn get() -> Option<&'static Window> {
    WINDOW.get()
}

pub fn key_down(vk: u8) -> bool {
    KEYS[vk as usize].load(Ordering::Relaxed)
}

/// What was pressed since the previous call, whether it is still down or not: by key, and the mouse's buttons.
pub fn take_taps() -> ([bool; 256], u32) {
    (std::array::from_fn(|k| KEY_TAPS[k].swap(false, Ordering::Relaxed)), MOUSE_TAPS.swap(0, Ordering::Relaxed))
}

/// Raw mouse counts and wheel notches since the previous call.
pub fn take_mouse() -> (i64, i64, i32) {
    (MOUSE_DX.swap(0, Ordering::Relaxed), MOUSE_DY.swap(0, Ordering::Relaxed), WHEEL.swap(0, Ordering::Relaxed))
}

/// Until when (process ms) injected motion counts as captured mouse input.
static INJECTED_UNTIL: AtomicI64 = AtomicI64::new(0);

/// Debug (control `mouse <dx> <dy> [ms]`): raw counts as if the captured
/// mouse had moved, spread evenly over `ms` (5 ms steps).
pub fn inject_mouse(dx: i64, dy: i64, ms: u64) {
    let steps = (ms / 5).max(1) as i64;
    INJECTED_UNTIL.store(crate::log::elapsed_ms() as i64 + ms as i64 + 500, Ordering::Relaxed);
    let _ = std::thread::Builder::new().name("mouse-inject".into()).spawn(move || {
        let (mut sx, mut sy) = (0i64, 0i64);
        for i in 1..=steps {
            let (tx, ty) = (dx * i / steps, dy * i / steps);
            if crate::pc_menu::is_open() {
                crate::pc_menu::mouse(tx - sx, ty - sy, PC_BUTTONS.load(Ordering::Relaxed), 0);
            } else if !crate::input::mouse_motion(tx - sx, ty - sy) {
                MOUSE_DX.fetch_add(tx - sx, Ordering::Relaxed);
                MOUSE_DY.fetch_add(ty - sy, Ordering::Relaxed);
            }
            (sx, sy) = (tx, ty);
            if i < steps {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    });
}

/// Debug (control `mouse wave <counts> <period ms> <ms>`): a hand that swings to and fro, by so many counts to each side, as a mouse says it a thousand times a second.
pub fn inject_wave(counts: f64, period: f64, ms: u64) {
    INJECTED_UNTIL.store(crate::log::elapsed_ms() as i64 + ms as i64 + 500, Ordering::Relaxed);
    let _ = std::thread::Builder::new().name("mouse-inject".into()).spawn(move || {
        let t = std::time::Instant::now();
        let mut sent = 0i64;
        while t.elapsed().as_millis() < ms as u128 {
            let to = (counts * (t.elapsed().as_secs_f64() * 1e3 / period * std::f64::consts::TAU).sin()).round() as i64;
            if to != sent {
                crate::input::mouse_motion(to - sent, 0);
                sent = to;
            }
            std::thread::sleep(std::time::Duration::from_micros(900));
        }
        crate::input::mouse_motion(-sent, 0);
    });
}

/// Debug (control `mousebtn <mask> [wheel]`): a PC page's mouse buttons
/// held (bit 0 left, 1 right) and wheel notches, as if the mouse did that.
pub fn inject_mouse_buttons(mask: u32, wheel: i32) {
    if crate::pc_menu::is_open() {
        PC_BUTTONS.store(mask, Ordering::Relaxed);
        crate::pc_menu::mouse(0, 0, mask, wheel);
    } else {
        // (The game's: its menus and bindings.)
        MOUSE_BUTTONS.store(mask, Ordering::Relaxed);
        INJECTED_UNTIL.store(crate::log::elapsed_ms() as i64 + 1000, Ordering::Relaxed);
        if wheel != 0 {
            WHEEL.fetch_add(wheel, Ordering::Relaxed);
        }
    }
}

/// Debug (control `click <mask> <ms>`): a click as a hand makes it, so many milliseconds long.
pub fn inject_click(mask: u32, ms: u64) {
    let _ = std::thread::Builder::new().name("mouse-inject".into()).spawn(move || {
        if !crate::pc_menu::is_open() {
            MOUSE_TAPS.fetch_or(mask, Ordering::Relaxed);
        }
        inject_mouse_buttons(mask, 0);
        std::thread::sleep(std::time::Duration::from_millis(ms));
        inject_mouse_buttons(0, 0);
    });
}

/// The mouse buttons a PC settings page has seen held (bit 0 left, 1 right, the others for the page that binds them).
static PC_BUTTONS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Mouse input is live: captured, or injected motion pending.
pub fn mouse_live() -> bool {
    CAPTURED.load(Ordering::Relaxed) || crate::log::elapsed_ms() as i64 <= INJECTED_UNTIL.load(Ordering::Relaxed)
}

const VK_SHIFT: usize = 0x10;
const VK_CONTROL: usize = 0x11;
const VK_MENU: usize = 0x12;
const VK_RETURN: u32 = 0x0D;
const VK_F4: u32 = 0x73;
const VK_F10: u32 = 0x79;
const VK_F11: u32 = 0x7A;

/// The left/right-specific key of a key message (Shift by scan code, Ctrl
/// and Alt by the extended-key flag).
fn specific_vk(wp: WPARAM, lp: LPARAM) -> usize {
    let vk = wp & 0xFF;
    let extended = (lp >> 24) & 1 != 0;
    match vk {
        VK_SHIFT => {
            let sc = ((lp >> 16) & 0xFF) as u32;
            let v = unsafe { MapVirtualKeyW(sc, MAPVK_VSC_TO_VK_EX) } as usize;
            if v == 0xA1 { 0xA1 } else { 0xA0 }
        }
        VK_CONTROL => {
            if extended {
                0xA3
            } else {
                0xA2
            }
        }
        VK_MENU => {
            if extended {
                0xA5
            } else {
                0xA4
            }
        }
        v => v,
    }
}

/// Debug (control `key <vk hex> [ms]`): a keyboard key held for `ms`
/// (default 100), as if pressed in the window.
pub fn inject_key(vk: u8, ms: u64) {
    KEYS[vk as usize].store(true, Ordering::Relaxed);
    let _ = std::thread::Builder::new().name("key-inject".into()).spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(ms.max(1)));
        KEYS[vk as usize].store(false, Ordering::Relaxed);
    });
}

fn set_key(wp: WPARAM, lp: LPARAM, down: bool) {
    let vk = specific_vk(wp, lp);
    if !KEYS[vk].swap(down, Ordering::Relaxed) && down {
        KEY_TAPS[vk].store(true, Ordering::Relaxed);
    }
    // The generic modifier is down while either side is.
    let generic = match vk {
        0xA0 | 0xA1 => Some((VK_SHIFT, 0xA0, 0xA1)),
        0xA2 | 0xA3 => Some((VK_CONTROL, 0xA2, 0xA3)),
        0xA4 | 0xA5 => Some((VK_MENU, 0xA4, 0xA5)),
        _ => None,
    };
    if let Some((g, l, r)) = generic {
        KEYS[g].store(KEYS[l].load(Ordering::Relaxed) || KEYS[r].load(Ordering::Relaxed), Ordering::Relaxed);
    }
}

fn clear_input() {
    for k in KEYS.iter().chain(&KEY_TAPS) {
        k.store(false, Ordering::Relaxed);
    }
    MOUSE_BUTTONS.store(0, Ordering::Relaxed);
    MOUSE_TAPS.store(0, Ordering::Relaxed);
    MOUSE_DX.store(0, Ordering::Relaxed);
    MOUSE_DY.store(0, Ordering::Relaxed);
    WHEEL.store(0, Ordering::Relaxed);
}

/// Confines the (hidden) cursor to the client area.
unsafe fn clip(hwnd: HWND) {
    let mut r = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    unsafe {
        GetClientRect(hwnd, &mut r);
        let mut tl = POINT { x: r.left, y: r.top };
        let mut br = POINT { x: r.right, y: r.bottom };
        ClientToScreen(hwnd, &mut tl);
        ClientToScreen(hwnd, &mut br);
        let screen = RECT { left: tl.x, top: tl.y, right: br.x, bottom: br.y };
        ClipCursor(&screen);
    }
}

unsafe fn capture(hwnd: HWND) {
    if CAPTURED.swap(true, Ordering::SeqCst) {
        return;
    }
    unsafe {
        clip(hwnd);
        ShowCursor(0);
    }
    MOUSE_DX.store(0, Ordering::Relaxed);
    MOUSE_DY.store(0, Ordering::Relaxed);
}

unsafe fn release() {
    if !CAPTURED.swap(false, Ordering::SeqCst) {
        return;
    }
    unsafe {
        ClipCursor(std::ptr::null());
        ShowCursor(1);
    }
    MOUSE_BUTTONS.store(0, Ordering::Relaxed);
}

unsafe fn raw_input(lp: LPARAM) {
    let mut ri: RAWINPUT = unsafe { std::mem::zeroed() };
    let mut size = std::mem::size_of::<RAWINPUT>() as u32;
    let n = unsafe { GetRawInputData(lp as HRAWINPUT, RID_INPUT, &mut ri as *mut RAWINPUT as *mut _, &mut size, std::mem::size_of::<RAWINPUTHEADER>() as u32) };
    if n == u32::MAX || ri.header.dwType != RIM_TYPEMOUSE || !CAPTURED.load(Ordering::Relaxed) {
        return;
    }
    let m = unsafe { ri.data.mouse };
    let flags = unsafe { m.Anonymous.Anonymous.usButtonFlags } as u32;
    let data = unsafe { m.Anonymous.Anonymous.usButtonData } as i16;
    // (A PC settings page takes the mouse whole: its pointer, buttons, wheel.)
    if crate::pc_menu::is_open() {
        let (dx, dy) = if m.usFlags & 1 == 0 { (m.lLastX as i64, m.lLastY as i64) } else { (0, 0) };
        let mut held = PC_BUTTONS.load(Ordering::Relaxed);
        for b in 0..5 {
            if flags & (1 << (2 * b)) != 0 {
                held |= 1 << b;
            }
            if flags & (2 << (2 * b)) != 0 {
                held &= !(1 << b);
            }
        }
        PC_BUTTONS.store(held, Ordering::Relaxed);
        let wheel = if flags & RI_MOUSE_WHEEL as u32 != 0 { data as i32 / 120 } else { 0 };
        crate::pc_menu::mouse(dx, dy, held, wheel);
        return;
    }
    PC_BUTTONS.store(0, Ordering::Relaxed);
    // (Absolute-position devices such as tablets and remote desktops are not
    // raw counts: MOUSE_MOVE_ABSOLUTE.)
    // (Into the game camera at once - `input::mouse_motion` - or kept for
    // the pad read.)
    if m.usFlags & 1 == 0 && !crate::input::mouse_motion(m.lLastX as i64, m.lLastY as i64) {
        MOUSE_DX.fetch_add(m.lLastX as i64, Ordering::Relaxed);
        MOUSE_DY.fetch_add(m.lLastY as i64, Ordering::Relaxed);
    }
    for b in 0..5 {
        let (down, up) = (1u32 << (2 * b), 2u32 << (2 * b));
        if flags & down != 0 {
            MOUSE_BUTTONS.fetch_or(1 << b, Ordering::Relaxed);
            MOUSE_TAPS.fetch_or(1 << b, Ordering::Relaxed);
        }
        if flags & up != 0 {
            MOUSE_BUTTONS.fetch_and(!(1 << b), Ordering::Relaxed);
        }
    }
    if flags & RI_MOUSE_WHEEL as u32 != 0 {
        WHEEL.fetch_add(data as i32 / 120, Ordering::Relaxed);
    }
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// A monitor: its handle, whole area, work area (without the taskbar) and
/// device name (NUL-terminated).
struct Monitor {
    handle: HMONITOR,
    rect: RECT,
    work: RECT,
    device: Vec<u16>,
}

unsafe fn monitor_info(h: HMONITOR) -> Option<Monitor> {
    let mut mi: MONITORINFOEXW = unsafe { std::mem::zeroed() };
    mi.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
    if unsafe { GetMonitorInfoW(h, &mut mi as *mut MONITORINFOEXW as *mut MONITORINFO) } == 0 {
        return None;
    }
    let n = mi.szDevice.iter().position(|&c| c == 0).unwrap_or(mi.szDevice.len());
    let mut device = mi.szDevice[..n].to_vec();
    device.push(0);
    Some(Monitor { handle: h, rect: mi.monitorInfo.rcMonitor, work: mi.monitorInfo.rcWork, device })
}

unsafe extern "system" fn enum_monitor(h: HMONITOR, _dc: HDC, _r: *mut RECT, data: LPARAM) -> windows_sys::core::BOOL {
    let v = unsafe { &mut *(data as *mut Vec<HMONITOR>) };
    v.push(h);
    1
}

/// The monitor named in settings (a device name such as \\.\DISPLAY2), or
/// the primary one.
unsafe fn find_monitor(name: &str) -> Option<Monitor> {
    let mut hs: Vec<HMONITOR> = Vec::new();
    unsafe { EnumDisplayMonitors(std::ptr::null_mut(), std::ptr::null(), Some(enum_monitor), &mut hs as *mut Vec<HMONITOR> as LPARAM) };
    let all: Vec<Monitor> = hs.into_iter().filter_map(|h| unsafe { monitor_info(h) }).collect();
    let dev = |m: &Monitor| String::from_utf16_lossy(&m.device[..m.device.len() - 1]);
    if !name.eq_ignore_ascii_case("primary") {
        if let Some(i) = all.iter().position(|m| dev(m).eq_ignore_ascii_case(name)) {
            return all.into_iter().nth(i);
        }
        crate::warn!("display: monitor '{name}' not found; using the primary monitor");
    }
    let primary = unsafe { MonitorFromWindow(std::ptr::null_mut(), MONITOR_DEFAULTTOPRIMARY) };
    unsafe { monitor_info(primary) }
}

/// How many pictures a second the screen under the window shows, in thousandths; and which screen that is.
static RATE: AtomicU32 = AtomicU32::new(0);
static ON_SCREEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// The same. (60 while nobody knows.)
pub fn rate() -> f64 {
    match RATE.load(Ordering::Relaxed) {
        0 => 60.0,
        n => n as f64 / 1e3,
    }
}
/// The window may be on another screen now, or (`again`) its screen in another mode.
unsafe fn look_at_rate(hwnd: HWND, again: bool) {
    let h = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) };
    if ON_SCREEN.swap(h as usize, Ordering::Relaxed) == h as usize && !again {
        return;
    }
    let Some(m) = (unsafe { monitor_info(h) }) else { return };
    let name = String::from_utf16_lossy(&m.device[..m.device.iter().position(|c| *c == 0).unwrap_or(m.device.len())]);
    if let Some(r) = tlg_config::screens::rate(&name) {
        let r = (r * 1e3).round() as u32;
        if RATE.swap(r, Ordering::Relaxed) != r {
            crate::info!("display: the screen shows {:.3} pictures a second", r as f64 / 1e3);
        }
    }
}

unsafe fn window_monitor(hwnd: HWND) -> Option<Monitor> {
    unsafe { monitor_info(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST)) }
}

/// Windows HDR ("advanced color") on the monitor showing the window, and
/// that monitor's SDR content brightness (the white level Windows shows SDR
/// content at, in nits).
pub struct DisplayHdr {
    pub supported: bool,
    pub enabled: bool,
    pub sdr_white: f32,
    /// The monitor's device name (\\.\DISPLAY1).
    pub device: String,
}

/// Whether a display can show HDR, and whether Windows shows it in HDR now. An ordinary display whose colours Windows manages by itself
/// (Windows 11's automatic colours) has "advanced colour" on as well and is none: the older question can't tell them apart but by its bit for
/// that, the newer one says it outright. (From another port, `crates/dsconfig/src/display.rs`.)
unsafe fn hdr_of(p: &windows_sys::Win32::Devices::Display::DISPLAYCONFIG_PATH_INFO) -> (bool, bool) {
    use windows_sys::Win32::Devices::Display::*;
    /// Windows 11 24H2's answer (`DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2`, kind 15).
    #[repr(C)]
    struct Newer {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER,
        bits: u32,
        encoding: i32,
        per_channel: u32,
        /// 0 ordinary, 1 wide colours, 2 HDR.
        mode: i32,
    }
    unsafe {
        let mut n: Newer = std::mem::zeroed();
        (n.header.r#type, n.header.size) = (15, std::mem::size_of::<Newer>() as u32);
        (n.header.adapterId, n.header.id) = (p.targetInfo.adapterId, p.targetInfo.id);
        if DisplayConfigGetDeviceInfo(&mut n.header) == 0 {
            return (n.bits & 1 << 4 != 0, n.mode == 2);
        }
        let mut o: DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO = std::mem::zeroed();
        (o.header.r#type, o.header.size) = (DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO, std::mem::size_of::<DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO>() as u32);
        (o.header.adapterId, o.header.id) = (p.targetInfo.adapterId, p.targetInfo.id);
        if DisplayConfigGetDeviceInfo(&mut o.header) == 0 { hdr_by(o.Anonymous.value) } else { (false, false) }
    }
}

/// The older answer's bits: 0 the display takes it, 1 on, 2 wide colours only, 3 switched off by force.
fn hdr_by(v: u32) -> (bool, bool) {
    (v & 1 != 0, v & 0b1110 == 0b0010)
}

pub fn display_hdr() -> Option<DisplayHdr> {
    use std::mem::{size_of, zeroed};
    use windows_sys::Win32::Devices::Display::*;
    let w = get()?;
    let m = unsafe { window_monitor(w.hwnd as HWND) }?;
    let device = &m.device[..m.device.len() - 1];
    unsafe {
        let (mut np, mut nm) = (0u32, 0u32);
        if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut np, &mut nm) != 0 {
            return None;
        }
        let mut paths: Vec<DISPLAYCONFIG_PATH_INFO> = vec![zeroed(); np as usize];
        let mut modes: Vec<DISPLAYCONFIG_MODE_INFO> = vec![zeroed(); nm as usize];
        if QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &mut np, paths.as_mut_ptr(), &mut nm, modes.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return None;
        }
        for p in &paths[..np as usize] {
            let mut src: DISPLAYCONFIG_SOURCE_DEVICE_NAME = zeroed();
            src.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME;
            src.header.size = size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32;
            src.header.adapterId = p.sourceInfo.adapterId;
            src.header.id = p.sourceInfo.id;
            if DisplayConfigGetDeviceInfo(&mut src.header) != 0 {
                continue;
            }
            let n = src.viewGdiDeviceName.iter().position(|&c| c == 0).unwrap_or(src.viewGdiDeviceName.len());
            if String::from_utf16_lossy(&src.viewGdiDeviceName[..n]).to_ascii_lowercase() != String::from_utf16_lossy(device).to_ascii_lowercase() {
                continue;
            }
            let (supported, enabled) = hdr_of(p);
            // (SDRWhiteLevel: 1000 = 80 nits.)
            let mut wl: DISPLAYCONFIG_SDR_WHITE_LEVEL = zeroed();
            wl.header.r#type = DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL;
            wl.header.size = size_of::<DISPLAYCONFIG_SDR_WHITE_LEVEL>() as u32;
            wl.header.adapterId = p.targetInfo.adapterId;
            wl.header.id = p.targetInfo.id;
            let sdr_white = if DisplayConfigGetDeviceInfo(&mut wl.header) == 0 && wl.SDRWhiteLevel > 0 { wl.SDRWhiteLevel as f32 * 80.0 / 1000.0 } else { 80.0 };
            return Some(DisplayHdr { supported, enabled, sdr_white, device: String::from_utf16_lossy(device) });
        }
    }
    None
}

const WINDOWED_STYLE: WINDOW_STYLE = WS_OVERLAPPEDWINDOW;
const FULL_STYLE: WINDOW_STYLE = WS_POPUP;

/// The window rect for a client size at the window's DPI.
unsafe fn frame_for_client(hwnd: HWND, w: i32, h: i32) -> (i32, i32) {
    let mut r = RECT { left: 0, top: 0, right: w, bottom: h };
    let dpi = unsafe { GetDpiForWindow(hwnd) }.max(96);
    unsafe { AdjustWindowRectExForDpi(&mut r, WINDOWED_STYLE, 0, 0, dpi) };
    (r.right - r.left, r.bottom - r.top)
}

/// The default windowed client size on a monitor: settings, else the
/// largest 16:9 area within 3/4 of its work area.
fn windowed_client(m: &Monitor) -> (i32, i32) {
    let work = ((m.work.right - m.work.left).max(0) as u32, (m.work.bottom - m.work.top).max(0) as u32);
    let (w, h) = tlg_config::settings::window_size(crate::config::settings(), work);
    (w as i32, h as i32)
}

/// The size the game renders at (fixed when its executable loads; asked
/// once): the setting `render_resolution` (development override
/// TLG_RENDER_SIZE) in the picture's shape (`aspect_ratio`; automatic: the
/// display's), or that shape's largest size within the display - the
/// exclusive mode, the monitor (borderless) or the window's client area
/// (windowed).
pub fn render_size() -> (u32, u32) {
    use tlg_config::settings::{aspect_of, render_size_fixed, render_size_for, render_size_ok};
    let dev = std::env::var("TLG_RENDER_SIZE").ok().and_then(|v| {
        let (w, h) = v.split_once('x')?;
        Some((w.trim().parse().ok()?, h.trim().parse().ok()?))
    });
    if let Some(r) = dev.filter(|&r| render_size_ok(r)) {
        return r;
    }
    let s = crate::config::settings();
    let shape = aspect_of(s);
    let area = match unsafe { find_monitor(&s.monitor) } {
        Some(m) => {
            let full = ((m.rect.right - m.rect.left).max(0) as u32, (m.rect.bottom - m.rect.top).max(0) as u32);
            match s.display_mode {
                DisplayMode::Fullscreen => s.resolution.unwrap_or(full),
                DisplayMode::Borderless => full,
                DisplayMode::Windowed => {
                    let (w, h) = windowed_client(&m);
                    (w as u32, h as u32)
                }
            }
        }
        None => (1920, 1080),
    };
    match s.render_resolution {
        Some(r) => render_size_fixed(r, shape, area),
        None => render_size_for(area.0, area.1, shape),
    }
}

/// Switches the monitor to the exclusive mode (only what differs from its
/// current mode); false if Windows refused.
unsafe fn switch_display(m: &Monitor, mode: (u32, u32, u32)) -> bool {
    let mut dm: DEVMODEW = unsafe { std::mem::zeroed() };
    dm.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
    if unsafe { EnumDisplaySettingsW(m.device.as_ptr(), ENUM_CURRENT_SETTINGS, &mut dm) } == 0 {
        return false;
    }
    let (w, h, hz) = mode;
    let want_w = if w > 0 { w } else { dm.dmPelsWidth };
    let want_h = if h > 0 { h } else { dm.dmPelsHeight };
    let want_hz = if hz > 0 { hz } else { dm.dmDisplayFrequency };
    if (want_w, want_h, want_hz) == (dm.dmPelsWidth, dm.dmPelsHeight, dm.dmDisplayFrequency) {
        return true;
    }
    dm.dmPelsWidth = want_w;
    dm.dmPelsHeight = want_h;
    dm.dmDisplayFrequency = want_hz;
    dm.dmFields = DM_PELSWIDTH | DM_PELSHEIGHT | DM_DISPLAYFREQUENCY;
    let r = unsafe { ChangeDisplaySettingsExW(m.device.as_ptr(), &dm, std::ptr::null_mut(), CDS_FULLSCREEN, std::ptr::null()) };
    if r == DISP_CHANGE_SUCCESSFUL {
        crate::info!("display: {} switched to {want_w}x{want_h} @ {want_hz} Hz", String::from_utf16_lossy(&m.device[..m.device.len() - 1]));
        *SWITCHED.lock() = Some(m.device.clone());
        true
    } else {
        crate::warn!("display: switching to {want_w}x{want_h} @ {want_hz} Hz failed ({r}); staying at the desktop mode");
        false
    }
}

/// Returns a monitor switched for exclusive fullscreen to its desktop mode
/// (any thread; also at exit and after a crash). True if one was switched.
pub fn restore_display() -> bool {
    let dev = SWITCHED.lock().take();
    let Some(dev) = dev else { return false };
    unsafe { ChangeDisplaySettingsExW(dev.as_ptr(), std::ptr::null(), std::ptr::null_mut(), 0, std::ptr::null()) };
    crate::info!("display: desktop mode restored");
    true
}

/// Puts the window into `mode` (ui thread). (No lock is held across calls
/// that send messages: the window procedure takes the same locks.)
unsafe fn apply_mode(hwnd: HWND, mode: DisplayMode) {
    let (was, exclusive) = {
        let d = DISPLAY.lock();
        (d.mode, d.exclusive)
    };
    unsafe {
        if was == DisplayMode::Windowed && mode != DisplayMode::Windowed {
            let mut r = RECT { left: 0, top: 0, right: 0, bottom: 0 };
            GetWindowRect(hwnd, &mut r);
            DISPLAY.lock().windowed = Some(r);
        }
        if was == DisplayMode::Fullscreen && mode != DisplayMode::Fullscreen {
            restore_display();
        }
        let windowed = {
            let mut d = DISPLAY.lock();
            d.mode = mode;
            d.windowed
        };
        match mode {
            DisplayMode::Windowed => {
                SetWindowLongPtrW(hwnd, GWL_STYLE, (WINDOWED_STYLE | WS_VISIBLE) as isize);
                let r = match windowed {
                    Some(r) => r,
                    None => {
                        let m = window_monitor(hwnd).unwrap_or_else(|| find_monitor("primary").expect("a monitor"));
                        let (cw, ch) = windowed_client(&m);
                        let (fw, fh) = frame_for_client(hwnd, cw, ch);
                        let x = m.work.left + ((m.work.right - m.work.left) - fw).max(0) / 2;
                        let y = m.work.top + ((m.work.bottom - m.work.top) - fh).max(0) / 2;
                        RECT { left: x, top: y, right: x + fw, bottom: y + fh }
                    }
                };
                SetWindowPos(hwnd, HWND_NOTOPMOST, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_FRAMECHANGED | SWP_SHOWWINDOW);
            }
            DisplayMode::Borderless | DisplayMode::Fullscreen => {
                let Some(mut m) = window_monitor(hwnd) else { return };
                if mode == DisplayMode::Fullscreen && switch_display(&m, exclusive) {
                    // (The monitor's area changes with its mode.)
                    m = monitor_info(m.handle).unwrap_or(m);
                }
                SetWindowLongPtrW(hwnd, GWL_STYLE, (FULL_STYLE | WS_VISIBLE) as isize);
                let r = m.rect;
                SetWindowPos(hwnd, HWND_TOP, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_FRAMECHANGED | SWP_SHOWWINDOW);
            }
        }
    }
    crate::info!("display: {mode:?}");
    RESIZED.store(true, Ordering::SeqCst);
}

fn mode_name(m: DisplayMode) -> &'static str {
    match m {
        DisplayMode::Windowed => "windowed",
        DisplayMode::Borderless => "borderless",
        DisplayMode::Fullscreen => "fullscreen",
    }
}

/// Alt+Enter / F11: windowed <-> the full-screen mode.
unsafe fn toggle_full(hwnd: HWND) {
    let (cur, full) = {
        let d = DISPLAY.lock();
        (d.mode, d.full)
    };
    let next = if cur == DisplayMode::Windowed { full } else { DisplayMode::Windowed };
    unsafe { apply_mode(hwnd, next) };
    crate::config::persist("display_mode", mode_name(next));
}

/// Keeps a full-screen window covering its monitor (after display changes).
unsafe fn refit(hwnd: HWND) {
    let mode = DISPLAY.lock().mode;
    if mode == DisplayMode::Windowed {
        return;
    }
    unsafe {
        if let Some(m) = window_monitor(hwnd) {
            let r = m.rect;
            SetWindowPos(hwnd, HWND_TOP, r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE);
        }
    }
    RESIZED.store(true, Ordering::SeqCst);
}

/// Records the windowed client size in settings.txt (after a resize by the user).
unsafe fn remember_size(hwnd: HWND) {
    if DISPLAY.lock().mode != DisplayMode::Windowed {
        return;
    }
    let mut r = RECT { left: 0, top: 0, right: 0, bottom: 0 };
    unsafe { GetClientRect(hwnd, &mut r) };
    let (w, h) = (r.right - r.left, r.bottom - r.top);
    if w >= 320 && h >= 180 {
        crate::config::persist("window_width", &w.to_string());
        crate::config::persist("window_height", &h.to_string());
    }
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    if BEHIND.load(Ordering::Relaxed) {
        match msg {
            // Whatever moves it or shows it: it goes behind all others.
            WM_WINDOWPOSCHANGING => {
                // SAFETY: the message's own structure, meant to be changed.
                let p = unsafe { &mut *(lp as *mut WINDOWPOS) };
                p.hwndInsertAfter = HWND_BOTTOM;
                p.flags = p.flags & !SWP_NOZORDER | SWP_NOACTIVATE;
                return 0;
            }
            WM_MOUSEACTIVATE => return MA_NOACTIVATEANDEAT as LRESULT,
            WM_INPUT | WM_KEYDOWN | WM_SYSKEYDOWN | WM_KEYUP | WM_SYSKEYUP | WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN => return 0,
            _ => {}
        }
    }
    match msg {
        WM_CLOSE => {
            CLOSED.store(true, Ordering::SeqCst);
            0
        }
        WM_SIZE => {
            let w = (lp & 0xFFFF) as u32;
            let h = ((lp >> 16) & 0xFFFF) as u32;
            if w > 0 && h > 0 {
                CLIENT_W.store(w, Ordering::Relaxed);
                CLIENT_H.store(h, Ordering::Relaxed);
                RESIZED.store(true, Ordering::SeqCst);
            }
            if CAPTURED.load(Ordering::Relaxed) {
                unsafe { clip(hwnd) };
            }
            0
        }
        WM_MOVE => {
            unsafe { look_at_rate(hwnd, false) };
            if CAPTURED.load(Ordering::Relaxed) {
                unsafe { clip(hwnd) };
            }
            0
        }
        WM_EXITSIZEMOVE => {
            unsafe { remember_size(hwnd) };
            0
        }
        WM_GETMINMAXINFO => {
            let mi = unsafe { &mut *(lp as *mut MINMAXINFO) };
            mi.ptMinTrackSize = POINT { x: 320, y: 200 };
            0
        }
        WM_DPICHANGED => {
            // Windows' suggestion keeps the window's size on the new scale.
            if DISPLAY.lock().mode == DisplayMode::Windowed {
                let r = unsafe { &*(lp as *const RECT) };
                unsafe { SetWindowPos(hwnd, std::ptr::null_mut(), r.left, r.top, r.right - r.left, r.bottom - r.top, SWP_NOZORDER | SWP_NOACTIVATE) };
            } else {
                unsafe { refit(hwnd) };
            }
            0
        }
        // (Logged: any display mode change while the game runs, ours or a
        // driver's - GitHub issue #4 reported one in borderless.)
        WM_DISPLAYCHANGE => {
            let mode = DISPLAY.lock().mode;
            crate::info!("display: the monitor's mode changed to {}x{} ({} bits per pixel) in {}", lp & 0xFFFF, (lp >> 16) & 0xFFFF, wp, mode_name(mode));
            unsafe { refit(hwnd) };
            unsafe { look_at_rate(hwnd, true) };
            unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
        }
        WM_ACTIVATEAPP => {
            // Exclusive fullscreen: the desktop mode while switched away.
            let active = wp != 0;
            away(!active && !BEHIND.load(Ordering::Relaxed));
            if DISPLAY.lock().mode == DisplayMode::Fullscreen {
                if active {
                    unsafe {
                        ShowWindow(hwnd, SW_RESTORE);
                        apply_mode(hwnd, DisplayMode::Fullscreen);
                    }
                } else if restore_display() {
                    unsafe { ShowWindow(hwnd, SW_MINIMIZE) };
                }
            }
            unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
        }
        WM_INPUT => unsafe {
            raw_input(lp);
            DefWindowProcW(hwnd, msg, wp, lp)
        },
        WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN => {
            // The first click captures the mouse; it is not a game input.
            if !CAPTURED.load(Ordering::Relaxed) && crate::input::mouse_capture_enabled() {
                unsafe { capture(hwnd) };
            }
            0
        }
        WM_KEYDOWN | WM_SYSKEYDOWN => {
            let vk = (wp & 0xFF) as u32;
            let alt = (lp >> 29) & 1 != 0;
            let repeat = (lp >> 30) & 1 != 0;
            if vk == RELEASE_KEY.load(Ordering::Relaxed) && CAPTURED.load(Ordering::Relaxed) {
                unsafe { release() };
                return 0;
            }
            // Alt+Enter and F11 switch the display mode (not game input).
            if (vk == VK_RETURN && alt) || vk == VK_F11 {
                if !repeat {
                    unsafe { toggle_full(hwnd) };
                }
                return 0;
            }
            // F10 opens the PC settings (not game input).
            if vk == VK_F10 {
                if !repeat {
                    crate::pc_menu::request_open();
                }
                return 0;
            }
            set_key(wp, lp, true);
            // Alt+F4 still closes the window.
            if msg == WM_SYSKEYDOWN && vk == VK_F4 {
                return unsafe { DefWindowProcW(hwnd, msg, wp, lp) };
            }
            0
        }
        WM_KEYUP | WM_SYSKEYUP => {
            set_key(wp, lp, false);
            0
        }
        // (No menu beep for Alt+key combinations.)
        WM_SYSCHAR => 0,
        WM_APP_DISPLAY => {
            match wp {
                0 => unsafe { toggle_full(hwnd) },
                1 => unsafe { apply_mode(hwnd, DisplayMode::Windowed) },
                2 => unsafe { apply_mode(hwnd, DisplayMode::Borderless) },
                _ => unsafe { apply_mode(hwnd, DisplayMode::Fullscreen) },
            }
            0
        }
        WM_ACTIVATE => {
            if wp & 0xFFFF == 0 {
                unsafe { release() };
                clear_input();
            }
            unsafe { DefWindowProcW(hwnd, msg, wp, lp) }
        }
        WM_KILLFOCUS => {
            unsafe { release() };
            clear_input();
            0
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wp, lp) },
    }
}

/// Another program's window is in front. (Never of a window that lies behind others for a test, or of none.)
static AWAY: AtomicBool = AtomicBool::new(false);
/// The settings for that: 0 no, 1 yes, else not asked yet.
pub static MUTES: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
pub static PAUSES: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
fn set_to(s: &std::sync::atomic::AtomicU8, key: &str) -> bool {
    if s.load(Ordering::Relaxed) > 1 {
        s.store((crate::pc_settings::get(key) == "on") as u8, Ordering::Relaxed);
    }
    s.load(Ordering::Relaxed) == 1
}
pub fn away(is: bool) {
    AWAY.store(is, Ordering::Relaxed);
}
/// No sound now.
pub fn muted() -> bool {
    AWAY.load(Ordering::Relaxed) && set_to(&MUTES, "mute_in_background")
}
/// Holds the game while another window is in front, if that is wanted. The game's main thread asks as it begins a frame, its sound as it hands some over: both wait there on the console too.
pub fn hold_while_away(main: bool) {
    let held = || AWAY.load(Ordering::Relaxed) && set_to(&PAUSES, "pause_in_background") && !CLOSED.load(Ordering::Relaxed);
    if !held() {
        return;
    }
    if main {
        crate::info!("held: another window is in front");
        crate::hle::kernel::time::stand_still(true);
        crate::controllers::quiet();
    }
    while held() {
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    if main {
        crate::hle::kernel::time::stand_still(false);
        crate::info!("held: the game goes on");
    }
}

/// Test runs (`--behind`): the window lies behind all others, is never
/// activated and reads neither mouse nor keyboard.
pub static BEHIND: AtomicBool = AtomicBool::new(false);

/// Creates the window on a dedicated thread (in the display mode of the
/// settings) and waits until it exists.
pub fn create(title: &str) -> Result<&'static Window, String> {
    if let Some(w) = WINDOW.get() {
        return Ok(w);
    }
    let (tx, rx) = std::sync::mpsc::channel::<Result<(isize, isize), String>>();
    let title = title.to_string();
    std::thread::Builder::new()
        .name("ui".into())
        .spawn(move || unsafe {
            crate::log::set_thread_name("ui");
            // (Raw mouse input goes from here into the game camera: handled
            // at once even while the GPU threads, above normal, keep cores
            // busy. The thread waits for messages otherwise.)
            {
                use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
            }
            let s = crate::config::settings();
            {
                let mut d = DISPLAY.lock();
                d.full = if s.display_mode == DisplayMode::Fullscreen { DisplayMode::Fullscreen } else { DisplayMode::Borderless };
                d.exclusive = (s.resolution.map_or(0, |r| r.0), s.resolution.map_or(0, |r| r.1), s.refresh_rate);
            }
            let hinst = GetModuleHandleW(std::ptr::null());
            let class = wide("tlg_window");
            let wc = WNDCLASSEXW {
                cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(wndproc),
                cbClsExtra: 0,
                cbWndExtra: 0,
                hInstance: hinst,
                // (Resource 1, when the executable has an icon.)
                hIcon: LoadIconW(hinst, 1 as _),
                hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
                hbrBackground: GetStockObject(BLACK_BRUSH) as HBRUSH,
                lpszMenuName: std::ptr::null(),
                lpszClassName: class.as_ptr(),
                hIconSm: std::ptr::null_mut(),
            };
            RegisterClassExW(&wc);
            let Some(m) = find_monitor(&s.monitor) else {
                let _ = tx.send(Err("no monitor found".into()));
                return;
            };
            let (cw, ch) = windowed_client(&m);
            let t = wide(&title);
            // Created hidden at the monitor's work area, sized for its DPI below.
            let behind = BEHIND.load(Ordering::Relaxed);
            let hwnd = CreateWindowExW(
                if behind { WS_EX_NOACTIVATE } else { 0 },
                class.as_ptr(),
                t.as_ptr(),
                WINDOWED_STYLE,
                m.work.left,
                m.work.top,
                cw,
                ch,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                hinst,
                std::ptr::null(),
            );
            if hwnd.is_null() {
                let _ = tx.send(Err("CreateWindowExW failed".into()));
                return;
            }
            // Raw mouse input (generic desktop page, mouse usage) for this window.
            let dev = RAWINPUTDEVICE { usUsagePage: 1, usUsage: 2, dwFlags: 0, hwndTarget: hwnd };
            if !behind && RegisterRawInputDevices(&dev, 1, std::mem::size_of::<RAWINPUTDEVICE>() as u32) == 0 {
                crate::warn!("raw mouse input unavailable: mouse look disabled");
            }
            let (fw, fh) = frame_for_client(hwnd, cw, ch);
            let x = m.work.left + ((m.work.right - m.work.left) - fw).max(0) / 2;
            let y = m.work.top + ((m.work.bottom - m.work.top) - fh).max(0) / 2;
            SetWindowPos(hwnd, std::ptr::null_mut(), x, y, fw, fh, SWP_NOZORDER | SWP_NOACTIVATE);
            DISPLAY.lock().windowed = Some(RECT { left: x, top: y, right: x + fw, bottom: y + fh });
            crate::info!(
                "display: monitor {} ({}x{}, DPI {}), windowed client {cw}x{ch}",
                String::from_utf16_lossy(&m.device[..m.device.len() - 1]),
                m.rect.right - m.rect.left,
                m.rect.bottom - m.rect.top,
                GetDpiForWindow(hwnd)
            );
            apply_mode(hwnd, if behind { DisplayMode::Windowed } else { s.display_mode });
            let mut r = RECT { left: 0, top: 0, right: 0, bottom: 0 };
            GetClientRect(hwnd, &mut r);
            CLIENT_W.store((r.right - r.left).max(1) as u32, Ordering::Relaxed);
            CLIENT_H.store((r.bottom - r.top).max(1) as u32, Ordering::Relaxed);
            if behind {
                ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            } else {
                ShowWindow(hwnd, SW_SHOW);
                SetForegroundWindow(hwnd);
            }
            look_at_rate(hwnd, true);
            let _ = tx.send(Ok((hwnd as isize, hinst as isize)));
            let mut msg: MSG = std::mem::zeroed();
            while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        })
        .map_err(|e| format!("ui thread: {e}"))?;
    let (hwnd, hinstance) = rx.recv().map_err(|e| format!("ui thread died: {e}"))??;
    WINDOW.set(Window { hwnd, hinstance }).ok();
    Ok(WINDOW.get().unwrap())
}
