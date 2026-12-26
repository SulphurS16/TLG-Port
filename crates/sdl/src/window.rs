//! The window, the displays it can be on, and what keyboard and mouse do in it. A window belongs to one thread, on macOS the program's first one: there it is made,
//! changed and its events are waited for. Other threads wake that one (`Waker`).

use super::{P, S, Sdl, c, text};
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

const VIDEO: u32 = 0x20;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RawRect {
    x: c_int,
    y: c_int,
    w: c_int,
    h: c_int,
}

/// SDL_DisplayMode.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RawMode {
    display: u32,
    format: u32,
    w: c_int,
    h: c_int,
    density: f32,
    rate: f32,
    numerator: c_int,
    denominator: c_int,
    own: *mut c_void,
}

/// SDL_Event: its kind, and the rest by the kind.
#[repr(C, align(8))]
pub(crate) struct RawEvent {
    kind: u32,
    _reserved: u32,
    time: u64,
    rest: [u8; 112],
}
impl RawEvent {
    /// A member so many bytes after the time.
    fn at<T: Copy>(&self, o: usize) -> T {
        assert!(o + std::mem::size_of::<T>() <= 112);
        // SAFETY: inside the event; plain numbers.
        unsafe { (self.rest.as_ptr().add(o) as *const T).read_unaligned() }
    }
}

/// Pixels of the picture area, from its left upper corner.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// The player wants it closed.
    Close,
    /// Its picture's new size in pixels.
    Size(u32, u32),
    /// It is in front now and gets the keys, or no longer.
    Focus(bool),
    Minimized(bool),
    /// A key by where it sits (`keys`: the names of a US keyboard).
    Key { key: u16, down: bool, again: bool },
    /// What was typed, once `text` is on.
    Text(String),
    /// What an input method is putting together (Japanese, Chinese, ...), and the part of it being worked on.
    Composing { text: String, from: i32, letters: i32 },
    Pointer { x: f32, y: f32 },
    /// 1 left, 2 middle, 3 right, 4 and 5 at the side.
    Button { button: u8, down: bool, x: f32, y: f32 },
    /// Whole notches to the right and away from the player.
    Wheel { x: i32, y: i32 },
    /// A display came, went or changed, or the window went to another one.
    Displays,
    /// The player's keyboard has another layout.
    Layout,
    /// The display's HDR was switched on or off, or its white is another now (`light`).
    Light,
    /// Another thread asked for attention.
    Woken,
}

/// How the window is shown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// With a frame, its picture of this size.
    Window { size: (u32, u32) },
    /// Over its whole display, which stays as it is.
    Borderless,
    /// The display is the game's alone, at this size and rate, or those nearest to them that it has (none: as it is).
    Fullscreen { size: Option<(u32, u32)>, rate: Option<f32> },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mode {
    pub size: (u32, u32),
    /// Pictures a second.
    pub rate: f32,
}

#[derive(Clone, Debug)]
pub struct Display {
    pub id: u32,
    pub name: String,
    pub primary: bool,
    /// Where it is on the desktop.
    pub at: (i32, i32),
    pub size: (u32, u32),
    /// As the desktop has it, and as it is now.
    pub desktop: Mode,
    pub now: Mode,
    /// What it can show, the largest and fastest first.
    pub modes: Vec<Mode>,
}

/// The displays by name; of several of one name the second is "name (2)".
pub fn names(all: &[Display]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for d in all {
        let name = if d.name.trim().is_empty() { "Display".to_string() } else { d.name.trim().to_string() };
        let n = all[..out.len()].iter().filter(|o| o.name == d.name).count();
        out.push(if n == 0 { name } else { format!("{name} ({})", n + 1) });
    }
    out
}

pub struct Options<'a> {
    pub title: &'a str,
    pub size: (u32, u32),
    /// For tests on a PC somebody is using: never in front, never active, not on the taskbar. (What puts it behind the others is the system's own: `raw`.)
    pub quiet: bool,
    pub on_top: bool,
    /// For pictures the processor makes (`Window::picture`): no graphics driver is needed, and it stays as large as it is. Else for Vulkan's.
    pub plain: bool,
}

pub struct Window {
    sdl: &'static Sdl,
    raw: P,
    /// Pixels for one of the desktop's own units (1 but on macOS and Wayland).
    density: std::cell::Cell<f32>,
}

/// Wakes the window's thread from any other (`Event::Woken`).
#[derive(Clone, Copy)]
pub struct Waker(&'static Sdl);
impl Waker {
    pub fn wake(&self) {
        let mut e = RawEvent { kind: USER, _reserved: 0, time: 0, rest: [0; 112] };
        // SAFETY: an event of the kind left to programs; SDL copies it. Allowed on every thread.
        unsafe { (self.0.api.PushEvent)(&mut e) };
    }
}
const USER: u32 = 0x8000;

/// What a test has somebody do in the window: put among SDL's own events, so it goes every way a real one goes but the system's.
#[derive(Clone, Debug)]
pub enum Pretend {
    Key { key: u16, down: bool },
    Text(String),
    Composing(String),
    /// Where the pointer is now and how far the mouse went.
    Motion { x: f32, y: f32, dx: f32, dy: f32 },
    Button { button: u8, down: bool, x: f32, y: f32 },
    Wheel(i32),
    Focus(bool),
    Close,
}
impl Waker {
    pub fn pretend(&self, what: &Pretend) {
        let mut e = RawEvent { kind: 0, _reserved: 0, time: 0, rest: [0; 112] };
        let mut put = |o: usize, b: &[u8]| e.rest[o..o + b.len()].copy_from_slice(b);
        // (A text's letters have to stay until it is read, whenever that is: a test's few are left there.)
        let letters = |t: &str| (c(t).into_raw() as usize).to_ne_bytes();
        let kind = match what {
            Pretend::Key { key, down } => {
                put(8, &(*key as u32).to_ne_bytes());
                put(20, &[*down as u8]);
                if *down { 0x300 } else { 0x301 }
            }
            Pretend::Text(t) => {
                put(8, &letters(t));
                0x303
            }
            Pretend::Composing(t) => {
                put(8, &letters(t));
                put(20, &(t.chars().count() as i32).to_ne_bytes());
                0x302
            }
            Pretend::Motion { x, y, dx, dy } => {
                for (o, v) in [(12, x), (16, y), (20, dx), (24, dy)] {
                    put(o, &v.to_ne_bytes());
                }
                0x400
            }
            Pretend::Button { button, down, x, y } => {
                put(8, &[*button, *down as u8, 1]);
                put(12, &x.to_ne_bytes());
                put(16, &y.to_ne_bytes());
                if *down { 0x401 } else { 0x402 }
            }
            Pretend::Wheel(n) => {
                put(32, &n.to_ne_bytes());
                0x403
            }
            Pretend::Focus(on) => if *on { 0x20E } else { 0x20F },
            Pretend::Close => 0x210,
        };
        e.kind = kind;
        // SAFETY: an event as SDL makes them itself; it copies it. Allowed on every thread.
        unsafe { (self.0.api.PushEvent)(&mut e) };
    }
}

type Motion = Box<dyn Fn(f32, f32) + Send + Sync>;
static MOTION: OnceLock<Motion> = OnceLock::new();

/// Sees every event as it comes in, on the thread it comes in on: the mouse's own way doesn't wait for anybody.
unsafe extern "C" fn watch(_: P, e: *mut RawEvent) -> bool {
    // SAFETY: SDL's event for the time of the call.
    let e = unsafe { &*e };
    if e.kind == 0x400 {
        if let Some(f) = MOTION.get() {
            f(e.at(20), e.at(24));
        }
    }
    true
}

impl Window {
    /// Opens it, not shown yet. `motion` gets the way of the mouse, on any thread, as the mouse says it: no acceleration, nothing added (while `hold` is on; else the pointer's).
    pub fn open(sdl: &'static Sdl, o: &Options, motion: impl Fn(f32, f32) + Send + Sync + 'static) -> Result<Window, String> {
        for (n, v) in [
            ("SDL_MOUSE_RELATIVE_SYSTEM_SCALE", "0"),
            ("SDL_MOUSE_RELATIVE_MODE_CENTER", "1"),
            ("SDL_MOUSE_AUTO_CAPTURE", "0"),
            ("SDL_QUIT_ON_LAST_WINDOW_CLOSE", "0"),
            ("SDL_NO_SIGNAL_HANDLERS", "1"),
            ("SDL_WINDOW_ACTIVATE_WHEN_SHOWN", if o.quiet { "0" } else { "1" }),
            ("SDL_WINDOW_ACTIVATE_WHEN_RAISED", if o.quiet { "0" } else { "1" }),
        ] {
            sdl.hint(n, v);
        }
        sdl.start_video()?;
        let _ = MOTION.set(Box::new(motion));
        let a = &sdl.api;
        // SAFETY: the properties of one window, made, read and gone here.
        let raw = unsafe {
            (a.AddEventWatch)(watch, std::ptr::null_mut());
            let p = (a.CreateProperties)();
            (a.SetStringProperty)(p, c("SDL.window.create.title").as_ptr(), c(o.title).as_ptr());
            for (n, v) in [("width", o.size.0 as i64), ("height", o.size.1 as i64), ("x", CENTRED), ("y", CENTRED)] {
                (a.SetNumberProperty)(p, c(&format!("SDL.window.create.{n}")).as_ptr(), v);
            }
            for (n, v) in [("hidden", true), ("vulkan", !o.plain), ("resizable", !o.plain), ("high_pixel_density", true), ("focusable", !o.quiet), ("utility", o.quiet), ("always_on_top", o.on_top && !o.quiet)] {
                (a.SetBooleanProperty)(p, c(&format!("SDL.window.create.{n}")).as_ptr(), v);
            }
            let w = (a.CreateWindowWithProperties)(p);
            (a.DestroyProperties)(p);
            w
        };
        if raw.is_null() {
            return Err(sdl.error());
        }
        let w = Window { sdl, raw, density: std::cell::Cell::new(1.0) };
        w.pixels();
        Ok(w)
    }
    pub fn show(&self) {
        // SAFETY: this window, on its thread.
        unsafe { (self.sdl.api.ShowWindow)(self.raw) };
    }
    pub fn hide(&self) {
        // SAFETY: as above.
        unsafe { (self.sdl.api.HideWindow)(self.raw) };
    }
    /// Shown again, and in front.
    pub fn raise(&self) {
        // SAFETY: as above.
        unsafe {
            (self.sdl.api.ShowWindow)(self.raw);
            (self.sdl.api.RestoreWindow)(self.raw);
            (self.sdl.api.RaiseWindow)(self.raw);
        }
    }
    /// It gets no smaller than this (pixels).
    pub fn at_least(&self, w: u32, h: u32) {
        let d = self.density.get();
        // SAFETY: as above.
        unsafe { (self.sdl.api.SetWindowMinimumSize)(self.raw, (w as f32 / d) as c_int, (h as f32 / d) as c_int) };
    }
    /// Its picture's size from now on (pixels), in the middle of its display.
    pub fn resize(&self, w: u32, h: u32) {
        let d = self.density.get();
        // SAFETY: as above.
        unsafe {
            (self.sdl.api.SetWindowSize)(self.raw, (w as f32 / d).round() as c_int, (h as f32 / d).round() as c_int);
            let centre = CENTRED as c_int | (self.sdl.api.GetDisplayForWindow)(self.raw) as c_int;
            (self.sdl.api.SetWindowPosition)(self.raw, centre, centre);
        }
    }
    /// Shows a picture as large as the window's own (`pixels`): red, green, blue, alpha a pixel, rows from the top.
    pub fn picture(&self, px: &[u8], w: u32, h: u32) -> bool {
        let a = &self.sdl.api;
        // SAFETY: SDL reads the picture and copies it to the window's own while this runs.
        self.surface_of(px, w, h, |s| unsafe {
            let to = (a.GetWindowSurface)(self.raw);
            !to.is_null() && (a.BlitSurface)(s, std::ptr::null(), to, std::ptr::null()) && (a.UpdateWindowSurface)(self.raw)
        })
    }
    /// The picture on its title bar and the taskbar.
    pub fn icon(&self, px: &[u8], w: u32, h: u32) -> bool {
        // SAFETY: SDL keeps a copy of its own.
        self.surface_of(px, w, h, |s| unsafe { (self.sdl.api.SetWindowIcon)(self.raw, s) })
    }
    fn surface_of(&self, px: &[u8], w: u32, h: u32, f: impl FnOnce(P) -> bool) -> bool {
        assert!(px.len() >= w as usize * h as usize * 4);
        // (SDL_PIXELFORMAT_ABGR8888: the bytes red, green, blue, alpha on processors that put the low byte first.)
        const RGBA: u32 = 0x1676_2004;
        // SAFETY: the pixels outlive the surface, which is gone before this returns.
        unsafe {
            let s = (self.sdl.api.CreateSurfaceFrom)(w as c_int, h as c_int, RGBA, px.as_ptr() as *const c_void, w as c_int * 4);
            if s.is_null() {
                return false;
            }
            let done = f(s);
            (self.sdl.api.DestroySurface)(s);
            done
        }
    }
    pub fn waker(&self) -> Waker {
        Waker(self.sdl)
    }
    /// The system's own handle for it: Windows' HWND (elsewhere 0).
    pub fn raw(&self) -> usize {
        let a = &self.sdl.api;
        // SAFETY: this window, on its thread.
        unsafe { (a.GetPointerProperty)((a.GetWindowProperties)(self.raw), c("SDL.window.win32.hwnd").as_ptr(), std::ptr::null_mut()) as usize }
    }
    /// The picture area's size in pixels.
    pub fn pixels(&self) -> (u32, u32) {
        let (mut w, mut h, mut pw, mut ph) = (0, 0, 0, 0);
        // SAFETY: as above.
        unsafe {
            (self.sdl.api.GetWindowSize)(self.raw, &mut w, &mut h);
            (self.sdl.api.GetWindowSizeInPixels)(self.raw, &mut pw, &mut ph);
        }
        if w > 0 && pw > 0 {
            self.density.set(pw as f32 / w as f32);
        }
        (pw.max(0) as u32, ph.max(0) as u32)
    }
    /// A surface to draw on for this instance of Vulkan (its handle's number, and the surface's).
    pub fn surface(&self, instance: u64) -> Result<u64, String> {
        let mut s = 0u64;
        // SAFETY: a live instance is the caller's to give; made with the same system library of Vulkan's that SDL takes.
        if unsafe { (self.sdl.api.Vulkan_CreateSurface)(self.raw, instance as *mut c_void, std::ptr::null(), &mut s) } { Ok(s) } else { Err(self.sdl.error()) }
    }

    /// Shows it like that, on this display (None: the one it is on).
    pub fn shape(&self, display: Option<u32>, shape: &Shape) -> Result<(), String> {
        let a = &self.sdl.api;
        // SAFETY: this window, on its thread; a mode SDL has filled in.
        unsafe {
            let at = display.unwrap_or_else(|| (a.GetDisplayForWindow)(self.raw));
            let centre = CENTRED as c_int | at as c_int;
            let full = (a.GetWindowFlags)(self.raw) & 1 != 0;
            let there = (a.GetDisplayForWindow)(self.raw) == at;
            match *shape {
                Shape::Window { size } => {
                    if full {
                        (a.SetWindowFullscreen)(self.raw, false);
                        (a.SyncWindow)(self.raw);
                    }
                    let d = self.density.get();
                    (a.SetWindowSize)(self.raw, (size.0 as f32 / d).round() as c_int, (size.1 as f32 / d).round() as c_int);
                    (a.SetWindowPosition)(self.raw, centre, centre);
                }
                Shape::Borderless | Shape::Fullscreen { .. } => {
                    let mut m: RawMode = std::mem::zeroed();
                    let mut exclusive = false;
                    if let Shape::Fullscreen { size, rate } = *shape {
                        let now = (a.GetDesktopDisplayMode)(at);
                        if now.is_null() {
                            return Err(self.sdl.error());
                        }
                        let now = *now;
                        let (w, h) = size.map_or((now.w, now.h), |s| (s.0 as c_int, s.1 as c_int));
                        exclusive = (a.GetClosestFullscreenDisplayMode)(at, w, h, rate.unwrap_or(if (w, h) == (now.w, now.h) { now.rate } else { 0.0 }), true, &mut m);
                        if !exclusive {
                            // (Nothing as large as that: what the desktop has.)
                            exclusive = (a.GetClosestFullscreenDisplayMode)(at, now.w, now.h, rate.unwrap_or(now.rate), true, &mut m);
                        }
                    }
                    if full && !there {
                        (a.SetWindowFullscreen)(self.raw, false);
                        (a.SyncWindow)(self.raw);
                    }
                    if !there {
                        (a.SetWindowPosition)(self.raw, centre, centre);
                        (a.SyncWindow)(self.raw);
                    }
                    if !(a.SetWindowFullscreenMode)(self.raw, if exclusive { &m } else { std::ptr::null() }) || !(a.SetWindowFullscreen)(self.raw, true) {
                        return Err(self.sdl.error());
                    }
                }
            }
            (a.SyncWindow)(self.raw);
        }
        self.pixels();
        Ok(())
    }
    /// The display it is on.
    pub fn display(&self) -> u32 {
        // SAFETY: this window, on its thread.
        unsafe { (self.sdl.api.GetDisplayForWindow)(self.raw) }
    }
    pub fn full(&self) -> bool {
        // SAFETY: as above.
        unsafe { (self.sdl.api.GetWindowFlags)(self.raw) & 1 != 0 }
    }
    /// Where its display is in HDR now: how bright the system shows ordinary white there (nits), and how much brighter the display can go (times that).
    /// None: it is not, whatever the graphics driver offers.
    pub fn light(&self) -> Option<(f32, f32)> {
        let a = &self.sdl.api;
        // SAFETY: this window, on its thread; its properties are SDL's to keep.
        unsafe {
            let p = (a.GetWindowProperties)(self.raw);
            if !(a.GetBooleanProperty)(p, c("SDL.window.HDR_enabled").as_ptr(), false) {
                return None;
            }
            // (In units of 80 nits.)
            let white = (a.GetFloatProperty)(p, c("SDL.window.SDR_white_level").as_ptr(), 1.0) * 80.0;
            Some((white.clamp(40.0, 1000.0), (a.GetFloatProperty)(p, c("SDL.window.HDR_headroom").as_ptr(), 1.0).max(1.0)))
        }
    }
    /// How large the desktop wants things (1.5 for 150 %).
    pub fn scale(&self) -> f32 {
        // SAFETY: as above.
        unsafe { (self.sdl.api.GetWindowDisplayScale)(self.raw) }.max(1.0)
    }

    /// The mouse is the game's: no pointer, its way goes to `motion` raw, and it doesn't leave the window.
    pub fn hold(&self, on: bool) {
        // SAFETY: as above.
        unsafe { (self.sdl.api.SetWindowRelativeMouseMode)(self.raw, on) };
    }
    /// The pointer stays inside the window.
    pub fn keep(&self, on: bool) {
        // SAFETY: as above.
        unsafe { (self.sdl.api.SetWindowMouseGrab)(self.raw, on) };
    }
    /// The pointer is seen over the window, or not.
    pub fn pointer(&self, seen: bool) {
        // SAFETY: the window's thread.
        unsafe { if seen { (self.sdl.api.ShowCursor)() } else { (self.sdl.api.HideCursor)() } };
    }
    /// Puts the pointer there (pixels).
    pub fn put_pointer(&self, x: f32, y: f32) {
        let d = self.density.get();
        // SAFETY: as above.
        unsafe { (self.sdl.api.WarpMouseInWindow)(self.raw, x / d, y / d) };
    }
    /// Keys are text from now on (`Event::Text`), written at this place (pixels: x, y, width, height) for the list an input method shows; None: no longer.
    pub fn text(&self, at: Option<(i32, i32, i32, i32)>) {
        let (a, d) = (&self.sdl.api, self.density.get());
        // SAFETY: as above.
        unsafe {
            match at {
                Some((x, y, w, h)) => {
                    let s = |v: i32| (v as f32 / d) as c_int;
                    (a.SetTextInputArea)(self.raw, &RawRect { x: s(x), y: s(y), w: s(w), h: s(h) }, 0);
                    (a.StartTextInput)(self.raw)
                }
                None => (a.StopTextInput)(self.raw),
            };
        }
    }

    /// Waits for what happens next, so many milliseconds at most.
    pub fn next(&self, wait: i32) -> Option<Event> {
        let end = std::time::Instant::now() + std::time::Duration::from_millis(wait.max(0) as u64);
        loop {
            let mut e = RawEvent { kind: 0, _reserved: 0, time: 0, rest: [0; 112] };
            let left = end.saturating_duration_since(std::time::Instant::now()).as_millis() as i32;
            // SAFETY: room for one event, on the window's thread.
            if !unsafe { if wait <= 0 { (self.sdl.api.PollEvent)(&mut e) } else { (self.sdl.api.WaitEventTimeout)(&mut e, left) } } {
                return None;
            }
            if let Some(v) = self.event(&e) {
                return Some(v);
            }
        }
    }

    fn event(&self, e: &RawEvent) -> Option<Event> {
        let d = self.density.get();
        Some(match e.kind {
            0x100 | 0x210 => Event::Close,
            0x151..=0x158 | 0x213 | 0x214 => Event::Displays,
            0x207 => {
                let (w, h) = self.pixels();
                Event::Size(w, h)
            }
            0x209 => Event::Minimized(true),
            0x20A | 0x20B => Event::Minimized(false),
            0x20E => Event::Focus(true),
            0x20F => Event::Focus(false),
            0x21A => Event::Light,
            0x300 | 0x301 => Event::Key { key: e.at::<u32>(8) as u16, down: e.kind == 0x300, again: e.at::<u8>(21) != 0 },
            // SAFETY: SDL's own text, there until the events after the next wait.
            0x302 => Event::Composing { text: unsafe { text(e.at::<S>(8)) }, from: e.at(16), letters: e.at(20) },
            0x303 => Event::Text(unsafe { text(e.at::<S>(8)) }),
            0x304 => Event::Layout,
            0x400 => Event::Pointer { x: e.at::<f32>(12) * d, y: e.at::<f32>(16) * d },
            0x401 | 0x402 => Event::Button { button: e.at(8), down: e.kind == 0x401, x: e.at::<f32>(12) * d, y: e.at::<f32>(16) * d },
            0x403 => {
                let turned = if e.at::<u32>(16) == 1 { -1 } else { 1 };
                match (e.at::<i32>(28) * turned, e.at::<i32>(32) * turned) {
                    (0, 0) => return None,
                    (x, y) => Event::Wheel { x, y },
                }
            }
            USER => Event::Woken,
            _ => return None,
        })
    }
}

/// SDL_WINDOWPOS_CENTERED: in the middle of the display whose number is added.
const CENTRED: i64 = 0x2FFF_0000;

impl Sdl {
    /// Starts what windows and displays need, on the thread that will have the window.
    pub fn start_video(&self) -> Result<(), String> {
        self.start(VIDEO)
    }
    /// The displays there are. (On the window's thread, after `start_video`.)
    pub fn displays(&self) -> Vec<Display> {
        let a = &self.api;
        let mode = |m: &RawMode| Mode { size: ((m.w as f32 * m.density.max(1.0)).round() as u32, (m.h as f32 * m.density.max(1.0)).round() as u32), rate: m.rate };
        // SAFETY: SDL's own lists and records, read at once; those it gives away are freed.
        unsafe {
            let mut n = 0;
            let l = (a.GetDisplays)(&mut n);
            let first = (a.GetPrimaryDisplay)();
            self.list(l, n)
                .into_iter()
                .filter_map(|id| {
                    let (desktop, now) = ((a.GetDesktopDisplayMode)(id), (a.GetCurrentDisplayMode)(id));
                    let mut r = RawRect::default();
                    if desktop.is_null() || !(a.GetDisplayBounds)(id, &mut r) {
                        return None;
                    }
                    let desktop = mode(&*desktop);
                    let mut k = 0;
                    let l = (a.GetFullscreenDisplayModes)(id, &mut k);
                    let mut modes: Vec<Mode> = if l.is_null() { vec![] } else { std::slice::from_raw_parts(l, k.max(0) as usize).iter().filter(|m| !m.is_null()).map(|m| mode(&**m)).collect() };
                    (a.free)(l as P);
                    modes.dedup_by(|a, b| a.size == b.size && (a.rate - b.rate).abs() < 0.01);
                    Some(Display { id, name: text((a.GetDisplayName)(id)), primary: id == first, at: (r.x, r.y), size: desktop.size, desktop, now: if now.is_null() { desktop } else { mode(&*now) }, modes })
                })
                .collect()
        }
    }
    /// The name of a key on the player's own keyboard: A for the key a US keyboard calls Q on a French one. (On the window's thread.)
    pub fn key_name(&self, key: u16) -> String {
        // SAFETY: SDL's own text.
        unsafe { text((self.api.GetKeyName)((self.api.GetKeyFromScancode)(key as c_int, 0, false))) }
    }
    /// No screen saver and no sleep while the program runs.
    pub fn stay_awake(&self) {
        // SAFETY: the window's thread.
        unsafe { (self.api.DisableScreenSaver)() };
    }
    /// A box of the system's with a text, until the player has read it. (Before there is a picture to show it in.)
    pub fn say(&self, title: &str, t: &str, wrong: bool) -> bool {
        let (title, t) = (c(title), c(t));
        // SAFETY: two texts ending in 0, no window.
        unsafe { (self.api.ShowSimpleMessageBox)(if wrong { 0x10 } else { 0x40 }, title.as_ptr(), t.as_ptr(), std::ptr::null_mut()) }
    }

    /// A box of the system's with a text and buttons, left to right, the first one Enter's and the last one Escape's: which was pressed
    /// (None: closed, or no box could be shown). (Before there is a picture to show it in.)
    pub fn choose(&self, title: &str, t: &str, buttons: &[&str], wrong: bool) -> Option<usize> {
        let (title, t) = (c(title), c(t));
        let texts: Vec<_> = buttons.iter().map(|b| c(b)).collect();
        let last = texts.len().saturating_sub(1);
        let raw: Vec<RawButton> = texts.iter().enumerate().map(|(i, b)| RawButton { flags: if i == 0 { 1 } else { 0 } | if i == last { 2 } else { 0 }, id: i as c_int, text: b.as_ptr() }).collect();
        let data = RawBox { flags: if wrong { 0x10 } else { 0x40 } | 0x80, window: std::ptr::null_mut(), title: title.as_ptr(), message: t.as_ptr(), buttons: raw.len() as c_int, button: raw.as_ptr(), colours: std::ptr::null() };
        let mut pressed: c_int = -1;
        // SAFETY: the box's description and its texts live until the call returns; no window.
        let shown = unsafe { (self.api.ShowMessageBox)(&data, &mut pressed) };
        (shown && pressed >= 0).then_some(pressed as usize)
    }

    /// A folder picked in the system's own dialog without a window of ours (None: none picked): waits for the answer, keeping SDL's events
    /// going meanwhile. On the thread that started SDL's video.
    pub fn pick_folder_alone(&self, start: Option<&std::path::Path>) -> Option<std::path::PathBuf> {
        type Answer = std::sync::mpsc::Sender<Option<std::path::PathBuf>>;
        unsafe extern "C" fn picked(user: P, files: *const S, _: c_int) {
            // SAFETY: the box given below, once; a list of texts that ends with a null, or none at all.
            unsafe {
                let to = Box::from_raw(user as *mut Answer);
                let first = if files.is_null() { std::ptr::null() } else { *files };
                let _ = to.send(if first.is_null() { None } else { Some(std::path::PathBuf::from(text(first))) });
            }
        }
        let (to, from) = std::sync::mpsc::channel();
        let start = start.and_then(|p| p.to_str()).map(c);
        // SAFETY: no window; the answer's box is given away.
        unsafe { (self.api.ShowOpenFolderDialog)(picked, Box::into_raw(Box::new(to)) as P, std::ptr::null_mut(), start.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()), false) };
        let mut e = std::mem::MaybeUninit::<RawEvent>::zeroed();
        loop {
            if let Ok(answer) = from.try_recv() {
                return answer;
            }
            // SAFETY: room for one event, which is let go.
            unsafe { (self.api.WaitEventTimeout)(e.as_mut_ptr(), 50) };
        }
    }
}

/// SDL's description of a box with buttons (`SDL_MessageBoxData`), and of a button (`SDL_MessageBoxButtonData`).
#[repr(C)]
pub struct RawBox {
    flags: u32,
    window: P,
    title: S,
    message: S,
    buttons: c_int,
    button: *const RawButton,
    colours: *const c_void,
}
#[repr(C)]
struct RawButton {
    flags: u32,
    id: c_int,
    text: S,
}
const _: () = assert!(std::mem::size_of::<RawBox>() == 56 && std::mem::size_of::<RawButton>() == 16);

impl Window {
    /// Has the player pick a folder in the system's own dialog; the answer (None: none picked) comes on some other thread.
    pub fn pick_folder(&self, start: Option<&std::path::Path>, done: impl FnOnce(Option<std::path::PathBuf>) + Send + 'static) {
        type Done = Box<dyn FnOnce(Option<std::path::PathBuf>) + Send>;
        unsafe extern "C" fn picked(user: P, files: *const S, _: c_int) {
            // SAFETY: the box given below, once; a list of texts that ends with a null, or none at all.
            unsafe {
                let done = Box::from_raw(user as *mut Done);
                let first = if files.is_null() { std::ptr::null() } else { *files };
                done(if first.is_null() { None } else { Some(std::path::PathBuf::from(text(first))) });
            }
        }
        let done: Box<Done> = Box::new(Box::new(done));
        let start = start.and_then(|p| p.to_str()).map(c);
        // SAFETY: this window, on its thread; the answer's box is given away.
        unsafe { (self.sdl.api.ShowOpenFolderDialog)(picked, Box::into_raw(done) as P, self.raw, start.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()), false) };
    }
}

/// Keys by where they sit, as `Event::Key` gives them (SDL's scancodes, which are USB's): the names of a US keyboard.
pub mod keys {
    pub const A: u16 = 4; // ..Z = 29
    pub const N1: u16 = 30; // ..9 = 38
    pub const N0: u16 = 39;
    pub const ENTER: u16 = 40;
    pub const ESCAPE: u16 = 41;
    pub const BACKSPACE: u16 = 42;
    pub const TAB: u16 = 43;
    pub const SPACE: u16 = 44;
    pub const RIGHT: u16 = 79;
    pub const LEFT: u16 = 80;
    pub const DOWN: u16 = 81;
    pub const UP: u16 = 82;
    pub const HOME: u16 = 74;
    pub const DELETE: u16 = 76;
    pub const END: u16 = 77;
    pub const ENTER2: u16 = 88;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn displays_of_one_name_are_told_apart() {
        let m = Mode { size: (1, 1), rate: 60.0 };
        let d = |name: &str| Display { id: 1, name: name.into(), primary: false, at: (0, 0), size: (1, 1), desktop: m, now: m, modes: vec![] };
        assert_eq!(names(&[d("A"), d("B"), d("A"), d("")]), ["A", "B", "A (2)", "Display"]);
    }
}
