//! The finished picture's way into the window, and pictures of it for tests. It is copied into one of the window's images on the thread for frames (`super::frames`), and shown on
//! one of its own (`super::showing`), so that a window that takes no images holds up nothing but itself.

use super::layer::Layer;
use super::patch::{rd, wr};
use super::{device, log};
use crate::config::{DisplayMode, Filter, Hdr, VSync};
use crate::window;
use frame::{BufferDesc, Cpu, Resource};
use gpu::{Access, Next, Present, Presented, Region, Swapchain};
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::*};
use std::time::{Duration, Instant};

struct Screen {
    chain: Swapchain,
    /// The window changed: its images are made anew before the next picture.
    stale: bool,
    /// The display takes no pictures now (it sleeps, the PC is locked, the window is minimized): frames go on unseen until it does again.
    asleep: bool,
    trouble: Trouble,
    /// How often its images were made: one taken before that is gone.
    made: u32,
    /// What draws a picture into them where a copy won't do, and the small picture over it (with its number).
    draws: Option<screen::Screen>,
    badge: Option<(u64, Arc<Resource>)>,
}
/// How long a frame waits for an image of the window's before that is so.
const PATIENCE: Duration = Duration::from_millis(150);

/// Pictures the window refused, one after another. That isn't the card's end: a driver said for 24 s that the device was lost, to a window
/// that had the screen for itself, and the card worked on all the while (a player of another port). A device that is really
/// lost shows when something is handed to it.
#[derive(Default)]
struct Trouble {
    row: u32,
    since: Option<Instant>,
    tries: u32,
    next: Option<Instant>,
}
/// How long the window may take nothing before the game ends with a message.
const FOR_GOOD: Duration = Duration::from_secs(120);

static SCREEN: Mutex<Option<Screen>> = Mutex::new(None);

/// Opens the game's window and gets ready to show pictures in it.
pub fn open(title: &str) -> Result<(), String> {
    let w = window::create(title)?;
    let g = device().gpu;
    g.alone_on_screen.store(window::current_mode() == DisplayMode::Fullscreen, Relaxed);
    let chain = g.swapchain(g.surface_of(w.hinstance, w.hwnd)?, size(), mode(), false, false)?;
    COULD.store(chain.wide, Relaxed);
    super::latency::window(chain.latency());
    *SCREEN.lock() = Some(Screen { chain, stale: false, asleep: false, trouble: Trouble::default(), made: 0, draws: None, badge: None });
    if could_hdr() {
        // (Whether the display is set to HDR can change at any time, and asking takes a while.)
        let watch = || loop {
            let d = window::display_hdr();
            look_up_white(d.as_ref().filter(|d| d.enabled).map(|d| d.sdr_white));
            WANTED.store(match std::env::var("TLG_HDR").as_deref() {
                Ok("force") => true,
                Ok("off") => false,
                _ => hdr_setting() != Hdr::Off && d.is_some_and(|d| d.enabled),
            }, Relaxed);
            std::thread::sleep(std::time::Duration::from_secs(1));
        };
        std::thread::Builder::new().name("display".into()).spawn(watch).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// The window could take HDR pictures. The game asks once, at its start, and has buffers of ten bits from then on.
static COULD: AtomicBool = AtomicBool::new(false);
/// HDR by the setting and by what the display is set to now.
static WANTED: AtomicBool = AtomicBool::new(false);

/// (`TLG_HDR_GAME=force`: whatever the window takes, for tests. Its pictures are then only right in files. `raw`: these hold HDR10's numbers as they are.)
fn forced_hdr() -> bool {
    std::env::var("TLG_HDR_GAME").is_ok_and(|v| v == "force" || v == "raw")
}
pub fn could_hdr() -> bool {
    COULD.load(Relaxed) || forced_hdr()
}

/// The game's own HDR mode: whether it could be on, is wanted, and is in force. A frame that finds the last two unlike switches by itself.
const HDR: u64 = 0x18A50;

/// Before a frame: the mode that is wanted now. After it: whether its picture is an HDR one.
pub fn steer_hdr(renderer: u64) {
    // SAFETY: three of the engine's bytes, looked at by the thread this runs on.
    unsafe {
        let want = WANTED.load(Relaxed) || forced_hdr();
        if rd::<u8>(renderer + HDR) != 0 && rd::<u8>(renderer + HDR + 1) != want as u8 {
            log(0, if want { "HDR on" } else { "HDR off" });
            wr(renderer + HDR + 1, want as u8);
        }
    }
}
pub fn is_hdr(renderer: u64) -> bool {
    // SAFETY: as above.
    unsafe { rd::<u8>(renderer + HDR) != 0 && rd::<u8>(renderer + HDR + 2) != 0 }
}

fn size() -> (u32, u32) {
    (window::CLIENT_W.load(Relaxed), window::CLIENT_H.load(Relaxed))
}

fn mode() -> Present {
    match std::env::var("TLG_PRESENT").as_deref() {
        Ok("mailbox") => Present::Newest,
        Ok("immediate") => Present::Immediate,
        Ok("fifo") => Present::Wait,
        _ => match vsync() {
            VSync::On => Present::Wait,
            VSync::Off => Present::Immediate,
            VSync::Fast => Present::Newest,
        },
    }
}

/// A picture in one of the window's images.
pub struct Ready {
    image: Presented,
    made: u32,
}

/// Copies a picture that lies ready for that into one of the window's images; `more` images than usual are wanted, for pictures that wait for their moments. None: the
/// window gives none now.
pub fn put(picture: &'static Resource, hdr: bool, more: u32) -> Option<Ready> {
    let until = Instant::now() + PATIENCE;
    loop {
        // (Held only for each question: whoever shows the pictures that wait needs the window too.)
        let mut g = SCREEN.lock();
        let s = g.as_mut()?;
        if s.chain.more != more && s.trouble.row == 0 {
            (s.chain.more, s.stale) = (more, true);
        }
        match s.put(picture, hdr) {
            Ok(Put::There(r)) => return Some(r),
            Ok(Put::Busy) if !s.asleep && Instant::now() < until => {}
            Ok(Put::Busy) => {
                if !std::mem::replace(&mut s.asleep, true) {
                    log(0, "the display takes no pictures now: the game goes on unseen");
                }
                return None;
            }
            Ok(Put::Nothing) => return None,
            Err(e) => super::gone(&e),
        }
        drop(g);
        std::thread::sleep(Duration::from_micros(100));
    }
}
enum Put {
    There(Ready),
    /// The window has all its images still.
    Busy,
    Nothing,
}

/// Shows it, by this number. False: the window didn't take it.
pub fn show(r: Ready, id: u64) -> bool {
    let mut g = SCREEN.lock();
    let Some(s) = g.as_mut().filter(|s| s.made == r.made) else { return false };
    match s.show(r.image, id) {
        Ok(shown) => shown,
        Err(e) => super::gone(&e),
    }
}

impl Screen {
    /// The window didn't take a picture: its images are made again after three in a row, after longer and longer pauses. An error only once
    /// it has taken none for good.
    fn refused(&mut self, e: &str) -> Result<bool, String> {
        let (t, now) = (&mut self.trouble, Instant::now());
        t.row += 1;
        let since = *t.since.get_or_insert(now);
        if t.row <= 3 || t.row % 300 == 0 {
            log(1, &format!("the window refuses a picture: {e} ({} in a row)", t.row));
        }
        if now - since >= FOR_GOOD {
            return Err(format!("the window has taken no picture for {} s: {e}", FOR_GOOD.as_secs()));
        }
        if t.row >= 3 && t.next.is_none_or(|n| now >= n) {
            t.tries += 1;
            t.next = Some(now + Duration::from_secs(1 << t.tries.min(5)));
            self.stale = true;
        }
        Ok(false)
    }

    /// The window's images made anew. Ok(false): nothing to show pictures on now (minimized: looked at again with the next frame).
    fn anew(&mut self, hdr: bool) -> Result<bool, String> {
        let g = device().gpu;
        if self.chain.surface_lost {
            let w = window::get().ok_or("no window")?;
            self.chain.renew(g.surface_of(w.hinstance, w.hwnd)?);
        }
        g.alone_on_screen.store(window::current_mode() == DisplayMode::Fullscreen, Relaxed);
        let there = self.chain.resize(size(), mode(), hdr)?;
        self.stale = !there;
        self.made += there as u32;
        Ok(there)
    }

    fn put(&mut self, picture: &'static Resource, hdr: bool) -> Result<Put, String> {
        let mut free = None;
        for _ in 0..2 {
            if window::RESIZED.swap(false, SeqCst) || self.stale || hdr != self.chain.hdr && (self.chain.wide || !hdr) {
                match self.anew(hdr) {
                    Ok(true) => {}
                    Ok(false) => return Ok(Put::Nothing),
                    Err(e) => return self.refused(&e).map(|_| Put::Nothing),
                }
            }
            match self.chain.acquire(Duration::ZERO) {
                Ok(Next::Free(p)) => {
                    free = Some(p);
                    break;
                }
                Ok(Next::Changed) => self.stale = true,
                Ok(Next::Busy) => return Ok(Put::Busy),
                Err(e) => return self.refused(&e).map(|_| Put::Nothing),
            }
        }
        let Some(p) = free else { return Ok(Put::Nothing) };
        if std::mem::take(&mut self.asleep) {
            log(0, "the display takes pictures again");
        }
        let (from, t) = (picture.image().ok_or("a buffer as the picture")?, picture.texture.ok_or("a buffer as the picture")?);
        let (w, h) = (self.chain.width, self.chain.height);
        let (x0, y0, x1, y1) = dst_rect(t.width, t.height, w, h);
        let at = gpu::Rect { x: x0, y: y0, width: (x1 - x0).max(1) as u32, height: (y1 - y0).max(1) as u32 };
        let smooth = filter() == Filter::Smooth;
        // Of another size than the window's, brighter or darker in HDR, or with something over it: drawn. (A copy is less for the card where it is all there is to do.)
        let brighter = if hdr { hdr_white() / GAMES_WHITE } else { 1.0 };
        let badge = crate::perf::badge((at.x, at.y, at.width, at.height));
        if badge.is_some() || brighter != 1.0 || (at.width, at.height) != (t.width, t.height) {
            let look = screen::Look { bicubic: smooth, sharp: !smooth, coded: hdr.then_some(brighter), badge: self.badge(badge)?, ..Default::default() };
            let sampled = numbered(picture)?;
            if self.draws.is_none() {
                self.draws = Some(screen::Screen::new(device().gpu)?);
            }
            let (draws, to, view) = (self.draws.as_mut().expect("just made"), &self.chain.images[p.index], &self.chain.views[p.index]);
            let mut drawn = Ok(());
            device().run_for(&[], Some(p.signal), |c| {
                c.image(from, Access::CopyFrom, Access::Read);
                c.image(to, Access::Nothing, Access::Color);
                c.barriers();
                drawn = draws.draw(c, sampled, (t.width, t.height), view, (w, h), at, &look);
                c.image(from, Access::Read, Access::CopyFrom);
                c.image(to, Access::Color, Access::Present);
            })?;
            drawn?;
            if let Some(name) = WINDOW_REQUEST.lock().take() {
                self.window_shot(name, picture, (w, h), at, &look, hdr)?;
            }
            return Ok(Put::There(Ready { image: p, made: self.made }));
        }
        let to = &self.chain.images[p.index];
        device().run_for(&[], Some(p.signal), |c| {
            c.image(to, Access::Nothing, Access::CopyTo);
            c.barriers();
            if (x0, y0, x1, y1) != (0, 0, w as i32, h as i32) {
                c.clear_color(to, 0, 1, [0.0, 0.0, 0.0, 1.0]);
                c.image(to, Access::CopyTo, Access::CopyTo);
                c.barriers();
            }
            let part = |offset, size| Region { mip: 0, layer: 0, layers: 1, offset, size };
            c.blit(from, &part([0; 3], [t.width, t.height, 1]), to, &part([x0, y0, 0], [(x1 - x0).max(1) as u32, (y1 - y0).max(1) as u32, 1]), smooth);
            c.image(to, Access::CopyTo, Access::Present);
        })?;
        Ok(Put::There(Ready { image: p, made: self.made }))
    }

    /// The same drawn again, into a picture for a file (`window <name>`): what the window gets, which can't be read itself.
    fn window_shot(&mut self, name: String, picture: &'static Resource, size: (u32, u32), at: gpu::Rect, look: &screen::Look, hdr: bool) -> Result<(), String> {
        let (t, from) = (picture.texture.ok_or("a buffer as the picture")?, picture.image().ok_or("a buffer as the picture")?);
        let format = if hdr { t.format } else { gpu::Format::RGBA8 };
        let r = device().texture(frame::TextureDesc { format, width: size.0, height: size.1, bind: frame::bind::TARGET | frame::bind::SHADER, ..t }, None)?;
        let view = r.view(device().gpu, &frame::ViewKey { kind: gpu::ViewKind::D2, format, mip: 0, mips: 1, layer: 0, layers: 1, usage: gpu::usage::COLOR as u8, swizzle: gpu::IDENTITY })?;
        let (sampled, to) = (numbered(picture)?, r.image().ok_or("no picture")?);
        let draws = self.draws.as_mut().ok_or("nothing drawn")?;
        let mut drawn = Ok(());
        device().run_for(&[], None, |c| {
            c.image(from, Access::CopyFrom, Access::Read);
            c.image(to, r.read_access(), Access::Color);
            c.barriers();
            drawn = draws.draw(c, sampled, (t.width, t.height), &view, size, at, look);
            c.image(from, Access::Read, Access::CopyFrom);
            c.image(to, Access::Color, Access::CopyFrom);
        })?;
        drawn?;
        // SAFETY: buried below, which keeps it until nothing runs that names it.
        let still: &'static Resource = unsafe { &*Arc::as_ptr(&r) };
        *SHOT_REQUEST.lock() = Some(name);
        shots_of(still, hdr);
        device().bury(r);
        Ok(())
    }

    /// A small picture's place in the table and in the window.
    fn badge(&mut self, b: Option<crate::perf::Badge>) -> Result<Option<(u32, gpu::Rect)>, String> {
        let Some(b) = b else {
            self.badge = None;
            return Ok(None);
        };
        if self.badge.as_ref().is_none_or(|l| l.0 != b.number) {
            let t = frame::TextureDesc { kind: gpu::ImageKind::D2, format: gpu::Format::RGBA8, width: b.size.0, height: b.size.1, depth: 1, layers: 1, mips: 1, samples: 1, bind: frame::bind::SHADER, cube: false };
            let new = device().texture(t, Some(&mut |_, _, out: &mut [u8]| out.copy_from_slice(&b.pixels)))?;
            if let Some(old) = self.badge.replace((b.number, new)) {
                device().bury(old);
            }
        }
        let r = &self.badge.as_ref().expect("just made").1;
        Ok(Some((numbered(r)?, gpu::Rect { x: b.at.0, y: b.at.1, width: b.size.0, height: b.size.1 })))
    }

    fn show(&mut self, mut p: Presented, id: u64) -> Result<bool, String> {
        p.id = id;
        match self.chain.present(p) {
            Ok(whole) => {
                self.stale |= !whole;
                if self.trouble.row != 0 {
                    log(0, &format!("the window takes pictures again after {} refused ({} tries)", self.trouble.row, self.trouble.tries));
                    self.trouble = Trouble::default();
                }
                Ok(true)
            }
            Err(e) => self.refused(&e),
        }
    }
}

/// A picture's place in the table of what programs read.
fn numbered(r: &Resource) -> Result<u32, String> {
    let t = r.texture.ok_or("a buffer as the picture")?;
    Ok(r.view(device().gpu, &frame::ViewKey { kind: gpu::ViewKind::D2, format: t.format, mip: 0, mips: 1, layer: 0, layers: 1, usage: gpu::usage::SAMPLED as u8, swizzle: gpu::IDENTITY })?.sampled)
}

/// How bright the game itself makes white in HDR, in nits.
const GAMES_WHITE: f32 = 300.0;
/// How bright it is to be: as set, or as the system shows everything else. (Nits, looked up when it is set and once a second.)
static WHITE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
fn hdr_white() -> f32 {
    match WHITE.load(Relaxed) {
        0 => GAMES_WHITE,
        n => n as f32,
    }
}
fn look_up_white(desktop: Option<f32>) {
    let set = crate::pc_settings::get("hdr_white").parse::<u32>().unwrap_or(0);
    WHITE.store(if set == 0 { desktop.map_or(GAMES_WHITE, |w| w.clamp(80.0, 1000.0)) as u32 } else { set }, Relaxed);
}

// --- The settings about it, as they are now -------------------------------------------------------------------------------------

/// Changed on the settings' pages while the game runs (0: as the file has them, else the value + 1).
static VSYNC: AtomicU8 = AtomicU8::new(0);
static HDR_WISH: AtomicU8 = AtomicU8::new(0);
static FILTER: AtomicU8 = AtomicU8::new(0);

pub fn vsync() -> VSync {
    match VSYNC.load(Relaxed) {
        1 => VSync::On,
        2 => VSync::Off,
        3 => VSync::Fast,
        _ => crate::config::settings().vsync,
    }
}
fn hdr_setting() -> Hdr {
    match HDR_WISH.load(Relaxed) {
        1 => Hdr::Auto,
        2 => Hdr::Off,
        _ => crate::config::settings().hdr,
    }
}
fn filter() -> Filter {
    match FILTER.load(Relaxed) {
        1 => Filter::Smooth,
        2 => Filter::Sharp,
        _ => crate::config::settings().filter,
    }
}
pub fn set_vsync(v: &str) {
    VSYNC.store(match v { "off" => 2, "fast" => 3, _ => 1 }, Relaxed);
    window::RESIZED.store(true, SeqCst);
}
pub fn set_hdr(v: &str) {
    HDR_WISH.store(if v == "off" { 2 } else { 1 }, Relaxed);
}
pub fn set_filter(v: &str) {
    FILTER.store(if v == "sharp" { 2 } else { 1 }, Relaxed);
}

/// A point of the window (in its own points, from its upper left corner) in the menus' units: through where the picture lies in the window, and where the menus lie in the picture.
pub fn on_menus((x, y): (i32, i32)) -> (f32, f32) {
    let ((dw, dh), r) = (size(), crate::sizes::RENDER_SIZE.load(Relaxed));
    let (x0, y0, x1, y1) = dst_rect((r >> 32) as u32, r as u32, dw, dh);
    crate::sizes::on_menus((x - x0) as f32 / (x1 - x0).max(1) as f32, (y - y0) as f32 / (y1 - y0).max(1) as f32)
}

/// Its programs for every kind of window there is: ordinary ones, and those for HDR (`prepare`).
pub fn ready_programs() -> Result<(), String> {
    screen::Screen::new(device().gpu)?.ready(&[gpu::Format::BGRA8, gpu::Format::RGBA8, gpu::Format(24), gpu::Format::RGBA16F])
}

/// Where a picture of `sw` x `sh` goes in a window of `dw` x `dh`: all of it (`scaling = stretch`), or the largest area of its shape in the
/// middle, the rest black.
fn dst_rect(sw: u32, sh: u32, dw: u32, dh: u32) -> (i32, i32, i32, i32) {
    if crate::config::settings().scaling == crate::config::Scaling::Stretch || sw == 0 || sh == 0 {
        return (0, 0, dw as i32, dh as i32);
    }
    fit_rect(sw, sh, dw, dh)
}

/// A picture up to 1% smaller than the window in each direction is shown point for point, in the middle (1360x764 on a screen of
/// 1366x768, say).
fn fit_rect(sw: u32, sh: u32, dw: u32, dh: u32) -> (i32, i32, i32, i32) {
    if sw <= dw && sh <= dh && (dw - sw) * 100 <= dw && (dh - sh) * 100 <= dh {
        let (x, y) = ((dw - sw) / 2, (dh - sh) / 2);
        return (x as i32, y as i32, (x + sw) as i32, (y + sh) as i32);
    }
    let (sw, sh, dw, dh) = (sw as u64, sh as u64, dw as u64, dh as u64);
    let (w, h) = if dw * sh <= dh * sw { (dw, (dw * sh + sw / 2) / sw) } else { ((dh * sw + sh / 2) / sh, dh) };
    let (x, y) = ((dw - w) / 2, (dh - h) / 2);
    (x as i32, y as i32, (x + w) as i32, (y + h) as i32)
}

// --- Pictures for tests ---------------------------------------------------------------------------------------------------------

/// What the window gets is wanted in a file, of the next picture that is drawn into it (one that is only copied is the same as `shot`'s).
pub static WINDOW_REQUEST: Mutex<Option<String>> = Mutex::new(None);
/// A picture asked for (`shot <name>`), and a series of them (`shots <name> <n> [every]`).
pub static SHOT_REQUEST: Mutex<Option<String>> = Mutex::new(None);
pub static SHOT_SERIES: Mutex<Option<Series>> = Mutex::new(None);

/// A picture of every so many frames.
pub struct Series {
    pub name: String,
    pub left: u32,
    pub every: u32,
    /// Frames gone by.
    pub frame: u32,
}

/// A picture of a frame on its way to a file.
pub struct Shot {
    name: String,
    buffer: Arc<Resource>,
    width: u32,
    height: u32,
    /// Ten bits of each colour.
    deep: bool,
    hdr: bool,
}

/// A picture wanted so many pictures after the game has next begun somewhere (`shot <name> after <n>`), with a told length of a frame the same moment each time: its name, how many are
/// left, whether it has begun.
pub static SHOT_LATER: Mutex<Option<(String, u32, bool)>> = Mutex::new(None);
/// The game says it has begun somewhere.
pub fn begun_somewhere() {
    if let Some(s) = SHOT_LATER.lock().as_mut() {
        s.2 = true;
    }
}

/// The names of the pictures that are wanted of this one (`shot`, `shots`).
fn wanted() -> Vec<String> {
    let mut names: Vec<String> = SHOT_REQUEST.lock().take().into_iter().collect();
    let mut later = SHOT_LATER.lock();
    if let Some(s) = later.as_mut().filter(|s| s.2) {
        s.1 = s.1.saturating_sub(1);
        if s.1 == 0 {
            names.extend(later.take().map(|s| s.0));
        }
    }
    drop(later);
    let mut series = SHOT_SERIES.lock();
    if let Some(s) = series.as_mut() {
        if s.frame % s.every == 0 {
            names.push(format!("{}_{}", s.name, s.frame / s.every));
            s.left -= 1;
        }
        s.frame += 1;
        if s.left == 0 {
            crate::info!("shots {}: all taken", s.name);
            *series = None;
        }
    }
    names
}
/// Room for a copy of a picture under each of these names.
fn room(names: Vec<String>, t: &frame::TextureDesc, hdr: bool) -> Vec<Shot> {
    let one = |name| {
        let b = device().buffer(BufferDesc { size: t.width * t.height * 4, bind: 0, stride: 0, cpu: Cpu::Reads }, None, None).map_err(|e| log(1, &format!("no picture: {e}"))).ok()?;
        Some(Shot { name, buffer: b, width: t.width, height: t.height, deep: t.format.0 == 24, hdr })
    };
    names.into_iter().filter_map(one).collect()
}

/// Has the pictures that were asked for copied out of this frame's.
pub fn shots(l: &mut Layer, picture: &'static Resource, hdr: bool) -> Vec<Shot> {
    let (names, Some(t)) = (wanted(), picture.texture) else { return Vec::new() };
    let l_ = room(names, &t, hdr);
    for s in &l_ {
        // SAFETY: kept until the picture is written, after this frame has run.
        let to: &'static Resource = unsafe { &*Arc::as_ptr(&s.buffer) };
        l.rec.image_to_buffer(to, 0, picture, Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [t.width, t.height, 1] }, false);
    }
    l_
}

/// The same for a picture that lies ready to be copied, behind all that was handed over so far.
pub fn shots_of(picture: &'static Resource, hdr: bool) {
    let (names, Some(t), Some(image)) = (wanted(), picture.texture, picture.image()) else { return };
    if names.is_empty() {
        return;
    }
    let l = room(names, &t, hdr);
    let copied = device().run_for(&[], None, |c| {
        for s in &l {
            let Some(b) = s.buffer.raw_buffer() else { continue };
            c.copy_from_image(image, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [t.width, t.height, 1] }, b, 0, false);
        }
        c.buffers(Access::CopyTo, Access::Host);
    });
    match copied {
        Ok(n) => write(l, n),
        Err(e) => log(1, &format!("no picture: {e}")),
    }
}

/// Writes them once the device has been there, on a thread of their own.
pub fn write(shots: Vec<Shot>, submission: u64) {
    if shots.is_empty() {
        return;
    }
    let Some(dir) = crate::run_dir() else { return };
    let _ = std::thread::Builder::new().name("screenshot".into()).spawn(move || {
        let d = device();
        d.gpu.wait(submission);
        for s in shots {
            let n = (s.width * s.height * 4) as usize;
            // SAFETY: memory the processor sees, written by the copy that has just run.
            let mut px = unsafe { std::slice::from_raw_parts(s.buffer.raw_buffer().expect("a buffer").ptr(), n) }.to_vec();
            for p in px.chunks_exact_mut(4) {
                if s.hdr && !std::env::var("TLG_HDR_GAME").is_ok_and(|v| v == "raw") {
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let c = plain([v & 1023, v >> 10 & 1023, v >> 20 & 1023]);
                    p[..3].copy_from_slice(&c);
                } else if s.deep {
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    (p[0], p[1], p[2]) = ((v >> 2) as u8, (v >> 12) as u8, (v >> 22) as u8);
                }
                p[3] = 255;
            }
            let path = dir.join(format!("shot_{}.png", s.name));
            let tmp = path.with_extension("png.tmp");
            if std::fs::write(&tmp, crate::png::png(s.width, s.height, &px)).and_then(|_| std::fs::rename(&tmp, &path)).is_ok() {
                crate::info!("screenshot written: {}", path.display());
            }
            d.bury(s.buffer);
        }
    });
}

/// An HDR10 colour as a plain file can show it: 100 nits are white, what is brighter is cut off.
fn plain(c: [u32; 3]) -> [u8; 3] {
    // (PQ's curve: SMPTE ST 2084.)
    let nits = c.map(|v| {
        let e = (v as f32 / 1023.0).powf(1.0 / 78.843_75);
        ((e - 0.835_937_5).max(0.0) / (18.851_563 - 18.6875 * e)).powf(1.0 / 0.159_301_76) * 10000.0
    });
    // (BT.2020's primaries to BT.709's.)
    const TO_709: [[f32; 3]; 3] = [[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]];
    TO_709.map(|m| {
        let x = ((m[0] * nits[0] + m[1] * nits[1] + m[2] * nits[2]) / 100.0).clamp(0.0, 1.0);
        let y = if x <= 0.003_130_8 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 };
        (y * 255.0 + 0.5) as u8
    })
}

/// Waits until a moment, to a few hundredths of a millisecond: asleep as long as that is safe, then awake.
pub fn until(t: Instant) {
    const AWAKE: std::time::Duration = std::time::Duration::from_micros(700);
    loop {
        let left = t.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return;
        }
        if left > AWAKE {
            std::thread::sleep(left - AWAKE);
        } else {
            std::hint::spin_loop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fit_rect;

    #[test]
    fn fit() {
        assert_eq!(fit_rect(1920, 1080, 1920, 1080), (0, 0, 1920, 1080));
        assert_eq!(fit_rect(1920, 1080, 2560, 1440), (0, 0, 2560, 1440));
        // 16:10: bars above and below; 21:9: at the sides.
        assert_eq!(fit_rect(1920, 1080, 1920, 1200), (0, 60, 1920, 1140));
        assert_eq!(fit_rect(1920, 1080, 3440, 1440), (440, 0, 3000, 1440));
        assert_eq!(fit_rect(1920, 1080, 1280, 1024), (0, 152, 1280, 872));
        // Nearly the window's size: point for point.
        assert_eq!(fit_rect(1360, 764, 1366, 768), (3, 2, 1363, 766));
        assert_eq!(fit_rect(1280, 720, 1366, 768), (0, 0, 1365, 768));
    }
}
