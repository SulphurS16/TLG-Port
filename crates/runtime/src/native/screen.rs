//! The finished picture's way into the window, and pictures of it for tests. All of it runs on the thread for frames
//! (`super::frames`), so that a window that takes no images holds up nothing but itself.

use super::layer::Layer;
use super::patch::{rd, wr};
use super::{device, log};
use crate::config::{Filter, Hdr, VSync};
use crate::gpu::vk::{present as settings, window};
use crate::hle::libs::videoout::{SHOT_REQUEST, SHOT_SERIES};
use frame::{BufferDesc, Cpu, Resource};
use gpu::{Access, Present, Region, Swapchain};
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::time::Instant;

struct Screen {
    chain: Swapchain,
    /// The window took no image last time (minimized, hidden): not waited for until it does again.
    shut: bool,
}

static SCREEN: Mutex<Option<Screen>> = Mutex::new(None);

/// Opens the game's window and gets ready to show pictures in it.
pub fn open(title: &str) -> Result<(), String> {
    let w = window::create(title)?;
    let g = device().gpu;
    let chain = g.swapchain(g.surface(w.hinstance, w.hwnd)?, size(), mode(), false)?;
    COULD.store(chain.wide, Relaxed);
    *SCREEN.lock() = Some(Screen { chain, shut: false });
    if could_hdr() {
        // (Whether the display is set to HDR can change at any time, and asking takes a while.)
        let watch = || loop {
            WANTED.store(match std::env::var("TLG_HDR").as_deref() {
                Ok("force") => true,
                Ok("off") => false,
                _ => settings::hdr_setting() != Hdr::Off && window::display_hdr().is_some_and(|d| d.enabled),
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

/// (`TLG_HDR_GAME=force`: whatever the window takes, for tests. Its pictures are then only right in files.)
fn forced_hdr() -> bool {
    std::env::var("TLG_HDR_GAME").is_ok_and(|v| v == "force")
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
        _ => match settings::vsync() {
            VSync::On => Present::Wait,
            VSync::Off => Present::Immediate,
            VSync::Fast => Present::Newest,
        },
    }
}

/// Shows a picture that lies ready to be copied from. False: the window didn't take it.
pub fn show(picture: &'static Resource, hdr: bool) -> bool {
    let mut g = SCREEN.lock();
    let Some(s) = g.as_mut() else { return false };
    match s.show(picture, hdr) {
        Ok(shown) => shown,
        Err(e) => {
            log(2, &format!("the window: {e}"));
            s.chain.stale = true;
            false
        }
    }
}

impl Screen {
    fn show(&mut self, picture: &'static Resource, hdr: bool) -> Result<bool, String> {
        if window::RESIZED.swap(false, SeqCst) || self.chain.stale || hdr != self.chain.hdr && (self.chain.wide || !hdr) {
            if !self.chain.resize(size(), mode(), hdr)? {
                // (Minimized: looked at again with the next frame.)
                self.chain.stale = true;
                return Ok(false);
            }
        }
        let Some(p) = self.chain.acquire_within(if self.shut { 0 } else { 100_000_000 })? else {
            self.shut = !self.chain.stale;
            return Ok(false);
        };
        self.shut = false;
        let (from, t) = (picture.image().ok_or("a buffer as the picture")?, picture.texture.ok_or("a buffer as the picture")?);
        let to = &self.chain.images[p.index];
        let (w, h) = (self.chain.width, self.chain.height);
        let (x0, y0, x1, y1) = settings::dst_rect(t.width, t.height, w, h);
        let smooth = settings::filter() == Filter::Smooth;
        device().run_for(&[p.wait], Some(p.signal), |c| {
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
        if !self.chain.present(p)? {
            self.chain.stale = true;
        }
        Ok(true)
    }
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

/// Has the pictures that were asked for (`shot`, `shots`) copied out of this frame's.
pub fn shots(l: &mut Layer, picture: &'static Resource, hdr: bool) -> Vec<Shot> {
    let mut names: Vec<String> = SHOT_REQUEST.lock().take().into_iter().collect();
    let mut series = SHOT_SERIES.lock();
    if let Some((name, left, next)) = series.as_mut() {
        names.push(format!("{name}_{next}"));
        (*left, *next) = (*left - 1, *next + 1);
        if *left == 0 {
            *series = None;
        }
    }
    let Some(t) = picture.texture else { return Vec::new() };
    names
        .into_iter()
        .filter_map(|name| {
            let b = device().buffer(BufferDesc { size: t.width * t.height * 4, bind: 0, stride: 0, cpu: Cpu::Reads }, None, None).map_err(|e| log(1, &format!("no picture: {e}"))).ok()?;
            // SAFETY: kept until the picture is written, after this frame has run.
            let to: &'static Resource = unsafe { &*Arc::as_ptr(&b) };
            l.rec.image_to_buffer(to, 0, picture, Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [t.width, t.height, 1] }, false);
            Some(Shot { name, buffer: b, width: t.width, height: t.height, deep: t.format.0 == 24, hdr })
        })
        .collect()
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
                if s.hdr {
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
            if std::fs::write(&tmp, crate::gpu::texdump::png(s.width, s.height, &px)).and_then(|_| std::fs::rename(&tmp, &path)).is_ok() {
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
