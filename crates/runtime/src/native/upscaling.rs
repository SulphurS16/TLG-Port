//! Where DLSS, FSR and XeSS come into the engine's frame. (What they are and how they are called: the crate `upscale`.)
//!
//! The engine finishes each picture a frame late: exposure, bloom, depth of field and all else that is done to the picture of one
//! frame stand at the beginning of the next one's list, which shows it at its end. Motion and depth exist twice, so those of the
//! picture are still there. An upscaler at the game's own size takes the scene right there, before the first of these effects, as its
//! makers want it: light as it is, with the motion, the depth and the jitter of its own frame. The game's smoothing is left out then.
//! While the game draws smaller than it shows, the finished picture is scaled in the place of the game's own last draw.
//!
//! An upscaler is made on a thread of its own: its library started and its context made take seconds the first time, and the game goes on
//! with its own smoothing meanwhile. What it gets goes through a program of ours first (`upscale::INPUTS`): the motion in pixels, the depth
//! the other way round, and no point that is no number.
//!
//! One that can't run or didn't start has another in its place, FSR where that runs: a picture drawn smaller would only be stretched otherwise.

use super::layer::Layer;
use super::view::View;
use super::{device, js, log, things};
use frame::{Bound, Resource, TextureDesc, bind};
use gpu::{Access, Format, ImageKind, Pipeline, Region, SAMPLER_PLACES, ViewKind};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering::*};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::Instant;
use upscale::{Backend, Frame, Img, Key, Method};

/// What some of the game's programs are to us. They are known by the sum of their file (`things::name_of`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    Any,
    /// The first thing done to a finished scene: its brightness is taken.
    Brightness,
    /// The first two steps of the game's smoothing: where edges are, and how much is blended there.
    Edges,
    /// Puts a picture into a target as it is: the last step before the interface.
    Sprite,
}

pub fn role(sum: u64) -> Role {
    match sum {
        0xb27e_eaff_2595_f032 => Role::Brightness,
        0xa2ac_d326_4620_8d25 | 0xcf9a_3d36_4148_03d6 | 0x2065_3d20_3df7_c885 | 0x1883_809b_5050_567c | 0x5dc8_24da_1234_d381 => Role::Edges,
        0x87a4_a068_f6ce_ca62 => Role::Sprite,
        _ => Role::Any,
    }
}

// --- What is asked for -------------------------------------------------------------------------------------------------------------

/// The method chosen (as `Method`; u8::MAX until read from the settings), the one in use, those that have failed (one bit each).
static CHOICE: AtomicU8 = AtomicU8::new(u8::MAX);
static ACTIVE: AtomicU8 = AtomicU8::new(0);
static FAILED: AtomicU8 = AtomicU8::new(0);
/// What programs whose card picks the level add to a sampler's number that can be finer.
static FINER: AtomicU32 = AtomicU32::new(0);

fn method(v: u8) -> Method {
    [Method::Off, Method::Dlss, Method::Fsr, Method::Xess].into_iter().find(|m| *m as u8 == v).unwrap_or(Method::Off)
}

/// The method chosen now: the setting `upscaler` (`TLG_UPSCALER` at start, for tests).
fn chosen() -> Method {
    let v = CHOICE.load(Relaxed);
    if v != u8::MAX {
        return method(v);
    }
    let m = Method::parse(std::env::var("TLG_UPSCALER").ok().or_else(|| crate::config::settings().pc.get("upscaler").cloned()).unwrap_or_default().trim()).unwrap_or(Method::Off);
    CHOICE.store(m as u8, Relaxed);
    m
}

/// Another one, from the settings: in use as soon as it is made. (One that failed before is tried again.)
pub fn choose(v: &str) {
    let m = Method::parse(v.trim()).unwrap_or(Method::Off);
    if m == Method::Dlss && failed(m) && super::opening::ready_for_dlss() {
        super::opening::dlss_again();
    }
    FAILED.fetch_and(!(1 << m as u8), Relaxed);
    CHOICE.store(m as u8, Relaxed);
}

/// Whether an upscaler does the smoothing now.
pub fn active() -> bool {
    ACTIVE.load(Relaxed) != 0
}

fn fail(m: Method, why: &str) {
    if FAILED.fetch_or(1 << m as u8, Relaxed) & 1 << m as u8 == 0 {
        log(1, &format!("{} isn't used: {why}", m.vendor_name()));
        if m == Method::Dlss {
            super::opening::dlss_stopped();
        }
    }
}
/// Whether one couldn't be used since it was chosen last.
pub fn failed(m: Method) -> bool {
    FAILED.load(Relaxed) & 1 << m as u8 != 0
}
/// Whether one works, or nothing is known that speaks against it.
fn can(s: &State, m: Method) -> bool {
    !failed(m) && (s.made.as_ref().is_some_and(|x| x.0 == m) || upscale::available(m).map_err(|e| fail(m, &e)).is_ok())
}

/// The scene's size as a share of the picture's: at start, by the upscaler's quality, or without one by the render scale (`table::scene_share`; `TLG_UPSCALING` for tests, a quality's name or a number of hundredths).
pub fn render_scale() -> f32 {
    static S: OnceLock<f32> = OnceLock::new();
    *S.get_or_init(|| match std::env::var("TLG_UPSCALING").as_deref().map(str::trim) {
        Ok("67") => 2.0 / 3.0,
        Ok("33") => 1.0 / 3.0,
        Ok(v) => v.parse::<f32>().map_or_else(|_| tlg_config::table::share_of(v), |n| (n / 100.0).clamp(1.0 / 3.0, 2.0)),
        Err(_) => tlg_config::table::scene_share(&crate::config::values()),
    })
}

/// Where this build keeps the player's things. (A look at this PC, and a first start's choice of settings, come before the settings are read.)
pub fn paths() -> crate::config::Paths {
    crate::config::try_paths().cloned().unwrap_or_else(crate::config::Paths::current)
}
/// Where the makers' libraries lie: `upscalers` beside the program, or beside it, and NVIDIA's for DLSS among the player's things, where every version finds it. (`TLG_UPSCALERS=<folder>` for tests.)
pub fn library_folders() -> Vec<std::path::PathBuf> {
    let beside = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.to_path_buf())).unwrap_or_default();
    match std::env::var_os("TLG_UPSCALERS") {
        Some(d) => vec![d.into()],
        None => vec![beside.join("upscalers"), beside, paths().upscalers()],
    }
}
pub fn find_libraries() {
    let folders = library_folders();
    upscale::set_folders(folders, paths().pipeline_cache().with_file_name("ngx"));
}

/// What samplers go by now (`numbered`): what was worked out with another one doesn't count.
#[inline]
pub fn finer_now() -> u64 {
    FINER.load(Relaxed) as u64
}
/// What a program gets of a sampler: one that reads finer levels where the picture is put together from several.
#[inline]
pub fn numbered(n: u32) -> u32 {
    if n & gpu::CAN_BE_FINER != 0 { n & (SAMPLER_PLACES - 1) | FINER.load(Relaxed) } else { n }
}

/// By the makers' guides: as many levels as the picture is smaller than its result, and one more for DLSS and FSR.
fn finer(m: Method, render: (u32, u32), output: (u32, u32)) -> u32 {
    let more = match m {
        Method::Off => return 0,
        Method::Xess => 0.0,
        _ => 1.0,
    };
    let smaller = (output.1.max(1) as f32 / render.1.max(1) as f32).log2().max(0.0);
    ((smaller + more) * 8.0).round() as u32
}

// --- Its state -----------------------------------------------------------------------------------------------------------------------

/// What belongs to the scene of one frame.
#[derive(Clone, Copy)]
struct Scene {
    frame: u64,
    motion: &'static Resource,
    depth: &'static Resource,
    jitter: (f32, f32),
    at: Instant,
    view: Option<View>,
}

/// An upscaler with what it goes on from. (Used by the thread that makes the commands; the recording one only holds it.)
struct Made {
    method: Method,
    key: Key,
    backend: Option<Box<dyn Backend>>,
    /// The number of the picture it was given last, when that one's scene was begun, its camera, and by how much that had turned.
    last: Option<(u64, Instant, Option<View>)>,
    turned: f32,
    told: bool,
    /// The last picture whose share of particles is there.
    shared: Option<u64>,
}

/// Its makers' library frees at once what it has on the device, which may still be at work on the last picture: it goes when that is over.
impl Drop for Made {
    fn drop(&mut self) {
        device().gpu.let_go(self.backend.take());
    }
}

type Making = mpsc::Receiver<Result<Box<dyn Backend>, String>>;

#[derive(Default)]
pub struct State {
    /// Of the frame under way and the one before.
    scenes: [Option<Scene>; 2],
    /// The picture this frame finishes has been smoothed already.
    smoothed: bool,
    made: Option<(Method, Key, Arc<Mutex<Made>>)>,
    making: Option<(Method, Key, Making)>,
    /// The upscaler's own images, by what they are for.
    images: [Option<Arc<Resource>>; 8],
    /// The lit picture so far, and that frame's number; the frame whose lit picture is kept as it was before its first particles (`KEPT`), and that picture.
    lit: Option<(u64, &'static Resource)>,
    kept: Option<(u64, &'static Resource)>,
    /// It was said that an upscaler is told of them.
    tells: bool,
    /// Pictures it has been given, or will have been when all that is recorded has run.
    count: u64,
}

/// A picture between two frames, or the last of those: what an upscaler is told of it instead of its frame's.
#[derive(Clone, Copy)]
pub struct Picture {
    pub jitter: (f32, f32),
    pub view: Option<View>,
    /// When it is to be shown.
    pub at: Instant,
}
/// The one that is made ready for the card now. (On the thread for frames.)
pub static PICTURE: Mutex<Option<Picture>> = Mutex::new(None);
const COLOR: usize = 0;
const MOTION: usize = 1;
const DEPTH: usize = 2;
const RESULT: usize = 3;
/// How much particles changed the lit picture: of the picture at hand and of the one before, in turns; what the upscaler is told of that; the lit picture before them.
const SHARES: usize = 4;
const MASK: usize = 6;
const KEPT: usize = 7;
/// How much a change by them counts (`native particles <n>`; 0: an upscaler isn't told of them, 1000: as if everything had changed, for tests).
pub static PARTICLES: AtomicU32 = AtomicU32::new(4.0f32.to_bits());

/// The scene's size and that of an upscaler's result: the picture's, or the scene's own where that is larger (which the game's last draw then brings down).
fn sizes() -> ((u32, u32), (u32, u32)) {
    let (scene, full) = (crate::sizes::scene_size(), shown_size());
    (scene, if scene.0 > full.0 { scene } else { full })
}
fn shown_size() -> (u32, u32) {
    let full = crate::sizes::RENDER_SIZE.load(Relaxed);
    ((full >> 32) as u32, full as u32)
}

/// Decided before a frame is recorded: whether an upscaler works in it, and by what part of a texel its scene is shifted. `hdr`: the game's
/// finished pictures are for an HDR display.
pub fn next_frame(l: &mut Layer, hdr: bool) {
    l.upscaling.smoothed = false;
    l.finishing.at_once = false;
    let (render, output) = sizes();
    let k = Key { render, output, ldr: render != output, pq: hdr && render != output, masked: device().gpu.caps.storage_read_any };
    let mut m = chosen();
    let mut others = [Method::Fsr, Method::Xess].into_iter();
    while m != Method::Off && !can(&l.upscaling, m) {
        m = others.next().unwrap_or(Method::Off);
    }
    if m != Method::Off && !ready(&mut l.upscaling, m, k) {
        m = Method::Off;
    }
    if m == Method::Off && l.upscaling.made.is_some() && l.upscaling.making.is_none() {
        // (Its memory goes back. It may hold hundreds of megabytes.)
        let old = l.upscaling.made.take();
        device().bury(old);
        for i in &mut l.upscaling.images {
            device().bury(i.take());
        }
    }
    let ratio = k.output.0 as f32 / k.render.0.max(1) as f32;
    if ACTIVE.swap(m as u8, Relaxed) != m as u8 {
        let e = device().gpu.finer(finer(m, k.render, k.output)).unwrap_or_else(|e| {
            log(1, &format!("no finer samplers: {e}"));
            0
        });
        FINER.store(e * SAMPLER_PLACES, Relaxed);
        log(0, &format!("anti-aliasing: {}", if m == Method::Off { "the game's own".into() } else { m.name_for(k.render, k.output) }));
    }
    if m != Method::Off {
        advance_jitter(l.upscaling.count, ratio);
    } else if !crate::sizes::JITTER_DEBUG.load(Relaxed) {
        crate::sizes::JITTER.store(0, Relaxed);
    }
}

/// Whether method `m`'s upscaler is there for the sizes as they are; if not, it is made on a thread of its own, once.
fn ready(s: &mut State, m: Method, k: Key) -> bool {
    if let Some((mm, kk, rx)) = &s.making {
        let (mm, kk) = (*mm, *kk);
        match rx.try_recv() {
            Ok(Ok(backend)) => {
                s.making = None;
                let new = Arc::new(Mutex::new(Made { method: mm, key: kk, backend: Some(backend), last: None, turned: 0.0, told: false, shared: None }));
                // (Given back once the device is through with what it has recorded.)
                let old = s.made.replace((mm, kk, new));
                device().bury(old);
            }
            Ok(Err(e)) => {
                fail(mm, &e);
                s.making = None;
            }
            Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => {
                fail(mm, "its making ended without an answer");
                s.making = None;
            }
        }
    }
    if s.made.as_ref().is_some_and(|x| x.0 == m && x.1 == k) {
        return true;
    }
    // (One after another: a second one is begun once the first is made, whoever wants it by then.)
    if s.making.is_none() && !failed(m) {
        let (send, receive) = mpsc::channel();
        let started = std::thread::Builder::new().name("upscaler".into()).spawn(move || {
            crate::log::set_thread_name("upscaler");
            let t = Instant::now();
            log(0, &format!("{} is being made", m.vendor_name()));
            let r = upscale::make(m, k);
            log(0, &format!("{} {} in {:.2} s", m.vendor_name(), if r.is_ok() { "made" } else { "not made" }, t.elapsed().as_secs_f32()));
            let _ = send.send(r);
        });
        match started {
            Ok(_) => s.making = Some((m, k, receive)),
            Err(e) => fail(m, &format!("no thread to make it on: {e}")),
        }
    }
    false
}

/// The Halton(base) point `i` (from 1), around 0.
fn halton(mut i: u32, base: u32) -> f32 {
    let (mut f, mut r) = (1.0f32, 0.0f32);
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r - 0.5
}

/// The scene's shift for a picture, in texels, by its number. `ratio`: the picture's size over the scene's. There are 8 shifts at the same size, 8 times the ratio squared when
/// scaling up (the makers' guides).
fn shift(picture: u64, ratio: f32) -> (f32, f32) {
    let shifts = ((8.0 * ratio * ratio).ceil() as u64).clamp(8, 128);
    let i = (picture % shifts) as u32 + 1;
    (halton(i, 2), halton(i, 3))
}
/// Sets it for the next frame.
fn advance_jitter(picture: u64, ratio: f32) {
    let (x, y) = shift(picture, ratio);
    crate::sizes::JITTER.store(((x.to_bits() as u64) << 32 | y.to_bits() as u64).max(1), Relaxed);
}

/// The shifts of a frame's pictures, `n` of them, if an upscaler is at work: by the numbers they will have.
pub fn shifts(l: &Layer, n: u32) -> Vec<(f32, f32)> {
    if !active() {
        return Vec::new();
    }
    let (render, output) = sizes();
    let ratio = output.0 as f32 / render.0.max(1) as f32;
    // (They have been counted when the upscaler was recorded.)
    let first = l.upscaling.count.saturating_sub(n as u64);
    (0..n as u64).map(|i| shift(first + i, ratio)).collect()
}

// --- In the frame --------------------------------------------------------------------------------------------------------------------

/// The scene of the frame under way has begun.
pub fn begun(l: &Layer) -> bool {
    l.upscaling.scenes[0].is_some_and(|s| s.frame == l.frame)
}
/// The first draw into the scene's surfaces (five or more, the last one motion): whose motion and depth they are, and by what camera (`slots`: its vertex
/// program's).
pub fn surfaces(l: &mut Layer, motion: &'static Resource, depth: &'static Resource, slots: &js::Slots) {
    let b = crate::sizes::JITTER.load(Relaxed);
    let jitter = if b == 0 { (0.0, 0.0) } else { (f32::from_bits((b >> 32) as u32), f32::from_bits(b as u32)) };
    l.upscaling.scenes = [Some(Scene { frame: l.frame, motion, depth, jitter, at: Instant::now(), view: View::of(slots) }), l.upscaling.scenes[0]];
}

/// Something is drawn while an upscaler is at work. Before the first `particles` of a frame its lit picture is kept as it is: what they change of it is told to the upscaler, which has no other way to know of
/// them and takes them for noise.
pub fn draws(l: &mut Layer, particles: bool, to: &frame::Targets) {
    let size = crate::sizes::scene_size();
    let lit = to.colors[0].filter(|_| to.colors[1].is_none() || !particles).map(|t| t.resource).filter(|r| r.texture.is_some_and(|t| (t.width, t.height) == size && matches!(t.format.0, 9 | 10 | 26)));
    if let Some(r) = lit {
        l.upscaling.lit = Some((l.frame, r));
    }
    if !particles || l.upscaling.kept.is_some_and(|k| k.0 == l.frame) || f32::from_bits(PARTICLES.load(Relaxed)) == 0.0 {
        return;
    }
    let Some((_, lit)) = l.upscaling.lit.filter(|x| x.0 == l.frame) else { return };
    match own(l, KEPT, lit.texture.map_or(Format::RGBA16F, |t| t.format), size) {
        Ok(kept) => {
            let g = Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [size.0, size.1, 1] };
            l.rec.copy_image(kept, g, lit, g);
            l.upscaling.kept = Some((l.frame, lit));
            if !std::mem::replace(&mut l.upscaling.tells, true) {
                log(0, "the upscaler is told of particles");
            }
        }
        Err(e) => l.say(format!("the upscaler isn't told of particles: {e}")),
    }
}

/// The scene whose picture this frame finishes: its own, or the one before.
fn finished(l: &Layer) -> Option<Scene> {
    let frame = l.frame - !l.finishing.at_once as u64;
    l.upscaling.scenes.iter().flatten().find(|s| s.frame == frame).copied()
}
/// Depth and motion of the scene before this frame's, if the last frame had one.
pub fn before(l: &Layer) -> Option<[&'static Resource; 2]> {
    l.upscaling.scenes[0].filter(|s| s.frame + 1 == l.frame).map(|s| [s.depth, s.motion])
}
/// The same of this frame's own, if it has been drawn.
pub fn drawn(l: &Layer) -> Option<[&'static Resource; 2]> {
    l.upscaling.scenes[0].filter(|s| s.frame == l.frame).map(|s| [s.depth, s.motion])
}

/// The cameras of this frame's scene and of the one of the frame before.
pub fn views(l: &Layer) -> Option<(View, View)> {
    let [a, b] = &l.upscaling.scenes;
    let (a, b) = (a.as_ref()?, b.as_ref()?);
    if a.frame == l.frame && b.frame + 1 == a.frame { Some((a.view?, b.view?)) } else { None }
}

/// The motion of the scene whose picture this frame finishes, and its camera.
pub fn motion(l: &Layer) -> Option<(&'static Resource, Option<View>)> {
    finished(l).map(|s| (s.motion, s.view))
}

/// The effects on a scene begin: an upscaler smooths it first.
pub fn scene_done(l: &mut Layer, light: &'static Resource) {
    let (size, full) = sizes();
    if !active() || size != full {
        return;
    }
    let Some(s) = finished(l) else { return };
    match run(l, light, s, Format::RGBA16F) {
        Ok(out) => {
            let g = Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [size.0, size.1, 1] };
            l.rec.copy_image(light, g, out, g);
            l.upscaling.smoothed = true;
        }
        Err(e) => l.say(format!("no upscaler on the scene: {e}")),
    }
}

/// Whether a draw of the game's smoothing is left out.
pub fn leaves_out(l: &Layer, role: Role) -> bool {
    role == Role::Edges && l.upscaling.smoothed
}

/// The game's last draw scales its picture to the size shown: an upscaler does it, or a draw of our own. True: it is done.
pub fn scales(l: &mut Layer, picture: &'static Resource, to: &'static Resource) -> bool {
    let (size, full) = (crate::sizes::scene_size(), shown_size());
    if size == full || picture.texture.is_none_or(|t| (t.width, t.height) != size) || to.texture.is_none_or(|t| (t.width, t.height) != full) {
        return false;
    }
    if !active() || size.0 > full.0 {
        return match rescale(l, picture, to) {
            Ok(()) => true,
            Err(e) => {
                l.say(format!("the game scales its picture itself: {e}"));
                false
            }
        };
    }
    let Some(s) = finished(l) else { return false };
    // (Its result is copied: as many bits of each colour as there.)
    let format = if to.texture.is_some_and(|t| t.format.0 == 24) { Format(24) } else { Format::RGBA8 };
    match run(l, picture, s, format) {
        Ok(out) => {
            let g = Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [full.0, full.1, 1] };
            l.rec.copy_image(to, g, out, g);
            true
        }
        Err(e) => {
            l.say(format!("no upscaler on the picture: {e}"));
            false
        }
    }
}

/// The game's own draw takes the nearest of the picture's points for each: of a smaller picture that makes blocks, of a larger one it leaves most out. This one enlarges by a curve through sixteen of them,
/// and brings a larger one down by the mean of all that a point covers.
fn rescale(l: &mut Layer, picture: &'static Resource, to: &'static Resource) -> Result<(), String> {
    static DRAWS: Mutex<Option<::screen::Screen>> = Mutex::new(None);
    let gpu = device().gpu;
    if DRAWS.lock().is_none() {
        *DRAWS.lock() = Some(::screen::Screen::new(gpu)?);
    }
    let size = |r: &'static Resource| r.texture.map(|t| (t.width, t.height)).ok_or("a buffer");
    let (from, full) = (size(picture)?, size(to)?);
    let target = view(to, to.texture.ok_or("a buffer")?.format, gpu::usage::COLOR)?;
    let sampled = view(picture, picture.texture.ok_or("a buffer")?.format, gpu::usage::SAMPLED)?;
    let at = gpu::Rect { x: 0, y: 0, width: full.0, height: full.1 };
    l.rec.each(&[(picture, Access::Read), (to, Access::Color)], Arc::new(move |_, c| {
        if let Some(d) = DRAWS.lock().as_mut() {
            if let Err(e) = d.draw(c, sampled.sampled, from, &target, full, at, &::screen::Look { bicubic: true, ..Default::default() }) {
                log(1, &format!("the picture isn't scaled: {e}"));
            }
        }
    }));
    Ok(())
}

/// One of the upscaler's own images, of that size.
fn own(l: &mut Layer, i: usize, format: Format, size: (u32, u32)) -> Result<&'static Resource, String> {
    let d = TextureDesc { kind: ImageKind::D2, format, width: size.0, height: size.1, depth: 1, layers: 1, mips: 1, samples: 1, bind: bind::UNORDERED | bind::SHADER, cube: false };
    let r = &mut l.upscaling.images[i];
    if r.as_ref().is_none_or(|r| r.texture != Some(d)) {
        let old = r.replace(device().texture(d, None)?);
        device().bury(old);
    }
    // SAFETY: buried above before it goes.
    Ok(unsafe { &*Arc::as_ptr(r.as_ref().expect("an image")) })
}

fn view(r: &'static Resource, format: Format, usage: u32) -> Result<Arc<gpu::View>, String> {
    r.view(device().gpu, &frame::ViewKey { kind: ViewKind::D2, format, mip: 0, mips: 1, layer: 0, layers: 1, usage: usage as u8, swizzle: gpu::IDENTITY })
}

/// What a picture's upscaling needs, for the thread that makes the commands.
struct Work {
    made: Arc<Mutex<Made>>,
    scene: Scene,
    picture: &'static Resource,
    /// `COLOR`, `MOTION`, `DEPTH`, `RESULT`.
    images: [&'static Resource; 4],
    /// Near plane, field of view from top to bottom.
    camera: (f32, f32),
    /// The number of the first picture it is given.
    number: u64,
    /// Nothing but zeros, as long as there were no particles.
    mask: Option<&'static Resource>,
    /// What it is told of particles.
    particles: Option<Particles>,
}
struct Particles {
    /// The lit picture and as it was before them; without any in this frame the same.
    lit: &'static Resource,
    kept: &'static Resource,
    any: bool,
    shares: [&'static Resource; 2],
    mask: &'static Resource,
}

/// Records the upscaler in use. Returns where it writes.
fn run(l: &mut Layer, picture: &'static Resource, scene: Scene, result: Format) -> Result<&'static Resource, String> {
    let (_, k, made) = l.upscaling.made.as_ref().ok_or("none is made")?;
    let (k, made) = (*k, made.clone());
    if k.render != sizes().0 || k.output != sizes().1 {
        return Err("it is made for other sizes".into());
    }
    let images = [own(l, COLOR, Format::RGBA16F, k.render)?, own(l, MOTION, Format(34), k.render)?, own(l, DEPTH, Format(41), k.render)?, own(l, RESULT, result, k.output)?];
    let (near, _, fov) = crate::title_patches::render_camera().unwrap_or((0.1, 2000.0, 1.0));
    // (Of a frame that is written down each picture is given to it.)
    let number = l.upscaling.count;
    l.upscaling.count += if l.between.writing() { l.between.pictures() as u64 } else { 1 };
    // (Once there were particles, frames without any are told of too: the next ones are held against them.)
    let kept = l.upscaling.kept.filter(|x| x.0 == scene.frame);
    let particles = if l.upscaling.images[KEPT].as_ref().is_some_and(|i| i.texture.is_some_and(|t| (t.width, t.height) == k.render)) && device().gpu.caps.storage_read_any {
        const R8: Format = Format(61);
        let shares = [own(l, SHARES, R8, k.render)?, own(l, SHARES + 1, R8, k.render)?];
        // SAFETY: buried before it goes.
        let before: &'static Resource = unsafe { &*Arc::as_ptr(l.upscaling.images[KEPT].as_ref().ok_or("no image")?) };
        let mask = own(l, MASK, R8, k.render)?;
        Some(Particles { lit: kept.map_or(before, |x| x.1), kept: before, any: kept.is_some(), shares, mask })
    } else {
        None
    };
    // (An upscaler that was told of a mask as it was made wants one with every picture: until there are particles one of nothing but zeros.)
    let mask = if k.masked && particles.is_none() { Some(own(l, MASK, Format(61), k.render)?) } else { None };
    let mut uses = vec![(picture, Access::Read), (scene.depth, Access::Read), (scene.motion, Access::Read)];
    uses.extend(mask.map(|m| (m, Access::Others)));
    uses.extend(images.map(|i| (i, Access::Others)));
    if let Some(p) = &particles {
        uses.extend([(p.kept, Access::Read), (p.shares[0], Access::Others), (p.shares[1], Access::Others), (p.mask, Access::Others)]);
        if !uses.iter().any(|u| std::ptr::eq(u.0, p.lit)) {
            uses.push((p.lit, Access::Read));
        }
    }
    let w = Work { made, scene, picture, images, camera: (near, fov), number, mask, particles };
    l.rec.each(&uses, Arc::new(move |i, c| w.run(i, c)));
    Ok(images[RESULT])
}

/// The program that makes the inputs, and where the card counts the points that were no numbers, with its place in the table.
struct Inputs {
    program: Pipeline,
    /// What particles changed, and what of that the upscaler is told.
    share: Pipeline,
    mask: Pipeline,
    wrong: gpu::Buffer,
    place: u32,
    /// How many were said, and when.
    said: Mutex<(u32, Option<Instant>)>,
}
/// The port's own programs for upscalers, made ahead (`prepare`).
pub fn ready_programs() -> Result<(), String> {
    inputs().map(drop)
}
fn inputs() -> Result<&'static Inputs, String> {
    static I: OnceLock<Result<Inputs, String>> = OnceLock::new();
    let make = || {
        let g = device().gpu;
        let make = |b: &[u8]| -> Result<Pipeline, String> {
            let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            g.compute(&g.module(&w)?, 0)
        };
        let (program, share, mask) = (make(upscale::INPUTS)?, make(upscale::SHARE)?, make(upscale::MASK)?);
        let wrong = g.readback_buffer(16)?;
        // SAFETY: a buffer of ours that nothing uses yet.
        unsafe { wrong.ptr().cast::<u32>().write_volatile(0) };
        let place = g.storage_place(&wrong, 0, 16)?;
        Ok(Inputs { program, share, mask, wrong, place, said: Mutex::new((0, None)) })
    };
    I.get_or_init(make).as_ref().map_err(|e: &String| e.clone())
}

impl Work {
    /// For the frame's picture `i`, from 1 on.
    fn run(&self, i: u32, c: &mut gpu::Commands) {
        let mut m = self.made.lock();
        let mut s = self.scene;
        s.frame = self.number + i as u64 - 1;
        if let Some(p) = *PICTURE.lock() {
            (s.jitter, s.view, s.at) = (p.jitter, p.view, p.at);
        }
        let Err(e) = self.evaluate(s, &mut m, c) else { return };
        fail(m.method, &e);
        // (The picture as it is, then.)
        let (Some(a), Some(b)) = (self.picture.image(), self.images[RESULT].image()) else { return };
        let whole = |size: (u32, u32)| Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [size.0, size.1, 1] };
        c.image(a, Access::Read, Access::CopyFrom);
        c.image(b, Access::Others, Access::CopyTo);
        c.barriers();
        c.blit(a, &whole(m.key.render), b, &whole(m.key.output), true);
        c.image(a, Access::CopyFrom, Access::Read);
        c.image(b, Access::CopyTo, Access::Others);
        c.barriers();
    }

    fn evaluate(&self, s: Scene, m: &mut Made, c: &mut gpu::Commands) -> Result<(), String> {
        let (k, p) = (m.key, inputs()?);
        let from = |r: &'static Resource| -> Result<u32, String> { Ok(view(r, r.texture.ok_or("a buffer")?.format.color(), gpu::usage::SAMPLED)?.sampled) };
        let to = |r: &'static Resource| -> Result<u32, String> { Ok(view(r, r.texture.ok_or("a buffer")?.format, gpu::usage::STORAGE)?.storage) };
        let pair = |a: &'static Resource, b: usize| -> Result<u32, String> { Ok(from(a)? | to(self.images[b])? << 16) };
        // (Its history is the frame before's: after a break, and where the picture cuts to another camera, it begins anew.)
        let before = m.last.replace((s.frame, s.at, s.view)).filter(|l| l.0 + 1 == s.frame).filter(|l| match (&s.view, &l.2) {
            (Some(now), Some(then)) => {
                let cut = now.cut(then, m.turned);
                m.turned = now.step(then).1;
                !cut
            }
            _ => true,
        });
        let words = [k.render.0, k.render.1, pair(self.picture, COLOR)?, pair(s.depth, DEPTH)?, pair(s.motion, MOTION)?, p.place, 1.0f32.to_bits()];
        // SAFETY: the card adds to it, nobody else writes.
        let points = unsafe { p.wrong.ptr().cast::<u32>().read_volatile() };
        {
            let mut said = p.said.lock();
            if points != said.0 && said.1.is_none_or(|t| t.elapsed().as_secs() >= 10) {
                log(1, &format!("{} points of the scene were no numbers, kept from the upscaler (frame {})", points.wrapping_sub(said.0), s.frame));
                *said = (points, Some(Instant::now()));
            }
        }
        c.compute(&p.program, &words, k.render.0.div_ceil(8), k.render.1.div_ceil(8), 1);
        if let Some(x) = &self.particles {
            // (The shares take turns, by the picture's number.)
            let [now, last] = [s.frame & 1, !s.frame & 1].map(|i| x.shares[i as usize]);
            let (x8, y8) = (k.render.0.div_ceil(8), k.render.1.div_ceil(8));
            c.compute(&p.share, &[k.render.0, k.render.1, from(x.kept)?, from(x.lit)?, to(now)?, x.any as u32], x8, y8, 1);
            c.buffers(Access::Storage, Access::Storage);
            c.barriers();
            let known = before.is_some() && m.shared == Some(s.frame.wrapping_sub(1));
            m.shared = Some(s.frame);
            c.compute(&p.mask, &[k.render.0, k.render.1, to(now)?, to(last)?, to(self.images[MOTION])?, to(x.mask)?, PARTICLES.load(Relaxed), known as u32], x8, y8, 1);
            for i in [now, x.mask] {
                c.image(i.image().ok_or("a buffer")?, Access::Storage, Access::Others);
            }
        }
        for i in [COLOR, MOTION, DEPTH] {
            c.image(self.images[i].image().ok_or("a buffer")?, Access::Storage, Access::Others);
        }
        let img = |i: usize, usage: u32| -> Result<Img, String> {
            let r = self.images[i];
            Ok(Img::of(r.image().ok_or("a buffer")?, &*view(r, r.texture.ok_or("a buffer")?.format, usage)?))
        };
        let (color, mv, depth, output) = (img(COLOR, gpu::usage::SAMPLED)?, img(MOTION, gpu::usage::SAMPLED)?, img(DEPTH, gpu::usage::SAMPLED)?, img(RESULT, gpu::usage::STORAGE)?);
        let mask = match self.particles.as_ref().map(|x| x.mask).or(self.mask) {
            Some(x) => Some(Img::of(x.image().ok_or("a buffer")?, &*view(x, Format(61), gpu::usage::SAMPLED)?)),
            None => None,
        };
        let dt = before.map_or(16.7, |l| s.at.saturating_duration_since(l.1).as_secs_f32() * 1e3);
        let f = Frame { color: &color, mv: &mv, depth: &depth, mask: mask.as_ref(), output: &output, size: k.render, out_size: k.output, jitter: s.jitter, mv_scale: (1.0, 1.0), reset: before.is_none(), dt_ms: dt.clamp(0.5, 100.0), near: self.camera.0, fov_y: self.camera.1 };
        let mut done = Ok(());
        let backend = m.backend.as_mut().ok_or("it is gone")?;
        c.lend(|cb| done = backend.evaluate(cb, &f));
        done?;
        if !m.told {
            m.told = true;
            log(0, &format!("{} works from {}x{} to {}x{}{}", m.method.name_for(k.render, k.output), k.render.0, k.render.1, k.output.0, k.output.1, if k.ldr { " on the finished picture" } else { "" }));
        }
        Ok(())
    }
}

/// The first texture a program is given.
pub fn first_texture(slots: u64, slot: u8) -> Option<&'static Resource> {
    // SAFETY: a slot of one of the engine's contexts.
    let o: u64 = unsafe { super::patch::rd(slots + slot as u64 * 8) };
    if o == 0 {
        return None;
    }
    match &things::of(super::js::Obj(o)).what {
        things::What::Shown(s) => Some(s.resource()),
        _ => None,
    }
}

/// Nothing bound. (For drawings of our own.)
pub const NOTHING: Bound = Bound::NONE;
