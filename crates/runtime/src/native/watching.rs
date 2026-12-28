//! A run's watch over its own pictures (the owner, 2026-12-24): every picture the game shows, its own and those in between, is put against those around it on the card
//! (`watch`; this file is from another port, whose is after another port's), and what flashes, flickers, changes its shade, stays behind or
//! pops is kept with the place and the settings. Of all other pictures nothing is left.
//!
//! `TLG_PICTURE_WATCH=1` (`tools/native/lab.py` sets it), or the command `native watch on|off`; off otherwise: a player's game has none of it. It costs the card
//! about a millisecond a picture at 2560x1440, so runs that measure speed do without. The picture is taken before it goes into the window: runs without one have it too.
//!
//! Into the run's folder under `watch`: `found.txt`, a line for each event, and for the strongest a picture: before, itself and after, whole with the place framed,
//! and close up. `tools/native/watchsum.py` sums a run up.

use super::device;
use super::view::View;
use frame::Resource;
use gpu::{Commands, Format};
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc;
use std::time::{Duration, Instant};
use watch::judge::{Event, Found, Judge, Kind, Seen};

static ON: AtomicBool = AtomicBool::new(false);

pub fn on() -> bool {
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| ON.store(std::env::var("TLG_PICTURE_WATCH").is_ok_and(|v| v.trim() == "1"), Relaxed));
    ON.load(Relaxed)
}

pub fn set(yes: bool) {
    on();
    ON.store(yes, Relaxed);
    crate::info!("watch: {}", if yes { "on" } else { "off" });
}

/// Events whose pictures are kept, the strongest: so many, and so many more for each minute the run goes on.
const MOST: usize = 24;
const A_MINUTE: usize = 10;
/// Looks that wait to be read: with more the pictures go unwatched for a while.
const MANY: u64 = 160;

/// Pictures of an event that are wanted: the one it was found in, and those it was put between.
struct Want {
    found: Found,
    file: PathBuf,
}

/// How a picture was made.
struct Made {
    number: u64,
    /// Which frame of the game's it is; or, between that one and the next, which picture, how far on.
    frame: u64,
    between: Option<f32>,
    view: Option<View>,
    /// How much stronger than usual something has to be in it: something quick under way (`busy`), the camera right up to the boy.
    ease: f32,
}

impl Made {
    fn say(&self) -> String {
        match self.between {
            None => format!("the game's frame {}", self.frame),
            Some(m) => format!("in between, {m:.2} of the way on from frame {}", self.frame),
        }
    }
}

/// What stays with the window.
struct Eye {
    watch: watch::Watch,
    /// The last picture's number.
    number: u64,
    made: VecDeque<Made>,
    wants: Vec<Want>,
}

static EYE: Mutex<Option<Eye>> = Mutex::new(None);

/// What was recorded with a picture: known to the device once `sent`.
struct Taken {
    looks: Vec<(watch::Look, How)>,
    copies: Vec<(Want, Vec<watch::Copy>)>,
}

/// What the judge is told of a picture besides: drawn between two of the game's own; how quick the camera is (`Judge::look`).
#[derive(Clone, Copy)]
struct How {
    between: bool,
    ease: f32,
    /// Its number among all pictures shown (`pacing`).
    frame: u64,
}

/// Until when (ms) what happens flashes and flies by: `native watch busy <ms>`.
static BUSY: AtomicU64 = AtomicU64::new(0);
pub fn busy(ms: u64) {
    BUSY.fetch_max(crate::log::elapsed_ms() as u64 + ms, Relaxed);
}

/// `native watch rest on|off`: what is shown now no player sees (a test puts the boy somewhere else, the camera is on its way there), so nobody looks.
pub static REST: AtomicBool = AtomicBool::new(false);

/// How much stronger something has to be to count while the camera goes so far between the picture before and the one after: things right before it pass.
fn ease(metres: f32, degrees: f32) -> f32 {
    1.0 + ((metres - 0.03).max(0.0) / 0.03).powi(2) + ((degrees - 1.5).max(0.0) / 1.5).powi(2)
}

enum Job {
    /// Pictures of another size from now on.
    Anew((u32, u32), (u32, u32)),
    /// With the submission it is there after.
    Look(watch::Look, How, u64),
    Copies(Want, Vec<watch::Copy>, u64),
    End(mpsc::Sender<()>),
}

/// This thread runs behind the game's own.
fn behind() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
    // SAFETY: this thread.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
}

static TO: Mutex<Option<mpsc::Sender<Job>>> = Mutex::new(None);
/// Looks on their way.
static PENDING: AtomicU64 = AtomicU64::new(0);
/// Pictures taken, looked at, not to be watched; events, pictures of them written.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Files being written.
static WRITING: AtomicU64 = AtomicU64::new(0);

fn send(j: Job) {
    let mut g = TO.lock();
    let to = g.get_or_insert_with(|| {
        let (to, from) = mpsc::channel();
        let _ = std::thread::Builder::new().name("watch".into()).spawn(move || {
            crate::log::set_thread_name("watch");
            behind();
            judging(from)
        });
        to
    });
    let _ = to.send(j);
}

/// The picture `r` is about to be shown (it lies ready to be copied from): into the watch's work, behind the drawing. `motion`: the game's own picture of how its
/// points moved, ready to be read. `between`: how far on from the game's own frame it is, if it isn't one. `view`: the camera it was recorded with.
pub fn shown(r: &'static Resource, motion: Option<&'static Resource>, between: Option<f32>, view: Option<View>) {
    if !on() {
        return;
    }
    let mut taken = None;
    let n = device().run_for(&[], None, |c| taken = take(c, r, motion, between, view));
    match n {
        Ok(n) => sent(taken, n),
        Err(e) => crate::warn!("watch: {e}"),
    }
}

fn take(c: &mut Commands, r: &'static Resource, motion: Option<&'static Resource>, between: Option<f32>, view: Option<View>) -> Option<Taken> {
    let mut g = EYE.lock();
    let (image, linear) = (r.image()?, false);
    let (size, format) = ((image.desc.width, image.desc.height), image.desc.format);
    let motion = motion.and_then(|m| {
        let k = frame::ViewKey { kind: gpu::ViewKind::D2, format: m.texture?.format.color(), mip: 0, mips: 1, layer: 0, layers: 1, usage: gpu::usage::SAMPLED as u8, swizzle: gpu::IDENTITY };
        m.view(device().gpu, &k).ok().map(|v| v.sampled)
    });
    let unwatched = |why: &dyn Fn() -> String| {
        if COUNTS[2].fetch_add(1, Relaxed).is_power_of_two() {
            crate::warn!("watch: {}", why());
        }
    };
    if g.as_ref().is_none_or(|e| !e.watch.fits(size, format, linear)) {
        let number = g.take().map_or(0, |e| e.number + 100);
        match watch::Watch::new(device().gpu, size, format, linear) {
            Ok(w) => {
                crate::info!("watch: pictures of {}x{}, {} MiB of the card's memory", size.0, size.1, w.bytes() >> 20);
                send(Job::Anew(size, w.grid()));
                *g = Some(Eye { watch: w, number, made: VecDeque::new(), wants: Vec::new() });
            }
            Err(e) => {
                unwatched(&|| format!("pictures of {}x{} go unwatched: {e}", size.0, size.1));
                return None;
            }
        }
    }
    let e = g.as_mut().unwrap();
    if REST.load(Relaxed) {
        // (A gap, as below, once.)
        if e.made.back().is_some_and(|m| m.number == e.number) {
            e.number += 2 * watch::SPANS[1] + 1;
        }
        return None;
    }
    if PENDING.load(Relaxed) > MANY {
        // (Those after the gap have nothing to do with those before it.)
        e.number += 2 * watch::SPANS[1] + 1;
        unwatched(&|| "more pictures than can be looked at: some go unwatched".into());
        return None;
    }
    let mut copies = Vec::new();
    // (Those wanted first: this picture takes the place of the oldest.)
    for w in std::mem::take(&mut e.wants) {
        let (m, s) = (w.found.number, w.found.span);
        let l: Vec<_> = [m.saturating_sub(s), m, m + s].iter().filter_map(|&n| e.watch.keep(c, n).ok().flatten()).collect();
        if l.len() == 3 {
            copies.push((w, l));
        }
    }
    e.number += 1;
    let frame = crate::pacing::FRAMES.load(Relaxed) + 1;
    let mut near = 1.0;
    if crate::log::elapsed_ms() < BUSY.load(Relaxed) as f64 {
        near *= 12.0;
    }
    // (Against a wall the boy's back fills the picture, and every movement of it.)
    if let Some(v) = view {
        let off = crate::track::boy().map_or(9.0, |b| (0..3).map(|i| (v.at[i] - b[i]).powi(2)).sum::<f32>().sqrt());
        near *= 1.0 + ((1.6 - off).max(0.0) * 4.0).powi(2);
    }
    *LAST.lock() = view;
    e.made.push_back(Made { number: e.number, frame, between, view, ease: near });
    if e.made.len() > 160 {
        e.made.pop_front();
    }
    let looks = match e.watch.take(c, image, e.number, between.is_some(), motion) {
        Ok(l) => {
            COUNTS[0].fetch_add(1, Relaxed);
            let of = |n: u64| e.made.iter().rev().find(|m| m.number == n);
            let how = |l: &watch::Look| {
                let views = (of(l.number - l.span).and_then(|m| m.view), of(l.number + l.span).and_then(|m| m.view));
                let near = [l.number - l.span, l.number, l.number + l.span].iter().filter_map(|&n| of(n)).fold(1.0f32, |x, m| x.max(m.ease));
                let ease = near * if let (Some(a), Some(b)) = views { let (m, d) = b.step(&a); ease(m, d) } else { 1.0 };
                How { between: of(l.number).is_some_and(|m| m.between.is_some()), ease, frame: of(l.number).map_or(0, |m| m.frame) }
            };
            l.into_iter().map(|l| (how(&l), l)).map(|(h, l)| (l, h)).collect()
        }
        Err(e) => {
            unwatched(&|| format!("a picture goes unwatched: {e}"));
            Vec::new()
        }
    };
    PENDING.fetch_add(looks.len() as u64, Relaxed);
    Some(Taken { looks, copies })
}

/// What `take` recorded went to the device with submission `n`.
fn sent(t: Option<Taken>, n: u64) {
    let Some(t) = t else { return };
    t.looks.into_iter().for_each(|(l, h)| send(Job::Look(l, h, n)));
    t.copies.into_iter().for_each(|(w, l)| send(Job::Copies(w, l, n)));
}

/// A picture `to` points wide: the mean of what each point covers.
fn narrower(px: &[u8], w: u32, h: u32, to: u32) -> (Vec<u8>, u32, u32) {
    let th = ((h as u64 * to as u64 + w as u64 / 2) / w as u64).max(1) as u32;
    let mut out = Vec::with_capacity(to as usize * th as usize * 4);
    for y in 0..th as u64 {
        let (y0, y1) = ((y * h as u64 / th as u64) as usize, (((y + 1) * h as u64).div_ceil(th as u64) as usize).min(h as usize));
        for x in 0..to as u64 {
            let (x0, x1) = ((x * w as u64 / to as u64) as usize, (((x + 1) * w as u64).div_ceil(to as u64) as usize).min(w as usize));
            let mut s = [0u32; 3];
            for r in y0..y1 {
                for p in px[(r * w as usize + x0) * 4..(r * w as usize + x1) * 4].chunks_exact(4) {
                    (0..3).for_each(|k| s[k] += p[k] as u32);
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as u32;
            out.extend([(s[0] / n) as u8, (s[1] / n) as u8, (s[2] / n) as u8, 255]);
        }
    }
    (out, to, th)
}

/// Red, green, blue and full, of a window's image.
fn plain(f: Format, raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len());
    match f.0 {
        27..=29 => raw.chunks_exact(4).for_each(|p| out.extend([p[0], p[1], p[2], 255])),
        87 | 90 | 91 => raw.chunks_exact(4).for_each(|p| out.extend([p[2], p[1], p[0], 255])),
        24 => raw.chunks_exact(4).for_each(|p| {
            let v = u32::from_le_bytes(p.try_into().unwrap());
            out.extend([(v >> 2) as u8, (v >> 12) as u8, (v >> 22) as u8, 255]);
        }),
        10 => raw.chunks_exact(8).for_each(|p| {
            // (Linear light, 80 nits the unit: by its square root, as the watch's programs take it.)
            let v = |k: usize| {
                let h = u16::from_le_bytes([p[2 * k], p[2 * k + 1]]);
                let (e, m) = ((h >> 10 & 31) as i32, (h & 1023) as f32);
                let x = if h >> 15 != 0 { 0.0 } else if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
                ((x * 0.08).clamp(0.0, 1.0).sqrt() * 255.0 + 0.5) as u8
            };
            out.extend([v(0), v(1), v(2), 255]);
        }),
        _ => return None,
    }
    Some(out)
}

/// Before, itself, after: whole, 640 wide, with what was found framed; below, the place close up.
fn sheet(f: &Found, l: &[watch::Copy]) -> Option<(Vec<u8>, u32, u32)> {
    const W: u32 = 640;
    let (w, h) = l.first()?.size;
    let low = (h * W / w).max(1);
    // The part close up: as the picture is, or all that was found and some around it, in 16:9.
    let (cx, cy) = ((f.at[0] + f.at[2]) / 2, (f.at[1] + f.at[3]) / 2);
    let wide = W.max((f.at[2] - f.at[0]) * 5 / 4).max((f.at[3] - f.at[1]) * 5 / 4 * 16 / 9).min(w).min(h * 16 / 9);
    let high = (wide * 9 / 16).min(h);
    let (x, y) = (cx.saturating_sub(wide / 2).min(w - wide), cy.saturating_sub(high / 2).min(h - high));
    let near = W * 9 / 16;
    let (tw, th) = (3 * W, low + near);
    let mut out = vec![255u8; (tw * th * 4) as usize];
    for (k, c) in l.iter().enumerate() {
        let each = if c.format == Format::RGBA16F { 8 } else { 4 };
        // SAFETY: mapped, as large, the card done with it.
        let raw = unsafe { std::slice::from_raw_parts(c.buffer.ptr(), (w * h) as usize * each) };
        let px = plain(c.format, raw)?;
        let (whole, ww, wh) = narrower(&px, w, h, W);
        let cut: Vec<u8> = (y..y + high).flat_map(|r| px[((r * w + x) * 4) as usize..((r * w + x + wide) * 4) as usize].iter().copied()).collect();
        let (close, nw, nh) = if wide > W { narrower(&cut, wide, high, W) } else { (cut, wide, high) };
        let mut lay = |from: &[u8], fw: u32, fh: u32, top: u32, room: u32| {
            for r in 0..fh.min(room) {
                let to = (((top + r) * tw + k as u32 * W) * 4) as usize;
                out[to..to + (fw.min(W) * 4) as usize].copy_from_slice(&from[(r * fw * 4) as usize..((r * fw + fw.min(W)) * 4) as usize]);
            }
        };
        lay(&whole, ww, wh, 0, low);
        lay(&close, nw, nh, low, near);
        // The frame.
        let s = |v: u32, of: u32, to: u32| (v * to / of).min(to - 1);
        let (x0, y0, x1, y1) = (s(f.at[0], w, W), s(f.at[1], h, low), s(f.at[2], w, W), s(f.at[3], h, low));
        let mut dot = |x: u32, y: u32| {
            let i = ((y * tw + k as u32 * W + x) * 4) as usize;
            out[i..i + 4].copy_from_slice(&[255, 40, 40, 255]);
        };
        (x0..=x1).for_each(|x| (dot(x, y0), dot(x, y1)).1);
        (y0..=y1).for_each(|y| (dot(x0, y), dot(x1, y)).1);
    }
    Some((out, tw, th))
}

/// What makes the pictures now: how large, by what, and the settings about them.
fn settings() -> String {
    let (r, w) = (crate::sizes::scene_size(), EYE.lock().as_ref().map_or((0, 0), |e| e.watch.size()));
    let l: Vec<String> = ["resolution", "upscaler", "upscaling_quality", "render_scale", "frame_cap", "frames_between", "shadows", "menu_size", "hud_scale"].iter().map(|k| (k, crate::pc_settings::get(k))).filter(|x| !x.1.is_empty()).map(|(k, v)| format!("{k}={v}")).collect();
    format!("{}x{} drawn, {}, picture {}x{}; {}", r.0, r.1, if super::upscaling::active() { "an upscaler" } else { "the game's own smoothing" }, w.0, w.1, l.join(" "))
}

/// The camera of the last picture.
static LAST: Mutex<Option<View>> = Mutex::new(None);

/// Where the camera is.
fn place() -> String {
    match *LAST.lock() {
        Some(v) => format!("camera at {:.1} {:.1} {:.1} looking {:.2} {:.2} {:.2}", v.at[0], v.at[1], v.at[2], v.direction[0], v.direction[1], v.direction[2]),
        None => "no camera".into(),
    }
}

/// How much more than its least an event's strength is.
fn worth(f: &Found) -> f32 {
    f.by / match f.kind {
        Kind::Flash => 30.0,
        Kind::Shade => 60.0,
        Kind::Behind => 6.0,
        Kind::Uneven => 20.0,
        Kind::Back | Kind::Twice => 2.0,
        Kind::Pop => 45.0,
        Kind::Double => 50.0,
        Kind::Flicker => 2.0,
        Kind::Unlike => 3.0,
    }
}

fn line(e: &Event, told: &str) -> String {
    let f = &e.worst;
    let far = if f.span > 1 { ", against those four before and after".into() } else if f.kind == Kind::Flicker { format!(", it changes in up to {:.0} % of the pictures", 100.0 * f.often) } else if f.kind == Kind::Unlike { format!(", pictures in between always {} by {:.1} of 255 there", if f.often < 0.0 { "darker" } else { "brighter" }, f.often.abs()) } else { String::new() };
    format!(
        "#{} {} of {:.0} ({:.1} times what counts) in {} of the pictures {} to {}, the worst {}, at {} {} to {} {}{far}; {told}",
        e.id, f.kind.name(), f.by, worth(f), e.times, e.first, e.last, f.number, e.at[0], e.at[1], e.at[2], e.at[3]
    )
}

/// How the picture came to be, and those next to it.
fn made(number: u64) -> String {
    let g = EYE.lock();
    let of = |n: u64| g.as_ref().and_then(|e| e.made.iter().rev().find(|m| m.number == n)).map_or("?".into(), |m| m.say());
    // (The camera somewhere else for this one picture alone.)
    let view = |n: u64| g.as_ref().and_then(|e| e.made.iter().rev().find(|m| m.number == n)).and_then(|m| m.view);
    let away = match (view(number - 1), view(number), view(number + 1)) {
        (Some(a), Some(b), Some(c)) if b.step(&a).0.min(b.step(&c).0) > 0.3 + c.step(&a).0 || b.step(&a).1.min(b.step(&c).1) > 5.0 + c.step(&a).1 => {
            let at = |v: View| format!("{:.2} {:.2} {:.2}", v.at[0], v.at[1], v.at[2]);
            format!("; THE CAMERA ITSELF IS ELSEWHERE in it: at {}, before {}, after {}", at(b), at(a), at(c))
        }
        _ => String::new(),
    };
    format!("{}; before it {}; after it {}{away}", of(number), of(number - 1), of(number + 1))
}

/// What a stretch of pictures under the same settings was like.
fn stretch(s: &Seen, set: &str) -> String {
    let (still, moving) = (s.still.max(1) as f64, s.moving.max(1) as f64);
    let between = if s.between > 0 { format!("; {} in between while moving, on average {:.3} of the way", s.between, s.on_the_way / s.between as f64) } else { String::new() };
    // (Parts that show the picture before as well, of those that could say so.)
    let share = |k: usize| 100.0 * s.double[k] as f64 / s.parts[k].max(1) as f64;
    let double = if s.parts[0] + s.parts[1] > 0 { format!("; double: {:.2} % of the parts in between, {:.2} % of the game's own", share(0), share(1)) } else { String::new() };
    format!("{} pictures: {} standing (detail {:.2}, {:.3} from one to the next), {} moving (detail {:.2}){between}{double}; {set}", s.pictures, s.still, s.detail[0] / still, s.restless / still, s.moving, s.detail[1] / moving)
}

/// The thread that reads the card's words.
fn judging(from: mpsc::Receiver<Job>) {
    let dir = crate::run_dir().map(|d| d.join("watch"));
    let mut file: Option<std::fs::File> = None;
    let mut say = |text: &str| {
        if let (None, Some(d)) = (&file, &dir) {
            let _ = std::fs::create_dir_all(d);
            file = std::fs::OpenOptions::new().create(true).append(true).open(d.join("found.txt")).ok();
        }
        if let Some(f) = &mut file {
            let _ = writeln!(f, "{text}");
        }
    };
    let mut judge: Option<Judge> = None;
    let mut told: HashMap<u32, String> = HashMap::new();
    // The files kept, by their events: how much each is worth.
    let mut kept: Vec<(u32, f32, PathBuf)> = Vec::new();
    // (Events are counted through the whole run, a window's change included.)
    let mut before = 0;
    let (mut set, mut looked) = (String::new(), 0u64);
    let mut lights: Option<std::io::BufWriter<std::fs::File>> = None;
    let end = |j: &mut Judge, number: u64, told: &mut HashMap<u32, String>, before: u32, say: &mut dyn FnMut(&str)| {
        for mut e in j.over(number) {
            let t = told.remove(&e.id).unwrap_or_default();
            e.id += before;
            say(&line(&e, &t));
        }
    };
    while let Ok(job) = from.recv() {
        match job {
            Job::Anew(size, grid) => {
                if let Some(j) = &mut judge {
                    end(j, u64::MAX, &mut told, before, &mut say);
                    if j.seen.pictures > 0 {
                        say(&stretch(&j.seen, &set));
                    }
                    before += j.ids();
                }
                judge = Some(Judge::new(size, grid));
                set = settings();
            }
            Job::Look(l, how, n) => {
                PENDING.fetch_sub(1, Relaxed);
                let Some(j) = &mut judge else { continue };
                if !device().gpu.wait(n) {
                    continue;
                }
                let (number, span) = (l.number, l.span);
                let cells = l.cells();
                // (How bright each picture was, for whoever wants to know whether a stop could be seen: `light.txt`, a line each.)
                if span == 1 {
                    let (w, h) = j.size();
                    let light = cells.iter().map(|c| c.place[1] as u64).sum::<u64>() as f64 / (w as f64 * h as f64);
                    if lights.is_none() {
                        lights = crate::run_dir().and_then(|d| std::fs::File::options().create(true).append(true).open(d.join("light.txt")).ok()).map(std::io::BufWriter::new);
                    }
                    if let Some(f) = &mut lights {
                        use std::io::Write;
                        let _ = writeln!(f, "{} {light:.1}", how.frame);
                        if looked % 64 == 0 {
                            let _ = f.flush();
                        }
                    }
                }
                let found = j.look(number, span, &cells, how.between, how.ease);
                if let Some(e) = EYE.lock().as_mut() {
                    e.watch.read(l);
                }
                COUNTS[1].fetch_add(1, Relaxed);
                looked += 1;
                if looked % 64 == 0 {
                    let now = settings();
                    if now != set {
                        if j.seen.pictures > 0 {
                            say(&stretch(&j.seen, &set));
                        }
                        j.seen = Seen::default();
                        set = now;
                    }
                }
                for f in found {
                    let (e, keep) = j.put(f);
                    if e.times == 1 && !told.contains_key(&e.id) {
                        COUNTS[3].fetch_add(1, Relaxed);
                        told.insert(e.id, format!("{:.1} s, {}; ease {:.1}; {}; {}", crate::log::elapsed_ms() / 1e3, place(), how.ease, settings(), made(f.number)));
                        if COUNTS[3].load(Relaxed) <= 200 {
                            crate::info!("watch: #{} {} of {:.0} in picture {} at {:?}", before + e.id, f.kind.name(), f.by, f.number, f.at);
                        }
                    }
                    // (`TLG_WATCH_KEEP=0`: none of its pictures, where the time counts: each asks the driver for memory in the middle of play.)
                    static KEEPS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    if !keep || !*KEEPS.get_or_init(|| std::env::var("TLG_WATCH_KEEP").map_or(true, |v| v != "0")) {
                        continue;
                    }
                    if e.times > 1 && let Some(t) = told.get_mut(&e.id) {
                        *t += &format!("; worse in {}", made(f.number));
                    }
                    // (What lags, goes back or comes twice is seldom something real; a shot or a blow is worth hundreds and nearly always is.)
                    let rare = matches!(f.kind, Kind::Behind | Kind::Back | Kind::Twice | Kind::Uneven);
                    let (id, w) = (before + e.id, worth(&f) * if rare { 20.0 } else { 1.0 } / how.ease.max(1.0));
                    let Some(d) = &dir else { continue };
                    // (The first of an event, and in another file its worst: what it looks like as a rule may be another thing.)
                    let file = d.join(format!("{id:03}-{}{}.png", f.kind.name(), if e.times > 1 { "-worst" } else { "" }));
                    if let Some(k) = kept.iter_mut().find(|k| k.0 == id && k.2 == file) {
                        k.1 = w;
                    } else if kept.len() < MOST + A_MINUTE * (crate::log::elapsed_ms() / 60e3) as usize {
                        kept.push((id, w, file.clone()));
                    } else {
                        let i = (0..kept.len()).min_by(|&a, &b| kept[a].1.total_cmp(&kept[b].1)).unwrap();
                        if kept[i].1 >= w {
                            continue;
                        }
                        let _ = std::fs::remove_file(&kept[i].2);
                        kept[i] = (id, w, file.clone());
                    }
                    if let Some(e) = EYE.lock().as_mut() {
                        e.wants.push(Want { found: f, file });
                    }
                }
                end(j, number, &mut told, before, &mut say);
            }
            Job::Copies(w, l, n) => {
                WRITING.fetch_add(1, Relaxed);
                let write = move || {
                    if device().gpu.wait(n) && let Some((px, pw, ph)) = sheet(&w.found, &l) {
                        let _ = w.file.parent().map(std::fs::create_dir_all);
                        if let Err(e) = std::fs::write(&w.file, crate::png::png(pw, ph, &px)) {
                            crate::warn!("watch: {}: {e}", w.file.display());
                        }
                        COUNTS[4].fetch_add(1, Relaxed);
                    }
                    WRITING.fetch_sub(1, Relaxed);
                };
                if std::thread::Builder::new().name("watch-write".into()).spawn(write).is_err() {
                    WRITING.fetch_sub(1, Relaxed);
                }
            }
            Job::End(done) => {
                if let Some(j) = &mut judge {
                    end(j, u64::MAX, &mut told, before, &mut say);
                    if j.seen.pictures > 0 {
                        say(&stretch(&j.seen, &set));
                    }
                    j.seen = Seen::default();
                }
                // (Weaker than what came later, and written after it was let go.)
                if let Some(d) = &dir {
                    for f in std::fs::read_dir(d).into_iter().flatten().flatten().map(|f| f.path()) {
                        if f.extension().is_some_and(|e| e == "png") && !kept.iter().any(|k| k.2 == f) {
                            let _ = std::fs::remove_file(f);
                        }
                    }
                }
                let _ = done.send(());
            }
        }
    }
}

/// The run ends: what is still open is written.
pub fn finish() {
    if TO.lock().is_none() {
        return;
    }
    let (t, long) = (Instant::now(), Duration::from_secs(5));
    while WRITING.load(Relaxed) > 0 && t.elapsed() < long {
        std::thread::sleep(Duration::from_millis(20));
    }
    let (done, wait) = mpsc::channel();
    send(Job::End(done));
    let _ = wait.recv_timeout(long);
    let n = |k: usize| COUNTS[k].load(Relaxed);
    crate::info!("watch: {} pictures watched, {} unwatched, {} looks read; {} found, {} times pictures of them kept", n(0), n(2), n(1), n(3), n(4));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pictures_as_they_are_kept() {
        // Blue, green, red as a window has them; ten bits a colour; half of linear light's brightest.
        assert_eq!(plain(Format::BGRA8, &[1, 2, 3, 0]), Some(vec![3, 2, 1, 255]));
        assert_eq!(plain(Format(24), &(1023u32 | 512 << 10 | 4 << 20).to_le_bytes()), Some(vec![255, 128, 1, 255]));
        assert_eq!(plain(Format::RGBA16F, &[0, 0x3C, 0, 0, 0, 0x7B, 0, 0x3C]), Some(vec![72, 0, 255, 255]));
        assert_eq!(plain(Format(61), &[0; 4]), None);
        // The mean of what each point covers.
        let px: Vec<u8> = (0..8u8).flat_map(|v| [v * 10, 0, 0, 255]).collect();
        assert_eq!(narrower(&px, 4, 2, 2), (vec![25, 0, 0, 255, 45, 0, 0, 255], 2, 1));
    }
}
