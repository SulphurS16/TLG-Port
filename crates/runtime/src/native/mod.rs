//! The native renderer in this game (docs/native/PLAN.md): the engine's own graphics layer, shaped like Direct3D 11, handed to our
//! recorder (`frame`) call by call instead of to the PS4's library.
//!
//! * `patch` puts our functions in place of the game's: one table, by address, the only machine code of this module.
//! * `js` reads the engine's objects and contexts as they lie in memory.
//! * `things` keeps the native half of each object; `pixels` and `tiling` read the game's textures.
//! * `layer` is the table and what its functions do.
//! * `frames` runs what is recorded, on a thread of its own; `alone` is what a frame needs around it when nothing of the PS4's
//!   library runs; `screen` shows the picture.
//! * `look` is for development: pictures of the targets, traces, numbers.
//!
//! `TLG_NATIVE=1` draws the game with it alone. `TLG_NATIVE=beside` runs it beside the old renderer, which then shows the picture and
//! gives the game what it reads back; what both draw can be compared target by target.

pub mod alone;
pub mod frames;
pub mod js;
pub mod layer;
pub mod look;
pub mod patch;
pub mod pixels;
pub mod screen;
pub mod things;
pub mod tiling;
pub mod upscaling;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::*};

static DEVICE: OnceLock<&'static frame::Device> = OnceLock::new();
/// Whether calls are taken: the device is open.
static ON: AtomicBool = AtomicBool::new(false);

pub fn device() -> &'static frame::Device {
    DEVICE.get().expect("the native renderer's device")
}

#[inline]
pub fn usable() -> bool {
    ON.load(Acquire)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// The old renderer draws.
    Off,
    /// Both draw, for comparing them.
    Beside,
    /// Ours is the only one.
    Alone,
}

/// How this run draws.
pub fn mode() -> Mode {
    static M: OnceLock<Mode> = OnceLock::new();
    *M.get_or_init(|| match std::env::var("TLG_NATIVE").as_deref() {
        Ok("beside") => Mode::Beside,
        Ok("1") => Mode::Alone,
        _ => Mode::Off,
    })
}

/// Whether nothing of the PS4's graphics library and its driver runs: ours is the only renderer.
#[inline]
pub fn on_its_own() -> bool {
    ALONE.load(Relaxed)
}
static ALONE: AtomicBool = AtomicBool::new(false);

pub(crate) fn log(level: u8, text: &str) {
    match level {
        0 => crate::info!("native: {text}"),
        1 => crate::warn!("native: {text}"),
        _ => {
            // (An error that comes with every draw says so a few times, not for ever.)
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, Relaxed) < 500 {
                crate::error!("native: {text}");
            }
        }
    }
}

fn cache_file() -> Option<std::path::PathBuf> {
    crate::config::try_paths().map(|p| p.pipeline_cache().with_file_name("native-pipelines.bin"))
}

/// What its file begins with: this, how many bytes follow, and their sum. (A PC that goes down can leave files of the right size with
/// nothing in them, and the driver must never be given such a cache.)
const CACHE_MARK: u64 = u64::from_le_bytes(*b"nativepc");

/// Keeps the pipeline cache; whole at any time, should the program or the PC end meanwhile.
fn keep_cache(data: Vec<u8>) {
    use std::io::Write;
    let Some(f) = cache_file() else { return };
    let t = f.with_extension("tmp");
    let write = || {
        let mut o = std::fs::File::create(&t)?;
        for x in [CACHE_MARK, data.len() as u64, things::sum(&data)] {
            o.write_all(&x.to_le_bytes())?;
        }
        o.write_all(&data)?;
        o.sync_all()?;
        drop(o);
        std::fs::rename(&t, &f)
    };
    if let Err(e) = write() {
        log(1, &format!("the pipeline cache isn't kept: {e}"));
    }
}

/// The kept one; empty if there is none or it isn't whole.
fn kept_cache() -> Vec<u8> {
    let Some(mut d) = cache_file().and_then(|f| std::fs::read(f).ok()) else { return Vec::new() };
    let word = |i: usize| d.get(i * 8..i * 8 + 8).map_or(0, |b| u64::from_le_bytes(b.try_into().expect("eight bytes")));
    if d.len() < 24 || word(0) != CACHE_MARK || word(1) != d.len() as u64 - 24 || word(2) != things::sum(&d[24..]) {
        log(1, "the pipeline cache isn't whole: made anew");
        return Vec::new();
    }
    d.drain(..24);
    d
}

/// The helpers run behind the game's own threads.
fn helper_begins(i: usize) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
    crate::log::set_thread_name(&format!("helper {i}"));
    // SAFETY: this thread.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
}

/// A recording couldn't be run: without the old renderer nothing goes on.
fn broken(number: u64, e: &str) {
    ON.store(false, Release);
    log(2, &format!("stopped at recording {number}: {e}"));
    if on_its_own() {
        crate::config::user_error("The Last Guardian (tlg)", &format!("The graphics stopped working: {e}\n\nUpdating the graphics driver may help."));
        crate::fatal_exit(1, "the graphics device failed");
    }
}

/// Opens the device, before the game's code runs.
pub fn start() -> Result<(), String> {
    gpu::set_log(log);
    let cache = kept_cache();
    let validate = std::env::var("TLG_NATIVE_VALIDATE").is_ok_and(|v| v == "1");
    ALONE.store(mode() == Mode::Alone, Relaxed);
    crate::gpu::vk::layers::prepare(crate::config::settings().overlays);
    // (Beside the old renderer the upscalers are that one's.)
    let wishes = upscaling::Wishes::default();
    let card = std::env::var("TLG_GPU").unwrap_or_else(|_| crate::config::settings().gpu.clone());
    let card = if card.trim().eq_ignore_ascii_case("auto") { "" } else { card.trim() };
    let g = gpu::Gpu::new(&cache, validate, card, on_its_own().then_some(&wishes as &dyn gpu::Extras))?;
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let d = frame::Device::new(g, frame::Helpers { count: (cores / 2).clamp(1, 12), begin: helper_begins, save: keep_cache }, (cores / 4).clamp(1, 6))?;
    DEVICE.set(d).map_err(|_| "started twice")?;
    layer::begin(0, frame::Recorder::new(d, false));
    layer::begin(1, frame::Recorder::new(d, true));
    frames::start(broken)?;
    alone::start()?;
    ON.store(true, Release);
    log(0, &format!("open{}: {} ({}), pipeline cache {} KiB{}", if on_its_own() { "" } else { " beside the old renderer" }, g.caps.name, g.caps.driver, cache.len() >> 10, if g.validating() { ", with the validation layer" } else { "" }));
    Ok(())
}

/// Puts our functions in place of the game's, as its code is loaded.
pub fn install(p: &mut crate::patch::Patcher) {
    match patch::install(p, &[layer::table()]) {
        Ok(n) => log(0, &format!("{n} functions of the game's graphics layer taken over")),
        Err(e) => {
            ON.store(false, Release);
            log(2, &format!("nothing of the game's graphics layer taken over: {e}"));
            if on_its_own() {
                crate::config::user_error("Game files unusable", "This is another version of the game than the port knows. It needs update 1.03.");
                crate::fatal_exit(1, "another version of the game");
            }
        }
    }
}

/// The engine hands a frame over (on its render thread).
fn frame_end(chain: u64) {
    // (Pictures come with the lines of the frame they show: that is the next one.)
    let traced = layer::with(|l| l.trace.is_some()).unwrap_or(false);
    let mut wanted = look::DUMP.lock();
    let name = if traced { wanted.take() } else { None }.map(|(name, i, n)| {
        if i + 1 < n {
            *wanted = Some((name.clone(), i + 1, n));
        }
        if n > 1 { format!("{name}_{i}") } else { name }
    });
    if wanted.is_some() {
        look::TRACE.fetch_max(1, Relaxed);
    }
    drop(wanted);
    let back = things::back_buffer(chain).map_or(0, js::memory);
    if name.is_some() {
        // The old renderer's pictures of the same frame.
        crate::gpu::render::DUMP_RAW.store(true, Relaxed);
        crate::gpu::DUMP_AT.lock().push(crate::gpu::FLIPS_QUEUED.load(Relaxed) + 1);
    }
    let Some((number, steps, shots, lines, n, counts)) = layer::with(|l| {
        let mut shots = name.as_ref().map(|_| look::take(l));
        let watched = look::WATCH.load(Relaxed) != 0 && shots.is_none();
        if watched {
            look::WATCH.fetch_sub(1, Relaxed);
            look::take_buffers(l, shots.insert(Vec::new()));
        }
        let steps = l.rec.counts();
        let number = l.hand_over(None);
        let lines = l.next_trace();
        l.frame += 1;
        (number, steps, shots, lines, l.frame - 1, l.counts)
    }) else {
        return;
    };
    let Some(number) = frames::ran(number) else { return };
    let d = device();
    d.end_frame();
    if let Some(l) = lines {
        if look::FOLLOW.lock().is_some() {
            look::follow(&l, n);
        } else {
            look::trace(l, n, name.as_deref());
        }
    }
    if let Some(shots) = shots {
        d.gpu.wait(number);
        match name {
            Some(name) => look::write(shots, &name, back),
            None => look::watch(shots),
        }
    }
    if look::VERIFY.swap(false, Relaxed) {
        look::verify();
    }
    look::report(counts, steps);
}

/// Control commands, for development and tests.
pub fn command(a: &[&str]) -> Result<(), String> {
    if !usable() {
        return Err("the native renderer isn't on in this run".into());
    }
    match a {
        ["dump", name, rest @ ..] => *look::DUMP.lock() = Some((name.to_string(), 0, rest.first().and_then(|v| v.parse().ok()).unwrap_or(1))),
        ["trace", rest @ ..] => look::TRACE.store(rest.first().and_then(|v| v.parse().ok()).unwrap_or(1), Relaxed),
        ["report"] => look::REPORT.store(true, Relaxed),
        ["verify"] => look::VERIFY.store(true, Relaxed),
        ["census"] => look::toggle_census(),
        ["follow", text] => *look::FOLLOW.lock() = (*text != "off").then(|| (text.to_string(), Vec::new())),
        ["made"] => drop(look::MADE.fetch_xor(true, Relaxed)),
        ["peek", a, at, n] => {
            let x = |v: &str| u64::from_str_radix(v.trim_start_matches("0x"), 16).map_err(|_| "a number in hex");
            look::PEEK.lock().push((x(a)?, x(at)? as u32, x(n)? as u32));
        }
        ["words", a, rest @ ..] => look::words(a, rest.first().and_then(|v| v.parse().ok()).unwrap_or(4))?,
        ["watch", n, rest @ ..] => {
            look::ALIKE.store(rest == ["alike"], Relaxed);
            *look::WRITERS.lock() = Some(Default::default());
            look::WATCH.store(n.parse().map_err(|_| "a number of frames")?, Relaxed);
        }
        _ => return Err("native dump <name> [frames] | trace [frames] | report | verify | census | made | follow <text>|off | watch <frames> [alike] | peek <address> <byte> <words> | words <address, +offset, [pointer]+offset> [count]".into()),
    }
    Ok(())
}
