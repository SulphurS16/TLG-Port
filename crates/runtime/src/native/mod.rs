//! The native renderer in this game (docs/native/PLAN.md): the engine's own graphics layer, shaped like Direct3D 11, handed to our
//! recorder (`frame`) call by call instead of to the PS4's library.
//!
//! * `patch` puts our functions in place of the game's: one table, by address, the only machine code of this module.
//! * `js` reads the engine's objects and contexts as they lie in memory.
//! * `things` keeps the native half of each object; `pixels` and `tiling` read the game's textures.
//! * `layer` is the table and what its functions do.
//! * `look` is for development: pictures of the targets, traces, numbers.
//!
//! `TLG_NATIVE=beside` runs it beside the old renderer, which still shows the picture and gives the game what it reads back; what
//! both draw can be compared target by target.

pub mod js;
pub mod layer;
pub mod look;
pub mod patch;
pub mod pixels;
pub mod things;
pub mod tiling;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::mpsc;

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

/// Whether this run draws natively as well.
pub fn wanted() -> bool {
    static W: OnceLock<bool> = OnceLock::new();
    *W.get_or_init(|| std::env::var("TLG_NATIVE").is_ok_and(|v| v == "beside"))
}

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

/// Keeps the pipeline cache; whole at any time, should the program end meanwhile.
fn keep_cache(data: Vec<u8>) {
    let Some(f) = cache_file() else { return };
    let t = f.with_extension("tmp");
    if let Err(e) = std::fs::write(&t, &data).and_then(|_| std::fs::rename(&t, &f)) {
        log(1, &format!("the pipeline cache isn't kept: {e}"));
    }
}

/// The helpers run behind the game's own threads.
fn helper_begins(i: usize) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
    crate::log::set_thread_name(&format!("helper {i}"));
    // SAFETY: this thread.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
}

/// A finished frame on its way to the device, and who waits for it.
type Job = (frame::Tape, mpsc::Sender<Result<u64, String>>);
static RUNNER: parking_lot::Mutex<Option<mpsc::Sender<Job>>> = parking_lot::Mutex::new(None);

/// Opens the device, before the game's code runs.
pub fn start() -> Result<(), String> {
    gpu::set_log(log);
    let cache = cache_file().and_then(|f| std::fs::read(f).ok()).unwrap_or_default();
    let validate = std::env::var("TLG_NATIVE_VALIDATE").is_ok_and(|v| v == "1");
    let g = gpu::Gpu::new(&cache, validate, None)?;
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let d = frame::Device::new(g, frame::Helpers { count: (cores / 2).clamp(1, 12), begin: helper_begins, save: keep_cache }, (cores / 4).clamp(1, 6))?;
    DEVICE.set(d).map_err(|_| "started twice")?;
    layer::begin(frame::Recorder::new(d));
    let (tx, rx) = mpsc::channel::<Job>();
    *RUNNER.lock() = Some(tx);
    // (Threads of the game have small stacks, too small for a graphics driver.)
    std::thread::Builder::new()
        .name("native frames".into())
        .spawn(move || {
            crate::log::set_thread_name("native frames");
            while let Ok((tape, done)) = rx.recv() {
                let _ = done.send(device().run(tape));
            }
        })
        .map_err(|e| e.to_string())?;
    ON.store(true, Release);
    log(0, &format!("open beside the old renderer: {} ({}), pipeline cache {} KiB{}", g.caps.name, g.caps.driver, cache.len() >> 10, if g.validating() { ", with the validation layer" } else { "" }));
    Ok(())
}

/// Puts our functions in place of the game's, as its code is loaded.
pub fn install(p: &mut crate::patch::Patcher) {
    match patch::install(p, &[layer::table()]) {
        Ok(n) => log(0, &format!("{n} functions of the game's graphics layer taken over")),
        Err(e) => {
            ON.store(false, Release);
            log(2, &format!("nothing of the game's graphics layer taken over: {e}"));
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
    let Some((tape, shots, lines, n, counts)) = layer::with(|l| {
        let mut shots = name.as_ref().map(|_| look::take(l));
        let watched = look::WATCH.load(Relaxed) != 0 && shots.is_none();
        if watched {
            look::WATCH.fetch_sub(1, Relaxed);
            look::take_buffers(l, shots.insert(Vec::new()));
        }
        let tape = l.rec.finish();
        let lines = l.trace.take();
        if look::TRACE.load(Relaxed) > 0 {
            look::TRACE.fetch_sub(1, Relaxed);
            l.trace = Some(Vec::new());
        } else if look::FOLLOW.lock().is_some() {
            l.trace = Some(Vec::new());
        }
        l.frame += 1;
        (tape, shots, lines, l.frame - 1, l.counts)
    }) else {
        return;
    };
    let steps = tape.counts();
    let (tx, rx) = mpsc::channel();
    let sent = RUNNER.lock().as_ref().is_some_and(|r| r.send((tape, tx)).is_ok());
    let ran = if sent { rx.recv().unwrap_or(Err("the thread for frames ended".into())) } else { Err("no thread for frames".into()) };
    let number = match ran {
        Ok(n) => n,
        Err(e) => {
            ON.store(false, Release);
            log(2, &format!("stopped in frame {n}: {e}"));
            return;
        }
    };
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
        ["watch", n, rest @ ..] => {
            look::ALIKE.store(rest == ["alike"], Relaxed);
            *look::WRITERS.lock() = Some(Default::default());
            look::WATCH.store(n.parse().map_err(|_| "a number of frames")?, Relaxed);
        }
        _ => return Err("native dump <name> [frames] | trace [frames] | report | verify | census | made | follow <text>|off | watch <frames> [alike] | peek <address> <byte> <words>".into()),
    }
    Ok(())
}
