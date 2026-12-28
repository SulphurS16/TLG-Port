//! The native renderer in this game (docs/native/PLAN.md): the engine's own graphics layer, shaped like Direct3D 11, handed to our
//! recorder (`frame`) call by call instead of to the PS4's library.
//!
//! * `patch` puts our functions in place of the game's: one table, by address, the only machine code of this module.
//! * `js` reads the engine's objects and contexts as they lie in memory.
//! * `things` keeps the native half of each object; `pixels` and `tiling` read the game's textures.
//! * `layer` is the table and what its functions do.
//! * `frames` runs what is recorded, on a thread of its own; `flow` is what a frame needs around it; `screen` shows the picture.
//! * `look` is for development: pictures of the targets, traces, numbers. `watching` looks at every picture of a test run.

pub mod aim;
pub mod between;
mod bodies;
mod bones;
mod cloths;
pub mod detail;
pub mod eyes;
mod finishing;
pub mod flow;
pub mod frames;
pub mod heap;
pub mod hud;
mod jobs;
pub mod js;
mod known;
pub mod latency;
pub mod layer;
pub mod leaves;
pub mod lens;
mod loading;
pub mod locks;
pub mod look;
mod makers;
mod names;
mod newborn;
pub mod patch;
pub mod pixels;
pub mod prepare;
pub mod rays;
mod region;
pub mod resting;
mod room;
mod rules;
pub mod screen;
mod showing;
pub mod spare;
pub mod things;
pub mod tiling;
pub mod told;
pub mod turn;
pub mod upscaling;
pub mod view;
pub mod watching;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::*};
use tlg_config::exit;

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

/// The kept file couldn't be read: it is left as it is.
static LEAVE_CACHE: AtomicBool = AtomicBool::new(false);

/// Keeps the pipeline cache; whole at any time, should the program or the PC end meanwhile.
fn keep_cache(data: Vec<u8>) {
    use std::io::Write;
    if LEAVE_CACHE.load(Relaxed) {
        return;
    }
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
    let Some(f) = cache_file() else { return Vec::new() };
    // (A virus scanner or a backup may have it open for a moment.)
    let mut tries = 0;
    let mut d = loop {
        match std::fs::read(&f) {
            Ok(d) => break d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
            Err(e) if tries == 20 => {
                log(1, &format!("the pipeline cache can't be read, and is left as it is: {e}"));
                LEAVE_CACHE.store(true, Relaxed);
                return Vec::new();
            }
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(100)),
        }
        tries += 1;
    };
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

/// A recording couldn't be run: nothing goes on without it.
fn broken(number: u64, e: &str) {
    gone(&format!("recording {number}: {e}"))
}

/// The card or the window is gone for good: the game ends, with a message.
pub fn gone(e: &str) -> ! {
    ON.store(false, Release);
    log(2, &format!("stopped: {e}"));
    crate::config::user_error(&format!("the graphics stopped: {e}"), exit::said(exit::CARD).unwrap_or(""));
    crate::fatal_exit(exit::CARD, "the graphics device failed");
}

/// For a test (`fault driver`): as if the driver never came back from a call again.
pub static DEAF: AtomicBool = AtomicBool::new(false);
fn deaf() {
    while DEAF.load(Relaxed) {
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
}

/// A graphics driver that never comes back from a call left the game standing for good, without a word: a picture handed over once hung inside Windows and with it every other call of the driver's (the owner's
/// another port, its commit bf1a8f1, with NVIDIA's 621.40). So where nothing was handed over for a while the driver is asked something small, by a thread of its own, and without an answer for half a
/// minute the game says so and ends. (Looks are counted, not time: a PC that slept is no silent driver.)
fn watch_the_driver() -> Result<(), String> {
    const SILENT: u32 = 30;
    static ASKED: AtomicBool = AtomicBool::new(false);
    let second = || std::thread::sleep(std::time::Duration::from_secs(1));
    let ask = move || {
        let mut seen = 0;
        loop {
            second();
            let n = device().gpu.next_submission();
            if n == seen {
                ASKED.store(true, Release);
                deaf();
                device().gpu.finished();
                ASKED.store(false, Release);
            }
            seen = n;
        }
    };
    let look = move || {
        let mut looked = 0;
        loop {
            second();
            looked = if ASKED.load(Acquire) { looked + 1 } else { 0 };
            if looked >= SILENT {
                gone("the graphics driver doesn't answer any more");
            }
        }
    };
    std::thread::Builder::new().name("asks the card".into()).spawn(ask).map_err(|e| e.to_string())?;
    std::thread::Builder::new().name("watches the card".into()).spawn(look).map_err(|e| e.to_string())?;
    Ok(())
}

/// Waits until the device has finished a submission. (One it never finishes: nothing that comes after may use what it was to write.)
pub fn done(submission: u64) {
    if !device().gpu.wait(submission) {
        gone("the graphics card stopped answering");
    }
}

/// Before the program ends: the card finishes what it is at and gets nothing more.
pub fn last(most: std::time::Duration) {
    if let Some(d) = DEVICE.get() {
        d.write_met();
        d.gpu.ended();
    }
    if ON.load(Acquire) && !device().gpu.last(most) {
        log(1, "the card is still at work as the program ends");
    }
}

/// Where what the driver makes of programs is kept, for each card and driver by itself.
pub fn store_folder() -> Option<std::path::PathBuf> {
    cache_file().and_then(|f| Some(f.parent()?.join("programs")))
}

/// Opens the device. `prepares`: only to have the driver make programs (`prepare`), by more helpers, and behind everything else on this PC.
pub fn open_device(prepares: bool) -> Result<(), String> {
    gpu::set_log(log);
    if let Some(d) = crate::run_dir() {
        gpu::dumps_to(d.to_path_buf(), crate::log::redact_bytes);
    }
    let validate = std::env::var("TLG_NATIVE_VALIDATE").is_ok_and(|v| v == "1");
    crate::layers::prepare(crate::config::settings().overlays);
    upscaling::find_libraries();
    let card = std::env::var("TLG_GPU").unwrap_or_else(|_| crate::config::settings().gpu.clone());
    let card = if card.trim().eq_ignore_ascii_case("auto") { "" } else { card.trim() };
    room_for_dlss();
    // (The driver's own cache is only for devices that give out nothing to keep: it has room for some sixty megabytes with NVIDIA's, and all programs take more.)
    let g = gpu::Gpu::new(&[], validate, card, Some(&upscale::Wishes))?;
    if let Some(d) = cache_file().as_deref().and_then(|f| f.parent()) {
        let _ = std::fs::create_dir_all(d);
        g.guard_in(d);
    }
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    // (Before the game is played the whole processor has nothing better to do, and they are behind everything else on this PC: but for one, for whoever asks how far it is.)
    let (helpers, begin): (usize, fn(usize)) = if prepares { ((cores - 1).clamp(1, 24), preparer_begins) } else { ((cores / 2).clamp(1, 12), helper_begins) };
    let d = frame::Device::new(g, frame::Helpers { count: helpers, begin, save: keep_cache }, (cores / 4).clamp(1, 6))?;
    DEVICE.set(d).map_err(|_| "started twice")?;
    if !prepares {
        d.gpu.keep_memory_ready();
    }
    if store_folder().is_some_and(|f| d.keep_in(&f)) {
        // (What versions before kept is in its place.)
        if let Some(f) = cache_file() {
            let _ = std::fs::remove_file(f);
        }
    } else {
        g.know(&kept_cache());
    }
    Ok(())
}
/// A device is about to be made: the place in memory NVIDIA's driver needs for DLSS is free for it, or it is made without that.
pub fn room_for_dlss() {
    if !crate::mem::let_dlss_in() && upscale::has_dlss() {
        log(1, "DLSS is left out this time: something else in this process (an overlay, a recorder) holds the place in memory NVIDIA's driver needs for it");
        upscale::leave_out_dlss();
    }
}
/// The programs of the port's own that pictures need, made where nobody waits for them.
fn own_programs() {
    for (what, r) in [("the screen", screen::ready_programs()), ("pictures between", between::ready_programs()), ("upscalers", upscaling::ready_programs()), ("rays", rays::ready_programs())] {
        if let Err(e) = r {
            log(1, &format!("programs of the port's own, {what}: {e}"));
        }
    }
}
fn preparer_begins(i: usize) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
    crate::log::set_thread_name(&format!("prepares {i}"));
    // SAFETY: this thread.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
}

/// Opens the device, before the game's code runs.
pub fn start() -> Result<(), String> {
    open_device(false)?;
    prepare::note_met();
    let (d, g) = (device(), device().gpu);
    // (What is kept of programs lies at hand once it was read, whoever else wants the disk first.)
    let _ = std::thread::Builder::new().name("reads programs".into()).spawn(|| {
        crate::log::set_thread_name("reads programs");
        crate::thread::behind_all();
        device().read_store();
    });
    upscale::attach(g);
    layer::begin(0, frame::Recorder::new(d, false));
    layer::begin(1, frame::Recorder::new(d, true));
    frames::start(broken)?;
    flow::start()?;
    showing::start()?;
    let _ = frame::TIMED.set(|t| {
        latency::timed(t);
        if crate::spans::on() {
            let g = device().gpu;
            if let (Some(a), Some(b)) = (g.when(t.begun), g.when(t.over)) {
                crate::spans::card(false, ["a frame", "the engine's part", "a picture", "other", "contents", "work beside"][t.kind as usize % 6], 0, a, b);
            }
        }
    });
    watch_the_driver()?;
    ON.store(true, Release);
    log(0, &format!("open: {} ({}){}", g.caps.name, g.caps.driver, if g.validating() { ", with the validation layer" } else { "" }));
    log(0, if prepare::is_prepared() { "all of the game's programs are ready for this card" } else { "the game's programs aren't all ready for this card" });
    if !prepare::is_prepared() {
        // (Played before all is ready: at least nothing waits for those of the port's own.)
        let _ = std::thread::Builder::new().name("own programs".into()).spawn(|| {
            helper_begins(99);
            own_programs();
        });
    }
    Ok(())
}

/// Puts our functions in place of the game's, as its code is loaded.
pub fn install(p: &mut crate::patch::Patcher) {
    let watched = if heap::on() { heap::table() } else { Vec::new() };
    if let Err(e) = makers::patch(p) {
        log(1, &format!("makers are run as the engine has it: {e}"));
    }
    if let Err(e) = cloths::patch(p) {
        log(1, &format!("pieces of cloth are run as the engine has it: {e}"));
    }
    if let Err(e) = loading::patch(p) {
        log(1, &format!("the paintings after Continue stay as long as the game has them: {e}"));
    }
    if let Err(e) = lens::patch(p) {
        log(1, &format!("the field of view stays the game's: {e}"));
    }
    if let Err(e) = hud::patch(p) {
        log(1, &format!("the hints stay in the menus' area: {e}"));
    }
    match patch::install(p, &[aim::table(), lens::table(), detail::table(), hud::table(), region::table(), layer::table(), between::table(), turn::table(), bones::table(), jobs::table(), newborn::table(), resting::table(), names::functions(), locks::functions(), bodies::functions(), watched]) {
        Ok(n) => {
            log(0, &format!("{n} functions of the game's graphics layer taken over"));
            // (`TLG_JOBS=own`: the threads for jobs as they were, to compare with.)
            if jobs::kept() {
                return;
            }
            if let Err(e) = jobs::patch(p) {
                log(1, &format!("the engine's threads for jobs stay as they are: {e}"));
            }
        }
        Err(e) => {
            ON.store(false, Release);
            log(2, &format!("nothing of the game's graphics layer taken over: {e}"));
            crate::config::user_error("another version of the game", exit::said(exit::FILES).unwrap_or(""));
            crate::fatal_exit(exit::FILES, "another version of the game");
        }
    }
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
        ["stale"] => look::stale(),
        ["resources"] => look::resources()?,
        ["heap"] => heap::held()?,
        ["names"] => log(0, &names::told()),
        ["bodies"] => log(0, &bodies::told()),
        ["thing", a] => look::thing(u64::from_str_radix(a.trim_start_matches("0x"), 16).map_err(|_| "an address")?)?,
        ["memory"] => {
            for c in device().gpu.census() {
                log(0, &format!("memory type {} ({}{}{}): {} blocks of {} MiB, {} MiB of them used, the largest hole {} KiB, {} more than half empty", c.ty, if c.card { "the card's" } else { "the processor's" }, if c.linear { ", plain data" } else { ", pictures" }, if c.whole { ", one piece each" } else { "" }, c.blocks, c.held >> 20, c.used >> 20, c.largest_hole >> 10, c.emptier));
            }
        }
        ["tasks"] => {
            let p = crate::run_dir().ok_or("no folder")?.join("tasks.txt");
            std::fs::write(&p, jobs::tasks()).map_err(|e| e.to_string())?;
        }
        ["rooms", v @ ("on" | "off")] => look::rooms(*v == "on"),
        ["watch", v @ ("on" | "off")] => watching::set(*v == "on"),
        ["finish", v] => finishing::switch(v)?,
        ["latency", v] => latency::choose(v),
        ["latency"] => log(0, &latency::status()),
        ["between", v] => between::switch(v)?,
        ["rays", rest @ ..] => rays::control(rest),
        ["aim", v] => aim::TELL.store(*v == "on", Relaxed),
        ["particles", n] => upscaling::PARTICLES.store(n.parse::<f32>().map_err(|_| "how much a change by particles counts")?.to_bits(), Relaxed),
        ["join", v @ ("on" | "off")] => device().joins.store(*v == "on", Relaxed),
        ["gpu", n] => device().profile(n.parse().map_err(|_| "how many runs")?, false),
        ["gpu", n, "fine"] => device().profile(n.parse().map_err(|_| "how many runs")?, true),
        ["known", name] => {
            // (What play uses of the game's programs so far, for `known.txt`: `tools/native/known.py`.)
            let p = crate::run_dir().ok_or("no folder")?.join(format!("known-{name}.txt"));
            std::fs::write(&p, device().known()).map_err(|e| e.to_string())?;
            log(0, &format!("the programs known so far are in {}", p.display()));
        }
        ["turn", v] => turn::command(v)?,
        ["eyes", v] => eyes::command(v, None)?,
        ["eyes", v, name] => eyes::command(v, Some(name))?,
        ["check", "views", v] => things::CHECK.store(*v == "on", Relaxed),
        ["blind", v] => layer::BLIND.store(*v == "on", Relaxed),
        ["watch", "rest", v] => watching::REST.store(*v == "on", Relaxed),
        ["watch", "busy", ms] => watching::busy(ms.parse().map_err(|_| "milliseconds")?),
        ["follow", text] => *look::FOLLOW.lock() = (*text != "off").then(|| (text.to_string(), Vec::new())),
        ["made"] => drop(look::MADE.fetch_xor(true, Relaxed)),
        ["words", a, rest @ ..] => look::words(a, rest.first().and_then(|v| v.parse().ok()).unwrap_or(4))?,
        _ => return Err("native dump <name> [frames] | trace [frames] | report | join on|off | memory | stale | resources | heap | thing <address> | made | watch on|off | watch rest on|off | watch busy <ms> | follow <text>|off | words <address, +offset, [pointer]+offset> [count]".into()),
    }
    Ok(())
}
