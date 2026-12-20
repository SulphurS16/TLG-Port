//! GPU emulation front end: submission queues, compute rings and events.

/// The game's 2D interface area (menus, prompts, subtitles): its size in
/// percent of the screen's height (PC Settings `hud_size`) and, on pictures
/// wider than 16:9, a 16:9 area in the middle. f32 bits; 0: not set.
static UI_SCALE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The menus and HUD size changed (percent).
pub fn set_ui_scale(pct: u32) {
    UI_SCALE.store((pct.clamp(50, 150) as f32 / 100.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
}

fn ui_scale() -> f32 {
    match UI_SCALE.load(std::sync::atomic::Ordering::Relaxed) {
        0 => 1.0,
        b => f32::from_bits(b),
    }
}

/// The game renders a picture wider or taller than 16:9 (its interface then
/// keeps a 16:9 area).
pub static UI_NOT_16_9: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The game's render size (width << 32 | height; 0 before the executable
/// loads).
pub static RENDER_SIZE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The size the game renders its scene at (width << 32 | height): the render
/// size, or below it while upscaling (`upscale::render_scale`); 0 before the
/// game's display mode is set (then RENDER_SIZE).
pub static SCENE_SIZE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The scene's size (`SCENE_SIZE`, else the render size).
pub fn scene_size() -> (u32, u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let s = match SCENE_SIZE.load(Relaxed) {
        0 => RENDER_SIZE.load(Relaxed),
        s => s,
    };
    ((s >> 32) as u32, s as u32)
}

/// The scene's sub-pixel jitter for the upscalers, in pixels of the render
/// size (x and y as f32 bits; 0: none): `scene_jitter`.
pub static JITTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The `jitter` control command set JITTER (applied without an upscaler).
pub static JITTER_DEBUG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The viewport offset that jitters a draw: the scene's draws only - those
/// that test depth into a viewport of the whole render size or half of it
/// (the game's half-size transparents), at that viewport's scale. Shadow
/// maps, full-screen passes and the interface keep theirs. Debug:
/// TLG_JITTER_TEST=<x>,<y> (pixels) holds a fixed offset.
pub fn scene_jitter(vp_w: f32, vp_h: f32, depth_test: bool) -> Option<(f32, f32)> {
    use std::sync::atomic::Ordering::Relaxed;
    static TEST: std::sync::OnceLock<Option<(f32, f32)>> = std::sync::OnceLock::new();
    let test = *TEST.get_or_init(|| {
        let v = std::env::var("TLG_JITTER_TEST").ok()?;
        let (x, y) = v.split_once(',')?;
        Some((x.trim().parse().ok()?, y.trim().parse().ok()?))
    });
    let bits = JITTER.load(Relaxed);
    let (jx, jy) = match test {
        Some(t) => t,
        // (No upscaler now: no jitter, whatever the last one left.)
        None if bits == 0 || (!upscale::active() && !JITTER_DEBUG.load(Relaxed)) => return None,
        None => (f32::from_bits((bits >> 32) as u32), f32::from_bits(bits as u32)),
    };
    if !depth_test {
        return None;
    }
    let (rw, rh) = scene_size();
    let (rw, rh) = (rw as f32, rh as f32);
    if rw <= 0.0 || rh <= 0.0 {
        return None;
    }
    let near = |a: f32, b: f32| (a - b).abs() <= 1.0;
    let k = if near(vp_w, rw) && near(vp_h.abs(), rh) {
        1.0
    } else if near(vp_w, rw / 2.0) && near(vp_h.abs(), rh / 2.0) {
        0.5
    } else {
        return None;
    };
    Some((jx * k, jy * k))
}

/// Whether the interface is drawn anywhere but the whole picture (a draw's
/// target size decides the 16:9 part: `ui_area`).
pub fn ui_area_active() -> bool {
    ui_scale() != 1.0 || UI_NOT_16_9.load(std::sync::atomic::Ordering::Relaxed)
}

/// The interface area in a `w` x `h` target: x, y, width, height - the
/// largest 16:9 area in the middle, at the menus and HUD size.
pub fn ui_area(w: f32, h: f32) -> (f32, f32, f32, f32) {
    let s = ui_scale();
    let (bw, bh) = if w * 9.0 > h * 16.0 { (h * 16.0 / 9.0, h) } else { (w, w * 9.0 / 16.0) };
    let (aw, ah) = (bw * s, bh * s);
    ((w - aw) / 2.0, (h - ah) / 2.0, aw, ah)
}

pub mod copier;
pub mod cp;
pub mod cpuwatch;
pub mod desc;
pub mod lazywb;
pub mod manifest;
pub mod pcompile;
pub mod pm4;
pub mod prepahead;
pub mod rec;
pub mod render;
pub mod resources;
pub mod suballoc;
pub mod shaders;
pub mod texdump;
pub mod tiling;
pub mod upscale;
pub mod shader_dump;
pub mod vk;
pub mod wbprobe;
pub mod writes;

use cp::{CommandProcessor, Engine, Hooks, Stream};
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

pub struct FlipRequest {
    pub handle: i32,
    pub index: i32,
    pub mode: u32,
    pub arg: i64,
}

pub struct Submission {
    pub dcb: Vec<(u64, u32)>,
    pub ccb: Vec<(u64, u32)>,
    pub flip: Option<FlipRequest>,
    /// Command words fetched at submission (see `cp::capture`).
    pub captured: cp::Captured,
    /// When the title submitted it (frame pacing attribution).
    pub submitted: std::time::Instant,
}

fn pm4_check() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TLG_PM4_CHECK").is_some())
}

fn read_dwords(addr: u64, n: u32) -> Vec<u32> {
    (0..n as u64).map(|i| unsafe { std::ptr::read_volatile((addr + 4 * i) as *const u32) }).collect()
}

struct GfxQueue {
    pending: Mutex<VecDeque<Submission>>,
    cv: Condvar,
    /// Signalled whenever a submission has been processed (back-pressure).
    done: Condvar,
}

pub struct ComputeRing {
    pub base: u64,
    pub size_dw: u32,
    pub read_ptr_addr: u64,
    pub read_dw: u32,
    pub pending_to: Option<u32>,
}

struct ComputeQueue {
    ring: Mutex<ComputeRing>,
    cv: Condvar,
    /// The queue's command processor and the rung range under way: run by
    /// the queue's thread or, while it waits, by the graphics CP
    /// (`run_compute_inline`).
    exec: Mutex<QueueExec>,
}

/// A compute queue's command processor (resumable: `nonblocking`) and the
/// range of its ring being executed.
struct QueueExec {
    cp: CommandProcessor,
    hooks: render::VkHooks,
    run: Option<RangeRun>,
}

/// A rung range [from, to) of a compute ring, wrapping at its end: the piece
/// `s` executes starts at `pos`.
struct RangeRun {
    base: u64,
    size: u32,
    from: u32,
    to: u32,
    rptr: u64,
    pos: u32,
    s: Stream,
}

enum Progress {
    /// Nothing rung.
    Idle,
    /// A memory wait not met yet (the stream stays on it).
    Blocked,
    /// Stopped by the caller between packets.
    Paused,
    /// A range executed, committed and submitted, its read pointer written.
    Done,
}

/// Goes on with compute queue `vq`: starts the next rung range when none is
/// under way and executes it until a memory wait is not met (Blocked),
/// `stop` asks (checked every 16 packets: Paused), or the range is done
/// (Done).
fn advance(cq: &ComputeQueue, vq: usize, ex: &mut QueueExec, stop: &mut dyn FnMut() -> bool) -> Progress {
    if ex.run.is_none() {
        let (base, size, from, to, rptr) = {
            let mut r = cq.ring.lock();
            let Some(p) = r.pending_to.take() else {
                set_qphase(vq, phase::IDLE, 0);
                return Progress::Idle;
            };
            (r.base, r.size_dw, r.read_dw, p & (r.size_dw - 1), r.read_ptr_addr)
        };
        // The title may have written guest memory before ringing: textures
        // and cached buffers this queue's work reads are validated again.
        render::with_queue(vq, |r| r.new_epoch(render::EpochKind::Compute));
        let s = if from == to { Stream::empty() } else { Stream::new(base + from as u64 * 4, if to > from { to } else { size } - from) };
        ex.run = Some(RangeRun { base, size, from, to, rptr, pos: from, s });
    }
    let QueueExec { cp, hooks, run } = ex;
    let r = run.as_mut().unwrap();
    let mut n = 0u32;
    while r.pos != r.to {
        match cp.step(&mut r.s, Engine::Compute, hooks) {
            cp::Step::Ok => {
                n += 1;
                if n % 16 == 0 && stop() {
                    return Progress::Paused;
                }
            }
            cp::Step::Blocked => return Progress::Blocked,
            cp::Step::Done => {
                // (Wrapping: the rest from the ring's start.)
                r.pos = if r.to > r.pos { r.to } else { 0 };
                if r.pos != r.to {
                    r.s = Stream::new(r.base + r.pos as u64 * 4, r.to - r.pos);
                }
            }
        }
    }
    set_qphase(vq, phase::SUBMIT_WAIT, r.to as u64);
    cp.commit(hooks);
    render::with_queue(vq, |rd| rd.submit_batch(Vec::new()));
    if std::env::var_os("TLG_COMPUTE_LOG").is_some() {
        let mut words = Vec::new();
        let mut p = r.from;
        while p != r.to && words.len() < 64 {
            words.push(format!("{:08x}", unsafe { std::ptr::read_volatile((r.base + p as u64 * 4) as *const u32) }));
            p = (p + 1) % r.size;
        }
        crate::info!("compute vq {vq}: executed [{:#x}, {:#x}) packets {}: {}", r.from, r.to, cp.stats.packets, words.join(" "));
    }
    cq.ring.lock().read_dw = r.to;
    if r.rptr != 0 {
        unsafe { std::ptr::write_volatile(r.rptr as *mut u32, r.to) };
    }
    *run = None;
    Progress::Done
}

/// The graphics CP goes on with each compute queue no other thread is
/// running (`tune cs_on_gfx`), until the queue blocks, has nothing rung or
/// `stop` (checked every 16 packets) says so: between its own packets
/// (`service_compute`) and in its memory waits, where `stop` is the wait
/// being met. The work a graphics wait is for is often a compute queue's,
/// which its thread would record only after waking and taking the renderer
/// lock (in the Trico battle ~3 ms per wait for ~1.2 ms of work). True when
/// a queue went on.
pub fn run_compute_inline(stop: &mut dyn FnMut() -> bool) -> bool {
    GFX_SERVICE_TSC.store(unsafe { core::arch::x86_64::_rdtsc() }, Ordering::Relaxed);
    let mut any = false;
    let mut again = false;
    // (Lowest queue first: queue 13 hands the graphics CP its work back.)
    for vq in 0..CQ_MAX.load(Ordering::Acquire) {
        let p = CQ_PTRS[vq].load(Ordering::Acquire);
        if p.is_null() {
            continue;
        }
        // SAFETY: mapped queues are leaked (`map_compute_queue`).
        let cq: &'static ComputeQueue = unsafe { &*p };
        let Some(mut ex) = cq.exec.try_lock() else { continue };
        let before = ex.cp.stats.packets;
        let p = advance(cq, vq, &mut ex, stop);
        again |= matches!(p, Progress::Paused);
        any |= ex.cp.stats.packets != before || matches!(p, Progress::Done);
        if any && stop() {
            // (The queues after it: at the next look.)
            again = true;
            break;
        }
    }
    // (Work left: looked at again at the graphics CP's next packet.)
    SERVICE_AGAIN.set(again);
    if any && render::perf_on() {
        INLINE_RUNS.fetch_add(1, Ordering::Relaxed);
    }
    any
}

/// TLG_PERF: `run_compute_inline` calls that went on with a compute queue.
pub static INLINE_RUNS: AtomicU64 = AtomicU64::new(0);

/// Mapped compute queues by virtual queue number, and one past the highest:
/// the graphics CP looks at them between packets without `COMPUTE`'s lock.
static CQ_PTRS: [std::sync::atomic::AtomicPtr<ComputeQueue>; 64] = [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; 64];
static CQ_MAX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Doorbells rung so far (`ding_dong`).
static DOORBELLS: AtomicU64 = AtomicU64::new(0);
/// When the graphics CP last looked for compute work (TSC; 0: it went idle).
static GFX_SERVICE_TSC: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The doorbell count, label generation and TSC at the graphics CP's
    /// last look for compute work, and whether a queue it ran has work left.
    static SERVICE_SEEN: std::cell::Cell<(u64, u64, u64)> = const { std::cell::Cell::new((u64::MAX, 0, 0)) };
    static SERVICE_AGAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The graphics CP between its packets (`tune cs_on_gfx`): when a doorbell
/// rang, labels changed (a wait of a compute queue may be met, also in GPU
/// order), 100 us passed (the title's CPU writes are seen by polling) or a
/// queue has work left, the compute queues that can go on run here, up to 16
/// packets each, interleaved with its own.
/// (`cs_on_gfx 2`: only while the graphics CP waits or is idle - the
/// compute queues' work fills its waits; between packets it only keeps
/// their threads off.)
#[inline]
pub fn service_compute() {
    let mode = crate::tune::get(crate::tune::CS_ON_GFX);
    if mode == 0 {
        return;
    }
    let now = unsafe { core::arch::x86_64::_rdtsc() };
    GFX_SERVICE_TSC.store(now, Ordering::Relaxed);
    if mode == 2 {
        return;
    }
    let seen = (DOORBELLS.load(Ordering::Relaxed), render::label_gen());
    let (bells, labels, t) = SERVICE_SEEN.get();
    let poll = crate::hle::kernel::time::tsc_hz_or(0) / 10_000;
    if (bells, labels) == seen && now.wrapping_sub(t) < poll && !SERVICE_AGAIN.get() {
        return;
    }
    SERVICE_SEEN.set((seen.0, seen.1, now));
    run_compute_inline(&mut || true);
}

/// Whether the graphics CP runs the compute queues now (`tune cs_on_gfx`:
/// it looked for their work within `cs_defer_us`).
fn gfx_services_compute() -> bool {
    if crate::tune::get(crate::tune::CS_ON_GFX) == 0 {
        return false;
    }
    let t = GFX_SERVICE_TSC.load(Ordering::Relaxed);
    let defer = (crate::tune::get(crate::tune::CS_DEFER_US).max(0) as u64).saturating_mul(crate::hle::kernel::time::tsc_hz_or(0) / 1_000_000);
    t != 0 && unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t) < defer
}

/// The graphics CP goes idle (no submission queued): the compute queues'
/// threads run them again at once.
fn compute_handback() {
    if GFX_SERVICE_TSC.swap(0, Ordering::Relaxed) == 0 {
        return;
    }
    for vq in 0..CQ_MAX.load(Ordering::Acquire) {
        let p = CQ_PTRS[vq].load(Ordering::Acquire);
        if !p.is_null() {
            // SAFETY: mapped queues are leaked (`map_compute_queue`).
            unsafe { &*p }.cv.notify_one();
        }
    }
}

static GFX: OnceLock<GfxQueue> = OnceLock::new();
static COMPUTE: Mutex<Vec<Option<&'static ComputeQueue>>> = Mutex::new(Vec::new());
static EOP_EVENTS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
pub static SUBMITS: AtomicU64 = AtomicU64::new(0);
pub static FRAMES: AtomicU64 = AtomicU64::new(0);
/// Frames the title has handed over: what `FRAMES` counts to once each is processed.
pub static FLIPS_QUEUED: AtomicU64 = AtomicU64::new(0);
/// The frames whose images are wanted (`dump_images`).
pub static DUMP_AT: parking_lot::Mutex<Vec<u64>> = parking_lot::Mutex::new(Vec::new());
/// CPU time the GPU thread has used (user + kernel, 100 ns units; TLG_PERF):
/// its work without waits, a measure that other GPU load hardly moves.
pub static GFX_CPU_100NS: AtomicU64 = AtomicU64::new(0);

/// This thread's CPU time (user + kernel) in 100 ns units.
fn thread_cpu_100ns() -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut e, mut k, mut u) = (z, z, z, z);
    if unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) } == 0 {
        return 0;
    }
    let ft = |f: FILETIME| ((f.dwHighDateTime as u64) << 32) | f.dwLowDateTime as u64;
    ft(k) + ft(u)
}
/// CPU-write epochs (see `render::Renderer::new_epoch`): a sequence number
/// bumped whenever the title may have written guest memory for the GPU, and
/// its value at the last graphics submission / compute queue doorbell. A
/// validation done at sequence V holds for graphics work while V >= the
/// graphics epoch (likewise for compute queues): within one, guest memory
/// changes only through GPU work and the CP (both tracked).
pub static CPU_EPOCH: AtomicU64 = AtomicU64::new(0);
pub static GFX_EPOCH: AtomicU64 = AtomicU64::new(0);
pub static CS_EPOCH: AtomicU64 = AtomicU64::new(0);
thread_local! {
    /// Epoch validations made by this thread must reach (set per command).
    pub static REQUIRED_EPOCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// GPU-thread activity for the stall watchdog: phase in the top byte, a
/// phase-specific argument (usually a guest address) in the low 56 bits.
pub static PHASE: AtomicU64 = AtomicU64::new(0);
pub static PROGRESS: AtomicU64 = AtomicU64::new(0);
/// Per-queue activity for compute rings (index = virtual queue id).
pub static QPHASE: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];
pub static QPROGRESS: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];

#[inline]
pub fn set_qphase(q: usize, p: u8, arg: u64) {
    if let (Some(ph), Some(pr)) = (QPHASE.get(q), QPROGRESS.get(q)) {
        ph.store(((p as u64) << 56) | (arg & ((1 << 56) - 1)), Ordering::Relaxed);
        pr.fetch_add(1, Ordering::Relaxed);
    }
}

pub mod phase {
    pub const IDLE: u8 = 0;
    pub const PACKET: u8 = 1;
    pub const WAIT_REG_MEM: u8 = 2;
    pub const DRAW: u8 = 3;
    pub const DISPATCH: u8 = 4;
    pub const SUBMIT_WAIT: u8 = 5;
    pub const PIPELINE: u8 = 6;
    pub const UPLOAD: u8 = 7;
    pub const FLIP_WAIT: u8 = 8;
    pub const NAMES: [&str; 9] = ["idle", "packet", "WAIT_REG_MEM", "draw", "dispatch", "submit+wait", "pipeline creation", "texture upload", "flip wait"];
}

#[inline]
pub fn set_phase(p: u8, arg: u64) {
    PHASE.store(((p as u64) << 56) | (arg & ((1 << 56) - 1)), Ordering::Relaxed);
    PROGRESS.fetch_add(1, Ordering::Relaxed);
}

/// Before the OS itself reads or writes guest memory [addr, addr+len) (file
/// I/O): GPU-written pages kept inaccessible there (lazy write-back, the
/// write-back probe) made current and accessible - the OS fails such
/// accesses instead of faulting.
pub fn os_access(addr: u64, len: u64) {
    lazywb::touch(addr, len);
    wbprobe::touch(addr, len);
    cpuwatch::touch(addr, len);
}

/// Logs what the graphics ring and every compute ring are doing (diagnosing hangs).
pub fn dump_state() {
    let fmt = |ph: u64| format!("{} {:#x}", phase::NAMES.get((ph >> 56) as usize).copied().unwrap_or("?"), ph & ((1 << 56) - 1));
    let mut s = format!(
        "GPU: gfx {} (progress {}), queued submissions {}, flips {}",
        fmt(PHASE.load(Ordering::Relaxed)),
        PROGRESS.load(Ordering::Relaxed),
        GFX.get().map(|q| q.pending.lock().len()).unwrap_or(0),
        FRAMES.load(Ordering::Relaxed)
    );
    for q in 1..64 {
        let ph = QPHASE[q].load(Ordering::Relaxed);
        let pr = QPROGRESS[q].load(Ordering::Relaxed);
        if pr != 0 {
            s.push_str(&format!("\n  compute queue {q}: {} (progress {pr})", fmt(ph)));
        }
    }
    crate::info!("{s}");
}

/// Logs when the GPU thread makes no progress for 500 ms while busy.
fn watchdog() {
    let mut last = PROGRESS.load(Ordering::Relaxed);
    let mut since = std::time::Instant::now();
    let mut reported = false;
    let mut tick = 0u64;
    let mut perf_prev: Option<PerfSnap> = None;
    let mut qlast = [0u64; 64];
    let mut qsince = [std::time::Instant::now(); 64];
    let mut qreported = [false; 64];
    loop {
        std::thread::sleep(std::time::Duration::from_millis(100));
        tick += 1;
        if tick % 2 == 0 {
            pool_watch(tick);
        }
        if tick % 10 == 0 {
            perf_log(&mut perf_prev);
        }
        if tick % 20 == 0 && std::env::var_os("TLG_PERF").is_some() {
            let v: Vec<String> = cp::OPCODES.iter().enumerate().filter_map(|(i, c)| {
                let n = c.load(Ordering::Relaxed);
                (n != 0).then(|| format!("{}{:#04x}:{}", if i >= 256 { "c" } else { "" }, i & 0xFF, n))
            }).collect();
            crate::info!("pm4 opcodes: {}", v.join(" "));
        }
        for q in 1..64 {
            let now = QPROGRESS[q].load(Ordering::Relaxed);
            let ph = QPHASE[q].load(Ordering::Relaxed);
            if now != qlast[q] || (ph >> 56) as u8 == phase::IDLE {
                if qreported[q] {
                    crate::warn!("compute queue {q} stall over after {} ms", qsince[q].elapsed().as_millis());
                }
                qlast[q] = now;
                qsince[q] = std::time::Instant::now();
                qreported[q] = false;
            } else if !qreported[q] && qsince[q].elapsed() > std::time::Duration::from_millis(500) {
                qreported[q] = true;
                crate::warn!(
                    "compute queue {q} stall: no progress for {} ms in {} ({:#x})",
                    qsince[q].elapsed().as_millis(),
                    phase::NAMES.get((ph >> 56) as usize).copied().unwrap_or("?"),
                    ph & ((1 << 56) - 1)
                );
            }
        }
        let now = PROGRESS.load(Ordering::Relaxed);
        let ph = PHASE.load(Ordering::Relaxed);
        if now != last || (ph >> 56) as u8 == phase::IDLE {
            if reported {
                crate::warn!("GPU stall over after {} ms", since.elapsed().as_millis());
            }
            last = now;
            since = std::time::Instant::now();
            reported = false;
            continue;
        }
        if !reported && since.elapsed() > std::time::Duration::from_millis(500) {
            reported = true;
            let p = (ph >> 56) as usize;
            crate::warn!(
                "GPU stall: no progress for {} ms in {} ({:#x}); queued submissions {}",
                since.elapsed().as_millis(),
                phase::NAMES.get(p).copied().unwrap_or("?"),
                ph & ((1 << 56) - 1),
                GFX.get().map(|q| q.pending.lock().len()).unwrap_or(0)
            );
        }
    }
}
/// Image dump requested through the control channel (taken at the next flip).
pub static DUMP_REQUEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The renderer report (and the GPU profile since the last one) is printed
/// after the next submission (`report` control command).
pub static REPORT_REQUEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Placeholder renderer: records work until the Vulkan backend handles it.
pub struct NullRenderer {
    pub logged: u64,
    /// Graphics queue: EOP interrupts signal the registered graphics events.
    pub gfx: bool,
}

impl Hooks for NullRenderer {
    fn draw(&mut self, cp: &CommandProcessor, kind: &'static str, count: u32, index_addr: u64) {
        let r = &cp.regs;
        let vs = ((r.sh(0x2C48) as u64) | ((r.sh(0x2C49) as u64) << 32)) << 8;
        let ps = ((r.sh(0x2C08) as u64) | ((r.sh(0x2C09) as u64) << 32)) << 8;
        shader_dump::dump("vs", vs, &r.sh[0x4C..0x5C]);
        if ps != 0 {
            shader_dump::dump("ps", ps, &r.sh[0x0C..0x1C]);
        }
        for st in [gcn::translate::Stage::Vertex, gcn::translate::Stage::Fragment] {
            if st == gcn::translate::Stage::Fragment && ps == 0 {
                continue;
            }
            match shaders::prepare(&shaders::StageRegs { stage: st, regs: &cp.regs }) {
                Ok(p) => {
                    if self.logged < 12 {
                        crate::debug!("{:?} {:#x} resources: {:?}", st, p.addr, p.resources);
                    }
                }
                Err(e) => report_once(&e),
            }
        }
        if self.logged < 8 {
            self.logged += 1;
            let r = &cp.regs;
            crate::debug!(
                "{}: draw {} count {} idx {:#x} vs {:#x} ps {:#x} cb0 {:#x} markers {:?}",
                cp.name,
                kind,
                count,
                index_addr,
                ((r.sh(0x2C48) as u64) | ((r.sh(0x2C49) as u64) << 32)) << 8,
                ((r.sh(0x2C08) as u64) | ((r.sh(0x2C09) as u64) << 32)) << 8,
                (r.ctx(0xA318) as u64) << 8,
                cp.markers
            );
        }
    }
    fn dispatch(&mut self, cp: &CommandProcessor, x: u32, y: u32, z: u32) {
        let cs = ((cp.regs.sh(0x2E0C) as u64) | ((cp.regs.sh(0x2E0D) as u64) << 32)) << 8;
        shader_dump::dump("cs", cs, &cp.regs.sh[0x240..0x250]);
        if let Err(e) = shaders::prepare(&shaders::StageRegs { stage: gcn::translate::Stage::Compute, regs: &cp.regs }) {
            report_once(&e);
        }
        if self.logged < 8 {
            self.logged += 1;
            crate::debug!(
                "{}: dispatch {}x{}x{} cs {:#x} markers {:?}",
                cp.name,
                x,
                y,
                z,
                ((cp.regs.sh(0x2E0C) as u64) | ((cp.regs.sh(0x2E0D) as u64) << 32)) << 8,
                cp.markers
            );
        }
    }
    fn flush(&mut self, _cp: &CommandProcessor) {}
    fn commit(&mut self, _cp: &CommandProcessor, actions: Vec<cp::EopAction>) {
        for a in &actions {
            a.perform();
        }
    }
    fn sync_range(&mut self, _cp: &CommandProcessor, _addr: u64, _len: u64) {}
}

/// Delivers a graphics end-of-pipe interrupt to registered event queues.
pub fn graphics_eop_interrupt() {
    let evs = EOP_EVENTS.lock().clone();
    for (eq, id) in evs {
        if let Some(q) = unsafe { crate::hle::kernel::equeue::from_handle(eq) } {
            q.trigger(id, crate::hle::kernel::equeue::EVFILT_GRAPHICS, None, None);
        }
    }
}

pub fn add_eop_event(eq: u64, id: u64) {
    EOP_EVENTS.lock().push((eq, id));
    if let Some(q) = unsafe { crate::hle::kernel::equeue::from_handle(eq) } {
        q.add(id, crate::hle::kernel::equeue::EVFILT_GRAPHICS, 0, 0);
    }
}

pub fn remove_eop_event(eq: u64, id: u64) {
    EOP_EVENTS.lock().retain(|&(e, i)| !(e == eq && i == id));
    if let Some(q) = unsafe { crate::hle::kernel::equeue::from_handle(eq) } {
        q.remove(id, crate::hle::kernel::equeue::EVFILT_GRAPHICS);
    }
}

fn gfx_queue() -> &'static GfxQueue {
    GFX.get_or_init(|| {
        let q = GfxQueue { pending: Mutex::new(VecDeque::new()), cv: Condvar::new(), done: Condvar::new() };
        crate::thread::spawn_host("GPU-gfx", 16 << 20, Box::new(gfx_thread)).expect("gpu thread");
        crate::thread::spawn_host("GPU-watchdog", 1 << 20, Box::new(watchdog)).expect("gpu watchdog");
        q
    })
}

/// Command buffers (and the indirect buffers they call) snapshotted at
/// submission and executed from the snapshot (`tune pm4_capture`), instead
/// of read live as the hardware does: for titles that rewrite submitted
/// command buffers while our command processor still lags behind (the
/// earlier port's title patched them after submission instead, which only
/// live reading follows). TLG's case: the knob.
fn pm4_capture() -> bool {
    crate::tune::get(crate::tune::PM4_CAPTURE) != 0
}

pub fn submit(mut s: Submission) {
    if s.flip.is_some() {
        FLIPS_QUEUED.fetch_add(1, Ordering::Relaxed);
    }
    if pm4_capture() || pm4_check() {
        let t0 = std::time::Instant::now();
        let roots: Vec<(u64, u32)> = s.dcb.iter().chain(s.ccb.iter()).copied().filter(|&(a, n)| a != 0 && n != 0).collect();
        s.captured = cp::capture(&roots);
        // (TLG_PERF: the capture is between the title's submission and the CP.)
        CAPTURE_STATS[0].fetch_add(1, Ordering::Relaxed);
        CAPTURE_STATS[1].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        CAPTURE_STATS[2].fetch_add(s.captured.values().map(|w| w.len() as u64).sum(), Ordering::Relaxed);
    }
    let q = gfx_queue();
    SUBMITS.fetch_add(1, Ordering::Relaxed);
    let mut g = q.pending.lock();
    g.push_back(s);
    q.cv.notify_one();
    // Back-pressure: like a full submission ring, keep the title from running
    // far ahead of the GPU. Titles recycle per-frame memory (constants,
    // dynamic buffers) on their own schedule; with our command processor
    // lagging many submissions behind, draws would read later frames' data.
    // TLG_GPU_QUEUE_LIMIT (default 6, 0 = unlimited); waits at most
    // TLG_GPU_QUEUE_WAIT_MS (default 250) ms.
    static LIMIT: OnceLock<(usize, u64)> = OnceLock::new();
    let (limit, wait_ms) = *LIMIT.get_or_init(|| {
        let n = std::env::var("TLG_GPU_QUEUE_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
        let ms = std::env::var("TLG_GPU_QUEUE_WAIT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(250);
        (n, ms)
    });
    if limit > 0 {
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(wait_ms);
        while g.len() > limit {
            if q.done.wait_until(&mut g, deadline).timed_out() {
                break;
            }
        }
    }
}

/// TLG_PERF: submissions captured, their capture time (ns) and dwords.
pub static CAPTURE_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// TLG_PERF frame tail, summed over frames (ns after the graphics CP finished
/// a frame): frames, its last batch's fence, its actions performed, the
/// title's next submission, the CP taking it up.
pub static TAIL_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn gfx_thread() {
    crate::log::set_thread_name("GPU-gfx");
    crate::thread::raise_priority();
    let q = gfx_queue();
    let mut cp = CommandProcessor::new("gfx");
    cp.trace = crate::log::enabled(crate::log::Level::Trace);
    let mut hooks = render::VkHooks { fallback: NullRenderer { logged: 0, gfx: true } };
    let mut busy = std::time::Duration::ZERO;
    let mut processed: u64 = 0;
    let started = std::time::Instant::now();
    let mut frame_end: Option<u64> = None;
    // (Experiment `tune gfx_core`: applied when it changes.)
    let mut core = (-1i64, 0i64, -1i64, 0i64);
    loop {
        let want = (crate::tune::get(crate::tune::GFX_CORE), crate::tune::get(crate::tune::GFX_CORE_SOFT), crate::tune::get(crate::tune::CS_CORE), crate::tune::get(crate::tune::CCD_SPLIT));
        if want != core {
            core = want;
            crate::info!("gfx_core: {}", crate::thread::dedicate_core(core.0, core.1 != 0, core.2, core.3));
        }
        set_phase(phase::IDLE, 0);
        let mut s = {
            let mut g = q.pending.lock();
            // (`tune cs_on_gfx`: the compute queues' threads run them while
            // this waits for the title.)
            if g.is_empty() {
                compute_handback();
            }
            while g.is_empty() {
                q.cv.wait(&mut g);
            }
            g.pop_front().unwrap()
        };
        // (TLG_PERF: what the graphics CP waited for since the last frame.)
        if let Some(t0) = frame_end.take() {
            let now = render::tail_ns();
            let arrived = now.saturating_sub(s.submitted.elapsed().as_nanos() as u64);
            let (fence, done) = render::tail_times();
            if done != 0 {
                TAIL_STATS[0].fetch_add(1, Ordering::Relaxed);
                TAIL_STATS[1].fetch_add(fence.saturating_sub(t0), Ordering::Relaxed);
                TAIL_STATS[2].fetch_add(done.saturating_sub(t0), Ordering::Relaxed);
                TAIL_STATS[3].fetch_add(arrived.saturating_sub(t0), Ordering::Relaxed);
                TAIL_STATS[4].fetch_add(now.saturating_sub(t0), Ordering::Relaxed);
            }
        }
        set_phase(phase::PACKET, s.dcb.first().map(|d| d.0).unwrap_or(0));
        if let Some(r) = render::RENDERER.lock().as_mut() {
            r.new_epoch(render::EpochKind::Graphics);
        }
        let t_start = std::time::Instant::now();
        let has_flip = s.flip.is_some();
        let captured = std::sync::Arc::new(std::mem::take(&mut s.captured));
        let exec_captured = if pm4_capture() { captured.clone() } else { std::sync::Arc::new(cp::Captured::new()) };
        // (Once started, the prepare thread sees every submission: its
        // register state follows the CP's even while results are not used.)
        let decode = crate::tune::get(crate::tune::DECODED_CP) != 0;
        let decoded = if decode || crate::tune::get(crate::tune::PREP_AHEAD) != 0 || prepahead::started() { prepahead::submit(&s.dcb, &s.ccb, exec_captured.clone(), decode) } else { None };
        let mut de = Stream::chained(exec_captured.clone());
        let mut ce = Stream::chained(exec_captured.clone());
        for (i, &(addr, dw)) in s.dcb.iter().enumerate() {
            if pm4_check() {
                if let Some(snap) = captured.get(&addr) {
                    let now = read_dwords(addr, dw);
                    let diffs: Vec<usize> = (0..now.len().min(snap.len())).filter(|&k| now[k] != snap[k]).collect();
                    if let Some(&first) = diffs.first() {
                        let show: Vec<String> = diffs.iter().take(6).map(|&k| format!("+{:#x}: {:08x}->{:08x}", k * 4, snap[k], now[k])).collect();
                        crate::warn!(
                            "gfx: DCB {addr:#x} ({dw} dw) was rewritten after submission: {} dwords differ, first at {:#x}; queue depth {}; {}",
                            diffs.len(),
                            addr + 4 * first as u64,
                            q.pending.lock().len(),
                            show.join(" ")
                        );
                    }
                }
            }
            note_exec(addr, false);
            de.chain(addr, dw);
            if let Some(&(a, n)) = s.ccb.get(i) {
                ce.chain(a, n);
            }
        }
        match &decoded {
            Some(d) => cp.run_decoded(d, &mut hooks),
            None => cp.run(&mut de, &mut ce, &mut hooks),
        }
        // (TLG_PM4_CHECK: every captured buffer - indirect ones too - against
        // guest memory once the submission has executed.)
        if pm4_check() {
            for (&addr, snap) in captured.iter() {
                let now = read_dwords(addr, snap.len() as u32);
                let diffs: Vec<usize> = (0..now.len()).filter(|&k| now[k] != snap[k]).collect();
                if !diffs.is_empty() {
                    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    let show: Vec<String> = if N.fetch_add(1, Ordering::Relaxed) < 40 { diffs.iter().take(8).map(|&k| format!("+{:#x}: {:08x}->{:08x}", k * 4, snap[k], now[k])).collect() } else { Vec::new() };
                    crate::warn!("gfx: command buffer {addr:#x} ({} dw) was rewritten by the end of its execution: {} dwords differ; queue depth {}; {}", snap.len(), diffs.len(), q.pending.lock().len(), show.join(" "));
                }
            }
        }
        // (Coalescing, `tune::COALESCE`: the next queued submission continues
        // this batch; its end-of-pipe actions stay pending in the CP, where
        // memory waits on them are resolved as before.)
        let coalesce = !has_flip && crate::tune::get(crate::tune::COALESCE) != 0 && !q.pending.lock().is_empty();
        if !coalesce {
            // (TLG_GPU_PROFILE: the frame's last batch, profiled apart.)
            if has_flip && render::gpu_profile_on() {
                render::TAIL_PROFILE.store(true, Ordering::Relaxed);
            }
            cp.commit(&mut hooks);
            // Close the batch at the end of each title submission so shader
            // results the title may poll for reach memory without further work.
            if let Some(r) = render::RENDERER.lock().as_mut() {
                r.submit_batch(Vec::new());
            }
        }
        render::TAIL_PROFILE.store(false, Ordering::Relaxed);
        if let Some(f) = s.flip {
            let ended = FRAMES.fetch_add(1, Ordering::Relaxed);
            if render::TRACE_REQUEST.load(Ordering::Relaxed) == ended {
                render::traced_rehash();
                crate::info!("FRAME end of traced frame {ended}");
                // TLG_TRACE_DUMP=1: the images of each traced frame (see
                // TLG_DUMP_BASES) as they are at its end.
                if std::env::var_os("TLG_TRACE_DUMP").is_some() {
                    if let Some(r) = render::RENDERER.lock().as_mut() {
                        r.submit_batch(Vec::new());
                        r.dump_images(ended);
                    }
                }
            }
            // New pipelines reach the on-disk cache within half a minute.
            render::save_pipeline_cache(std::time::Duration::from_secs(30));
            manifest::flush();
            if let Some(r) = render::RENDERER.lock().as_mut() {
                // Submit (no wait): presentation is ordered after it on the queue.
                r.submit_batch(Vec::new());
                r.housekeeping();
                r.verify_gpu_textures();
                note_frame(FRAMES.load(Ordering::Relaxed), [r.draws, r.dispatches, r.skipped]);
                let frame = FRAMES.load(Ordering::Relaxed);
                if DUMP_REQUEST.swap(false, Ordering::Relaxed) || DUMP_AT.lock().contains(&frame) || std::env::var("TLG_DUMP_IMAGES").ok().and_then(|v| v.parse::<u64>().ok()) == Some(frame) {
                    r.dump_images(frame);
                }
            }
            let timing = crate::pacing::FlipTiming { submitted: s.submitted, queue: t_start.saturating_duration_since(s.submitted), process: t_start.elapsed() };
            crate::hle::libs::videoout::gpu_flip(f.handle, f.index, f.mode, f.arg, timing);
            if render::perf_on() {
                if let Some(seq) = render::RENDERER.lock().as_ref().map(|r| r.last_seq) {
                    render::tail_mark(seq);
                    frame_end = Some(render::tail_ns());
                }
            }
        }
        busy += t_start.elapsed();
        GFX_CPU_100NS.store(thread_cpu_100ns(), Ordering::Relaxed);
        processed += 1;
        if crate::sampler::active() && t_start.elapsed() >= crate::sampler::spike_threshold() {
            crate::sampler::spike(t_start, std::time::Instant::now(), format!("submission {processed} ({} DCBs{})", s.dcb.len(), if has_flip { ", flip" } else { "" }));
        }
        q.done.notify_all();
        let n = processed;
        if n <= 3 || n % 600 == 0 || REPORT_REQUEST.swap(false, Ordering::Relaxed) {
            crate::info!("gfx: submission {} done; busy {:.1}s of {:.1}s; queued {}; stats {:?}", n, busy.as_secs_f64(), started.elapsed().as_secs_f64(), q.pending.lock().len(), cp.stats);
            if let Some(r) = render::RENDERER.lock().as_mut() {
                let images = r.image_count();
                crate::info!("renderer: draws {} dispatches {} skipped {} images {} pipelines {}; write-backs skipped for reused memory {}; reused render targets sampled from guest memory {}; texture validations settled by edge pages {}; large zero textures cleared {}; depth views: cropped copies {} ({} by compute), direct for texel loads {}; color shadows: copies {}, texel-load lookups {} ({} served by the target)", r.draws, r.dispatches, r.skipped, images, r.pipeline_count(), r.reused_skips(), r.reused_targets(), r.edge_skips(), r.zero_textures(), render::DEPTH_VIEWS[0].load(std::sync::atomic::Ordering::Relaxed), render::DEPTH_VIEWS[2].load(std::sync::atomic::Ordering::Relaxed), render::DEPTH_VIEWS[1].load(std::sync::atomic::Ordering::Relaxed), render::SHADOW_VIEWS[0].load(std::sync::atomic::Ordering::Relaxed), render::SHADOW_VIEWS[1].load(std::sync::atomic::Ordering::Relaxed), render::SHADOW_VIEWS[2].load(std::sync::atomic::Ordering::Relaxed));
                let ub = r.upload_bytes;
                crate::info!("buffer copies: written {} MiB, misaligned {} MiB, pending writes {} MiB, indices {} MiB; read-only copies reused {} times ({} MiB; {} made by an earlier batch); read-only copies into the BAR ring {} ({} MiB; {} to the host ring for want of room); index data from the mirror {} draws ({} MiB)", ub[0] >> 20, ub[1] >> 20, ub[2] >> 20, ub[3] >> 20, r.upload_reused.0, r.upload_reused.1 >> 20, r.upload_xreused, r.bar_uploads.0, r.bar_uploads.1 >> 20, r.bar_uploads.2, r.index_mirrored.0, r.index_mirrored.1 >> 20);
                crate::info!("render targets (de)tiled on the GPU: reloads {}, write-backs {}; linear images written back for CPU reads {} ({} on the CPU); textures detiled on the GPU {}; ring-full retries {}", r.gpu_remaps[0], r.gpu_remaps[1], r.readbacks()[0] + r.readbacks()[1], r.readbacks()[0], r.gpu_tex_uploads, r.ring_retries);
                let ((hp, hs), (dp, ds)) = r.ring_peaks();
                crate::info!("rings since last report: host peak {} of {} MiB per segment, device peak {} of {} MiB", hp >> 20, hs >> 20, dp >> 20, ds >> 20);
                let mips: Vec<String> = render::GPU_MIP_STAT_NAMES.iter().zip(render::GPU_MIP_STATS.iter()).map(|(n, v)| format!("{n} {}", v.load(Ordering::Relaxed))).collect();
                crate::info!("GPU mip-chain/BC texture path: {}", mips.join(", "));
                let vols: Vec<String> = render::VOLUME_STAT_NAMES.iter().zip(render::VOLUME_STATS.iter()).map(|(n, v)| format!("{n} {}", v.load(Ordering::Relaxed))).collect();
                crate::info!("thick volume textures on the GPU (left to the CPU by reason): {} ({} MiB)", vols.join(", "), render::VOLUME_EDGE_BYTES.load(Ordering::Relaxed) >> 20);
                let (clean, dirty) = (r.mem().writes.clean, r.mem().writes.dirty);
                crate::info!("texture validations: {clean} unwritten, {dirty} hashed ({} MiB hashed in total)", r.hashed_bytes >> 20);
                if let Some((mib, n, copied, hits)) = r.vcache_stats() {
                    crate::info!("VRAM mirrors: {mib} MiB in {n} windows; {copied} MiB copied in; {hits} bindings served");
                }
                crate::info!("{}", r.map_sizes());
                crate::info!("{}", r.vram_report());
                crate::info!("{}", r.base_report());
                crate::info!("EVENT_WRITE types: {}", cp::event_type_counts());
                let k: Vec<u64> = render::SYNC_WAIT_KIND_NS.iter().map(|a| a.load(Ordering::Relaxed) / 1_000_000).collect();
                crate::info!("CP sync waits (ms, total): for eop actions {}, write-backs {}, huge in-place writes {}, in-place writes {}; CP writes behind in-place reads {}; virtual waits {}, in-batch waits {}, waits met by other queues' queued writes {}; label writes queued behind end-of-pipe writes {}", k[0], k[1], k[2], k[3], k[4], cp.stats.virtual_waits, cp.stats.inbatch_waits, cp.stats.cross_waits, cp::DEFERRED_WRITES.load(Ordering::Relaxed));
                let mut polls: Vec<(cp::PollKey, (u64, u64))> = cp::POLLS.lock().take().unwrap_or_default().into_iter().collect();
                polls.sort_by(|a, b| b.1.1.cmp(&a.1.1));
                let polls: Vec<String> = polls.iter().take(12).map(|((q, f, r, b, a), (n, us))| format!("q{q} func {f} ref {r:#x} {b:#x}->{a:#x}: {n}x {} ms", us / 1000)).collect();
                crate::info!("WAIT_REG_MEM polls over 0.5 ms since last report (queue, test, value before -> when met): {}", polls.join("; "));
                let cg: [u64; 8] = std::array::from_fn(|i| cp::CHAIN_GAPS[i].swap(0, Ordering::Relaxed));
                if cg[0] != 0 {
                    crate::info!(
                        "graphics CP waits over 0.5 ms after queuing a label write a compute queue was waiting for: {} ({:.2} ms each on average); its work between that write and the wait {:.2} ms on average (under 0.1 ms {}, 0.1-0.5 {}, 0.5-1 {}, 1-2 {}, longer {})",
                        cg[0],
                        cg[2] as f64 / 1e3 / cg[0] as f64,
                        cg[1] as f64 / 1e3 / cg[0] as f64,
                        cg[3],
                        cg[4],
                        cg[5],
                        cg[6],
                        cg[7]
                    );
                }
                let mut declines: Vec<(&str, u64)> = render::META_DECLINES.lock().take().unwrap_or_default().into_iter().collect();
                declines.sort_by(|a, b| b.1.cmp(&a.1));
                crate::info!(
                    "shader preparations synchronized with GPU writes: {}; scatter dispatches narrowed: {}; copy/fill kernels as image operations: {}; mirror copy-ins around the window's own writes: {}; DMA copies on the GPU through mirrors: {}; fast clears decided on the GPU: {} (left to the CPU since last report: {:?})",
                    r.prepare_syncs,
                    r.scatters,
                    r.elided,
                    r.copyin_kept,
                    r.dma_mirror,
                    r.meta_gpu,
                    declines
                );
                wbprobe::report();
                lazywb::report();
                cpuwatch::report();
                let mut sites: Vec<(u32, u64)> = render::FLUSH_SITES.lock().take().unwrap_or_default().into_iter().collect();
                sites.sort_by(|a, b| b.1.cmp(&a.1));
                crate::info!("synchronizing flushes by render.rs line (count; 100000+line: wait microseconds) since last report: {:?}", &sites[..sites.len().min(12)]);
                let mut cs: Vec<(u32, (u64, u64))> = cp::SYNC_SITES.lock().take().unwrap_or_default().into_iter().collect();
                cs.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
                let cs: Vec<String> = cs.iter().take(10).map(|(l, (n, us))| format!("cp.rs:{l} {n}x {}ms", us / 1000)).collect();
                crate::info!("CP memory accesses that waited for the GPU since last report: {}", cs.join(", "));
                let dd: Vec<String> = render::DMA_DECLINE_REASONS.iter().zip(render::DMA_DECLINED.iter()).map(|(n, v)| format!("{n} {}", v.load(Ordering::Relaxed))).collect();
                crate::info!("DMA_DATA copies left to the CP (total, by reason): {}", dd.join(", "));
                let mut b: Vec<(u32, u64)> = render::BARRIER_SITES.lock().take().unwrap_or_default().into_iter().collect();
                b.sort_by(|x, y| y.1.cmp(&x.1));
                crate::info!("full barriers by render.rs line since last report: {:?}", &b[..b.len().min(14)]);
                let (emitted, skipped) = std::mem::take(&mut r.hz_stats);
                let [args, unknown, conflict] = std::mem::take(&mut r.hz_reasons);
                let mut other: Vec<(u32, u64)> = std::mem::take(&mut r.hz_other_lines).into_iter().collect();
                other.sort_by(|x, y| y.1.cmp(&x.1));
                crate::info!("barriers before dispatches since last report: {emitted} emitted, {skipped} left out (no conflicting accesses; tune dispatch_hazards); needed for indirect arguments {args}, untracked resources {unknown}, conflicting accesses {conflict}, other unordered work by render.rs line {:?}", &other[..other.len().min(10)]);
                if render::perf_on() {
                    // (Whether the title synchronized between consecutive
                    // dispatches of a CP: GCN overlaps them otherwise.)
                    for (class, name) in [(0usize, "graphics"), (1, "compute")] {
                        let why: Vec<String> = ["indirect arguments", "untracked", "conflicts", "unordered work"]
                            .iter()
                            .enumerate()
                            .map(|(r, n)| {
                                let a = render::BARRIER_WHY[class][r][0].swap(0, Ordering::Relaxed);
                                let b = render::BARRIER_WHY[class][r][1].swap(0, Ordering::Relaxed);
                                format!("{n} {a} without / {b} with")
                            })
                            .collect();
                        let mut masks: Vec<(usize, u64, u64)> = (0..128).map(|m| (m, render::DISPATCH_SYNC[class][m].0.swap(0, Ordering::Relaxed), render::DISPATCH_SYNC[class][m].1.swap(0, Ordering::Relaxed))).filter(|e| e.1 != 0).collect();
                        masks.sort_by(|a, b| b.1.cmp(&a.1));
                        let ms: Vec<String> = masks.iter().take(8).map(|&(m, n, b)| format!("{m:#04x}: {n} ({b} behind a barrier)")).collect();
                        crate::info!("{name} dispatches by synchronizing packets since the previous dispatch (bits: 1 CS partial flush, 2 other events, 4 acquire, 8 wait, 16 release, 32 CP write, 64 draw): {}; barriers by reason, without / with title synchronization since: {}", ms.join(", "), why.join(", "));
                    }
                }
                if render::perf_on() {
                    let mut bs: Vec<((&str, u32), (u64, u64))> = render::BATCH_SITES.lock().take().unwrap_or_default().into_iter().collect();
                    bs.sort_by(|x, y| y.1 .0.cmp(&x.1 .0));
                    let bs: Vec<String> = bs.iter().take(12).map(|((f, l), (n, c))| format!("{f}:{l} {n}x ({:.1} cmds)", *c as f64 / *n as f64)).collect();
                    crate::info!("batches by closing call site since last report: {}", bs.join(", "));
                    let mut up: Vec<(String, (u64, u64))> = render::UPLOAD_SITES.lock().take().unwrap_or_default().into_iter().collect();
                    up.sort_by(|x, y| y.1 .1.cmp(&x.1 .1));
                    crate::info!("texture uploads since last report: {} textures, {} uploads, {} ms reading", up.len(), up.iter().map(|x| x.1 .0).sum::<u64>(), up.iter().map(|x| x.1 .1).sum::<u64>() / 1000);
                    for (s, (n, us)) in up.iter().take(8) {
                        crate::info!("  {n:5}x {:7.1} ms  {s}", *us as f64 / 1000.0);
                    }
                    for (name, m) in [
                        ("render targets made older than guest memory by buffer writes (writer, range, target)", &render::NEWER_SITES),
                        ("render-target reloads (target, at shader)", &render::RELOAD_SITES),
                        ("shader preparations that waited for pending GPU writes (reader, address, write)", &render::GUARD_SITES),
                        ("upload copies with forwards of pending GPU writes (read range, reader, write)", &render::FORWARD_SITES),
                    ] {
                        let mut v: Vec<(String, u64)> = m.lock().take().unwrap_or_default().into_iter().collect();
                        v.sort_by(|x, y| y.1.cmp(&x.1));
                        crate::info!("{name} since last report: {} kinds, {} total", v.len(), v.iter().map(|x| x.1).sum::<u64>());
                        for (s, n) in v.iter().take(12) {
                            crate::info!("  {n:6}x {s}");
                        }
                    }
                }
                if render::perf_on() {
                    // (Where renderer-lock holds first took the image state.)
                    let mut v: Vec<(u32, String)> = Vec::new();
                    for (i, a) in render::IMG_FIRST.iter().enumerate() {
                        let n = a.swap(0, Ordering::Relaxed);
                        if n != 0 {
                            let (class, line) = (i / render::IMG_FIRST_LINES, i % render::IMG_FIRST_LINES);
                            v.push((n, format!("{} render.rs:{line}{}", if class & 2 != 0 { "compute" } else { "graphics" }, if class & 1 != 0 { " (memory model held)" } else { "" })));
                        }
                    }
                    v.sort_by(|x, y| y.0.cmp(&x.0));
                    crate::info!("renderer-lock holds that took the image state, where they first took it, since last report: {} sites, {} holds", v.len(), v.iter().map(|x| x.0 as u64).sum::<u64>());
                    for (n, s) in v.iter().take(16) {
                        crate::info!("  {n:7}x {s}");
                    }
                }
                if render::gpu_profile_on() {
                    let prof = render::take_gpu_profile();
                    let total: u64 = prof.iter().map(|p| p.2).sum();
                    crate::info!("GPU profile since last report: {:.1} ms in {} timed operations", total as f64 / 1e6, prof.iter().map(|p| p.1).sum::<u64>());
                    for (label, n, ns) in prof.iter().filter(|p| !p.0.starts_with("tail: ")).take(20) {
                        crate::info!("  {:9.2} ms {:6}x {:8.1} us  {}", *ns as f64 / 1e6, n, *ns as f64 / 1e3 / *n as f64, label);
                    }
                    // (Dispatches by queue: all, single-workgroup ones, those behind a full barrier.)
                    let mut by_q: std::collections::BTreeMap<String, [(u64, u64); 3]> = std::collections::BTreeMap::new();
                    for (label, n, ns) in prof.iter().map(|p| (p.0.trim_start_matches("tail: "), p.1, p.2)) {
                        let Some((q, rest)) = label.split_once(" cs ") else { continue };
                        let e = by_q.entry(q.to_string()).or_insert([(0, 0); 3]);
                        e[0].0 += n;
                        e[0].1 += ns;
                        if rest.contains(" 1 group") {
                            e[1].0 += n;
                            e[1].1 += ns;
                        }
                        if rest.contains("+barrier") {
                            e[2].0 += n;
                            e[2].1 += ns;
                        }
                    }
                    let qs: Vec<String> = by_q.iter().map(|(q, e)| format!("{q}: {} dispatches {:.1} ms (single-workgroup {} {:.1} ms, behind a full barrier {} {:.1} ms)", e[0].0, e[0].1 as f64 / 1e6, e[1].0, e[1].1 as f64 / 1e6, e[2].0, e[2].1 as f64 / 1e6)).collect();
                    crate::info!("GPU profile, dispatches by queue: {}", qs.join("; "));
                    let tail: Vec<&(String, u64, u64)> = prof.iter().filter(|p| p.0.starts_with("tail: ")).collect();
                    if !tail.is_empty() {
                        crate::info!("GPU profile of frames' last batches: {:.1} ms in {} timed operations", tail.iter().map(|p| p.2).sum::<u64>() as f64 / 1e6, tail.iter().map(|p| p.1).sum::<u64>());
                        for (label, n, ns) in tail.iter().take(15).map(|p| (&p.0, p.1, p.2)) {
                            crate::info!("  {:9.2} ms {:6}x {:8.1} us  {}", ns as f64 / 1e6, n, ns as f64 / 1e3 / n as f64, label);
                        }
                    }
                }
                for (m, c) in r.top_reports(6) {
                    crate::info!("  {c:>8} x {}", m.chars().take(160).collect::<String>());
                }
                let parts: Vec<String> = render::PROF_NAMES.iter().zip(r.prof.iter()).map(|(n, d)| format!("{n} {:.2}s", d.as_secs_f64())).collect();
                crate::info!("renderer time: {}", parts.join(", "));
                let pc = |i: usize| (render::PIPE_CREATES[i].0.load(Ordering::Relaxed), render::PIPE_CREATES[i].1.load(Ordering::Relaxed) as f64 / 1e9);
                let (g, c) = (pc(0), pc(1));
                crate::info!(
                    "pipelines created so far: graphics {} ({:.2} s), compute {} ({:.2} s); by compile workers {} ({:.2} s); draws left out while their pipeline compiled (new_shaders skip) {}",
                    g.0,
                    g.1,
                    c.0,
                    c.1,
                    pcompile::DONE.load(Ordering::Relaxed),
                    pcompile::BUSY_NS.load(Ordering::Relaxed) as f64 / 1e9,
                    render::SKIPPED_DRAWS.load(Ordering::Relaxed)
                );
                let a: [u64; 12] = std::array::from_fn(|i| render::AHEAD_STATS[i].load(Ordering::Relaxed));
                crate::info!(
                    "pipelines started ahead by the prepare thread: graphics {} (CP took {}, made {} itself, {} with a different key), compute {} (took {}; made itself for {} direct and {} indirect dispatches of the graphics queue, {} of the compute queues); {} dropped for the CP's; {} compiled when taken, taken {:.1} ms after queueing on average",
                    a[0],
                    a[2],
                    a[4],
                    a[6],
                    a[1],
                    a[3],
                    a[5],
                    a[8],
                    a[9],
                    a[7],
                    a[10],
                    a[11] as f64 / 1e3 / (a[2] + a[3]).max(1) as f64
                );
                if shaders::compile_probe() {
                    let (l0, l1) = shaders::probe_labels();
                    let p: Vec<String> = (0..2)
                        .map(|k| {
                            let v: [u64; 4] = std::array::from_fn(|i| render::COMPILE_PROBE[k][i].load(Ordering::Relaxed));
                            format!("{} {} pipelines {:.2} s as used, {:.2} s {l0}, {:.2} s {l1}", ["graphics", "compute"][k], v[0], v[1] as f64 / 1e9, v[2] as f64 / 1e9, v[3] as f64 / 1e9)
                        })
                        .collect();
                    crate::info!("compile probe: {}", p.join("; "));
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Compute rings

pub fn map_compute_queue(pipe: u32, queue: u32, base: u64, size_dw: u32, read_ptr: u64) -> i32 {
    if pipe > 6 || queue > 7 || base == 0 || size_dw == 0 || !size_dw.is_power_of_two() {
        return 0x8026_0001u32 as i32;
    }
    let vq = (pipe * 8 + queue + 1) as usize;
    let name = format!("GPU-acb{pipe}.{queue}");
    let mut cp = CommandProcessor::new(&name);
    cp.queue = vq;
    cp.nonblocking = true;
    let cq: &'static ComputeQueue = Box::leak(Box::new(ComputeQueue {
        ring: Mutex::new(ComputeRing { base, size_dw, read_ptr_addr: read_ptr, read_dw: 0, pending_to: None }),
        cv: Condvar::new(),
        exec: Mutex::new(QueueExec { cp, hooks: render::VkHooks { fallback: NullRenderer { logged: 0, gfx: false } }, run: None }),
    }));
    {
        let mut c = COMPUTE.lock();
        if c.len() <= vq {
            c.resize(vq + 1, None);
        }
        c[vq] = Some(cq);
        CQ_PTRS[vq].store(cq as *const ComputeQueue as *mut ComputeQueue, Ordering::Release);
        CQ_MAX.fetch_max(vq + 1, Ordering::AcqRel);
    }
    let tname = name.clone();
    crate::thread::spawn_host(&name, 8 << 20, Box::new(move || compute_thread(cq, tname, vq))).expect("compute thread");
    crate::info!("compute queue pipe {pipe} queue {queue} ring {base:#x} ({size_dw} dw) rptr {read_ptr:#x} -> vqueue {vq}");
    vq as i32
}

pub fn ding_dong(vq: u32, next_dw: u32) {
    if std::env::var_os("TLG_COMPUTE_LOG").is_some() {
        crate::info!("DingDong vq {vq} -> {next_dw:#x}");
    }
    let c = COMPUTE.lock().get(vq as usize).copied().flatten();
    match c {
        Some(cq) => {
            cq.ring.lock().pending_to = Some(next_dw);
            DOORBELLS.fetch_add(1, Ordering::Relaxed);
            cq.cv.notify_one();
        }
        None => crate::error!("sceGnmDingDong on unmapped vqueue {vq}"),
    }
}

/// Whether every mapped compute queue is idle: its ring executed and no
/// newer work rung (`render::try_early_eop`).
pub fn compute_queues_idle() -> bool {
    let c = COMPUTE.lock();
    c.iter().enumerate().all(|(vq, q)| match q {
        None => true,
        Some(q) => (QPHASE[vq & 63].load(Ordering::Relaxed) >> 56) as u8 == phase::IDLE && q.ring.lock().pending_to.is_none(),
    })
}

fn compute_thread(cq: &'static ComputeQueue, name: String, vq: usize) {
    crate::log::set_thread_name(&name);
    crate::thread::raise_priority();
    loop {
        // (`tune cs_on_gfx`: while the graphics CP runs the compute queues,
        // this thread leaves the queue to it - woken by a doorbell, by the
        // graphics CP going idle, or after `cs_defer_us` to look again.)
        if gfx_services_compute() {
            // (Without work under way or rung, until a doorbell or the
            // hand-back; with it, also to step in should the graphics CP stop
            // looking - blocked in a GPU wait.)
            let busy = cq.exec.try_lock().is_none_or(|e| e.run.is_some());
            let defer = std::time::Duration::from_micros(crate::tune::get(crate::tune::CS_DEFER_US).max(1) as u64);
            let mut r = cq.ring.lock();
            if busy || r.pending_to.is_some() {
                let _ = cq.cv.wait_for(&mut r, defer);
            } else {
                cq.cv.wait(&mut r);
            }
            continue;
        }
        let seen = render::label_gen();
        // (Paused for the graphics CP once it looks for compute work again.)
        let p = advance(cq, vq, &mut cq.exec.lock(), &mut gfx_services_compute);
        match p {
            Progress::Done | Progress::Paused => {}
            // (A memory wait: retried once labels change or after 100 us -
            // the title's CPU writes are seen by polling.)
            Progress::Blocked => {
                render::wait_labels(seen, std::time::Duration::from_micros(100));
            }
            Progress::Idle => {
                if crate::tune::get(crate::tune::EARLY_EOP) != 0 && cq.ring.lock().pending_to.is_none() {
                    render::try_early_eop();
                }
                let mut r = cq.ring.lock();
                while r.pending_to.is_none() {
                    cq.cv.wait(&mut r);
                }
            }
        }
    }
}

fn report_once(msg: &str) {
    static SEEN: Mutex<Option<std::collections::HashSet<String>>> = Mutex::new(None);
    let mut g = SEEN.lock();
    if g.get_or_insert_with(Default::default).insert(msg.to_string()) {
        crate::error!("shader: {msg}");
    }
}

/// Debug (TLG_POOL_WATCH=<hex address>): every 30 flips, logs the status words
/// of a title command-chunk pool (object layout: +8 chunk qwords, +0x10 chunk
/// count, +0x18 base; status = last qword of each chunk, 0 = free).
/// Debug: number of buffer executions (top-level or indirect) that started
/// inside the watched pool's memory, and on the compute queue.
pub static POOL_EXEC: AtomicU64 = AtomicU64::new(0);
pub static POOL_EXEC_COMPUTE: AtomicU64 = AtomicU64::new(0);
static POOL_RANGE: Mutex<(u64, u64)> = Mutex::new((0, 0));

pub fn note_exec(addr: u64, compute: bool) {
    let (lo, hi) = *POOL_RANGE.lock();
    if addr >= lo && addr < hi {
        POOL_EXEC.fetch_add(1, Ordering::Relaxed);
        if compute {
            POOL_EXEC_COMPUTE.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn pool_watch(tick: u64) {
    static ADDR: OnceLock<Option<u64>> = OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    let Some(pool) = *ADDR.get_or_init(|| std::env::var("TLG_POOL_WATCH").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())) else { return };
    let frame = FRAMES.load(Ordering::Relaxed);
    let queued = GFX.get().map(|q| q.pending.lock().len()).unwrap_or(0);
    let ph = PHASE.load(Ordering::Relaxed);
    let rd = |a: u64| -> Option<u64> {
        let mut b = [0u8; 8];
        resources::copy_from_guest(&mut b, a);
        Some(u64::from_le_bytes(b))
    };
    let (Some(qw), Some(n), Some(base)) = (rd(pool + 8), rd(pool + 0x10), rd(pool + 0x18)) else { return };
    if n == 0 || n > 4096 || qw == 0 {
        return;
    }
    *POOL_RANGE.lock() = (base, base + n * qw * 8);
    let mut counts = [0u32; 4];
    for i in 0..n {
        let st = rd(base + (i * qw + qw - 1) * 8).unwrap_or(9);
        counts[(st.min(3)) as usize] += 1;
    }
    // Log on change (or every 5 s).
    let sig = (counts[0] as u64) | ((counts[2] as u64) << 16) | ((queued as u64) << 32);
    if LAST.swap(sig, Ordering::Relaxed) != sig || tick % 50 == 0 {
        crate::info!(
            "pool {pool:#x} flip {frame}: free {} claimed {} submitted {} other {} | executed {} (compute {}) | gfx queue {queued}, phase {}, progress {}",
            counts[0], counts[1], counts[2], counts[3],
            POOL_EXEC.load(Ordering::Relaxed),
            POOL_EXEC_COMPUTE.load(Ordering::Relaxed),
            phase::NAMES.get((ph >> 56) as usize).copied().unwrap_or("?"),
            PROGRESS.load(Ordering::Relaxed)
        );
    }
}

/// Draws, dispatches and skipped draws recorded for each of the last flips
/// (logged with screenshots: a frame missing scenery with far fewer draws
/// was culled by the title, with the usual count by the renderer).
static FRAME_LOG: Mutex<(VecDeque<(u64, [u64; 3])>, [u64; 3])> = Mutex::new((VecDeque::new(), [0; 3]));

fn note_frame(flip: u64, now: [u64; 3]) {
    let mut g = FRAME_LOG.lock();
    let prev = g.1;
    g.1 = now;
    g.0.push_back((flip, [now[0] - prev[0], now[1] - prev[1], now[2] - prev[2]]));
    if g.0.len() > 8 {
        g.0.pop_front();
    }
}

/// The last frames as "flip:draws/dispatches/skipped", oldest first.
pub fn recent_frames() -> String {
    let v: Vec<String> = FRAME_LOG.lock().0.iter().map(|(f, c)| format!("{f}:{}/{}/{}", c[0], c[1], c[2])).collect();
    v.join(" ")
}

#[derive(Clone, Copy)]
struct PerfSnap {
    frames: u64,
    draws: u64,
    dispatches: u64,
    flushes: [u64; 6],
    uploads: u64,
    hashed: u64,
    prof: [std::time::Duration; 7],
    gpu_busy_ns: u64,
    gpu_exec_ns: u64,
    sync_wait_ns: u64,
    barriers: u64,
    passes: u64,
    harvests: u64,
    harvest_pages: u64,
    harvest_ns: u64,
    ww_cached: u64,
    cpu_epochs: u64,
    gfx_cpu: u64,
    batches: u64,
    dprof: [u64; 8],
    dprof_draws: u64,
    cprof: [[u64; 7]; 2],
    cprof_n: [u64; 2],
    target_hits: (u64, u64),
    desc_template_uses: (u64, u64),
    tex_path_hits: (u64, u64),
    tex_memo_hits: u64,
    dsub: [u64; 6],
    bsub: [u64; 11],
    bcnt: [u64; 11],
    image_reuse: (u64, u64),
    pro_ops: u64,
    pro_barriers: u64,
    tsc: u64,
}

/// Debug (TLG_PERF=1): per-second GPU-thread activity.
fn perf_log(prev: &mut Option<PerfSnap>) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("TLG_PERF").is_some()) {
        return;
    }
    let Some(mut g) = render::RENDERER.try_lock_for(std::time::Duration::from_millis(200)) else { return };
    let Some(r) = g.as_mut() else { return };
    let mut now = PerfSnap {
        frames: FRAMES.load(Ordering::Relaxed),
        draws: r.draws,
        dispatches: r.dispatches,
        flushes: r.flushes,
        uploads: r.uploads,
        hashed: r.hashed_bytes,
        prof: r.prof,
        gpu_busy_ns: render::GPU_BUSY_NS.load(Ordering::Relaxed),
        gpu_exec_ns: render::GPU_EXEC_NS.load(Ordering::Relaxed),
        sync_wait_ns: render::SYNC_WAIT_NS.load(Ordering::Relaxed),
        barriers: render::BARRIERS.load(Ordering::Relaxed),
        passes: render::PASS_BEGINS.load(Ordering::Relaxed),
        harvests: crate::mem::HARVESTS.load(Ordering::Relaxed),
        harvest_pages: crate::mem::HARVEST_PAGES.load(Ordering::Relaxed),
        harvest_ns: crate::mem::HARVEST_NS.load(Ordering::Relaxed),
        ww_cached: r.mem().writes.cached,
        cpu_epochs: CPU_EPOCH.load(Ordering::Relaxed),
        gfx_cpu: GFX_CPU_100NS.load(Ordering::Relaxed),
        batches: r.last_seq,
        dprof: r.dprof,
        dprof_draws: r.dprof_draws,
        cprof: r.cprof,
        cprof_n: r.cprof_n,
        target_hits: r.target_hits,
        desc_template_uses: r.desc_template_uses,
        tex_path_hits: r.tex_path_hits,
        tex_memo_hits: r.tex_memo_hits,
        dsub: r.dsub,
        bsub: r.bsub,
        bcnt: r.bcnt,
        image_reuse: r.image_reuse,
        pro_ops: r.pro_ops,
        pro_barriers: render::PRO_BARRIERS.load(Ordering::Relaxed),
        tsc: unsafe { core::arch::x86_64::_rdtsc() },
    };
    // (The compute queues' renderer, `cs_inst`: its counters added - its lock
    // taken after the graphics renderer's is released; batches counted over
    // both.)
    drop(g);
    if render::cs_inst() {
        if let Some(c) = render::RENDERER_CS.try_lock_for(std::time::Duration::from_millis(200)).as_mut().and_then(|g| g.as_mut()) {
            now.draws += c.draws;
            now.dispatches += c.dispatches;
            now.uploads += c.uploads;
            now.hashed += c.hashed_bytes;
            now.dprof_draws += c.dprof_draws;
            now.pro_ops += c.pro_ops;
            for i in 0..6 {
                now.flushes[i] += c.flushes[i];
                now.dsub[i] += c.dsub[i];
            }
            for i in 0..7 {
                now.prof[i] += c.prof[i];
            }
            for i in 0..8 {
                now.dprof[i] += c.dprof[i];
            }
            for k in 0..2 {
                now.cprof_n[k] += c.cprof_n[k];
                for i in 0..7 {
                    now.cprof[k][i] += c.cprof[k][i];
                }
            }
            for i in 0..11 {
                now.bsub[i] += c.bsub[i];
                now.bcnt[i] += c.bcnt[i];
            }
            now.tex_memo_hits += c.tex_memo_hits;
            for (a, b) in [(&mut now.target_hits, c.target_hits), (&mut now.desc_template_uses, c.desc_template_uses), (&mut now.tex_path_hits, c.tex_path_hits), (&mut now.image_reuse, c.image_reuse)] {
                a.0 += b.0;
                a.1 += b.1;
            }
        }
        now.batches = render::submitted_seq();
    }
    if let Some(p) = prev {
        let fl: Vec<String> = render::FLUSH_REASONS.iter().zip(now.flushes.iter().zip(p.flushes.iter())).filter(|(_, (a, b))| a != b).map(|(n, (a, b))| format!("{n} {}", a - b)).collect();
        let pr: Vec<String> = render::PROF_NAMES.iter().zip(now.prof.iter().zip(p.prof.iter())).map(|(n, (a, b))| format!("{n} {}ms", (*a - *b).as_millis())).collect();
        let vram = vk::try_ctx().and_then(|c| c.vram()).map(|(u, b)| format!(" | vram {}/{} MiB", u >> 20, b >> 20)).unwrap_or_default();
        // Draw phases in µs per draw (time-stamp counter, rate from this
        // second's wall time).
        static LAST_T: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        let now_t = std::time::Instant::now();
        let secs = LAST_T.lock().replace(now_t).map_or(1.0, |t| now_t.duration_since(t).as_secs_f64().max(1e-3));
        let hz = now.tsc.wrapping_sub(p.tsc) as f64 / secs;
        render::TSC_PER_US.store((hz / 1e6) as u64, Ordering::Relaxed);
        let nd = now.dprof_draws.saturating_sub(p.dprof_draws).max(1) as f64;
        let ph: Vec<String> = render::DRAW_PHASES.iter().enumerate().map(|(i, n)| format!("{n} {:.1}", now.dprof[i].wrapping_sub(p.dprof[i]) as f64 / hz * 1e6 / nd)).collect();
        let ds: Vec<String> = render::DESC_PARTS.iter().enumerate().map(|(i, n)| format!("{n} {:.1}", now.dsub[i].wrapping_sub(p.dsub[i]) as f64 / hz * 1e6 / nd)).collect();
        crate::info!("draw µs/draw: {}; descriptor parts (all commands, per draw): {}", ph.join(", "), ds.join(", "));
        let cs: Vec<String> = [(0usize, "graphics"), (1, "compute")]
            .iter()
            .map(|&(c, name)| {
                let n = now.cprof_n[c].saturating_sub(p.cprof_n[c]).max(1) as f64;
                let parts: Vec<String> = render::DISPATCH_PHASES.iter().enumerate().map(|(i, ph)| format!("{ph} {:.1}", now.cprof[c][i].wrapping_sub(p.cprof[c][i]) as f64 / hz * 1e6 / n)).collect();
                format!("{name} ({}/s) {}", now.cprof_n[c] - p.cprof_n[c], parts.join(", "))
            })
            .collect();
        let rep: Vec<String> = (0..2)
            .map(|c| {
                let n: [u64; 4] = std::array::from_fn(|k| render::DISPATCH_REPEATS[c][k].swap(0, Ordering::Relaxed));
                format!("{} of {}: same shader {} (one resource differs {}, none {})", ["graphics", "compute"][c], n.iter().sum::<u64>(), n[1] + n[2] + n[3], n[2], n[3])
            })
            .collect();
        crate::info!("dispatch µs/dispatch by queue: {}; binding what the dispatch before them bound: {}; engine copies done in guest memory by the CPU {}", cs.join("; "), rep.join(", "), render::CPU_COPIES.swap(0, Ordering::Relaxed));
        // (The slot waits by where the awaited batch was.)
        let sw: Vec<u64> = render::SLOT_WAIT_SPLIT.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
        let swaps = render::SLOT_SWAPS.swap(0, Ordering::Relaxed);
        if sw[0] > 0 || swaps > 0 {
            crate::info!("slot waits/s: {}, {:.1} ms before the recorder submitted the batch, {:.1} ms while the GPU ran it, {:.1} ms until the completion thread marked it done; {swaps} slots moved on before the completion thread (`slot_fence`)", sw[0], sw[1] as f64 / 1e6, sw[2] as f64 / 1e6, sw[3] as f64 / 1e6);
        }
        // Buffer bindings by path: count/s and µs each (all commands).
        let bp: Vec<String> = render::BUFFER_PATHS
            .iter()
            .enumerate()
            .filter(|(i, _)| now.bcnt[*i] != p.bcnt[*i])
            .map(|(i, n)| {
                let c = now.bcnt[i] - p.bcnt[i];
                format!("{n} {c} x {:.1} us", now.bsub[i].wrapping_sub(p.bsub[i]) as f64 / hz * 1e6 / c as f64)
            })
            .collect();
        let fg = [render::FORGETS[0].swap(0, Ordering::Relaxed), render::FORGETS[1].swap(0, Ordering::Relaxed)];
        let hf = [render::HOISTED_FWD[0].swap(0, Ordering::Relaxed), render::HOISTED_FWD[1].swap(0, Ordering::Relaxed)];
        crate::info!("buffer bindings/s by path: {}; batch prologue operations {} (prologue barriers {}; forwards there for {} uploads, {} mirror copy-ins); upload-copy forgets {} over {} entries", bp.join(", "), now.pro_ops - p.pro_ops, now.pro_barriers - p.pro_barriers, hf[0], hf[1], fg[0], fg[1]);
        // (TLG_PERF=2: the shaders whose commands' descriptors cost most.)
        if let Some(m) = render::SHADER_DESC.lock().take() {
            let mut v: Vec<((u8, u64), render::ShaderDesc)> = m.into_iter().collect();
            let all: u64 = v.iter().map(|e| e.1 .1).sum();
            v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
            let us = |c: u64| c as f64 / hz * 1e6;
            let top: Vec<String> = v
                .iter()
                .take(14)
                .map(|((k, a), (n, c, pn, pc, dp))| {
                    let paths: Vec<String> = (0..11).filter(|&i| pn[i] > 0).map(|i| format!("{} {:.1} x {:.1}", render::BUFFER_PATHS[i], pn[i] as f64 / *n as f64, us(pc[i]) / pn[i] as f64)).collect();
                    // (Descriptor parts per command: sgpr data, images, samplers and the rest.)
                    let parts: Vec<String> = [1usize, 3, 4].iter().filter(|&&i| dp[i] > 0).map(|&i| format!("{} {:.1}", render::DESC_PARTS[i], us(dp[i]) / *n as f64)).collect();
                    format!("{} {a:#x} {n} x {:.1} us = {:.1} ms [{}] ({})", ["draw ps", "gfx cs", "acb cs"][*k as usize], us(*c) / *n as f64, us(*c) / 1e3, paths.join(", "), parts.join(", "))
                })
                .collect();
            crate::info!("descriptors by shader (of {:.1} ms): {}", us(all) / 1e3, top.join("; "));
        }
        // (`shader_stats`: buffer bindings over 20 us, the costliest sites.)
        if let Some(m) = render::SLOW_BINDINGS.lock().take() {
            let mut v: Vec<((u8, u64, usize, u64, u64, usize), (u64, u64))> = m.into_iter().collect();
            let all: u64 = v.iter().map(|e| e.1 .1).sum();
            v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
            let us = |c: u64| c as f64 / hz * 1e6;
            let top: Vec<String> = v
                .iter()
                .take(10)
                .map(|((st, a, i, base, size, path), (n, c))| format!("{} {a:#x} #{i} {base:#x}+{size:#x} {}: {n} x {:.1} us", ["vs", "ps", "cs"][*st as usize], render::BUFFER_PATHS[*path], us(*c) / *n as f64))
                .collect();
            crate::info!("slow buffer bindings/s (over 20 us; {:.1} ms in all): {}", us(all) / 1e3, top.join("; "));
        }
        if render::shader_stats() {
            let tp: Vec<String> = render::TEX_PATH
                .iter()
                .enumerate()
                .filter_map(|(i, (c, n))| {
                    let (c, n) = (c.swap(0, Ordering::Relaxed), n.swap(0, Ordering::Relaxed));
                    (n > 0).then(|| format!("{} {n} x {:.1} us", render::TEX_PATH_NAMES[i], c as f64 / hz * 1e6 / n as f64))
                })
                .collect();
            let slow = (render::TEX_SLOW.0.swap(0, Ordering::Relaxed), render::TEX_SLOW.1.swap(0, Ordering::Relaxed));
            crate::info!("texture lookups by path/s: {}; over 100 us: {} ({:.1} ms)", tp.join(", "), slow.1, slow.0 as f64 / hz * 1e3);
        }
        // (Their steps: us each, count.)
        static LAST_BP: Mutex<[(u64, u64); render::BPART_COUNT]> = Mutex::new([(0, 0); render::BPART_COUNT]);
        let cur: [(u64, u64); render::BPART_COUNT] = std::array::from_fn(|i| (render::BPARTS[i].0.load(Ordering::Relaxed), render::BPARTS[i].1.load(Ordering::Relaxed)));
        let prev = std::mem::replace(&mut *LAST_BP.lock(), cur);
        let parts: Vec<String> = (0..render::BPART_COUNT)
            .filter(|&i| cur[i].1 > prev[i].1)
            .map(|i| format!("{} {:.2} us x {}", render::BPART_NAMES[i], (cur[i].0 - prev[i].0) as f64 / hz * 1e6 / (cur[i].1 - prev[i].1) as f64, cur[i].1 - prev[i].1))
            .collect();
        if !parts.is_empty() {
            let x = [render::XBATCH[0].swap(0, Ordering::Relaxed), render::XBATCH[1].swap(0, Ordering::Relaxed)];
            let xb: Vec<String> = render::XBATCH_BACK.iter().map(|a| a.swap(0, Ordering::Relaxed).to_string()).collect();
            let v = [render::VBIND_STATS[0].swap(0, Ordering::Relaxed), render::VBIND_STATS[1].swap(0, Ordering::Relaxed), render::VBIND_STATS[2].swap(0, Ordering::Relaxed)];
            let h: [u64; 5] = std::array::from_fn(|i| writes::HV_STATS[i].swap(0, Ordering::Relaxed));
            let b: [u64; 4] = std::array::from_fn(|i| writes::BULK_STATS[i].swap(0, Ordering::Relaxed));
            let wt: [u64; 3] = std::array::from_fn(|i| writes::WW_TIMES[i].swap(0, Ordering::Relaxed));
            crate::info!("buffer binding steps/s: {}; read-only copies an earlier batch could have served (TLG_PERF=2): {} same CPU epoch (1..6+ batches back: {}), {} same required epoch; mirror binding cache {} of {} ({} after a recheck); validation harvests {} ({} block runs, {} pages, {} written pages found, {} found none); bulk rounds {} ({} runs, {} pages, {} written pages found); write tracker wall ms: bulk rounds {:.1} (arming inside: see last), validation harvests {:.1}, cold-block arming {:.1}", parts.join("; "), x[0], xb.join("/"), x[1], v[0], v[1], v[2], h[0], h[1], h[2], h[3], h[4], b[0], b[1], b[2], b[3], wt[0] as f64 / 1e6, wt[1] as f64 / 1e6, wt[2] as f64 / 1e6);
            let miss: Vec<String> = (0..2)
                .map(|c| {
                    let m: Vec<String> = render::VBIND_MISS_NAMES.iter().enumerate().map(|(i, n)| format!("{n} {}", render::VBIND_MISS[c][i].swap(0, Ordering::Relaxed))).collect();
                    let s: Vec<String> = render::VBIND_MISS_SRC_NAMES.iter().enumerate().map(|(i, n)| format!("{n} {}", render::VBIND_MISS_SRC[c][i].swap(0, Ordering::Relaxed))).collect();
                    format!("{}: {} (invalidated by {})", ["graphics", "compute"][c], m.join(", "), s.join(", "))
                })
                .collect();
            crate::info!("mirror binding cache misses/s by queue and reason: {}", miss.join("; "));
            let a: [u64; 7] = std::array::from_fn(|i| writes::ARM_STATS[i].swap(0, Ordering::Relaxed));
            // (Mirror fills whose forwards failed, by reason / what they waited for.)
            let fw: Vec<String> = (0..27)
                .filter_map(|i| {
                    let n = render::FILL_WAITS[i].0.swap(0, Ordering::Relaxed);
                    let ns = render::FILL_WAITS[i].1.swap(0, Ordering::Relaxed);
                    (n > 0).then(|| format!("reason {} {}: {n} x {:.0} us", i / 3, ["no wait", "this batch's write-back", "write-backs in flight"][i % 3], ns as f64 / n as f64 / 1e3))
                })
                .collect();
            let uw: [u64; 4] = std::array::from_fn(|i| render::UPLOAD_WAITS[i].swap(0, Ordering::Relaxed));
            crate::info!("forwards that failed/s: mirror fills [{}]; ring copies waiting for write-backs {} x {:.0} us (+ {} x {:.0} us whose writes were all in mirror windows)", fw.join(", "), uw[0], uw[1] as f64 / uw[0].max(1) as f64 / 1e3, uw[2], uw[3] as f64 / uw[2].max(1) as f64 / 1e3);
            let rp: [u64; 3] = std::array::from_fn(|i| writes::REFUSED_PAGES[i].swap(0, Ordering::Relaxed));
            crate::info!("queried blocks/s for cold-block arming: {} written, {} clean below the threshold, {} clean waiting after strikes ({:.1} strikes each), {} armed when queried, {} to arm ({} of them refused: lazy write-back {}, not committed {}, protection {} (last {:#x}), protect failed {}; their pages {}, in the lazy write-back's ranges {}, protected {}); left out as kept inaccessible by the lazy write-back {}", a[0], a[1], a[2], a[3] as f64 / a[2].max(1) as f64, a[4], a[5], a[6], cpuwatch::REFUSALS[0].swap(0, Ordering::Relaxed), cpuwatch::REFUSALS[1].swap(0, Ordering::Relaxed), cpuwatch::REFUSALS[2].swap(0, Ordering::Relaxed), cpuwatch::REFUSALS[4].load(Ordering::Relaxed), cpuwatch::REFUSALS[3].swap(0, Ordering::Relaxed), rp[0], rp[1], rp[2], writes::LAZY_SKIPS.swap(0, Ordering::Relaxed));
        }
        // (The compute queues' share of them.)
        static LAST_CS: Mutex<[(u64, u64); render::BPART_COUNT]> = Mutex::new([(0, 0); render::BPART_COUNT]);
        let cur: [(u64, u64); render::BPART_COUNT] = std::array::from_fn(|i| (render::BPARTS_CS[i].0.load(Ordering::Relaxed), render::BPARTS_CS[i].1.load(Ordering::Relaxed)));
        let prev = std::mem::replace(&mut *LAST_CS.lock(), cur);
        let parts: Vec<String> = (0..render::BPART_COUNT)
            .filter(|&i| cur[i].1 > prev[i].1)
            .map(|i| format!("{} {:.2} us x {}", render::BPART_NAMES[i], (cur[i].0 - prev[i].0) as f64 / hz * 1e6 / (cur[i].1 - prev[i].1) as f64, cur[i].1 - prev[i].1))
            .collect();
        if !parts.is_empty() {
            crate::info!("buffer binding steps/s of compute queues: {}", parts.join("; "));
        }
        crate::info!("render targets/s: {} lookups, {} reused from the previous draw; descriptor sets written by template: {}, with write structures for another binding order: {}; sampled textures: {} lookups, {} by the cached guest-memory path ({} from the memo)", now.target_hits.1.saturating_sub(p.target_hits.1), now.target_hits.0.saturating_sub(p.target_hits.0), now.desc_template_uses.0.saturating_sub(p.desc_template_uses.0), now.desc_template_uses.1.saturating_sub(p.desc_template_uses.1), now.tex_path_hits.1.saturating_sub(p.tex_path_hits.1), now.tex_path_hits.0.saturating_sub(p.tex_path_hits.0), now.tex_memo_hits.saturating_sub(p.tex_memo_hits));
        let wi = [render::WB_IMAGES[0].swap(0, Ordering::Relaxed), render::WB_IMAGES[1].swap(0, Ordering::Relaxed)];
        if wi[0] != 0 {
            crate::info!("render-target write-back checks/s: {} (stale intervals {:.1} each)", wi[0], wi[1] as f64 / wi[0] as f64);
        }
        let ss: [u64; 3] = std::array::from_fn(|i| render::STATE_REUSE[i].swap(0, Ordering::Relaxed));
        if ss[0] != 0 {
            crate::info!("draws/s: {} on the graphics queue; {} with the previous draw's context registers, {} also with its shaders and primitive type", ss[0], ss[1], ss[2]);
        }
        crate::info!(
            "perf/s: flips {} draws {} dispatches {} passes {} barriers {} batches {} cpu epochs {} write-watch queries {} ({} pages, {} ms; {} checks answered by this epoch's) uploads {} hashed {} MB | gpu busy {}ms (executing {}ms), cp sync waits {}ms, GPU thread CPU {}ms | flushes [{}] | {}{}",
            now.frames - p.frames,
            now.draws - p.draws,
            now.dispatches - p.dispatches,
            now.passes - p.passes,
            now.barriers - p.barriers,
            now.batches - p.batches,
            now.cpu_epochs - p.cpu_epochs,
            now.harvests - p.harvests,
            now.harvest_pages - p.harvest_pages,
            (now.harvest_ns - p.harvest_ns) / 1_000_000,
            now.ww_cached - p.ww_cached,
            now.uploads - p.uploads,
            (now.hashed - p.hashed) >> 20,
            (now.gpu_busy_ns - p.gpu_busy_ns) / 1_000_000,
            (now.gpu_exec_ns - p.gpu_exec_ns) / 1_000_000,
            (now.sync_wait_ns - p.sync_wait_ns) / 1_000_000,
            now.gfx_cpu.saturating_sub(p.gfx_cpu) / 10_000,
            fl.join(", "),
            pr.join(", "),
            vram
        );
        // (TLG_PERF=2) Draws as in the previous frame.
        if render::perf_detail() {
            let s: [u64; 3] = std::array::from_fn(|i| render::DRAW_SIG_STATS[i].swap(0, Ordering::Relaxed));
            if s[0] > 0 {
                crate::info!("draw signatures/s: {} draws, {} ({}%) with the shaders and descriptors of a draw in the previous frame, {} ({}%) of the draw at the same position", s[0], s[1], s[1] * 100 / s[0], s[2], s[2] * 100 / s[0]);
            }
        }
        // Images created in the second, the most frequent kinds first.
        let mut ni: Vec<((u32, u32, u32, u32, ash::vk::Format), (u64, u64))> = render::NEW_IMAGES.lock().take().map(|m| m.into_iter().collect()).unwrap_or_default();
        if !ni.is_empty() {
            ni.sort_by_key(|e| std::cmp::Reverse(e.1 .0));
            let n: u64 = ni.iter().map(|e| e.1 .0).sum();
            let top: Vec<String> = ni.iter().take(6).map(|((w, h, l, m, f), (c, b))| format!("{c} x {w}x{h}x{l} {m} levels {f:?} (last at {b:#x})")).collect();
            let pooled = now.image_reuse.1 - p.image_reuse.1;
            crate::info!("images created/s: {n} ({pooled} from the pool of small evicted images); {}", top.join(", "));
        }
        // The largest buffer uploads of the second (base, bytes, written).
        let mut ups: Vec<((u64, u64, bool), u64)> = render::BUFFER_UPLOAD_SITES.lock().take().map(|m| m.into_iter().collect()).unwrap_or_default();
        if !ups.is_empty() {
            ups.sort_by_key(|&((_, size, _), n)| std::cmp::Reverse(size * n));
            let total: u64 = ups.iter().map(|&((_, s, _), n)| s * n).sum();
            let top: Vec<String> = ups.iter().take(8).map(|&((b, s, w), n)| format!("{n} x {b:#x}+{s:#x}{}", if w { " (written)" } else { "" })).collect();
            // (Read-only ranges: how often each was copied, and the bytes.)
            let ro: Vec<&((u64, u64, bool), u64)> = ups.iter().filter(|u| !u.0 .2).collect();
            let (ro_n, ro_bytes) = (ro.iter().map(|u| u.1).sum::<u64>(), ro.iter().map(|u| u.0 .1 * u.1).sum::<u64>());
            let same = render::UPLOADS_UNCHANGED.swap(0, Ordering::Relaxed);
            let reusable = render::UPLOADS_REUSABLE.swap(0, Ordering::Relaxed);
            crate::info!("buffer uploads/s: {} MiB in {} bindings ({} ranges; read-only: {} ranges, {} copies, {} MiB, {same} copies equal to the range's previous one, {reusable} with no write found since); largest: {}", total >> 20, ups.iter().map(|u| u.1).sum::<u64>(), ups.len(), ro.len(), ro_n, ro_bytes >> 20, top.join(", "));
        }
        // Per command-processor queue: renderer lock wait / hold, WAIT_REG_MEM (ms).
        static LAST_Q: Mutex<Option<[[u64; 3]; 64]>> = Mutex::new(None);
        let now_q: [[u64; 3]; 64] = std::array::from_fn(|q| [render::QUEUE_LOCK_WAIT_NS[q].load(Ordering::Relaxed), render::QUEUE_LOCK_HOLD_NS[q].load(Ordering::Relaxed), render::QUEUE_WAIT_REG_NS[q].load(Ordering::Relaxed)]);
        if let Some(prev_q) = LAST_Q.lock().replace(now_q) {
            let qs: Vec<String> = (0..64)
                .filter_map(|q| {
                    let d: [u64; 3] = std::array::from_fn(|k| (now_q[q][k] - prev_q[q][k]) / 1_000_000);
                    (d.iter().any(|&v| v > 0)).then(|| format!("{} lock wait {} hold {} wait-reg {}", if q == 0 { "gfx".to_string() } else { format!("q{q}") }, d[0], d[1], d[2]))
                })
                .collect();
            // (Deferred recording: the recorder thread's operations, its time
            // in them, and how often it had to be woken.)
            static LAST_REC: Mutex<(u64, u64, u64)> = Mutex::new((0, 0, 0));
            let r = (rec::OPS.load(Ordering::Relaxed), rec::BUSY_NS.load(Ordering::Relaxed), rec::WAKES.load(Ordering::Relaxed));
            let pr = std::mem::replace(&mut *LAST_REC.lock(), r);
            let mut recorder = if r.0 > pr.0 { format!("; recorder {} ops, busy {} ms, woken {}x", r.0 - pr.0, (r.1 - pr.1) / 1_000_000, r.2 - pr.2) } else { String::new() };
            // (Asynchronous ring copies: done, and waits for them.)
            static LAST_CP: Mutex<(u64, u64, u64)> = Mutex::new((0, 0, 0));
            let k = (copier::COPIES.load(Ordering::Relaxed), copier::WAITS.load(Ordering::Relaxed), copier::WAIT_NS.load(Ordering::Relaxed));
            let pk = std::mem::replace(&mut *LAST_CP.lock(), k);
            if k.0 > pk.0 {
                let (bytes, big, bign, ns) = (copier::BYTES.swap(0, Ordering::Relaxed), copier::BIG_BYTES.swap(0, Ordering::Relaxed), copier::BIG_COPIES.swap(0, Ordering::Relaxed), copier::COPY_NS.swap(0, Ordering::Relaxed));
                recorder.push_str(&format!(
                    "; ring copies {} by the copy thread ({} MiB in {} ms; {} of 1 MiB+, {} MiB) ({} by the CPs while it slept, {} woke it), {} waits for them ({} ms)",
                    k.0 - pk.0,
                    bytes >> 20,
                    ns / 1_000_000,
                    bign,
                    big >> 20,
                    copier::INLINE.swap(0, Ordering::Relaxed),
                    copier::WAKES.swap(0, Ordering::Relaxed),
                    k.1 - pk.1,
                    (k.2 - pk.2) / 1_000_000
                ));
            }
            // (Shader stages prepared ahead: used, none made, invalid.)
            let pa: [u64; 15] = std::array::from_fn(|i| prepahead::STATS[i].swap(0, Ordering::Relaxed));
            if pa.iter().any(|&n| n != 0) {
                recorder.push_str(&format!("; prepared ahead: {} used, {} without a result ({} none yet, {} none matching), {} invalid; CP writes into command memory {}, command reads after a CP write into them {}", pa[0], pa[1], pa[3], pa[4], pa[2], pa[5], pa[6]));
                if pa[7] + pa[8] != 0 {
                    recorder.push_str(&format!("; decoded submissions: prepare-thread waits for CP writes {}, graphics-CP waits for decoding {} ({:.2} ms; at a submission's start {}, {:.2} ms)", pa[7], pa[8], pa[9] as f64 / 1e6, pa[10], pa[11] as f64 / 1e6));
                }
                recorder.push_str(&format!("; prepare thread on submissions {} ms, preparations over 200 us {} ({:.2} ms)", pa[14] / 1_000_000, pa[12], pa[13] as f64 / 1e6));
            }
            // (Renderer-lock holds that took the image state, by queue class.)
            let ih: [u64; 4] = std::array::from_fn(|i| render::IMG_HOLDS[i].swap(0, Ordering::Relaxed));
            if ih.iter().any(|&n| n != 0) {
                recorder.push_str(&format!("; lock holds with the image state: graphics {} of {}, compute queues {} of {}", ih[1], ih[0] + ih[1], ih[3], ih[2] + ih[3]));
            }
            // (Two renderer instances: batches by instance, submissions of one
            // instance's open batch for the other, by rule.)
            if render::cs_inst() {
                let ib: [u64; 2] = std::array::from_fn(|i| render::INST_BATCHES[i].swap(0, Ordering::Relaxed));
                let xs: Vec<String> = render::CROSS_SUBMIT_NAMES.iter().zip(render::CROSS_SUBMITS.iter()).map(|(n, c)| format!("{n} {}", c.swap(0, Ordering::Relaxed))).collect();
                recorder.push_str(&format!("; batches by renderer: graphics {} compute {}; cross-renderer submissions: {}", ib[0], ib[1], xs.join(", ")));
                let cw: [u64; 2] = std::array::from_fn(|i| render::CROSS_WAIT_NS[i].swap(0, Ordering::Relaxed));
                recorder.push_str(&format!("; waits for the other renderer's submission: for graphics {} ms, for compute {} ms; mirror bindings declined: compute {}, graphics {}; compute dispatches with images on the graphics renderer {}", cw[0] / 1_000_000, cw[1] / 1_000_000, render::CS_MIRROR_DECLINED.swap(0, Ordering::Relaxed), render::GFX_MIRROR_DECLINED.swap(0, Ordering::Relaxed), render::CS_IMAGE_DISPATCHES.swap(0, Ordering::Relaxed)));
            }
            let cr = cp::COMMITS_REQUESTED.swap(0, Ordering::Relaxed);
            if cr != 0 {
                recorder.push_str(&format!("; commits requested by waiting queues {cr}"));
            }
            let ir = INLINE_RUNS.swap(0, Ordering::Relaxed);
            if ir != 0 {
                recorder.push_str(&format!("; compute-queue work run by the graphics CP {ir}x"));
            }
            crate::info!("queues/s (ms): {}{recorder}", qs.join("; "));
            let ts: [u64; 5] = std::array::from_fn(|i| TAIL_STATS[i].swap(0, Ordering::Relaxed));
            if ts[0] != 0 {
                let ms = |v: u64| v as f64 / ts[0] as f64 / 1e6;
                let cs: [u64; 3] = std::array::from_fn(|i| CAPTURE_STATS[i].swap(0, Ordering::Relaxed));
                let cp_parts: [u64; 3] = std::array::from_fn(|i| cp::CAPTURE_PARTS[i].swap(0, Ordering::Relaxed));
                let per_us = render::TSC_PER_US.load(Ordering::Relaxed).max(1) as f64;
                crate::info!("PM4 capture parts/s: {} buffers, copying {:.2} ms, scanning {:.2} ms", cp_parts[0], cp_parts[1] as f64 / per_us / 1e3, cp_parts[2] as f64 / per_us / 1e3);
                crate::info!("frame tail (ms per frame, after the graphics CP finished the frame): its last batch done on the GPU {:.2}, its end-of-pipe actions {:.2}, the title's next submission {:.2}, taken up {:.2} ({} frames); PM4 captures {} ({:.2} ms, {} KiB); batches split by a context switch {:?}; end-of-pipe actions performed early {} (in flight then: batches {}, eager write-backs {} of {} KiB, in-place accesses {}, other end-of-pipe writes {}; nothing of those {} times)", ms(ts[1]), ms(ts[2]), ms(ts[3]), ms(ts[4]), ts[0], cs[0], cs[1] as f64 / 1e6, cs[2] * 4 >> 10, (0..32).filter_map(|q| { let n = render::CTX_SUBMITS[q].swap(0, Ordering::Relaxed); (n > 0).then_some((q, n)) }).collect::<Vec<_>>(), render::EARLY_DONE.swap(0, Ordering::Relaxed), render::EARLY_INFLIGHT[0].swap(0, Ordering::Relaxed), render::EARLY_INFLIGHT[1].swap(0, Ordering::Relaxed), render::EARLY_INFLIGHT[2].swap(0, Ordering::Relaxed) >> 10, render::EARLY_INFLIGHT[3].swap(0, Ordering::Relaxed), render::EARLY_INFLIGHT[4].swap(0, Ordering::Relaxed), render::EARLY_INFLIGHT[5].swap(0, Ordering::Relaxed));
            }
        }
        let mut fills: Vec<((u64, u64, &'static str), (u64, u64))> = render::VCACHE_FILL_SITES.lock().take().map(|m| m.into_iter().collect()).unwrap_or_default();
        if !fills.is_empty() {
            fills.sort_by_key(|&(_, (_, bytes))| std::cmp::Reverse(bytes));
            let total: u64 = fills.iter().map(|&(_, (_, b))| b).sum();
            let top: Vec<String> = fills.iter().take(8).map(|&((b, s, why), (n, bytes))| format!("{n} x {b:#x}+{s:#x} {why} ({} KiB)", bytes >> 10)).collect();
            let ci: [u64; 2] = std::array::from_fn(|i| render::COPYIN_STATS[i].swap(0, Ordering::Relaxed));
            crate::info!("mirror copy-ins/s: {} MiB for {} bindings ({} copies in their batch, {} ahead of it); largest: {}", total >> 20, fills.iter().map(|f| f.1.0).sum::<u64>(), ci[0], ci[1], top.join(", "));
            fills.sort_by_key(|&(_, (n, _))| std::cmp::Reverse(n));
            let most: Vec<String> = fills.iter().take(12).map(|&((b, s, why), (n, bytes))| format!("{n} x {b:#x}+{s:#x} {why} ({} KiB)", bytes >> 10)).collect();
            crate::info!("mirror copy-ins/s, most frequent: {} ranges; {}", fills.len(), most.join(", "));
        }
        let mut wbs: Vec<((u64, u64, bool), u64)> = render::WRITEBACK_SITES.lock().take().map(|m| m.into_iter().collect()).unwrap_or_default();
        if !wbs.is_empty() {
            wbs.sort_by_key(|&((_, size, _), n)| std::cmp::Reverse(size * n));
            let total: u64 = wbs.iter().map(|&((_, s, _), n)| s * n).sum();
            let top: Vec<String> = wbs.iter().take(8).map(|&((b, s, m), n)| format!("{n} x {b:#x}+{s:#x}{}", if m { " (mirror)" } else { "" })).collect();
            static LAST: AtomicU64 = AtomicU64::new(0);
            static LAST_NS: AtomicU64 = AtomicU64::new(0);
            let sum = render::WB_BYTES_SUM.load(Ordering::Relaxed);
            let done = sum - LAST.swap(sum, Ordering::Relaxed);
            let ns = render::WB_NS_SUM.load(Ordering::Relaxed);
            let took = ns - LAST_NS.swap(ns, Ordering::Relaxed);
            static LAST_R: AtomicU64 = AtomicU64::new(0);
            static LAST_RNS: AtomicU64 = AtomicU64::new(0);
            let (r, rns) = (render::WB_RESETS.load(Ordering::Relaxed), render::WB_RESET_NS.load(Ordering::Relaxed));
            let (resets, reset_ns) = (r - LAST_R.swap(r, Ordering::Relaxed), rns - LAST_RNS.swap(rns, Ordering::Relaxed));
            crate::info!("write-backs/s: {} MiB registered in {} ranges, {} MiB written back in {} ms (write-watch resets: {resets} in {} ms); largest: {}", total >> 20, wbs.iter().map(|u| u.1).sum::<u64>(), done >> 20, took / 1_000_000, reset_ns / 1_000_000, top.join(", "));
        }
    }
    *prev = Some(now);
}
