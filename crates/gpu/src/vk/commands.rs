//! Recording and submitting. One recording has one thread; different ones are made in parallel.

use super::pipeline::{CONSTANTS, compare_index, stencil_op};
use super::resources::{Buffer, Image, View, compare};
use super::{Gpu, Pipeline, err};
use crate::gpu_log;
use crate::{Access, Load, RasterState, Rect, Region, Topology, Use, Viewport, stages};
use ash::vk;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

/// While there is one, every barrier is noted with the recording it is in (`Gpu::stops`).
static STOPS: parking_lot::Mutex<Option<Vec<(vk::CommandBuffer, String)>>> = parking_lot::Mutex::new(None);

pub(crate) struct Recorder {
    pub pool: vk::CommandPool,
    pub raw: vk::CommandBuffer,
    /// It may be submitted more than once.
    pub again: bool,
    /// For a part of a frame; else for something small: an upload, a copy, a mark.
    pub large: bool,
    /// For the queue beside (`side`).
    pub beside: bool,
    /// When the device was done with it last.
    pub used: Instant,
}

/// Recorders nobody asked for this long go. **The driver keeps the memory a recording took for the next one with the same recorder, for good** (seen here and in another port,
/// 2026-12-25). So each kind has recorders of its own, small ones don't come to hold what a large one needed, and what a loading screen asked for at once doesn't stay.
const IDLE: Duration = Duration::from_secs(3);

pub struct Commands {
    gpu: &'static Gpu,
    pub(super) r: Option<Recorder>,
    cmd: vk::CommandBuffer,
    images: Vec<vk::ImageMemoryBarrier2<'static>>,
    /// Stages and accesses of memory barriers asked for since the last `barriers`.
    memory: vk::MemoryBarrier2<'static>,
    /// The same for what only has to come in order at each place of the picture (`goes_on`).
    local: vk::MemoryBarrier2<'static>,
    /// For the queue that only computes: its barriers name only what that knows.
    beside: bool,
    begun: Begun,
}

// SAFETY: a recording moves between threads only as a whole.
unsafe impl Send for Commands {}

/// A finished recording, to submit: once, or as often as wanted where it says so (`again`). Whoever keeps a copy of it keeps its
/// memory.
#[derive(Clone)]
pub struct Submission(Arc<Held>);
struct Held {
    r: Option<Recorder>,
    gpu: &'static Gpu,
    /// The last submission it was part of.
    last: AtomicU64,
    begun: Begun,
    /// The driver had no memory for it, or it couldn't even be begun: it is never sent (`Gpu::submit`).
    broken: bool,
    /// It needs nothing of what is sent with it.
    apart: AtomicBool,
}
unsafe impl Send for Held {}
unsafe impl Sync for Held {}

/// `GPU_BREAK=<n>[,<m>]`, a test: every nth of the large recordings is as if the driver had had no memory for it, and from every mth on all of them are for some seconds.
fn breaks() -> bool {
    static EVERY: std::sync::LazyLock<(u64, u64)> = std::sync::LazyLock::new(|| {
        let v = std::env::var("GPU_BREAK").unwrap_or_default();
        let mut l = v.split(',').map(|x| x.trim().parse().unwrap_or(0));
        (l.next().unwrap_or(0), l.next().unwrap_or(0))
    });
    static COUNT: AtomicU64 = AtomicU64::new(0);
    static DRY: parking_lot::Mutex<Option<Instant>> = parking_lot::Mutex::new(None);
    let (n, m) = *EVERY;
    if n == 0 && m == 0 {
        return false;
    }
    let mut dry = DRY.lock();
    if dry.is_some_and(|t| t.elapsed() < super::PATIENT + Duration::from_millis(500)) {
        return true;
    }
    let k = COUNT.fetch_add(1, Relaxed) + 1;
    if m != 0 && k.is_multiple_of(m) {
        *dry = Some(Instant::now());
        return true;
    }
    n != 0 && k.is_multiple_of(n)
}

/// A recording's number among those begun (`rest`), until it was submitted for the last time or thrown away.
struct Begun(&'static Gpu, u64);
impl Begun {
    fn new(gpu: &'static Gpu) -> Begun {
        Begun(gpu, gpu.garbage.begin())
    }
}
impl Drop for Begun {
    fn drop(&mut self) {
        self.0.garbage.end(self.1);
    }
}

impl Submission {
    /// What names its recording in `Gpu::stops`.
    pub fn name(&self) -> u64 {
        use ash::vk::Handle;
        self.0.r.as_ref().map_or(0, |r| r.raw.as_raw())
    }
    pub fn again(&self) -> bool {
        self.0.r.as_ref().is_some_and(|r| r.again)
    }
    /// The driver had no memory for all of it. Whoever made it makes it again (`Gpu::patiently`); sent all the same it is left out, with all that is sent with it.
    pub fn broken(&self) -> bool {
        self.0.broken
    }
    /// It needs nothing of what is sent with it (new data for the device, a note of the time): it goes even where something of the rest is missing.
    pub fn apart(self) -> Submission {
        self.0.apart.store(true, Release);
        self
    }
    /// One that couldn't be made: whatever is sent with it is left out.
    pub fn missing(gpu: &'static Gpu) -> Submission {
        Submission(Arc::new(Held { r: None, gpu, last: AtomicU64::new(0), begun: Begun::new(gpu), broken: true, apart: AtomicBool::new(false) }))
    }
    /// It is part of submission `n`, which is counted by now.
    pub(super) fn submitted(&self, n: u64) {
        self.0.last.store(n, Release);
        // (What may be submitted again has to find everything it names until nobody has it any more.)
        if !self.again() {
            self.0.gpu.garbage.end(self.0.begun.1);
        }
    }
}

/// What of a list goes to the device: all of it, or where something of it is missing, only what needs nothing of the others. (**A recording the driver had no memory for must not be sent**: it holds launches
/// of programs without what these need, and the device is lost with it; the others go by what it was to make, and lose it just as well. Seen in other ports,
/// 2026-12-25 and 26. Until 2026-12-26 it was sent here.)
pub(super) fn sent(l: &[Submission]) -> Vec<vk::CommandBufferSubmitInfo<'static>> {
    let broken = l.iter().any(|s| s.0.broken);
    if broken {
        static TIMES: AtomicU64 = AtomicU64::new(0);
        let n = TIMES.fetch_add(1, Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            crate::gpu_log!(2, "work the driver had no memory for is left out, with what belongs to it ({n} times so far)");
        }
    }
    l.iter().filter(|s| !broken || !s.0.broken && s.0.apart.load(Acquire)).filter_map(|s| s.0.r.as_ref()).map(|r| vk::CommandBufferSubmitInfo::default().command_buffer(r.raw)).collect()
}

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(r) = self.r.take() {
            let l = match &self.gpu.side {
                Some(s) if r.beside => &s.free,
                _ => &self.gpu.free_commands,
            };
            l.lock().push((self.last.load(Acquire), r));
        }
    }
}

/// What must be in order before something else happens, put together where it isn't recorded (`Commands::all`).
#[derive(Default, Clone)]
pub struct Barriers {
    images: Vec<vk::ImageMemoryBarrier2<'static>>,
    memory: vk::MemoryBarrier2<'static>,
}
// SAFETY: plain numbers and the names of images their makers keep.
unsafe impl Send for Barriers {}
unsafe impl Sync for Barriers {}

impl Barriers {
    /// An image's levels `mip..mip + mips` (all: u32::MAX) go from one use to another.
    pub fn image(&mut self, i: &Image, mip: u32, mips: u32, from: Use, to: Use) {
        self.images.push(change(i, mip, mips, from, to));
    }
    /// What was done to buffers is seen by another use of them.
    pub fn buffers(&mut self, from: Use, to: Use) {
        let ((s0, a0, _), (s1, a1, _)) = (of(from), of(to));
        self.memory.src_stage_mask |= s0;
        self.memory.src_access_mask |= a0 & WRITES;
        self.memory.dst_stage_mask |= s1;
        self.memory.dst_access_mask |= a1;
    }
    /// Others besides.
    pub fn add(&mut self, o: &Barriers) {
        self.images.extend_from_slice(&o.images);
        self.memory.src_stage_mask |= o.memory.src_stage_mask;
        self.memory.src_access_mask |= o.memory.src_access_mask;
        self.memory.dst_stage_mask |= o.memory.dst_stage_mask;
        self.memory.dst_access_mask |= o.memory.dst_access_mask;
    }
    pub fn is_empty(&self) -> bool {
        self.images.is_empty() && self.memory.src_stage_mask.is_empty() && self.memory.dst_stage_mask.is_empty()
    }
    pub fn clear(&mut self) {
        self.images.clear();
        self.memory = Default::default();
    }
    pub fn len(&self) -> usize {
        self.images.len() + !self.memory.dst_stage_mask.is_empty() as usize
    }
}

fn change(i: &Image, mip: u32, mips: u32, from: Use, to: Use) -> vk::ImageMemoryBarrier2<'static> {
    let ((s0, a0, l0), (s1, a1, l1)) = (of(from), of(to));
    let levels = if mips == u32::MAX { vk::REMAINING_MIP_LEVELS } else { mips };
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(s0)
        .src_access_mask(a0 & WRITES)
        .dst_stage_mask(s1)
        .dst_access_mask(a1)
        .old_layout(l0)
        .new_layout(l1)
        .image(i.raw)
        .subresource_range(vk::ImageSubresourceRange { aspect_mask: i.aspect, base_mip_level: mip, level_count: levels, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS })
}

/// A set of targets to draw into.
#[derive(Clone, Copy)]
pub struct Pass<'a> {
    pub colors: [Option<(&'a View, Load)>; 8],
    /// The view, what happens to its depth and to its stencil, whether it is only tested against.
    pub depth: Option<(&'a View, Load, Load, Access)>,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    /// It goes on where another recording of the same submission left off, or is left for the next one to go on with.
    pub resumes: bool,
    pub suspends: bool,
}

/// Stages, accesses and layout of a use.
fn of(u: Use) -> (vk::PipelineStageFlags2, vk::AccessFlags2, vk::ImageLayout) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    let a = u.access;
    let mut shaders = S::NONE;
    for (bit, s) in [(stages::VERTEX, S::PRE_RASTERIZATION_SHADERS), (stages::PIXEL, S::FRAGMENT_SHADER), (stages::COMPUTE, S::COMPUTE_SHADER)] {
        if u.stages & bit != 0 {
            shaders |= s;
        }
    }
    let tests = S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
    match a {
        Access::Nothing => (S::NONE, A::NONE, L::UNDEFINED),
        Access::Read => (shaders, A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ, L::SHADER_READ_ONLY_OPTIMAL),
        Access::Storage | Access::Apart => (shaders, A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE, L::GENERAL),
        Access::Others => (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE, L::GENERAL),
        Access::Color => (S::COLOR_ATTACHMENT_OUTPUT, A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE, L::COLOR_ATTACHMENT_OPTIMAL),
        Access::Depth => (tests, A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE, L::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        Access::DepthHalf => (tests | shaders, A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE | A::SHADER_SAMPLED_READ, L::DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL),
        Access::DepthRead => (tests | shaders, A::DEPTH_STENCIL_ATTACHMENT_READ | A::SHADER_SAMPLED_READ, L::DEPTH_STENCIL_READ_ONLY_OPTIMAL),
        Access::CopyFrom => (S::ALL_TRANSFER, A::TRANSFER_READ, L::TRANSFER_SRC_OPTIMAL),
        Access::CopyTo => (S::ALL_TRANSFER, A::TRANSFER_WRITE, L::TRANSFER_DST_OPTIMAL),
        Access::Present => (S::NONE, A::NONE, L::PRESENT_SRC_KHR),
        Access::Build => (S::ACCELERATION_STRUCTURE_BUILD_KHR, A::ACCELERATION_STRUCTURE_READ_KHR | A::ACCELERATION_STRUCTURE_WRITE_KHR | A::SHADER_READ, L::UNDEFINED),
        Access::Trace => (shaders, A::ACCELERATION_STRUCTURE_READ_KHR, L::UNDEFINED),
        Access::Host => (S::HOST, A::HOST_READ, L::UNDEFINED),
        Access::Indirect => (S::DRAW_INDIRECT, A::INDIRECT_COMMAND_READ, L::UNDEFINED),
        Access::Input => (S::VERTEX_INPUT | shaders, A::VERTEX_ATTRIBUTE_READ | A::INDEX_READ | A::UNIFORM_READ | A::SHADER_STORAGE_READ | A::SHADER_SAMPLED_READ, L::UNDEFINED),
        Access::Arguments => (S::VERTEX_INPUT | S::DRAW_INDIRECT | shaders, A::VERTEX_ATTRIBUTE_READ | A::INDEX_READ | A::UNIFORM_READ | A::INDIRECT_COMMAND_READ | A::SHADER_STORAGE_READ | A::SHADER_SAMPLED_READ, L::UNDEFINED),
    }
}

const WRITES: vk::AccessFlags2 = vk::AccessFlags2::from_raw(
    vk::AccessFlags2::MEMORY_WRITE.as_raw() | vk::AccessFlags2::SHADER_STORAGE_WRITE.as_raw() | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw() | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw() | vk::AccessFlags2::TRANSFER_WRITE.as_raw() | vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw(),
);

fn layers(i: &Image, r: &Region, aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers { aspect_mask: aspect & i.aspect, mip_level: r.mip, base_array_layer: r.layer, layer_count: r.layers }
}

impl Gpu {
    /// A new recording of something small.
    pub fn commands(&'static self) -> Result<Commands, String> {
        self.recording(false, false)
    }
    /// A new recording of a part of a frame.
    pub fn commands_large(&'static self) -> Result<Commands, String> {
        self.recording(false, true)
    }
    /// The same, that may be submitted more than once (`Submission::again`).
    pub fn commands_again(&'static self) -> Result<Commands, String> {
        self.recording(true, true)
    }
    fn recording(&'static self, again: bool, large: bool) -> Result<Commands, String> {
        let ready = {
            let mut g = self.ready_commands.lock();
            // (Each kind is begun ahead as what it was. Those for more than once were made anew nearly every time until 2026-12-25, a dozen a frame, and piled up here: 2 GB for each area
            // played, until the card was lost after nine minutes. The one done with last comes first: those that aren't needed any more stay behind, and go.)
            g.iter().rposition(|r| r.again == again && r.large == large).map(|i| g.remove(i))
        };
        let r = match ready {
            Some(r) => r,
            None => {
                let done = self.finished();
                let free = {
                    let mut g = self.free_commands.lock();
                    g.iter().position(|x| x.0 <= done && x.1.large == large).map(|i| g.swap_remove(i).1)
                };
                self.begin(free, None, again, large)?
            }
        };
        Ok(Commands { gpu: self, cmd: r.raw, r: Some(r), images: Vec::new(), memory: Default::default(), local: Default::default(), beside: false, begun: Begun::new(self) })
    }

    /// How many recorders there are, in work, done or begun ahead.
    pub fn recorders(&self) -> u64 {
        self.recorders.load(Relaxed)
    }

    /// A new recording of compute work and copies between buffers, for `submit_beside`.
    pub fn commands_beside(&'static self) -> Result<Commands, String> {
        let Some(s) = &self.side else { return self.commands() };
        let ready = s.ready.lock().pop();
        let r = match ready {
            Some(r) => r,
            None => {
                let done = s.over(&self.dev);
                let free = {
                    let mut g = s.free.lock();
                    g.iter().position(|x| x.0 <= done).map(|i| g.swap_remove(i).1)
                };
                self.begin(free, Some(s.family), false, true)?
            }
        };
        Ok(Commands { gpu: self, cmd: r.raw, r: Some(r), images: Vec::new(), memory: Default::default(), local: Default::default(), beside: true, begun: Begun::new(self) })
    }

    /// Begins the recordings the device is done with again, ahead of who needs them, and has those go that nobody needs any more.
    pub(crate) fn make_ready(&self) {
        let dry = self.dry.swap(false, AcqRel);
        let again = |from: &parking_lot::Mutex<Vec<(u64, Recorder)>>, done: u64, to: &parking_lot::Mutex<Vec<Recorder>>, family: Option<u32>| {
            let mut free = Vec::new();
            from.lock().retain_mut(|x| {
                let over = x.0 <= done;
                if over {
                    free.push(Recorder { used: Instant::now(), ..x.1 });
                }
                !over
            });
            let gone: Vec<Recorder> = {
                let mut g = to.lock();
                // (Where the driver finds no memory those that wait here go at once: what they hold is all there is to give back.)
                let idle = if dry { Duration::ZERO } else { IDLE };
                let old: Vec<usize> = (0..g.len()).filter(|&i| g[i].used.elapsed() > idle).take(16).collect();
                old.into_iter().rev().map(|i| g.remove(i)).collect()
            };
            gone.into_iter().for_each(|r| self.let_recorder_go(r));
            if dry {
                free.into_iter().for_each(|r| self.let_recorder_go(r));
                return;
            }
            let l: Vec<_> = free.into_iter().filter_map(|r| { let (again, large) = (r.again, r.large); self.begin(Some(r), family, again, large) }.map_err(|e| crate::say(2, &e)).ok()).collect();
            to.lock().extend(l);
        };
        again(&self.free_commands, self.finished(), &self.ready_commands, None);
        if let Some(s) = &self.side {
            again(&s.free, s.over(&self.dev), &s.ready, Some(s.family));
        }
    }

    /// Gives a recorder back that the device is done with and nobody records into.
    ///
    /// **First its memory, then the pool**: it waits here begun already. NVIDIA's driver, 621.40, gives the memory of a pool that goes with a recording under way to others while it is still in use: some launch of a
    /// program elsewhere holds nothing but zeros then, and the device is lost, `SKEDCHECK16_CTA_THREAD_DIMENSION_ZERO` in Windows' log or a write to address 0. Vulkan allows it. Found and proven in the owner's
    /// another port, which lost the device eight times in two days so (its c1560a0c, 2026-12-26). This port had the same lines since 2026-12-25; its one loss of that kind (`b44`) was before them.
    fn let_recorder_go(&self, r: Recorder) {
        self.recorders.fetch_sub(1, Relaxed);
        // SAFETY: as said above; the pool's only recording goes with it.
        unsafe {
            let _ = self.dev.reset_command_pool(r.pool, vk::CommandPoolResetFlags::RELEASE_RESOURCES);
            self.dev.destroy_command_pool(r.pool, None);
        }
    }

    /// `f` again as long as the driver finds no memory for what it asks for, some seconds at the most: what other programs hold comes and goes, and what this one can spare goes meanwhile.
    pub(crate) fn patient<T>(&self, what: &str, mut f: impl FnMut() -> Result<T, vk::Result>) -> Result<T, String> {
        let from = Instant::now();
        loop {
            match f() {
                Err(e @ (vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY)) if from.elapsed() < super::PATIENT => {
                    self.short(what, e);
                    std::thread::sleep(Duration::from_millis(5));
                }
                r => return err(what, r),
            }
        }
    }
    /// The driver found no memory for something: it is said a few times, and what waits to be used again is given back.
    fn short(&self, what: &str, e: vk::Result) {
        let n = self.shorts.fetch_add(1, Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            crate::gpu_log!(1, "the driver has no memory for {what} ({e}): asked again ({n} times so far)");
        }
        self.dry.store(true, Release);
        self.collect();
    }
    /// How often the driver found no memory for a recording or a submission.
    pub fn shorts(&self) -> u64 {
        self.shorts.load(Relaxed)
    }

    /// What `f` records, again where the driver had no memory for it. After some seconds of that one that is missing (`Submission::missing`), and until something went well again the next ones aren't tried for
    /// long.
    pub fn patiently(&'static self, f: impl FnMut() -> Result<Submission, String>) -> Submission {
        self.patiently_for(if self.gave_up.load(Relaxed) { Duration::from_millis(100) } else { super::PATIENT }, f)
    }
    /// The same for as long as is said.
    pub fn patiently_for(&'static self, most: Duration, mut f: impl FnMut() -> Result<Submission, String>) -> Submission {
        let from = Instant::now();
        loop {
            let r = f();
            if let Ok(s) = r
                && !s.broken()
            {
                if self.gave_up.load(Relaxed) {
                    self.gave_up.store(false, Relaxed);
                }
                return s;
            }
            if from.elapsed() > most {
                self.gave_up.store(true, Relaxed);
                return Submission::missing(self);
            }
            self.dry.store(true, Release);
            self.collect();
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A recording begun: one the device is done with, or a new one. `beside`: the family of the queue that only computes; `again`: it may be submitted more than once.
    fn begin(&self, free: Option<Recorder>, beside: Option<u32>, again: bool, large: bool) -> Result<Recorder, String> {
        // SAFETY: a pool is reset and used only once the device has finished its commands.
        unsafe {
            let mut r = match free {
                Some(r) => {
                    if let Err(e) = self.patient("a recording to begin again", || self.dev.reset_command_pool(r.pool, vk::CommandPoolResetFlags::empty())) {
                        self.let_recorder_go(r);
                        return Err(e);
                    }
                    r
                }
                None => {
                    let pool = self.patient("a recorder", || self.dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(beside.unwrap_or(self.family)).flags(vk::CommandPoolCreateFlags::TRANSIENT), None))?;
                    let raw = match self.patient("a recording", || self.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))) {
                        Ok(l) => l[0],
                        Err(e) => {
                            self.dev.destroy_command_pool(pool, None);
                            return Err(e);
                        }
                    };
                    self.recorders.fetch_add(1, Relaxed);
                    Recorder { pool, raw, again, large, beside: beside.is_some(), used: Instant::now() }
                }
            };
            (r.again, r.large) = (again, large);
            let flags = if again { vk::CommandBufferUsageFlags::SIMULTANEOUS_USE } else { vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT };
            if let Err(e) = self.patient("a recording's beginning", || self.dev.begin_command_buffer(r.raw, &vk::CommandBufferBeginInfo::default().flags(flags))) {
                self.let_recorder_go(r);
                return Err(e);
            }
            let cmd = r.raw;
            for (p, l) in [(vk::PipelineBindPoint::COMPUTE, self.layouts[1]), (vk::PipelineBindPoint::GRAPHICS, self.layouts[0])].into_iter().take(if beside.is_some() { 1 } else { 2 }) {
                self.dev.cmd_bind_descriptor_sets(cmd, p, l, 0, &[self.table.set], &[]);
            }
            Ok(r)
        }
    }

    /// Submits recordings in order as one; waits for what `wait` names first (an image to draw on), signals what `signal`
    /// names after. Returns the submission's number.
    #[track_caller]
    pub fn submit(&self, l: Vec<Submission>, wait: &[vk::Semaphore], signal: Option<vk::Semaphore>) -> Result<u64, String> {
        let (by, recordings) = (std::panic::Location::caller(), l.len());
        let infos = sent(&l);
        let mut waits: Vec<_> = wait.iter().map(|&s| vk::SemaphoreSubmitInfo::default().semaphore(s).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)).collect();
        let q = self.queue.lock();
        waits.extend(self.pending_beside());
        let n = self.submitted.load(Acquire) + 1;
        let mut signals = vec![vk::SemaphoreSubmitInfo::default().semaphore(self.timeline).value(n).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        if let Some(s) = signal {
            signals.push(vk::SemaphoreSubmitInfo::default().semaphore(s).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS));
        }
        let mut frame = vk::LatencySubmissionPresentIdNV::default().present_id(self.frame.load(Relaxed));
        let mut info = vk::SubmitInfo2::default().command_buffer_infos(&infos).wait_semaphore_infos(&waits).signal_semaphore_infos(&signals);
        if self.caps.reflex && frame.present_id != 0 {
            info = info.push_next(&mut frame);
        }
        let info = [info];
        // SAFETY: the queue is held; the recordings are finished, and submitted once but for those made for more.
        self.handed_in("work", || unsafe { self.dev.queue_submit2(*q, &info, vk::Fence::null()) })?;
        self.fault.handed(n, by, recordings);
        self.submitted.store(n, Release);
        drop(q);
        l.iter().for_each(|s| s.submitted(n));
        Ok(n)
    }

    /// A submission: again where there was no memory for it (nothing happened then), and what is known of the device's end where it is lost.
    pub(super) fn handed_in(&self, what: &str, mut f: impl FnMut() -> Result<(), vk::Result>) -> Result<(), String> {
        let mut lost = false;
        let t0 = std::time::Instant::now();
        let r = self.patient(what, || {
            let r = f();
            lost = r == Err(vk::Result::ERROR_DEVICE_LOST);
            r
        });
        if lost {
            self.lost();
        }
        // (It only puts it in line as a rule, in some 50 us.)
        if t0.elapsed().as_millis() >= 3 {
            gpu_log!(0, "the driver took {:.1} ms to take {what}", t0.elapsed().as_secs_f64() * 1e3);
        }
        r
    }

    /// Notes every barrier from now on, or gives out those noted (tests): which recording, what.
    pub fn stops(&self, on: bool) -> Vec<(u64, String)> {
        use ash::vk::Handle;
        std::mem::replace(&mut *STOPS.lock(), on.then(Vec::new)).unwrap_or_default().into_iter().map(|(c, s)| (c.as_raw(), s)).collect()
    }

    pub(crate) fn with_queue<T>(&self, f: impl FnOnce(vk::Queue) -> T) -> T {
        let q = self.queue.lock();
        f(*q)
    }
}

impl Commands {
    pub fn finish(mut self) -> Submission {
        self.barriers();
        // SAFETY: the recording was begun by `commands`.
        let mut r = unsafe { self.gpu.dev.end_command_buffer(self.cmd) };
        if self.r.as_ref().is_some_and(|r| r.large) && breaks() {
            r = Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        }
        if let Err(e) = r {
            self.gpu.short("all of a recording", e);
        }
        Submission(Arc::new(Held { r: self.r.take(), gpu: self.gpu, last: AtomicU64::new(0), begun: self.begun, broken: r.is_err(), apart: AtomicBool::new(false) }))
    }

    pub fn gpu(&self) -> &'static Gpu {
        self.gpu
    }
    pub(crate) fn raw(&self) -> vk::CommandBuffer {
        self.cmd
    }
    /// Runs a compute program of the port's own, with `words` as its constants.
    pub fn compute(&mut self, p: &Pipeline, words: &[u32], x: u32, y: u32, z: u32) {
        self.pipeline(p);
        self.words(true, 0, words);
        self.dispatch(x, y, z);
    }

    /// Lets another maker's library record, outside any pass, after the barriers asked for. Nothing set before holds after it
    /// but the table.
    pub fn lend(&mut self, f: impl FnOnce(vk::CommandBuffer)) {
        self.barriers();
        f(self.cmd);
        for (p, l) in [vk::PipelineBindPoint::GRAPHICS, vk::PipelineBindPoint::COMPUTE].into_iter().zip(self.gpu.layouts) {
            // SAFETY: as when the recording was begun.
            unsafe { self.gpu.dev.cmd_bind_descriptor_sets(self.cmd, p, l, 0, &[self.gpu.table.set], &[]) };
        }
    }

    // --- Ordering -----------------------------------------------------------------------------------------------------

    /// Asks for an image (all of it) to go from one access to another; `barriers` carries it out.
    pub fn image(&mut self, i: &Image, from: impl Into<Use>, to: impl Into<Use>) {
        // (Two changes of one image have an order only in two barriers. Levels of it, all changed at once, don't meet.)
        if self.images.iter().any(|b| b.image == i.raw && b.subresource_range.level_count == vk::REMAINING_MIP_LEVELS) {
            self.barriers();
        }
        self.images.push(change(i, 0, u32::MAX, from.into(), to.into()));
    }

    /// The same for one mip level of an image.
    pub fn image_mip(&mut self, i: &Image, mip: u32, from: impl Into<Use>, to: impl Into<Use>) {
        if self.images.iter().any(|b| b.image == i.raw && b.subresource_range.base_mip_level == mip) {
            self.barriers();
        }
        self.image(i, from, to);
        let r = &mut self.images.last_mut().unwrap().subresource_range;
        (r.base_mip_level, r.level_count) = (mip, 1);
    }

    /// Asks for the results of one kind of access to buffers to be seen by another.
    pub fn buffers(&mut self, from: impl Into<Use>, to: impl Into<Use>) {
        let ((s0, a0, _), (s1, a1, _)) = (of(from.into()), of(to.into()));
        self.memory.src_stage_mask |= s0;
        self.memory.src_access_mask |= a0 & WRITES;
        self.memory.dst_stage_mask |= s1;
        self.memory.dst_access_mask |= a1;
    }

    /// Drawing into a target goes on in another pass: what each pixel gets is to come in order, nothing more.
    pub fn goes_on(&mut self, a: Access) {
        let (s, x, _) = of(a.into());
        self.local.src_stage_mask |= s;
        self.local.src_access_mask |= x & WRITES;
        self.local.dst_stage_mask |= s;
        self.local.dst_access_mask |= x;
    }

    /// Carries out barriers put together elsewhere, together with those asked for. Not within a pass.
    pub fn all(&mut self, b: &Barriers) {
        if !b.images.is_empty() && !self.images.is_empty() {
            self.barriers();
        }
        self.images.extend_from_slice(&b.images);
        self.memory.src_stage_mask |= b.memory.src_stage_mask;
        self.memory.src_access_mask |= b.memory.src_access_mask;
        self.memory.dst_stage_mask |= b.memory.dst_stage_mask;
        self.memory.dst_access_mask |= b.memory.dst_access_mask;
        self.barriers();
    }

    pub fn has_barriers(&self) -> bool {
        !self.images.is_empty() || !self.memory.src_stage_mask.is_empty() || !self.local.src_stage_mask.is_empty()
    }

    /// Carries out what was asked for. Not within a pass.
    pub fn barriers(&mut self) {
        if !self.has_barriers() {
            return;
        }
        if let Some(l) = STOPS.lock().as_mut() {
            let of = |s: vk::PipelineStageFlags2, a: vk::AccessFlags2, t: vk::PipelineStageFlags2| format!("{s:?} {a:?} > {t:?}");
            let i: Vec<String> = self.images.iter().map(|b| format!("{:?}>{:?} {:?}", b.old_layout, b.new_layout, b.image)).collect();
            l.push((self.cmd, format!("{}{}", i.join(", "), if self.memory.src_stage_mask.is_empty() { String::new() } else { format!(" memory {}", of(self.memory.src_stage_mask, self.memory.src_access_mask, self.memory.dst_stage_mask)) })));
        }
        if !self.local.src_stage_mask.is_empty() {
            let l = [std::mem::take(&mut self.local)];
            let d = vk::DependencyInfo::default().memory_barriers(&l).dependency_flags(vk::DependencyFlags::BY_REGION);
            // SAFETY: recording.
            unsafe { self.gpu.dev.cmd_pipeline_barrier2(self.cmd, &d) };
            if !self.has_barriers() {
                return;
            }
        }
        if self.beside {
            let m = &mut self.memory;
            (m.src_stage_mask, m.src_access_mask) = super::side::fit(m.src_stage_mask, m.src_access_mask);
            (m.dst_stage_mask, m.dst_access_mask) = super::side::fit(m.dst_stage_mask, m.dst_access_mask);
            if m.src_stage_mask.is_empty() || m.dst_stage_mask.is_empty() {
                // (Between this work and what another queue does stands a semaphore.)
                self.memory = Default::default();
                return;
            }
        }
        let m = [self.memory];
        let mut d = vk::DependencyInfo::default().image_memory_barriers(&self.images);
        if !self.memory.src_stage_mask.is_empty() {
            d = d.memory_barriers(&m);
        }
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_pipeline_barrier2(self.cmd, &d) };
        self.images.clear();
        self.memory = Default::default();
    }

    /// Everything before is over and seen by everything after it.
    pub fn everything(&mut self) {
        self.memory.src_stage_mask |= vk::PipelineStageFlags2::ALL_COMMANDS;
        self.memory.src_access_mask |= vk::AccessFlags2::MEMORY_WRITE;
        self.memory.dst_stage_mask |= vk::PipelineStageFlags2::ALL_COMMANDS;
        self.memory.dst_access_mask |= vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        self.barriers();
    }

    // --- Passes and state ---------------------------------------------------------------------------------------------

    pub fn begin(&mut self, p: &Pass) {
        self.barriers();
        let load = |l: Load| match l {
            Load::Keep => vk::AttachmentLoadOp::LOAD,
            Load::Discard => vk::AttachmentLoadOp::DONT_CARE,
            Load::Clear(_) => vk::AttachmentLoadOp::CLEAR,
        };
        let n = p.colors.iter().rposition(|c| c.is_some()).map_or(0, |i| i + 1);
        let colors: Vec<_> = p.colors[..n]
            .iter()
            .map(|c| match c {
                None => vk::RenderingAttachmentInfo::default(),
                Some((v, l)) => {
                    let a = vk::RenderingAttachmentInfo::default().image_view(v.raw).image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL).load_op(load(*l)).store_op(vk::AttachmentStoreOp::STORE);
                    if let Load::Clear(c) = l { a.clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: *c } }) } else { a }
                }
            })
            .collect();
        let mut flags = vk::RenderingFlags::empty();
        if p.resumes {
            flags |= vk::RenderingFlags::RESUMING;
        }
        if p.suspends {
            flags |= vk::RenderingFlags::SUSPENDING;
        }
        let mut info = vk::RenderingInfo::default().flags(flags).render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: p.width, height: p.height } }).layer_count(p.layers.max(1)).color_attachments(&colors);
        let ds = |v: &View, l: Load, how: Access, written: bool| {
            let a = vk::RenderingAttachmentInfo::default()
                .image_view(v.raw)
                .image_layout(of(how.into()).2)
                .load_op(load(l))
                .store_op(if written { vk::AttachmentStoreOp::STORE } else { vk::AttachmentStoreOp::NONE });
            if let Load::Clear(c) = l { a.clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: c[0], stencil: c[1] as u32 } }) } else { a }
        };
        let (d, s);
        if let Some((v, dl, sl, how)) = p.depth {
            d = ds(v, dl, how, how == Access::Depth);
            s = ds(v, sl, how, how != Access::DepthRead);
            info = info.depth_attachment(&d);
            if v.desc.format.depth().class() == crate::FormatClass::DepthStencil {
                info = info.stencil_attachment(&s);
            }
        }
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_begin_rendering(self.cmd, &info) };
    }

    pub fn end(&mut self) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_end_rendering(self.cmd) };
    }

    /// Clears targets of the pass under way.
    pub fn clear_targets(&mut self, colors: &[(u32, [f32; 4])], depth: Option<f32>, stencil: Option<u8>, area: Rect, layers: u32) {
        let mut l: Vec<_> = colors.iter().map(|&(i, c)| vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::COLOR, color_attachment: i, clear_value: vk::ClearValue { color: vk::ClearColorValue { float32: c } } }).collect();
        let mut aspect = vk::ImageAspectFlags::empty();
        if depth.is_some() {
            aspect |= vk::ImageAspectFlags::DEPTH;
        }
        if stencil.is_some() {
            aspect |= vk::ImageAspectFlags::STENCIL;
        }
        if !aspect.is_empty() {
            l.push(vk::ClearAttachment { aspect_mask: aspect, color_attachment: 0, clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: depth.unwrap_or(0.0), stencil: stencil.unwrap_or(0) as u32 } } });
        }
        let r = [vk::ClearRect { rect: rect(area), base_array_layer: 0, layer_count: layers.max(1) }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_clear_attachments(self.cmd, &l, &r) };
    }

    pub fn pipeline(&mut self, p: &Pipeline) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_bind_pipeline(self.cmd, if p.compute { vk::PipelineBindPoint::COMPUTE } else { vk::PipelineBindPoint::GRAPHICS }, p.raw) };
    }

    pub fn topology(&mut self, t: Topology) {
        let t = match t {
            Topology::Points => vk::PrimitiveTopology::POINT_LIST,
            Topology::Lines => vk::PrimitiveTopology::LINE_LIST,
            Topology::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
            Topology::Triangles => vk::PrimitiveTopology::TRIANGLE_LIST,
            Topology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
            Topology::Patches(_) => vk::PrimitiveTopology::PATCH_LIST,
        };
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_set_primitive_topology(self.cmd, t) };
    }

    /// Viewports and scissors, as many of each. y points up in clip space (Direct3D's way), whatever the interface's own is.
    pub fn viewports(&mut self, v: &[Viewport], s: &[Rect]) {
        let mut vs = [vk::Viewport::default(); 16];
        let mut ss = [vk::Rect2D::default(); 16];
        for (i, (v, r)) in v.iter().zip(s).enumerate().take(16) {
            vs[i] = vk::Viewport { x: v.x, y: v.y + v.height, width: v.width.max(1.0), height: -v.height, min_depth: v.min.clamp(0.0, 1.0), max_depth: v.max.clamp(0.0, 1.0) };
            if v.height == 0.0 {
                vs[i].height = -1.0;
            }
            ss[i] = rect(*r);
        }
        let n = v.len().clamp(1, 16);
        // SAFETY: recording.
        unsafe {
            self.gpu.dev.cmd_set_viewport_with_count(self.cmd, &vs[..n]);
            self.gpu.dev.cmd_set_scissor_with_count(self.cmd, &ss[..n]);
        }
    }

    /// Culling, depth, stencil and bias; what equals `last` isn't recorded again.
    pub fn raster(&mut self, s: &RasterState, last: Option<&RasterState>) {
        let d = &self.gpu.dev;
        let c = self.cmd;
        // SAFETY: recording.
        unsafe {
            let new = |f: fn(&RasterState, &RasterState) -> bool| last.is_none_or(|l| !f(s, l));
            if new(|a, b| (a.cull_front, a.cull_back) == (b.cull_front, b.cull_back)) {
                let mut m = vk::CullModeFlags::NONE;
                if s.cull_front {
                    m |= vk::CullModeFlags::FRONT;
                }
                if s.cull_back {
                    m |= vk::CullModeFlags::BACK;
                }
                d.cmd_set_cull_mode(c, m);
            }
            if new(|a, b| a.front_ccw == b.front_ccw) {
                d.cmd_set_front_face(c, if s.front_ccw { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE });
            }
            if new(|a, b| a.bias == b.bias) {
                let on = s.bias[0] != 0.0 || s.bias[2] != 0.0;
                d.cmd_set_depth_bias_enable(c, on);
                if on {
                    d.cmd_set_depth_bias(c, s.bias[0], s.bias[1], s.bias[2]);
                }
            }
            if new(|a, b| (a.depth_test, a.depth_write, a.depth_compare) == (b.depth_test, b.depth_write, b.depth_compare)) {
                d.cmd_set_depth_test_enable(c, s.depth_test);
                d.cmd_set_depth_write_enable(c, s.depth_test && s.depth_write);
                d.cmd_set_depth_compare_op(c, compare(s.depth_compare));
            }
            if new(|a, b| (a.stencil, a.stencil_read, a.stencil_write, a.front, a.back, a.stencil_ref) == (b.stencil, b.stencil_read, b.stencil_write, b.front, b.back, b.stencil_ref)) {
                d.cmd_set_stencil_test_enable(c, s.stencil);
                if s.stencil {
                    for (face, f) in [(vk::StencilFaceFlags::FRONT, s.front), (vk::StencilFaceFlags::BACK, s.back)] {
                        d.cmd_set_stencil_op(c, face, stencil_op(f.ops[0]), stencil_op(f.ops[2]), stencil_op(f.ops[1]), compare_index(f.compare));
                    }
                }
                let both = vk::StencilFaceFlags::FRONT_AND_BACK;
                if !s.stencil && last.is_none() {
                    d.cmd_set_stencil_op(c, both, vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::StencilOp::KEEP, vk::CompareOp::ALWAYS);
                }
                d.cmd_set_stencil_compare_mask(c, both, s.stencil_read as u32);
                d.cmd_set_stencil_write_mask(c, both, s.stencil_write as u32);
                d.cmd_set_stencil_reference(c, both, s.stencil_ref as u32);
            }
        }
    }

    /// No culling, no depth, no stencil: a plain draw of one's own.
    pub fn plain_state(&mut self) {
        let face = crate::StencilFace { ops: [0; 3], compare: 7 };
        let s = RasterState {
            cull_front: false,
            cull_back: false,
            front_ccw: false,
            bias: [0.0; 3],
            depth_test: false,
            depth_write: false,
            depth_compare: crate::Compare::Always,
            stencil: false,
            stencil_read: 255,
            stencil_write: 255,
            front: face,
            back: face,
            stencil_ref: 0,
        };
        self.raster(&s, None);
        self.blend_constants([0.0; 4]);
        if self.gpu.caps.dynamic_clamp {
            self.clamp_depth(false);
        }
    }

    /// Depth beyond the viewport's range clamped instead of cut off (`Caps::dynamic_clamp`).
    pub fn clamp_depth(&mut self, on: bool) {
        // SAFETY: recording.
        unsafe { self.gpu.dynamic.cmd_set_depth_clamp_enable(self.cmd, on) };
    }

    pub fn blend_constants(&mut self, c: [f32; 4]) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_set_blend_constants(self.cmd, &c) };
    }

    // --- Resources of draws and dispatches ----------------------------------------------------------------------------

    /// Words of push constants from word `at` on, for draws or for dispatches (each kind has to be told again after the other).
    pub fn words(&mut self, compute: bool, at: u32, w: &[u32]) {
        let tell = |stage, at: u32, w: &[u32]| {
            if !w.is_empty() {
                // SAFETY: recording; the words are plain data.
                unsafe { self.gpu.dev.cmd_push_constants(self.cmd, self.gpu.layouts[compute as usize], stage, at * 4, std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4)) };
            }
        };
        if compute {
            return tell(vk::ShaderStageFlags::COMPUTE, at, w);
        }
        let (vertex, pixel) = w.split_at((super::pipeline::VERTEX_WORDS.saturating_sub(at) as usize).min(w.len()));
        tell(vk::ShaderStageFlags::VERTEX, at, vertex);
        tell(vk::ShaderStageFlags::FRAGMENT, at + vertex.len() as u32, pixel);
    }

    /// Uniform buffers: (binding, buffer, offset, bytes).
    pub fn constants(&mut self, compute: bool, l: &[(u32, &Buffer, u64, u64)]) {
        // (Room that is filled only as far as it is used: this runs at nearly every draw.)
        let mut infos = [const { MaybeUninit::<vk::DescriptorBufferInfo>::uninit() }; CONSTANTS as usize];
        let mut w = [const { MaybeUninit::<vk::WriteDescriptorSet>::uninit() }; CONSTANTS as usize];
        for (i, x) in l.iter().enumerate() {
            let info: *const _ = infos[i].write(vk::DescriptorBufferInfo { buffer: x.1.raw, offset: x.2, range: x.3 });
            w[i].write(vk::WriteDescriptorSet { dst_binding: x.0, descriptor_count: 1, descriptor_type: vk::DescriptorType::UNIFORM_BUFFER, p_buffer_info: info, ..Default::default() });
        }
        // SAFETY: recording; as many writes as were just made, and the infos they name outlive the call.
        unsafe {
            let w = std::slice::from_raw_parts(w.as_ptr() as *const vk::WriteDescriptorSet, l.len());
            self.gpu.push.cmd_push_descriptor_set(self.cmd, if compute { vk::PipelineBindPoint::COMPUTE } else { vk::PipelineBindPoint::GRAPHICS }, self.gpu.layouts[compute as usize], 1, w);
        }
    }

    pub fn vertex_buffer(&mut self, slot: u32, b: &Buffer, offset: u64) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_bind_vertex_buffers(self.cmd, slot, &[b.raw], &[offset]) };
    }

    pub fn index_buffer(&mut self, b: &Buffer, offset: u64, wide: bool) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_bind_index_buffer(self.cmd, b.raw, offset, if wide { vk::IndexType::UINT32 } else { vk::IndexType::UINT16 }) };
    }

    // --- Work ---------------------------------------------------------------------------------------------------------

    pub fn draw(&mut self, count: u32, instances: u32, first: u32, first_instance: u32) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_draw(self.cmd, count, instances, first, first_instance) };
    }
    pub fn draw_indexed(&mut self, count: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_draw_indexed(self.cmd, count, instances, first, base, first_instance) };
    }
    pub fn draw_indirect(&mut self, b: &Buffer, offset: u64, indexed: bool) {
        // SAFETY: recording.
        unsafe { if indexed { self.gpu.dev.cmd_draw_indexed_indirect(self.cmd, b.raw, offset, 1, 0) } else { self.gpu.dev.cmd_draw_indirect(self.cmd, b.raw, offset, 1, 0) } };
    }
    /// `count` draws whose arguments lie `stride` bytes apart.
    pub fn draws_indirect(&mut self, b: &Buffer, offset: u64, indexed: bool, count: u32, stride: u32) {
        // SAFETY: recording.
        unsafe { if indexed { self.gpu.dev.cmd_draw_indexed_indirect(self.cmd, b.raw, offset, count, stride) } else { self.gpu.dev.cmd_draw_indirect(self.cmd, b.raw, offset, count, stride) } };
    }
    /// What is drawn from here to `condition_end` is so only where the word at `offset` isn't zero (`not`: is zero).
    pub fn condition(&mut self, b: &Buffer, offset: u64, not: bool) {
        let i = vk::ConditionalRenderingBeginInfoEXT::default().buffer(b.raw).offset(offset).flags(if not { vk::ConditionalRenderingFlagsEXT::INVERTED } else { vk::ConditionalRenderingFlagsEXT::empty() });
        // SAFETY: recording, on a device that can (`Caps::conditional`).
        unsafe { (self.gpu.conditional.fp().cmd_begin_conditional_rendering_ext)(self.cmd, &i) };
    }
    pub fn condition_end(&mut self) {
        // SAFETY: as for `condition`.
        unsafe { (self.gpu.conditional.fp().cmd_end_conditional_rendering_ext)(self.cmd) };
    }
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_dispatch(self.cmd, x, y, z) };
    }
    pub fn dispatch_indirect(&mut self, b: &Buffer, offset: u64) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_dispatch_indirect(self.cmd, b.raw, offset) };
    }

    // --- Copies (images in CopyFrom and CopyTo) -----------------------------------------------------------------------

    pub fn copy_buffer(&mut self, from: &Buffer, at: u64, to: &Buffer, offset: u64, size: u64) {
        let r = [vk::BufferCopy { src_offset: at, dst_offset: offset, size }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_copy_buffer(self.cmd, from.raw, to.raw, &r) };
    }

    /// Parts of one buffer into places of another: from where, to where, bytes.
    pub fn copy_parts(&mut self, from: &Buffer, to: &Buffer, l: &[(u64, u64, u64)]) {
        let r: Vec<_> = l.iter().map(|x| vk::BufferCopy { src_offset: x.0, dst_offset: x.1, size: x.2 }).collect();
        if !r.is_empty() {
            // SAFETY: recording.
            unsafe { self.gpu.dev.cmd_copy_buffer(self.cmd, from.raw, to.raw, &r) };
        }
    }

    /// From a buffer whose rows are `row` texels (0: tight) to an image.
    pub fn copy_to_image(&mut self, from: &Buffer, at: u64, row: u32, rows: u32, to: &Image, r: &Region, stencil: bool) {
        let c = [self.buffer_image(at, row, rows, to, r, stencil)];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_copy_buffer_to_image(self.cmd, from.raw, to.raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &c) };
    }
    pub fn copy_from_image(&mut self, from: &Image, r: &Region, to: &Buffer, at: u64, stencil: bool) {
        let c = [self.buffer_image(at, 0, 0, from, r, stencil)];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_copy_image_to_buffer(self.cmd, from.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, to.raw, &c) };
    }
    fn buffer_image(&self, at: u64, row: u32, rows: u32, i: &Image, r: &Region, stencil: bool) -> vk::BufferImageCopy {
        let aspect = if stencil { vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH };
        vk::BufferImageCopy {
            buffer_offset: at,
            buffer_row_length: row,
            buffer_image_height: rows,
            image_subresource: layers(i, r, aspect),
            image_offset: vk::Offset3D { x: r.offset[0], y: r.offset[1], z: r.offset[2] },
            image_extent: vk::Extent3D { width: r.size[0], height: r.size[1], depth: r.size[2] },
        }
    }

    pub fn copy_image(&mut self, from: &Image, a: &Region, to: &Image, b: &Region) {
        let all = vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let c = [vk::ImageCopy {
            src_subresource: layers(from, a, all),
            src_offset: vk::Offset3D { x: a.offset[0], y: a.offset[1], z: a.offset[2] },
            dst_subresource: layers(to, b, all),
            dst_offset: vk::Offset3D { x: b.offset[0], y: b.offset[1], z: b.offset[2] },
            extent: vk::Extent3D { width: a.size[0], height: a.size[1], depth: a.size[2] },
        }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_copy_image(self.cmd, from.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, to.raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &c) };
    }

    pub fn resolve(&mut self, from: &Image, a: &Region, to: &Image, b: &Region) {
        let c = [vk::ImageResolve {
            src_subresource: layers(from, a, vk::ImageAspectFlags::COLOR),
            src_offset: vk::Offset3D::default(),
            dst_subresource: layers(to, b, vk::ImageAspectFlags::COLOR),
            dst_offset: vk::Offset3D::default(),
            extent: vk::Extent3D { width: a.size[0], height: a.size[1], depth: 1 },
        }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_resolve_image(self.cmd, from.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, to.raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &c) };
    }

    /// Scales part of an image into part of another.
    pub fn blit(&mut self, from: &Image, a: &Region, to: &Image, b: &Region, linear: bool) {
        let o = |r: &Region| [vk::Offset3D { x: r.offset[0], y: r.offset[1], z: r.offset[2] }, vk::Offset3D { x: r.offset[0] + r.size[0] as i32, y: r.offset[1] + r.size[1] as i32, z: r.offset[2] + r.size[2] as i32 }];
        let c = [vk::ImageBlit { src_subresource: layers(from, a, from.aspect), src_offsets: o(a), dst_subresource: layers(to, b, to.aspect), dst_offsets: o(b) }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_blit_image(self.cmd, from.raw, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, to.raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &c, if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST }) };
    }

    /// Clears mip `mip` of `layers` layers of a colour image in CopyTo.
    pub fn clear_color(&mut self, i: &Image, mip: u32, layers: u32, c: [f32; 4]) {
        let r = [vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: mip, level_count: 1, base_array_layer: 0, layer_count: layers }];
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_clear_color_image(self.cmd, i.raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: c }, &r) };
    }

    /// Writes a few words into a buffer, in order with the copies around it.
    pub fn write_buffer(&mut self, b: &Buffer, offset: u64, words: &[u32]) {
        // SAFETY: recording; the words are plain data.
        unsafe { self.gpu.dev.cmd_update_buffer(self.cmd, b.raw, offset, std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4)) };
    }

    /// Clears layers of one level of a colour image in CopyTo; `whole`: the numbers are whole ones, by their bits.
    pub fn clear_image(&mut self, i: &Image, mip: u32, layer: u32, layers: u32, c: [u32; 4]) {
        let r = [vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: mip, level_count: 1, base_array_layer: layer, layer_count: layers }];
        // SAFETY: recording. (The bits of a clear colour are read as the image's format says.)
        unsafe { self.gpu.dev.cmd_clear_color_image(self.cmd, i.raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { uint32: c }, &r) };
    }
    /// Clears layers of one level of a depth image in CopyTo.
    pub fn clear_depth(&mut self, i: &Image, mip: u32, layer: u32, layers: u32, depth: Option<f32>, stencil: Option<u8>) {
        let mut aspect = vk::ImageAspectFlags::empty();
        if depth.is_some() {
            aspect |= vk::ImageAspectFlags::DEPTH;
        }
        if stencil.is_some() {
            aspect |= vk::ImageAspectFlags::STENCIL;
        }
        let aspect = aspect & i.aspect;
        if aspect.is_empty() {
            return;
        }
        let r = [vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: mip, level_count: 1, base_array_layer: layer, layer_count: layers }];
        let v = vk::ClearDepthStencilValue { depth: depth.unwrap_or(0.0), stencil: stencil.unwrap_or(0) as u32 };
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_clear_depth_stencil_image(self.cmd, i.raw, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &v, &r) };
    }

    pub fn fill_buffer(&mut self, b: &Buffer, offset: u64, size: u64, word: u32) {
        // SAFETY: recording.
        unsafe { self.gpu.dev.cmd_fill_buffer(self.cmd, b.raw, offset, size & !3, word) };
    }

    /// Whether names go anywhere.
    pub fn labels(&self) -> bool {
        self.gpu.debug_dev.is_some()
    }
    /// Names what follows until `label_end`, for frame debuggers.
    pub fn label(&mut self, name: &str) {
        if let Some(d) = &self.gpu.debug_dev {
            let n = std::ffi::CString::new(name).unwrap_or_default();
            // SAFETY: recording.
            unsafe { d.cmd_begin_debug_utils_label(self.cmd, &vk::DebugUtilsLabelEXT::default().label_name(&n)) };
        }
    }
    pub fn label_end(&mut self) {
        if let Some(d) = &self.gpu.debug_dev {
            // SAFETY: recording.
            unsafe { d.cmd_end_debug_utils_label(self.cmd) };
        }
    }
}

fn rect(r: Rect) -> vk::Rect2D {
    vk::Rect2D { offset: vk::Offset2D { x: r.x.max(0), y: r.y.max(0) }, extent: vk::Extent2D { width: r.width, height: r.height } }
}
