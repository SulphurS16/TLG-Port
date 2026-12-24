//! Compute work beside the drawing, on a queue of its own where the device has one. Elsewhere it goes to the one queue there is, in
//! its turn.

use super::commands::{Recorder, Submission};
use super::{Gpu, err};
use ash::vk;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::*};

/// Marks the number of a submission to that queue: it counts by itself.
pub const BESIDE: u64 = 1 << 63;

pub(crate) struct Side {
    pub queue: Mutex<vk::Queue>,
    pub family: u32,
    /// As for the first queue: its value is the last submission that is over.
    pub timeline: vk::Semaphore,
    submitted: AtomicU64,
    pub finished: AtomicU64,
    /// The last submission no drawing has waited for yet.
    pending: AtomicU64,
    pub free: Mutex<Vec<(u64, Recorder)>>,
    pub ready: Mutex<Vec<Recorder>>,
}

impl Side {
    pub fn new(dev: &ash::Device, family: u32) -> Result<Side, String> {
        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        // SAFETY: a queue and a semaphore of this device.
        let (queue, timeline) = unsafe { (dev.get_device_queue(family, 0), err("timeline", dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None))?) };
        Ok(Side { queue: Mutex::new(queue), family, timeline, submitted: AtomicU64::new(0), finished: AtomicU64::new(0), pending: AtomicU64::new(0), free: Mutex::new(Vec::new()), ready: Mutex::new(Vec::new()) })
    }
    pub fn sent(&self) -> u64 {
        self.submitted.load(Acquire)
    }
    pub fn over(&self, dev: &ash::Device) -> u64 {
        // SAFETY: plain query.
        let v = unsafe { dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        self.finished.fetch_max(v, AcqRel).max(v)
    }
}

/// Stages and accesses a queue that doesn't draw knows.
pub(crate) fn fit(s: vk::PipelineStageFlags2, a: vk::AccessFlags2) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let s = s & (S::COMPUTE_SHADER | S::ALL_TRANSFER | S::DRAW_INDIRECT | S::HOST | S::ALL_COMMANDS);
    let a = a & (A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::UNIFORM_READ | A::INDIRECT_COMMAND_READ | A::TRANSFER_READ | A::TRANSFER_WRITE | A::HOST_READ | A::MEMORY_READ | A::MEMORY_WRITE);
    (s, if s.is_empty() { A::NONE } else { a })
}

impl Gpu {
    /// Whether submission `n` (of either queue) is over.
    pub fn over(&self, n: u64) -> bool {
        match &self.side {
            Some(s) if n & BESIDE != 0 => s.over(&self.dev) >= n & !BESIDE,
            _ => self.finished() >= n & !BESIDE,
        }
    }

    /// Submits recordings of `commands_beside` in order as one, after submission `after` of the first queue (0: after none).
    /// Whatever is drawn from now on comes after them. Returns the submission's number.
    pub fn submit_beside(&self, l: Vec<Submission>, after: u64) -> Result<u64, String> {
        let Some(s) = &self.side else { return self.submit(l, &[], None) };
        let infos: Vec<_> = l.iter().map(|x| vk::CommandBufferSubmitInfo::default().command_buffer(x.raw())).collect();
        let waits: Vec<_> = (after != 0 && self.finished.load(Acquire) < after).then(|| vk::SemaphoreSubmitInfo::default().semaphore(self.timeline).value(after).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)).into_iter().collect();
        let q = s.queue.lock();
        let n = s.submitted.load(Acquire) + 1;
        let signals = [vk::SemaphoreSubmitInfo::default().semaphore(s.timeline).value(n).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let info = [vk::SubmitInfo2::default().command_buffer_infos(&infos).wait_semaphore_infos(&waits).signal_semaphore_infos(&signals)];
        // SAFETY: the queue is held; the recordings are finished and submitted once.
        let r = unsafe { self.dev.queue_submit2(*q, &info, vk::Fence::null()) };
        if r == Err(vk::Result::ERROR_DEVICE_LOST) {
            self.lost();
        }
        err("submit beside", r)?;
        s.submitted.store(n, Release);
        s.pending.store(n, Release);
        drop(q);
        l.iter().for_each(|x| x.submitted(n));
        Ok(n | BESIDE)
    }

    /// What the next submission of drawing has to wait for.
    pub(crate) fn pending_beside(&self) -> Option<vk::SemaphoreSubmitInfo<'static>> {
        let s = self.side.as_ref()?;
        let n = s.pending.swap(0, AcqRel);
        (n != 0 && s.finished.load(Acquire) < n).then(|| vk::SemaphoreSubmitInfo::default().semaphore(s.timeline).value(n).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS))
    }

    /// The families of queues that use buffers, if there is more than one.
    pub(crate) fn families(&self) -> Option<[u32; 2]> {
        self.side.as_ref().map(|s| [self.family, s.family])
    }
}
