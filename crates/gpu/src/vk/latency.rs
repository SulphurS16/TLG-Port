//! What frames begun just in time need of the device: presents with numbers, and waiting until one is shown (`VK_KHR_present_id`,
//! `VK_KHR_present_wait`); NVIDIA's Reflex, where the driver itself says when to begin a frame (`VK_NV_low_latency2`); the device's
//! clock read together with the processor's (`VK_KHR_calibrated_timestamps`). Each is an extra of `Caps`; where a device lacks one
//! there is nothing in its place, and the caller does without.
//!
//! A swapchain takes one driver call at a time: presenting, taking an image, Reflex's calls and the waits for a present all go
//! through `Gpu::swap_calls`, held for the call only (NVIDIA's driver races otherwise: another port, 2026-12-15).
//! (From another port, `crates/gpu/src/vk/latency.rs`.)

use super::{Gpu, err};
use crate::gpu_log;
use ash::vk;
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

/// The steps of a frame that NVIDIA's driver is told of, by the frame's present number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// The game begins the frame (after its sleep).
    Begin,
    /// It reads the controls.
    Input,
    /// It has handed the frame over.
    Ended,
    /// The frame's recordings begin to be submitted, and are.
    SubmitBegin,
    SubmitEnd,
    /// It is presented.
    PresentBegin,
    PresentEnd,
}

/// A frame's way through, by the driver's clock in microseconds (Reflex): each step's beginning and end.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    pub id: u64,
    pub input: u64,
    pub simulation: (u64, u64),
    pub submit: (u64, u64),
    pub present: (u64, u64),
    pub driver: (u64, u64),
    pub queue: (u64, u64),
    pub device: (u64, u64),
}

/// What Reflex is told to do: on, the clock kept up, the shortest time between frames (µs, 0 for none).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sleep {
    pub on: bool,
    pub boost: bool,
    pub interval_us: u32,
}

/// A window's swapchain for other threads than the one that presents: waiting until a present is shown, Reflex.
#[derive(Clone)]
pub struct Latency {
    gpu: &'static Gpu,
    pub(crate) shared: Arc<Shared>,
}

pub(crate) struct Shared {
    /// The swapchain's handle now (0: none), written under `Gpu::swap_calls`.
    pub(crate) raw: AtomicU64,
    /// What Reflex was last told, set again for each new swapchain.
    pub(crate) sleep: Mutex<Sleep>,
    /// Reflex's own counter, which it moves on when a frame is to begin.
    counter: Mutex<Option<(vk::Semaphore, u64)>>,
}

impl Shared {
    pub(crate) fn new() -> Arc<Shared> {
        Arc::new(Shared { raw: AtomicU64::new(0), sleep: Mutex::new(Sleep::default()), counter: Mutex::new(None) })
    }
}

impl Latency {
    pub(crate) fn new(gpu: &'static Gpu, shared: Arc<Shared>) -> Latency {
        Latency { gpu, shared }
    }

    /// The swapchain, under the lock of its calls; None: there is none now.
    fn with<T>(&self, f: impl FnOnce(vk::SwapchainKHR) -> T) -> Option<T> {
        use vk::Handle;
        let _l = self.gpu.swap_calls.lock();
        match self.shared.raw.load(Acquire) {
            0 => None,
            r => Some(f(vk::SwapchainKHR::from_raw(r))),
        }
    }

    /// Waits until the present with this number has been shown, or so long. False: it hasn't been (or can't be known).
    pub fn wait_shown(&self, id: u64, within: Duration) -> bool {
        let Some(w) = self.gpu.waits.as_ref() else { return false };
        let until = Instant::now() + within;
        loop {
            // (Asked without waiting, so that the lock is held only for the call: presents go on meanwhile.)
            // SAFETY: a present number given to `Swapchain::present`; the swapchain is held by the lock.
            match self.with(|s| unsafe { w.wait_for_present(s, id, 0) }) {
                Some(Ok(())) => return true,
                Some(Err(vk::Result::TIMEOUT | vk::Result::NOT_READY)) => {}
                _ => return false,
            }
            if Instant::now() >= until {
                return false;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
    }

    /// Tells Reflex what to do, now and for every swapchain made from now on.
    pub fn set_sleep(&self, s: Sleep) {
        *self.shared.sleep.lock() = s;
        self.apply();
    }
    pub(crate) fn apply(&self) {
        let s = *self.shared.sleep.lock();
        let Some(l) = self.gpu.latency.as_ref() else { return };
        let info = vk::LatencySleepModeInfoNV::default().low_latency_mode(s.on).low_latency_boost(s.boost).minimum_interval_us(s.interval_us);
        // SAFETY: a swapchain made for Reflex (`Caps::reflex`).
        if let Some(Err(e)) = self.with(|c| unsafe { l.set_latency_sleep_mode(c, Some(&info)) }) {
            gpu_log!(1, "Reflex's mode isn't taken: {e}");
        }
    }

    /// Reflex's sleep: waits until the driver says that the next frame is to begin, at most so long. False: it didn't say.
    pub fn sleep(&self, within: Duration) -> bool {
        let Some(l) = self.gpu.latency.as_ref() else { return false };
        let (semaphore, value) = {
            let mut c = self.shared.counter.lock();
            if c.is_none() {
                let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
                // SAFETY: a new semaphore of our own.
                match err("Reflex's counter", unsafe { self.gpu.dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None) }) {
                    Ok(s) => *c = Some((s, 0)),
                    Err(e) => {
                        gpu_log!(2, "{e}");
                        return false;
                    }
                }
            }
            let (s, v) = c.as_mut().unwrap();
            *v += 1;
            (*s, *v)
        };
        let info = vk::LatencySleepInfoNV::default().signal_semaphore(semaphore).value(value);
        // (The call itself returns at once; the waiting is for the counter, outside the lock.)
        // SAFETY: a swapchain made for Reflex; the counter is ours.
        match self.with(|c| unsafe { l.latency_sleep(c, &info) }) {
            Some(Ok(())) => {}
            _ => return false,
        }
        let (s, v) = ([semaphore], [value]);
        // SAFETY: our own semaphore.
        unsafe { self.gpu.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v), within.as_nanos() as u64) }.is_ok()
    }

    /// Tells Reflex that a frame has come to a step.
    pub fn mark(&self, id: u64, m: Mark) {
        let Some(l) = self.gpu.latency.as_ref() else { return };
        let marker = match m {
            Mark::Begin => vk::LatencyMarkerNV::SIMULATION_START,
            Mark::Input => vk::LatencyMarkerNV::INPUT_SAMPLE,
            Mark::Ended => vk::LatencyMarkerNV::SIMULATION_END,
            Mark::SubmitBegin => vk::LatencyMarkerNV::RENDERSUBMIT_START,
            Mark::SubmitEnd => vk::LatencyMarkerNV::RENDERSUBMIT_END,
            Mark::PresentBegin => vk::LatencyMarkerNV::PRESENT_START,
            Mark::PresentEnd => vk::LatencyMarkerNV::PRESENT_END,
        };
        let info = vk::SetLatencyMarkerInfoNV::default().present_id(id).marker(marker);
        // SAFETY: a swapchain made for Reflex.
        self.with(|c| unsafe { l.set_latency_marker(c, &info) });
    }

    /// The driver's account of the last frames (up to 64), the oldest first.
    pub fn timings(&self) -> Vec<Timing> {
        let Some(l) = self.gpu.latency.as_ref() else { return Vec::new() };
        let mut raw = [vk::LatencyTimingsFrameReportNV::default(); 64];
        let n = self
            .with(|c| {
                let mut info = vk::GetLatencyMarkerInfoNV { timing_count: raw.len() as u32, p_timings: raw.as_mut_ptr(), ..Default::default() };
                // SAFETY: room for as many as said.
                unsafe { l.get_latency_timings(c, &mut info) };
                info.timing_count as usize
            })
            .unwrap_or(0);
        raw[..n.min(raw.len())]
            .iter()
            .map(|t| Timing {
                id: t.present_id,
                input: t.input_sample_time_us,
                simulation: (t.sim_start_time_us, t.sim_end_time_us),
                submit: (t.render_submit_start_time_us, t.render_submit_end_time_us),
                present: (t.present_start_time_us, t.present_end_time_us),
                driver: (t.driver_start_time_us, t.driver_end_time_us),
                queue: (t.os_render_queue_start_time_us, t.os_render_queue_end_time_us),
                device: (t.gpu_render_start_time_us, t.gpu_render_end_time_us),
            })
            .collect()
    }
}

/// The device's clock against the processor's, from when they were last read together.
#[derive(Clone, Copy)]
pub(crate) struct Calibration {
    ticks: u64,
    at: Instant,
}

impl Gpu {
    /// The moment at which the device's clock read `ticks` (a time a recording noted, `Commands::note_time`). None: its clock can't
    /// be read together with the processor's (`Caps::clocks`).
    pub fn when(&self, ticks: u64) -> Option<Instant> {
        let c = {
            let mut g = self.calibration.lock();
            match *g {
                Some(c) if c.at.elapsed() < Duration::from_secs(1) => c,
                _ => {
                    let c = self.calibrate()?;
                    *g = Some(c);
                    c
                }
            }
        };
        let ns = |d: u64| Duration::from_nanos((d as f64 * self.caps.timestamps_ns) as u64);
        Some(if ticks >= c.ticks { c.at + ns(ticks - c.ticks) } else { c.at.checked_sub(ns(c.ticks - ticks))? })
    }

    /// Reads the device's clock, with the moment between just before and just after.
    fn calibrate(&self) -> Option<Calibration> {
        let f = self.clocks.as_ref()?;
        let info = [vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE)];
        let mut best: Option<(Duration, Calibration)> = None;
        // (The quickest of three: a call the system interrupts is off by as much.)
        for _ in 0..3 {
            let before = Instant::now();
            // SAFETY: a domain the device listed.
            let t = match f {
                Clocks::Khr(d) => unsafe { d.get_calibrated_timestamps(&info) },
                Clocks::Ext(d) => unsafe { d.get_calibrated_timestamps(&info) },
            };
            let after = Instant::now();
            let Ok((t, _)) = t else { return None };
            let took = after - before;
            if took > Duration::from_millis(1) {
                static SLOW: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SLOW.fetch_add(1, Relaxed) < 5 {
                    gpu_log!(1, "reading the device's clock took {:.1} ms", took.as_secs_f64() * 1e3);
                }
            }
            if best.is_none_or(|b| took < b.0) {
                best = Some((took, Calibration { ticks: t[0], at: before + took / 2 }));
            }
        }
        best.map(|b| b.1)
    }
}

/// The functions that read the device's clock, under whichever name the device has them.
pub(crate) enum Clocks {
    Khr(ash::khr::calibrated_timestamps::Device),
    Ext(ash::ext::calibrated_timestamps::Device),
}
