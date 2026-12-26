//! Presenting in a window. (From another port, `crates/gpu/src/vk/swapchain.rs` of 2026-12-24.)

use super::latency::{Latency, Shared};
use super::resources::{Image, View};
use super::{Garbage, Gpu, err};
use crate::{Format, IDENTITY, ImageDesc, ImageKind, ViewDesc, ViewKind, gpu_log, usage};
use ash::vk;
use std::sync::Arc;
use std::sync::atomic::Ordering::*;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Present {
    /// Wait for the display's refresh.
    Wait,
    /// The newest frame at each refresh.
    Newest,
    /// At once.
    Immediate,
}

pub struct Surface {
    raw: vk::SurfaceKHR,
}
unsafe impl Send for Surface {}

pub struct Swapchain {
    gpu: &'static Gpu,
    surface: Surface,
    raw: vk::SwapchainKHR,
    pub images: Vec<Image>,
    /// Each to draw to.
    pub views: Vec<View>,
    /// The window takes HDR10's pictures now (ten bits, BT.2020's colours, the PQ curve).
    pub hdr: bool,
    /// The display offers such a window.
    pub wide: bool,
    ready: Vec<vk::Semaphore>,
    /// Signalled once the window gave back the image `asked` names.
    given: vk::Fence,
    asked: Option<usize>,
    pub width: u32,
    pub height: u32,
    pub mode: Present,
    /// Images wanted beyond the usual number, from the next `resize` on.
    pub more: u32,
    /// They are to be made so that they can be copied from, from the next `resize` on; whether they can.
    pub read: bool,
    pub readable: bool,
    /// The window's surface is gone: `renew` first.
    pub surface_lost: bool,
    shared: Arc<Shared>,
}

/// An image to draw on and present: its number, what to signal; the number to present it with (`Caps::ids`; 0 for none), greater than any
/// before. The window is done with it: it was asked for with a fence that is only ever looked at, so the device's queue never waits for the
/// window. (Until 2026-12-24 it did, by a semaphore: a display that takes no more pictures, asleep or locked, would have held up everything
/// behind that wait. In another port it did, and the card was given up for lost.)
pub struct Presented {
    pub index: usize,
    pub signal: vk::Semaphore,
    pub id: u64,
}

impl Gpu {
    /// The number of Vulkan's instance, for whoever makes a window's surface (a window library, on any system).
    pub fn instance(&self) -> u64 {
        use vk::Handle;
        self.instance.handle().as_raw()
    }
    /// A window's surface, by its handles.
    #[cfg(windows)]
    pub fn surface_of(&self, hinstance: isize, hwnd: isize) -> Result<Surface, String> {
        use vk::Handle;
        let i = ash::khr::win32_surface::Instance::new(&self._entry, &self.instance);
        // SAFETY: the caller's window, alive as long as the program.
        let raw = err("surface", unsafe { i.create_win32_surface(&vk::Win32SurfaceCreateInfoKHR::default().hinstance(hinstance).hwnd(hwnd), None) })?;
        self.surface(raw.as_raw())
    }
    /// A window's surface, by the number of what was made for `instance`: ours from now on.
    pub fn surface(&self, number: u64) -> Result<Surface, String> {
        use vk::Handle;
        let raw = vk::SurfaceKHR::from_raw(number);
        // SAFETY: plain query.
        if !unsafe { self.surface.get_physical_device_surface_support(self.pdev, self.family, raw) }.unwrap_or(false) {
            return Err("the device can't present in this window".into());
        }
        Ok(Surface { raw })
    }

    /// `read`: its images are to be copied from, too (`Swapchain::readable`: whether they can).
    pub fn swapchain(&'static self, surface: Surface, size: (u32, u32), mode: Present, hdr: bool, read: bool) -> Result<Swapchain, String> {
        let mut s = Swapchain { gpu: self, surface, raw: vk::SwapchainKHR::null(), images: vec![], views: vec![], hdr: false, wide: false, ready: vec![], given: vk::Fence::null(), asked: None, width: 0, height: 0, mode, more: 0, read, readable: false, surface_lost: false, shared: Shared::new() };
        s.resize(size, mode, hdr)?;
        Ok(s)
    }
}

/// What became of asking for an image.
pub enum Next {
    Free(Presented),
    /// The window has all of them still.
    Busy,
    /// The window changed: `resize` first.
    Changed,
}

impl Swapchain {
    /// Another surface of the same window, where the system took the first away (`surface_lost`): `resize` next.
    pub fn renew(&mut self, surface: Surface) {
        self.surface = surface;
        self.surface_lost = false;
        // (What was made for the old one can't be handed on.)
        self.unasked();
        self.views.clear();
        for i in self.images.drain(..) {
            std::mem::forget(i); // (the swapchain's own)
        }
        if self.raw != vk::SwapchainKHR::null() {
            let sems = self.ready.drain(..).collect();
            self.gpu.retire(Garbage::Swapchain(std::mem::replace(&mut self.raw, vk::SwapchainKHR::null()), sems));
        }
    }
    /// No image is asked for any more: the fence is free for another swapchain.
    fn unasked(&mut self) {
        let dev = &self.gpu.dev;
        // SAFETY: the swapchain's own fence. (One that isn't given back within a tenth of a second is left behind.)
        unsafe {
            if self.asked.take().is_some() && dev.wait_for_fences(&[self.given], true, 100_000_000).is_err() {
                self.given = vk::Fence::null();
            }
            if self.given == vk::Fence::null() {
                self.given = dev.create_fence(&Default::default(), None).unwrap_or_default();
            } else {
                let _ = dev.reset_fences(&[self.given]);
            }
        }
    }
    fn refused(&mut self, what: &str, e: vk::Result) -> String {
        self.surface_lost |= e == vk::Result::ERROR_SURFACE_LOST_KHR;
        format!("{what}: {e}")
    }

    /// Made again for a new size or mode; `hdr`: for HDR pictures if the display is set to them. Ok(false): nothing to present on
    /// now (minimized).
    pub fn resize(&mut self, size: (u32, u32), mode: Present, hdr: bool) -> Result<bool, String> {
        let g = self.gpu;
        // SAFETY: the old swapchain is retired by the new one and freed once unused.
        unsafe {
            let caps = err("surface capabilities", g.surface.get_physical_device_surface_capabilities(g.pdev, self.surface.raw))?;
            let e = if caps.current_extent.width != u32::MAX { caps.current_extent } else { vk::Extent2D { width: size.0, height: size.1 } };
            if e.width == 0 || e.height == 0 {
                return Ok(false);
            }
            let formats = err("surface formats", g.surface.get_physical_device_surface_formats(g.pdev, self.surface.raw))?;
            let wide = formats.iter().find(|f| f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT && matches!(f.format, vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32));
            self.wide = wide.is_some();
            let wide = wide.filter(|_| hdr);
            let plain = |f: &&vk::SurfaceFormatKHR| f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR;
            let f = wide.or(formats.iter().filter(plain).find(|f| f.format == vk::Format::B8G8R8A8_UNORM)).or(formats.iter().filter(plain).find(|f| f.format == vk::Format::R8G8B8A8_UNORM)).or(formats.first()).ok_or("the window has no format")?;
            let modes = g.surface.get_physical_device_surface_present_modes(g.pdev, self.surface.raw).unwrap_or_default();
            let want = match mode {
                Present::Wait => vk::PresentModeKHR::FIFO,
                Present::Newest => vk::PresentModeKHR::MAILBOX,
                Present::Immediate => vk::PresentModeKHR::IMMEDIATE,
            };
            let pm = if modes.contains(&want) { want } else { vk::PresentModeKHR::FIFO };
            // (One on the screen, one that waits for it, one the card draws into and one to begin with: with three, whoever hands pictures over waited for the screen in the middle of its work.)
            let n = ((caps.min_image_count + 2).max(4) + self.more).min(if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count });
            let readable = self.read && caps.supported_usage_flags.contains(vk::ImageUsageFlags::TRANSFER_SRC);
            self.readable = readable;
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface.raw)
                .min_image_count(n)
                .image_format(f.format)
                .image_color_space(f.color_space)
                .image_extent(e)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST | if readable { vk::ImageUsageFlags::TRANSFER_SRC } else { vk::ImageUsageFlags::empty() })
                .pre_transform(caps.current_transform)
                .composite_alpha(if caps.supported_composite_alpha.contains(vk::CompositeAlphaFlagsKHR::OPAQUE) { vk::CompositeAlphaFlagsKHR::OPAQUE } else { vk::CompositeAlphaFlagsKHR::INHERIT })
                .present_mode(pm)
                .clipped(false)
                .old_swapchain(self.raw);
            // (Reflex is allowed on every swapchain where the driver has it; whether it is on is set by `Latency::set_sleep`.)
            let mut latency = vk::SwapchainLatencyCreateInfoNV::default().latency_mode_enable(true);
            let info = if g.caps.reflex { info.push_next(&mut latency) } else { info };
            // (A window over the whole screen: a driver may take that for itself and change its mode, as NVIDIA's can, only where that is wanted.)
            let mut own = vk::SurfaceFullScreenExclusiveInfoEXT::default().full_screen_exclusive(if g.alone_on_screen.load(Relaxed) { vk::FullScreenExclusiveEXT::DEFAULT } else { vk::FullScreenExclusiveEXT::DISALLOWED });
            let info = if g.exclusive { info.push_next(&mut own) } else { info };
            let raw = {
                use vk::Handle;
                let _l = g.swap_calls.lock();
                let raw = err("swapchain", g.swap.create_swapchain(&info, None))?;
                self.shared.raw.store(raw.as_raw(), Release);
                raw
            };
            self.unasked();
            self.views.clear();
            for i in self.images.drain(..) {
                std::mem::forget(i); // (the swapchain's own)
            }
            if self.raw != vk::SwapchainKHR::null() {
                let sems = self.ready.drain(..).collect();
                g.retire(Garbage::Swapchain(self.raw, sems));
            }
            self.raw = raw;
            let d = ImageDesc { kind: ImageKind::D2, format: match f.format { vk::Format::R8G8B8A8_UNORM => Format::RGBA8, vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32 => Format(24), vk::Format::R16G16B16A16_SFLOAT => Format::RGBA16F, _ => Format::BGRA8 }, width: e.width, height: e.height, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::COLOR, cube: false };
            for i in err("swapchain images", g.swap.get_swapchain_images(raw))? {
                let i = Image::borrowed(g, i, d, f.format);
                self.views.push(g.view(&i, &ViewDesc { kind: ViewKind::D2, format: d.format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: IDENTITY, usage: usage::COLOR })?);
                self.images.push(i);
                self.ready.push(err("semaphore", g.dev.create_semaphore(&Default::default(), None))?);
            }
            (self.width, self.height, self.mode, self.hdr) = (e.width, e.height, mode, wide.is_some());
            gpu_log!(0, "swapchain {}x{} {:?} {:?}, {} images, {pm:?}", e.width, e.height, f.format, f.color_space, self.images.len());
            if g.caps.reflex {
                self.latency().apply();
            }
            Ok(true)
        }
    }

    /// The next image to draw on, waiting so long for one to be free.
    pub fn acquire(&mut self, patience: Duration) -> Result<Next, String> {
        // (Asked again and again rather than waited for inside the driver: the lock of the swapchain's calls is held only for each
        // question, so that other threads' calls on it don't wait for a refresh of the display.)
        let until = Instant::now() + patience;
        loop {
            match self.try_acquire()? {
                Next::Busy if Instant::now() < until => std::thread::sleep(Duration::from_micros(100)),
                n => return Ok(n),
            }
        }
    }
    fn try_acquire(&mut self) -> Result<Next, String> {
        if self.images.is_empty() || !self.ask()? {
            return Ok(Next::Changed);
        }
        let Some(i) = self.asked else { return Ok(Next::Busy) };
        // SAFETY: the swapchain's own fence, waited for by nobody.
        unsafe {
            match self.gpu.dev.get_fence_status(self.given) {
                Ok(true) => err("fence", self.gpu.dev.reset_fences(&[self.given]))?,
                Ok(false) => return Ok(Next::Busy),
                Err(e) => return Err(self.refused("next image", e)),
            }
        }
        self.asked = None;
        Ok(Next::Free(Presented { index: i, signal: self.ready[i], id: 0 }))
    }
    /// Asks for the next image, if none is asked for. False: the window changed.
    fn ask(&mut self) -> Result<bool, String> {
        if self.asked.is_some() || self.images.is_empty() {
            return Ok(true);
        }
        let got = {
            let _l = self.gpu.swap_calls.lock();
            // SAFETY: no image is asked for, so the fence is free. The swapchain is held by the lock.
            unsafe { self.gpu.swap.acquire_next_image(self.raw, 0, vk::Semaphore::null(), self.given) }
        };
        match got {
            Ok((i, _)) => self.asked = Some(i as usize),
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => {}
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) => return Ok(false),
            Err(e) => return Err(self.refused("next image", e)),
        }
        Ok(true)
    }

    /// The swapchain for other threads: waiting until a present is shown, Reflex.
    pub fn latency(&self) -> Latency {
        Latency::new(self.gpu, self.shared.clone())
    }

    /// Presents an image. False: the window changed.
    pub fn present(&mut self, p: Presented) -> Result<bool, String> {
        let (w, s, i, ids) = ([p.signal], [self.raw], [p.index as u32], [p.id]);
        let info = vk::PresentInfoKHR::default().wait_semaphores(&w).swapchains(&s).image_indices(&i);
        let mut numbered = vk::PresentIdKHR::default().present_ids(&ids);
        let info = if self.gpu.caps.ids && p.id != 0 { info.push_next(&mut numbered) } else { info };
        let r = {
            let _l = self.gpu.swap_calls.lock();
            // SAFETY: the queue is held, and the swapchain by the lock.
            self.gpu.with_queue(|q| unsafe { self.gpu.swap.queue_present(q, &info) })
        };
        match r {
            // (The next one as soon as the window has this: asked for now, it is there when a frame wants it.)
            Ok(false) => self.ask(),
            // Shown, but not as well as it could be. Some drivers say so for good: only another size counts.
            Ok(true) => {
                // SAFETY: plain query.
                let now = unsafe { self.gpu.surface.get_physical_device_surface_capabilities(self.gpu.pdev, self.surface.raw) };
                Ok(!now.is_ok_and(|c| c.current_extent.width != u32::MAX && (c.current_extent.width, c.current_extent.height) != (self.width, self.height)) && self.ask()?)
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) => Ok(false),
            Err(e) => Err(self.refused("present", e)),
        }
    }
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        self.views.clear();
        for i in self.images.drain(..) {
            std::mem::forget(i);
        }
    }
}
