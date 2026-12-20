//! Presenting in a window.

use super::resources::{Image, View};
use super::{Garbage, Gpu, err};
use crate::{Format, IDENTITY, ImageDesc, ImageKind, ViewDesc, ViewKind, gpu_log, usage};
use ash::vk;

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
    acquired: Vec<vk::Semaphore>,
    turn: usize,
    pub width: u32,
    pub height: u32,
    pub mode: Present,
    /// Images wanted beyond the usual number, from the next `resize` on.
    pub more: u32,
    /// The window isn't what it was made for any more: `resize` first.
    pub stale: bool,
}

/// An image to draw on and present: its number, what to wait for, what to signal.
pub struct Presented {
    pub index: usize,
    pub wait: vk::Semaphore,
    pub signal: vk::Semaphore,
}

impl Gpu {
    #[cfg(windows)]
    /// A window's surface, by its handles.
    pub fn surface(&self, hinstance: isize, hwnd: isize) -> Result<Surface, String> {
        let i = ash::khr::win32_surface::Instance::new(&self._entry, &self.instance);
        // SAFETY: the caller's window, alive as long as the program.
        let raw = err("surface", unsafe { i.create_win32_surface(&vk::Win32SurfaceCreateInfoKHR::default().hinstance(hinstance).hwnd(hwnd), None) })?;
        // SAFETY: plain query.
        if !unsafe { self.surface.get_physical_device_surface_support(self.pdev, self.family, raw) }.unwrap_or(false) {
            return Err("the device can't present in this window".into());
        }
        Ok(Surface { raw })
    }

    pub fn swapchain(&'static self, surface: Surface, size: (u32, u32), mode: Present, hdr: bool) -> Result<Swapchain, String> {
        let mut s = Swapchain { gpu: self, surface, raw: vk::SwapchainKHR::null(), images: vec![], views: vec![], hdr: false, wide: false, ready: vec![], acquired: vec![], turn: 0, width: 0, height: 0, mode, more: 0, stale: true };
        s.resize(size, mode, hdr)?;
        Ok(s)
    }
}

impl Swapchain {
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
            let n = ((caps.min_image_count + 1).max(3) + self.more).min(if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count });
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface.raw)
                .min_image_count(n)
                .image_format(f.format)
                .image_color_space(f.color_space)
                .image_extent(e)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST)
                .pre_transform(caps.current_transform)
                .composite_alpha(if caps.supported_composite_alpha.contains(vk::CompositeAlphaFlagsKHR::OPAQUE) { vk::CompositeAlphaFlagsKHR::OPAQUE } else { vk::CompositeAlphaFlagsKHR::INHERIT })
                .present_mode(pm)
                .clipped(false)
                .old_swapchain(self.raw);
            let raw = err("swapchain", g.swap.create_swapchain(&info, None))?;
            self.views.clear();
            for i in self.images.drain(..) {
                std::mem::forget(i); // (the swapchain's own)
            }
            if self.raw != vk::SwapchainKHR::null() {
                let sems = self.ready.drain(..).chain(self.acquired.drain(..)).collect();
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
            for _ in 0..self.images.len() + 1 {
                self.acquired.push(err("semaphore", g.dev.create_semaphore(&Default::default(), None))?);
            }
            (self.width, self.height, self.mode, self.hdr, self.stale) = (e.width, e.height, mode, wide.is_some(), false);
            gpu_log!(0, "swapchain {}x{} {:?} {:?}, {} images, {pm:?}", e.width, e.height, f.format, f.color_space, self.images.len());
            Ok(true)
        }
    }

    /// The next image to draw on. None: the window changed (`stale`), or has none free.
    pub fn acquire(&mut self) -> Result<Option<Presented>, String> {
        self.acquire_within(1_000_000_000)
    }
    /// The same, waiting for a free one for so many nanoseconds.
    pub fn acquire_within(&mut self, ns: u64) -> Result<Option<Presented>, String> {
        if self.raw == vk::SwapchainKHR::null() {
            self.stale = true;
            return Ok(None);
        }
        self.turn = (self.turn + 1) % self.acquired.len();
        let wait = self.acquired[self.turn];
        // SAFETY: one more semaphore than images, used in turn: this one's last wait is over.
        match unsafe { self.gpu.swap.acquire_next_image(self.raw, ns, wait, vk::Fence::null()) } {
            Ok((i, _)) => Ok(Some(Presented { index: i as usize, wait, signal: self.ready[i as usize] })),
            Err(vk::Result::TIMEOUT | vk::Result::NOT_READY) => Ok(None),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.stale = true;
                Ok(None)
            }
            Err(e) => Err(format!("next image: {e}")),
        }
    }

    /// Presents an image. False: the window changed.
    pub fn present(&mut self, p: Presented) -> Result<bool, String> {
        let (w, s, i) = ([p.signal], [self.raw], [p.index as u32]);
        let info = vk::PresentInfoKHR::default().wait_semaphores(&w).swapchains(&s).image_indices(&i);
        // SAFETY: the queue is held.
        match self.gpu.with_queue(|q| unsafe { self.gpu.swap.queue_present(q, &info) }) {
            Ok(suboptimal) => Ok(!suboptimal),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(false),
            Err(e) => Err(format!("present: {e}")),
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
