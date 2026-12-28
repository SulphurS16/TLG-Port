//! Intel XeSS Super Resolution at the render size (XeSS Native AA: quality
//! setting AA) or upscaling (the preset whose input range holds the render
//! size: `xessGetOptimalInputResolution`) through Intel's `libxess.dll`
//! (XeSS SDK 3.0.2's Vulkan API, its
//! structures as its headers declare them). It asks for its own instance and
//! device extensions and features (`extensions`, `device_features`), and
//! takes its inputs in SHADER_READ_ONLY_OPTIMAL (transitioned around its
//! call: the port keeps images in GENERAL).

use ash::vk;
use std::ffi::{c_char, c_void, CString};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::{Backend, Frame, Img, Key};
use crate::device as ctx;

const QUALITY_AA: u32 = 106;
/// The presets from 3x (ultra performance, 100) to 1.3x (ultra quality
/// plus, 105).
const QUALITY_PRESETS: std::ops::RangeInclusive<u32> = 100..=105;
const FLAG_INVERTED_DEPTH: u32 = 1 << 1;
const FLAG_RESPONSIVE_PIXEL_MASK: u32 = 1 << 3;
const FLAG_LDR_INPUT_COLOR: u32 = 1 << 6;
const FLAG_ENABLE_AUTOEXPOSURE: u32 = 1 << 8;

type Context = *mut c_void;

/// Held while the library is at work on a context. It isn't made for several threads at once (its developer guide, "Thread safety"), and contexts are made on a thread of their
/// own here: two quick changes could start it twice at once. (As in another port.)
static ALONE: Mutex<()> = Mutex::new(());
fn alone() -> MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(|e| e.into_inner())
}

struct Api {
    instance_extensions: unsafe extern "C" fn(*mut u32, *mut *const *const c_char, *mut u32) -> i32,
    device_extensions: unsafe extern "C" fn(vk::Instance, vk::PhysicalDevice, *mut u32, *mut *const *const c_char) -> i32,
    device_features: unsafe extern "C" fn(vk::Instance, vk::PhysicalDevice, *mut *mut c_void) -> i32,
    create: unsafe extern "C" fn(vk::Instance, vk::PhysicalDevice, vk::Device, *mut Context) -> i32,
    init: unsafe extern "C" fn(Context, *const InitParams) -> i32,
    execute: unsafe extern "C" fn(Context, vk::CommandBuffer, *const ExecParams) -> i32,
    set_velocity_scale: unsafe extern "C" fn(Context, f32, f32) -> i32,
    optimal_input: unsafe extern "C" fn(Context, *const [u32; 2], u32, *mut [u32; 2], *mut [u32; 2], *mut [u32; 2]) -> i32,
    destroy: unsafe extern "C" fn(Context) -> i32,
}

// (Function pointers into a library loaded for the session.)
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

fn api() -> Result<&'static Api, String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| unsafe {
        let lib = crate::load_library("libxess.dll")?;
        // (Before it takes any function of Vulkan's: it uses the renderer's queue.)
        #[cfg(windows)]
        crate::queues::guard(lib).map_err(|e| format!("Intel XeSS can't run beside the renderer: {e}"))?;
        let s = |n: &str| crate::symbol(lib, n);
        Ok(Api {
            instance_extensions: std::mem::transmute(s("xessVKGetRequiredInstanceExtensions")?),
            device_extensions: std::mem::transmute(s("xessVKGetRequiredDeviceExtensions")?),
            device_features: std::mem::transmute(s("xessVKGetRequiredDeviceFeatures")?),
            create: std::mem::transmute(s("xessVKCreateContext")?),
            init: std::mem::transmute(s("xessVKInit")?),
            execute: std::mem::transmute(s("xessVKExecute")?),
            set_velocity_scale: std::mem::transmute(s("xessSetVelocityScale")?),
            optimal_input: std::mem::transmute(s("xessGetOptimalInputResolution")?),
            destroy: std::mem::transmute(s("xessDestroyContext")?),
        })
    })
    .as_ref()
    .map_err(|e| e.clone())
}

fn list(p: *const *const c_char, n: u32) -> Vec<CString> {
    (0..n as usize).filter_map(|i| unsafe { p.add(i).as_ref() }.filter(|s| !s.is_null()).map(|&s| unsafe { std::ffi::CStr::from_ptr(s) }.to_owned())).collect()
}

/// The instance extensions XeSS asks for (before the instance is made;
/// empty without its library).
pub fn instance_extensions() -> Vec<CString> {
    let Ok(a) = api() else { return Vec::new() };
    let (mut n, mut p, mut ver) = (0u32, std::ptr::null(), 0u32);
    if unsafe { (a.instance_extensions)(&mut n, &mut p, &mut ver) } != 0 {
        return Vec::new();
    }
    list(p, n)
}

/// The device extensions XeSS asks for on this physical device.
pub fn device_extensions(instance: vk::Instance, pdev: vk::PhysicalDevice) -> Vec<CString> {
    let Ok(a) = api() else { return Vec::new() };
    let (mut n, mut p) = (0u32, std::ptr::null());
    if unsafe { (a.device_extensions)(instance, pdev, &mut n, &mut p) } != 0 {
        return Vec::new();
    }
    list(p, n)
}

/// The device features XeSS asks for, as the structure types of the chain
/// it builds (logged; the port enables what it can of them itself).
pub fn device_features(instance: vk::Instance, pdev: vk::PhysicalDevice) -> Vec<(vk::StructureType, *const c_void)> {
    let Ok(a) = api() else { return Vec::new() };
    let mut chain: *mut c_void = std::ptr::null_mut();
    if unsafe { (a.device_features)(instance, pdev, &mut chain) } != 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut p = chain as *const vk::BaseOutStructure;
    while let Some(s) = unsafe { p.as_ref() } {
        out.push((s.s_type, p as *const c_void));
        p = s.p_next as *const vk::BaseOutStructure;
    }
    out
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ImageInfo {
    view: vk::ImageView,
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    format: vk::Format,
    width: u32,
    height: u32,
}

const NO_IMAGE: ImageInfo = ImageInfo { view: vk::ImageView::null(), image: vk::Image::null(), range: vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::empty(), base_mip_level: 0, level_count: 0, base_array_layer: 0, layer_count: 0 }, format: vk::Format::UNDEFINED, width: 0, height: 0 };

fn info(i: &Img) -> ImageInfo {
    ImageInfo { view: i.view, image: i.image, range: color_range(), format: i.format, width: i.width, height: i.height }
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}

#[repr(C)]
struct ExecParams {
    color: ImageInfo,
    velocity: ImageInfo,
    depth: ImageInfo,
    exposure_scale: ImageInfo,
    responsive_mask: ImageInfo,
    output: ImageInfo,
    jitter_x: f32,
    jitter_y: f32,
    exposure: f32,
    reset: u32,
    input_width: u32,
    input_height: u32,
    color_base: [u32; 2],
    velocity_base: [u32; 2],
    depth_base: [u32; 2],
    responsive_base: [u32; 2],
    reserved: [u32; 2],
    output_base: [u32; 2],
}

#[repr(C)]
struct InitParams {
    output: [u32; 2],
    quality: u32,
    flags: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: vk::DeviceMemory,
    buffer_heap_offset: u64,
    temp_texture_heap: vk::DeviceMemory,
    texture_heap_offset: u64,
    pipeline_cache: vk::PipelineCache,
}

/// So many of its pictures may be under way. It keeps what its programs are told (sets of descriptors) for ten and then writes over the oldest, whether the card is through with it or not (watched on 2026-12-28); a frame
/// with three pictures between has four, and up to three frames are under way.
const UNDER_WAY: usize = 8;

pub struct Xess {
    ctx: Context,
    /// The submissions its last pictures went with, and how many there were.
    sent: [u64; UNDER_WAY],
    pictures: usize,
}

// (Used by one thread at a time: `upscale::STATE`'s lock.)
unsafe impl Send for Xess {}

impl Xess {
    pub fn new(k: Key) -> Result<Xess, String> {
        let a = api()?;
        let c = ctx();
        let _alone = alone();
        let mut x: Context = std::ptr::null_mut();
        let r = unsafe { (a.create)(c.instance.handle(), c.pdev, c.device.handle(), &mut x) };
        if r != 0 || x.is_null() {
            return Err(format!("xessVKCreateContext returned {r}"));
        }
        // (Upscaling: the preset whose input range holds the render size,
        // the nearest optimum first.)
        let quality = if k.render == k.output {
            QUALITY_AA
        } else {
            let out = [k.output.0, k.output.1];
            let mut best: Option<(u32, u32)> = None;
            for q in QUALITY_PRESETS {
                let (mut opt, mut min, mut max) = ([0u32; 2], [0u32; 2], [0u32; 2]);
                if unsafe { (a.optimal_input)(x, &out, q, &mut opt, &mut min, &mut max) } != 0 {
                    continue;
                }
                if (min[0]..=max[0]).contains(&k.render.0) && (min[1]..=max[1]).contains(&k.render.1) {
                    let d = opt[0].abs_diff(k.render.0);
                    if best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((q, d));
                    }
                }
            }
            match best {
                Some((q, _)) => q,
                None => {
                    unsafe { (a.destroy)(x) };
                    return Err(format!("no XeSS preset takes {}x{} up to {}x{}", k.render.0, k.render.1, k.output.0, k.output.1));
                }
            }
        };
        let p = InitParams {
            output: [k.output.0, k.output.1],
            quality,
            // (Native AA: the scene before exposure, XeSS's own exposure;
            // upscaling: the finished picture, LDR.)
            // (Without the word about the mask it takes no notice of one: from another port.)
            flags: FLAG_INVERTED_DEPTH | if k.masked { FLAG_RESPONSIVE_PIXEL_MASK } else { 0 } | if k.ldr { FLAG_LDR_INPUT_COLOR } else { FLAG_ENABLE_AUTOEXPOSURE },
            creation_node_mask: 1,
            visible_node_mask: 1,
            temp_buffer_heap: vk::DeviceMemory::null(),
            buffer_heap_offset: 0,
            temp_texture_heap: vk::DeviceMemory::null(),
            texture_heap_offset: 0,
            pipeline_cache: vk::PipelineCache::null(),
        };
        let r = unsafe { (a.init)(x, &p) };
        if r != 0 {
            unsafe { (a.destroy)(x) };
            return Err(format!("xessVKInit returned {r}"));
        }
        Ok(Xess { ctx: x, sent: [0; UNDER_WAY], pictures: 0 })
    }
}

/// The inputs between GENERAL and SHADER_READ_ONLY_OPTIMAL.
fn transition(cb: vk::CommandBuffer, images: &[vk::Image], to_read: bool) {
    let (old, new) = if to_read { (vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL) } else { (vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL) };
    let b: Vec<vk::ImageMemoryBarrier> = images
        .iter()
        .map(|&image| {
            vk::ImageMemoryBarrier::default()
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::MEMORY_READ)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(color_range())
        })
        .collect();
    unsafe { ctx().device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &b) };
}

impl Backend for Xess {
    fn evaluate(&mut self, cb: vk::CommandBuffer, f: &Frame) -> Result<(), String> {
        let a = api()?;
        let p = ExecParams {
            color: info(f.color),
            velocity: info(f.mv),
            depth: info(f.depth),
            exposure_scale: NO_IMAGE,
            responsive_mask: f.mask.map_or(NO_IMAGE, info),
            output: info(f.output),
            jitter_x: f.jitter.0,
            jitter_y: f.jitter.1,
            exposure: 1.0,
            reset: f.reset as u32,
            input_width: f.size.0,
            input_height: f.size.1,
            color_base: [0; 2],
            velocity_base: [0; 2],
            depth_base: [0; 2],
            responsive_base: [0; 2],
            reserved: [0; 2],
            output_base: [0; 2],
        };
        if let Some(g) = crate::gpu() {
            // (That one was handed over frames ago.)
            let i = self.pictures % UNDER_WAY;
            g.wait(self.sent[i]);
            self.sent[i] = g.next_submission();
            self.pictures += 1;
        }
        let mut inputs = vec![f.color.image, f.mv.image, f.depth.image];
        inputs.extend(f.mask.map(|m| m.image));
        transition(cb, &inputs, true);
        let r = {
            let _alone = alone();
            unsafe { (a.set_velocity_scale)(self.ctx, f.mv_scale.0, f.mv_scale.1) };
            unsafe { (a.execute)(self.ctx, cb, &p) }
        };
        transition(cb, &inputs, false);
        if r != 0 {
            return Err(format!("xessVKExecute returned {r}"));
        }
        Ok(())
    }
}

impl Drop for Xess {
    fn drop(&mut self) {
        let Ok(a) = api() else { return };
        // (Never waited for here: whoever drops it makes the frames, and another one being made takes seconds.)
        let free = match ALONE.try_lock() {
            Ok(g) => Some(g),
            Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        };
        if free.is_some() {
            unsafe { (a.destroy)(self.ctx) };
            return;
        }
        let x = self.ctx as usize;
        std::thread::spawn(move || {
            let _alone = alone();
            unsafe { (a.destroy)(x as Context) };
        });
    }
}
