//! AMD FidelityFX Super Resolution through the FidelityFX API (FSR SDK
//! 2.4.0: AMD's signed `amd_fidelityfx_loader_vk.dll`, which picks
//! `amd_fidelityfx_upscaler_vk.dll` beside it; the API's structures as its
//! MIT-licensed headers declare them). Native AA: render size = output size;
//! upscaling: the finished picture (LDR, exposed) from the render size up.

use ash::vk;
use std::ffi::c_void;
use std::sync::OnceLock;

use crate::{Backend, Frame, Img, Key};
use crate::device as ctx;

type Context = *mut c_void;
type CreateFn = unsafe extern "C" fn(*mut Context, *mut Header, *const c_void) -> u32;
type DestroyFn = unsafe extern "C" fn(*mut Context, *const c_void) -> u32;
type DispatchFn = unsafe extern "C" fn(*mut Context, *const Header) -> u32;
type MessageFn = unsafe extern "C" fn(u32, *const u16);

struct Api {
    create: CreateFn,
    destroy: DestroyFn,
    dispatch: DispatchFn,
}

// (Function pointers into a library loaded for the session.)
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

/// Held while the library is at work: its loader knows all contexts, and one is made on a thread of its own here while another one works.
static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn alone() -> std::sync::MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(|e| e.into_inner())
}

fn api() -> Result<&'static Api, String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| unsafe {
        // (The upscaler first, by its path: the loader's load by name then
        // finds it loaded.)
        crate::load_library("amd_fidelityfx_upscaler_vk.dll")?;
        let lib = crate::load_library("amd_fidelityfx_loader_vk.dll")?;
        Ok(Api {
            create: std::mem::transmute::<*const c_void, CreateFn>(crate::symbol(lib, "ffxCreateContext")?),
            destroy: std::mem::transmute::<*const c_void, DestroyFn>(crate::symbol(lib, "ffxDestroyContext")?),
            dispatch: std::mem::transmute::<*const c_void, DispatchFn>(crate::symbol(lib, "ffxDispatch")?),
        })
    })
    .as_ref()
    .map_err(|e| e.clone())
}

#[repr(C)]
struct Header {
    ty: u64,
    next: *mut Header,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Dim {
    w: u32,
    h: u32,
}

#[repr(C)]
struct CreateUpscale {
    header: Header,
    flags: u32,
    max_render: Dim,
    max_upscale: Dim,
    message: Option<MessageFn>,
}

#[repr(C)]
struct VkDeviceContext {
    device: vk::Device,
    pdev: vk::PhysicalDevice,
    get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
}

#[repr(C)]
struct CreateBackendVk {
    header: Header,
    device: VkDeviceContext,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ResourceDesc {
    ty: u32,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    mips: u32,
    flags: u32,
    usage: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Resource {
    resource: *mut c_void,
    desc: ResourceDesc,
    state: u32,
}

#[repr(C)]
struct DispatchUpscale {
    header: Header,
    command_list: *mut c_void,
    color: Resource,
    depth: Resource,
    motion_vectors: Resource,
    exposure: Resource,
    reactive: Resource,
    transparency: Resource,
    output: Resource,
    jitter: [f32; 2],
    mv_scale: [f32; 2],
    render_size: Dim,
    upscale_size: Dim,
    enable_sharpening: bool,
    sharpness: f32,
    frame_time_delta: f32,
    pre_exposure: f32,
    reset: bool,
    camera_near: f32,
    camera_far: f32,
    camera_fov_vertical: f32,
    view_space_to_meters: f32,
    flags: u32,
}

const TYPE_CREATE_UPSCALE: u64 = 0x0001_0000;
const TYPE_DISPATCH_UPSCALE: u64 = 0x0001_0001;
const TYPE_BACKEND_VK: u64 = 0x0100_0003;

const ENABLE_HIGH_DYNAMIC_RANGE: u32 = 1 << 0;
const ENABLE_DEPTH_INVERTED: u32 = 1 << 3;
const ENABLE_DEPTH_INFINITE: u32 = 1 << 4;
const ENABLE_AUTO_EXPOSURE: u32 = 1 << 5;
/// The finished picture's colours follow a curve, not the light; which one is said with each picture.
const ENABLE_NON_LINEAR: u32 = 1 << 8;
const NON_LINEAR_SRGB: u32 = 1 << 1;
const NON_LINEAR_PQ: u32 = 1 << 2;

const RESOURCE_TYPE_TEXTURE2D: u32 = 2;
const USAGE_READ_ONLY: u32 = 0;
const USAGE_UAV: u32 = 1 << 1;
/// FFX_API_RESOURCE_STATE_UNORDERED_ACCESS: VK_IMAGE_LAYOUT_GENERAL, where
/// the port keeps its images (the library transitions as it needs and back).
const STATE_UNORDERED_ACCESS: u32 = 1 << 1;

fn surface_format(f: vk::Format) -> u32 {
    match f {
        vk::Format::R16G16B16A16_SFLOAT => 4,
        vk::Format::R16G16_SFLOAT => 18,
        vk::Format::R32_SFLOAT => 28,
        vk::Format::R32G32_SFLOAT => 6,
        vk::Format::R8G8B8A8_UNORM => 10,
        // (What it is told of particles. Without its number the library made a view of no format at all, and nothing was told: 2026-12-28.)
        vk::Format::R8_UNORM => 25,
        // (The finished picture's possible formats, upscaling.)
        vk::Format::R32G32B32A32_SFLOAT => 3,
        vk::Format::R8G8B8A8_SRGB => 12,
        vk::Format::B8G8R8A8_UNORM => 14,
        vk::Format::B8G8R8A8_SRGB => 15,
        vk::Format::B10G11R11_UFLOAT_PACK32 => 16,
        vk::Format::A2B10G10R10_UNORM_PACK32 => 17,
        _ => 0,
    }
}

fn resource(i: &Img, usage: u32) -> Resource {
    Resource {
        resource: ash::vk::Handle::as_raw(i.image) as *mut c_void,
        desc: ResourceDesc { ty: RESOURCE_TYPE_TEXTURE2D, format: surface_format(i.format), width: i.width, height: i.height, depth: 1, mips: 1, flags: 0, usage },
        state: STATE_UNORDERED_ACCESS,
    }
}

const NO_RESOURCE: Resource = Resource { resource: std::ptr::null_mut(), desc: ResourceDesc { ty: 0, format: 0, width: 0, height: 0, depth: 0, mips: 0, flags: 0, usage: 0 }, state: 0 };

/// The library frees its views of a picture's images three pictures later, by count, not when the card is through with them (`FFX_MAX_QUEUED_FRAMES`, four, in its `ffx_vk.cpp`). With pictures between frames there
/// are up to twelve under way. So it gets a function of ours for that, which keeps them until nothing uses them any more.
static DESTROY_VIEW: OnceLock<vk::PFN_vkDestroyImageView> = OnceLock::new();
struct View(vk::Device, vk::ImageView);
impl Drop for View {
    fn drop(&mut self) {
        if let Some(f) = DESTROY_VIEW.get() {
            // SAFETY: a view of the library's own, which it has let go; the card is through with it.
            unsafe { f(self.0, self.1, std::ptr::null()) };
        }
    }
}
unsafe extern "system" fn destroy_view(d: vk::Device, v: vk::ImageView, _: *const vk::AllocationCallbacks<'_>) {
    if v == vk::ImageView::null() {
        return;
    }
    match crate::gpu() {
        Some(g) => g.let_go(View(d, v)),
        None => drop(View(d, v)),
    }
}
unsafe extern "system" fn function(d: vk::Device, name: *const std::ffi::c_char) -> vk::PFN_vkVoidFunction {
    // SAFETY: the loader's own function with the library's arguments; what it finds has the type of the function it stands for.
    unsafe {
        let f = (ctx().instance.fp_v1_0().get_device_proc_addr)(d, name)?;
        if std::ffi::CStr::from_ptr(name) != c"vkDestroyImageView" {
            return Some(f);
        }
        let _ = DESTROY_VIEW.set(std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkDestroyImageView>(f));
        Some(std::mem::transmute::<vk::PFN_vkDestroyImageView, unsafe extern "system" fn()>(destroy_view))
    }
}

unsafe extern "C" fn message(ty: u32, text: *const u16) {
    if text.is_null() {
        return;
    }
    let mut n = 0;
    while unsafe { *text.add(n) } != 0 && n < 4096 {
        n += 1;
    }
    let s = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(text, n) });
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
        crate::say!("upscaler: FSR {}: {}", if ty == 0 { "error" } else { "warning" }, s.trim());
    }
}

/// The features its programs use where a device has them. (It asks what the device could do, not what was turned on.)
pub(crate) fn features() -> Vec<(vk::StructureType, *const c_void)> {
    struct All {
        f10: vk::PhysicalDeviceFeatures2<'static>,
        f11: vk::PhysicalDeviceVulkan11Features<'static>,
        f12: vk::PhysicalDeviceVulkan12Features<'static>,
        f13: vk::PhysicalDeviceVulkan13Features<'static>,
    }
    // (Kept: looked at while the device is being opened, once.)
    let a: &'static All = Box::leak(Box::new(All {
        f10: vk::PhysicalDeviceFeatures2::default().features(vk::PhysicalDeviceFeatures::default().shader_int16(true)),
        f11: vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true).uniform_and_storage_buffer16_bit_access(true),
        f12: vk::PhysicalDeviceVulkan12Features::default().shader_float16(true).shader_storage_buffer_array_non_uniform_indexing(true),
        f13: vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(true).compute_full_subgroups(true),
    }));
    vec![(a.f10.s_type, &raw const a.f10 as *const c_void), (a.f11.s_type, &raw const a.f11 as *const c_void), (a.f12.s_type, &raw const a.f12 as *const c_void), (a.f13.s_type, &raw const a.f13 as *const c_void)]
}

pub struct Fsr {
    ctx: Context,
    /// What each picture is said to be.
    flags: u32,
}

// (The context is used by one thread at a time: `upscale::STATE`'s lock.)
unsafe impl Send for Fsr {}

impl Fsr {
    pub fn new(k: Key) -> Result<Fsr, String> {
        let a = api()?;
        let c = ctx();
        let mut backend = CreateBackendVk {
            header: Header { ty: TYPE_BACKEND_VK, next: std::ptr::null_mut() },
            device: VkDeviceContext { device: c.device.handle(), pdev: c.pdev, get_device_proc_addr: function },
        };
        let mut desc = CreateUpscale {
            header: Header { ty: TYPE_CREATE_UPSCALE, next: &mut backend.header },
            // (Native AA: the scene before exposure, HDR, the library's own
            // exposure; upscaling: the finished picture, LDR, exposed.
            // Reversed depth with an infinite far plane either way.)
            flags: if k.ldr { ENABLE_NON_LINEAR | ENABLE_DEPTH_INVERTED | ENABLE_DEPTH_INFINITE } else { ENABLE_HIGH_DYNAMIC_RANGE | ENABLE_DEPTH_INVERTED | ENABLE_DEPTH_INFINITE | ENABLE_AUTO_EXPOSURE },
            max_render: Dim { w: k.render.0, h: k.render.1 },
            max_upscale: Dim { w: k.output.0, h: k.output.1 },
            message: Some(message),
        };
        let mut ctx: Context = std::ptr::null_mut();
        let r = unsafe {
            let _alone = alone();
            (a.create)(&mut ctx, &mut desc.header, std::ptr::null())
        };
        if r != 0 || ctx.is_null() {
            return Err(format!("ffxCreateContext returned {r}"));
        }
        Ok(Fsr { ctx, flags: if !k.ldr { 0 } else if k.pq { NON_LINEAR_PQ } else { NON_LINEAR_SRGB } })
    }
}

impl Backend for Fsr {
    fn evaluate(&mut self, cb: vk::CommandBuffer, f: &Frame) -> Result<(), String> {
        let a = api()?;
        let d = DispatchUpscale {
            header: Header { ty: TYPE_DISPATCH_UPSCALE, next: std::ptr::null_mut() },
            command_list: ash::vk::Handle::as_raw(cb) as *mut c_void,
            color: resource(f.color, USAGE_READ_ONLY),
            depth: resource(f.depth, USAGE_READ_ONLY),
            motion_vectors: resource(f.mv, USAGE_READ_ONLY),
            exposure: NO_RESOURCE,
            reactive: f.mask.map_or(NO_RESOURCE, |m| resource(m, USAGE_READ_ONLY)),
            transparency: NO_RESOURCE,
            output: resource(f.output, USAGE_UAV),
            jitter: [f.jitter.0, f.jitter.1],
            mv_scale: [f.mv_scale.0, f.mv_scale.1],
            render_size: Dim { w: f.size.0, h: f.size.1 },
            upscale_size: Dim { w: f.out_size.0, h: f.out_size.1 },
            enable_sharpening: false,
            sharpness: 0.0,
            frame_time_delta: f.dt_ms,
            pre_exposure: 1.0,
            reset: f.reset,
            // (An infinite far plane, `ENABLE_DEPTH_INFINITE`.)
            camera_near: f.near,
            camera_far: f32::MAX,
            camera_fov_vertical: f.fov_y,
            view_space_to_meters: 1.0,
            flags: self.flags,
        };
        let r = unsafe {
            let _alone = alone();
            (a.dispatch)(&mut self.ctx, &d.header)
        };
        if r != 0 {
            return Err(format!("ffxDispatch returned {r}"));
        }
        Ok(())
    }
}

impl Drop for Fsr {
    fn drop(&mut self) {
        if let Ok(a) = api() {
            let _alone = alone();
            unsafe { (a.destroy)(&mut self.ctx, std::ptr::null()) };
        }
    }
}
