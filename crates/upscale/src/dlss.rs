//! NVIDIA DLSS (DLAA at the render size, or upscaling) through the driver's NGX core
//! (`_nvngx.dll`, its folder in NVIDIA's registry value HKLM\SOFTWARE\NVIDIA
//! Corporation\Global\NGXCore FullPath; on other systems not yet: their driver brings
//! NGX another way, `PLAN.md` step 9) and NVIDIA's `nvngx_dlss.dll`, which
//! NGX loads from the folder of the module calling it -- the program's: it is
//! copied there from the upscalers folder when missing (`beside_program`).
//!
//! The driver's exports take NGX's own signatures, not the SDK library's (its
//! static library, which an MSVC-only toolchain would link, adapts between
//! them): by the stack arguments they read, `NVSDK_NGX_VULKAN_Init_ProjectID`
//! (project id, engine type, engine version, data path, instance, physical
//! device, device, SDK version, parameters). Parameters are an NGX object
//! whose C++ virtual methods are called by slot -- MSVC's layout: overloads
//! grouped in declaration order, each group in reverse -- checked by a round
//! trip of an int and a float before first use.

use ash::vk;
use std::ffi::{c_char, c_void, CString};
use std::sync::OnceLock;

use crate::{Backend, Frame, Img, Key};
use crate::device as ctx;

const SDK_VERSION: u32 = 0x15;
const FEATURE_SUPER_SAMPLING: u32 = 1;
/// NGX's parameter for the mask of pixels to take more from the current
/// frame (`Frame::mask`).
const BIAS_MASK: &str = "DLSS.Input.Bias.Current.Color.Mask";
const FLAG_IS_HDR: i32 = 1 << 0;
const FLAG_MV_LOW_RES: i32 = 1 << 1;
const FLAG_DEPTH_INVERTED: i32 = 1 << 3;
const FLAG_AUTO_EXPOSURE: i32 = 1 << 6;
/// The port's project id (NGX's custom-engine path: any GUID).
const PROJECT_ID: &str = "3f6b2a71-5c0e-4d8a-9b42-1e7d0c5a9f36";

fn ok(r: u32) -> bool {
    r & 0xFFF0_0000 != 0xBAD0_0000
}

#[repr(C)]
struct Param {
    vtbl: *const usize,
}

/// Slots (MSVC: each overload group reversed).
mod slot {
    pub const SET_VOID: usize = 0;
    pub const SET_I: usize = 3;
    pub const SET_UI: usize = 4;
    pub const SET_F: usize = 6;
    pub const GET_I: usize = 11;
    pub const GET_F: usize = 14;
}

impl Param {
    unsafe fn f(&self, s: usize) -> usize {
        unsafe { *self.vtbl.add(s) }
    }
    fn set_i(&mut self, n: &str, v: i32) {
        let n = CString::new(n).unwrap();
        unsafe { std::mem::transmute::<usize, unsafe extern "C" fn(*mut Param, *const c_char, i32)>(self.f(slot::SET_I))(self, n.as_ptr(), v) }
    }
    fn set_ui(&mut self, n: &str, v: u32) {
        let n = CString::new(n).unwrap();
        unsafe { std::mem::transmute::<usize, unsafe extern "C" fn(*mut Param, *const c_char, u32)>(self.f(slot::SET_UI))(self, n.as_ptr(), v) }
    }
    fn set_f(&mut self, n: &str, v: f32) {
        let n = CString::new(n).unwrap();
        unsafe { std::mem::transmute::<usize, unsafe extern "C" fn(*mut Param, *const c_char, f32)>(self.f(slot::SET_F))(self, n.as_ptr(), v) }
    }
    fn set_ptr(&mut self, n: &str, v: *mut c_void) {
        let n = CString::new(n).unwrap();
        unsafe { std::mem::transmute::<usize, unsafe extern "C" fn(*mut Param, *const c_char, *mut c_void)>(self.f(slot::SET_VOID))(self, n.as_ptr(), v) }
    }
    fn get_i(&mut self, n: &str) -> Option<i32> {
        let n = CString::new(n).unwrap();
        let mut v = [0i32; 2];
        let r = unsafe { std::mem::transmute::<usize, unsafe extern "C" fn(*mut Param, *const c_char, *mut i32) -> u32>(self.f(slot::GET_I))(self, n.as_ptr(), v.as_mut_ptr()) };
        ok(r).then_some(v[0])
    }
    fn get_f(&mut self, n: &str) -> Option<f32> {
        let n = CString::new(n).unwrap();
        let mut v = [0f32; 2];
        let r = unsafe { std::mem::transmute::<usize, unsafe extern "C" fn(*mut Param, *const c_char, *mut f32) -> u32>(self.f(slot::GET_F))(self, n.as_ptr(), v.as_mut_ptr()) };
        ok(r).then_some(v[0])
    }
}

type ParamsFn = unsafe extern "C" fn(*mut *mut Param) -> u32;

struct Ngx {
    required_extensions: unsafe extern "C" fn(*mut u32, *mut *const *const c_char, *mut u32, *mut *const *const c_char) -> u32,
    init_project: unsafe extern "C" fn(*const c_char, u32, *const c_char, *const crate::WChar, vk::Instance, vk::PhysicalDevice, vk::Device, u32, *const c_void) -> u32,
    capability_parameters: ParamsFn,
    allocate_parameters: ParamsFn,
    destroy_parameters: unsafe extern "C" fn(*mut Param) -> u32,
    create_feature: unsafe extern "C" fn(vk::CommandBuffer, u32, *mut Param, *mut *mut c_void) -> u32,
    evaluate_feature: unsafe extern "C" fn(vk::CommandBuffer, *const c_void, *const Param, *const c_void) -> u32,
    release_feature: unsafe extern "C" fn(*mut c_void) -> u32,
}

// (Function pointers into the driver's library, loaded for the session.)
unsafe impl Send for Ngx {}
unsafe impl Sync for Ngx {}

/// Whether the driver registers an NGX core (NVIDIA's; DLSS needs it).
pub fn has_ngx() -> bool {
    core_dir().is_some_and(|d| d.join("_nvngx.dll").is_file())
}
/// What tells the driver that would run it from every other one: where it has its NGX core, and how that is. Empty: there is none.
pub fn driver() -> String {
    let Some(d) = core_dir() else { return String::new() };
    let Ok(m) = std::fs::metadata(d.join("_nvngx.dll")) else { return String::new() };
    let when = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |t| t.as_secs());
    format!("{} {} {when}", d.file_name().unwrap_or_default().to_string_lossy(), m.len())
}
/// A card that can't run it whatever its driver has: GeForce cards from before the RTX. Nothing is asked for on those. (The driver has NGX for them as well.)
pub fn never(card: &str) -> bool {
    card.contains("GeForce") && !card.contains("RTX")
}

/// The NGX core's folder (NVIDIA's registry value).
#[cfg(windows)]
fn core_dir() -> Option<std::path::PathBuf> {
    use windows_sys::Win32::System::Registry::{RegGetValueW, HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ};
    let key: Vec<u16> = "SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore\0".encode_utf16().collect();
    let name: Vec<u16> = "FullPath\0".encode_utf16().collect();
    let mut buf = vec![0u16; 1024];
    let mut size = (buf.len() * 2) as u32;
    let r = unsafe { RegGetValueW(HKEY_LOCAL_MACHINE, key.as_ptr(), name.as_ptr(), RRF_RT_REG_SZ, std::ptr::null_mut(), buf.as_mut_ptr() as *mut c_void, &mut size) };
    if r != 0 {
        return None;
    }
    let n = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    Some(std::path::PathBuf::from(String::from_utf16_lossy(&buf[..n])))
}
/// The NGX core's folder: not looked for on other systems yet (their drivers bring NGX another way; `PLAN.md` step 9).
#[cfg(not(windows))]
fn core_dir() -> Option<std::path::PathBuf> {
    None
}

fn ngx() -> Result<&'static Ngx, String> {
    static NGX: OnceLock<Result<Ngx, String>> = OnceLock::new();
    NGX.get_or_init(|| unsafe {
        let dir = core_dir().ok_or("no NVIDIA NGX in this driver (an NVIDIA RTX card's driver installs it)")?;
        let lib = crate::load_path(&dir.join("_nvngx.dll"))?;
        let s = |n: &str| crate::symbol(lib, n);
        Ok(Ngx {
            required_extensions: std::mem::transmute(s("NVSDK_NGX_VULKAN_RequiredExtensions")?),
            init_project: std::mem::transmute(s("NVSDK_NGX_VULKAN_Init_ProjectID")?),
            capability_parameters: std::mem::transmute(s("NVSDK_NGX_VULKAN_GetCapabilityParameters")?),
            allocate_parameters: std::mem::transmute(s("NVSDK_NGX_VULKAN_AllocateParameters")?),
            destroy_parameters: std::mem::transmute(s("NVSDK_NGX_VULKAN_DestroyParameters")?),
            create_feature: std::mem::transmute(s("NVSDK_NGX_VULKAN_CreateFeature")?),
            evaluate_feature: std::mem::transmute(s("NVSDK_NGX_VULKAN_EvaluateFeature")?),
            release_feature: std::mem::transmute(s("NVSDK_NGX_VULKAN_ReleaseFeature")?),
        })
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// The Vulkan instance and device extensions NGX asks for (before the
/// instance is made; empty without NGX).
pub fn extensions() -> (Vec<CString>, Vec<CString>) {
    static EXT: OnceLock<(Vec<CString>, Vec<CString>)> = OnceLock::new();
    EXT.get_or_init(|| {
        let Ok(n) = ngx() else { return (Vec::new(), Vec::new()) };
        let (mut ni, mut nd) = (0u32, 0u32);
        let (mut ie, mut de): (*const *const c_char, *const *const c_char) = (std::ptr::null(), std::ptr::null());
        let r = unsafe { (n.required_extensions)(&mut ni, &mut ie, &mut nd, &mut de) };
        if !ok(r) {
            crate::complain!("upscaler: DLSS: NGX gave no extension list ({r:#x})");
            return (Vec::new(), Vec::new());
        }
        let list = |p: *const *const c_char, n: u32| -> Vec<CString> {
            (0..n as usize).filter_map(|i| unsafe { p.add(i).as_ref() }.filter(|s| !s.is_null()).map(|&s| unsafe { std::ffi::CStr::from_ptr(s) }.to_owned())).collect()
        };
        let (i, d) = (list(ie, ni), list(de, nd));
        crate::say!("upscaler: DLSS asks for instance extensions {:?}, device extensions {:?}", i, d);
        (i, d)
    })
    .clone()
}

/// NGX initialized for the port's device (once).
fn init() -> Result<&'static Ngx, String> {
    static INIT: OnceLock<Result<(), String>> = OnceLock::new();
    let n = ngx()?;
    INIT.get_or_init(|| {
        beside_program();
        let c = ctx();
        let dir = crate::ngx_dir();
        let _ = std::fs::create_dir_all(&dir);
        let w = crate::wide(dir.as_os_str());
        let id = CString::new(PROJECT_ID).unwrap();
        let ver = CString::new(env!("CARGO_PKG_VERSION")).unwrap();
        let r = unsafe { (n.init_project)(id.as_ptr(), 0, ver.as_ptr(), w.as_ptr(), c.instance.handle(), c.pdev, c.device.handle(), SDK_VERSION, std::ptr::null()) };
        if !ok(r) {
            return Err(format!("NGX init returned {r:#x}"));
        }
        // The parameter slots, by a round trip on a fresh object.
        let mut p: *mut Param = std::ptr::null_mut();
        if !ok(unsafe { (n.allocate_parameters)(&mut p) }) || p.is_null() {
            return Err("NGX gave no parameter object".into());
        }
        let pr = unsafe { &mut *p };
        pr.set_i("Width", 1234);
        pr.set_f("Sharpness", 0.625);
        let (gi, gf) = (pr.get_i("Width"), pr.get_f("Sharpness"));
        unsafe { (n.destroy_parameters)(p) };
        if gi != Some(1234) || gf != Some(0.625) {
            return Err(format!("NGX's parameter object is not laid out as expected (read back {gi:?}, {gf:?})"));
        }
        let mut cap: *mut Param = std::ptr::null_mut();
        if !ok(unsafe { (n.capability_parameters)(&mut cap) }) || cap.is_null() {
            return Err("NGX gave no capabilities".into());
        }
        let cr = unsafe { &mut *cap };
        let (avail, driver) = (cr.get_i("SuperSampling.Available"), cr.get_i("SuperSampling.NeedsUpdatedDriver"));
        unsafe { (n.destroy_parameters)(cap) };
        if driver.is_some_and(|d| d != 0) {
            return Err("DLSS needs a newer NVIDIA driver".into());
        }
        if avail != Some(1) {
            return Err(format!("DLSS is not available on this card ({avail:?}; nvngx_dlss.dll beside the program?)"));
        }
        crate::say!("upscaler: NGX ready, DLSS available");
        Ok(())
    })
    .as_ref()
    .map_err(|e| e.clone())?;
    Ok(n)
}

/// `nvngx_dlss.dll` copied beside the program from the upscalers folders
/// when it is not there (NGX loads it from there only).
fn beside_program() {
    let Some(exe_dir) = crate::exe_dir() else { return };
    let dst = exe_dir.join("nvngx_dlss.dll");
    if dst.is_file() {
        return;
    }
    if let Some(src) = crate::folders().iter().map(|d| d.join("nvngx_dlss.dll")).find(|p| p.is_file()) {
        match std::fs::copy(&src, &dst) {
            Ok(_) => crate::say!("upscaler: {} copied beside the program", src.display()),
            Err(e) => crate::complain!("upscaler: {} not copied beside the program ({e}): put it there", src.display()),
        }
    }
}

/// NVSDK_NGX_Resource_VK (an image view).
#[repr(C)]
struct Resource {
    view: vk::ImageView,
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    format: vk::Format,
    width: u32,
    height: u32,
    ty: u32,
    read_write: bool,
}

fn resource(i: &Img, rw: bool) -> Resource {
    Resource {
        view: i.view,
        image: i.image,
        range: vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 },
        format: i.format,
        width: i.width,
        height: i.height,
        ty: 0,
        read_write: rw,
    }
}

pub struct Dlss {
    params: *mut Param,
    handle: *mut c_void,
}

// (Used by one thread at a time: `upscale::STATE`'s lock.)
unsafe impl Send for Dlss {}

/// NVSDK_NGX_PerfQuality_Value for a render size's fraction of the output
/// (DLAA at the output size; NVIDIA's ratios 0.67, 0.58, 0.5, 0.33 -- its
/// Ultra Quality is no mode of DLSS 3.x: creating it answers 0xbad00010,
/// unsupported parameter, run 20261109-122218 -- so 77% takes Quality's
/// model with the larger input, inside its dynamic range).
fn perf_quality(k: Key) -> i32 {
    let r = k.render.0 as f32 / k.output.0.max(1) as f32;
    match r {
        r if r >= 0.99 => 5, // DLAA
        r if r >= 0.62 => 2, // MaxQuality
        r if r >= 0.54 => 1, // Balanced
        r if r >= 0.42 => 0, // MaxPerf
        _ => 3,              // UltraPerformance
    }
}

/// Held while NGX is at work on something of ours: it isn't made for several threads at once. (As in another port.)
static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
fn alone() -> std::sync::MutexGuard<'static, ()> {
    ALONE.lock().unwrap_or_else(|e| e.into_inner())
}

impl Dlss {
    pub fn new(k: Key) -> Result<Dlss, String> {
        let n = init()?;
        let _alone = alone();
        let mut params: *mut Param = std::ptr::null_mut();
        if !ok(unsafe { (n.allocate_parameters)(&mut params) }) || params.is_null() {
            return Err("NGX gave no parameter object".into());
        }
        let mut d = Dlss { params, handle: std::ptr::null_mut() };
        // (It wants a recording to make itself in, one of its own here: made in a frame's it held the game up. Native: the scene before exposure,
        // HDR, DLSS's own exposure; upscaling: the finished picture, LDR.)
        let p = unsafe { &mut *params };
        p.set_ui("Width", k.render.0);
        p.set_ui("Height", k.render.1);
        p.set_ui("OutWidth", k.output.0);
        p.set_ui("OutHeight", k.output.1);
        p.set_i("PerfQualityValue", perf_quality(k));
        let flags = if k.ldr { FLAG_MV_LOW_RES | FLAG_DEPTH_INVERTED } else { FLAG_IS_HDR | FLAG_MV_LOW_RES | FLAG_DEPTH_INVERTED | FLAG_AUTO_EXPOSURE };
        p.set_i("DLSS.Feature.Create.Flags", flags);
        p.set_i("DLSS.Enable.Output.Subrects", 0);
        p.set_ui("CreationNodeMask", 1);
        p.set_ui("VisibilityNodeMask", 1);
        let g = crate::gpu().ok_or("no device")?;
        let mut c = g.commands()?;
        let mut r = 0;
        c.lend(|cb| r = unsafe { (n.create_feature)(cb, FEATURE_SUPER_SAMPLING, params, &mut d.handle) });
        let made = c.finish();
        if made.broken() {
            return Err("no memory for the recording that makes it".into());
        }
        let done = g.submit(vec![made], &[], None)?;
        if !ok(r) || d.handle.is_null() {
            d.handle = std::ptr::null_mut();
            return Err(format!("DLSS feature not created ({r:#x})"));
        }
        if !g.wait(done) {
            return Err("the device didn't finish making it".into());
        }
        Ok(d)
    }
}

impl Backend for Dlss {
    fn evaluate(&mut self, cb: vk::CommandBuffer, f: &Frame) -> Result<(), String> {
        let n = init()?;
        let _alone = alone();
        let p = unsafe { &mut *self.params };
        let mut color = resource(f.color, false);
        let mut depth = resource(f.depth, false);
        let mut mv = resource(f.mv, false);
        let mut out = resource(f.output, true);
        let mut mask = f.mask.map(|m| resource(m, false));
        p.set_ptr("Color", &mut color as *mut Resource as *mut c_void);
        p.set_ptr("Output", &mut out as *mut Resource as *mut c_void);
        p.set_ptr("Depth", &mut depth as *mut Resource as *mut c_void);
        p.set_ptr("MotionVectors", &mut mv as *mut Resource as *mut c_void);
        p.set_ptr(BIAS_MASK, mask.as_mut().map_or(std::ptr::null_mut(), |m| m as *mut Resource as *mut c_void));
        p.set_f("Jitter.Offset.X", f.jitter.0);
        p.set_f("Jitter.Offset.Y", f.jitter.1);
        p.set_f("Sharpness", 0.0);
        p.set_i("Reset", f.reset as i32);
        p.set_f("MV.Scale.X", f.mv_scale.0);
        p.set_f("MV.Scale.Y", f.mv_scale.1);
        p.set_ui("DLSS.Render.Subrect.Dimensions.Width", f.size.0);
        p.set_ui("DLSS.Render.Subrect.Dimensions.Height", f.size.1);
        p.set_f("FrameTimeDeltaInMsec", f.dt_ms);
        p.set_f("DLSS.Pre.Exposure", 1.0);
        p.set_f("DLSS.Exposure.Scale", 1.0);
        let r = unsafe { (n.evaluate_feature)(cb, self.handle, self.params, std::ptr::null()) };
        // (The resources' pointers are only good for this call.)
        for k in ["Color", "Output", "Depth", "MotionVectors", BIAS_MASK] {
            p.set_ptr(k, std::ptr::null_mut());
        }
        if !ok(r) {
            return Err(format!("DLSS evaluation failed ({r:#x})"));
        }
        Ok(())
    }
}

impl Drop for Dlss {
    fn drop(&mut self) {
        if let Ok(n) = ngx() {
            let _alone = alone();
            unsafe {
                if !self.handle.is_null() {
                    (n.release_feature)(self.handle);
                }
                (n.destroy_parameters)(self.params);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_cards_that_can_are_asked_for_it() {
        assert!(["NVIDIA GeForce GTX 1080", "NVIDIA GeForce GTX 1660 SUPER", "NVIDIA GeForce MX450"].iter().all(|c| super::never(c)));
        assert!(!["NVIDIA GeForce RTX 5080", "NVIDIA GeForce RTX 2070 with Max-Q Design", "NVIDIA RTX A4500", "NVIDIA TITAN RTX", "Tesla T4", "AMD Radeon RX 9070"].iter().any(|c| super::never(c)));
    }
}
