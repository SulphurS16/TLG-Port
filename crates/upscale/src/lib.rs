//! Vendor upscalers -- NVIDIA DLSS, AMD FSR, Intel XeSS -- behind one interface: the picture at one size, where each point was
//! the frame before and its depth go in, the picture at the same or a larger size comes out. The backends (`dlss`, `fsr`, `xess`)
//! are the owner's, from another port (`crates/upscale` there, 2026-12-24; docs/PROVENANCE.md).
//!
//! The vendors' libraries are looked for in the folders given to `set_folders`: AMD's signed `amd_fidelityfx_loader_vk.dll` and
//! `amd_fidelityfx_upscaler_vk.dll`, Intel's `libxess.dll`, NVIDIA's `nvngx_dlss.dll` (with the driver's NGX). They are never in
//! Git, and none is loaded that its maker hasn't signed. Everything here is an extra: without a library, or on a device or system it
//! isn't made for, the method says why it can't and the game goes on without.

use ash::vk;
use std::ffi::{CString, c_void};
use std::sync::OnceLock;

#[macro_export]
#[doc(hidden)]
macro_rules! say {
    ($($a:tt)*) => { gpu::say(0, &format!($($a)*)) };
}
#[macro_export]
#[doc(hidden)]
macro_rules! complain {
    ($($a:tt)*) => { gpu::say(1, &format!($($a)*)) };
}

pub mod dlss;
pub mod fsr;
#[cfg(windows)]
mod queues;
#[cfg(windows)]
mod signed;
pub mod xess;

/// The program that makes an upscaler's inputs (`shaders/inputs.comp`).
pub const INPUTS: &[u8] = include_bytes!("../shaders/inputs.comp.spv");
/// What small flying things (dust, feathers, sparks, spray) change of the picture, and what an upscaler is told of that (`Frame::mask`).
pub const SHARE: &[u8] = include_bytes!("../shaders/share.comp.spv");
pub const MASK: &[u8] = include_bytes!("../shaders/mask.comp.spv");

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Method {
    Off = 0,
    Dlss = 1,
    Fsr = 2,
    Xess = 3,
}

impl Method {
    pub fn parse(s: &str) -> Option<Method> {
        Some(match s {
            "off" => Method::Off,
            "dlss" => Method::Dlss,
            "fsr" => Method::Fsr,
            "xess" => Method::Xess,
            _ => return None,
        })
    }

    pub fn vendor_name(self) -> &'static str {
        match self {
            Method::Off => "none",
            Method::Dlss => "NVIDIA DLSS",
            Method::Fsr => "AMD FSR",
            Method::Xess => "Intel XeSS",
        }
    }

    /// The method's native mode's name.
    pub fn name(self) -> &'static str {
        match self {
            Method::Off => "off",
            Method::Dlss => "DLAA",
            Method::Fsr => "FSR Native AA",
            Method::Xess => "XeSS Native AA",
        }
    }

    /// The method's name for a render size and an output size: the native
    /// mode's at the same size, else the quality mode the ratio is
    /// ("DLSS Quality": 1/1.5).
    pub fn name_for(self, render: (u32, u32), output: (u32, u32)) -> String {
        let r = render.0 as f32 / output.0.max(1) as f32;
        if r >= 0.99 || self == Method::Off {
            return self.name().to_string();
        }
        let short = match self {
            Method::Dlss => "DLSS",
            Method::Fsr => "FSR",
            Method::Xess => "XeSS",
            Method::Off => "off",
        };
        let mode = match r {
            r if r >= 0.72 => "Ultra Quality",
            r if r >= 0.62 => "Quality",
            r if r >= 0.54 => "Balanced",
            r if r >= 0.42 => "Performance",
            _ => "Ultra Performance",
        };
        format!("{short} {mode}")
    }
}

/// The device the libraries work on.
pub(crate) struct Device {
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
}
static DEVICE: OnceLock<Device> = OnceLock::new();
pub(crate) fn device() -> &'static Device {
    DEVICE.get().expect("a device for the upscalers")
}
static GPU: OnceLock<&'static gpu::Gpu> = OnceLock::new();
/// The renderer's device with its queues' locks.
pub(crate) fn gpu() -> Option<&'static gpu::Gpu> {
    GPU.get().copied()
}
/// Takes the device the port has opened.
pub fn attach(g: &'static gpu::Gpu) {
    let _ = GPU.set(g);
}

/// What the libraries that are there want of the device before it is opened, and what whoever opens it does about that.
pub struct Wishes {
    /// Around the call that makes the device; `with`: its extensions.
    pub making: fn(with: &[&std::ffi::CStr], make: &mut dyn FnMut()),
    /// It couldn't be made: whether one of them is left out from now on (`refuse`), so that another try is worth it.
    pub less: fn(why: &str) -> bool,
}
impl gpu::Extras for Wishes {
    fn instance(&self, have: &[vk::ExtensionProperties]) -> Vec<CString> {
        // SAFETY: names as the system gave them.
        let there = |e: &CString| have.iter().any(|x| unsafe { std::ffi::CStr::from_ptr(x.extension_name.as_ptr()) } == e.as_c_str());
        let xess = if refused(Method::Xess).is_none() { xess::instance_extensions() } else { Vec::new() };
        dlss_extensions().0.into_iter().chain(xess).filter(there).collect()
    }
    fn device(&self, i: &ash::Instance, p: vk::PhysicalDevice) -> Vec<CString> {
        // SAFETY: a plain question to the instance.
        let name = unsafe { i.get_physical_device_properties(p) }.device_name_as_c_str().map_or(String::new(), |n| n.to_string_lossy().into_owned());
        let dlss = if dlss::never(&name) { Vec::new() } else { dlss_extensions().1 };
        dlss.into_iter().chain(if refused(Method::Xess).is_none() { xess::device_extensions(i.handle(), p) } else { Vec::new() }).collect()
    }
    fn features(&self, i: &ash::Instance, p: vk::PhysicalDevice) -> Vec<(vk::StructureType, *const c_void)> {
        let mut l = if refused(Method::Xess).is_none() { xess::device_features(i.handle(), p) } else { Vec::new() };
        if is_there("amd_fidelityfx_upscaler_vk.dll") {
            l.extend(fsr::features());
        }
        l
    }
    fn opened(&self, raw: &gpu::Raw, _family: u32) {
        let _ = DEVICE.set(Device { instance: raw.instance.clone(), pdev: raw.physical, device: raw.device.clone() });
    }
    fn making(&self, with: &[&std::ffi::CStr], make: &mut dyn FnMut()) {
        (self.making)(with, make);
    }
    fn less(&self, why: &str) -> bool {
        (self.less)(why)
    }
}

/// Those the device is made without, and why.
static REFUSED: std::sync::Mutex<Vec<(Method, String)>> = std::sync::Mutex::new(Vec::new());
pub fn refuse(m: Method, why: &str) {
    REFUSED.lock().unwrap_or_else(|e| e.into_inner()).push((m, why.to_string()));
}
pub fn refused(m: Method) -> Option<String> {
    REFUSED.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|r| r.0 == m).map(|r| r.1.clone())
}
/// Whether `m` asks for something of a device that is opened now. (NVIDIA's driver says what DLSS needs whether NVIDIA's own file for it is there or not. AMD's library asks for nothing.)
pub fn asks(m: Method) -> bool {
    refused(m).is_none()
        && match m {
            Method::Dlss => !dlss::extensions().1.is_empty(),
            Method::Xess => is_there("libxess.dll"),
            _ => false,
        }
}
fn dlss_extensions() -> (Vec<CString>, Vec<CString>) {
    if refused(Method::Dlss).is_some() { Default::default() } else { dlss::extensions() }
}

/// Where the libraries lie, and a folder NVIDIA's may keep files in.
static FOLDERS: OnceLock<(Vec<std::path::PathBuf>, std::path::PathBuf)> = OnceLock::new();
pub fn set_folders(libraries: Vec<std::path::PathBuf>, files: std::path::PathBuf) {
    let _ = FOLDERS.set((libraries, files));
}
fn is_there(name: &str) -> bool {
    folders().iter().any(|d| d.join(name).is_file())
}
/// Whether NVIDIA's library is in one of the folders. (It comes from the player, or by the launcher from NVIDIA.)
pub fn has_dlss() -> bool {
    is_there("nvngx_dlss.dll")
}
fn folders() -> Vec<std::path::PathBuf> {
    FOLDERS.get().map(|f| f.0.clone()).unwrap_or_default()
}
pub(crate) fn ngx_dir() -> std::path::PathBuf {
    FOLDERS.get().map(|f| f.1.clone()).unwrap_or_else(std::env::temp_dir)
}

/// The program's folder.
pub(crate) fn exe_dir() -> Option<std::path::PathBuf> {
    std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()))
}

/// Whether `m` can run on this PC as far as can be told before its first
/// use: its libraries are present, and for DLSS an NVIDIA graphics card
/// whose driver has NGX. Err: why not.
pub fn available(m: Method) -> Result<(), String> {
    let has = is_there;
    if let Some(why) = refused(m) {
        return Err(format!("{} was left out as the graphics device was made: {why}", m.vendor_name()));
    }
    match m {
        Method::Off => Ok(()),
        Method::Fsr => {
            if has("amd_fidelityfx_loader_vk.dll") && has("amd_fidelityfx_upscaler_vk.dll") {
                microsofts().map_err(|n| format!("AMD FSR {n}"))
            } else {
                Err("AMD FSR's libraries are not in the upscalers folder".into())
            }
        }
        Method::Xess => {
            if has("libxess.dll") {
                microsofts().map_err(|n| format!("Intel XeSS {n}"))
            } else {
                Err("Intel XeSS's libxess.dll is not in the upscalers folder".into())
            }
        }
        Method::Dlss => {
            let Some(c) = DEVICE.get() else { return Err("the graphics device is not started yet".into()) };
            if unsafe { c.instance.get_physical_device_properties(c.pdev) }.vendor_id != 0x10DE {
                return Err("NVIDIA DLSS needs an NVIDIA RTX graphics card".into());
            }
            if !dlss::has_ngx() {
                return Err("this NVIDIA driver has no NGX (DLSS needs an RTX card and a recent driver)".into());
            }
            let beside = exe_dir().is_some_and(|d| d.join("nvngx_dlss.dll").is_file());
            if beside || has("nvngx_dlss.dll") {
                Ok(())
            } else {
                Err("NVIDIA's nvngx_dlss.dll is not in the upscalers folder".into())
            }
        }
    }
}

/// What AMD's and Intel's libraries are built upon: Microsoft's runtime for C++, which nearly every PC has from some other program, but a fresh Windows doesn't. Without it they can't be loaded, and a player would
/// find a choice that does nothing. (After other ports. `TLG_NO_RUNTIME=1` for tests: as if it weren't there.)
#[cfg(windows)]
fn microsofts() -> Result<(), String> {
    let system = std::env::var_os("SystemRoot").map(|r| std::path::Path::new(&r).join("System32"));
    let beside = exe_dir();
    let there = |n: &str| system.iter().chain(&beside).chain(&folders()).any(|d| d.join(n).is_file());
    let without = std::env::var_os("TLG_NO_RUNTIME").is_some();
    match ["msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"].into_iter().find(|n| without || !there(n)) {
        None => Ok(()),
        Some(n) => Err(format!("needs Microsoft's Visual C++ runtime, which this PC lacks ({n})")),
    }
}
#[cfg(not(windows))]
fn microsofts() -> Result<(), String> {
    Ok(())
}

/// A vendor library from the upscalers folders, loaded (kept for the
/// session), its folder searched for its own dependencies.
pub(crate) fn load_library(name: &str) -> Result<isize, String> {
    let dirs = folders();
    for d in &dirs {
        let p = d.join(name);
        if p.is_file() {
            #[cfg(windows)]
            signed::by(&p, if name.starts_with("amd") { "Advanced Micro Devices" } else { "Intel Corporation" })?;
            return load_path(&p);
        }
    }
    Err(format!("{name} not found in {}", dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")))
}

/// A library by its path, loaded for the session, its folder searched for its own dependencies.
#[cfg(windows)]
pub(crate) fn load_path(p: &std::path::Path) -> Result<isize, String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LoadLibraryExW};
    let w: Vec<u16> = p.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    // SAFETY: a path ending in a zero; the library is a vendor's, its initializers theirs.
    let h = unsafe { LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS) };
    if h.is_null() {
        return Err(format!("{} would not load ({})", p.display(), std::io::Error::last_os_error()));
    }
    crate::say!("upscaler: {} loaded", p.display());
    Ok(h as isize)
}
/// A library by its path, loaded for the session (the system's loader finds what it needs beside it through its own search path).
#[cfg(not(windows))]
pub(crate) fn load_path(p: &std::path::Path) -> Result<isize, String> {
    // SAFETY: the library is a vendor's, its initializers theirs.
    let l = unsafe { libloading::os::unix::Library::new(p) }.map_err(|e| format!("{} would not load ({e})", p.display()))?;
    crate::say!("upscaler: {} loaded", p.display());
    Ok(l.into_raw() as isize)
}

/// An export of a library `load_library` gave.
#[cfg(windows)]
pub(crate) fn symbol(lib: isize, name: &str) -> Result<*const std::ffi::c_void, String> {
    use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
    let c = std::ffi::CString::new(name).unwrap();
    // SAFETY: a module `load_path` loaded and keeps; the name ends in a zero.
    match unsafe { GetProcAddress(lib as _, c.as_ptr() as *const u8) } {
        Some(f) => Ok(f as *const std::ffi::c_void),
        None => Err(format!("no {name} export")),
    }
}
/// An export of a library `load_library` gave.
#[cfg(not(windows))]
pub(crate) fn symbol(lib: isize, name: &str) -> Result<*const std::ffi::c_void, String> {
    // SAFETY: the handle `load_path` gave, kept for the session (never closed: the library stays as long as the program).
    let l = std::mem::ManuallyDrop::new(unsafe { libloading::os::unix::Library::from_raw(lib as *mut std::ffi::c_void) });
    let c = std::ffi::CString::new(name).unwrap();
    // SAFETY: only the address is taken; the caller gives it its type.
    unsafe { l.get::<*const std::ffi::c_void>(c.as_bytes_with_nul()) }.map(|s| *s).map_err(|_| format!("no {name} export"))
}

/// C's `wchar_t`: 16 bits on Windows, 32 elsewhere.
#[cfg(windows)]
pub(crate) type WChar = u16;
#[cfg(not(windows))]
pub(crate) type WChar = u32;

/// A path as the vendors' libraries take it: `wchar_t`s, ending in a zero.
pub(crate) fn wide(s: &std::ffi::OsStr) -> Vec<WChar> {
    #[cfg(windows)]
    let w: Vec<WChar> = std::os::windows::ffi::OsStrExt::encode_wide(s).collect();
    #[cfg(not(windows))]
    let w: Vec<WChar> = s.to_string_lossy().chars().map(|c| c as WChar).collect();
    w.into_iter().chain(std::iter::once(0)).collect()
}

// ---------------------------------------------------------------------------
// What a backend gets

#[derive(Clone, Copy, Debug)]
pub struct Img {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: vk::Format,
    /// The image's extent (may exceed the render size: padded targets).
    pub width: u32,
    pub height: u32,
}

impl Img {
    pub fn of(i: &gpu::Image, v: &gpu::View) -> Img {
        Img { image: i.raw().0, view: v.raw(), format: i.raw().1, width: i.desc.width, height: i.desc.height }
    }
}

/// What a vendor upscaler gets each frame; images in the general layout.
pub struct Frame<'a> {
    pub color: &'a Img,
    /// The motion in pixels, previous minus current (times `mv_scale`).
    pub mv: &'a Img,
    /// The depth as R32F, reversed (1 near, 0 far).
    pub depth: &'a Img,
    /// R8: where the history is to be trusted less (FSR's reactive mask,
    /// XeSS's responsive mask, DLSS's bias towards the current colour).
    pub mask: Option<&'a Img>,
    /// The image it writes.
    pub output: &'a Img,
    /// The render size (the inputs' region) and the output size.
    pub size: (u32, u32),
    pub out_size: (u32, u32),
    pub jitter: (f32, f32),
    pub mv_scale: (f32, f32),
    pub reset: bool,
    pub dt_ms: f32,
    /// How far off the camera's near plane is, and its vertical field of view in radians.
    pub near: f32,
    pub fov_y: f32,
}

/// How a backend is made: the render and output sizes and its input (LDR:
/// the finished picture, not the lit scene).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Key {
    pub render: (u32, u32),
    pub output: (u32, u32),
    pub ldr: bool,
    /// A finished picture for an HDR display: its colours follow the PQ curve.
    pub pq: bool,
    /// Each picture comes with a mask (`Frame::mask`).
    pub masked: bool,
}

pub trait Backend: Send {
    fn evaluate(&mut self, cb: vk::CommandBuffer, f: &Frame) -> Result<(), String>;
}

pub fn make(m: Method, k: Key) -> Result<Box<dyn Backend>, String> {
    match m {
        Method::Fsr => Ok(Box::new(fsr::Fsr::new(k)?)),
        Method::Dlss => Ok(Box::new(dlss::Dlss::new(k)?)),
        Method::Xess => Ok(Box::new(xess::Xess::new(k)?)),
        Method::Off => Err("no upscaler".into()),
    }
}
