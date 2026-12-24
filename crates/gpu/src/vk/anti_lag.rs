//! AMD's Anti-Lag 2 (`VK_AMD_anti_lag`, revision 1): called before a frame reads the controls, the driver holds the frame back until the card can soon take its work; called again before that frame is presented, with the
//! same number, it learns how long the way was. The bindings used here are older than the extension, so its few structures are written out from Khronos' registry.
//!
//! No card of AMD's has run this yet. `GPU_WITH=anti_lag` puts a stand-in in the driver's place that only checks what it is told.
//! (From another port, `crates/gpu/src/vk/anti_lag.rs`.)

use super::Gpu;
use ash::vk;
use std::ffi::{CStr, c_void};

pub(crate) const NAME: &CStr = c"VK_AMD_anti_lag";
const FEATURES: i32 = 1000476000;
const DATA: i32 = 1000476001;
const PRESENTATION: i32 = 1000476002;

/// `VkPhysicalDeviceAntiLagFeaturesAMD`
#[repr(C)]
pub(crate) struct Features {
    kind: i32,
    next: *mut c_void,
    pub(crate) anti_lag: vk::Bool32,
}
impl Features {
    pub(crate) fn new(on: bool) -> Features {
        Features { kind: FEATURES, next: std::ptr::null_mut(), anti_lag: on as u32 }
    }
}
// SAFETY: laid out as the registry has it, and meant for both chains.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Features {}
unsafe impl vk::ExtendsDeviceCreateInfo for Features {}

/// `VkAntiLagPresentationInfoAMD`
#[repr(C)]
struct Presentation {
    kind: i32,
    next: *mut c_void,
    stage: i32,
    frame: u64,
}
/// `VkAntiLagDataAMD`
#[repr(C)]
pub(crate) struct Data {
    kind: i32,
    next: *const c_void,
    mode: i32,
    most: u32,
    at: *const Presentation,
}
pub(crate) type Update = unsafe extern "system" fn(vk::Device, *const Data);

/// Where a frame is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// About to read the controls.
    Input = 0,
    /// About to be presented.
    Present = 1,
}

impl Gpu {
    /// The driver is told of a frame's step (and may hold the caller up at `Input`); None: from now on it does as its own settings say.
    pub fn anti_lag(&self, at: Option<(Step, u64)>) {
        let Some(f) = self.anti_lag else { return };
        let info = at.map(|(step, frame)| Presentation { kind: PRESENTATION, next: std::ptr::null_mut(), stage: step as i32, frame });
        let data = Data { kind: DATA, next: std::ptr::null(), mode: info.is_some() as i32, most: 0, at: info.as_ref().map_or(std::ptr::null(), |p| p as *const _) };
        // SAFETY: the device's own function, its structures as the registry has them, there for the call.
        unsafe { f(self.dev.handle(), &data) };
    }
}

/// The stand-in: what a driver would be told, held against the rules.
pub(crate) unsafe extern "system" fn stand_in(_: vk::Device, data: *const Data) {
    use std::sync::atomic::{AtomicU64, Ordering::*};
    static LAST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static TOLD: AtomicU64 = AtomicU64::new(0);
    // SAFETY: the caller's.
    let (d, p) = unsafe { (&*data, (*data).at.as_ref()) };
    let mut wrong = d.kind != DATA || d.most != 0 || d.mode != p.is_some() as i32;
    if let Some(p) = p {
        let last = LAST[p.stage as usize & 1].swap(p.frame, Relaxed);
        // (Numbers rise; what is presented has read its controls.)
        wrong |= p.kind != PRESENTATION || p.frame <= last || p.stage == 1 && p.frame > LAST[0].load(Relaxed);
        if p.stage == 0 {
            std::thread::sleep(std::time::Duration::from_micros(500));
        }
    }
    let n = TOLD.fetch_add(1, Relaxed);
    if wrong || n < 6 || n % 5000 == 0 || p.is_none() {
        crate::gpu_log!(wrong as u8, "anti-lag's stand-in: call {n}: mode {}, {:?}{}", d.mode, p.map(|p| (p.stage, p.frame)), if wrong { ", AGAINST THE RULES" } else { "" });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// (The registry's layout on 64 bits.)
    #[test]
    fn laid_out_as_the_registry_has_it() {
        use std::mem::{offset_of, size_of};
        assert_eq!((size_of::<Features>(), offset_of!(Features, anti_lag)), (24, 16));
        assert_eq!((size_of::<Presentation>(), offset_of!(Presentation, stage), offset_of!(Presentation, frame)), (32, 16, 24));
        assert_eq!((size_of::<Data>(), offset_of!(Data, mode), offset_of!(Data, most), offset_of!(Data, at)), (32, 16, 20, 24));
    }
}
