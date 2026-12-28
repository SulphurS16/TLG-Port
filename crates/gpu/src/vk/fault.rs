//! What is known when the device is lost: the address its programs reached for, and what lies there or lay there.

use super::Gpu;
use crate::gpu_log;
use ash::vk;
use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::panic::Location;
use std::sync::atomic::{AtomicBool, Ordering::*};

#[derive(Default)]
pub(crate) struct Fault {
    get: Option<vk::PFN_vkGetDeviceFaultInfoEXT>,
    /// Buffers with addresses: where, how long, of which kind.
    there: Mutex<BTreeMap<u64, (u64, &'static str)>>,
    gone: Mutex<VecDeque<(u64, u64, &'static str)>>,
    said: AtomicBool,
    /// The last submissions: their number, who handed them over, how many recordings.
    handed: Mutex<VecDeque<(u64, &'static Location<'static>, usize)>>,
}

impl Fault {
    /// `known`: the device tells (`VK_EXT_device_fault`).
    pub fn new(instance: &ash::Instance, dev: &ash::Device, known: bool) -> Fault {
        // SAFETY: the extension's own function by its name.
        let get = known.then(|| unsafe { instance.get_device_proc_addr(dev.handle(), c"vkGetDeviceFaultInfoEXT".as_ptr()) }).flatten();
        // SAFETY: the name's own type.
        Fault { get: get.map(|f| unsafe { std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetDeviceFaultInfoEXT>(f) }), ..Default::default() }
    }
    pub fn handed(&self, n: u64, by: &'static Location<'static>, recordings: usize) {
        let mut g = self.handed.lock();
        g.push_back((n, by, recordings));
        if g.len() > 256 {
            g.pop_front();
        }
    }
    pub fn made(&self, address: u64, size: u64, what: &'static str) {
        if address != 0 {
            self.there.lock().insert(address, (size, what));
        }
    }
    pub fn freed(&self, address: u64) {
        if address == 0 {
            return;
        }
        if let Some((size, what)) = self.there.lock().remove(&address) {
            let mut g = self.gone.lock();
            g.push_back((address, size, what));
            if g.len() > 2000 {
                g.pop_front();
            }
        }
    }
    fn what(&self, a: u64) -> String {
        let l = self.there.lock();
        let before = l.range(..=a).next_back().map(|(b, (n, w))| (*b, *n, *w));
        if let Some((b, n, w)) = before.filter(|x| a < x.0 + x.1) {
            return format!("byte {} of a buffer of {n} ({w})", a - b);
        }
        if let Some(x) = self.gone.lock().iter().rev().find(|x| (x.0..x.0 + x.1).contains(&a)) {
            return format!("byte {} of a buffer of {} that is gone ({})", a - x.0, x.1, x.2);
        }
        before.map_or("before all buffers".into(), |(b, n, w)| format!("{} bytes behind the end of a buffer of {n} ({w})", a - b - n))
    }
}

impl Gpu {
    /// The device is lost: says what it knows of it, once.
    pub(crate) fn lost(&self) {
        if self.fault.said.swap(true, Relaxed) {
            return;
        }
        let Some(get) = self.fault.get else { return gpu_log!(2, "the device is lost; it doesn't say why") };
        let mut n = vk::DeviceFaultCountsEXT::default();
        // SAFETY: the extension's two-step question, with room for as much as it says.
        unsafe {
            let _ = get(self.dev.handle(), &mut n, std::ptr::null_mut());
            let mut at = vec![vk::DeviceFaultAddressInfoEXT::default(); n.address_info_count as usize];
            let mut own = vec![vk::DeviceFaultVendorInfoEXT::default(); n.vendor_info_count as usize];
            n.vendor_binary_size = 0;
            let mut info = vk::DeviceFaultInfoEXT { p_address_infos: at.as_mut_ptr(), p_vendor_infos: own.as_mut_ptr(), ..Default::default() };
            let _ = get(self.dev.handle(), &mut n, &mut info);
            gpu_log!(2, "the device is lost: {}", std::ffi::CStr::from_ptr(info.description.as_ptr()).to_string_lossy());
            for a in at.iter().take(n.address_info_count as usize) {
                let what = self.memory.tell(a.reported_address).unwrap_or_else(|| self.fault.what(a.reported_address));
                gpu_log!(2, "  {:?} at {:#x} (to {:#x}): {what}", a.address_type, a.reported_address, a.address_precision);
            }
            let done = self.finished.load(Acquire);
            let l: Vec<String> = self.fault.handed.lock().iter().filter(|h| h.0 + 3 > done).map(|h| format!("{} {}:{} ({})", h.0, h.1.file().rsplit(['/', '\\']).next().unwrap_or(""), h.1.line(), h.2)).collect();
            gpu_log!(2, "  submissions, the last one done {done}: {}", l.join(", "));
            for v in own.iter().take(n.vendor_info_count as usize) {
                gpu_log!(2, "  {} ({:#x}, {:#x})", std::ffi::CStr::from_ptr(v.description.as_ptr()).to_string_lossy(), v.vendor_fault_code, v.vendor_fault_data);
            }
        }
        self.dump(get);
    }

    /// The driver's own dump, which names the command and the program (NVIDIA's: Nsight Graphics opens it). Last of all, should the driver stop over it. (The card was lost once in all of three games at the same
    /// moment, one of them had written to an address below everything there is, and nothing said by which command: 2026-12-28.)
    fn dump(&self, get: vk::PFN_vkGetDeviceFaultInfoEXT) {
        const MOST: u64 = 64 << 20;
        let Some((folder, clean)) = crate::DUMPS.get() else { return };
        let mut n = vk::DeviceFaultCountsEXT::default();
        // SAFETY: the same question once more, with room for the dump alone.
        unsafe {
            let _ = get(self.dev.handle(), &mut n, std::ptr::null_mut());
            if n.vendor_binary_size == 0 || n.vendor_binary_size > MOST {
                return;
            }
            let mut d = vec![0u8; n.vendor_binary_size as usize];
            (n.address_info_count, n.vendor_info_count) = (0, 0);
            let mut info = vk::DeviceFaultInfoEXT { p_vendor_binary_data: d.as_mut_ptr() as *mut _, ..Default::default() };
            let _ = get(self.dev.handle(), &mut n, &mut info);
            d.truncate(n.vendor_binary_size as usize);
            clean(&mut d);
            let nvidia = self.instance.get_physical_device_properties(self.pdev).vendor_id == 0x10DE;
            let file = folder.join(if nvidia { "lost-card.nv-gpudmp" } else { "lost-card.bin" });
            match std::fs::write(&file, &d) {
                Ok(()) => gpu_log!(2, "  the driver's own dump of it, {} KiB, lies beside this log", d.len() >> 10),
                Err(e) => gpu_log!(1, "  the driver's own dump of it can't be written: {e}"),
            }
        }
    }
}
