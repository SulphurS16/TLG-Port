//! Intel's library in the renderer's queue.
//!
//! libxess loads the system's Vulkan itself and takes its functions by name. While a context is made (here on a thread of its own, the game drawing
//! meanwhile) it submits work of its own to a queue of the device it was given, which is the renderer's only one. Vulkan has whoever uses a queue see to
//! it that nobody else does at that moment; the renderer does that by a lock the library knows nothing of. Two writing into the queue at once stop the
//! card now and then ("the device is lost"): seen in another port, three times in 25 changes of the upscaler (2026-12-23).
//!
//! So the library's import of the system's function that finds functions is pointed at `find`, and it gets the queue's functions with the renderer's
//! lock around them (`Gpu::alone`). From that port (`crates/upscale/src/queues.rs` there) by way of another port.

use ash::vk;
use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
use windows_sys::Win32::Foundation::{FARPROC, HMODULE};

/// The functions that get the lock, and where the real ones are.
const NAMES: [&CStr; 6] = [c"vkQueueSubmit", c"vkQueueSubmit2", c"vkQueueSubmit2KHR", c"vkQueueBindSparse", c"vkQueueWaitIdle", c"vkDeviceWaitIdle"];
static REAL: [AtomicUsize; 6] = [const { AtomicUsize::new(0) }; 6];
static FIND: AtomicUsize = AtomicUsize::new(0);
static OF_INSTANCE: AtomicUsize = AtomicUsize::new(0);
static OF_DEVICE: AtomicUsize = AtomicUsize::new(0);

fn ours(i: usize) -> usize {
    [submit as *const () as usize, submit2 as *const () as usize, submit2_khr as *const () as usize, bind_sparse as *const () as usize, wait_queue as *const () as usize, wait_device as *const () as usize][i]
}
/// What the library gets for a name whose real function lies at `f`.
fn instead(name: &CStr, f: usize) -> usize {
    if name == c"vkGetInstanceProcAddr" {
        OF_INSTANCE.store(f, Relaxed);
        return of_instance as *const () as usize;
    }
    if name == c"vkGetDeviceProcAddr" {
        OF_DEVICE.store(f, Relaxed);
        return of_device as *const () as usize;
    }
    match NAMES.iter().position(|n| *n == name) {
        Some(i) => {
            REAL[i].store(f, Relaxed);
            ours(i)
        }
        None => f,
    }
}

type Find = unsafe extern "system" fn(HMODULE, *const u8) -> FARPROC;
unsafe extern "system" fn find(m: HMODULE, name: *const u8) -> FARPROC {
    // SAFETY: the system's own, kept before the import was pointed here; the library's arguments as given.
    let f = unsafe { std::mem::transmute::<usize, Find>(FIND.load(Relaxed))(m, name) }?;
    // (A number instead of a name: below 65,536.)
    if (name as usize) >> 16 == 0 {
        return Some(f);
    }
    // SAFETY: a name ending in a zero; what comes back has the type of the function it stands for.
    Some(unsafe { std::mem::transmute::<usize, unsafe extern "system" fn() -> isize>(instead(CStr::from_ptr(name as *const c_char), f as usize)) })
}
unsafe extern "system" fn of_instance(i: vk::Instance, name: *const c_char) -> vk::PFN_vkVoidFunction {
    // SAFETY: as in `find`.
    unsafe {
        let f = std::mem::transmute::<usize, vk::PFN_vkGetInstanceProcAddr>(OF_INSTANCE.load(Relaxed))(i, name)?;
        Some(std::mem::transmute::<usize, unsafe extern "system" fn()>(instead(CStr::from_ptr(name), f as usize)))
    }
}
unsafe extern "system" fn of_device(d: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
    // SAFETY: as in `find`.
    unsafe {
        let f = std::mem::transmute::<usize, vk::PFN_vkGetDeviceProcAddr>(OF_DEVICE.load(Relaxed))(d, name)?;
        Some(std::mem::transmute::<usize, unsafe extern "system" fn()>(instead(CStr::from_ptr(name), f as usize)))
    }
}

/// `real` while nobody else uses the queue; the first few are said.
fn alone(i: usize, q: vk::Queue, real: impl FnOnce() -> vk::Result) -> vk::Result {
    static SAID: AtomicU32 = AtomicU32::new(0);
    let r = match crate::gpu() {
        Some(g) => g.alone(q, real),
        None => real(),
    };
    if SAID.fetch_add(1, Relaxed) < 4 {
        crate::say!("upscaler: XeSS's {} in the renderer's queue: {r:?}", NAMES[i].to_string_lossy());
    }
    r
}
fn real<F: Copy>(i: usize) -> F {
    assert_eq!(size_of::<F>(), size_of::<usize>());
    // SAFETY: the real function the library was given ours for, of that type.
    unsafe { std::mem::transmute_copy(&REAL[i].load(Relaxed)) }
}
unsafe extern "system" fn submit(q: vk::Queue, n: u32, s: *const vk::SubmitInfo<'static>, f: vk::Fence) -> vk::Result {
    // SAFETY: the library's arguments as given (so for all that follow).
    alone(0, q, || unsafe { real::<vk::PFN_vkQueueSubmit>(0)(q, n, s, f) })
}
unsafe extern "system" fn submit2(q: vk::Queue, n: u32, s: *const vk::SubmitInfo2<'static>, f: vk::Fence) -> vk::Result {
    alone(1, q, || unsafe { real::<vk::PFN_vkQueueSubmit2>(1)(q, n, s, f) })
}
unsafe extern "system" fn submit2_khr(q: vk::Queue, n: u32, s: *const vk::SubmitInfo2<'static>, f: vk::Fence) -> vk::Result {
    alone(2, q, || unsafe { real::<vk::PFN_vkQueueSubmit2>(2)(q, n, s, f) })
}
unsafe extern "system" fn bind_sparse(q: vk::Queue, n: u32, b: *const vk::BindSparseInfo<'static>, f: vk::Fence) -> vk::Result {
    alone(3, q, || unsafe { real::<vk::PFN_vkQueueBindSparse>(3)(q, n, b, f) })
}
/// It waits until the queue is empty: here for a fence behind all that is in it, so that the frames go on meanwhile.
unsafe extern "system" fn wait_queue(q: vk::Queue) -> vk::Result {
    let d = &crate::device().device;
    // SAFETY: the device's own fence, made, waited for and given back here.
    unsafe {
        let fence = match d.create_fence(&vk::FenceCreateInfo::default(), None) {
            Ok(f) => f,
            Err(e) => return e,
        };
        let r = alone(4, q, || d.queue_submit(q, &[], fence).err().unwrap_or(vk::Result::SUCCESS));
        let r = if r == vk::Result::SUCCESS { d.wait_for_fences(&[fence], true, u64::MAX).err().unwrap_or(r) } else { r };
        d.destroy_fence(fence, None);
        r
    }
}
/// It waits for all the device has to do: nobody may use the queue meanwhile.
unsafe extern "system" fn wait_device(d: vk::Device) -> vk::Result {
    alone(5, vk::Queue::null(), || unsafe { real::<vk::PFN_vkDeviceWaitIdle>(5)(d) })
}

/// Points the library's import at ours, before it has taken any function. (`h`: loaded, and staying so.)
pub(crate) fn guard(h: isize) -> Result<(), String> {
    use windows_sys::Win32::System::Memory::{PAGE_PROTECTION_FLAGS, PAGE_READWRITE, VirtualProtect};
    let base = h as *const u8;
    // SAFETY: reads within the loaded library's headers and list of imports, whose places it gives itself.
    let word = |o: usize| unsafe { (base.add(o) as *const u32).read_unaligned() } as usize;
    let long = |o: usize| unsafe { (base.add(o) as *const u64).read_unaligned() };
    let text = |o: usize| unsafe { CStr::from_ptr(base.add(o) as *const c_char) };
    let head = word(0x3c);
    if word(head) != 0x4550 || word(head + 24) & 0xffff != 0x20b {
        return Err("not a 64-bit library".into());
    }
    let mut d = word(head + 24 + 112 + 8);
    while d != 0 && word(d + 12) != 0 {
        if text(word(d + 12)).to_string_lossy().eq_ignore_ascii_case("kernel32.dll") {
            let (names, slots) = (if word(d) != 0 { word(d) } else { word(d + 16) }, word(d + 16));
            for i in (0..).take_while(|i| long(names + 8 * i) != 0) {
                let e = long(names + 8 * i);
                // (By name: two bytes, then the name.)
                if e >> 63 != 0 || text((e & 0x7fff_ffff) as usize + 2) != c"GetProcAddress" {
                    continue;
                }
                // SAFETY: a slot of the library's own, written whole while it may be, then as protected as before.
                unsafe {
                    let slot = base.add(slots + 8 * i) as *mut usize;
                    let mut was: PAGE_PROTECTION_FLAGS = 0;
                    if VirtualProtect(slot as *const c_void, 8, PAGE_READWRITE, &mut was) == 0 {
                        return Err("its import can't be written".into());
                    }
                    FIND.store(slot.read_volatile(), Relaxed);
                    slot.write_volatile(find as *const () as usize);
                    let mut now: PAGE_PROTECTION_FLAGS = 0;
                    VirtualProtect(slot as *const c_void, 8, was, &mut now);
                }
                return Ok(());
            }
        }
        d += 20;
    }
    Err("it doesn't import what finds functions".into())
}
