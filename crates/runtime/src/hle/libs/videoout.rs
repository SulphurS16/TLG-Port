//! libSceVideoOut, the console's video output: what the game's start and its change to HDR and back ask of it. The port shows its
//! pictures itself (`native::screen`), at its own limits (`pacing`). Of all that is told here only two things matter: where the
//! display buffers lie, and how many pictures a second the game wants.

use crate::hle::Registry;
use crate::hle::kernel::equeue::{self, Kevent};
use crate::{reg, sysv};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

const ERR_INVALID_VALUE: i32 = 0x8029_0001u32 as i32;
const ERR_INVALID_ADDRESS: i32 = 0x8029_0002u32 as i32;
const ERR_INVALID_INDEX: i32 = 0x8029_000Au32 as i32;
const ERR_INVALID_EVENT: i32 = 0x8029_000Du32 as i32;
/// The number of a flip among the events of this kind.
const EVENT_FLIP: u64 = 6;
/// The display takes BT.2020 with PQ: the game's own HDR mode.
const CAPABILITY_BT2020_PQ: u64 = 0x80;
const COLORIMETRY_BT2020_PQ: u8 = 0x0C;

const BUFFERS: usize = 16;
static ADDRESSES: [AtomicU64; BUFFERS] = [const { AtomicU64::new(0) }; BUFFERS];
/// The group each buffer was registered with, and how many groups there have been.
static GROUPS: Mutex<([i32; BUFFERS], i32)> = Mutex::new(([-1; BUFFERS], 0));
/// A picture every n + 1 sixtieths of a second, as the game wants it.
static RATE: AtomicU32 = AtomicU32::new(1);
static FLIPS: AtomicU64 = AtomicU64::new(0);

pub fn rate() -> u32 {
    RATE.load(Relaxed)
}
/// Whether the picture that is shown lies there.
pub fn is_display_buffer(address: u64) -> bool {
    address != 0 && ADDRESSES.iter().any(|a| a.load(Relaxed) == address)
}

sysv! {
    fn sceVideoOutOpen(user: i32, bus: i32, index: i32, param: *const u8) -> i32 {
        if bus != 0 { return ERR_INVALID_ADDRESS; }
        1
    }
    fn sceVideoOutClose(h: i32) -> i32 { 0 }
    fn sceVideoOutSetFlipRate(h: i32, rate: i32) -> i32 {
        RATE.store(rate.clamp(0, 2) as u32, Relaxed);
        crate::info!("sceVideoOutSetFlipRate({rate})");
        0
    }
    fn sceVideoOutAddFlipEvent(eq: u64, h: i32, udata: u64) -> i32 {
        let Some(q) = equeue::from_handle(eq) else { return ERR_INVALID_VALUE };
        q.add(EVENT_FLIP, equeue::EVFILT_DISPLAY, 0, udata);
        0
    }
    fn sceVideoOutDeleteFlipEvent(eq: u64, h: i32) -> i32 {
        let Some(q) = equeue::from_handle(eq) else { return ERR_INVALID_ADDRESS };
        q.remove(EVENT_FLIP, equeue::EVFILT_DISPLAY);
        0
    }
    fn sceVideoOutGetEventId(ev: *const Kevent) -> i32 {
        if ev.is_null() { return ERR_INVALID_ADDRESS; }
        if (*ev).filter != equeue::EVFILT_DISPLAY { return ERR_INVALID_EVENT; }
        if (*ev).ident == EVENT_FLIP { 0 } else { ERR_INVALID_EVENT }
    }
    fn sceVideoOutGetEventData(ev: *const Kevent, data: *mut i64) -> i32 {
        if ev.is_null() || data.is_null() { return ERR_INVALID_ADDRESS; }
        *data = ((*ev).data as i64) >> 16;
        0
    }
    fn sceVideoOutSetBufferAttribute(attr: *mut u32, format: u32, tiling: u32, aspect: u32, w: u32, h: u32, pitch: u32) {
        for (i, x) in [format, tiling, aspect, w, h, pitch, 0, 0, 0, 0].iter().enumerate() { *attr.add(i) = *x; }
    }
    fn sceVideoOutRegisterBuffers(h: i32, start: i32, addresses: *const u64, num: i32, attr: *const u32) -> i32 {
        if start < 0 || num <= 0 || start + num > BUFFERS as i32 || addresses.is_null() || attr.is_null() { return ERR_INVALID_INDEX; }
        let mut g = GROUPS.lock();
        let group = g.1;
        g.1 += 1;
        for i in 0..num as usize {
            g.0[start as usize + i] = group;
            ADDRESSES[start as usize + i].store(*addresses.add(i), Relaxed);
        }
        crate::info!("display buffers {start} to {}: {}x{}, format {:#x}", start + num - 1, *attr.add(3), *attr.add(4), *attr);
        group
    }
    fn sceVideoOutUnregisterBuffers(h: i32, group: i32) -> i32 {
        let mut g = GROUPS.lock();
        let mut found = false;
        for i in 0..BUFFERS {
            if g.0[i] == group {
                g.0[i] = -1;
                ADDRESSES[i].store(0, Relaxed);
                found = true;
            }
        }
        if found { 0 } else { ERR_INVALID_VALUE }
    }
    fn sceVideoOutSubmitChangeBufferAttribute(h: i32, group: i32, attr: *const u32) -> i32 {
        if attr.is_null() { return ERR_INVALID_ADDRESS; }
        crate::info!("display buffers of group {group} change: {}x{}, format {:#x}", *attr.add(3), *attr.add(4), *attr);
        0
    }
    fn sceVideoOutSubmitFlip(h: i32, index: i32, mode: u32, arg: i64) -> i32 {
        FLIPS.fetch_add(1, Relaxed);
        0
    }
    fn sceVideoOutGetFlipStatus(h: i32, st: *mut u64) -> i32 {
        if st.is_null() { return ERR_INVALID_VALUE; }
        for i in 0..8 { *st.add(i) = 0; }
        *st = FLIPS.load(Relaxed);
        *st.add(1) = crate::hle::kernel::time::process_time_us();
        *st.add(2) = core::arch::x86_64::_rdtsc();
        0
    }
    fn sceVideoOutIsFlipPending(h: i32) -> i32 { 0 }
    fn sceVideoOutWaitVblank(h: i32) -> i32 {
        std::thread::sleep(std::time::Duration::from_micros(16_667));
        0
    }
    fn sceVideoOutGetDeviceCapabilityInfo_(h: i32, info: *mut u64) -> i32 {
        if info.is_null() { return ERR_INVALID_ADDRESS; }
        let hdr = crate::native::screen::could_hdr();
        *info = if hdr { CAPABILITY_BT2020_PQ } else { 0 };
        crate::info!("the display could{} take the game's HDR mode", if hdr { "" } else { "n't" });
        0
    }
    fn sceVideoOutModeSetAny_(mode: *mut u8, size: u32) {
        if mode.is_null() { return; }
        std::ptr::write_bytes(mode, 0xFF, size as usize);
        *(mode as *mut u32) = size;
    }
    fn sceVideoOutConfigureOutputMode_(h: i32, reserved: u32, mode: *const u8, options: *const u8) -> i32 {
        if reserved != 0 || mode.is_null() { return ERR_INVALID_VALUE; }
        // (The game stops on an error here.)
        let colorimetry = *mode.add(6);
        if colorimetry != 0xFF && colorimetry != 0 && colorimetry != COLORIMETRY_BT2020_PQ { return ERR_INVALID_VALUE; }
        0
    }
    fn sceVideoOutColorSettingsSetGamma_(settings: *mut f32, gamma: f32) -> i32 {
        if settings.is_null() { return ERR_INVALID_ADDRESS; }
        if !(0.1..=2.0).contains(&gamma) { return ERR_INVALID_VALUE; }
        *settings = gamma;
        0
    }
    fn sceVideoOutAdjustColor_(h: i32, settings: *const f32) -> i32 {
        if settings.is_null() { return ERR_INVALID_ADDRESS; }
        if (*settings - 1.0).abs() > 1e-3 {
            crate::warn!("sceVideoOutAdjustColor_: a gamma of {} asked for, which isn't applied", *settings);
        }
        0
    }
    fn sceVideoOutSetWindowModeMargins(h: i32, top: i32, bottom: i32) -> i32 { 0 }
    fn sceVideoOutGetResolutionStatus(h: i32, st: *mut u32) -> i32 {
        if st.is_null() { return ERR_INVALID_VALUE; }
        *st = 1920; *st.add(1) = 1080; *st.add(2) = 1920; *st.add(3) = 1080;
        *(st.add(4) as *mut u64) = 3; // (59.94 pictures a second)
        *(st.add(6) as *mut f32) = 50.0;
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceVideoOut", [
        sceVideoOutOpen, sceVideoOutClose, sceVideoOutSetFlipRate, sceVideoOutAddFlipEvent, sceVideoOutDeleteFlipEvent, sceVideoOutGetEventId,
        sceVideoOutGetEventData, sceVideoOutSetBufferAttribute, sceVideoOutRegisterBuffers, sceVideoOutUnregisterBuffers,
        sceVideoOutSubmitChangeBufferAttribute, sceVideoOutSubmitFlip, sceVideoOutGetFlipStatus, sceVideoOutIsFlipPending, sceVideoOutWaitVblank,
        sceVideoOutGetDeviceCapabilityInfo_, sceVideoOutModeSetAny_, sceVideoOutConfigureOutputMode_, sceVideoOutColorSettingsSetGamma_,
        sceVideoOutAdjustColor_, sceVideoOutSetWindowModeMargins, sceVideoOutGetResolutionStatus,
    ]);
}
