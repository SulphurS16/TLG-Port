//! How much the game's own camera sees at once, and how far it stays behind the boy (the settings `field_of_view` and `camera_distance`).
//!
//! Both are changed where the camera has worked them out for itself (0x6a9470, once a frame), before it looks for walls behind it: so it keeps out of them at its new distance as it does at its own, and
//! what is out of the picture is left out by the picture as it is. Cutscenes have cameras of their own and stay as they were made.

use super::patch::{own, rd, wr};
use crate::patch::Patcher;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

own! {
    arm(also): 0x70a5a0, fn(u64), arm;
}

/// Of the camera: how far it wants to be from what it follows.
const DISTANCE: u64 = 0x31E8;
/// Where the field of view it wants, eased, is put down: `vmovss [rbx+2420h], xmm0`, in degrees from side to side of a picture of 16:9.
const WIDTH: (usize, [u8; 8]) = (0x6a96a9, [0xC5, 0xFA, 0x11, 0x83, 0x20, 0x24, 0x00, 0x00]);

/// The distance's share, as f32 bits; what is added to the field of view lies beside the game's program (`SLOT`: its address).
static TIMES: AtomicU32 = AtomicU32::new(0x3F80_0000);
static SLOT: AtomicU64 = AtomicU64::new(0);

/// Both as the settings have them.
pub fn set() {
    let of = |k: &str, no: f32| crate::pc_settings::get(k).trim().parse::<f32>().unwrap_or(no);
    TIMES.store((of("camera_distance", 100.0) / 100.0).clamp(0.5, 2.5).to_bits(), Relaxed);
    let slot = SLOT.load(Relaxed);
    if slot != 0 {
        // (In degrees, as the game's own camera has it while the boy walks about. Where the game sees more or less for a moment, so does this.)
        let (least, own, most) = tlg_config::table::VIEW;
        // SAFETY: four bytes of our own beside the program.
        unsafe { wr(slot, of("field_of_view", own as f32).clamp(least as f32, most as f32) - own as f32) };
    }
}

/// The camera has worked out how far away it wants to be, and goes on with that.
extern "sysv64" fn arm(camera: u64) {
    let times = f32::from_bits(TIMES.load(Relaxed));
    if times != 1.0 {
        // SAFETY: the engine's camera, on the thread that has it now.
        unsafe { wr(camera + DISTANCE, rd::<f32>(camera + DISTANCE) * times) };
    }
    own::arm()(camera);
}

pub fn patch(p: &mut Patcher) -> Result<(), String> {
    use iced_x86::code_asm::*;
    let (base, slot) = (p.base, p.alloc_data(&0f32.to_le_bytes()).ok_or("no data space")?);
    // (rax is written next in any case.)
    p.detour(WIDTH.0, &WIDTH.1, |a, ins| {
        a.mov(rax, slot)?;
        a.vaddss(xmm0, xmm0, dword_ptr(rax))?;
        a.add_instruction(*ins)?;
        a.jmp(base + (WIDTH.0 + WIDTH.1.len()) as u64)
    })?;
    SLOT.store(slot, Relaxed);
    set();
    Ok(())
}
