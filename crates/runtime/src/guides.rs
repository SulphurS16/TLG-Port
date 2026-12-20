//! The game's control prompts (its "guides"): mouse look counts for the
//! camera's one, and the player can hide them.
//!
//! - "Move Camera" goes away for good once the player has moved the camera
//!   for two seconds. Its condition in the game's program adds a frame's time
//!   whenever the right stick is off its rest in that frame, and each full
//!   second counts one of the two. Mouse look turns the camera without that
//!   stick (`title_patches`), so with the mouse alone the prompt came back
//!   for ever (GitHub issue #30). A frame in which the mouse turned the
//!   camera counts there like one with the stick.
//! - Button Prompts: Off (PC Settings). The game's guide update picks the
//!   guides to show, counts what they ask for, calls the scripts, and last
//!   draws them. Only the drawing is left out: a hidden prompt is done by
//!   doing what it asks, as a visible one, and nothing that waits for it is
//!   held up. (The game's own fade, Guide_fadeOut, would not do: while faded
//!   out nothing is counted, and every prompt would be back later.)

use crate::patch::Patcher;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// The camera guide's condition (eboot 0xbb6d50, rdi the guide, rax the
/// app object, whose +0xE44 and +0xE48 are the right stick): the x test's
/// result in cl, the y test (the detoured instruction), its result in dl, the
/// two joined. dl is rdx's only use there.
const STICK: usize = 0xbb6d5b;
const STICK_BYTES: [u8; 30] = [
    0xC5, 0xF8, 0x2E, 0x80, 0x44, 0x0E, 0x00, 0x00, // vucomiss xmm0, [rax+0E44h]
    0x0F, 0x95, 0xC1, // setne cl
    0xC5, 0xF8, 0x2E, 0x80, 0x48, 0x0E, 0x00, 0x00, // vucomiss xmm0, [rax+0E48h]
    0x0F, 0x95, 0xC2, // setne dl
    0x08, 0xCA, // or dl, cl
    0x0F, 0xB6, 0xCA, // movzx ecx, dl
    0x83, 0xF9, 0x01, // cmp ecx, 1
];
const STICK_Y: (usize, usize) = (STICK + 11, 8);

/// The guide update (eboot 0x90fdf0) where it has counted and goes on to
/// draw: nothing shown leaves, else the first instruction of the drawing (the
/// detoured one). rdx is free there, rcx and rax are not.
const DRAW: usize = 0x91115a;
const DRAW_BYTES: [u8; 14] = [
    0x85, 0xC0, // test eax, eax
    0x0F, 0x84, 0xB0, 0x06, 0x00, 0x00, // je 911812h
    0x89, 0x85, 0x34, 0xFF, 0xFF, 0xFF, // mov [rbp-0CCh], eax
];
const DRAW_FIRST: (usize, usize) = (DRAW + 8, 6);
const DRAW_DONE: u64 = 0x911812;

/// Two words the detours test: the mouse turns the camera now (+0), the
/// prompts are hidden (+4). 0: not patched.
static SLOTS: AtomicU64 = AtomicU64::new(0);

fn patch(p: &mut Patcher) -> Result<u64, String> {
    use iced_x86::code_asm::*;
    for (off, b) in [(STICK, &STICK_BYTES[..]), (DRAW, &DRAW_BYTES[..])] {
        if p.image.get(off..off + b.len()) != Some(b) {
            return Err(format!("unexpected code at +{off:#x} (not update 01.03?)"));
        }
    }
    let slots = p.alloc_data(&[0u8; 8]).ok_or("no data space")?;
    let base = p.base;
    p.detour(STICK_Y.0, &STICK_BYTES[11..19], |a, ins| {
        a.mov(rdx, slots)?;
        a.cmp(dword_ptr(rdx), 0)?;
        a.setne(dl)?;
        a.or(cl, dl)?;
        a.add_instruction(*ins)?;
        a.jmp(base + (STICK_Y.0 + STICK_Y.1) as u64)
    })?;
    p.detour(DRAW_FIRST.0, &DRAW_BYTES[8..], |a, ins| {
        a.mov(rdx, slots + 4)?;
        a.cmp(dword_ptr(rdx), 0)?;
        a.jne(base + DRAW_DONE)?;
        a.add_instruction(*ins)?;
        a.jmp(base + (DRAW_FIRST.0 + DRAW_FIRST.1) as u64)
    })?;
    Ok(slots)
}

pub fn apply(p: &mut Patcher, name: &str) {
    match patch(p) {
        Ok(slots) => {
            SLOTS.store(slots, Ordering::Relaxed);
            crate::info!("guides: mouse look counts for the camera's prompt ({name}+{STICK:#x}), prompts can be hidden (+{DRAW:#x})");
        }
        Err(e) => crate::warn!("guides: {name}: {e}; the camera's prompt needs the right stick, prompts cannot be hidden"),
    }
    HIDDEN.store(crate::config::settings().pc.get("button_prompts").is_some_and(|v| v == "off"), Ordering::Relaxed);
}

/// The prompts are hidden.
static HIDDEN: AtomicBool = AtomicBool::new(false);

pub fn hide(off: bool) {
    HIDDEN.store(off, Ordering::Relaxed);
}

/// The mouse turned the camera since the last `tick`, and when it last did
/// (process ms, f64 bits).
static TURNED: AtomicBool = AtomicBool::new(false);
static TURNED_AT: AtomicU64 = AtomicU64::new(0);

/// Mouse motion went into the game camera.
pub fn mouse_turned() {
    TURNED_AT.store(crate::log::elapsed_ms().to_bits(), Ordering::Relaxed);
    TURNED.store(true, Ordering::Relaxed);
}

/// A mouse that moves reports every few milliseconds, but a slow hand or a
/// high frame rate leaves frames without a report: it still moves for this
/// long after one (ms).
const STILL_MOVING_MS: f64 = 100.0;

/// The camera is being turned by the mouse: `new` motion since the last look,
/// or the latest so many ms ago.
fn turning(new: bool, ago: f64) -> bool {
    new || ago < STILL_MOVING_MS
}

/// At the game's pad reads, one a frame: what the detours test.
pub fn tick() {
    let s = SLOTS.load(Ordering::Relaxed);
    if s == 0 {
        return;
    }
    let ago = crate::log::elapsed_ms() - f64::from_bits(TURNED_AT.load(Ordering::Relaxed));
    let mouse = turning(TURNED.swap(false, Ordering::Relaxed), ago);
    for (o, v) in [(0, mouse), (4, HIDDEN.load(Ordering::Relaxed))] {
        // SAFETY: the slots are words of the module's data page, mapped for
        // the process lifetime.
        unsafe { &*((s + o) as *const AtomicU32) }.store(v as u32, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic as M, Register as R};

    const BASE: u64 = 0x6000_0000;
    const TRAMP: u64 = BASE + 0xc0_0000;

    /// The code of a detour, up to its last jump.
    fn stub(image: &[u8], tramp: &[u8], off: usize) -> Vec<Instruction> {
        assert_eq!(image[off], 0xE9, "+{off:#x} is not detoured");
        let t = (BASE as i64 + off as i64 + 5 + i32::from_le_bytes(image[off + 1..off + 5].try_into().unwrap()) as i64) as u64;
        let mut d = Decoder::with_ip(64, &tramp[(t - TRAMP) as usize..], t, DecoderOptions::NONE);
        let mut v = Vec::new();
        loop {
            let i = d.decode();
            assert!(!i.is_invalid() && v.len() < 20);
            v.push(i);
            if i.flow_control() == FlowControl::UnconditionalBranch {
                return v;
            }
        }
    }

    fn image() -> Vec<u8> {
        let mut image = vec![0x90u8; 0xbc_0000];
        image[STICK..STICK + STICK_BYTES.len()].copy_from_slice(&STICK_BYTES);
        image[DRAW..DRAW + DRAW_BYTES.len()].copy_from_slice(&DRAW_BYTES);
        image
    }

    #[test]
    fn detours() {
        let (mut image, mut tramp) = (image(), vec![0u8; 0x1_0000]);
        let slots = patch(&mut Patcher { image: &mut image, base: BASE, tls_slot_disp: 0, tramp_base: TRAMP, tramp: &mut tramp, tramp_used: 0, data_used: 0 }).unwrap();
        // The camera's condition: the mouse's word joins the x test's result,
        // then the game's own y test, whose flags go back with it.
        let v = stub(&image, &tramp, STICK_Y.0);
        assert_eq!(v.iter().map(|i| i.mnemonic()).collect::<Vec<_>>(), [M::Mov, M::Cmp, M::Setne, M::Or, M::Vucomiss, M::Jmp]);
        assert_eq!((v[0].op0_register(), v[0].immediate(1)), (R::RDX, slots));
        assert_eq!((v[3].op0_register(), v[3].op1_register()), (R::CL, R::DL));
        assert_eq!((v[4].memory_base(), v[4].memory_displacement64()), (R::RAX, 0xE48));
        assert_eq!(v[5].near_branch_target(), BASE + 0xbb6d6e);
        // The drawing: skipped whole with the second word set, else as it was.
        let v = stub(&image, &tramp, DRAW_FIRST.0);
        assert_eq!(v.iter().map(|i| i.mnemonic()).collect::<Vec<_>>(), [M::Mov, M::Cmp, M::Jne, M::Mov, M::Jmp]);
        assert_eq!(v[0].immediate(1), slots + 4);
        assert_eq!(v[2].near_branch_target(), BASE + DRAW_DONE);
        assert_eq!((v[3].memory_base(), v[3].op1_register()), (R::RBP, R::EAX));
        assert_eq!(v[4].near_branch_target(), BASE + 0x911168);
    }

    #[test]
    fn another_program_is_left_alone() {
        for at in [STICK + 25, DRAW + 3] {
            let (mut image, mut tramp) = (image(), vec![0u8; 0x1_0000]);
            image[at] ^= 1;
            let before = image.clone();
            assert!(patch(&mut Patcher { image: &mut image, base: BASE, tls_slot_disp: 0, tramp_base: TRAMP, tramp: &mut tramp, tramp_used: 0, data_used: 0 }).is_err());
            assert!(image == before);
        }
    }

    /// The time that counts is the mouse's, at any frame rate and however
    /// often it reports.
    #[test]
    fn the_mouse_counts_by_time() {
        for (frame_ms, report_ms) in [(33.3, 1.0), (33.3, 8.0), (4.2, 8.0), (4.2, 50.0), (100.0, 8.0)] {
            let (mut counted, mut last, mut t) = (0.0, f64::NEG_INFINITY, 0.0f64);
            // Two seconds of motion, then a second of none.
            while t < 3000.0 {
                let to = t + frame_ms;
                let report = (to.min(2000.0) / report_ms).floor() * report_ms;
                let new = report > last && report >= t;
                if new {
                    last = report;
                }
                if turning(new, to - last) {
                    counted += frame_ms;
                }
                t = to;
            }
            assert!((1900.0..=2250.0).contains(&counted), "{frame_ms} ms frames, a report every {report_ms} ms: {counted} ms");
        }
        assert!(!turning(false, f64::INFINITY));
    }
}
