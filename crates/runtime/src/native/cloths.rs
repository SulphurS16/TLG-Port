//! A piece of cloth or a plant that loses a part doesn't end the game.
//!
//! The recording thread hands the bones of each to the card (0xd7d260): as many as it once set aside room for. The list of its bones is made anew whenever something below the thing comes or goes
//! (0xd7a320). When an area is taken down it can be shorter than that room for a frame or two, and what was read behind its end was whatever lay there: a place in nothing once in a while (found
//! 2026-12-26, on the way from one start area of `s07_Alone` to the next). The loop right after that one asks how long the list is. Now both do.

use crate::patch::Patcher;

/// Between the loop's beginning and its count: an instruction that does nothing.
const AT: usize = 0xd7d7ca;
const BYTES: [u8; 6] = [0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00];
/// Of such a thing: how many bones are on its list, which is locked here.
const BONES: u64 = 0x130;

pub fn patch(p: &mut Patcher) -> Result<(), String> {
    use iced_x86::code_asm::*;
    let base = p.base;
    // (eax: how many there is room for, r14: the thing.)
    p.detour(AT, &BYTES, |a, _| {
        a.cmp(eax, dword_ptr(r14 + BONES))?;
        a.cmova(eax, dword_ptr(r14 + BONES))?;
        a.jmp(base + (AT + BYTES.len()) as u64)
    })?;
    Ok(())
}
