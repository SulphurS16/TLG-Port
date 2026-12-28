//! The paintings the game shows after Continue.
//!
//! Each fades in for two seconds, stays for four and goes in three and a half, and only then the game asks whether it has loaded: some ten seconds, of which this port needs two or three. So a painting
//! goes as soon as everything is there. (0x27a5b3 and on: its step at +0x9C, 100 as it comes, 200 while it stays, 300 and more as it goes; the time in it +0xF0; +0x101: the scripts said that all is
//! loaded, `Overlay_NotifyEnd`.)

use super::patch::instead;

/// `TLG_LOADING=own` leaves it to the game.
pub fn patch(p: &mut crate::patch::Patcher) -> Result<(), String> {
    use iced_x86::code_asm::*;
    if std::env::var("TLG_LOADING").is_ok_and(|v| v == "own") {
        return Ok(());
    }
    // vucomiss xmm0, xmm1; jb: how long it has stayed against how long it is to. What follows asks whether all is loaded.
    const AT: u32 = 0x27b20a;
    const ON: u32 = 0x27b214;
    const STAYS: u64 = 0x27c692;
    const GOES: u64 = 0x27b223;
    const WAS: [u8; 6] = [0xC5, 0xF8, 0x2E, 0xC1, 0x0F, 0x82];
    if p.image.get(AT as usize..AT as usize + WAS.len()) != Some(&WAS[..]) {
        return Err(format!("other code at +{AT:#x}"));
    }
    let base = p.base;
    instead(p, AT, ON, |a, on| {
        a.cmp(byte_ptr(r12 + 0x101), 0)?;
        a.jne(base + GOES)?;
        a.vucomiss(xmm0, xmm1)?;
        a.jb(base + STAYS)?;
        a.jmp(on)
    })
}
