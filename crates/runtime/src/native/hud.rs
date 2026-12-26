//! The game's hint boxes, at the upper right of its interface: they have an area of their own in the picture (`sizes::hud_area`), as large as the HUD's settings have it, at the edge of a wider picture and as
//! far from the edges as is wished.
//!
//! One task keeps and draws them all (0x90fdf0). What it draws goes into batches, each begun by one function (0xd2fd30) and drawn by the engine's render thread one after the other. A batch holds two rows of
//! numbers that count only for materials of their own; the boxes have none. So theirs are marked there, and where the render thread takes a batch up the mark is put down for the draw that follows (`mine`).
//! The port's own pop-ups (`pc_menu.lua`) are marked in the same way.

use super::patch::{own, rd};
use crate::patch::Patcher;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::*};

own! {
    boxes(also): 0x90fdf0 0x0, fn(u64), boxes;
    batch(also): 0xd2fd30 0x0, fn(u64, u64, u64, u64, u64, u64), batch;
}

/// What a batch of the HUD has in the second of its rows.
static MARK: [u64; 2] = [0x4855_4421_4855_4421, 0x5059_4C54_5059_4C54];
/// Where the render thread takes a batch up, `cmp dword ptr [r12+38h], 0`: whether it has a material of its own.
const TAKES: (usize, [u8; 6]) = (0xc6af10, [0x41, 0x83, 0x7C, 0x24, 0x38, 0x00]);
/// The batch's second row.
const ROW: i32 = 0x10;

/// Beside the game's program: 1 where the batch taken up last is one of the HUD's.
static SLOT: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// What this thread draws now is the HUD's.
    static OURS: Cell<bool> = const { Cell::new(false) };
}
/// The same for what the port draws itself.
pub fn draws(on: bool) {
    OURS.set(on);
}

extern "sysv64" fn boxes(o: u64) {
    OURS.set(true);
    own::boxes()(o);
    OURS.set(false);
}

/// A batch begins: the list it goes into, the material's name, two textures, two rows of numbers.
extern "sysv64" fn batch(list: u64, name: u64, a: u64, b: u64, first: u64, second: u64) {
    // SAFETY: the game's own argument, a word.
    let plain = OURS.get() && unsafe { rd::<u32>(name) } == 0;
    own::batch()(list, name, a, b, first, if plain { &raw const MARK as u64 } else { second });
}

/// Whether the draw that comes now is the HUD's. (On the render thread, asked once for each draw of the interface.)
pub fn mine() -> bool {
    let slot = SLOT.load(Relaxed);
    // SAFETY: eight bytes of our own beside the program, which that thread alone uses.
    slot != 0 && unsafe { AtomicU64::from_ptr(slot as *mut u64) }.swap(0, Relaxed) != 0
}

pub fn patch(p: &mut Patcher) -> Result<(), String> {
    use iced_x86::code_asm::*;
    let (base, slot) = (p.base, p.alloc_data(&0u64.to_le_bytes()).ok_or("no data space")?);
    p.detour(TAKES.0, &TAKES.1, |a, ins| {
        a.push(rax)?;
        a.push(rcx)?;
        a.mov(rax, MARK[0])?;
        a.xor(ecx, ecx)?;
        a.cmp(rax, qword_ptr(r12 + ROW))?;
        a.sete(cl)?;
        a.mov(rax, slot)?;
        a.mov(qword_ptr(rax), rcx)?;
        a.pop(rcx)?;
        a.pop(rax)?;
        a.add_instruction(*ins)?;
        a.jmp(base + (TAKES.0 + TAKES.1.len()) as u64)
    })?;
    SLOT.store(slot, Relaxed);
    Ok(())
}
