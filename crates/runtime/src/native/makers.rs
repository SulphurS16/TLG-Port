//! What makes barrels, soldiers and pots (the scripts' entity generators) isn't run on something that fell out of the world.
//!
//! Everything in the world hangs in a tree, and a job runs each maker in it once a frame (0x95dcf0 calls 0xbc4e90). The engine knows things by their names alone, and two areas of the canyon have a
//! node of the same name: the lake and the room of chains, `CA_Treasure`. When the second is loaded while the first is still there, its file fills in the first one's node: that gets the other
//! area's parent and the other area's barrel, and the lake's barrel is let go without a word to what hangs below it. The maker down there goes on, and when it next wants to make a barrel, after a
//! restart, it asks for the name of a parent that is gone: the game ended a moment after a Game Over.
//!
//! Found on 2026-12-25 by putting the boy through the canyon at 25 m a second, five times as fast as he runs, so that both areas were there at once.

use super::patch::rd;
use crate::patch::Patcher;

/// Of a maker: the thing it is on. Of a thing: what it hangs on.
const ON: u64 = 0x28;
const PARENT: u64 = 0x38;
/// The application, and what everything in the world hangs on.
const APPLICATION: u64 = 0x59a1b40;
const WORLD: u64 = 0x108;

/// Whether what this maker is on hangs in the world.
extern "sysv64" fn in_the_world(maker: u64) -> u32 {
    // SAFETY: the engine's own maker, held by the job that runs it, and the things above it, read as the engine's own next instructions read them.
    unsafe {
        let world = rd::<u64>(rd::<u64>(super::patch::base() + APPLICATION) + WORLD);
        let mut thing = rd::<u64>(maker + ON);
        for _ in 0..64 {
            if thing == 0 || thing == world {
                break;
            }
            thing = rd(thing + PARENT);
        }
        (thing != 0) as u32
    }
}

pub fn patch(p: &mut Patcher) -> Result<(), String> {
    use iced_x86::code_asm::*;
    let base = p.base;
    // The maker's lock is taken, and nothing else is in use that a call doesn't keep: r8 the maker. (0xbc58bf gives the lock back and returns.)
    p.detour(0xbc4fc3, &[0x4C, 0x8B, 0x85, 0x88, 0xEF, 0xFF, 0xFF], |a, ins| {
        let mut on = a.create_label();
        a.add_instruction(*ins)?;
        a.mov(rdi, r8)?;
        a.mov(rax, in_the_world as *const () as usize as u64)?;
        a.call(rax)?;
        a.test(eax, eax)?;
        a.jne(on)?;
        a.jmp(base + 0xbc58bf)?;
        a.set_label(&mut on)?;
        a.add_instruction(*ins)?;
        a.jmp(base + 0xbc4fca)
    })?;
    Ok(())
}
