//! Leaves, plants and pieces of cloth of the places (`VertexCluster`): what the game writes for each of their clusters every frame, 13,000 to 22,000 of them. The
//! game's own loop (0xd7d7fb in 0xd7d260) reads what holds for the whole plant again for each; ours once, together with how much of it this frame takes
//! (`shares`).

use super::patch::{instead, rd};
use crate::shares::{Goes, length, of};

/// A cluster as the programs on the card have it; the game writes its first twelve numbers, the rest is theirs.
const SIZE: usize = 0x70;

/// The clusters of `plant`: `count` of them to `out`, whose nodes are counted from `first` on. (All in the game's memory.)
extern "sysv64" fn clusters(plant: u64, count: i32, out: *mut u8, scale: u32, first: u32) {
    // SAFETY: the plant and what it names, which the game's function has just used itself; `out` has room for them all, as it has seen to.
    unsafe {
        let own = rd::<u64>(plant + 0x108);
        let number = |at: u64| rd::<f32>(own + at);
        let (scale, k) = (scale as f32, length());
        let part = |at: u64| of(number(at), Goes::Takes, k);
        // How they follow the wind and what pushes them, how they come and go; whether they are seen at all.
        let seen = if rd::<f32>(plant + 0x64) > 0.0 { number(0x3c) } else { 0.0 };
        let ways = [
            [part(0x24), part(0x28), seen, number(0x2c)],
            [part(0x60), part(0x64), number(0x70), scale * number(0x68)],
        ];
        let there = if rd::<u32>(plant + 0x54) & 8 == 0 { 1.0f32 } else { 0.0 };
        let (places, nodes, all) = (rd::<u64>(plant + 0x110), rd::<u64>(plant + 0x128), rd::<u32>(plant + 0x130));
        let mut out = out;
        let (mut last, mut node) = (u32::MAX, [[0.0f32; 4]; 4]);
        for i in 0..count.max(0) as u64 {
            let p = rd::<[f32; 4]>(places + 16 * i);
            let n = p[3] as i32 as u32;
            if n >= all {
                continue;
            }
            if n != last {
                (last, node) = (n, rd::<[[f32; 4]; 4]>(rd::<u64>(nodes + 8 * n as u64) + 0x70));
            }
            let (x, y, z) = (scale * p[0], scale * p[1], scale * p[2]);
            let mut place: [f32; 4] = std::array::from_fn(|j| (x * node[0][j] + node[3][j] + (y * node[1][j] + z * node[2][j])) * there);
            place[3] = n.wrapping_add(first) as i32 as f32;
            out.cast::<[[f32; 4]; 3]>().write_unaligned([place, ways[0], ways[1]]);
            out = out.add(SIZE);
        }
    }
}

pub fn patch(p: &mut crate::patch::Patcher) {
    let done = instead(p, 0xd7d7fb, 0x0, 0xd7dbe4, |a, on| {
        use iced_x86::code_asm::*;
        // (What the game's function holds there: the plant in r14, how many in r13, where to in rcx, the scale in r8, the first node in r9. It takes up all
        // else anew behind the loop, and its own registers are kept by ours.)
        a.vzeroupper()?;
        a.mov(rdi, r14)?;
        a.mov(esi, r13d)?;
        a.mov(rdx, rcx)?;
        a.mov(ecx, r8d)?;
        a.mov(r8d, r9d)?;
        a.mov(rax, clusters as *const () as usize as u64)?;
        a.call(rax)?;
        a.jmp(on)
    });
    if let Err(e) = done {
        crate::warn!("native: leaves: {e}; the game's own loop stays");
    }
}
