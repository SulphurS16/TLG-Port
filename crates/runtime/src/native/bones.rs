//! The bones of everything that is skinned. The engine (0xc93730) fills one of four pools of 4 MiB with their matrices in each frame, from its beginning on, without telling its graphics layer;
//! then its programs read them. A frame uses 100 to 600 KB of it: that much is handed to the card (`things::Held::live_bytes`), not all four MiB.

use super::js::Obj;
use super::patch::{own, rd};
use super::things::{self, What};
use super::usable;
use std::sync::atomic::Ordering::Relaxed;

own! {
    skin(also): 0xc93730 0x0, fn(u64, u64, u8), skin;
}

/// Bytes of a matrix.
const MATRIX: u64 = 64;

extern "sysv64" fn skin(pools: u64, scene: u64, beside: u8) {
    if usable() {
        // SAFETY: what the engine's function goes through itself right after: a list of things to skin with how many matrices each has, the pools and which of them was the last.
        unsafe {
            let (mut n, mut at) = (0u64, rd::<u64>(scene + 0x29e00));
            while at != 0 {
                n += rd::<u32>(at + 0x50) as u64;
                at = rd(at);
            }
            let next = (rd::<i32>(pools + 0x40).wrapping_add(1)).rem_euclid(4) as u64;
            let pool = rd::<u64>(pools + next * 8);
            if pool != 0 {
                if let What::Resource(h) = &things::of(Obj(pool)).what {
                    h.live_bytes.store((n * MATRIX).min(h.desc.width as u64) as u32, Relaxed);
                }
            }
        }
    }
    own::skin()(pools, scene, beside);
}
