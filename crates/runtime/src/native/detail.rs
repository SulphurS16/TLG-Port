//! How far away things keep their detail (the setting `detail_distance`).
//!
//! The engine hangs a switch on what is drawn in more than one way, or not at all beyond some distance (`DistanceSwitchExt`, 0x8aac30, once a frame each): it measures how far the camera is and shows one of up
//! to four versions, or shows and hides the thing. Here it measures a share of that distance, so everything changes further away, or sooner, and each pair of versions still meets at one place.

use super::patch::{base, own, rd, wr};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

own! {
    switch(also): 0x8aac30 0x0, fn(u64), switch;
}

/// The share of the distance that is measured, as f32 bits.
static SHARE: AtomicU32 = AtomicU32::new(0x3F80_0000);

/// As the setting has it.
pub fn set() {
    let percent = crate::pc_settings::get("detail_distance").trim().parse::<f32>().unwrap_or(100.0).clamp(25.0, 1000.0);
    SHARE.store((100.0 / percent).to_bits(), Relaxed);
}

/// Of the switch: what it hangs on, how it works (0: shown between two distances; 1: one of up to four versions), the distances, and what each direction counts.
const NODE: u64 = 0x28;
const WAY: u64 = 0x48;
const FROM: u64 = 0x50;
const COUNTS: u64 = 0x60;
/// Of a node: where it is (a camera's too), its flags (2: hidden), its class, the version it shows.
const PLACE: u64 = 0x120;
const FLAGS: u64 = 0x25;
const CLASS: u64 = 0x18;
const CHILD: u64 = 0x220;
/// The game (its camera is behind two more), and the class of nodes that have versions.
const GAME: u64 = 0x59A_1B40;
const VERSIONS: u64 = 0x59B_1A20;

extern "sysv64" fn switch(o: u64) {
    let share = f32::from_bits(SHARE.load(Relaxed));
    if share == 1.0 {
        return own::switch()(o);
    }
    // SAFETY: the engine's own objects, read as its function reads them, on the thread it runs on.
    unsafe {
        let (node, way): (u64, u32) = (rd(o + NODE), rd(o + WAY));
        if node == 0 || way > 1 {
            return;
        }
        if way == 1 {
            let (want, mut class): (u64, u64) = (rd(base() + VERSIONS), rd(node + CLASS));
            while class != want {
                if class == 0 {
                    return;
                }
                class = rd(class);
            }
        }
        let camera: u64 = rd(rd::<u64>(rd::<u64>(base() + GAME) + 0x108) + 0x2C8);
        let far = (0..3u64).map(|i| (rd::<f32>(camera + PLACE + 4 * i) - rd::<f32>(node + PLACE + 4 * i)) * rd::<f32>(o + COUNTS + 4 * i)).map(|v| v * v).sum::<f32>().sqrt() * share;
        let at = |i: u64| rd::<f32>(o + FROM + 4 * i);
        if way == 0 {
            let flags: u8 = rd(node + FLAGS);
            wr(node + FLAGS, if far >= at(0) && far <= at(1) { flags & !2 } else { flags | 2 });
        } else {
            wr(node + CHILD, if far < at(0) { 0x10000u32 } else { (1..4).find(|&i| far < at(i)).map_or(3, |i| i as u32 - 1) });
        }
    }
}
