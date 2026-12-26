//! The release the player has, as the game's program sees it (0xd4c960): its region and language.
//!
//! The releases for Japan, Asia and China confirm with circle and go back with cross, as was usual on consoles there; those for America and Europe the other way round (0xd2ebdf). The port's own menus,
//! the pointer and the keys go by cross, as controllers on a PC do. So cross confirms in all of them.

use super::patch::{own, rd, wr};

own! {
    region(also): 0xd4c960 0x0, fn(u64), region;
}

/// Of what the program notes: its region and language, their names, and whether circle confirms.
const LANGUAGE: u64 = 4;
const CIRCLE: u64 = 0x2C;

extern "sysv64" fn region(o: u64) {
    own::region()(o);
    // SAFETY: the engine's own record of 48 bytes, just written.
    unsafe {
        crate::info!("the game's region {}, language {}{}", rd::<u32>(o), rd::<u32>(o + LANGUAGE), if rd::<u32>(o + CIRCLE) != 0 { ", confirmed with circle there and with cross here" } else { "" });
        wr(o + CIRCLE, 0u32);
    }
}
