//! Memory of the game's that nobody looks at any more goes back to the system.
//!
//! The engine keeps every texture and mesh in the memory the PS4's processor and card share. Here the card has its own: once a texture's contents have been copied there nobody reads the game's copy
//! again, and once a thing is gone nobody reads what lay there either. Both stayed in the PC's memory for good, about a gigabyte and a half of four (`tools/native/ram.py`, 2026-12-26). Now their
//! pages are given back: the memory stays the game's, holds nothing, and takes up nothing until something is written there again.
//!
//! Meshes and other buffers stay while they live: the engine's own code reads many of them (Trico's body 0xaa43b5, cloth 0xd7ab00, 0xe2a58e, the loader). So do the few pictures the port draws its own
//! texts and buttons into, and what a thing's maker brought along.
//!
//! `TLG_SPARE=off` leaves everything where it is. With `guard` such memory can't be touched any more instead, and whoever reads it is named in the log. (Buffers made without contents are read once
//! as they are made: what is in them then doesn't matter.)

use super::js::usage;
use super::things::Held;
use crate::mem;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Less isn't worth the call.
const LEAST: u64 = 32 << 10;

#[derive(Clone, Copy, PartialEq)]
enum How {
    Gives,
    Keeps,
    Guards,
}
static HOW: LazyLock<How> = LazyLock::new(|| match std::env::var("TLG_SPARE").as_deref() {
    Ok("off") => How::Keeps,
    Ok("guard") => How::Guards,
    _ => How::Gives,
});

/// Bytes given back, how often, and the nanoseconds it took.
static GIVEN: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The card has a texture's contents now (or it begins without any).
pub fn copied(h: &Held) {
    if h.desc.cpu == 0 && h.reads.is_none() && !super::layer::the_ports(h) {
        give(h, "copied");
    }
}
/// It goes, and its memory with it.
pub fn gone(h: &Held) {
    if h.desc.misc & usage::MISC_GIVEN == 0 {
        give(h, "gone");
    }
}

fn give(h: &Held, why: &str) {
    if h.memory == 0 || h.size < LEAST || *HOW == How::Keeps || h.spared.swap(true, Relaxed) {
        return;
    }
    let t = Instant::now();
    if *HOW == How::Guards {
        guard(h, why);
    } else {
        mem::give_back(h.memory, h.size);
    }
    GIVEN[0].fetch_add(h.size, Relaxed);
    GIVEN[1].fetch_add(1, Relaxed);
    GIVEN[2].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
}
pub fn told() -> String {
    let g = |i: usize| GIVEN[i].load(Relaxed) as f64;
    format!("{:.0} MiB of the game's memory given back in {} pieces, {:.0} ms", g(0) / (1 << 20) as f64, g(1), g(2) / 1e6)
}

// --- For tests: nobody may read it ----------------------------------------------------------------------------------------------

/// What was given back: the pages (4 KiB) that can't be touched, each with the number of what it belonged to.
static GUARDED: Mutex<(BTreeMap<u64, u32>, Vec<String>)> = Mutex::new((BTreeMap::new(), Vec::new()));

fn say(h: &Held) -> String {
    let d = &h.desc;
    format!("{:?} {}x{}x{} format {:x} bind {:x} misc {:x} usage {:x} cpu {:x}, {:#x} bytes at {:#x}", d.dimension, d.width, d.height, d.layers, d.format, d.bind, d.misc, d.usage, d.cpu, h.size, h.memory)
}
fn guard(h: &Held, why: &str) {
    let (from, to) = mem::whole_pages(h.memory, h.size);
    if from < to {
        let mut g = GUARDED.lock();
        let n = g.1.len() as u32;
        g.1.push(format!("{why}: {}", say(h)));
        g.0.extend((from >> 12..to >> 12).map(|p| (p, n)));
        let _ = mem::host_protect(from, to - from, 0);
    }
}
/// Somebody touched memory that can't be: whether it was such, which can be touched again then. (From the handler of faults.)
pub fn caught(address: u64, write: bool, who: impl FnOnce() -> String) -> bool {
    if *HOW != How::Guards || !mem::is_guest(address, 1) {
        return false;
    }
    let mut g = GUARDED.lock();
    let Some(n) = g.0.remove(&(address >> 12)) else {
        // (Another thread was here just now.)
        return LAST.swap(address >> 12, Relaxed) != address >> 12;
    };
    let _ = mem::host_protect(address & !0xFFF, 0x1000, 3);
    if !write {
        static TIMES: Mutex<BTreeMap<String, u32>> = Mutex::new(BTreeMap::new());
        let who = who();
        let n_th = {
            let mut t = TIMES.lock();
            let n = t.entry(who.clone()).or_default();
            *n += 1;
            *n
        };
        if n_th <= 3 {
            let now = super::things::at(address).map_or("nothing".into(), |x| say(x.0));
            crate::error!("spare: {address:#x}, given back, is read by {who} ({}; now {now})", g.1[n as usize]);
        }
    }
    true
}
static LAST: AtomicU64 = AtomicU64::new(0);
/// The system is about to write there, whose faults never get to us.
pub fn opens(from: u64, size: u64) {
    if *HOW == How::Guards && size != 0 {
        let mut g = GUARDED.lock();
        let l: Vec<u64> = g.0.range(from >> 12..=(from + size - 1) >> 12).map(|x| *x.0).collect();
        for p in l {
            g.0.remove(&p);
            let _ = mem::host_protect(p << 12, 0x1000, 3);
        }
    }
}
