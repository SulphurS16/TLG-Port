//! The physics' tree of bodies.
//!
//! The physics library keeps the bodies in a tree of boxes. After every one that is put in, it goes through the whole tree and takes each box anew from the two below it: with some thousand bodies
//! that is as much work as all the rest of it, and where a part of a level finished loading they came in by the hundred, one by one (found 2026-12-28).
//! Here the same is done with the numbers of a box at once. What comes out is the same to the bit (`TLG_BODIES=check` compares; `own` leaves it to the library).

use super::patch::{Replace, own, rd};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

own! {
    fit(also): 0x197610, fn(u64, u64) -> u32, fit;
}

/// The library's function, unless it is to stay.
pub fn functions() -> Vec<Replace> {
    match std::env::var("TLG_BODIES").as_deref() {
        Ok("own") => Vec::new(),
        Ok("check") => {
            let mut t = table();
            t[0].ours = checked as extern "sysv64" fn(u64, u64) -> u32 as usize;
            t
        }
        _ => table(),
    }
}

/// A box of the tree and what is below it.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Debug)]
struct Node {
    /// Its least and its greatest corner; the fourth number of each is nobody's business here.
    around: [u16; 8],
    first: i32,
    /// None: bodies lie in it.
    second: i32,
    /// How many below it have bodies.
    full: u32,
    other: u32,
}
const _: () = assert!(size_of::<Node>() == 32);
const NONE: i32 = 0x7FFF_FFFF;

/// How many times it was asked for and how many boxes there were (`native bodies`).
static TOLD: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// # Safety
/// The tree's boxes, of which nobody else changes any meanwhile (the caller holds the world).
unsafe fn from(nodes: *mut Node, at: usize) -> u32 {
    // SAFETY: as said.
    unsafe {
        let Node { first, second, .. } = *nodes.add(at);
        if second == NONE {
            return 1;
        }
        let (a, b) = (first as usize, second as usize);
        let full = from(nodes, a) + from(nodes, b);
        let (p, q) = ((*nodes.add(a)).around, (*nodes.add(b)).around);
        let low: [u16; 8] = std::array::from_fn(|i| p[i].min(q[i]));
        let high: [u16; 8] = std::array::from_fn(|i| p[i].max(q[i]));
        let n = &mut *nodes.add(at);
        n.around = [low[0], low[1], low[2], p[3], high[4], high[5], high[6], p[7]];
        n.full = full;
        full
    }
}

extern "sysv64" fn fit(tree: u64, node: u64) -> u32 {
    // SAFETY: the library's tree, whose boxes begin where its first word says.
    unsafe {
        let nodes = rd::<u64>(tree);
        let full = from(nodes as *mut Node, ((node - nodes) / 32) as usize);
        TOLD[0].fetch_add(1, Relaxed);
        TOLD[1].fetch_add(full as u64 * 2 - 1, Relaxed);
        full
    }
}

extern "sysv64" fn checked(tree: u64, node: u64) -> u32 {
    // SAFETY: as above; how many boxes there is room for stands behind where they begin.
    unsafe {
        let (nodes, n) = (rd::<u64>(tree) as *mut Node, rd::<u32>(tree + 8) as usize);
        let all = std::slice::from_raw_parts_mut(nodes, n);
        let before = all.to_vec();
        let theirs = own::fit()(tree, node);
        let after = all.to_vec();
        all.copy_from_slice(&before);
        let ours = fit(tree, node);
        TOLD[2].fetch_add(1, Relaxed);
        if ours != theirs || *all != after[..] {
            TOLD[3].fetch_add(1, Relaxed);
            crate::error!("bodies: another tree than the library's, {ours} and {theirs}");
        }
        ours
    }
}

/// For development (`native bodies`).
pub fn told() -> String {
    let t = TOLD.each_ref().map(|t| t.swap(0, Relaxed));
    format!("the physics' tree gone through {} times, {} boxes each; checked {} times, {} times another", t[0], t[1] / t[0].max(1), t[2], t[3])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As the library does it.
    fn plain(n: &mut [Node], at: usize) -> u32 {
        if n[at].second == NONE {
            return 1;
        }
        let (a, b) = (n[at].first as usize, n[at].second as usize);
        let full = plain(n, a) + plain(n, b);
        let q = n[b].around;
        let mut r = n[a].around;
        for i in 0..3 {
            r[i] = r[i].min(q[i]);
            r[i + 4] = r[i + 4].max(q[i + 4]);
        }
        (n[at].around, n[at].full) = (r, full);
        full
    }

    #[test]
    fn the_same_boxes_as_one_by_one() {
        let mut x = 12345u32;
        let mut any = || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 13) as u16
        };
        let mut n = vec![Node { around: std::array::from_fn(|_| any()), first: 7, second: NONE, full: 1, other: 3 }];
        // One leaf after another is divided.
        for _ in 0..400 {
            let i = (0..n.len()).filter(|i| n[*i].second == NONE).nth(any() as usize % n.len().div_ceil(2)).unwrap();
            for _ in 0..2 {
                n.push(Node { around: std::array::from_fn(|_| any()), first: 7, second: NONE, full: 1, other: 3 });
            }
            (n[i].first, n[i].second) = (n.len() as i32 - 2, n.len() as i32 - 1);
        }
        let mut m = n.clone();
        let full = plain(&mut n, 0);
        let nodes = m.as_mut_ptr();
        assert_eq!(fit((&raw const nodes) as u64, nodes as u64), full);
        assert_eq!(full, 401);
        assert!(m == n);
    }
}
