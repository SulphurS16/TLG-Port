//! What a program's slots come to, remembered.
//!
//! The engine's draws come in nearly the same order frame after frame, with the same programs, textures and buffers; only their constants are new. To find out what is bound takes a look at the
//! engine's object, at ours for it and at its resource, for each of some fifteen slots: places in memory that nobody has touched since the last frame. In a full scene that was a third of the time
//! of the thread the whole frame waits for. So a program's slots are only read for the addresses in them, and what the same program came to with the same addresses before is taken: one place in
//! memory, all of it together.
//!
//! An address stands for the same thing until that goes or is changed in place. `things` says so (`stale`), and nothing remembered until then counts any more: that is rare, and costs one frame
//! what each frame did before. The same goes for resources that something begins to write (`frame::follows`), whose uses have to be told from then on.

use super::js::{Obj, Slots};
use super::patch::rd;
use super::things::{Coded, Shown};
use frame::{Bound, Program, Resource, Uses, VERTICES};
use gpu::VertexLayout;
use smallvec::SmallVec;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Counts how often something that was remembered went.
static EPOCH: AtomicU32 = AtomicU32::new(1);
/// Something whose address may be remembered goes, or is something else now.
pub fn stale() {
    EPOCH.fetch_add(1, Relaxed);
}
/// How often that was so far.
pub fn gone() -> u32 {
    EPOCH.load(Relaxed)
}

/// What counts now: nothing has gone since, and no resource has come to be followed.
#[inline]
pub fn now() -> u64 {
    (EPOCH.load(Relaxed) as u64) << 32 | frame::follows() as u64
}

/// Which of a stage's lists a slot is in.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum List {
    Resources,
    Samplers,
    Writable,
}

/// Mixes an address into a sum. (Sums of 64 bits stand for all addresses together: two of a hundred thousand different sets are alike once in a thousand million runs.)
#[inline]
pub fn mix(sum: u64, v: u64) -> u64 {
    let x = ((sum ^ v) as u128).wrapping_mul(0x9E37_79B9_7F4A_7C15_F39C_C060_5CED_C835);
    (x >> 64) as u64 ^ x as u64
}

/// The sum of what a program finds in its slots. `more`: whatever else what it comes to depends on.
#[inline]
pub fn sum(s: &Slots, coded: &'static Coded, more: u64) -> u64 {
    let mut h = mix(coded as *const Coded as u64, more);
    for &(from, slot) in &coded.slots {
        let base = match from {
            List::Resources => s.resources,
            List::Samplers => s.samplers,
            List::Writable => s.writable,
        };
        // SAFETY: a slot of one of the engine's contexts.
        h = mix(h, unsafe { rd::<u64>(base + slot as u64 * 8) });
    }
    // (0 stands for nothing.)
    h | 1
}

/// What the vertex program reads that may have moved (`between::State::reads`): where in the words, the slot, its texels' format, whether they are particles, what it is.
pub type Read = (u8, u8, u32, bool, &'static Shown);

/// What a program came to with what was bound.
#[repr(C, align(64))]
pub struct Known {
    at: u64,
    /// The form of it that fits.
    pub program: &'static Arc<Program>,
    /// Its numbers in the words of a draw: from which on, how many. (They come first here.)
    pub first: u8,
    pub count: u8,
    words: [u32; 32],
    /// What has to be told of it.
    pub uses: SmallVec<[Uses; 5]>,
    pub reads: SmallVec<[Read; 1]>,
    /// Buffers the processor writes whenever it likes.
    pub live: SmallVec<[&'static Resource; 1]>,
}

/// The buffers of a draw's corners and their numbers, by the engine's input layout.
#[repr(C, align(64))]
pub struct Input {
    at: u64,
    pub buffers: [Bound; VERTICES],
    pub count: u8,
    pub indices: Option<(Bound, bool)>,
    pub layout: Option<Arc<VertexLayout>>,
    pub uses: SmallVec<[Uses; 2]>,
}

/// Remembers so many things (a power of two) by their sums; what is in the way of something new goes.
pub struct Table<T> {
    sums: Vec<u64>,
    things: Vec<Option<T>>,
}
/// Places looked at for a sum, one after the other.
const NEAR: usize = 4;

pub trait At {
    fn at(&self) -> u64;
}
impl At for Known {
    fn at(&self) -> u64 {
        self.at
    }
}
impl At for Input {
    fn at(&self) -> u64 {
        self.at
    }
}

impl<T: At> Table<T> {
    pub fn new(size: usize) -> Table<T> {
        let mut things = Vec::new();
        things.resize_with(size + NEAR, || None);
        Table { sums: vec![0; size + NEAR], things }
    }
    #[inline]
    fn place(&self, sum: u64) -> usize {
        (sum >> 7) as usize & (self.sums.len() - NEAR - 1)
    }
    #[inline]
    pub fn find(&self, sum: u64, now: u64) -> Option<&T> {
        let p = self.place(sum);
        let i = (p..p + NEAR).find(|&i| self.sums[i] == sum)?;
        self.things[i].as_ref().filter(|t| t.at() == now)
    }
    /// Has the processor fetch what `find` will look at for a sum.
    #[inline]
    pub fn fetch(&self, sum: u64) {
        let p = self.place(sum);
        fetch(&self.sums[p] as *const u64 as *const u8);
        let t = &self.things[p] as *const Option<T> as *const u8;
        (0..3).for_each(|i| fetch(t.wrapping_add(i * 64)));
    }
    pub fn put(&mut self, sum: u64, now: u64, t: T) {
        let p = self.place(sum);
        // Its own place, one that is free or out of date, or any.
        let i = (p..p + NEAR)
            .find(|&i| self.sums[i] == sum)
            .or_else(|| (p..p + NEAR).find(|&i| self.things[i].as_ref().is_none_or(|t| t.at() != now)))
            .unwrap_or(p + (sum & (NEAR as u64 - 1)) as usize);
        (self.sums[i], self.things[i]) = (sum, Some(t));
    }
}

impl Known {
    #[allow(clippy::too_many_arguments)]
    pub fn new(at: u64, program: &'static Arc<Program>, first: usize, count: usize, words: &[u32; 32], uses: &[Uses], reads: SmallVec<[Read; 1]>, live: SmallVec<[&'static Resource; 1]>) -> Known {
        let mut own = [0; 32];
        own[..count].copy_from_slice(&words[first..first + count]);
        Known { at, program, first: first as u8, count: count as u8, words: own, uses: SmallVec::from_slice(uses), reads, live }
    }
    /// Puts its numbers where they belong in a draw's.
    #[inline]
    pub fn tell(&self, words: &mut [u32; 32]) {
        let (first, count) = (self.first as usize, self.count as usize);
        words[first..first + count].copy_from_slice(&self.words[..count]);
    }
}
impl Input {
    pub fn new(at: u64, buffers: [Bound; VERTICES], count: usize, indices: Option<(Bound, bool)>, layout: Option<Arc<VertexLayout>>, uses: &[Uses]) -> Input {
        Input { at, buffers, count: count as u8, indices, layout, uses: SmallVec::from_slice(uses) }
    }
}

/// Has the processor bring a place in memory near, for whoever reads it soon.
#[inline]
pub fn fetch(at: *const u8) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: only a hint, whatever the address is.
    unsafe {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(at as *const i8)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let _ = at;
}

/// The engine's objects asked for last, by their address, with what ours for them is: few, and asked for again and again.
pub struct Few<T: Copy + 'static, const N: usize> {
    l: [(u64, u64, Option<T>); N],
}
impl<T: Copy + 'static, const N: usize> Few<T, N> {
    pub const fn new() -> Few<T, N> {
        Few { l: [(0, 0, None); N] }
    }
    #[inline]
    pub fn of(&mut self, o: Obj, now: u64, find: impl FnOnce(Obj) -> Result<T, String>) -> Result<T, String> {
        let e = &mut self.l[(o.0 >> 5 ^ o.0 >> 13) as usize % N];
        if e.0 == o.0 && e.1 == now {
            if let Some(t) = e.2 {
                return Ok(t);
            }
        }
        let t = find(o)?;
        *e = (o.0, now, Some(t));
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct One(u64, u32);
    impl At for One {
        fn at(&self) -> u64 {
            self.0
        }
    }

    #[test]
    fn what_was_put_is_found_until_something_goes() {
        let mut t = Table::new(64);
        let sums: Vec<u64> = (0..40u64).map(|i| mix(i, 0x1234) | 1).collect();
        for (i, s) in sums.iter().enumerate() {
            t.put(*s, 7, One(7, i as u32));
        }
        // (With few places some have to go for others; what is found is right.)
        let there = sums.iter().enumerate().filter(|(i, s)| t.find(**s, 7).is_some_and(|o| { assert_eq!(o.1, *i as u32); true })).count();
        assert!(there > 30, "{there}");
        assert!(sums.iter().all(|s| t.find(*s, 8).is_none()));
        // Anew: in the same place.
        t.put(sums[3], 8, One(8, 99));
        assert_eq!(t.find(sums[3], 8).unwrap().1, 99);
    }

    #[test]
    fn sums_go_by_the_order() {
        let of = |l: &[u64]| l.iter().fold(1, |h, v| mix(h, *v));
        assert_ne!(of(&[1, 2, 3]), of(&[3, 2, 1]));
        assert_ne!(of(&[0, 0]), of(&[0]));
        assert_ne!(of(&[0x10_5860_0000, 0]), of(&[0, 0x10_5860_0000]));
        // Addresses that differ by little fall far apart.
        let mut l: Vec<u64> = (0..4096u64).map(|i| of(&[0x10_5860_0000 + i * 0x100, 5]) >> 7 & 8191).collect();
        l.sort_unstable();
        l.dedup();
        assert!(l.len() > 3000, "{}", l.len());
    }
}
