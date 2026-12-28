//! The engine's locks.
//!
//! They are flags it tries for, and between two tries it sleeps by a timer of 100 us: written out in some 1,400 places (`equeue`, "Poll"), and in 146 small functions of their own that all the others
//! call. In those the lock is known, so here one looks at it until it is free, without a call and without the long pauses the others need.

use super::patch::{Replace, base, wr};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};

/// How often one had to be waited for, for how many ticks of the processor's clock in all, and how often by a timer (the `cpu` command tells them).
pub static WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Looks at it before the core is offered to others, 0.3 to 1.3 us apart: some 80 us.
const LOOKS: u32 = 60;
/// So many more, each after such an offer. After that by the timer, 100 us at a time as the engine has it.
const OFFERS: u32 = 40;

/// What the word has to be, and what it becomes.
trait Way: Fn(u32) -> Option<(u32, u32)> + Copy {}
impl<F: Fn(u32) -> Option<(u32, u32)> + Copy> Way for F {}

#[inline(always)]
fn take(at: &AtomicU32, way: impl Way) -> u32 {
    if let Some((was, new)) = way(at.load(Relaxed))
        && at.compare_exchange(was, new, AcqRel, Relaxed).is_ok()
    {
        return was;
    }
    wait(at, way)
}
#[cold]
#[inline(never)]
fn wait(at: &AtomicU32, way: impl Way) -> u32 {
    let begun = ticks();
    let mut n = 0u32;
    // (Tried in turn within one run, in a place with much going on, 2026-12-28: growing pauses of up to 20 us, as before, 153.1 frames a second and 9.2 ms for the slowest hundredth of them, one look
    // right after the other 154.8 and 8.7, this 155.3 and 8.5.)
    let was = loop {
        if n >= LOOKS + OFFERS {
            WAITS[2].fetch_add(1, Relaxed);
            crate::hle::kernel::equeue::nap();
        } else {
            if n >= LOOKS {
                std::thread::yield_now();
            }
            for _ in 0..8u32 << n.min(2) {
                std::hint::spin_loop();
            }
        }
        n += 1;
        if let Some((was, new)) = way(at.load(Relaxed))
            && at.compare_exchange(was, new, AcqRel, Relaxed).is_ok()
        {
            break was;
        }
    };
    WAITS[0].fetch_add(1, Relaxed);
    WAITS[1].fetch_add(ticks().wrapping_sub(begun), Relaxed);
    was
}
fn ticks() -> u64 {
    crate::hle::kernel::equeue::ticks()
}
fn word(at: u64) -> &'static AtomicU32 {
    // SAFETY: a lock of the engine's, which it changes with locked instructions too and which is there as long as somebody asks for it.
    unsafe { AtomicU32::from_ptr(at as *mut u32) }
}

/// A flag within a thing: 0 becomes 1.
extern "sysv64" fn flag<const AT: u64>(thing: u64) {
    take(word(thing + AT), |v| (v == 0).then_some((0, 1)));
}
/// A flag of the program's own.
extern "sysv64" fn own_flag<const AT: u64>() {
    take(word(base() + AT), |v| (v == 0).then_some((0, 1)));
}
/// The physics' world. Who asks gets told where the flag is, to clear it.
extern "sysv64" fn world(told: u64, world: u64) {
    // SAFETY: the caller's own place for it.
    unsafe { wr::<u64>(told, world + 0x70) };
    flag::<0x70>(world);
}
/// One more reads; nobody writes (the upper half).
extern "sysv64" fn read(lock: u64) {
    take(word(lock), |v| (v >> 16 == 0).then_some((v, v + 1)));
}
/// Nobody reads and nobody else writes.
extern "sysv64" fn write(lock: u64) {
    take(word(lock), |v| (v == 0).then_some((0, 0x1_0000)));
}

/// The small functions with nothing but a flag 0x14 bytes into a thing: one kind of thing each, all alike.
const FLAGS: [u32; 132] = [
    0x20d980, 0x2304c0, 0x26e4f0, 0x270b20, 0x271980, 0x271ab0, 0x271be0, 0x2819c0, 0x281af0, 0x290420, 0x310ba0, 0x32bb80, 0x396df0, 0x3c35e0, 0x472b20, 0x4ad2e0,
    0x4e7980, 0x4f22a0, 0x4f23d0, 0x4f2500, 0x4f2630, 0x4f2760, 0x4f2890, 0x4f29c0, 0x4f2af0, 0x4f2c20, 0x4f2d50, 0x4f2e80, 0x508d60, 0x526f80, 0x530230, 0x535790,
    0x5358c0, 0x580b60, 0x581e70, 0x583580, 0x5836b0, 0x5837e0, 0x5a5e70, 0x67f9d0, 0x6d9b00, 0x729250, 0x7baf30, 0x8721e0, 0x879290, 0x8ab7d0, 0x8b0fb0, 0x8daaa0,
    0x95f640, 0x95fb70, 0x95fd90, 0x960010, 0x9908f0, 0x99dbd0, 0x9c7320, 0x9e7030, 0x9e8420, 0x9efc40, 0x9f0190, 0xa992d0, 0xa99870, 0xa9ddc0, 0xa9e1d0, 0xa9f030,
    0xaa6690, 0xaa67c0, 0xaac0d0, 0xaacc10, 0xaddda0, 0xaddfa0, 0xade0d0, 0xade200, 0xade330, 0xade460, 0xade590, 0xade6c0, 0xaf0fe0, 0xaf3f20, 0xb3bc00, 0xb4b380,
    0xb4ceb0, 0xbfc0e0, 0xbfc210, 0xbfd720, 0xbfd920, 0xbfdf70, 0xbfe980, 0xc00b30, 0xc01240, 0xc089f0, 0xc0a760, 0xc4c440, 0xc828a0, 0xc866b0, 0xc931a0, 0xc995b0,
    0xca9cd0, 0xca9e00, 0xce57b0, 0xce58e0, 0xd1ce70, 0xd2a900, 0xd2e760, 0xd72ca0, 0xd77ac0, 0xd78060, 0xd7a510, 0xd994f0, 0xdacdf0, 0xdacf20, 0xdad6a0, 0xdad7d0,
    0xdad900, 0xdada30, 0xdae1c0, 0xdae2f0, 0xdae420, 0xdae550, 0xdae680, 0xdc6a80, 0xdf4d60, 0xe3a9d0, 0xe3ab00, 0xe3ac30, 0xe3ad60, 0xe438e0, 0xe46190, 0xe4c0f0,
    0xee4040, 0xfca860, 0x1001c50, 0x103e9e0,
];

/// The engine's functions for its locks, unless they are to stay (`TLG_LOCKS=own`, to compare with).
pub fn functions() -> Vec<Replace> {
    if std::env::var("TLG_LOCKS").is_ok_and(|v| v == "own") {
        return Vec::new();
    }
    type One = extern "sysv64" fn(u64);
    type None_ = extern "sysv64" fn();
    let one = |at: u32, name: &'static str, ours: usize| Replace { at, name, ours, own: None };
    let mut l: Vec<Replace> = FLAGS.iter().map(|at| one(*at, "flag", flag::<0x14> as One as usize)).collect();
    l.extend([
        one(0x4a0290, "flag", flag::<0x4C> as One as usize),
        one(0x8c9c40, "flag", flag::<0x30> as One as usize),
        one(0x20d030, "read", read as One as usize),
        one(0x5fed00, "write", write as One as usize),
        one(0xf90b60, "world", world as extern "sysv64" fn(u64, u64) as usize),
        one(0x277490, "own flag", own_flag::<0x583324c> as None_ as usize),
        one(0x2775c0, "own flag", own_flag::<0x5833264> as None_ as usize),
        one(0x2776f0, "own flag", own_flag::<0x583327c> as None_ as usize),
        one(0xbfd290, "own flag", own_flag::<0x589c8b4> as None_ as usize),
        one(0xcd5720, "own flag", own_flag::<0x59a044c> as None_ as usize),
        one(0xdf7200, "own flag", own_flag::<0x59b10a4> as None_ as usize),
        one(0xe52b70, "own flag", own_flag::<0x59f2f34> as None_ as usize),
    ]);
    l
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_at_once_never_hold_it_together() {
        let (lock, inside, n) = (AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0));
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for _ in 0..20_000 {
                        assert_eq!(take(&lock, |v| (v == 0).then_some((0, 1))), 0);
                        assert_eq!(inside.fetch_add(1, AcqRel), 0);
                        n.fetch_add(1, Relaxed);
                        inside.fetch_sub(1, AcqRel);
                        lock.store(0, Release);
                    }
                });
            }
        });
        assert_eq!(n.load(Relaxed), 160_000);
    }

    #[test]
    fn readers_together_a_writer_alone() {
        let lock = AtomicU32::new(0);
        let at = lock.as_ptr() as u64;
        read(at);
        read(at);
        assert_eq!(lock.load(Relaxed), 2);
        lock.store(0, Release);
        write(at);
        assert_eq!(lock.load(Relaxed), 0x1_0000);
        std::thread::scope(|s| {
            s.spawn(|| read(at));
            std::thread::sleep(std::time::Duration::from_millis(5));
            assert_eq!(lock.load(Relaxed), 0x1_0000);
            lock.store(0, Release);
        });
        assert_eq!(lock.load(Relaxed), 1);
    }
}
