//! Event queues (kqueue-like `SceKernelEqueue`).

use super::errno::*;
use super::sce;
use crate::hle::{Registry, cstr};
use crate::{reg, sysv};
use parking_lot::{Condvar, Mutex};
use std::time::{Duration, Instant};

const EQ_MAGIC: u64 = 0x4242_4551_5545_0001;

pub const EVFILT_TIMER: i16 = -7;
pub const EVFILT_USER: i16 = -11;
pub const EVFILT_DISPLAY: i16 = -13;
pub const EVFILT_GRAPHICS: i16 = -14;
pub const EVFILT_HRTIMER: i16 = -15;

pub const EV_ONESHOT: u16 = 0x10;
pub const EV_CLEAR: u16 = 0x20;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Kevent {
    pub ident: u64,
    pub filter: i16,
    pub flags: u16,
    pub fflags: u32,
    pub data: u64,
    pub udata: u64,
}

#[derive(Clone, Debug)]
struct Entry {
    ev: Kevent,
    triggered: bool,
    /// Timer generation (high-resolution timers): a schedule fires only the
    /// entry it was made for, not one deleted and added again since.
    timer_gen: u64,
}

pub struct Equeue {
    magic: u64,
    pub name: String,
    events: Mutex<Vec<Entry>>,
    cv: Condvar,
}

impl Equeue {
    pub fn add(&self, ident: u64, filter: i16, flags: u16, udata: u64) {
        self.add_timed(ident, filter, flags, udata, 0);
    }
    fn add_timed(&self, ident: u64, filter: i16, flags: u16, udata: u64, timer_gen: u64) {
        let mut e = self.events.lock();
        e.retain(|x| !(x.ev.ident == ident && x.ev.filter == filter));
        e.push(Entry { ev: Kevent { ident, filter, flags, fflags: 0, data: 0, udata }, triggered: false, timer_gen });
    }
    /// Fires a high-resolution timer scheduled for generation `timer_gen`.
    fn fire_timer(&self, ident: u64, timer_gen: u64) {
        let mut e = self.events.lock();
        let mut any = false;
        for x in e.iter_mut().filter(|x| x.ev.ident == ident && x.ev.filter == EVFILT_HRTIMER && x.timer_gen == timer_gen) {
            x.triggered = true;
            x.ev.data = 1; // expirations
            any = true;
        }
        drop(e);
        if any {
            self.cv.notify_all();
        }
    }
    pub fn remove(&self, ident: u64, filter: i16) -> bool {
        let mut e = self.events.lock();
        let n = e.len();
        e.retain(|x| !(x.ev.ident == ident && x.ev.filter == filter));
        n != e.len()
    }
    /// Triggers matching events; returns whether any matched.
    pub fn trigger(&self, ident: u64, filter: i16, data: Option<u64>, udata: Option<u64>) -> bool {
        let mut e = self.events.lock();
        let mut any = false;
        for x in e.iter_mut().filter(|x| x.ev.ident == ident && x.ev.filter == filter) {
            x.triggered = true;
            if let Some(d) = data {
                x.ev.data = d;
            }
            if let Some(u) = udata {
                x.ev.udata = u;
            }
            any = true;
        }
        drop(e);
        if any {
            self.cv.notify_all();
        }
        any
    }
    pub fn has(&self, ident: u64, filter: i16) -> bool {
        self.events.lock().iter().any(|x| x.ev.ident == ident && x.ev.filter == filter)
    }
    fn wait(&self, out: &mut [Kevent], deadline: Option<Instant>) -> usize {
        let mut e = self.events.lock();
        loop {
            let n = Self::collect(&mut e, out);
            if n > 0 {
                return n;
            }
            match deadline {
                Some(d) => {
                    if self.cv.wait_until(&mut e, d).timed_out() {
                        // One last check after the timeout.
                        return Self::collect(&mut e, out);
                    }
                }
                None => self.cv.wait(&mut e),
            }
        }
    }
    /// Moves triggered events into `out`; one-shot events are removed once delivered.
    fn collect(e: &mut Vec<Entry>, out: &mut [Kevent]) -> usize {
        let mut n = 0;
        e.retain_mut(|x| {
            if n == out.len() || !x.triggered {
                return true;
            }
            out[n] = x.ev;
            n += 1;
            x.triggered = false;
            x.ev.flags & EV_ONESHOT == 0
        });
        n
    }
}

/// Every queue created (diagnostics: `dump`).
static QUEUES: Mutex<Vec<&'static Equeue>> = Mutex::new(Vec::new());
/// Threads waiting in sceKernelWaitEqueue: (guest thread id, queue handle).
static WAITERS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Logs each event queue, its events (triggered or not) and who waits on it.
pub fn dump() {
    let waiters = WAITERS.lock().clone();
    let mut s = String::from("event queues:");
    for q in QUEUES.lock().iter() {
        let h = *q as *const Equeue as u64;
        let w: Vec<u64> = waiters.iter().filter(|(_, qh)| *qh == h).map(|(t, _)| *t).collect();
        s.push_str(&format!("\n  {h:#x} '{}' waiters {w:?}:", q.name));
        if let Some(e) = q.events.try_lock() {
            for x in e.iter() {
                s.push_str(&format!(" [id {:#x} filter {} {}]", x.ev.ident, x.ev.filter, if x.triggered { "TRIGGERED" } else { "idle" }));
            }
        }
    }
    crate::info!("{s}");
}

pub unsafe fn from_handle<'a>(h: u64) -> Option<&'a Equeue> {
    if h == 0 {
        return None;
    }
    let q = unsafe { &*(h as *const Equeue) };
    if q.magic == EQ_MAGIC { Some(q) } else { None }
}

// ---------------------------------------------------------------------------
// High-resolution timers (EVFILT_HRTIMER): one-shot events, fired by one
// host thread at their deadline. The title's engine waits in its polling
// loops with 100 us timers (an add/wait/delete sequence inlined at ~1,650
// sites), so on the PS4 such a poll costs ~100 us; Windows sleeps wake on a
// 0.5 ms grid (a 100 us sleep takes ~500 us), which made each poll ~5x
// longer and the title's own frame ~17.5 instead of ~8 ms on a fast CPU.
// Precise firing (`precise_timers`): a coarse condvar wait until ~1.5 ms
// before the deadline, then a spin that also notices earlier timers added
// meanwhile.

//
// Most of these polls are locks: whoever finds one taken adds a timer, waits for it, deletes it and tries again. (On the PS4 that is how a thread steps back; the lock itself is free
// after a few microseconds.) So a thread that begins to poll tries again after a fraction of a microsecond, then every 1.3 us (`Poll`), without a timer or a call
// of the system. After some 80 us it gives its core to whoever wants it before each further try (the lock's holder may have been pushed off its own); only what isn't there after
// about a millisecond is waited for by the timer, 100 us at a time as the engine has it. (Until 2026-12-28 the pauses grew to 20 us. In turn within one run, in a place with much going on: 160.1
// frames a second and 8.7 ms for the slowest hundredth of them that way, 162.6 and 8.0 this way.)

/// A thread's polling: the timer it has asked for and not waited for yet, when its last poll ended, how many came right after another.
#[derive(Clone, Copy)]
struct Poll {
    queue: u64,
    ident: u64,
    udata: u64,
    ns: u64,
    ended: u64,
    row: u32,
}
thread_local! {
    static POLL: std::cell::Cell<Poll> = const { std::cell::Cell::new(Poll { queue: 0, ident: 0, udata: 0, ns: 0, ended: 0, row: 0 }) };
}
/// Pauses of the processor before each try (some 40 ns each on this kind of processor): twice as many before each of the first, then as many as this.
const PAUSES: u32 = 32;
/// So many such tries.
const TRIES: usize = 60;
/// So many tries more, each after the core was offered to others and as many pauses as this.
const YIELDS: usize = 40;
const LONG_PAUSE: u32 = 512;
/// Ticks of the processor's clock within which a poll counts as the next try of the one before: some 5 us.
const NEXT: u64 = 20_000;
/// How many polls there were: first tries, further ones by tens, those that offered their core, and those that went to the timer.
pub static POLLS: [std::sync::atomic::AtomicU64; TRIES / 10 + 3] = [const { std::sync::atomic::AtomicU64::new(0) }; TRIES / 10 + 3];

/// Where the game waits by the timer, by the return address and the one above it (`tune hrt_fast 2`; told by the `cpu` command).
pub static LONG: Mutex<std::collections::BTreeMap<Vec<u64>, u64>> = Mutex::new(std::collections::BTreeMap::new());

fn quick_polls() -> bool {
    crate::tune::get(crate::tune::HRT_FAST) != 0
}
#[cfg(target_arch = "x86_64")]
pub fn ticks() -> u64 {
    // SAFETY: every x86-64 processor has it.
    unsafe { core::arch::x86_64::_rdtsc() }
}
#[cfg(not(target_arch = "x86_64"))]
pub fn ticks() -> u64 {
    static T: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    T.get_or_init(Instant::now).elapsed().as_nanos() as u64 * 4
}
/// The thread's next try, if it is one of the short ones: how many pauses.
fn try_again(p: &mut Poll) -> Option<u32> {
    let now = ticks();
    p.row = if now.wrapping_sub(p.ended) < NEXT { p.row + 1 } else { 0 };
    let row = p.row as usize;
    let (i, pauses) = match row {
        0 => (0, Some(PAUSES / 4)),
        r if r < TRIES => (1 + r / 10, Some(if r == 1 { PAUSES / 2 } else { PAUSES })),
        r if r < TRIES + YIELDS => (POLLS.len() - 2, Some(LONG_PAUSE)),
        _ => (POLLS.len() - 1, None),
    };
    POLLS[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if row >= TRIES && pauses.is_some() {
        std::thread::yield_now();
    }
    pauses
}

/// This thread rests for 100 us, by the same timer (`native::locks`).
pub fn nap() {
    thread_local!(static OWN: &'static Equeue = Box::leak(Box::new(Equeue { magic: EQ_MAGIC, name: "naps".into(), events: Mutex::new(Vec::new()), cv: Condvar::new() })));
    let q = OWN.with(|q| *q);
    add_timer(q, q as *const Equeue as u64, 1, 100_000, 0);
    let mut told = [Kevent { ident: 0, filter: 0, flags: 0, fflags: 0, data: 0, udata: 0 }];
    q.wait(&mut told, None);
}

struct Timer {
    at: Instant,
    queue: u64,
    ident: u64,
    timer_gen: u64,
}

static TIMERS: Mutex<Vec<Timer>> = Mutex::new(Vec::new());
static TIMER_CV: Condvar = Condvar::new();
static TIMER_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
/// Timers scheduled so far: a spin toward one deadline ends early when a
/// timer was added meanwhile (it may be due sooner).
static TIMERS_ADDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// HR timers added, their requested time (us) and the timer thread's final
/// spins (us) - the `cpu` report.
pub static HRT_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether timers fire precisely (`tune hrt_spin`): 1 always, 0 never (a
/// sleep: up to ~0.5 ms late), -1 (default) when the frame rate may exceed
/// the game's own 30 fps limit (the 60 fps limit or none) - at 30 fps the
/// title's frame has room for the late polls, and the spin would only cost
/// a core.
fn precise_timers() -> bool {
    match crate::tune::get(crate::tune::HRT_SPIN) {
        0 => false,
        1 => true,
        _ => crate::pacing::frame_cap() != crate::config::FrameCap::Game,
    }
}

/// A one-shot timer of a queue's, for the thread that fires them.
fn add_timer(q: &Equeue, h: u64, ident: u64, ns: u64, udata: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let timer_gen = TIMER_GEN.fetch_add(1, Relaxed);
    HRT_STATS[0].fetch_add(1, Relaxed);
    HRT_STATS[1].fetch_add(ns / 1000, Relaxed);
    q.add_timed(ident, EVFILT_HRTIMER, EV_ONESHOT, udata, timer_gen);
    schedule_timer(h, ident, timer_gen, Instant::now() + Duration::from_nanos(ns));
}

fn schedule_timer(queue: u64, ident: u64, timer_gen: u64, at: Instant) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        std::thread::Builder::new().name("hrtimer".into()).spawn(timer_thread).expect("hrtimer thread");
    });
    TIMERS.lock().push(Timer { at, queue, ident, timer_gen });
    TIMERS_ADDED.fetch_add(1, std::sync::atomic::Ordering::Release);
    TIMER_CV.notify_one();
}

fn timer_thread() {
    use std::sync::atomic::Ordering;
    crate::log::set_thread_name("hrtimer");
    crate::thread::raise_priority();
    let mut g = TIMERS.lock();
    loop {
        let now = Instant::now();
        if g.iter().any(|t| t.at <= now) {
            let (due, rest): (Vec<Timer>, Vec<Timer>) = std::mem::take(&mut *g).into_iter().partition(|t| t.at <= now);
            *g = rest;
            drop(g);
            for t in due {
                if let Some(q) = unsafe { from_handle(t.queue) } {
                    q.fire_timer(t.ident, t.timer_gen);
                }
            }
            g = TIMERS.lock();
            continue;
        }
        match g.iter().map(|t| t.at).min() {
            None => TIMER_CV.wait(&mut g),
            Some(at) => {
                let rem = at - now;
                if precise_timers() {
                    // (A condvar wait overshoots by up to ~1 ms: it ends
                    // 1.5 ms early, and the spin takes the rest.)
                    if rem > Duration::from_millis(2) {
                        TIMER_CV.wait_for(&mut g, rem - Duration::from_micros(1500));
                        continue;
                    }
                    let added = TIMERS_ADDED.load(Ordering::Acquire);
                    drop(g);
                    let t0 = Instant::now();
                    crate::thread::spin_until(rem, || TIMERS_ADDED.load(Ordering::Relaxed) != added);
                    HRT_STATS[2].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                    g = TIMERS.lock();
                } else if rem > Duration::from_micros(1500) {
                    TIMER_CV.wait_for(&mut g, rem - Duration::from_millis(1));
                } else {
                    drop(g);
                    std::thread::sleep(rem);
                    g = TIMERS.lock();
                }
            }
        }
    }
}

sysv! {
    fn sceKernelCreateEqueue(out: *mut u64, name: *const u8) -> i32 {
        if out.is_null() { return sce(EINVAL); }
        let q: &'static Equeue = Box::leak(Box::new(Equeue { magic: EQ_MAGIC, name: cstr(name).to_string(), events: Mutex::new(Vec::new()), cv: Condvar::new() }));
        QUEUES.lock().push(q);
        *out = q as *const _ as u64;
        crate::debug!("equeue '{}' created {:#x}", q.name, *out);
        0
    }
    fn sceKernelDeleteEqueue(h: u64) -> i32 { if from_handle(h).is_some() { 0 } else { sce(EBADF) } }
    fn sceKernelWaitEqueue(h: u64, ev: *mut Kevent, num: i32, out: *mut i32, timeout: *const u32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if ev.is_null() || num < 1 { return sce(EINVAL); }
        let mut p = POLL.get();
        if p.queue == h {
            // (Its own timer, which nothing else knows of.)
            let pauses = try_again(&mut p);
            p.queue = 0;
            if let Some(n) = pauses {
                for _ in 0..n { std::hint::spin_loop(); }
                *ev = Kevent { ident: p.ident, filter: EVFILT_HRTIMER, flags: EV_ONESHOT, fflags: 0, data: 1, udata: p.udata };
                if !out.is_null() { *out = 1; }
                p.ended = ticks();
                POLL.set(p);
                return 0;
            }
            POLL.set(p);
            if crate::tune::get(crate::tune::HRT_FAST) == 2 { *LONG.lock().entry(crate::native::patch::callers(3)).or_default() += 1; }
            add_timer(q, h, p.ident, p.ns, p.udata);
        }
        let deadline = if timeout.is_null() { None } else { Some(Instant::now() + Duration::from_micros(*timeout as u64)) };
        let buf = std::slice::from_raw_parts_mut(ev, num as usize);
        let me = crate::thread::current().map_or(0, |t| t.id);
        WAITERS.lock().push((me, h));
        let n = q.wait(buf, deadline);
        {
            let mut w = WAITERS.lock();
            if let Some(i) = w.iter().position(|&(t, qh)| t == me && qh == h) { w.swap_remove(i); }
        }
        if !out.is_null() { *out = n as i32; }
        // (The next poll goes on from this one.)
        let mut p = POLL.get();
        p.ended = ticks();
        POLL.set(p);
        if n == 0 { sce(ETIMEDOUT) } else { 0 }
    }
    fn sceKernelAddUserEvent(h: u64, id: i32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        q.add(id as u64, EVFILT_USER, 0, 0);
        0
    }
    fn sceKernelAddUserEventEdge(h: u64, id: i32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        q.add(id as u64, EVFILT_USER, EV_CLEAR, 0);
        0
    }
    fn sceKernelTriggerUserEvent(h: u64, id: i32, udata: u64) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if q.trigger(id as u64, EVFILT_USER, None, Some(udata)) { 0 } else { sce(ENOENT) }
    }
    fn sceKernelDeleteUserEvent(h: u64, id: i32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if q.remove(id as u64, EVFILT_USER) { 0 } else { sce(ENOENT) }
    }
    /// One-shot timer firing `ts` (relative timespec) from now.
    fn sceKernelAddHRTimerEvent(h: u64, id: i32, ts: *const i64, udata: u64) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        if ts.is_null() { return sce(EINVAL); }
        let (sec, nsec) = (*ts, *ts.add(1));
        if sec < 0 || !(0..1_000_000_000).contains(&nsec) { return sce(EINVAL); }
        let ns = sec as u64 * 1_000_000_000 + nsec as u64;
        let mut p = POLL.get();
        // (A second one before the first was waited for isn't a poll.)
        if quick_polls() && ns <= 200_000 && p.queue == 0 && !q.has(id as u64, EVFILT_HRTIMER) {
            (p.queue, p.ident, p.udata, p.ns) = (h, id as u64, udata, ns);
            POLL.set(p);
            return 0;
        }
        if p.queue != 0 {
            if let Some(o) = from_handle(p.queue) { add_timer(o, p.queue, p.ident, p.ns, p.udata); }
            p.queue = 0;
            POLL.set(p);
        }
        add_timer(q, h, id as u64, ns, udata);
        0
    }
    fn sceKernelDeleteHRTimerEvent(h: u64, id: i32) -> i32 {
        let Some(q) = from_handle(h) else { return sce(EBADF) };
        let mut p = POLL.get();
        if p.queue == h && p.ident == id as u64 {
            p.queue = 0;
            POLL.set(p);
            return 0;
        }
        if q.remove(id as u64, EVFILT_HRTIMER) { 0 } else { sce(ENOENT) }
    }
    fn sceKernelGetEventId(ev: *const Kevent) -> u64 { (*ev).ident }
    fn sceKernelGetEventFilter(ev: *const Kevent) -> i32 { (*ev).filter as i32 }
    fn sceKernelGetEventData(ev: *const Kevent) -> u64 { (*ev).data }
    fn sceKernelGetEventUserData(ev: *const Kevent) -> u64 { (*ev).udata }
    fn sceKernelGetEventFflags(ev: *const Kevent) -> u32 { (*ev).fflags }
    fn sceKernelGetEventError(ev: *const Kevent) -> i32 { 0 }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libkernel", [
        sceKernelCreateEqueue, sceKernelDeleteEqueue, sceKernelWaitEqueue, sceKernelAddUserEvent,
        sceKernelAddUserEventEdge, sceKernelTriggerUserEvent, sceKernelDeleteUserEvent, sceKernelGetEventId,
        sceKernelGetEventFilter, sceKernelGetEventData, sceKernelGetEventUserData, sceKernelGetEventFflags,
        sceKernelGetEventError, sceKernelAddHRTimerEvent, sceKernelDeleteHRTimerEvent,
    ]);
}
