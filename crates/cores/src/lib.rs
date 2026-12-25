//! Which of the processor's cores the program runs on.
//!
//! Some threads of a game hand a frame's work to one another all the time, and how fast that goes depends on where they run: two on one
//! core (as most cores run two threads) get in each other's way, and what one wrote reaches another many times as slowly across the halves
//! of a processor that have a cache each. Systems spread them over everything there is. So the program gets a home (`choose`): the cores
//! that share one cache, if there are enough of them. Threads of the port that work beside the game's (`Side::Beside`) may
//! go to the other half, those whose work can wait (`Side::Away`) stay out of the home.
//!
//! On Windows this is said as a wish ("CPU sets", made for this), which the system may go beyond; on Linux it is each thread's own setting;
//! on macOS there is none. From another port (`crates/sys/src/cores.rs`, 2026-12-25; `docs/PROVENANCE.md`), which has it from another port's.

use std::sync::Mutex;

/// A thread that a core can run at once.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Place {
    /// What the system calls it.
    id: u32,
    /// Its number, its core's, its largest cache's and how much that holds.
    number: u32,
    core: u32,
    cache: u32,
    size: u64,
    /// The higher, the faster (processors with two kinds of cores).
    class: u8,
    /// Among those alike: the higher, the faster the maker says this one gets (0: not known).
    rank: u8,
}

/// Where a thread belongs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// The one thread all others wait for.
    First,
    /// With the game's own threads (what a thread is that says nothing).
    Home,
    /// It takes over what the game's threads made, and works on it for a while.
    Beside,
    /// Its work can wait.
    Away,
}
/// How the threads are laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// As the system likes.
    All,
    /// Everything but what can wait at home.
    Home,
    /// The game's threads at home, the port's beside them on the other cores.
    Split,
    /// The first thread on a core of its own, the game's others on the cores that share a cache with it, the port's beside them on the rest.
    Near,
    /// All of the game's threads on the cores that share a cache, both threads of each core, the port's beside them on the rest.
    Half,
    /// As `Near`, but one thread a core for the game's others too: no two of its threads share a core.
    Lone,
    /// As `Split`, on the cores the maker ranks highest.
    Fast,
}
impl Plan {
    pub fn by_name(s: &str) -> Option<Plan> {
        Some(match s {
            "all" => Plan::All,
            "home" => Plan::Home,
            "split" => Plan::Split,
            "near" => Plan::Near,
            "half" => Plan::Half,
            "lone" => Plan::Lone,
            "fast" => Plan::Fast,
            _ => return None,
        })
    }
}

/// Fewer cores than this are no home.
const ENOUGH: usize = 6;

/// The places of the home. None: there are too few cores to leave any out.
fn choose(all: &[Place]) -> Option<Vec<Place>> {
    let best = all.iter().map(|p| p.class).max()?;
    // One of each core, the first.
    let mut one: Vec<Place> = all.iter().filter(|p| p.class == best).copied().collect();
    one.sort_by_key(|p| p.number);
    let mut seen = Vec::new();
    one.retain(|p| !seen.contains(&p.core) && { seen.push(p.core); true });
    let mut caches: Vec<u32> = one.iter().map(|p| p.cache).collect();
    caches.sort_unstable();
    caches.dedup();
    // Of several halves the one with the most cache; else the last: other programs are mostly found on the first.
    let half = |c: u32| -> Vec<Place> { one.iter().filter(|p| p.cache == c).copied().collect() };
    let home = caches.iter().map(|c| half(*c)).filter(|h| h.len() >= ENOUGH).max_by_key(|h| h[0].size).unwrap_or_else(|| one.clone());
    (home.len() >= ENOUGH && home.len() < all.len()).then_some(home)
}

/// Who runs where when the first thread has a core of its own: its places, those of the game's other threads, those of the port's threads beside them (none: with the game's).
struct Near {
    first: Vec<Place>,
    home: Vec<Place>,
    rest: Vec<Place>,
}
/// How many cores beside the first thread's its helpers need.
const BESIDE: usize = 5;
/// The first thread's core is the fastest that has the most cache, but not the very first, which the system uses for itself. None: too few cores to give one away.
fn near(all: &[Place]) -> Option<Near> {
    let cores = |l: &[Place]| l.iter().map(|p| p.core).collect::<std::collections::BTreeSet<_>>().len();
    if cores(all) <= BESIDE {
        return None;
    }
    let first = all.iter().min_by_key(|p| p.number)?.core;
    let best = all.iter().filter(|p| p.core != first).max_by_key(|p| (p.class, p.size, p.rank, std::cmp::Reverse(p.number)))?;
    let of = |f: &dyn Fn(&Place) -> bool| all.iter().filter(|p| p.core != best.core && f(p)).copied().collect::<Vec<_>>();
    let mut home = of(&|p| p.cache == best.cache);
    if cores(&home) < BESIDE {
        home = of(&|_| true);
    }
    let rest = of(&|p| !home.contains(p));
    Some(Near { first: all.iter().filter(|p| p.core == best.core).copied().collect(), home, rest })
}

/// The first place of each core.
fn one_each(l: &[Place]) -> Vec<Place> {
    let mut l = l.to_vec();
    l.sort_by_key(|p| p.number);
    let mut seen = Vec::new();
    l.retain(|p| !seen.contains(&p.core) && { seen.push(p.core); true });
    l
}

struct State {
    plan: Plan,
    home: Vec<u32>,
    rest: Vec<u32>,
    first: Vec<u32>,
    /// The threads that said where they belong, by the system's names for them.
    said: Vec<(own::Thread, Side)>,
}
static STATE: Mutex<State> = Mutex::new(State { plan: Plan::All, home: Vec::new(), rest: Vec::new(), first: Vec::new(), said: Vec::new() });

impl State {
    fn places(&self, side: Side) -> &[u32] {
        match (self.plan, side) {
            (Plan::Near | Plan::Lone, Side::First) => &self.first,
            (Plan::All, _) | (_, Side::Home | Side::First) | (Plan::Home, Side::Beside) => &[],
            _ => &self.rest,
        }
    }
}

/// The places this program may run on, where it was held to fewer than there are (`hold`).
static HELD: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
/// How many threads run at once here.
pub fn count() -> usize {
    HELD.get().map(Vec::len).unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()))
}
/// So many cores of the last half (or of all, where it has fewer), so many threads each.
fn few(all: &[Place], cores: usize, threads: usize) -> Vec<Place> {
    let last = all.iter().map(|p| p.cache).max();
    let mut half: Vec<Place> = all.iter().filter(|p| Some(p.cache) == last).copied().collect();
    let count = |l: &[Place]| l.iter().map(|p| p.core).collect::<std::collections::BTreeSet<_>>().len();
    if count(&half) < cores {
        half = all.to_vec();
    }
    half.sort_by_key(|p| p.number);
    let mut seen: Vec<(u32, usize)> = Vec::new();
    half.retain(|p| match seen.iter_mut().find(|s| s.0 == p.core) {
        Some(s) => {
            s.1 += 1;
            s.1 <= threads
        }
        None => seen.len() < cores && {
            seen.push((p.core, 1));
            true
        },
    });
    half
}
/// For tests, before any other thread begins: the program runs on so many cores alone, as if the processor had no more. `halves`: so many of each half.
pub fn hold(cores: usize, threads: usize, halves: bool) -> String {
    let all = own::places();
    let mut caches: Vec<u32> = all.iter().map(|p| p.cache).collect();
    caches.sort_unstable();
    caches.dedup();
    let of = |c: u32| all.iter().filter(|p| p.cache == c).copied().collect::<Vec<_>>();
    let l = if halves { caches.iter().flat_map(|c| few(&of(*c), cores, threads)).collect() } else { few(&all, cores, threads) };
    let l: Vec<u32> = l.iter().map(|p| p.number).collect();
    if l.is_empty() || !own::hold(&l) {
        return "the program can't be held to some cores".into();
    }
    let told = format!("held to the processor's places {l:?}");
    let _ = HELD.set(l);
    told
}

/// Lays the program's threads out; what became of it, in words.
pub fn settle(plan: Plan) -> String {
    let all: Vec<Place> = own::places().into_iter().filter(|p| HELD.get().is_none_or(|h| h.contains(&p.number))).collect();
    let l = match plan {
        Plan::All => None,
        Plan::Home | Plan::Split => choose(&all).map(|home| Near { first: Vec::new(), rest: all.iter().filter(|p| !home.contains(p)).copied().collect(), home }),
        Plan::Near => near(&all),
        Plan::Lone => near(&all).filter(|n| !n.rest.is_empty()).map(|n| Near { home: one_each(&n.home), ..n }),
        Plan::Fast => near(&all).filter(|n| !n.rest.is_empty()).map(|n| Near { home: one_each(&n.first.into_iter().chain(n.home).collect::<Vec<_>>()), first: Vec::new(), rest: n.rest }),
        // (The first thread's core with the others'.)
        Plan::Half => near(&all).filter(|n| !n.rest.is_empty()).map(|n| Near { home: n.first.into_iter().chain(n.home).collect(), first: Vec::new(), rest: n.rest }),
    };
    let mut s = STATE.lock().unwrap();
    s.plan = if l.is_some() { plan } else { Plan::All };
    let Near { first, home, rest } = l.unwrap_or(Near { first: Vec::new(), home: Vec::new(), rest: Vec::new() });
    let ids = |l: &[Place]| l.iter().map(|p| p.id).collect::<Vec<u32>>();
    (s.first, s.home, s.rest) = (ids(&first), ids(&home), ids(&rest));
    let said: Vec<own::Thread> = s.said.iter().map(|t| t.0).collect();
    own::program(&s.home, &said);
    for (t, side) in &s.said {
        own::thread(*t, s.places(*side), &s.home);
    }
    let numbers = |l: &[Place]| l.iter().map(|p| p.number).collect::<Vec<_>>();
    match s.plan {
        Plan::All => format!("the processor's {} places are left to the system", all.len()),
        Plan::Near | Plan::Lone if rest.is_empty() => format!("the first thread has the processor's places {:?} to itself, all else runs on {:?}", numbers(&first), numbers(&home)),
        Plan::Near | Plan::Lone => format!("the first thread has the processor's places {:?} to itself, the game's others run on {:?}, the port's own on {:?}", numbers(&first), numbers(&home), numbers(&rest)),
        p => format!("the game on {} of the processor's {} places: {:?}{}", home.len(), all.len(), numbers(&home), if p == Plan::Home { "" } else { ", the port's own threads on the others" }),
    }
}
/// The calling thread says where it belongs.
pub fn mine(side: Side) {
    let mut s = STATE.lock().unwrap();
    let t = own::this_thread();
    s.said.retain(|x| x.0 != t);
    s.said.push((t, side));
    own::thread(t, s.places(side), &s.home);
    drop(s);
    if side == Side::First && own::INHERITED {
        // (Threads that say nothing get their maker's places there, and this one makes many: they are sent home as they come.)
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            let look = || {
                mine(Side::Away);
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    let s = STATE.lock().unwrap();
                    if s.plan == Plan::Near {
                        let said: Vec<own::Thread> = s.said.iter().map(|t| t.0).collect();
                        own::program(&s.home, &said);
                    }
                }
            };
            drop(std::thread::Builder::new().name("cores".into()).spawn(look));
        });
    }
}

#[cfg(windows)]
mod own {
    use super::Place;
    use windows_sys::Win32::System::SystemInformation::*;
    use windows_sys::Win32::System::Threading::*;

    /// A thread's number.
    pub type Thread = u32;
    /// Whether a new thread gets the places of the one that starts it.
    pub const INHERITED: bool = false;

    /// How much the largest cache of each logical processor holds.
    fn caches() -> Vec<(usize, u64)> {
        let mut l = Vec::new();
        // SAFETY: the buffer is as large as Windows says it has to be, and read record by record as it lays them out.
        unsafe {
            let mut n = 0;
            GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut n);
            let mut b = vec![0u64; (n as usize).div_ceil(8)];
            if GetLogicalProcessorInformationEx(RelationCache, b.as_mut_ptr() as _, &mut n) == 0 {
                return l;
            }
            let mut at = 0;
            while at < n as usize {
                let r = &*((b.as_ptr() as *const u8).add(at) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX);
                let c = &r.Anonymous.Cache;
                if c.Level == 3 {
                    l.push((c.Anonymous.GroupMask.Mask, c.CacheSize as u64));
                }
                at += r.Size.max(1) as usize;
            }
        }
        l
    }
    pub fn places() -> Vec<Place> {
        let caches = caches();
        let mut l = Vec::new();
        // SAFETY: as above.
        unsafe {
            let mut n = 0;
            GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut n, GetCurrentProcess(), 0);
            let mut b = vec![0u64; (n as usize).div_ceil(8)];
            if n == 0 || GetSystemCpuSetInformation(b.as_mut_ptr() as _, n, &mut n, GetCurrentProcess(), 0) == 0 {
                return l;
            }
            let mut at = 0;
            while at < n as usize {
                let r = &*((b.as_ptr() as *const u8).add(at) as *const SYSTEM_CPU_SET_INFORMATION);
                let c = &r.Anonymous.CpuSet;
                // (Past 64 of them there is a second group: the game stays in the first.)
                if r.Type == CpuSetInformation && c.Group == 0 {
                    let number = c.LogicalProcessorIndex as u32;
                    let size = caches.iter().find(|(m, _)| m >> number & 1 != 0).map_or(0, |c| c.1);
                    // SAFETY: every bit pattern is one of its numbers.
                    let rank = c.Anonymous2.SchedulingClass;
                    l.push(Place { id: c.Id, number, core: c.CoreIndex as u32, cache: c.LastLevelCacheIndex as u32, size, class: c.EfficiencyClass, rank });
                }
                at += r.Size.max(1) as usize;
            }
        }
        l
    }
    pub fn this_thread() -> Thread {
        // SAFETY: only asks.
        unsafe { GetCurrentThreadId() }
    }
    pub fn hold(numbers: &[u32]) -> bool {
        // SAFETY: this program's own setting.
        unsafe { SetProcessAffinityMask(GetCurrentProcess(), numbers.iter().fold(0usize, |m, n| m | 1 << n)) != 0 }
    }
    /// All threads that say nothing.
    pub fn program(ids: &[u32], _said: &[Thread]) {
        // SAFETY: this program's own setting; none: it has no wish any more.
        unsafe { SetProcessDefaultCpuSets(GetCurrentProcess(), if ids.is_empty() { std::ptr::null() } else { ids.as_ptr() }, ids.len() as u32) };
    }
    /// One thread: `ids`, none: as the program.
    pub fn thread(t: Thread, ids: &[u32], _program: &[u32]) {
        // SAFETY: a thread of this program (one that has ended isn't opened).
        unsafe {
            let h = OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, t);
            if !h.is_null() {
                SetThreadSelectedCpuSets(h, if ids.is_empty() { std::ptr::null() } else { ids.as_ptr() }, ids.len() as u32);
                windows_sys::Win32::Foundation::CloseHandle(h);
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod own {
    use super::Place;

    pub type Thread = i32;
    pub const INHERITED: bool = true;

    /// The numbers of a list like `0-5,12-17`.
    fn numbers(s: &str) -> Vec<u32> {
        s.trim().split(',').filter_map(|r| { let (a, b) = r.split_once('-').unwrap_or((r, r)); Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)) }).flat_map(|(a, b)| a..=b).collect()
    }
    pub fn places() -> Vec<Place> {
        let read = |n: u32, what: &str| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{n}/{what}")).unwrap_or_default();
        let fast = |n: u32| read(n, "cpufreq/cpuinfo_max_freq").trim().parse::<u64>().unwrap_or(0);
        let online = numbers(&std::fs::read_to_string("/sys/devices/system/cpu/online").unwrap_or_default());
        let most = online.iter().map(|n| fast(*n)).max().unwrap_or(0);
        online
            .iter()
            .map(|&n| {
                let first = |s: String| numbers(&s).first().copied().unwrap_or(n);
                let size = read(n, "cache/index3/size").trim().trim_end_matches('K').parse::<u64>().unwrap_or(0) << 10;
                // (Slow cores beside fast ones reach a good deal less.)
                Place { id: n, number: n, core: first(read(n, "topology/thread_siblings_list")), cache: first(read(n, "cache/index3/shared_cpu_list")), size, class: (fast(n) * 10 >= most * 8) as u8, rank: 0 }
            })
            .collect()
    }
    pub fn this_thread() -> Thread {
        // SAFETY: only asks.
        unsafe { libc::syscall(libc::SYS_gettid) as i32 }
    }
    fn set(t: Thread, ids: &[u32]) {
        // SAFETY: a set as large as the system's; a thread that has ended isn't found.
        unsafe {
            let mut s: libc::cpu_set_t = std::mem::zeroed();
            ids.iter().filter(|i| (**i as usize) < 8 * size_of::<libc::cpu_set_t>()).for_each(|i| libc::CPU_SET(*i as usize, &mut s));
            libc::sched_setaffinity(t, size_of::<libc::cpu_set_t>(), &s);
        }
    }
    pub fn hold(numbers: &[u32]) -> bool {
        program(numbers, &[]);
        true
    }
    fn every() -> Vec<u32> {
        numbers(&std::fs::read_to_string("/sys/devices/system/cpu/online").unwrap_or_default())
    }
    /// All threads there are but those that said something (new ones do as the one that starts them).
    pub fn program(ids: &[u32], said: &[Thread]) {
        let ids = if ids.is_empty() { every() } else { ids.to_vec() };
        for t in std::fs::read_dir("/proc/self/task").into_iter().flatten().flatten().filter_map(|e| e.file_name().to_str()?.parse::<i32>().ok()).filter(|t| !said.contains(t)) {
            set(t, &ids);
        }
    }
    pub fn thread(t: Thread, ids: &[u32], program: &[u32]) {
        if !ids.is_empty() {
            set(t, ids);
        } else if !program.is_empty() {
            set(t, program);
        } else {
            set(t, &every());
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod own {
    pub type Thread = u32;
    pub const INHERITED: bool = false;
    pub fn places() -> Vec<super::Place> {
        Vec::new()
    }
    pub fn this_thread() -> Thread {
        0
    }
    pub fn hold(_: &[u32]) -> bool {
        false
    }
    pub fn program(_: &[u32], _: &[Thread]) {}
    pub fn thread(_: Thread, _: &[u32], _: &[u32]) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Cores of `threads` places each, `per` of them to a cache.
    fn cpu(cores: u32, threads: u32, per: u32, class: u8, from: u32) -> Vec<Place> {
        (0..cores * threads).map(|i| Place { id: 256 + from + i, number: from + i, core: from + i / threads * threads, cache: from + i / threads / per, size: 32 << 20, class, rank: 0 }).collect()
    }
    fn numbers(l: &[Place]) -> Option<Vec<u32>> {
        choose(l).map(|h| h.iter().map(|p| p.number).collect())
    }

    #[test]
    fn one_half_one_thread_a_core() {
        // Two halves of six: the second, as the first is everybody's.
        assert_eq!(numbers(&cpu(12, 2, 6, 0, 0)), Some(vec![12, 14, 16, 18, 20, 22]));
        // The first has three times the cache.
        let mut l = cpu(16, 2, 8, 0, 0);
        l[..16].iter_mut().for_each(|p| p.size *= 3);
        assert_eq!(numbers(&l), Some(vec![0, 2, 4, 6, 8, 10, 12, 14]));
        // One half only, two threads a core.
        assert_eq!(numbers(&cpu(6, 2, 6, 0, 0)), Some(vec![0, 2, 4, 6, 8, 10]));
        // Eight fast cores and sixteen others: the fast ones.
        let mut l = cpu(8, 2, 8, 1, 0);
        l.extend(cpu(16, 1, 16, 0, 16).into_iter().map(|p| Place { cache: 0, ..p }));
        assert_eq!(numbers(&l), Some(vec![0, 2, 4, 6, 8, 10, 12, 14]));
    }
    #[test]
    fn a_core_for_one() {
        let laid = |l: &[Place]| near(l).map(|n| [n.first, n.home, n.rest].map(|l| l.iter().map(|p| p.number).collect::<Vec<_>>()));
        let all = |r: std::ops::Range<u32>| r.collect::<Vec<_>>();
        // Two halves of six: a core of the half the maker ranks higher, but not the first; its helpers beside it, the port's own on the other half.
        let mut l = cpu(12, 2, 6, 0, 0);
        l.iter_mut().for_each(|p| p.rank = if p.number < 4 { 10 } else { 5 });
        assert_eq!(laid(&l), Some([vec![2, 3], [all(0..2), all(4..12)].concat(), all(12..24)]));
        // More cache counts for more than a higher rank.
        l[12..].iter_mut().for_each(|p| p.size *= 3);
        assert_eq!(laid(&l), Some([vec![12, 13], all(14..24), all(0..12)]));
        // One half, or halves too small for the helpers: everybody else on what is left.
        assert_eq!(laid(&cpu(6, 2, 6, 0, 0)), Some([vec![2, 3], [all(0..2), all(4..12)].concat(), vec![]]));
        assert_eq!(laid(&cpu(8, 2, 4, 0, 0)), Some([vec![2, 3], [all(0..2), all(4..16)].concat(), vec![]]));
        // Fast cores and others: a fast one.
        let mut l = cpu(8, 1, 8, 0, 0);
        l.extend(cpu(6, 2, 6, 1, 8).into_iter().map(|p| Place { cache: 0, ..p }));
        assert_eq!(laid(&l), Some([vec![8, 9], [all(0..8), all(10..20)].concat(), vec![]]));
        // Too few to give one away.
        assert_eq!(laid(&cpu(4, 2, 4, 0, 0)), None);
    }
    #[test]
    fn held_to_a_few() {
        let l = |c, t| few(&cpu(12, 2, 6, 0, 0), c, t).iter().map(|p| p.number).collect::<Vec<_>>();
        assert_eq!(l(4, 2), [12, 13, 14, 15, 16, 17, 18, 19]);
        assert_eq!(l(4, 1), [12, 14, 16, 18]);
        assert_eq!(l(8, 1), [0, 2, 4, 6, 8, 10, 12, 14]);
    }
    #[test]
    fn small_processors_are_left_alone() {
        assert_eq!(numbers(&cpu(4, 2, 4, 0, 0)), None);
        assert_eq!(numbers(&cpu(6, 1, 6, 0, 0)), None);
        assert_eq!(numbers(&[]), None);
    }
}
