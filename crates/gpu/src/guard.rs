//! Compiling so that a driver's crash ends neither the game nor its next start. (From another port, `crates/gpu/src/guard.rs`, bf87845, which has it from their ports of another port, Shadow of the
//! Colossus and another port; the owner's own work.)
//!
//! Drivers crash in their compilers now and then (a player of that port had an RX 6700 XT whose driver did in about one pipeline of a thousand, a
//! write through a null pointer deep inside; NVIDIA's own have been seen to). Two things are done about it:
//!
//! **The thread is sent back** (`call`). Before the driver is asked, the registers a callee keeps are saved and where to go on is
//! noted (`Point`). A fault inside the driver that nothing handles reaches the program's last handler, which puts the
//! thread there (`armed`): the call returns None, and the one pipeline is missing instead of the whole game. The driver's
//! frames below are given up with what they held, a lock perhaps: whoever runs the game watches for that (`DONE`, `RECOVERED`).
//!
//! **What crashed it is left out next time** (`Guard`). Each compile leaves its key in a small file while it runs. What a program
//! that died left there is suspected, and compiled with nothing beside it the next time: should the program die again, it was that
//! one. It isn't asked for any more, by that driver.

use std::cell::Cell;
use std::collections::HashSet;
#[cfg(windows)]
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Where a guarded call goes on after a fault nothing took: its stack pointer and the address of its way out.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub sp: u64,
    pub ip: u64,
}

/// Guarded calls under way, and those that ended, one way or the other.
pub static ACTIVE: AtomicU64 = AtomicU64::new(0);
pub static DONE: AtomicU64 = AtomicU64::new(0);
/// How many were sent back.
pub static RECOVERED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static AT: Cell<*const Point> = const { Cell::new(std::ptr::null()) };
    static WHY: Cell<(u32, u64)> = const { Cell::new((0, 0)) };
}

/// Where this thread goes on should the driver fault now; None: it isn't in a guarded call.
pub fn armed() -> Option<Point> {
    let p = AT.try_with(|a| a.get()).unwrap_or(std::ptr::null());
    // SAFETY: it lies in `call`'s frame as long as the thread is inside.
    (!p.is_null()).then(|| unsafe { *p }).filter(|p| p.sp != 0 && p.ip != 0)
}

/// The last handler sent this thread back from fault `code` at `address`.
pub fn note_taken(code: u32, address: u64) {
    let _ = WHY.try_with(|w| w.set((code, address)));
}
/// For the program's last handler: where a thread that faulted goes on, its stack pointer and the address; None: nobody waits for it there.
pub fn way_back(code: u32, address: u64) -> Option<(u64, u64)> {
    let p = armed()?;
    note_taken(code, address);
    Some((p.sp, p.ip))
}

/// The fault the last guarded call of this thread came back from: its code, its address.
pub fn taken() -> (u32, u64) {
    WHY.try_with(|w| w.get()).unwrap_or_default()
}

#[cfg(all(windows, target_arch = "x86_64"))]
std::arch::global_asm!(
    ".text",
    ".globl gpu_guard_call",
    ".def gpu_guard_call",
    ".scl 2",
    ".type 32",
    ".endef",
    ".p2align 4",
    "gpu_guard_call:",
    ".seh_proc gpu_guard_call",
    "push rbp",
    ".seh_pushreg rbp",
    "push rbx",
    ".seh_pushreg rbx",
    "push rdi",
    ".seh_pushreg rdi",
    "push rsi",
    ".seh_pushreg rsi",
    "push r12",
    ".seh_pushreg r12",
    "push r13",
    ".seh_pushreg r13",
    "push r14",
    ".seh_pushreg r14",
    "push r15",
    ".seh_pushreg r15",
    "sub rsp, 216",
    ".seh_stackalloc 216",
    "movaps xmmword ptr [rsp + 32], xmm6",
    ".seh_savexmm xmm6, 32",
    "movaps xmmword ptr [rsp + 48], xmm7",
    ".seh_savexmm xmm7, 48",
    "movaps xmmword ptr [rsp + 64], xmm8",
    ".seh_savexmm xmm8, 64",
    "movaps xmmword ptr [rsp + 80], xmm9",
    ".seh_savexmm xmm9, 80",
    "movaps xmmword ptr [rsp + 96], xmm10",
    ".seh_savexmm xmm10, 96",
    "movaps xmmword ptr [rsp + 112], xmm11",
    ".seh_savexmm xmm11, 112",
    "movaps xmmword ptr [rsp + 128], xmm12",
    ".seh_savexmm xmm12, 128",
    "movaps xmmword ptr [rsp + 144], xmm13",
    ".seh_savexmm xmm13, 144",
    "movaps xmmword ptr [rsp + 160], xmm14",
    ".seh_savexmm xmm14, 160",
    "movaps xmmword ptr [rsp + 176], xmm15",
    ".seh_savexmm xmm15, 176",
    ".seh_endprologue",
    "stmxcsr dword ptr [rsp + 192]",
    "fnstcw word ptr [rsp + 196]",
    "mov qword ptr [rcx], rsp",
    "lea rax, [rip + .Lgpu_guard_back]",
    "mov qword ptr [rcx + 8], rax",
    "mov rax, rdx",
    "mov rcx, r8",
    "call rax",
    "xor eax, eax",
    ".Lgpu_guard_out:",
    "movaps xmm6, xmmword ptr [rsp + 32]",
    "movaps xmm7, xmmword ptr [rsp + 48]",
    "movaps xmm8, xmmword ptr [rsp + 64]",
    "movaps xmm9, xmmword ptr [rsp + 80]",
    "movaps xmm10, xmmword ptr [rsp + 96]",
    "movaps xmm11, xmmword ptr [rsp + 112]",
    "movaps xmm12, xmmword ptr [rsp + 128]",
    "movaps xmm13, xmmword ptr [rsp + 144]",
    "movaps xmm14, xmmword ptr [rsp + 160]",
    "movaps xmm15, xmmword ptr [rsp + 176]",
    "add rsp, 216",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rsi",
    "pop rdi",
    "pop rbx",
    "pop rbp",
    "ret",
    // (Come back to with the stack pointer of `Point::sp`: the floating point state as it was, the direction flag clear, 1 told.)
    ".Lgpu_guard_back:",
    "cld",
    "fninit",
    "fldcw word ptr [rsp + 196]",
    "ldmxcsr dword ptr [rsp + 192]",
    "mov eax, 1",
    "jmp .Lgpu_guard_out",
    ".seh_endproc",
);

#[cfg(all(windows, target_arch = "x86_64"))]
unsafe extern "C" {
    fn gpu_guard_call(p: *mut Point, f: unsafe extern "C" fn(*mut c_void), data: *mut c_void) -> u32;
}

/// `f`, from which the thread comes back even if the driver faults in it: None then. (Where nothing sends threads back, on systems
/// without that part, it simply runs.)
pub fn call<R>(f: impl FnOnce() -> R) -> Option<R> {
    #[cfg(all(windows, target_arch = "x86_64"))]
    {
        // The closure, then a panic it raised (carried across the frame no unwinding may cross).
        type Slot<F> = (Option<F>, Option<Box<dyn std::any::Any + Send>>);
        unsafe extern "C" fn run<F: FnOnce()>(data: *mut c_void) {
            // SAFETY: `call`'s own slot, alive through the call.
            let slot = unsafe { &mut *(data as *mut Slot<F>) };
            if let Some(f) = slot.0.take()
                && let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
            {
                slot.1 = Some(p);
            }
        }
        fn runner<F: FnOnce()>(_: &Slot<F>) -> unsafe extern "C" fn(*mut c_void) {
            run::<F>
        }
        if !AT.with(|a| a.get()).is_null() {
            return Some(f());
        }
        let mut p = Point { sp: 0, ip: 0 };
        let mut out: Option<R> = None;
        let mut slot: Slot<_> = (Some(|| out = Some(f())), None);
        let go = runner(&slot);
        let at = &raw mut p;
        AT.with(|a| a.set(at));
        ACTIVE.fetch_add(1, Relaxed);
        // SAFETY: the point and the slot live through the call, and `go` is made for that slot.
        let back = unsafe { gpu_guard_call(at, go, &raw mut slot as *mut c_void) };
        AT.with(|a| a.set(std::ptr::null()));
        ACTIVE.fetch_sub(1, Relaxed);
        DONE.fetch_add(1, Relaxed);
        if back != 0 {
            RECOVERED.fetch_add(1, Relaxed);
            return None;
        }
        if let Some(p) = slot.1.take() {
            std::panic::resume_unwind(p);
        }
        out
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    {
        Some(f())
    }
}

/// Faults as a driver's compiler would, inside a library of the system's (tests: `GPU_BREAK_COMPILE=<n>`, one key in n).
#[cfg(windows)]
fn fault() {
    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn RtlFillMemory(at: *mut c_void, n: usize, v: u8);
    }
    // SAFETY: it faults on purpose.
    unsafe { RtlFillMemory(std::ptr::without_provenance_mut(8), 64, 0) }
}
#[cfg(not(windows))]
fn fault() {}

/// The same in one call of so many (tests: `GPU_BREAK_JOIN=<n>`).
pub(crate) fn may_break() {
    static EACH: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static CALLS: AtomicU64 = AtomicU64::new(1);
    let n = *EACH.get_or_init(|| std::env::var("GPU_BREAK_JOIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    if n > 0 && CALLS.fetch_add(1, Relaxed).is_multiple_of(n) {
        fault();
    }
}

/// So many compiles leave their keys at once; more go without.
const SLOTS: usize = 64;

/// What became of a compile.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Broken<E> {
    /// The driver said no.
    Refused(E),
    /// It crashed in it, now or before.
    Crashed,
}

#[derive(Default)]
struct Known {
    /// Left out by this driver, and suspected.
    out: HashSet<u64>,
    maybe: HashSet<u64>,
    /// Other drivers' lines, kept as they are.
    others: Vec<String>,
}

/// What a driver crashed on, kept beside the pipelines.
pub(crate) struct Guard {
    /// The list, and the file of what is being compiled now; None: nothing is kept.
    list: Option<PathBuf>,
    now: Option<std::fs::File>,
    driver: String,
    known: parking_lot::Mutex<Known>,
    /// Something is suspected (else nobody needs to look).
    careful: AtomicBool,
    /// Held by all that compile; by a suspect alone.
    alone: parking_lot::RwLock<()>,
    taken: [AtomicBool; SLOTS],
    /// The program ends: nothing is noted any more.
    over: AtomicBool,
    breaks: u64,
}

#[cfg(windows)]
fn write_at(f: &std::fs::File, b: &[u8], at: u64) {
    let _ = std::os::windows::fs::FileExt::seek_write(f, b, at);
}
#[cfg(unix)]
fn write_at(f: &std::fs::File, b: &[u8], at: u64) {
    let _ = std::os::unix::fs::FileExt::write_at(f, b, at);
}

impl Guard {
    /// `beside`: the file beside which the list is kept, None to keep nothing; `driver`: the device and its driver, in one word.
    pub fn new(beside: Option<PathBuf>, driver: &str) -> Guard {
        let mut k = Known::default();
        let list = beside.as_ref().map(|p| p.with_extension("crashed"));
        let now = beside.as_ref().map(|p| p.with_extension("now"));
        let read = |p: &Option<PathBuf>| p.as_ref().and_then(|p| std::fs::read(p).ok()).unwrap_or_default();
        let text = String::from_utf8_lossy(&read(&list)).into_owned();
        for l in text.lines() {
            let mut w = l.split(' ');
            match (w.next(), w.next(), w.next().and_then(|x| u64::from_str_radix(x, 16).ok())) {
                (Some("x"), Some(d), Some(key)) if d == driver => drop(k.out.insert(key)),
                (Some("?"), Some(d), Some(key)) if d == driver => drop(k.maybe.insert(key)),
                (Some("x" | "?"), Some(_), Some(_)) => k.others.push(l.to_string()),
                _ => {}
            }
        }
        // What the program before this one left: it ended while those were being compiled.
        let left: HashSet<u64> = read(&now).chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).filter(|&k| k != 0).collect();
        let fresh = !left.is_empty();
        for key in &left {
            // (Suspected before and alone this time: it was that one.)
            if left.len() == 1 && k.maybe.remove(key) {
                k.out.insert(*key);
            } else if !k.out.contains(key) {
                k.maybe.insert(*key);
            }
        }
        if fresh {
            crate::gpu_log!(1, "the last start ended while {} pipelines were being compiled: they are compiled by themselves now", left.len());
        }
        if !k.out.is_empty() {
            crate::gpu_log!(1, "{} pipelines are left out: this driver crashed on them", k.out.len());
        }
        let now = now.and_then(|p| std::fs::OpenOptions::new().write(true).create(true).truncate(true).open(p).ok());
        let breaks = std::env::var("GPU_BREAK_COMPILE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
        let g = Guard { list, now, driver: driver.to_string(), careful: AtomicBool::new(!k.maybe.is_empty()), known: parking_lot::Mutex::new(k), alone: Default::default(), taken: [const { AtomicBool::new(false) }; SLOTS], over: AtomicBool::new(false), breaks };
        if fresh {
            g.write();
        }
        g
    }

    fn write(&self) {
        let Some(p) = &self.list else { return };
        let k = self.known.lock();
        let line = |c: &str, key: &u64| format!("{c} {} {key:016x}\n", self.driver);
        let t: String = k.others.iter().map(|l| format!("{l}\n")).chain(k.out.iter().map(|x| line("x", x))).chain(k.maybe.iter().map(|x| line("?", x))).collect();
        // (Whole or not at all.)
        let new = p.with_extension("crashed.new");
        if let Err(e) = std::fs::write(&new, t.as_bytes()).and_then(|()| std::fs::rename(&new, p)) {
            crate::gpu_log!(1, "what the driver crashed on can't be kept: {e}");
        }
    }

    /// Nothing is being compiled any more that a crash could have come from (the program ends as it should).
    pub fn ended(&self) {
        self.over.store(true, std::sync::atomic::Ordering::SeqCst);
        if let Some(f) = &self.now {
            let _ = f.set_len(0);
        }
    }

    /// `f` asks the driver to compile `key`.
    pub fn run<R, E>(&self, key: u64, f: impl FnOnce() -> Result<R, E>) -> Result<R, Broken<E>> {
        let key = key.max(1);
        let suspect = self.careful.load(Relaxed) && self.known.lock().maybe.contains(&key);
        if self.known.lock().out.contains(&key) {
            return Err(Broken::Crashed);
        }
        let (one, all) = if suspect { (Some(self.alone.write()), None) } else { (None, Some(self.alone.read())) };
        let slot = self.now.as_ref().filter(|_| !self.over.load(Relaxed)).and_then(|f| (0..SLOTS).find(|&i| !self.taken[i].swap(true, std::sync::atomic::Ordering::Acquire)).map(|i| (f, i)));
        if let Some((f, i)) = slot {
            write_at(f, &key.to_le_bytes(), 8 * i as u64);
        }
        let r = call(|| {
            if self.breaks > 1 && key % self.breaks == 0 {
                fault();
            }
            f()
        });
        if let Some((f, i)) = slot {
            if !self.over.load(Relaxed) {
                write_at(f, &[0; 8], 8 * i as u64);
            }
            self.taken[i].store(false, std::sync::atomic::Ordering::Release);
        }
        drop((one, all));
        match r {
            Some(r) => {
                if suspect {
                    let mut k = self.known.lock();
                    k.maybe.remove(&key);
                    self.careful.store(!k.maybe.is_empty(), Relaxed);
                    drop(k);
                    self.write();
                }
                r.map_err(Broken::Refused)
            }
            None => {
                let (code, at) = taken();
                crate::gpu_log!(1, "the driver crashed while it compiled a pipeline (fault {code:#x} at {at:#x}): it is left out from now on");
                self.known.lock().out.insert(key);
                self.write();
                Err(Broken::Crashed)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gpu-guard-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d.join("pipelines.kept")
    }
    /// A program that dies while it compiles `keys`.
    fn dies(p: &std::path::Path, keys: &[u64]) {
        let b: Vec<u8> = keys.iter().flat_map(|k| k.to_le_bytes()).chain([0; 16]).collect();
        std::fs::write(p.with_extension("now"), b).unwrap();
    }
    fn ok(g: &Guard, key: u64) -> bool {
        g.run(key, || Ok::<_, ()>(())).is_ok()
    }

    #[test]
    fn what_was_compiled_as_it_died_is_suspected_and_then_left_out() {
        let p = place("alone");
        dies(&p, &[7, 9]);
        let g = Guard::new(Some(p.clone()), "a");
        // (Two at once: neither is left out yet. The one that goes well is cleared.)
        assert!(ok(&g, 7));
        assert_eq!(g.known.lock().maybe, HashSet::from([9]));
        drop(g);
        dies(&p, &[9]);
        let g = Guard::new(Some(p.clone()), "a");
        assert!(!ok(&g, 9) && ok(&g, 7) && ok(&g, 8));
        drop(g);
        // (Another driver is asked again, and what the first one crashed on stays known.)
        let g = Guard::new(Some(p.clone()), "b");
        assert!(ok(&g, 9));
        g.write();
        drop(g);
        assert!(!ok(&Guard::new(Some(p), "a"), 9));
    }

    #[test]
    fn an_end_as_it_should_be_suspects_nothing() {
        let p = place("ended");
        let g = Guard::new(Some(p.clone()), "a");
        g.taken[0].store(true, Relaxed);
        write_at(g.now.as_ref().unwrap(), &5u64.to_le_bytes(), 0);
        g.ended();
        drop(g);
        assert!(Guard::new(Some(p), "a").known.lock().maybe.is_empty());
    }

    #[test]
    fn a_refusal_and_a_panic_pass_through() {
        let g = Guard::new(None, "a");
        assert_eq!(g.run(1, || Err::<(), _>(3)), Err(Broken::Refused(3)));
        assert!(std::panic::catch_unwind(|| call(|| panic!("as it was"))).is_err());
        assert_eq!(call(|| 5), Some(5));
        assert!(armed().is_none());
    }
}
