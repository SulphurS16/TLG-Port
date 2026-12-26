//! For development (`TLG_HEAP=1`): who takes the game's memory and who gives it back.
//!
//! The game brings its own functions for its C library's heap (0x207f10 and the six behind it). Each call is noted with the thread and who called whom, the last million of them, and which places
//! are given out now. Something given back that isn't given out was given back twice: the library notices only when what lies there by then looks wrong to it, which is much later or never.

use super::patch::own;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

own! {
    take(also): 0x207f10 0x0, fn(u64) -> u64, tlg_heap_take;
    give(also): 0x207f70 0x0, fn(u64), tlg_heap_give;
    zeroed(also): 0x207fa0 0x0, fn(u64, u64) -> u64, tlg_heap_zeroed;
    again(also): 0x208010 0x0, fn(u64, u64) -> u64, tlg_heap_again;
    aligned(also): 0x208120 0x0, fn(u64, u64) -> u64, tlg_heap_aligned;
    again_aligned(also): 0x208190 0x0, fn(u64, u64, u64) -> u64, tlg_heap_again_aligned;
    posix(also): 0x208210 0x0, fn(u64, u64, u64) -> u32, tlg_heap_posix;
}

// (Each with the caller's frame and where it goes back to behind its own arguments.)
std::arch::global_asm!(
    ".globl tlg_heap_take", "tlg_heap_take:", "mov rsi, rbp", "mov rdx, [rsp]", "jmp {take}",
    ".globl tlg_heap_give", "tlg_heap_give:", "mov rsi, rbp", "mov rdx, [rsp]", "jmp {give}",
    ".globl tlg_heap_zeroed", "tlg_heap_zeroed:", "mov rdx, rbp", "mov rcx, [rsp]", "jmp {zeroed}",
    ".globl tlg_heap_again", "tlg_heap_again:", "mov rdx, rbp", "mov rcx, [rsp]", "jmp {again}",
    ".globl tlg_heap_aligned", "tlg_heap_aligned:", "mov rdx, rbp", "mov rcx, [rsp]", "jmp {aligned}",
    ".globl tlg_heap_again_aligned", "tlg_heap_again_aligned:", "mov rcx, rbp", "mov r8, [rsp]", "jmp {again_aligned}",
    ".globl tlg_heap_posix", "tlg_heap_posix:", "mov rcx, rbp", "mov r8, [rsp]", "jmp {posix}",
    take = sym take, give = sym give, zeroed = sym zeroed, again = sym again, aligned = sym aligned, again_aligned = sym again_aligned, posix = sym posix,
);
unsafe extern "sysv64" {
    safe fn tlg_heap_take(size: u64) -> u64;
    safe fn tlg_heap_give(at: u64);
    safe fn tlg_heap_zeroed(many: u64, size: u64) -> u64;
    safe fn tlg_heap_again(at: u64, size: u64) -> u64;
    safe fn tlg_heap_aligned(align: u64, size: u64) -> u64;
    safe fn tlg_heap_again_aligned(at: u64, size: u64, align: u64) -> u64;
    safe fn tlg_heap_posix(to: u64, align: u64, size: u64) -> u32;
}

const DEEP: usize = 12;
#[derive(Clone, Copy)]
struct Note {
    at: u64,
    size: u32,
    /// Given back.
    back: bool,
    thread: u32,
    ms: u32,
    by: [u32; DEEP],
}
const NOTES: usize = 1 << 20;
static RING: LazyLock<Vec<Mutex<Note>>> = LazyLock::new(|| (0..NOTES).map(|_| Mutex::new(Note { at: 0, size: 0, back: false, thread: 0, ms: 0, by: [0; DEEP] })).collect());
static NEXT: AtomicU64 = AtomicU64::new(0);
/// What is given out: how long it is and who took it.
static OUT: LazyLock<Vec<Mutex<HashMap<u64, (u64, [u32; DEEP])>>>> = LazyLock::new(|| (0..256).map(|_| Mutex::new(HashMap::new())).collect());
static TOLD: AtomicU32 = AtomicU32::new(0);
thread_local!(static LAST: std::cell::Cell<u64> = const { std::cell::Cell::new(0) });

pub fn on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("TLG_HEAP").is_ok_and(|v| v == "1"));
    *ON
}

fn note(at: u64, size: u64, back: bool, bp: u64, ret: u64) -> u64 {
    let mut by = [0u32; DEEP];
    by[0] = ret as u32;
    let mut f = bp;
    for b in &mut by[1..] {
        if f < 0x10000 || f % 8 != 0 {
            break;
        }
        // SAFETY: the game's code keeps a chain of frames on each thread's stack; it ends where a frame isn't further up than the last.
        let (next, ret) = unsafe { (*(f as *const u64), *((f + 8) as *const u64)) };
        *b = ret as u32;
        if next <= f || next - f > 1 << 16 || ret >> 32 != 0 {
            break;
        }
        f = next;
    }
    let n = NEXT.fetch_add(1, Relaxed);
    *RING[n as usize % NOTES].lock() = Note { at, size: size.min(u32::MAX as u64) as u32, back, thread: crate::thread::current().map_or(0, |t| t.id as u32), ms: crate::log::elapsed_ms() as u32, by };
    n
}
fn out(at: u64) -> &'static Mutex<HashMap<u64, (u64, [u32; DEEP])>> {
    &OUT[(at >> 4) as usize % 256]
}
fn came(at: u64, size: u64, bp: u64, ret: u64) {
    if at != 0 {
        let n = note(at, size, false, bp, ret);
        let by = RING[n as usize % NOTES].lock().by;
        out(at).lock().insert(at, (size, by));
    }
}
fn goes(at: u64, bp: u64, ret: u64) {
    if at == 0 {
        return;
    }
    let n = note(at, 0, true, bp, ret);
    LAST.set(at);
    if out(at).lock().remove(&at).is_none() && TOLD.fetch_add(1, Relaxed) < 20 {
        crate::error!("heap: {at:#x} is given back but isn't given out (note {n})\n{}", who(at));
    }
}

extern "sysv64" fn take(size: u64, bp: u64, ret: u64) -> u64 {
    let r = own::take()(size);
    came(r, size, bp, ret);
    r
}
extern "sysv64" fn give(at: u64, bp: u64, ret: u64) {
    goes(at, bp, ret);
    own::give()(at);
}
extern "sysv64" fn zeroed(many: u64, size: u64, bp: u64, ret: u64) -> u64 {
    let r = own::zeroed()(many, size);
    came(r, many * size, bp, ret);
    r
}
extern "sysv64" fn again(at: u64, size: u64, bp: u64, ret: u64) -> u64 {
    goes(at, bp, ret);
    let r = own::again()(at, size);
    came(r, size, bp, ret);
    r
}
extern "sysv64" fn aligned(align: u64, size: u64, bp: u64, ret: u64) -> u64 {
    let r = own::aligned()(align, size);
    came(r, size, bp, ret);
    r
}
extern "sysv64" fn again_aligned(at: u64, size: u64, align: u64, bp: u64, ret: u64) -> u64 {
    goes(at, bp, ret);
    let r = own::again_aligned()(at, size, align);
    came(r, size, bp, ret);
    r
}
extern "sysv64" fn posix(to: u64, align: u64, size: u64, bp: u64, ret: u64) -> u32 {
    let r = own::posix()(to, align, size);
    if r == 0 {
        // SAFETY: where the caller wants the address.
        came(unsafe { *(to as *const u64) }, size, bp, ret);
    }
    r
}

/// What is known of an address: the last notes of whatever it lay in, the newest first.
pub fn who(at: u64) -> String {
    use std::fmt::Write;
    let n = NEXT.load(Relaxed);
    let mut s = String::new();
    let mut told = 0;
    for i in (n.saturating_sub(NOTES as u64)..n).rev() {
        let x = *RING[i as usize % NOTES].lock();
        if x.at == at || !x.back && x.at <= at && at < x.at + x.size as u64 {
            let by: Vec<String> = x.by.iter().filter(|b| **b != 0).map(|b| crate::loader::describe_addr(*b as u64).replace("launch_tricom+", "")).collect();
            let _ = writeln!(s, "  {i} at {} ms, thread {}: {} {:#x} of {} bytes, by {}", x.ms, x.thread, if x.back { "back" } else { "out" }, x.at, x.size, by.join(" < "));
            told += 1;
            if told == 14 {
                break;
            }
        }
    }
    s
}
/// Everything that is given out now, into `heap.txt`: address, length, by whom.
pub fn held() -> Result<(), String> {
    use std::fmt::Write;
    if !on() {
        return Err("only with TLG_HEAP=1".into());
    }
    let mut s = String::new();
    for m in OUT.iter() {
        for (at, (size, by)) in m.lock().iter() {
            let by: Vec<String> = by.iter().filter(|b| **b != 0).map(|b| format!("{:x}", (*b as u64).wrapping_sub(super::patch::base()))).collect();
            let _ = writeln!(s, "{at:x}\t{size:x}\t{}", by.join(" "));
        }
    }
    std::fs::write(crate::run_dir().ok_or("no folder")?.join("heap.txt"), s).map_err(|e| e.to_string())
}
/// The same of what the calling thread gave back last.
pub fn last() -> String {
    if on() { who(LAST.get()) } else { String::new() }
}
