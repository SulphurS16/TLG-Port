//! Guest virtual memory.
//!
//! The PS4 address range used by the guest is reserved once in the host process
//! and pages are committed/decommitted at 4 KiB granularity inside it, so guest
//! pointers are host pointers. A VMA map mirrors what the guest has mapped, and a
//! separate allocator models PS4 "direct memory" (physical) ranges.
//!
//! Limitation (reported, never silent): mapping the same direct-memory range at
//! two virtual addresses (aliasing) is not shared; it is detected and logged.

use parking_lot::{Mutex, RwLock};
use std::collections::BTreeMap;
use windows_sys::Win32::System::Memory::*;

pub const GUEST_BASE: u64 = 0x4_0000_0000; // 16 GiB
pub const GUEST_END: u64 = 0x100_0000_0000; // 1 TiB
/// Low window for the title's module images. On the PS4 the executable is loaded at
/// 0x400000; another port's engine stores pointers below its heap base
/// (0x10_0000_0000) as raw 31-bit values, so its static data must lie below 2 GiB.
pub const LOW_BASE: u64 = 0x6000_0000;
/// (Ends below the KUSER_SHARED_DATA page Windows maps at 0x7FFE0000 in every process.)
pub const LOW_END: u64 = 0x7FFE_0000;
pub const MODULE_BASE: u64 = LOW_BASE;
pub const MODULE_END: u64 = LOW_END;
pub const MMAP_BASE: u64 = 0x10_0000_0000; // default search start for guest mappings
pub const INTERNAL_BASE: u64 = 0x4_0000_0000; // runtime-owned guest-visible memory
pub const INTERNAL_END: u64 = 0x8_0000_0000;

/// Whether [addr, addr+len) lies in guest memory (the low module window or the main range).
#[inline]
pub fn is_guest(addr: u64, len: u64) -> bool {
    let Some(end) = addr.checked_add(len) else { return false };
    (addr >= GUEST_BASE && end <= GUEST_END) || (addr >= LOW_BASE && end <= LOW_END)
}
pub const PAGE: u64 = 0x4000; // PS4 page size
/// Direct memory available to the title (a PS4's), plus what a title patch
/// adds before the title runs (`add_dmem`).
const DMEM_BASE: u64 = 5056 << 20;
static DMEM_EXTRA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn dmem_size() -> u64 {
    DMEM_BASE + DMEM_EXTRA.load(std::sync::atomic::Ordering::Relaxed)
}

/// More direct memory for the title (title patches at load: e.g. the PS4
/// Pro's larger graphics heap).
pub fn add_dmem(bytes: u64) {
    DMEM_EXTRA.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
}

pub const PROT_CPU_READ: u32 = 0x1;
pub const PROT_CPU_WRITE: u32 = 0x2;
pub const PROT_CPU_EXEC: u32 = 0x4;
pub const PROT_GPU_READ: u32 = 0x10;
pub const PROT_GPU_WRITE: u32 = 0x20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VmaKind {
    /// Held by something else in this process since the start: never the game's (`reserve_guest_range`).
    Other,
    Reserved,
    Direct,
    Flexible,
    Module,
    Internal,
}
impl VmaKind {
    /// Nothing of the game's lies there: set aside only, or held by something else.
    pub fn empty(self) -> bool {
        matches!(self, VmaKind::Reserved | VmaKind::Other)
    }
}

#[derive(Clone, Debug)]
pub struct Vma {
    pub start: u64,
    pub size: u64,
    pub kind: VmaKind,
    pub prot: u32,
    pub phys: u64,
    pub mtype: i32,
    pub name: String,
}

impl Vma {
    pub fn end(&self) -> u64 {
        self.start + self.size
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DmemBlock {
    pub size: u64,
    pub mtype: i32,
}

pub struct MemState {
    pub vmas: BTreeMap<u64, Vma>,
    pub dmem: BTreeMap<u64, DmemBlock>,
    pub flexible_used: u64,
    internal_cursor: u64,
}

/// Incremented whenever guest mappings change (GPU zero-copy imports of guest
/// memory are revalidated against it).
pub static MAP_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The guest mappings. Readers (lookups, and copies from guest memory that need the mappings stable) share it; mapping, unmapping and
/// protection changes take it alone.
pub static MEM: RwLock<MemState> = RwLock::new(MemState {
    vmas: BTreeMap::new(),
    dmem: BTreeMap::new(),
    flexible_used: 0,
    internal_cursor: INTERNAL_BASE,
});

/// A shared hold of the guest mappings, for lookups and the copies that need them stable.
pub fn map_read() -> parking_lot::RwLockReadGuard<'static, MemState> {
    MEM.read()
}

/// Copies from guest memory, zeros where nothing is mapped.
pub fn copy_from_guest(dst: &mut [u8], addr: u64) {
    let n = dst.len() as u64;
    if !is_guest(addr, n) {
        dst.fill(0);
        return;
    }
    let st = map_read();
    let mut a = addr;
    while a < addr + n {
        let i = (a - addr) as usize;
        match st.find(a) {
            Some(v) if !v.kind.empty() => {
                let end = v.end().min(addr + n);
                // SAFETY: mapped as long as the hold lasts; as many bytes as `dst` has left there.
                unsafe { std::ptr::copy_nonoverlapping(a as *const u8, dst[i..].as_mut_ptr(), (end - a) as usize) };
                a = end;
            }
            _ => {
                let next = st.vmas.range(a..).next().map_or(addr + n, |(_, v)| v.start).min(addr + n).max(a + 1);
                dst[i..(next - addr) as usize].fill(0);
                a = next;
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemError {
    NoSpace,
    Invalid,
    Busy,
    HostFailure(u32),
}

pub fn align_up(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { (v + a - 1) & !(a - 1) }
}
pub fn align_down(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { v & !(a - 1) }
}

pub fn win_prot(prot: u32) -> u32 {
    let cpu = prot & 7;
    let gpu_rw = prot & (PROT_GPU_READ | PROT_GPU_WRITE) != 0;
    let exec = cpu & PROT_CPU_EXEC != 0;
    let write = cpu & PROT_CPU_WRITE != 0 || gpu_rw;
    let read = cpu != 0 || gpu_rw;
    match (read, write, exec) {
        (_, true, true) => PAGE_EXECUTE_READWRITE,
        (_, false, true) => PAGE_EXECUTE_READ,
        (_, true, false) => PAGE_READWRITE,
        (true, false, false) => PAGE_READONLY,
        (false, false, false) => PAGE_NOACCESS,
    }
}

fn last_error() -> u32 {
    unsafe { windows_sys::Win32::Foundation::GetLastError() }
}

/// What is held in a part of this process's memory: where, how much.
fn held(from: u64, to: u64) -> Vec<(u64, u64)> {
    let mut l: Vec<(u64, u64)> = Vec::new();
    let mut at = from;
    while at < to {
        // SAFETY: plain numbers for the system to fill.
        let mut i: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a question about an address of this process.
        if unsafe { VirtualQuery(at as _, &mut i, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            break;
        }
        let end = (i.BaseAddress as u64 + i.RegionSize as u64).min(to);
        if i.State != MEM_FREE {
            match l.last_mut() {
                Some(b) if b.0 + b.1 == at => b.1 = end - b.0,
                _ => l.push((at, end - at)),
            }
        }
        at = end;
    }
    l
}
fn reserve(from: u64, to: u64) -> bool {
    // SAFETY: only addresses are taken, of a place that is free, or the system says no.
    from < to && !unsafe { VirtualAlloc(from as _, (to - from) as usize, MEM_RESERVE, PAGE_NOACCESS) }.is_null()
}

/// Where NVIDIA's driver puts what DLSS runs on as the device is made: a block of four gigabytes or more, at a place divisible by four. Below the game's range that is here or nowhere, and without one the driver
/// refuses the device, or the program ends inside it without a word. What else this program asks for fills the places below from the bottom up, and a layer of an overlay's took these on a player's PC (the owner's
/// another port). So what of them is free is kept from the start, with some room below for what the driver takes before that, and given back **for that one call** (`with_room_for_dlss`): Vulkan's own
/// start before it takes two gigabytes of addresses, and with something in the way below (RivaTuner's file lies at 6 GiB in every program it looks at) they came to lie here. An RTX 4090 makes do with what is left then,
/// players' RTX 50 cards didn't, and had no DLSS or no game. (Theirs with another port 0.3.0, whose 0.3.1 mended it this way, `crates/runtime/src/mem.rs`, 11f11376.)
const DLSS: (u64, u64) = (0x2_0000_0000, GUEST_BASE);
const DLSS_BLOCK: u64 = 4 << 30;
const DLSS_BESIDE: (u64, u64) = (0x1_8000_0000, 0x2_0000_0000);
/// Each piece that is kept, where and how large.
static KEPT_FREE: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
fn keep_for_dlss() {
    let mut l = KEPT_FREE.lock();
    for (from, to) in [DLSS, DLSS_BESIDE] {
        let mut at = from;
        for (a, n) in held(from, to).into_iter().chain([(to, 0)]) {
            let end = align_down(a, 0x1_0000);
            if at < end && reserve(at, end) {
                l.push((at, end - at));
            }
            at = at.max(align_up(a + n, 0x1_0000));
        }
    }
    drop(l);
    // To try it out: `TLG_FILL=<GiB>` takes so many addresses from below then, as this program's own growth and what other programs put into it do on some PCs.
    let n = std::env::var("TLG_FILL").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0).min(64);
    for _ in 0..n * 16 {
        // SAFETY: only addresses are taken, wherever the system has some.
        unsafe { VirtualAlloc(std::ptr::null(), 64 << 20, MEM_RESERVE, PAGE_NOACCESS) };
    }
}
/// Whether the driver will find its block there: one lies whole in a piece that is kept.
pub fn room_for_dlss() -> bool {
    KEPT_FREE.lock().iter().any(|&(a, n)| align_up(a.max(DLSS.0), DLSS_BLOCK) + DLSS_BLOCK <= a + n)
}
/// `make` is the call that makes the device with what DLSS asks for: the place is free from here on, and for nothing before it.
pub fn with_room_for_dlss(make: &mut dyn FnMut()) {
    give_up_dlss_room();
    make();
}
/// The device is made, one way or the other: whoever wants the place may have it.
pub fn give_up_dlss_room() {
    for (a, _) in std::mem::take(&mut *KEPT_FREE.lock()) {
        // SAFETY: a place `keep_for_dlss` has taken, with nothing in it.
        unsafe { VirtualFree(a as _, 0, MEM_RELEASE) };
    }
}
/// What lies at `at`: the whole of what was asked for there at once, from where to where; whether it is free, and whether it is a program's file.
fn lies(at: u64) -> Option<(u64, u64, bool, bool)> {
    let ask = |at: u64| {
        // SAFETY: plain numbers for the system to fill.
        let mut i: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a question about an address of this process.
        (unsafe { VirtualQuery(at as _, &mut i, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } != 0).then_some(i)
    };
    let i = ask(at)?;
    let mut end = i.BaseAddress as u64 + i.RegionSize as u64;
    if i.State == MEM_FREE {
        return Some((i.BaseAddress as u64, end, true, false));
    }
    while let Some(n) = ask(end).filter(|n| n.State != MEM_FREE && n.AllocationBase == i.AllocationBase) {
        end = n.BaseAddress as u64 + n.RegionSize as u64;
    }
    Some((i.AllocationBase as u64, end, false, i.Type == MEM_IMAGE))
}
/// The driver's block, once the device is made: from where, how much.
pub fn dlss_block() -> Option<(u64, u64)> {
    (DLSS.0..DLSS.1).step_by(DLSS_BLOCK as usize).find_map(|b| lies(b).filter(|x| x.0 == b && !x.2 && x.1 - b >= DLSS_BLOCK).map(|x| (b, x.1 - b)))
}
/// What lies below the game's range, for the log of a player whose driver found no room: pieces of 32 MiB and more, in GiB, and every program's file there by its name.
pub fn below() -> String {
    let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
    let (mut at, mut l) = (0x1_0000u64, Vec::new());
    while let Some((from, end, free, file)) = lies(at).filter(|_| at < GUEST_BASE) {
        if end - from >= 32 << 20 || file {
            let what = if free { "free".into() } else if file { crate::exception::module_at(from).0 } else { "taken".into() };
            l.push(format!("{:.2}+{:.2} {what}", gib(from), gib(end - from)));
        }
        at = end.max(at + 0x1000);
    }
    l.join(", ")
}

/// Parts of the game's ranges that something else in this process held as it started; the game goes around them.
static AROUND: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
pub fn around() -> Vec<(u64, u64)> {
    AROUND.lock().clone()
}
fn listed(l: &[(u64, u64)]) -> String {
    l.iter().take(16).map(|(a, n)| format!("{a:#x}+{n:#x}")).collect::<Vec<_>>().join(", ")
}

/// Reserves the ranges the game's memory lies in. Must run before anything else allocates widely. What another program's module holds there (overlays, recorders and guards are put into every program as it
/// starts) may be let go of within a moment; if it isn't, the game goes around it. Only where the game's own program has to lie nothing may be.
pub fn reserve_guest_range() -> Result<(), String> {
    /// So much from `MODULE_BASE` on is the game's program.
    const MODULE_ROOM: u64 = 192 << 20;
    // To try it out: `TLG_HELD=<place>+<size>,...` (hexadecimal) takes these first.
    if let Ok(l) = std::env::var("TLG_HELD") {
        let n = |s: &str| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).unwrap_or(0);
        l.split(',').filter_map(|p| p.split_once('+')).for_each(|(a, b)| drop(reserve(n(a), n(a) + n(b))));
    }
    let look = || [held(LOW_BASE, LOW_END), held(GUEST_BASE, GUEST_END)].concat();
    let mut l = look();
    for _ in 0..10 {
        if l.is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
        l = look();
    }
    if l.len() > 256 || l.iter().any(|&(a, n)| a < MODULE_BASE + MODULE_ROOM && a + n > MODULE_BASE) {
        return Err(format!("something else holds places the game can't do without: {}", listed(&l)));
    }
    for (from, to) in [(GUEST_BASE, GUEST_END), (LOW_BASE, LOW_END)] {
        let mut at = from;
        // (The system gives out places by 64 KiB.)
        for &(a, n) in l.iter().filter(|x| x.0 < to && x.0 + x.1 > from).chain([&(to, 0)]) {
            let end = align_down(a, 0x1_0000).max(from);
            if at < end && !reserve(at, end) {
                return Err(format!("reserving {at:#x}-{end:#x} failed (error {}); held: {}", last_error(), listed(&l)));
            }
            at = at.max(align_up(a + n, 0x1_0000)).min(to);
        }
    }
    let mut st = MEM.write();
    for (a, n) in &mut l {
        let (from, to) = (align_down(*a, 0x1_0000), align_up(*a + *n, 0x1_0000));
        (*a, *n) = (from, to - from);
        st.vmas.insert(from, Vma { start: from, size: to - from, kind: VmaKind::Other, prot: 0, phys: 0, mtype: 0, name: "another program's".into() });
    }
    drop(st);
    *AROUND.lock() = l;
    keep_for_dlss();
    Ok(())
}

/// Bytes of the last commit Windows refused for lack of memory (its commit
/// limit: RAM plus page file), 0 if none was refused.
pub static COMMIT_REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn host_commit(addr: u64, size: u64, prot: u32) -> Result<(), MemError> {
    // A system-managed page file grows when the commit limit is reached, and
    // commits fail while it grows: such a failure is retried for ~3 s.
    // (TLG_REFUSE_COMMIT=<MiB>: commits of at least that size fail as at the
    // commit limit, to test what the player sees.)
    static REFUSE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let refuse = *REFUSE.get_or_init(|| std::env::var("TLG_REFUSE_COMMIT").ok().and_then(|v| v.parse::<u64>().ok()).map_or(0, |m| m << 20));
    let mut tries = 0;
    loop {
        let p = if refuse != 0 && size >= refuse {
            unsafe { windows_sys::Win32::Foundation::SetLastError(1455) };
            std::ptr::null_mut()
        } else {
            unsafe { VirtualAlloc(addr as _, size as usize, MEM_COMMIT, win_prot(prot)) }
        };
        if !p.is_null() {
            if tries > 0 {
                crate::info!("memory: {size:#x} bytes at {addr:#x} committed after {tries} retries");
            }
            return Ok(());
        }
        let e = last_error();
        // (ERROR_COMMITMENT_LIMIT, ERROR_NOT_ENOUGH_MEMORY, ERROR_OUTOFMEMORY)
        let short = matches!(e, 1455 | 8 | 14);
        if !short || tries == 12 {
            if short {
                COMMIT_REFUSED.store(size, std::sync::atomic::Ordering::Relaxed);
                crate::error!("memory: Windows refused to commit {size:#x} bytes at {addr:#x} (error {e}: its commit limit, RAM plus page file, is reached)");
            }
            return Err(MemError::HostFailure(e));
        }
        if tries == 0 {
            crate::warn!("memory: committing {size:#x} bytes at {addr:#x} failed with error {e} (commit limit): retrying while Windows grows its page file");
        }
        tries += 1;
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
}

fn host_decommit(addr: u64, size: u64) {
    unsafe {
        VirtualFree(addr as _, size as usize, MEM_DECOMMIT);
    }
}

/// The whole pages of the system's in a range.
pub fn whole_pages(addr: u64, size: u64) -> (u64, u64) {
    (addr.next_multiple_of(0x1000), (addr + size) & !0xFFF)
}
/// Gives the whole pages in a range of plain memory back to the system. They stay the guest's, with nothing in them. Nobody may touch them meanwhile.
///
/// (Taken out and put in again empty: 0.08 ms a megabyte. Windows' own way for it, `DiscardVirtualMemory`, takes 2 to 10.)
pub fn give_back(addr: u64, size: u64) {
    let (from, to) = whole_pages(addr, size);
    if from < to {
        host_decommit(from, to - from);
        if host_commit(from, to - from, 3).is_err() {
            use tlg_config::exit::{MEMORY, said};
            crate::config::user_error("out of memory", said(MEMORY).unwrap_or(""));
            crate::fatal_exit(MEMORY, "out of memory");
        }
    }
}

pub fn host_protect(addr: u64, size: u64, prot: u32) -> Result<(), MemError> {
    let mut old = 0u32;
    let ok = unsafe { VirtualProtect(addr as _, size as usize, win_prot(prot), &mut old) };
    if ok == 0 { Err(MemError::HostFailure(last_error())) } else { Ok(()) }
}

impl MemState {
    /// Finds a free, aligned range of `size` bytes at or above `hint`.
    pub fn find_free(&self, hint: u64, size: u64, align: u64, limit: u64) -> Option<u64> {
        let align = align.max(PAGE);
        let mut cand = align_up(hint, align);
        for (_, v) in self.vmas.range(..) {
            if v.end() <= cand {
                continue;
            }
            if v.start >= cand + size {
                break;
            }
            cand = align_up(v.end(), align);
        }
        if cand + size <= limit { Some(cand) } else { None }
    }

    pub fn find(&self, addr: u64) -> Option<&Vma> {
        self.vmas.range(..=addr).next_back().map(|(_, v)| v).filter(|v| addr < v.end())
    }

    /// Ensures a VMA boundary exists at `addr`.
    fn split_at(&mut self, addr: u64) {
        let Some(v) = self.vmas.range(..addr).next_back().map(|(_, v)| v.clone()) else { return };
        if addr > v.start && addr < v.end() {
            let mut lo = v.clone();
            lo.size = addr - v.start;
            let mut hi = v;
            hi.size = hi.end() - addr;
            if hi.kind == VmaKind::Direct {
                hi.phys += lo.size;
            }
            hi.start = addr;
            self.vmas.insert(lo.start, lo);
            self.vmas.insert(hi.start, hi);
        }
    }

    fn overlapping(&self, start: u64, end: u64) -> Vec<Vma> {
        let mut out = Vec::new();
        if let Some((_, v)) = self.vmas.range(..start).next_back() {
            if v.end() > start {
                out.push(v.clone());
            }
        }
        for (_, v) in self.vmas.range(start..end) {
            out.push(v.clone());
        }
        out
    }

    /// Removes mappings in [start, end), decommitting host pages. Reserved ranges
    /// are left reserved only if `keep_reserved`.
    pub fn unmap_range(&mut self, start: u64, end: u64) {
        self.split_at(start);
        self.split_at(end);
        let keys: Vec<u64> = self.vmas.range(start..end).map(|(k, _)| *k).collect();
        for k in keys {
            if self.vmas[&k].kind == VmaKind::Other {
                continue;
            }
            let v = self.vmas.remove(&k).unwrap();
            if v.kind != VmaKind::Reserved {
                host_decommit(v.start, v.size);
            }
            if v.kind == VmaKind::Flexible {
                self.flexible_used = self.flexible_used.saturating_sub(v.size);
            }
        }
    }

    /// Maps [addr, addr+size). For fixed mappings any existing mapping there is replaced.
    #[allow(clippy::too_many_arguments)]
    pub fn map(
        &mut self,
        addr: u64,
        size: u64,
        kind: VmaKind,
        prot: u32,
        phys: u64,
        mtype: i32,
        name: &str,
    ) -> Result<u64, MemError> {
        if !is_guest(addr, size) || size == 0 {
            return Err(MemError::Invalid);
        }
        let existing = self.overlapping(addr, addr + size);
        if existing.iter().any(|v| v.kind == VmaKind::Other) {
            return Err(MemError::NoSpace);
        }
        if !existing.is_empty() {
            self.unmap_range(addr, addr + size);
        }
        if kind != VmaKind::Reserved {
            host_commit(addr, size, prot)?;
            crate::exception::arm_data_watch(addr, addr + size, prot);
        }
        if kind == VmaKind::Direct {
            for v in self.vmas.values() {
                if v.kind == VmaKind::Direct && phys < v.phys + v.size && v.phys < phys + size {
                    crate::warn!(
                        "direct memory aliasing: phys {:#x}+{:#x} already mapped at {:#x} (new va {:#x}); contents are NOT shared",
                        phys,
                        size,
                        v.start,
                        addr
                    );
                    break;
                }
            }
        }
        if kind == VmaKind::Flexible {
            self.flexible_used += size;
        }
        self.vmas.insert(addr, Vma { start: addr, size, kind, prot, phys, mtype, name: name.to_string() });
        Ok(addr)
    }

    /// Maximal run of adjacent committed direct/flexible mappings containing
    /// `addr`: [start, end).
    pub fn committed_span(&self, addr: u64) -> Option<(u64, u64)> {
        let usable = |v: &Vma| matches!(v.kind, VmaKind::Direct | VmaKind::Flexible);
        let v = self.find(addr).filter(|v| usable(v))?;
        let (mut start, mut end) = (v.start, v.end());
        while let Some(p) = self.vmas.range(..start).next_back().map(|(_, p)| p).filter(|p| p.end() == start && usable(p)) {
            start = p.start;
        }
        while let Some(n) = self.vmas.get(&end).filter(|n| usable(n)) {
            end = n.end();
        }
        Some((start, end))
    }

    pub fn protect(&mut self, start: u64, end: u64, prot: u32) -> Result<(), MemError> {
        self.split_at(start);
        self.split_at(end);
        let keys: Vec<u64> = self.vmas.range(start..end).map(|(k, _)| *k).collect();
        for k in keys {
            let v = self.vmas.get_mut(&k).unwrap();
            if v.kind.empty() {
                continue;
            }
            v.prot = prot;
            host_protect(v.start, v.size, prot)?;
            crate::exception::arm_data_watch(v.start, v.start + v.size, prot);
        }
        Ok(())
    }

    pub fn dmem_allocate(&mut self, search_start: u64, search_end: u64, len: u64, align: u64, mtype: i32) -> Option<u64> {
        let align = align.max(PAGE);
        let end_limit = search_end.min(dmem_size());
        let mut cand = align_up(search_start, align);
        for (&s, b) in self.dmem.iter() {
            if s + b.size <= cand {
                continue;
            }
            if s >= cand + len {
                break;
            }
            cand = align_up(s + b.size, align);
        }
        if cand + len > end_limit {
            return None;
        }
        self.dmem.insert(cand, DmemBlock { size: len, mtype });
        Some(cand)
    }

    pub fn dmem_release(&mut self, start: u64, len: u64) {
        let end = start + len;
        let keys: Vec<u64> = self.dmem.range(..end).filter(|(s, b)| **s + b.size > start).map(|(s, _)| *s).collect();
        for s in keys {
            let b = self.dmem.remove(&s).unwrap();
            if s < start {
                self.dmem.insert(s, DmemBlock { size: start - s, mtype: b.mtype });
            }
            if s + b.size > end {
                self.dmem.insert(end, DmemBlock { size: s + b.size - end, mtype: b.mtype });
            }
        }
        // Unmap any virtual mappings of the released physical range.
        let vas: Vec<(u64, u64)> = self
            .vmas
            .values()
            .filter(|v| v.kind == VmaKind::Direct && v.phys < end && start < v.phys + v.size)
            .map(|v| {
                let s = v.start + start.saturating_sub(v.phys);
                let e = v.start + (end.min(v.phys + v.size) - v.phys);
                (s, e)
            })
            .collect();
        for (s, e) in vas {
            self.unmap_range(s, e);
        }
    }

    pub fn dmem_used(&self) -> u64 {
        self.dmem.values().map(|b| b.size).sum()
    }

    /// Largest free direct-memory block within [start, end).
    pub fn dmem_largest_free(&self, start: u64, end: u64) -> (u64, u64) {
        let end = end.min(dmem_size());
        let mut best = (0u64, 0u64);
        let mut cursor = start;
        for (&s, b) in self.dmem.iter() {
            if s + b.size <= cursor {
                continue;
            }
            if s > cursor && s.min(end) > cursor {
                let len = s.min(end) - cursor;
                if len > best.1 {
                    best = (cursor, len);
                }
            }
            cursor = cursor.max(s + b.size);
            if cursor >= end {
                break;
            }
        }
        if end > cursor && end - cursor > best.1 {
            best = (cursor, end - cursor);
        }
        best
    }

    /// Allocates runtime-owned guest-visible memory (stub code, HLE data objects).
    pub fn alloc_internal(&mut self, size: u64, prot: u32, name: &str) -> Result<u64, MemError> {
        let size = align_up(size, PAGE);
        let addr = self.find_free(self.internal_cursor, size, PAGE, INTERNAL_END).ok_or(MemError::NoSpace)?;
        self.map(addr, size, VmaKind::Internal, prot, 0, 0, name)?;
        self.internal_cursor = addr + size;
        Ok(addr)
    }
}

/// Simple bump allocator over internal guest memory for small HLE-owned objects.
pub struct GuestArena {
    cur: u64,
    end: u64,
}

pub static ARENA: Mutex<GuestArena> = Mutex::new(GuestArena { cur: 0, end: 0 });

pub fn arena_alloc(size: u64, align: u64) -> u64 {
    let mut a = ARENA.lock();
    let mut p = align_up(a.cur, align.max(8));
    if a.cur == 0 || p + size > a.end {
        let chunk = align_up(size.max(1 << 20), PAGE);
        let base = MEM
            .write()
            .alloc_internal(chunk, PROT_CPU_READ | PROT_CPU_WRITE, "hle-arena")
            .expect("internal arena exhausted");
        a.cur = base;
        a.end = base + chunk;
        p = align_up(a.cur, align.max(8));
    }
    a.cur = p + size;
    p
}

/// Copies a NUL-terminated string into the guest arena and returns its address.
pub fn arena_cstr(s: &str) -> u64 {
    let p = arena_alloc(s.len() as u64 + 1, 1);
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), p as *mut u8, s.len());
        *((p + s.len() as u64) as *mut u8) = 0;
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_game_goes_around_what_others_hold() {
        let mut m = MemState { vmas: BTreeMap::new(), dmem: BTreeMap::new(), flexible_used: 0, internal_cursor: INTERNAL_BASE };
        let base = 0x90_0000_0000u64;
        m.vmas.insert(base + 0x10_0000, Vma { start: base + 0x10_0000, size: 0x20_0000, kind: VmaKind::Other, prot: 0, phys: 0, mtype: 0, name: String::new() });
        assert_eq!(m.find_free(base, 0x8_0000, 0, GUEST_END), Some(base));
        assert_eq!(m.find_free(base, 0x18_0000, 0, GUEST_END), Some(base + 0x30_0000));
        // Neither mapped over nor taken away.
        assert!(matches!(m.map(base + 0x20_0000, PAGE, VmaKind::Reserved, 0, 0, 0, ""), Err(MemError::NoSpace)));
        assert!(m.map(base, PAGE, VmaKind::Reserved, 0, 0, 0, "").is_ok());
        m.unmap_range(base, base + 0x100_0000);
        assert!(m.find(base + 0x20_0000).is_some_and(|v| v.kind == VmaKind::Other) && m.find(base).is_none());
    }
}
