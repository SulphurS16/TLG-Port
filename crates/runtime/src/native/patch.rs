//! Our functions in place of the game's: a jump at the start of each, and a way to the game's own where ours goes on with it.
//! The game's functions follow the System V calling convention, so ours are `extern "sysv64"`.
//!
//! Everything that depends on x86 is here. What is replaced by what stands in tables (`own!`), which a recompiler for other
//! processors can read as well. Whether they fit the program at hand its own table of functions says (`know`): a game of another version is left alone, and said so. (No sum of the game's code
//! stands here for that. After another port, its commit c132faf.)

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::*};

/// Where each of the game's functions begins and ends, in order, by the table its module holds for unwinding (`ehframe`).
static FUNCTIONS: OnceLock<Vec<(u32, u32)>> = OnceLock::new();

/// The table of the game's module, told as it is loaded, before anything else here.
pub fn know(ranges: &[(u64, u64)]) {
    let _ = FUNCTIONS.set(ranges.iter().map(|r| (r.0 as u32, r.1 as u32)).collect());
}

/// Whether one of the game's functions begins there. In a program built from other code they lie elsewhere.
pub fn begins(at: u32) -> bool {
    FUNCTIONS.get().is_some_and(|l| l.binary_search_by_key(&at, |f| f.0).is_ok())
}

/// Whether one of the instructions of the game's functions begins there.
pub fn stands(p: &crate::patch::Patcher, at: u32) -> bool {
    use iced_x86::{Decoder, DecoderOptions};
    let Some(l) = FUNCTIONS.get() else { return false };
    let Some(&(from, to)) = l.partition_point(|f| f.0 <= at).checked_sub(1).and_then(|i| l.get(i)).filter(|f| at < f.1) else { return false };
    let Some(code) = p.image.get(from as usize..to as usize) else { return false };
    let mut dec = Decoder::with_ip(64, code, from as u64, DecoderOptions::NONE);
    while dec.ip() < at as u64 && dec.can_decode() {
        let _ = dec.decode();
    }
    dec.ip() == at as u64
}

/// One of the game's functions and ours.
pub struct Replace {
    /// Offset in the game's main module.
    pub at: u32,
    pub name: &'static str,
    pub ours: usize,
    /// Where the game's own can be called from; None: it is replaced for good.
    pub own: Option<&'static AtomicU64>,
}

/// Makes the code in [lo, hi) of the game's module use the word or pointer at `to` wherever it names `from`; how often it did. (From the owner's
/// another port.)
pub fn redirect(p: &mut crate::patch::Patcher, lo: u32, hi: u32, from: u64, to: u64) -> usize {
    use iced_x86::{Decoder, DecoderOptions};
    let code = p.image[lo as usize..hi as usize].to_vec();
    let mut dec = Decoder::with_ip(64, &code, p.base + lo as u64, DecoderOptions::NONE);
    let mut n = 0;
    while dec.can_decode() {
        let i = dec.decode();
        if !i.is_invalid() && i.is_ip_rel_memory_operand() && i.ip_rel_memory_address() == p.base + from {
            let at = (i.ip() - p.base) as usize + dec.get_constant_offsets(&i).displacement_offset();
            let d = i32::from_le_bytes(p.image[at..at + 4].try_into().unwrap()) + (to as i64 - from as i64) as i32;
            p.image[at..at + 4].copy_from_slice(&d.to_le_bytes());
            n += 1;
        }
    }
    n
}

/// The functions of the engine's that ours stand in for.
static TAKEN: parking_lot::Mutex<Vec<u32>> = parking_lot::Mutex::new(Vec::new());
/// Whether one of ours stands in for the engine's function at `at`: its first bytes aren't the engine's any more, but whoever calls it gets what it did. (The names' function was taken over, and the menus, which
/// call it, found other code there than they know and left PC Settings out of the game's Options: 2026-12-28.)
pub fn stands_in(at: usize) -> bool {
    TAKEN.lock().iter().any(|&t| t as usize == at)
}

/// Puts the tables' functions in, all or none: half a takeover is worse than none.
pub fn install(p: &mut crate::patch::Patcher, tables: &[Vec<Replace>]) -> Result<usize, String> {
    let all = || tables.iter().flatten();
    let wrong: Vec<String> = all().filter(|r| !begins(r.at)).map(|r| format!("{} at +{:#x}", r.name, r.at)).collect();
    if !wrong.is_empty() {
        return Err(format!("no functions where these should be: {}", wrong.join(", ")));
    }
    for r in all() {
        one(p, r).map_err(|e| format!("{} (+{:#x}): {e}", r.name, r.at))?;
    }
    Ok(all().count())
}

fn one(p: &mut crate::patch::Patcher, r: &Replace) -> Result<(), String> {
    let o = r.at as usize;
    let ip = p.base + r.at as u64;
    TAKEN.lock().push(r.at);
    let code = p.image[o..(o + 64).min(p.image.len())].to_vec();
    let (ins, len) = prologue(&code, ip)?;
    if let Some(own) = r.own {
        let at = p.next_trampoline();
        let thunk = thunk_code(&ins, ip + len as u64, at)?;
        p.emit_trampoline(&thunk).ok_or("no room near the game's code")?;
        own.store(at, Release);
    }
    // (With the upper halves of the wide registers empty. 1,847 of the game's functions use those and none empties them: the console's processor doesn't mind, nor do other ones of AMD's. On Intel's every
    // plain vector instruction behind such a function waits for the one before it, or costs some 70 steps at each change from the one kind of code to the other: ours, Windows' and the driver's. Nobody
    // hands anything on in those halves. From another port, its commit 514353c.)
    let mut hop = vec![0xC5, 0xF8, 0x77]; // vzeroupper
    hop.extend_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]); // jmp [rip]
    hop.extend_from_slice(&(r.ours as u64).to_le_bytes());
    let hop = p.emit_trampoline(&hop).ok_or("no room near the game's code")?;
    let rel = i32::try_from(hop as i64 - (ip as i64 + 5)).map_err(|_| "out of reach")?;
    p.image[o] = 0xE9;
    p.image[o + 1..o + 5].copy_from_slice(&rel.to_le_bytes());
    for b in &mut p.image[o + 5..o + len] {
        *b = 0xCC;
    }
    Ok(())
}

/// Puts `ours` in place of the game's code from `at` up to `on`, where it goes on: `make` writes what is run there, with the address to go on at. (Nothing may jump into the middle of the first
/// five bytes.)
pub fn instead(p: &mut crate::patch::Patcher, at: u32, on: u32, make: impl FnOnce(&mut iced_x86::code_asm::CodeAssembler, u64) -> Result<(), iced_x86::IcedError>) -> Result<(), String> {
    let o = at as usize;
    if !stands(p, at) || !stands(p, on) {
        return Err(format!("other code at +{at:#x}"));
    }
    let to = p.next_trampoline();
    let mut a = iced_x86::code_asm::CodeAssembler::new(64).map_err(|e| e.to_string())?;
    make(&mut a, p.base + on as u64).map_err(|e| e.to_string())?;
    let made = a.assemble(to).map_err(|e| e.to_string())?;
    p.emit_trampoline(&made).ok_or("no room near the game's code")?;
    let way = i32::try_from(to as i64 - (p.base as i64 + at as i64 + 5)).map_err(|_| "out of reach")?;
    p.image[o] = 0xE9;
    p.image[o + 1..o + 5].copy_from_slice(&way.to_le_bytes());
    Ok(())
}

/// The first whole instructions of the function at `ip` (in `code`) that cover a jump (5 bytes), and their length.
fn prologue(code: &[u8], ip: u64) -> Result<(Vec<iced_x86::Instruction>, usize), String> {
    use iced_x86::{Decoder, DecoderOptions, FlowControl};
    let mut dec = Decoder::with_ip(64, code, ip, DecoderOptions::NONE);
    let (mut list, mut n) = (Vec::new(), 0usize);
    while n < 5 {
        if !dec.can_decode() {
            return Err("its first bytes run past the module".into());
        }
        let i = dec.decode();
        if i.is_invalid() {
            return Err("its first bytes are not valid instructions".into());
        }
        n += i.len();
        let ends = matches!(i.flow_control(), FlowControl::Return | FlowControl::UnconditionalBranch | FlowControl::IndirectBranch | FlowControl::Interrupt | FlowControl::Exception);
        list.push(i);
        if ends && n < 5 {
            return Err("the function is shorter than the jump".into());
        }
    }
    Ok((list, n))
}

/// The function's first instructions at `thunk_ip`, then a jump back.
fn thunk_code(prologue: &[iced_x86::Instruction], back: u64, thunk_ip: u64) -> Result<Vec<u8>, String> {
    use iced_x86::{BlockEncoder, BlockEncoderOptions, Code, Instruction, InstructionBlock};
    let mut list = prologue.to_vec();
    list.push(Instruction::with_branch(Code::Jmp_rel32_64, back).map_err(|e| e.to_string())?);
    let block = InstructionBlock::new(&list, thunk_ip);
    BlockEncoder::encode(64, block, BlockEncoderOptions::NONE).map(|r| r.code_buffer).map_err(|e| format!("its first instructions cannot be moved: {e}"))
}

/// # Safety
/// `a` is readable memory of the game.
#[inline]
pub unsafe fn rd<T: Copy>(a: u64) -> T {
    unsafe { std::ptr::read_unaligned(a as *const T) }
}
/// # Safety
/// `a` is memory of the game that may be written now.
#[inline]
pub unsafe fn wr<T: Copy>(a: u64, v: T) {
    unsafe { std::ptr::write_unaligned(a as *mut T, v) }
}

/// Where the game's main module lies.
pub fn base() -> u64 {
    static BASE: AtomicU64 = AtomicU64::new(0);
    match BASE.load(Relaxed) {
        0 => {
            let b = crate::loader::main_module().map_or(0, |m| m.base);
            BASE.store(b, Relaxed);
            b
        }
        b => b,
    }
}

/// Where in the game's code the function that is running now was called from, as an offset: the first address on the stack that
/// lies there. (For notes: what the game left on the stack can pass for one.)
#[inline(never)]
pub fn caller() -> u64 {
    callers(1).first().copied().unwrap_or(0)
}
/// The first `n` such addresses.
#[inline(never)]
pub fn callers(n: usize) -> Vec<u64> {
    let (from, to) = (base(), base() + CODE);
    let mut here = 0u64;
    let at = &raw mut here as u64;
    let (mut low, mut end) = (0usize, 0usize);
    // SAFETY: plain call; the game's threads run on stacks of the system's.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut low, &mut end) };
    let words = (end as u64).saturating_sub(at) / 8;
    // SAFETY: this thread's own stack, upwards from here to its end.
    (1..words.min(512)).map(|i| unsafe { rd::<u64>(at + i * 8) }).filter(|a| (from..to).contains(a)).take(n).map(|a| a - from).collect()
}
/// The game's code lies before this offset.
const CODE: u64 = 0x1500000;

thread_local! {
    /// Within one of the functions already taken: those it calls itself aren't taken again.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

/// Whether this is called from within another function that ours took.
pub fn inside() -> bool {
    INSIDE.get()
}
/// Until it is dropped, this thread is within one of ours.
pub struct Within(bool);
pub fn within() -> Within {
    Within(INSIDE.replace(true))
}
impl Within {
    /// It already was before.
    pub fn nested(&self) -> bool {
        self.0
    }
}
impl Drop for Within {
    fn drop(&mut self) {
        INSIDE.set(self.0);
    }
}

/// A table of the game's functions that ours stand in for: name, offset in the main module, signature, ours. Makes `table()`, and `own::<name>()`, the game's own function, for those marked `also`: they do things the engine goes on
/// with.
macro_rules! own {
    ($($name:ident $(($also:ident))?: $at:literal, fn($($t:ty),*) $(-> $r:ty)?, $ours:path;)*) => {
        #[allow(non_upper_case_globals, dead_code)]
        mod own {
            pub mod at {
                $(pub static $name: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);)*
            }
            $($crate::native::patch::own_one!([$($also)?] $name fn($($t),*) $(-> $r)?);)*
        }
        pub fn table() -> Vec<$crate::native::patch::Replace> {
            vec![$($crate::native::patch::Replace {
                at: $at,
                name: stringify!($name),
                ours: $ours as extern "sysv64" fn($($t),*) $(-> $r)? as usize,
                own: $crate::native::patch::own_place!([$($also)?] $name),
            }),*]
        }
    };
}
macro_rules! own_one {
    ([] $($rest:tt)*) => {};
    ([also] $name:ident fn($($t:ty),*) $(-> $r:ty)?) => {
        /// The game's own function.
        #[inline]
        pub fn $name() -> extern "sysv64" fn($($t),*) $(-> $r)? {
            let a = at::$name.load(std::sync::atomic::Ordering::Acquire);
            debug_assert!(a != 0);
            // SAFETY: the thunk `install` made for this function; ours runs only once it is there.
            unsafe { std::mem::transmute::<u64, extern "sysv64" fn($($t),*) $(-> $r)?>(a) }
        }
    };
}
macro_rules! own_place {
    ([] $name:ident) => { None };
    ([also] $name:ident) => { Some(&own::at::$name) };
}
pub(crate) use {own, own_one, own_place};
