//! What the game does by so much a frame, made so much a time.
//!
//! The game was made for thirty frames a second, and a good part of it takes, keeps or adds a fixed share once a frame: how fast a feather, a blade of
//! grass or a chain that swings slows down, how the camera sets out, how the wind catches a leaf, how a wet coat shows, how long the shutter of the
//! motion blur is open. At 240 frames a second the same share is taken eight times as often, and all of that is a different thing.
//!
//! Three ways to put it right, each keeping the game's own number at thirty frames a second:
//! - `SLOTS`: a number written into the game's program is read from a slot of ours, which each frame gets what it has to be;
//! - `PLACES`: a number the game reads from its own data is changed in the register that holds it, right before or after an instruction;
//! - functions that hand over a whole set of numbers are followed by ours (`own!`).
//!
//! How long a frame is counts by the clock, not by the game's step: in slow motion the console's frames still were a thirtieth of a second apart.
//!
//! Control command: `pretend shares on|off|tell` (`off`: a share a frame, as the game has it).

use crate::native::patch::{own, rd, wr};
use crate::patch::Patcher;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

/// What a number does once a frame.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Goes {
    /// So much of what there is stays.
    Keeps,
    /// So much of the way is gone.
    Takes,
    /// So much is added.
    Adds,
    /// The way made in a frame, used as a speed: as long as it would have been in one of the console's.
    Way,
}
use Goes::*;

/// `v`, which a frame of the console's does, for one `k` times as long.
pub fn of(v: f32, goes: Goes, k: f32) -> f32 {
    match goes {
        _ if k == 1.0 || !v.is_finite() => v,
        Keeps => v.max(0.0).powf(k),
        // (All of it stays all of it. More than all of it, or less than nothing, isn't a share.)
        Takes if !(0.0..1.0).contains(&v) => v,
        Takes => 1.0 - (1.0 - v).powf(k),
        Adds => v * k,
        Way => v / k,
    }
}

/// How many times the forces count at something that keeps the share `f` of its speed: v = f (v + dt a) becomes v = f^k (v + dt a x this), so that
/// the small steps add up to the console's one.
pub fn force(f: f32, k: f32) -> f32 {
    if k == 1.0 || !(0.0..0.9999).contains(&f) || f <= 0.0 {
        return 1.0;
    }
    let g = f.powf(k);
    f * (1.0 - g) / ((1.0 - f) * g * k)
}

// --- The frame's length ----------------------------------------------------------------------------------------------------------

/// The frame's length in the console's (1/30 s), as `f32` bits.
static LENGTH: AtomicU32 = AtomicU32::new(0x3f80_0000);
static ON: AtomicBool = AtomicBool::new(true);

/// The frame's length in the console's: 1 at thirty frames a second, 1/8 at 240.
pub fn length() -> f32 {
    f32::from_bits(LENGTH.load(Relaxed))
}

/// How many of the console's frames have gone by with the frame that begins: for what counts them. (At thirty a second one each time.)
static GONE: AtomicU32 = AtomicU32::new(1);
fn gone() -> i32 {
    GONE.load(Relaxed) as i32
}

/// A frame of the game's begins; how long it counts, in seconds.
pub fn begun(seconds: f32) {
    let k = if ON.load(Relaxed) && seconds > 0.0 { (seconds * 30.0).clamp(0.01, 4.0) } else { 1.0 };
    // (As long as one of the console's to a hundredth: the game's own numbers, to the last bit.)
    let k = if (k - 1.0).abs() < 0.01 { 1.0 } else { k };
    LENGTH.store(k.to_bits(), Relaxed);
    static OWED: Mutex<f32> = Mutex::new(0.0);
    let mut owed = OWED.lock();
    *owed += k;
    let n = (*owed + 1e-4).floor();
    *owed -= n;
    GONE.store(n as u32, Relaxed);
    for s in FILLED.lock().iter() {
        // SAFETY: our own slots; the game reads them in the frame that follows.
        unsafe { *(s.at as *mut [f32; 4]) = s.own.map(|v| if v == 0.0 { v } else { of(v, s.goes, k) }) };
    }
}

// --- Counted frames ----------------------------------------------------------------------------------------------------------------

own! {
    stick(also): 0x730360 0x0, fn(f32, f32, f32, f32, u64, u64, i32, u64, u64, u64), stick;
}

/// The filter of a stick (0x730360, once a frame): how many frames it has been held, held one way and been changing, and the last ten samples of it.
/// The scripts ask for those: whoever runs against a wall for more than ten frames pushes it, five frames without the stick let go of a soldier.
/// So the counters go on by the console's frames, and the samples are a thirtieth of a second apart, but for the newest, which is always this
/// frame's: its speed is worked out from it and the one before, and that is right as it is.
extern "sysv64" fn stick(x: f32, y: f32, size: f32, step: f32, s: u64, a: u64, b: i32, c: u64, d: u64, e: u64) {
    let n = gone();
    // SAFETY: the stick's state, as the game's function is about to use it, and used it.
    unsafe {
        // (These it counts on from, and asks at once.)
        for o in [0x1e0, 0x1e4, 0x1e8, 0x1ec] {
            let v: i32 = rd(s + o);
            if v > 0 {
                wr(s + o, v + n - 1);
            }
        }
        const WAYS: [u64; 4] = [0x1d0, 0x1d4, 0x1d8, 0x1dc];
        let before: [i32; 4] = WAYS.map(|o| rd(s + o));
        own::stick()(x, y, size, step, s, a, b, c, d, e);
        for (o, v) in WAYS.into_iter().zip(before) {
            if v > 0 && rd::<i32>(s + o) == v + 1 {
                wr(s + o, v + n);
            }
        }
        if n == 0 {
            for (o, size) in [(0x08, 16), (0x20, 4), (0x38, 4), (0x50, 4), (0x68, 4), (0x80, 4)] {
                let (p, count): (u64, u32) = (rd(s + o), rd(s + o + 8));
                if p != 0 && (2..64).contains(&count) {
                    std::ptr::copy((p + 2 * size) as *const u8, (p + size) as *mut u8, (count as usize - 2) * size as usize);
                    wr(s + o + 8, count - 1);
                }
            }
        }
    }
}

// --- Numbers in the game's program -----------------------------------------------------------------------------------------------

/// A number in the game's program: the code from..to that reads it, where it lies, what it is, what it does.
struct Slot(u32, u32, u32, f32, Goes);
const SLOTS: &[Slot] = &[
    // The feathers' control: how long a part of Trico's body counts as opened.
    Slot(0x5b0464, 0x5b046c, 0x14ee1ec, 0.85, Keeps),
    // Grass coming and going with the distance.
    Slot(0xe67687, 0xe6768f, 0x14f1d18, 0.2, Takes),
    // Dust and sparks laid along a moving thing's way: from half a piece of it on there is one more.
    Slot(0x9b9b52, 0x9b9b5a, 0x14efe74, 0.5, Adds),
    // The core in the last tower: its colour, the marks of hits on it, its points, its light.
    Slot(0x8ce6c5, 0x8ce6cd, 0x14ef8b0, 0.1, Takes),
    Slot(0x8cedd1, 0x8cedd9, 0x14ef8c8, 0.9, Keeps),
    Slot(0x8ced87, 0x8ced8f, 0x14ef8b4, 0.5, Takes),
    Slot(0x8cedb3, 0x8cedbb, 0x14ef8c4, 0.95, Keeps),
    Slot(0x8cece9, 0x8cecf1, 0x14ef8c4, 0.95, Keeps),
    Slot(0x8cf1f6, 0x8cf1fe, 0x14ef8b0, 0.1, Takes),
    Slot(0x8cf147, 0x8cf14f, 0x14ef8c8, 0.9, Keeps),
];

struct Filled {
    at: u64,
    own: [f32; 4],
    goes: Goes,
}
static FILLED: Mutex<Vec<Filled>> = Mutex::new(Vec::new());

// --- Numbers in registers --------------------------------------------------------------------------------------------------------

/// Where a number is held: the lowest of a vector register's, or the lower half of a whole one (in the processor's own numbering).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Reg {
    X(u8),
    G(u8),
    /// The upper half of a whole one.
    H(u8),
}
use Reg::*;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum When {
    Before,
    After,
}
use When::*;

/// The registers at a place.
pub struct Held {
    whole: *mut u64,
    vector: *mut [f32; 8],
}
impl Held {
    fn whole(&mut self, r: u8) -> &mut u64 {
        // SAFETY: sixteen of them, as `common` put them down.
        unsafe { &mut *self.whole.add(r as usize & 15) }
    }
    fn get(&mut self, r: Reg) -> f32 {
        match r {
            // SAFETY: as above.
            X(r) => unsafe { (*self.vector.add(r as usize & 15))[0] },
            G(r) => f32::from_bits(*self.whole(r) as u32),
            H(r) => f32::from_bits((*self.whole(r) >> 32) as u32),
        }
    }
    fn set(&mut self, r: Reg, v: f32) {
        let v32 = v.to_bits() as u64;
        match r {
            // SAFETY: as above.
            X(r) => unsafe { (*self.vector.add(r as usize & 15))[0] = v },
            G(r) => *self.whole(r) = *self.whole(r) & !0xffff_ffff | v32,
            H(r) => *self.whole(r) = *self.whole(r) & 0xffff_ffff | v32 << 32,
        }
    }
    fn change(&mut self, r: Reg, goes: Goes, k: f32) {
        let v = of(self.get(r), goes, k);
        self.set(r, v);
    }
    /// `r` holds something times a number that lies at a register's address + `off`: as if that number were right for the frame.
    fn times(&mut self, r: Reg, base: u8, off: u64, goes: Goes, k: f32) {
        // SAFETY: the game's instruction there has just read it.
        let m = unsafe { std::ptr::read_unaligned((*self.whole(base) + off) as *const f32) };
        if m != 0.0 {
            let v = self.get(r) * of(m, goes, k) / m;
            self.set(r, v);
        }
    }
}

/// What is changed at a place: registers with numbers, or something of its own.
pub enum Change {
    All(&'static [(Reg, Goes)]),
    Own(fn(&mut Held, f32)),
}
use Change::*;

/// A place in the game's code: the instruction there, the sum of its bytes and those after it (`native::patch::sum` of 16), and what is changed
/// before or after it.
pub struct Place(pub u32, pub u32, pub When, pub Change);

const PLACES: &[Place] = &[
    // How many frames each button has been held (the player's sensor, 0x72d170): a tap and a hold are told apart by it. One on the first frame.
    Place(0x72ea11, 0x0, Before, Own(|h, _| {
        let n = *h.whole(0) as i32;
        if n > 1 {
            *h.whole(0) = (n - 1 + gone()) as u32 as u64;
        }
    })),
    // What swings on the processor (chains, vines, branches, planted feathers; `SwingExt`): the share of its speed it keeps, how fast it is shown.
    Place(0xe69710, 0x0, After, All(&[(X(3), Keeps)])),
    Place(0xe6a31b, 0x0, After, All(&[(X(1), Takes)])),
    // Leaves, plants and pieces of cloth of the places (`VertexCluster`): how fast they follow the wind and what pushes them, and come and go.
    Place(0xd7d916, 0x0, After, All(&[(G(7), Takes)])),
    Place(0xd7d923, 0x0, After, All(&[(G(2), Takes)])),
    Place(0xd7d949, 0x0, Before, All(&[(G(7), Takes), (G(2), Takes)])),
    Place(0xd7d705, 0x0, After, Own(|h, k| h.times(X(1), 14, 0x60, Takes, k))),
    // What moves through grass, feathers and leaves pushes them by its way in a frame (`WindSendExt`).
    Place(0xe5662d, 0x0, Before, All(&[(X(5), Way), (X(6), Way), (X(7), Way), (G(0), Way), (G(1), Way), (G(2), Way)])),
    Place(0xe1aadd, 0x0, Before, All(&[(X(2), Way), (X(4), Way), (X(6), Way)])),
    // Blood, dirt and water it leaves there, so much a frame; what says so sends them once.
    Place(0xe566e5, 0x0, Before, Own(|h, k| {
            if *h.whole(2) & 0x1000 == 0 {
                [G(0), H(0), G(1)].into_iter().for_each(|r| h.change(r, Adds, k));
            }
        })),
    // The wind on skins, and on what receives it (the boy's head and clothes).
    Place(0xe2d4f9, 0x0, After, All(&[(X(5), Takes)])),
    Place(0xe2d504, 0x0, After, All(&[(X(5), Takes)])),
    Place(0xe1b428, 0x0, After, Own(|h, k| h.times(X(1), 1, 0, Takes, k))),
    // What floats stirs up the water.
    Place(0x8e43b0, 0x0, Before, All(&[(X(0), Adds)])),
    // The blinking light of the core in the last tower.
    Place(0x8cf1d6, 0x0, Before, All(&[(X(1), Takes)])),
    // The camera's springs: how fast it sets out (0xba2f70 for places, distance and view, 0xba3d90 for directions).
    Place(0xba3862, 0x0, Before, All(&[(X(3), Takes)])),
    Place(0xba431b, 0x0, Before, All(&[(X(3), Takes)])),
];

/// How often each place was passed since the last look.
static PASSED: [AtomicU32; 128] = [const { AtomicU32::new(0) }; 128];

/// Bytes at a place that are checked.
const CHECKED: usize = 16;

/// The one way in for all places: `whole` holds the whole registers in their own order, `vector` the vector registers.
extern "sysv64" fn change(index: u32, whole: *mut u64, vector: *mut [f32; 8]) {
    let p = &PLACES[index as usize];
    PASSED[index as usize].fetch_add(1, Relaxed);
    let k = length();
    if k == 1.0 {
        return;
    }
    let mut h = Held { whole, vector };
    match p.3 {
        All(l) => l.iter().for_each(|(r, goes)| h.change(*r, *goes, k)),
        Own(f) => f(&mut h, k),
    }
}

/// Puts all registers down, calls `ours` with eax (the place's number), the whole registers and the vector ones, and takes them up again. On the
/// stack above the return address: the flags, then the red zone of the function it is in.
fn common(at: u64, ours: u64) -> Result<Vec<u8>, String> {
    use iced_x86::code_asm::*;
    let mut a = CodeAssembler::new(64).map_err(|e| e.to_string())?;
    let mut code = || -> Result<(), iced_x86::IcedError> {
        // (r15 first, so that rax lies lowest: the processor's own numbering.)
        for r in [r15, r14, r13, r12, r11, r10, r9, r8, rdi, rsi, rbp, rsp, rbx, rdx, rcx, rax] {
            a.push(r)?;
        }
        a.mov(rbp, rsp)?;
        a.sub(rsp, 16 * 32)?;
        a.and(rsp, -32)?;
        let v = [ymm0, ymm1, ymm2, ymm3, ymm4, ymm5, ymm6, ymm7, ymm8, ymm9, ymm10, ymm11, ymm12, ymm13, ymm14, ymm15];
        for (i, r) in v.iter().enumerate() {
            a.vmovups(ymmword_ptr(rsp + 32 * i as i32), *r)?;
        }
        a.vzeroupper()?;
        a.cld()?;
        // (The place's number is above the return address.)
        a.mov(edi, dword_ptr(rbp + 16 * 8 + 8))?;
        a.mov(rsi, rbp)?;
        a.mov(rdx, rsp)?;
        a.mov(rax, ours)?;
        a.call(rax)?;
        for (i, r) in v.iter().enumerate() {
            a.vmovups(*r, ymmword_ptr(rsp + 32 * i as i32))?;
        }
        a.mov(rsp, rbp)?;
        for r in [rax, rcx, rdx, rbx] {
            a.pop(r)?;
        }
        // (The stack's own is where it is.)
        a.lea(rsp, ptr(rsp + 8))?;
        for r in [rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15] {
            a.pop(r)?;
        }
        a.ret()
    };
    code().map_err(|e| e.to_string())?;
    a.assemble(at).map_err(|e| e.to_string())
}

/// Leads the instruction at `off` through a trampoline that calls `common` with `index` before it or after it.
fn lead(p: &mut Patcher, off: usize, when: When, index: u32, common: u64) -> Result<(), String> {
    use iced_x86::code_asm::*;
    use iced_x86::{Decoder, DecoderOptions, FlowControl};
    let ip = p.base + off as u64;
    let mut dec = Decoder::with_ip(64, &p.image[off..off + 32], ip, DecoderOptions::NONE);
    let (mut moved, mut len) = (Vec::new(), 0);
    while len < 5 {
        let i = dec.decode();
        if i.is_invalid() || i.flow_control() != FlowControl::Next {
            return Err(format!("+{off:#x}: no room for a jump"));
        }
        len += i.len();
        moved.push(i);
    }
    let at = p.next_trampoline();
    let mut a = CodeAssembler::new(64).map_err(|e| e.to_string())?;
    let mut code = || -> Result<(), iced_x86::IcedError> {
        let call = |a: &mut CodeAssembler| -> Result<(), iced_x86::IcedError> {
            // (Not `sub`: the flags are the game's until they are put away.)
            a.lea(rsp, ptr(rsp - 128))?;
            a.pushfq()?;
            a.push(index as i32)?;
            a.call(common)?;
            a.lea(rsp, ptr(rsp + 8))?;
            a.popfq()?;
            a.lea(rsp, ptr(rsp + 128))
        };
        if when == Before {
            call(&mut a)?;
        }
        for (n, i) in moved.iter().enumerate() {
            a.add_instruction(*i)?;
            if n == 0 && when == After {
                call(&mut a)?;
            }
        }
        a.jmp(ip + len as u64)
    };
    code().map_err(|e| format!("+{off:#x}: {e}"))?;
    let code = a.assemble(at).map_err(|e| format!("+{off:#x}: {e}"))?;
    p.emit_trampoline(&code).ok_or("no room near the game's code")?;
    let way = i32::try_from(at as i64 - (ip as i64 + 5)).map_err(|_| "out of reach")?;
    p.image[off] = 0xE9;
    p.image[off + 1..off + 5].copy_from_slice(&way.to_le_bytes());
    // (Never run: what jumps between them was looked for when the place was chosen.)
    p.image[off + 5..off + len].fill(0xCC);
    Ok(())
}

pub fn patch(p: &mut Patcher) {
    static COMMON: AtomicU64 = AtomicU64::new(0);
    if std::env::var("TLG_SHARES").is_ok_and(|v| v == "0") {
        ON.store(false, Relaxed);
    }
    let mut done = 0;
    for &Slot(lo, hi, at, value, goes) in SLOTS {
        let Some(b) = p.image.get(at as usize..at as usize + 16) else { continue };
        let own: [f32; 4] = std::array::from_fn(|i| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()));
        if own[0] != value {
            crate::warn!("shares: +{at:#x} holds {}, not {value}; left as it is", own[0]);
            continue;
        }
        let Some(slot) = p.alloc_data(&own.map(|v| v.to_le_bytes()).concat()) else { return crate::warn!("shares: no room for more") };
        if crate::native::patch::redirect(p, lo, hi, at as u64, slot - p.base) == 0 {
            crate::warn!("shares: +{lo:#x} doesn't read +{at:#x}; left as it is");
            continue;
        }
        // (Only what is one number is changed: the three beside it are there for code that reads four alike.)
        let own = if own.iter().all(|v| *v == own[0]) { own } else { [own[0], 0.0, 0.0, 0.0] };
        FILLED.lock().push(Filled { at: slot, own, goes });
        done += 1;
    }
    if let Err(e) = crate::native::patch::install(p, &[table()]) {
        crate::warn!("shares: {e}");
    }
    let made = common(p.next_trampoline(), change as *const () as usize as u64).and_then(|c| p.emit_trampoline(&c).ok_or("no room near the game's code".into()));
    match made {
        Ok(at) => COMMON.store(at, Relaxed),
        Err(e) => return crate::warn!("shares: {e}"),
    }
    for (i, r) in PLACES.iter().enumerate() {
        let off = r.0 as usize;
        let sum = p.image.get(off..off + CHECKED).map(crate::native::patch::sum);
        if sum != Some(r.1) {
            crate::warn!("shares: other code at +{off:#x} ({:#x}); left as it is", sum.unwrap_or(0));
            continue;
        }
        match lead(p, off, r.2, i as u32, COMMON.load(Relaxed)) {
            Ok(()) => done += 1,
            Err(e) => crate::warn!("shares: {e}; left as it is"),
        }
    }
    crate::info!("shares: {done} of {} numbers a frame made numbers a time", SLOTS.len() + PLACES.len());
}

pub fn command(s: &str) -> Result<(), String> {
    match s {
        "on" | "off" => {
            ON.store(s == "on", Relaxed);
            crate::info!("shares: {}", if s == "on" { "by time" } else { "a frame, as the game has them" });
        }
        "tell" => {
            let l: Vec<String> = PLACES.iter().zip(&PASSED).map(|(p, n)| (p, n.swap(0, Relaxed))).map(|(p, n)| format!("+{:x} {n}", p.0)).collect();
            crate::info!("shares: a frame is {:.4} of the console's; passed: {}", length(), l.join(", "));
        }
        _ => return Err("pretend shares on|off|tell".into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_add_up() {
        for k in [1.0f32 / 15.0, 0.125, 0.25, 0.5, 1.7] {
            // What is left after as many frames as make one of the console's.
            let n = 1.0 / k;
            assert!((of(0.9, Keeps, k).powf(n) - 0.9).abs() < 1e-4);
            assert!((1.0 - (1.0 - of(0.03, Takes, k)).powf(n) - 0.03).abs() < 1e-4);
            assert_eq!(of(1.0, Takes, k), 1.0);
        }
        // v = f (v + dt a), eight small steps for one.
        let (f, k, dt, a) = (0.9f32, 0.125f32, 1.0f32 / 30.0, 7.0f32);
        let big = f * (2.0 + dt * a);
        let mut v = 2.0f32;
        for _ in 0..8 {
            v = f.powf(k) * (v + dt * k * a * force(f, k));
        }
        assert!((v - big).abs() < 1e-3, "{v} {big}");
    }

    /// Code of the game's kind is led through `common`: the number changes, everything else stays.
    #[test]
    fn registers_stay() {
        use iced_x86::code_asm::*;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        static SEEN: Mutex<Option<(u32, [u64; 16], [f32; 8])>> = Mutex::new(None);
        extern "sysv64" fn ours(index: u32, whole: *mut u64, vector: *mut [f32; 8]) {
            // SAFETY: as `common` puts them down.
            unsafe {
                *SEEN.lock() = Some((index, std::array::from_fn(|i| *whole.add(i)), *vector.add(3)));
                (*vector.add(3))[0] = 42.0;
                *whole.add(7) = 77;
            }
        }
        const SIZE: usize = 0x20000;
        // SAFETY: memory of the test's own, for code.
        let m = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as u64;
        assert!(m != 0);
        let image = unsafe { std::slice::from_raw_parts_mut(m as *mut u8, 0x1000) };
        let tramp = unsafe { std::slice::from_raw_parts_mut((m + 0x1000) as *mut u8, SIZE - 0x1000) };
        // fn(out): fills registers, passes the place, writes them down.
        let mut a = CodeAssembler::new(64).unwrap();
        let mut constant = a.create_label();
        a.push(rbx).unwrap();
        a.push(rdi).unwrap();
        for (i, r) in [rax, rcx, rdx, rbx, rsi, r8, r9, r10, r11].iter().enumerate() {
            a.mov(*r, 0x1000 + i as i64).unwrap();
        }
        a.vmovups(ymm3, ymmword_ptr(constant)).unwrap();
        a.vmovups(ymm7, ymmword_ptr(constant)).unwrap();
        a.mov(qword_ptr(rsp - 8), 0x55).unwrap();
        a.stc().unwrap();
        let mut place = a.create_label();
        a.set_label(&mut place).unwrap();
        // (Four bytes, then three: both are moved. The flags go through.)
        a.vaddss(xmm5, xmm3, xmm3).unwrap();
        a.lea(rdx, ptr(rdx + 1)).unwrap();
        a.setc(al).unwrap();
        a.mov(rcx, qword_ptr(rsp - 8)).unwrap();
        a.mov(r11, rdi).unwrap();
        a.pop(rdi).unwrap();
        for (i, r) in [rax, rcx, rdx, rbx, rsi, r8, r9, r10, r11].iter().enumerate() {
            a.mov(qword_ptr(rdi + 8 * i as i32), *r).unwrap();
        }
        a.vmovups(ymmword_ptr(rdi + 0x80), ymm3).unwrap();
        a.vmovups(ymmword_ptr(rdi + 0xa0), ymm7).unwrap();
        a.vmovups(ymmword_ptr(rdi + 0xc0), ymm5).unwrap();
        a.pop(rbx).unwrap();
        a.vzeroupper().unwrap();
        a.ret().unwrap();
        a.set_label(&mut constant).unwrap();
        let bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        a.db(&bytes).unwrap();
        let r = a.assemble_options(m, iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
        let off = (r.label_ip(&place).unwrap() - m) as usize;
        image[..r.inner.code_buffer.len()].copy_from_slice(&r.inner.code_buffer);
        for when in [After, Before] {
            let mut p = Patcher { image: &mut *image, base: m, tls_slot_disp: 0, tramp_base: m + 0x1000, tramp: &mut *tramp, tramp_used: 0, data_used: 0 };
            p.image[..r.inner.code_buffer.len()].copy_from_slice(&r.inner.code_buffer);
            let c = common(p.next_trampoline(), ours as *const () as usize as u64).unwrap();
            let at = p.emit_trampoline(&c).unwrap();
            lead(&mut p, off, when, 9, at).unwrap();
            #[repr(align(32))]
            struct Out([u64; 32]);
            let mut out = Out([0; 32]);
            // SAFETY: the code just made.
            unsafe {
                let f: extern "sysv64" fn(*mut u64) = std::mem::transmute(m);
                f(out.0.as_mut_ptr());
            }
            let seen = SEEN.lock().take().unwrap();
            assert_eq!(seen.0, 9);
            assert_eq!((seen.1[0], seen.1[1], seen.1[2], seen.1[3], seen.1[6], seen.1[8]), (0x1000, 0x1001, 0x1002, 0x1003, 0x1004, 0x1005));
            assert_eq!(seen.2, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
            // (al: the carry that was set before; rcx: what lay in the red zone; rdx: counted on by the second moved instruction.)
            assert_eq!(out.0[..9], [0x1001, 0x55, 0x1003, 0x1003, 0x1004, 0x1005, 0x1006, 0x1007, 77]);
            let v = |i: usize| -> [f32; 8] { std::array::from_fn(|j| f32::from_bits((out.0[i / 8 + j / 2] >> (j % 2 * 32)) as u32)) };
            assert_eq!(v(0x80), [42.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
            assert_eq!(v(0xa0), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
            assert_eq!(v(0xc0)[0], if when == Before { 84.0 } else { 2.0 });
        }
    }
}
