//! Device memory in blocks, handed out in pieces: best fit in an ordered list of holes. (Tried on 2026-12-22 and left: the fullest block
//! first, blocks of 64 MB, images drawn into apart from those only read: over a tour of the lamps the card held 5 % less on the mean and
//! more at the most, with eight times as many slow block allocations.) What the system leaves this program of the card
//! (`VK_EXT_memory_budget`) is kept to for textures: beyond 97 % of it they lie in the processor's memory. (From another port, `crates/gpu/src/vk/memory.rs`, 2026-12-24 and as of 5e3bc4f,
//! 2026-12-26: blocks that rest, smaller ones in the PC's memory, no call into the driver while others wait.)

use super::err;
use crate::gpu_log;
use ash::vk::{self, Handle};
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::time::Instant;

const BLOCK: u64 = 128 << 20;
/// The same in the PC's memory, where little is kept for long: what is on its way to the card, and what comes back from there. (With 128 MiB there as well 896 lay in the PC's memory for 241 in use, 128 of them for one small
/// buffer that is read back; 2026-12-25.)
const SMALL: u64 = 16 << 20;
/// What is on its way to the card by itself, in blocks of this size: a picture of 4096 x 4096 with its levels takes 22 MiB. (Until 2026-12-28 each piece of more than 4 MiB had a block of its own, which the driver
/// was asked for in the middle of play: 24 ms on the mean for one of 29 MiB.)
const ON_ITS_WAY: u64 = 32 << 20;
/// Those blocks keep to themselves, so that they are empty again as soon as what lay in them is over.
const PASSING: u8 = 9;
/// So many of them stay though nothing lies in them, and one of each other kind that comes and goes in play (`ahead`).
const PASSING_READY: usize = 4;
/// On a card with less than so much of its own memory large pieces lie alone and small ones in small blocks, each for pieces of about one size: images come and go with the player's way, in sizes from
/// kilobytes to many megabytes, and in blocks of 128 MiB for all of them a third of what the card gave lay in holes (2.4 GB used, 3.3 taken). A large card has that to spare and is spared the calls into
/// the driver. (The sizes are another port's, found there by trying them on what a run asked for.)
const SMALL_CARD: u64 = 7 << 30;
/// How large a block is, and from how many bytes on a piece has one of its own: data; images that are only read; those the device writes.
fn shares(linear: bool, read: bool) -> (u64, u64) {
    match (linear, read) {
        (true, _) => (32 << 20, 8 << 20),
        (_, true) => (8 << 20, 1 << 20),
        _ => (16 << 20, 2 << 20),
    }
}
/// What shares a block there: data; images of about one size, those only read apart from those the device writes.
fn class(size: u64, linear: bool, read: bool) -> u8 {
    match size {
        _ if linear => 0,
        0..0x4_0000 => 1 + 2 * read as u8,
        _ => 2 + 2 * read as u8,
    }
}

/// How long a block with nothing in it rests before the system gets it back: in the PC's memory, in the card's, in the part of the card's the processor writes directly. A call into the driver for one takes milliseconds, and
/// until 2026-12-25 whoever needed memory waited meanwhile. (After other ports.)
const REST: [std::time::Duration; 3] = [std::time::Duration::from_secs(20), std::time::Duration::from_secs(10), std::time::Duration::from_secs(3)];

/// `GPU_REST=now`, for tests: nothing rests, each block goes back the moment nothing lies in it. Whatever still used something let go then reaches for memory that isn't there, and the card says so (`fault`); otherwise
/// that shows only when a block happens to go seconds later, or never.
pub(super) fn nothing_rests() -> bool {
    static NOW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *NOW.get_or_init(|| std::env::var("GPU_REST").is_ok_and(|v| v.trim() == "now"))
}

/// What a piece of memory is for. (Only ever printed.)
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Thing {
    /// Its size, levels, layers, the format's number, how it is used.
    Image(u32, u32, u32, u32, u32, u8),
    Buffer(u64, &'static str),
}

/// What lies in the blocks and what lay there lately, by the device's own addresses: for the day it says that it reached for one where nothing is (`fault`).
#[derive(Default)]
struct Diary {
    /// Each block: its handle, its address, its size and kind, when it was given back.
    blocks: Vec<(u64, u64, u64, u32, bool, Option<Instant>)>,
    /// By block and place in it: how long, what, since when.
    there: HashMap<(u64, u64), (u64, Thing, Instant)>,
    /// The same with when it went: the last so many.
    gone: VecDeque<((u64, u64), u64, Thing, Instant, Instant)>,
}
const REMEMBERED: usize = 20_000;
impl Diary {
    fn tell(&self, a: u64) -> Option<String> {
        let ago = |t: Instant| format!("{:.3} s", t.elapsed().as_secs_f64());
        let mut out = Vec::new();
        for b in self.blocks.iter().rev().filter(|b| (b.1..b.1 + b.2).contains(&a)).take(3) {
            let o = a - b.1;
            out.push(format!("byte {o} of a block of {} KiB (type {}, {}){}", b.2 >> 10, b.3, if b.4 { "plain data" } else { "pictures" }, b.5.map_or(String::new(), |t| format!(", given back {} ago", ago(t)))));
            out.extend(self.there.iter().filter(|(k, x)| k.0 == b.0 && b.5.is_none() && (k.1..k.1 + x.0).contains(&o)).map(|(k, x)| format!("there lies {:?} at {} for {}", x.1, k.1, ago(x.2))));
            out.extend(self.gone.iter().rev().filter(|g| g.0.0 == b.0 && (g.0.1..g.0.1 + g.1).contains(&o)).take(4).map(|g| format!("there lay {:?} at {} until {} ago, for {:.3} s", g.2, g.0.1, ago(g.4), (g.4 - g.3).as_secs_f64())));
        }
        (!out.is_empty()).then(|| out.join("; "))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Fastest for the device.
    Device,
    /// Written by the processor in order, read by the device: in video memory where that can be written directly.
    Upload,
    /// The same, for the device to copy from: never in video memory's directly written part, which is small on many PCs.
    Staging,
    /// Written by the device, read by the processor.
    Readback,
}

#[derive(Clone, Copy, Debug)]
pub struct Memory {
    pub(crate) raw: vk::DeviceMemory,
    pub(crate) offset: u64,
    pub(crate) size: u64,
    pub(crate) ptr: *mut u8,
    block: u32,
    /// In the card's own memory.
    pub(crate) card: bool,
}

impl Memory {
    pub(crate) const NONE: Memory = Memory { raw: vk::DeviceMemory::null(), offset: 0, size: 0, ptr: std::ptr::null_mut(), block: u32::MAX, card: false };
}

unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}

/// A piece of memory the processor can write.
#[derive(Clone, Copy, Debug)]
pub struct MappedRange {
    pub ptr: *mut u8,
    pub size: u64,
}

struct Block {
    raw: vk::DeviceMemory,
    size: u64,
    ptr: *mut u8,
    ty: u32,
    /// Images laid out for speed and plain data never share a block.
    linear: bool,
    /// What it is for on a small card (`class`; 0 elsewhere).
    class: u8,
    /// (offset, size), by offset.
    holes: Vec<(u64, u64)>,
    whole: bool,
    /// Nothing has lain in it since then.
    empty: Option<Instant>,
}

pub(crate) struct Allocator {
    props: vk::PhysicalDeviceMemoryProperties,
    blocks: Mutex<Vec<Option<Block>>>,
    direct: u64,
    /// Buffers may be asked for their addresses.
    addresses: bool,
    used: std::sync::atomic::AtomicU64,
    direct_used: std::sync::atomic::AtomicU64,
    /// When the driver last refused a block of the card's memory that is written directly: other programs use the same small part of it (214 MiB in all where the board doesn't
    /// open up the whole card). Not asked for again for a while: seen refused a hundred times in a run, once for each new piece.
    direct_refused: Mutex<Option<std::time::Instant>>,
    /// Which kinds of blocks there have to be empty ones of (`ahead`): the memory type, plain data or images, the class. How many, and how large.
    ready: Vec<((u32, bool, u8), usize, u64)>,
    /// The thread that makes them, to be told when one is needed (`keep_ready`).
    readies: std::sync::OnceLock<std::thread::Thread>,
    /// For tests: so much of the card's own memory and no more, as a smaller card has (`GPU_CARD_MB`); 0: as much as it gives.
    card_limit: u64,
    /// Blocks of the card's memory refused for that limit or the system's budget.
    pub refused: std::sync::atomic::AtomicU64,
    /// Where to ask how much of each heap the system leaves this program and how much it uses (`VK_EXT_memory_budget`).
    budget: Option<(ash::Instance, vk::PhysicalDevice)>,
    /// The last answer: when, each heap's budget and use, and what has been taken since.
    budget_seen: Mutex<Option<(std::time::Instant, [u64; vk::MAX_MEMORY_HEAPS], [u64; vk::MAX_MEMORY_HEAPS], u64)>>,
    /// For tests: the system said to leave so much of the card and no more, as to a smaller card (`GPU_BUDGET_MB`); 0: what it says.
    budget_pretended: u64,
    diary: Mutex<Diary>,
}

unsafe impl Send for Allocator {}
unsafe impl Sync for Allocator {}

impl Allocator {
    pub fn new(props: vk::PhysicalDeviceMemoryProperties, addresses: bool, direct: u64, budget: Option<(ash::Instance, vk::PhysicalDevice)>) -> Allocator {
        let card_limit = std::env::var("GPU_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(0, |mb| mb << 20);
        if card_limit != 0 {
            gpu_log!(0, "the card's memory held to {} MiB (GPU_CARD_MB)", card_limit >> 20);
        }
        let budget_pretended = std::env::var("GPU_BUDGET_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(0, |mb| mb << 20);
        if budget_pretended != 0 {
            gpu_log!(0, "what the system leaves of the card taken as {} MiB at most (GPU_BUDGET_MB){}", budget_pretended >> 20,
                if budget.is_some() { "" } else { ", but the driver tells no budget" });
        }
        let mut a = Allocator { props, blocks: Mutex::new(Vec::new()), direct, addresses, used: Default::default(), direct_used: Default::default(), direct_refused: Default::default(), ready: Vec::new(), readies: Default::default(), card_limit, refused: Default::default(), budget, budget_seen: Mutex::new(None),
            budget_pretended, diary: Default::default() };
        a.ready = a.to_be_ready();
        a
    }

    /// What lies or lay at one of the device's addresses.
    pub fn tell(&self, a: u64) -> Option<String> {
        self.diary.lock().tell(a)
    }
    /// A block's address: that of a buffer laid over its beginning for a moment. 0 where it has none.
    fn address(&self, dev: &ash::Device, raw: vk::DeviceMemory, ty: u32, size: u64) -> u64 {
        if !self.addresses || size < 256 {
            return 0;
        }
        // SAFETY: plain object creation; nothing uses the buffer.
        unsafe {
            let Ok(b) = dev.create_buffer(&vk::BufferCreateInfo::default().size(256).usage(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::TRANSFER_SRC), None) else { return 0 };
            let fits = dev.get_buffer_memory_requirements(b).memory_type_bits & 1 << ty != 0;
            let a = if fits && dev.bind_buffer_memory(b, raw, 0).is_ok() { dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b)) } else { 0 };
            dev.destroy_buffer(b, None);
            a
        }
    }

    pub fn used(&self) -> (u64, u64) {
        let reserved = self.blocks.lock().iter().flatten().map(|b| b.size).sum();
        (self.used.load(std::sync::atomic::Ordering::Relaxed), reserved)
    }

    /// How much of a heap the system leaves this program and how much it uses (asked at most four times a second, with what has been taken
    /// since): none without the extension, or where the answer makes no sense.
    fn heap_budget(&self, heap: u32) -> Option<(u64, u64)> {
        let (instance, pdev) = self.budget.as_ref()?;
        let mut seen = self.budget_seen.lock();
        if seen.as_ref().is_none_or(|s| s.0.elapsed().as_millis() >= 250) {
            let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
            // SAFETY: a plain query of the device the extension was asked for on.
            unsafe { instance.get_physical_device_memory_properties2(*pdev, &mut p) };
            *seen = Some((std::time::Instant::now(), b.heap_budget, b.heap_usage, 0));
        }
        let s = seen.as_ref()?;
        let (mut budget, use_) = (s.1[heap as usize], s.2[heap as usize] + s.3);
        if self.budget_pretended != 0 && self.props.memory_heaps[heap as usize].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            budget = budget.min(self.budget_pretended);
        }
        (budget >= 256 << 20 && budget <= self.props.memory_heaps[heap as usize].size).then_some((budget, use_))
    }

    /// The card's largest heap: what the system leaves this program of it and how much it uses.
    pub fn card_budget(&self) -> Option<(u64, u64)> {
        let heaps = &self.props.memory_heaps[..self.props.memory_heap_count as usize];
        let i = (0..heaps.len()).filter(|&i| heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).max_by_key(|&i| heaps[i].size)?;
        self.heap_budget(i as u32)
    }

    /// Whether a memory type lies in the card's own memory.
    fn on_card(&self, ty: u32) -> bool {
        let t = self.props.memory_types[ty as usize];
        self.props.memory_heaps[t.heap_index as usize].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
    }

    fn small_card(&self) -> bool {
        let heaps = &self.props.memory_heaps[..self.props.memory_heap_count as usize];
        let most = heaps.iter().filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|h| h.size).max().unwrap_or(0);
        (if self.card_limit != 0 { most.min(self.card_limit) } else { most }) < SMALL_CARD
    }

    /// Blocks that are to be there before anybody needs them.
    ///
    /// The driver takes a few milliseconds for a block as a rule, and 50 to 285 now and then (this port's logs of 2026-12-27 and 28: 76 blocks of 128 MiB took 12 ms on the mean and 142 at the most), and whoever draws waited for that in
    /// the middle of play. (After the owner's ports of another port, `READY`, and another port, `stock`.)
    fn to_be_ready(&self) -> Vec<((u32, bool, u8), usize, u64)> {
        let mut l = Vec::new();
        let first = |k: Kind| self.types(k, u32::MAX).first().copied();
        if let Some(ty) = first(Kind::Staging).filter(|t| !self.on_card(*t)) {
            l.push(((ty, true, PASSING), PASSING_READY, ON_ITS_WAY));
        }
        if let Some(ty) = first(Kind::Device).filter(|t| self.on_card(*t)) {
            if self.small_card() {
                l.push(((ty, true, 0), 1, shares(true, false).0));
                l.extend([(4u8, true), (2, false)].map(|(c, read)| ((ty, false, c), 1, shares(false, read).0)));
            } else {
                l.extend([true, false].map(|linear| ((ty, linear, 0), 1, BLOCK)));
            }
        }
        l
    }
    /// How many empty blocks of a kind stay.
    fn stay(&self, kind: (u32, bool, u8)) -> usize {
        self.ready.iter().find(|r| r.0 == kind).map_or(1, |r| r.1)
    }
    /// Sees to it that they are there, on a thread of its own, which nobody waits for.
    pub fn keep_ready(&self, dev: &ash::Device) -> ! {
        let _ = self.readies.set(std::thread::current());
        loop {
            self.ahead(dev);
            std::thread::park_timeout(std::time::Duration::from_secs(1));
        }
    }
    /// One of them is in use now.
    fn one_less(&self) {
        if let Some(t) = self.readies.get() {
            t.unpark();
        }
    }
    /// Makes those that are missing, one after the other. Not of the card's memory where that is nearly full.
    fn ahead(&self, dev: &ash::Device) {
        let tight = self.card_budget().is_some_and(|(budget, used)| used > budget / 100 * 70);
        for &(kind, n, bytes) in &self.ready {
            let there = || self.blocks.lock().iter().flatten().filter(|b| (b.ty, b.linear, b.class) == kind && !b.whole && b.empty.is_some()).count();
            if self.on_card(kind.0) && (tight || self.card_limit != 0 && self.blocks.lock().iter().flatten().filter(|b| self.on_card(b.ty)).map(|b| b.size).sum::<u64>() + bytes > self.card_limit / 100 * 80) {
                continue;
            }
            while there() < n {
                match self.block(dev, kind.0, kind.1, bytes) {
                    Ok(Some((raw, ptr))) => _ = self.keep(Block { raw, size: bytes, ptr, ty: kind.0, linear: kind.1, class: kind.2, holes: vec![(0, bytes)], whole: false, empty: Some(Instant::now()) }),
                    _ => return,
                }
            }
        }
    }

    /// What the blocks hold, by memory type and kind.
    pub fn census(&self) -> Vec<Census> {
        let mut out: Vec<Census> = Vec::new();
        for b in self.blocks.lock().iter().flatten() {
            let t = self.props.memory_types[b.ty as usize];
            let card = self.props.memory_heaps[t.heap_index as usize].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
            let free: u64 = b.holes.iter().map(|h| h.1).sum();
            let largest = b.holes.iter().map(|h| h.1).max().unwrap_or(0);
            let i = match out.iter().position(|c| (c.ty, c.linear, c.whole) == (b.ty, b.linear, b.whole)) {
                Some(i) => i,
                None => {
                    out.push(Census { ty: b.ty, card, linear: b.linear, whole: b.whole, blocks: 0, held: 0, used: 0, largest_hole: 0, emptier: 0 });
                    out.len() - 1
                }
            };
            let c = &mut out[i];
            c.blocks += 1;
            c.held += b.size;
            c.used += b.size - free;
            c.largest_hole = c.largest_hole.max(largest);
            c.emptier += (free * 2 > b.size) as u32;
        }
        out.sort_by_key(|c| (!c.card, c.ty, c.linear, c.whole));
        out
    }
}

/// Blocks of one memory type and kind: how many, what they hold and of it what is in use, the largest hole, how many are more than half empty.
#[derive(Clone, Copy, Debug)]
pub struct Census {
    pub ty: u32,
    /// In the card's own memory.
    pub card: bool,
    /// Plain data (else images laid out for speed).
    pub linear: bool,
    /// One piece a block, as large as it.
    pub whole: bool,
    pub blocks: u32,
    pub held: u64,
    pub used: u64,
    pub largest_hole: u64,
    pub emptier: u32,
}

impl Allocator {

    /// Memory types fit for a kind, best first.
    fn types(&self, kind: Kind, bits: u32) -> Vec<u32> {
        use vk::MemoryPropertyFlags as F;
        let direct_left = self.direct.saturating_sub(self.direct_used.load(std::sync::atomic::Ordering::Relaxed)) > self.direct / 4
            && (kind != Kind::Upload || self.direct_refused.lock().is_none_or(|t| t.elapsed().as_secs() >= 10));
        let mut l: Vec<(i32, u32)> = self
            .props
            .memory_types_as_slice()
            .iter()
            .enumerate()
            .filter(|(i, _)| bits & 1 << i != 0)
            .filter_map(|(i, t)| {
                let f = t.property_flags;
                let has = |x: F| f.contains(x);
                let s = match kind {
                    Kind::Device => has(F::DEVICE_LOCAL) as i32 * 4 - has(F::HOST_VISIBLE) as i32,
                    Kind::Upload if has(F::HOST_VISIBLE | F::HOST_COHERENT) => (has(F::DEVICE_LOCAL) && direct_left) as i32 * 4 - has(F::HOST_CACHED) as i32 - (has(F::DEVICE_LOCAL) && !direct_left) as i32 * 2,
                    Kind::Staging if has(F::HOST_VISIBLE | F::HOST_COHERENT) => 4 - has(F::DEVICE_LOCAL) as i32 * 4 - has(F::HOST_CACHED) as i32,
                    Kind::Readback if has(F::HOST_VISIBLE | F::HOST_COHERENT) => has(F::HOST_CACHED) as i32 * 4 - has(F::DEVICE_LOCAL) as i32,
                    _ => return None,
                };
                // (Memory for special uses comes after everything else.)
                let odd = (f & !(F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED)).is_empty();
                Some((if odd { s } else { s - 100 }, i as u32))
            })
            .collect();
        l.sort_by_key(|x| std::cmp::Reverse(x.0));
        l.into_iter().map(|x| x.1).collect()
    }

    /// `spill`: it may lie in the processor's memory once what the system leaves of the card is used up (images only read from: textures).
    /// What is drawn into stays on the card all the same: the 4K pictures drawn into in the processor's memory brought the game down to a
    /// few frames a second (a budget of 3.5 GB, `GPU_BUDGET_MB`, 2026-12-22).
    pub fn alloc(&self, dev: &ash::Device, req: vk::MemoryRequirements, kind: Kind, linear: bool, spill: bool, what: Thing) -> Result<Memory, String> {
        let types = self.types(kind, req.memory_type_bits);
        for &ty in &types {
            if let Some(m) = self.alloc_from(dev, req, ty, linear, spill, matches!(kind, Kind::Staging))? {
                self.used.fetch_add(m.size, std::sync::atomic::Ordering::Relaxed);
                self.diary.lock().there.insert((m.raw.as_raw(), m.offset), (m.size, what, Instant::now()));
                return Ok(m);
            }
        }
        Err(format!("out of memory for {} bytes ({kind:?})", req.size))
    }

    /// `passes`: it is on its way to the card, and soon gone again.
    fn alloc_from(&self, dev: &ash::Device, req: vk::MemoryRequirements, ty: u32, linear: bool, spill: bool, passes: bool) -> Result<Option<Memory>, String> {
        let align = req.alignment.max(1);
        let size = req.size.next_multiple_of(align.min(4096));
        let (block, from, class) = if !self.on_card(ty) && passes {
            (ON_ITS_WAY, ON_ITS_WAY, PASSING)
        } else if !self.on_card(ty) {
            (SMALL, SMALL / 4, 0)
        } else if self.small_card() {
            let (block, from) = shares(linear, spill);
            (block, from, class(size, linear, spill))
        } else {
            (BLOCK, BLOCK / 4, 0)
        };
        let big = size > from;
        let mut blocks = self.blocks.lock();
        if big {
            // One of about that size that rests: the smallest.
            let fits = |x: &Block| x.whole && x.empty.is_some() && x.ty == ty && x.linear == linear && x.size >= size && x.size - size <= size / 4;
            if let Some((_, i)) = blocks.iter().enumerate().filter_map(|(i, x)| x.as_ref().filter(|x| fits(x)).map(|x| (x.size, i))).min() {
                let x = blocks[i].as_mut().unwrap();
                x.empty = None;
                x.holes = if x.size > size { vec![(size, x.size - size)] } else { vec![] };
                return Ok(Some(Memory { raw: x.raw, offset: 0, size, ptr: x.ptr, block: i as u32, card: self.on_card(ty) }));
            }
        } else {
            // The smallest hole that fits.
            let mut best: Option<(u64, usize, usize, u64)> = None;
            for (b, x) in blocks.iter().enumerate() {
                let Some(x) = x else { continue };
                if x.ty != ty || x.linear != linear || x.class != class || x.whole {
                    continue;
                }
                for (h, &(o, n)) in x.holes.iter().enumerate() {
                    let at = o.next_multiple_of(align);
                    if at + size <= o + n && best.is_none_or(|y| n < y.0) {
                        best = Some((n, b, h, at));
                    }
                }
            }
            if let Some((_, b, h, at)) = best {
                let x = blocks[b].as_mut().unwrap();
                if x.empty.take().is_some() {
                    self.one_less();
                }
                let (o, n) = x.holes.remove(h);
                let mut i = h;
                if at > o {
                    x.holes.insert(i, (o, at - o));
                    i += 1;
                }
                if at + size < o + n {
                    x.holes.insert(i, (at + size, o + n - at - size));
                }
                return Ok(Some(Memory { raw: x.raw, offset: at, size, ptr: if x.ptr.is_null() { x.ptr } else { x.ptr.wrapping_add(at as usize) }, block: b as u32, card: self.on_card(ty) }));
            }
        }
        let t = self.props.memory_types[ty as usize];
        let heap = self.props.memory_heaps[t.heap_index as usize].size;
        let bytes = if big { size } else { block.min(heap / 16).max(size) };
        let held = |blocks: &[Option<Block>]| blocks.iter().flatten().filter(|b| self.on_card(b.ty)).map(|b| b.size).sum::<u64>();
        let mut now = held(&blocks);
        // (From here on others go on with the blocks there are: what comes now asks the driver.)
        drop(blocks);
        if self.card_limit != 0 && self.on_card(ty) {
            if now + bytes > self.card_limit && self.give_back(dev, t.heap_index) > 0 {
                now = held(&self.blocks.lock());
            }
            let held = now;
            if held + bytes > self.card_limit {
                if self.refused.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    gpu_log!(0, "memory type {ty}: {} MiB refused: {} of the card's {} MiB held (GPU_CARD_MB)", bytes >> 20, held >> 20, self.card_limit >> 20);
                }
                return Ok(None);
            }
        }
        // What the system leaves this program of the card's memory: beyond it, it would move pieces to and fro while drawing (a stall each
        // time); rather the next memory type that fits, as the card were full, for what may lie there.
        let full = || self.heap_budget(t.heap_index).filter(|(budget, use_)| use_ + bytes > budget / 100 * 97);
        if spill
            && self.on_card(ty)
            && full().is_some()
            && (self.give_back(dev, t.heap_index) == 0 || full().is_some())
            && let Some((budget, use_)) = full()
        {
            if self.refused.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                gpu_log!(0, "memory type {ty}: {} MiB refused: {} of the {} MiB the system leaves in use", bytes >> 20, use_ >> 20, budget >> 20);
            }
            return Ok(None);
        }
        let Some((raw, ptr)) = self.block(dev, ty, linear, bytes)? else { return Ok(None) };
        let holes = if bytes > size { vec![(size, bytes - size)] } else { vec![] };
        let i = self.keep(Block { raw, size: bytes, ptr, ty, linear, class, holes, whole: big, empty: None });
        Ok(Some(Memory { raw, offset: 0, size, ptr, block: i as u32, card: self.on_card(ty) }))
    }
    /// Memory of the driver's, mapped for its whole life where it can be. None: refused.
    fn block(&self, dev: &ash::Device, ty: u32, linear: bool, bytes: u64) -> Result<Option<(vk::DeviceMemory, *mut u8)>, String> {
        let t = self.props.memory_types[ty as usize];
        let mappable = t.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let direct = mappable && t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let t0 = std::time::Instant::now();
        // SAFETY: a plain allocation.
        unsafe {
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut info = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(ty);
            if self.addresses {
                info = info.push_next(&mut flags);
            }
            let raw = match dev.allocate_memory(&info, None).or_else(|e| if self.give_back(dev, t.heap_index) > 0 { dev.allocate_memory(&info, None) } else { Err(e) }) {
                Ok(m) => m,
                Err(e) => {
                    gpu_log!(1, "memory type {ty}: {} MiB refused ({e})", bytes >> 20);
                    if direct {
                        *self.direct_refused.lock() = Some(std::time::Instant::now());
                    }
                    return Ok(None);
                }
            };
            let ptr = if mappable { err("map", dev.map_memory(raw, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()))? as *mut u8 } else { std::ptr::null_mut() };
            if t0.elapsed().as_micros() > 2000 {
                gpu_log!(0, "a block of {} MiB (type {ty}) took {:.1} ms, asked for by {}", bytes >> 20, t0.elapsed().as_secs_f64() * 1e3, std::thread::current().name().unwrap_or("a thread of the game's"));
            }
            if direct {
                self.direct_used.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
            }
            if let Some(s) = self.budget_seen.lock().as_mut() {
                s.3 += bytes;
            }
            let a = self.address(dev, raw, ty, bytes);
            if a != 0 {
                let mut g = self.diary.lock();
                if g.blocks.len() >= 4000 {
                    g.blocks.retain(|b| b.5.is_none());
                }
                g.blocks.push((raw.as_raw(), a, bytes, ty, linear, None));
            }
            Ok(Some((raw, ptr)))
        }
    }
    /// Its place among the blocks.
    fn keep(&self, b: Block) -> usize {
        let mut blocks = self.blocks.lock();
        match blocks.iter().position(|b| b.is_none()) {
            Some(i) => {
                blocks[i] = Some(b);
                i
            }
            None => {
                blocks.push(Some(b));
                blocks.len() - 1
            }
        }
    }

    pub fn free(&self, m: Memory) {
        if m.block == u32::MAX {
            return;
        }
        self.used.fetch_sub(m.size, std::sync::atomic::Ordering::Relaxed);
        {
            let mut g = self.diary.lock();
            if let Some((size, what, since)) = g.there.remove(&(m.raw.as_raw(), m.offset)) {
                g.gone.push_back(((m.raw.as_raw(), m.offset), size, what, since, Instant::now()));
                if g.gone.len() > REMEMBERED {
                    g.gone.pop_front();
                }
            }
        }
        let mut blocks = self.blocks.lock();
        let b = blocks[m.block as usize].as_mut().unwrap();
        let i = b.holes.partition_point(|h| h.0 < m.offset);
        b.holes.insert(i, (m.offset, m.size));
        if i + 1 < b.holes.len() && b.holes[i].0 + b.holes[i].1 == b.holes[i + 1].0 {
            b.holes[i].1 += b.holes[i + 1].1;
            b.holes.remove(i + 1);
        }
        if i > 0 && b.holes[i - 1].0 + b.holes[i - 1].1 == b.holes[i].0 {
            b.holes[i - 1].1 += b.holes[i].1;
            b.holes.remove(i);
        }
        if b.holes == [(0, b.size)] {
            b.empty = Some(Instant::now());
        }
    }

    /// Gives blocks back that have rested long enough (called again and again by the cleaner's thread, which nobody waits for). One of each kind always stays; where the card is nearly full none of its own rests at all.
    pub fn tidy(&self, dev: &ash::Device) {
        let tight = self.card_budget().is_some_and(|(budget, used)| used > budget / 100 * 80);
        loop {
            let gone = {
                let mut blocks = self.blocks.lock();
                let long = |x: &Block| {
                    let card = self.on_card(x.ty);
                    let direct = self.props.memory_types[x.ty as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
                    let rest = if card && tight || nothing_rests() { std::time::Duration::ZERO } else { REST[if !card { 0 } else if direct { 2 } else { 1 }] };
                    x.empty.is_some_and(|t| t.elapsed() >= rest)
                };
                let spare = |x: &Block| !nothing_rests() && !x.whole && blocks.iter().flatten().filter(|y| (y.ty, y.linear, y.class) == (x.ty, x.linear, x.class) && !y.whole && y.empty.is_some()).count() <= self.stay((x.ty, x.linear, x.class));
                let found = blocks.iter().position(|b| b.as_ref().is_some_and(|x| long(x) && !spare(x)));
                found.and_then(|i| blocks[i].take())
            };
            match gone {
                Some(b) => self.drop_block(dev, b),
                None => return,
            }
        }
    }
    /// Gives back every block of a heap that rests: there is no room for more. How many.
    fn give_back(&self, dev: &ash::Device, heap: u32) -> usize {
        let l: Vec<Block> = {
            let mut blocks = self.blocks.lock();
            let here = |x: &Block| x.empty.is_some() && self.props.memory_types[x.ty as usize].heap_index == heap;
            blocks.iter_mut().filter(|b| b.as_ref().is_some_and(here)).filter_map(|b| b.take()).collect()
        };
        let n = l.len();
        l.into_iter().for_each(|b| self.drop_block(dev, b));
        if n > 0 {
            // (What the system said before no longer holds.)
            *self.budget_seen.lock() = None;
        }
        n
    }
    fn drop_block(&self, dev: &ash::Device, b: Block) {
        let t = self.props.memory_types[b.ty as usize].property_flags;
        if t.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE) {
            self.direct_used.fetch_sub(b.size, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(x) = self.diary.lock().blocks.iter_mut().rev().find(|x| x.0 == b.raw.as_raw() && x.5.is_none()) {
            x.5 = Some(Instant::now());
        }
        let t0 = Instant::now();
        // SAFETY: nothing lies in it, and nobody finds it any more.
        unsafe { dev.free_memory(b.raw, None) };
        if t0.elapsed().as_micros() > 2000 {
            gpu_log!(0, "a block of {} MiB (type {}) given back in {:.1} ms", b.size >> 20, b.ty, t0.elapsed().as_secs_f64() * 1e3);
        }
    }
}
