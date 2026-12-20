//! Device memory in blocks, handed out in pieces: best fit in an ordered list of holes.

use super::err;
use crate::gpu_log;
use ash::vk;
use parking_lot::Mutex;

const BLOCK: u64 = 128 << 20;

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
}

impl Memory {
    pub(crate) const NONE: Memory = Memory { raw: vk::DeviceMemory::null(), offset: 0, size: 0, ptr: std::ptr::null_mut(), block: u32::MAX };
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
    /// (offset, size), by offset.
    holes: Vec<(u64, u64)>,
    whole: bool,
}

pub(crate) struct Allocator {
    props: vk::PhysicalDeviceMemoryProperties,
    blocks: Mutex<Vec<Option<Block>>>,
    /// The most taken from video memory the processor writes directly: less once the device has refused some, since others share it.
    direct: std::sync::atomic::AtomicU64,
    /// Buffers may be asked for their addresses.
    addresses: bool,
    used: std::sync::atomic::AtomicU64,
    direct_used: std::sync::atomic::AtomicU64,
    /// Bytes taken from video memory, and the most that may be (`GPU_BUDGET_MIB`, to try smaller cards).
    video_used: std::sync::atomic::AtomicU64,
    most: u64,
}

unsafe impl Send for Allocator {}
unsafe impl Sync for Allocator {}

impl Allocator {
    pub fn new(props: vk::PhysicalDeviceMemoryProperties, addresses: bool, direct: u64) -> Allocator {
        let most = std::env::var("GPU_BUDGET_MIB").ok().and_then(|v| v.parse::<u64>().ok()).map_or(u64::MAX, |m| m << 20);
        Allocator { props, blocks: Mutex::new(Vec::new()), direct: direct.into(), addresses, used: Default::default(), direct_used: Default::default(), video_used: Default::default(), most }
    }

    pub fn used(&self) -> (u64, u64) {
        let reserved = self.blocks.lock().iter().flatten().map(|b| b.size).sum();
        (self.used.load(std::sync::atomic::Ordering::Relaxed), reserved)
    }

    pub fn most(&self) -> u64 {
        self.most
    }
    /// Bytes of video memory reserved from the device.
    pub fn video_used(&self) -> u64 {
        self.video_used.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Memory types fit for a kind, best first.
    fn types(&self, kind: Kind, bits: u32) -> Vec<u32> {
        use vk::MemoryPropertyFlags as F;
        let direct = self.direct.load(std::sync::atomic::Ordering::Relaxed);
        let direct_left = direct.saturating_sub(self.direct_used.load(std::sync::atomic::Ordering::Relaxed)) > direct / 4;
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

    pub fn alloc(&self, dev: &ash::Device, req: vk::MemoryRequirements, kind: Kind, linear: bool) -> Result<Memory, String> {
        let types = self.types(kind, req.memory_type_bits);
        for &ty in &types {
            if let Some(m) = self.alloc_from(dev, req, ty, linear)? {
                self.used.fetch_add(m.size, std::sync::atomic::Ordering::Relaxed);
                return Ok(m);
            }
        }
        Err(format!("out of memory for {} bytes ({kind:?})", req.size))
    }

    fn alloc_from(&self, dev: &ash::Device, req: vk::MemoryRequirements, ty: u32, linear: bool) -> Result<Option<Memory>, String> {
        let align = req.alignment.max(1);
        let size = req.size.next_multiple_of(align.min(4096));
        let mut blocks = self.blocks.lock();
        let big = size > BLOCK / 4;
        if !big {
            // The smallest hole that fits.
            let mut best: Option<(u64, usize, usize, u64)> = None;
            for (b, x) in blocks.iter().enumerate() {
                let Some(x) = x else { continue };
                if x.ty != ty || x.linear != linear || x.whole {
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
                let (o, n) = x.holes.remove(h);
                let mut i = h;
                if at > o {
                    x.holes.insert(i, (o, at - o));
                    i += 1;
                }
                if at + size < o + n {
                    x.holes.insert(i, (at + size, o + n - at - size));
                }
                return Ok(Some(Memory { raw: x.raw, offset: at, size, ptr: if x.ptr.is_null() { x.ptr } else { x.ptr.wrapping_add(at as usize) }, block: b as u32 }));
            }
        }
        let t = self.props.memory_types[ty as usize];
        let mappable = t.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let direct = mappable && t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let heap = self.props.memory_heaps[t.heap_index as usize].size;
        let bytes = if big { size } else { BLOCK.min(heap / 16).max(size) };
        let video = t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        if video && self.video_used() + bytes > self.most {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 10 {
                gpu_log!(1, "memory type {ty}: {} MiB refused, the limit of {} MiB is reached", bytes >> 20, self.most >> 20);
            }
            return Ok(None);
        }
        let t0 = std::time::Instant::now();
        // SAFETY: a plain allocation, mapped for its whole life where it can be.
        unsafe {
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mut info = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(ty);
            if linear && self.addresses {
                info = info.push_next(&mut flags);
            }
            let raw = match dev.allocate_memory(&info, None) {
                Ok(m) => m,
                Err(e) => {
                    gpu_log!(1, "memory type {ty}: {} MiB refused ({e})", bytes >> 20);
                    if direct {
                        self.direct.store(self.direct_used.load(std::sync::atomic::Ordering::Relaxed), std::sync::atomic::Ordering::Relaxed);
                    }
                    return Ok(None);
                }
            };
            let ptr = if mappable { err("map", dev.map_memory(raw, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()))? as *mut u8 } else { std::ptr::null_mut() };
            if t0.elapsed().as_micros() > 2000 {
                gpu_log!(0, "a block of {} MiB (type {ty}) took {:.1} ms", bytes >> 20, t0.elapsed().as_secs_f64() * 1e3);
            }
            if video {
                self.video_used.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
            }
            if direct {
                self.direct_used.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
            }
            let holes = if bytes > size { vec![(size, bytes - size)] } else { vec![] };
            let block = Block { raw, size: bytes, ptr, ty, linear, holes, whole: big };
            let i = match blocks.iter().position(|b| b.is_none()) {
                Some(i) => {
                    blocks[i] = Some(block);
                    i
                }
                None => {
                    blocks.push(Some(block));
                    blocks.len() - 1
                }
            };
            Ok(Some(Memory { raw, offset: 0, size, ptr, block: i as u32 }))
        }
    }

    pub fn free(&self, dev: &ash::Device, m: Memory) {
        if m.block == u32::MAX {
            return;
        }
        self.used.fetch_sub(m.size, std::sync::atomic::Ordering::Relaxed);
        let mut blocks = self.blocks.lock();
        let spare = {
            let ty = blocks[m.block as usize].as_ref().unwrap().ty;
            blocks.iter().flatten().filter(|b| b.ty == ty && !b.whole && b.holes == [(0, b.size)]).count()
        };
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
        // An empty block goes back, but one of its kind is kept.
        if b.holes == [(0, b.size)] && (b.whole || spare > 0) {
            let t = self.props.memory_types[b.ty as usize].property_flags;
            if t.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                self.video_used.fetch_sub(b.size, std::sync::atomic::Ordering::Relaxed);
            }
            if t.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE) {
                self.direct_used.fetch_sub(b.size, std::sync::atomic::Ordering::Relaxed);
            }
            // SAFETY: nothing lies in it.
            unsafe { dev.free_memory(b.raw, None) };
            blocks[m.block as usize] = None;
        }
    }
}
