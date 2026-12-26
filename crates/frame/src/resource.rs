//! Buffers and textures with their views, and where each stands in the order of the frame.

use crate::order::Stand;
use gpu::{Access, Buffer, Format, FormatClass, Gpu, Image, ImageDesc, ImageKind, Texels, View, ViewDesc, ViewKind, usage};
use parking_lot::Mutex;
use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

/// What a resource may be bound as (Direct3D 11's bits).
pub mod bind {
    pub const VERTEX: u32 = 0x1;
    pub const INDEX: u32 = 0x2;
    pub const CONSTANT: u32 = 0x4;
    pub const SHADER: u32 = 0x8;
    pub const STREAM: u32 = 0x10;
    pub const TARGET: u32 = 0x20;
    pub const DEPTH: u32 = 0x40;
    pub const UNORDERED: u32 = 0x80;
}

/// What the processor does with a buffer after it was made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cpu {
    Nothing,
    /// It writes, through the recording's memory.
    Writes,
    /// It reads what the device wrote: the buffer lies in memory it sees.
    Reads,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferDesc {
    pub size: u32,
    pub bind: u32,
    /// Bytes of an element of a structured buffer, else 0.
    pub stride: u32,
    pub cpu: Cpu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureDesc {
    pub kind: ImageKind,
    pub format: Format,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub layers: u32,
    pub mips: u32,
    pub samples: u32,
    pub bind: u32,
    pub cube: bool,
}

impl TextureDesc {
    pub fn size(&self, mip: u32) -> [u32; 3] {
        [(self.width >> mip).max(1), (self.height >> mip).max(1), if self.kind == ImageKind::D3 { (self.depth >> mip).max(1) } else { 1 }]
    }
}

/// A view as an engine describes it, in a form to look it up by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewKey {
    pub kind: ViewKind,
    pub format: Format,
    pub mip: u16,
    pub mips: u16,
    pub layer: u16,
    pub layers: u16,
    /// One of `gpu::usage`.
    pub usage: u8,
    /// Which channel each component reads: 0-3, 4 zero, 5 one.
    pub swizzle: [u8; 4],
}

/// Mip levels followed one by one.
pub(crate) const MIPS: usize = 15;

pub enum Store {
    Buffer(Buffer),
    Image(Image),
}

pub struct Resource {
    /// Its own for good.
    pub serial: u64,
    /// For traces and pictures of it: whatever the maker calls it.
    pub name: AtomicU64,
    pub store: Store,
    pub buffer: Option<BufferDesc>,
    pub texture: Option<TextureDesc>,
    /// How many elements programs have appended to it: a word of its own, for buffers programs write.
    pub counter: Option<Buffer>,
    /// Something writes it after it was made: its uses are put in order. (From the first write on, whatever it was made for.)
    followed: AtomicBool,
    /// For its maker to note something about it.
    pub noted: AtomicBool,
    views: Mutex<Vec<(ViewKey, Arc<View>)>>,
    texels: Mutex<Vec<((Format, u64, u64), Arc<Texels>)>>,
    /// Parts of a buffer, by first byte and size, with their numbers in the table.
    parts: Mutex<Vec<((u64, u64), u32, &'static Gpu)>>,
    /// How it stands in each order. Only who records in that looks at it.
    pub(crate) stand: [UnsafeCell<[Stand; MIPS]>; 2],
}

static FOLLOWS: AtomicU32 = AtomicU32::new(0);
/// How many resources came to be followed after they were made: as long as it is the same, whoever wasn't isn't.
#[inline]
pub fn follows() -> u32 {
    FOLLOWS.load(Relaxed)
}

// SAFETY: each of `stand` belongs to the one thread that records in its order; everything else is shared safely.
unsafe impl Sync for Resource {}
unsafe impl Send for Resource {}

impl Resource {
    pub(crate) fn new(store: Store, buffer: Option<BufferDesc>, texture: Option<TextureDesc>) -> Resource {
        static MADE: AtomicU64 = AtomicU64::new(1);
        let bind = buffer.map(|b| b.bind).or(texture.map(|t| t.bind)).unwrap_or(0);
        let followed = bind & (bind::TARGET | bind::DEPTH | bind::UNORDERED | bind::STREAM) != 0 || buffer.is_some_and(|b| b.cpu != Cpu::Nothing);
        let read = if buffer.is_some() {
            Access::Input
        } else if bind & bind::DEPTH != 0 {
            Access::DepthRead
        } else {
            Access::Read
        };
        Resource {
            serial: MADE.fetch_add(1, Relaxed),
            name: AtomicU64::new(0),
            store,
            buffer,
            texture,
            counter: None,
            followed: AtomicBool::new(followed),
            noted: AtomicBool::new(false),
            views: Mutex::new(Vec::new()),
            texels: Mutex::new(Vec::new()),
            parts: Mutex::new(Vec::new()),
            // (It was made with contents, or cleared: its first use is to find them.)
            stand: [const { () }; 2].map(|_| UnsafeCell::new([Stand { now: read.into(), since: 0, last: 0, batch: 0 }; MIPS])),
        }
    }

    /// Whether every use of it has to be told (`recorder::Uses`).
    #[inline]
    pub fn followed(&self) -> bool {
        self.followed.load(Relaxed)
    }
    pub(crate) fn follow(&self) {
        self.followed.store(true, Relaxed);
        FOLLOWS.fetch_add(1, Relaxed);
    }

    pub fn image(&self) -> Option<&Image> {
        match &self.store {
            Store::Image(i) => Some(i),
            _ => None,
        }
    }
    pub fn raw_buffer(&self) -> Option<&Buffer> {
        match &self.store {
            Store::Buffer(b) => Some(b),
            _ => None,
        }
    }
    pub fn is_depth(&self) -> bool {
        self.texture.is_some_and(|t| t.bind & bind::DEPTH != 0)
    }
    /// Whether the processor reads what the device writes there.
    pub fn read_back(&self) -> bool {
        self.buffer.is_some_and(|b| b.cpu == Cpu::Reads)
    }
    /// For traces.
    pub fn say(&self) -> String {
        let name = self.name.load(Relaxed);
        match (&self.buffer, &self.texture) {
            (Some(b), _) => format!("{name:x} buffer {} b{:x} every {}", b.size, b.bind, b.stride),
            (_, Some(t)) => format!("{name:x} {}x{}x{}x{} m{} {:?} b{:x}", t.width, t.height, t.depth, t.layers, t.mips, t.format, t.bind),
            _ => "?".into(),
        }
    }
    /// Its size, as near as its description says.
    pub fn bytes(&self) -> u64 {
        match (&self.buffer, &self.texture) {
            (Some(b), _) => b.size as u64,
            (_, Some(t)) => {
                let one = |m: u32| {
                    let s = t.size(m);
                    let (rows, row) = t.format.rows(s[0], s[1]);
                    rows as u64 * row as u64 * s[2] as u64
                };
                (0..t.mips).map(one).sum::<u64>() * t.layers as u64 * t.samples.max(1) as u64
            }
            _ => 0,
        }
    }
    /// How programs read it.
    pub fn read_access(&self) -> Access {
        if self.buffer.is_some() {
            Access::Input
        } else if self.is_depth() {
            Access::DepthRead
        } else {
            Access::Read
        }
    }
    pub fn mips(&self) -> u32 {
        self.texture.map_or(1, |t| t.mips)
    }

    /// The view for a key, made on first use.
    pub fn view(&self, gpu: &'static Gpu, k: &ViewKey) -> Result<Arc<View>, String> {
        let mut g = self.views.lock();
        if let Some(v) = g.iter().find(|v| v.0 == *k) {
            return Ok(v.1.clone());
        }
        let i = self.image().ok_or("a view of a buffer as an image")?;
        // (One channel of a depth image arrives as red; the stencil is asked for by the formats that show it alone.)
        let stencil = matches!(k.format.0, 22 | 47);
        let swizzle = if k.format.0 == 65 { [4, 4, 4, 0] } else { k.swizzle };
        let d = ViewDesc { kind: k.kind, format: k.format, mip: k.mip as u32, mips: k.mips as u32, layer: k.layer as u32, layers: k.layers as u32, stencil, swizzle, usage: k.usage as u32 };
        let v = Arc::new(gpu.view(i, &d)?);
        g.push((*k, v.clone()));
        Ok(v)
    }

    /// The table's number for part of a buffer as plain words, made on first use. Programs count its elements by its size, so
    /// that is exactly what is asked for.
    pub fn words(&self, gpu: &'static Gpu, offset: u64, size: u64) -> Result<u32, String> {
        let b = self.raw_buffer().ok_or("an image where a buffer belongs")?;
        if offset == 0 && size == b.size && b.index != u32::MAX {
            return Ok(b.index);
        }
        let k = (offset, size);
        let mut g = self.parts.lock();
        if let Some(p) = g.iter().find(|p| p.0 == k) {
            return Ok(p.1);
        }
        if offset % gpu.caps.storage_align.max(4) != 0 || offset >= b.size || size == 0 {
            return Err(format!("{size} bytes from byte {offset} of a buffer of {} can't be bound", b.size));
        }
        let n = gpu.storage_place(b, offset, size)?;
        g.push((k, n, gpu));
        Ok(n)
    }

    /// Part of a buffer seen as texels of a format, made on first use.
    pub fn texels(&self, gpu: &'static Gpu, format: Format, offset: u64, size: u64) -> Result<Arc<Texels>, String> {
        let k = (format, offset, size);
        let mut g = self.texels.lock();
        if let Some(t) = g.iter().find(|t| t.0 == k) {
            return Ok(t.1.clone());
        }
        let b = self.raw_buffer().ok_or("texels of an image")?;
        let written = self.buffer.is_some_and(|d| d.bind & bind::UNORDERED != 0);
        let t = Arc::new(gpu.texels(b, offset, size, format, written)?);
        g.push((k, t.clone()));
        Ok(t)
    }
}

impl Drop for Resource {
    fn drop(&mut self) {
        for (_, n, gpu) in self.parts.get_mut().drain(..) {
            gpu.free_storage_place(n);
        }
    }
}

pub(crate) fn image_desc(t: &TextureDesc) -> ImageDesc {
    let mut u = usage::SAMPLED;
    if t.bind & bind::TARGET != 0 {
        u |= usage::COLOR;
    }
    if t.bind & bind::DEPTH != 0 {
        u |= usage::DEPTH;
    }
    if t.bind & bind::UNORDERED != 0 && t.format.class() == FormatClass::Color {
        u |= usage::STORAGE;
    }
    ImageDesc { kind: t.kind, format: t.format, width: t.width, height: t.height, depth: t.depth, layers: t.layers, mips: t.mips, samples: t.samples, usage: u, cube: t.cube }
}
