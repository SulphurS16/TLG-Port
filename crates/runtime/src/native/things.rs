//! What we keep for the engine's objects: their native halves. An object has four bytes to spare, where the number of ours stands;
//! it counts only while the object's own number, which no other ever gets, is the one ours was made for.

use super::js::{self, Dimension, Obj, Shows, kind, usage};
use super::patch::{rd, wr};
use super::pixels::Pixels;
use super::{device, frames, log};
use super::known::List;
use crate::mem::copy_from_guest;
use frame::{BufferDesc, Cpu, Program, Resource, Target, TextureDesc, Uses, VERTICES, ViewKey, bind};
use gpu::{Attribute, Blend, Compare, IDENTITY, RasterState, SamplerDesc, StencilFace, VertexLayout, ViewKind};
use parking_lot::{Mutex, RwLock};
use shaders::{Dim, EntryKind, Stage};
use std::cell::UnsafeCell;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU16, AtomicU32, AtomicU64, Ordering::*};
use std::time::{Duration, Instant};

/// Where an object keeps the number of ours.
const NUMBER: u64 = 0x1C;

/// (What draws ask of a view lies in its first 64 bytes: thousands of them are asked in each frame.)
#[repr(C, align(64))]
pub struct Thing {
    /// The object's own number.
    serial: u64,
    pub what: What,
    /// Of views: the resource and the words that describe it, which the engine changes in place here and there.
    view: (u64, [u32; 6]),
    /// Its address is remembered (`known`): that ends with it.
    remembered: AtomicBool,
}

#[repr(u8)]
pub enum What {
    Resource(Held),
    /// A shader resource or unordered access view.
    Shown(Shown),
    /// A target or depth view, with whether depth and stencil are only tested.
    Target(Target, bool, bool),
    Sampler(u32),
    /// Culling; lines only; depth clamped.
    Raster(RasterState, bool, bool),
    Depth(RasterState),
    Blend(([Blend; 8], bool)),
    Layout(Laid),
    Program(Coded),
    /// It can't be had (said when it was tried).
    Nothing,
}

/// A buffer or texture.
pub struct Held {
    pub desc: js::Resource,
    /// None: a buffer of constants, which are copied out of the engine's memory for each frame that uses them.
    pub resource: Option<Arc<Resource>>,
    /// Where it lies in the engine's memory, and how long it is.
    pub memory: u64,
    pub size: u64,
    /// A texture's descriptor.
    pub words: [u32; 8],
    /// See `was_written`. (Programs note it at the resource.)
    pub written: AtomicBool,
    /// From a file: whether its contents, loaded after it was made, have arrived here.
    pub filled: AtomicBool,
    filling: Mutex<()>,
    /// The processor keeps a buffer's address and writes there whenever it likes (the pools of bone matrices); the recording its
    /// contents were last asked for, or `TOLD`.
    pub live: Option<[AtomicU64; 2]>,
    /// Its memory has been given back (`spare`).
    pub spared: AtomicBool,
    /// How much of such a one is in use, from its beginning on (`bones`).
    pub live_bytes: AtomicU32,
    /// Of what the processor reads.
    pub reads: Option<Reads>,
    /// Memory given out for new contents, for each recording.
    pub given: [UnsafeCell<Given>; 2],
}

/// What was given out last, and in which recording; for constants memory that stays.
#[derive(Default)]
pub struct Given {
    pub number: u64,
    pub ptr: u64,
    pub size: u32,
    pub shadow: Option<Vec<u64>>,
}

/// Contents the processor reads: each recording that writes them gets the buffer that was written longest ago.
pub struct Reads {
    parts: Vec<Part>,
    slots: [Arc<Resource>; READS],
    /// The recordings that wrote them last, 0: none.
    written: Mutex<[u64; READS]>,
}
/// As many recordings as can be under way, and one whose contents are whole.
const READS: usize = 5;

/// Where one level and layer lies in such a buffer, as tight rows.
#[derive(Clone, Copy)]
pub struct Part {
    pub offset: u32,
    pub row: u32,
    pub slice: u32,
}

impl Reads {
    fn new(d: &js::Resource) -> Result<Reads, String> {
        let mut parts = Vec::new();
        let mut size = 0;
        if d.dimension == Dimension::Buffer {
            parts.push(Part { offset: 0, row: d.width, slice: 0 });
            size = d.width;
        } else {
            let f = js::format(d.format);
            for _ in 0..d.layers {
                for m in 0..d.mips {
                    let (rows, row) = f.rows((d.width >> m).max(1), (d.height >> m).max(1));
                    parts.push(Part { offset: size, row, slice: rows * row });
                    size = (size + rows * row * (d.depth >> m).max(1)).next_multiple_of(64);
                }
            }
        }
        let one = || device().buffer(BufferDesc { size, bind: 0, stride: 0, cpu: Cpu::Reads }, None, None);
        Ok(Reads { parts, slots: [one()?, one()?, one()?, one()?, one()?], written: Mutex::new([0; READS]) })
    }
    pub fn part(&self, n: u32) -> Option<Part> {
        self.parts.get(n as usize).copied()
    }
    pub fn to_write(&self, number: u64) -> &'static Resource {
        let mut g = self.written.lock();
        let i = g.iter().position(|n| *n == number).unwrap_or_else(|| {
            let i = (0..READS).min_by_key(|i| g[*i]).unwrap_or(0);
            g[i] = number;
            i
        });
        fixed(&self.slots[i])
    }
    /// For notes: the recordings that wrote each of them, and which are over.
    pub fn say(&self) -> String {
        self.written.lock().iter().map(|n| format!("{n}{}", if *n == 0 || frames::over(*n) { "" } else { " under way" })).collect::<Vec<_>>().join(", ")
    }
    /// Where the newest contents lie that the device is done with.
    pub fn newest(&self) -> u64 {
        let g = self.written.lock();
        let i = (0..READS).filter(|i| g[*i] == 0 || frames::over(g[*i])).max_by_key(|i| g[*i]).unwrap_or(0);
        self.slots[i].raw_buffer().map_or(0, |b| b.ptr() as u64)
    }
}

/// It may be written unseen by its kind, but whoever writes it asks for memory each time, and gets other than the buffer's own.
pub const TOLD: u64 = u64::MAX;

// SAFETY: `given` belongs to whoever holds the recording.
unsafe impl Send for Held {}
unsafe impl Sync for Held {}

impl Held {
    /// Sees to it that its contents are there. From a file they come after the object; whoever loads them says so, and if
    /// nobody has, they are there by the time it is first used.
    pub fn ready(&self) -> Result<(), String> {
        if self.filled.load(Acquire) {
            return Ok(());
        }
        // (One at a time, and the other waits until they are there.)
        let _g = self.filling.lock();
        if self.filled.load(Acquire) {
            return Ok(());
        }
        let r = self.bring();
        self.filled.store(true, Release);
        r
    }
    fn bring(&self) -> Result<(), String> {
        let Some(r) = &self.resource else { return Ok(()) };
        if self.desc.dimension == Dimension::Buffer {
            return device().upload_buffer(r, self.desc.width, |out| copy_from_guest(out, self.memory));
        }
        let p = pixels(self, &self.words);
        for layer in 0..self.desc.layers {
            for mip in 0..self.desc.mips {
                device().upload_texture(r, mip, layer, |out| p.read(p.t.base, mip, layer, out))?;
            }
        }
        super::spare::copied(self);
        Ok(())
    }
    /// `ready`, counted: whoever loaded it could have said so earlier.
    pub fn first_used(&self) -> Result<(), String> {
        if !self.filled.load(Acquire) {
            let t = Instant::now();
            self.ready()?;
            super::layer::met(self);
            LATE_CONTENTS.lock().met(self.size, t.elapsed());
        }
        Ok(())
    }
    pub fn get(&self) -> Option<&'static Resource> {
        self.resource.as_ref().map(fixed)
    }
    /// The engine asked for its memory to write there, or something recorded has written it.
    pub fn was_written(&self) -> bool {
        self.written.load(Relaxed) || self.resource.as_ref().is_some_and(|r| r.noted.load(Relaxed))
    }
}

/// A resource for as long as it can be named: what drops it hands it to the device, which keeps it until then.
fn fixed(r: &Arc<Resource>) -> &'static Resource {
    // SAFETY: see above (`forget`, `frame::Device::bury`).
    unsafe { &*Arc::as_ptr(r) }
}

#[repr(C)]
pub struct Shown {
    pub of: Arc<Resource>,
    /// Numbers in the device's table plus one, by the shape a program wants; 0: not asked for yet.
    numbers: [AtomicU16; 10],
    /// The levels a use of it touches.
    levels: (u16, u16),
    /// Whether its uses have to be told: `FOLLOWED`, or how many resources had come to be when it wasn't.
    follows: AtomicU32,
    /// The processor writes it whenever it likes (`Held::live`).
    pub live: bool,
    /// Programs find plain words in it, whatever they take for an element.
    plain: bool,
    /// It has a count of its elements.
    pub counts: bool,
    /// Part of a buffer: first byte and size.
    pub bytes: (u32, u32),
    pub shows: Shows,
}
const FOLLOWED: u32 = u32::MAX;
const _: () = assert!(std::mem::offset_of!(Thing, what) == 8 && std::mem::offset_of!(Shown, plain) < 48);

const WORDS: usize = 7;
const TEXELS: usize = 8;
const STORED_TEXELS: usize = 9;

impl Shown {
    pub fn resource(&self) -> &'static Resource {
        fixed(&self.of)
    }
    fn number(&self, i: usize, make: impl FnOnce() -> Result<u32, String>) -> Result<u32, String> {
        match self.numbers[i].load(Relaxed) {
            0 => {
                if let Some((h, 0)) = at(self.of.name.load(Relaxed)) {
                    h.first_used()?;
                }
                let n = make()?;
                if n >= u16::MAX as u32 {
                    return Err(format!("number {n} in a table of 65535"));
                }
                self.numbers[i].store(n as u16 + 1, Relaxed);
                Ok(n)
            }
            n => Ok(n as u32 - 1),
        }
    }

    fn key(&self, dim: Dim, stored: bool) -> Result<ViewKey, String> {
        let Shows::Texture { format, mip, mips, layer, layers, .. } = self.shows else { return Err("a buffer where the program has an image".into()) };
        let t = self.of.texture.as_ref().ok_or("a buffer where the program has an image")?;
        let kind = match dim {
            Dim::D1 | Dim::D2 | Dim::D2Ms => ViewKind::D2,
            Dim::D2Array => ViewKind::D2Array,
            Dim::Cube => ViewKind::Cube,
            Dim::CubeArray => ViewKind::CubeArray,
            Dim::D3 => ViewKind::D3,
        };
        if (kind == ViewKind::D3) != (t.kind == gpu::ImageKind::D3) {
            return Err(format!("{} where the program has {dim:?}", self.of.say()));
        }
        let mip = mip.min(t.mips - 1);
        let layer = layer.min(t.layers - 1);
        let layers = match kind {
            ViewKind::D2 | ViewKind::D3 => 1,
            ViewKind::Cube => 6,
            _ => layers.min(t.layers - layer).max(1),
        };
        let f = if format == 0 { t.format } else { js::format(format) };
        let f = match f.srgb_pair() {
            Some((plain, _)) if stored => plain,
            _ => f,
        };
        Ok(ViewKey {
            kind,
            format: f,
            mip: mip as u16,
            mips: if stored { 1 } else { mips.min(t.mips - mip).max(1) as u16 },
            layer: layer as u16,
            layers: layers as u16,
            usage: if stored { gpu::usage::STORAGE } else { gpu::usage::SAMPLED } as u8,
            swizzle: IDENTITY,
        })
    }

    /// The number of an image to sample, in the shape a program has it.
    pub fn sampled(&self, dim: Dim) -> Result<u32, String> {
        self.number(dim as usize, || Ok(self.of.view(device().gpu, &self.key(dim, false)?)?.sampled))
    }
    /// What this would be of another image of the same kind.
    pub fn number_of(&self, kind: shaders::EntryKind, r: &Resource) -> Result<u32, String> {
        let shaders::EntryKind::Texture(dim, _) = kind else { return Err(format!("as {kind:?}")) };
        if r.texture != self.of.texture {
            return Err(format!("{} is another kind than {}", r.say(), self.of.say()));
        }
        Ok(r.view(device().gpu, &self.key(dim, false)?)?.sampled)
    }
    /// The number of an image to write.
    pub fn stored(&self, dim: Dim) -> Result<u32, String> {
        self.number(dim as usize, || Ok(self.of.view(device().gpu, &self.key(dim, true)?)?.storage))
    }
    pub fn words(&self) -> Result<u32, String> {
        self.number(WORDS, || self.of.words(device().gpu, self.bytes.0 as u64, self.bytes.1 as u64))
    }
    pub fn texels(&self, stored: bool) -> Result<u32, String> {
        let Shows::Buffer { format, .. } = self.shows else { return Err("an image where the program has a buffer".into()) };
        self.number(if stored { STORED_TEXELS } else { TEXELS }, || {
            let t = self.of.texels(device().gpu, js::format(format), self.bytes.0 as u64, self.bytes.1 as u64)?;
            Ok(if stored { t.write } else { t.read })
        })
    }
    #[inline]
    pub fn uses(&self, writes: bool) -> Uses {
        Uses { resource: self.resource(), mip: self.levels.0, mips: self.levels.1, writes, apart: false }
    }
    /// Whether its uses have to be told. (What is followed once stays so.)
    #[inline]
    pub fn followed(&self) -> bool {
        let (n, now) = (self.follows.load(Relaxed), frame::follows());
        if n == FOLLOWED || n == now {
            return n == FOLLOWED;
        }
        let f = self.of.followed();
        self.follows.store(if f { FOLLOWED } else { now }, Relaxed);
        f
    }
    /// Whether its format has to convert what a program takes for elements of `stride` bytes of plain words.
    #[inline]
    pub fn converts(&self, stride: u32) -> bool {
        !self.plain && self.converts_from(stride)
    }
    fn converts_from(&self, stride: u32) -> bool {
        let Shows::Buffer { format, .. } = self.shows else { return false };
        let f = js::format(format);
        // (1 to 8, 15 to 18, 39 to 43: one to four channels of 32 bits.)
        format != 0 && stride != 0 && !(matches!(f.0, 1..=8 | 15..=18 | 39..=43) && f.bytes() == stride)
    }
}

/// An input layout: what it becomes depends on the distances of the elements, which are bound with the buffers.
pub struct Laid {
    pub elements: Vec<js::Element>,
    /// The engine's slots in the order of ours.
    pub slots: Vec<u32>,
    made: Mutex<Vec<([u32; VERTICES], Arc<VertexLayout>)>>,
}
impl Laid {
    pub fn with(&self, strides: &[u32; VERTICES]) -> Arc<VertexLayout> {
        let mut g = self.made.lock();
        if let Some(l) = g.iter().find(|l| l.0 == *strides) {
            return l.1.clone();
        }
        let place = |slot: u32| self.slots.iter().position(|s| *s == slot).unwrap_or(0);
        // (The engine hands its buffers over in the order of the elements: an element's number is the program's input.)
        let l = Arc::new(VertexLayout {
            attributes: self.elements.iter().enumerate().map(|(i, e)| Attribute { location: i as u8, buffer: place(e.slot) as u8, format: js::format(e.format), offset: e.offset as u16 }).collect(),
            buffers: self.slots.iter().enumerate().map(|(i, s)| (i as u8, strides[i] as u16, self.elements.iter().any(|e| e.slot == *s && e.instance))).collect(),
        });
        g.push((*strides, l.clone()));
        l
    }
}

/// What a program does with the buffer the engine adds the normals of its cloth up in, one mesh after the other in the same one (`Layer::own_sums`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sums {
    /// Makes room for a mesh: all it will write is zero. (12 bytes for each corner, 64 corners a group.)
    Begins,
    Adds,
    /// Reads what they came to.
    Ends,
}
impl Sums {
    fn of(p: &shaders::Program) -> Option<Sums> {
        let has = |name: &str| p.resources.iter().any(|r| r.name == name);
        match (p.stage == Stage::Compute && p.resources.len() <= 4, has("DstNormalBuf"), has("NormalBuf")) {
            (true, true, _) => Some(if p.resources.len() == 1 { Sums::Begins } else { Sums::Adds }),
            (true, false, true) if has("DstBuf") => Some(Sums::Ends),
            _ => None,
        }
    }
}

/// A program, and its forms for slots whose bound format has to convert.
pub struct Coded {
    pub program: &'static Arc<Program>,
    /// What it is to us, if anything (`upscaling`).
    pub role: super::upscaling::Role,
    /// Its blocks of constants with numbers that count by the frame, by slot, and such numbers of its own (`told`).
    pub told: Vec<(u8, &'static super::told::Block)>,
    pub numbers: &'static [shaders::Number],
    /// What it is to the pictures between two frames.
    pub part: super::between::Part,
    /// What it is to the rays.
    pub rays: super::rays::Part,
    pub sums: Option<Sums>,
    /// For each of its blocks of constants, in the order of its file: what of that is in `told`, and in `part`.
    pub blocks: Vec<(Option<&'static super::told::Block>, Option<super::between::Knows>)>,
    forms: Mutex<Vec<((u128, u16), &'static Arc<Program>)>>,
    /// The numbers of the samplers that stand in the program itself.
    samplers: OnceLock<Vec<u32>>,
    /// The slots it finds something in, each once, and those of buffers that count.
    pub slots: Vec<(List, u8)>,
    pub counters: Vec<u8>,
}
impl Coded {
    pub fn fixed_sampler(&self, i: usize, words: &[[u32; 4]]) -> Result<u32, String> {
        let l = self.samplers.get_or_init(|| words.iter().map(|w| sampler(&js::sampler_of(w)).unwrap_or(0)).collect());
        l.get(i).copied().ok_or_else(|| "a sampler the program doesn't have".into())
    }
    pub fn form(&self, read: u128, written: u16) -> &'static Arc<Program> {
        if read == 0 && written == 0 {
            return self.program;
        }
        let mut g = self.forms.lock();
        if let Some(f) = g.iter().find(|f| f.0 == (read, written)) {
            return f.1;
        }
        let p = device().program_as(self.program, |o| (o.texels, o.rw_texels) = (read, written));
        g.push(((read, written), p));
        p
    }
}

// --- Finding them -----------------------------------------------------------------------------------------------------------

const PART: usize = 4096;
type Page = [AtomicPtr<Thing>; PART];
static PARTS: [AtomicPtr<Page>; 512] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 512];
/// Numbers given back, and the next one never given out.
static NUMBERS: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 1));
/// Resources by where they lie: how long they are, their number.
static PLACES: RwLock<BTreeMap<u64, (u64, u32)>> = RwLock::new(BTreeMap::new());
/// How many were made later than the object they belong to: by the recording, or by a creator nobody told us of.
pub static LATE: AtomicU64 = AtomicU64::new(0);
pub static LATE_CONTENTS: Mutex<LateContents> = Mutex::new(LateContents { now: (0, 0, Duration::ZERO), all: (0, 0, Duration::ZERO), most: (0, 0, Duration::ZERO), long: 0 });
/// Contents that came to the card only when something first drew with them, in the middle of a frame: how many, their bytes, the time it took; in this frame, altogether, in the frame it took longest
/// in; and how many frames it held up by more than two milliseconds.
pub struct LateContents {
    now: (u64, u64, Duration),
    all: (u64, u64, Duration),
    most: (u64, u64, Duration),
    long: u64,
}
impl LateContents {
    fn met(&mut self, bytes: u64, took: Duration) {
        self.now = (self.now.0 + 1, self.now.1 + bytes, self.now.2 + took);
    }
    pub fn frame_over(&mut self) {
        let n = std::mem::take(&mut self.now);
        if n.0 != 0 {
            self.all = (self.all.0 + n.0, self.all.1 + n.1, self.all.2 + n.2);
            if n.2 > self.most.2 {
                self.most = n;
            }
            self.long += (n.2 > Duration::from_millis(2)) as u64;
        }
    }
    pub fn told(&mut self) -> String {
        let say = |x: (u64, u64, Duration)| format!("{} with {:.1} MiB in {:.1} ms", x.0, x.1 as f64 / (1 << 20) as f64, x.2.as_secs_f64() * 1e3);
        let r = format!("contents that came as something was drawn with them: {}; in the worst frame since last time {}; {} frames held up by more than 2 ms", say(self.all), say(self.most), self.long);
        self.most = Default::default();
        r
    }
}

fn place(n: u32) -> Option<&'static AtomicPtr<Thing>> {
    let p = PARTS.get(n as usize / PART)?.load(Acquire);
    // SAFETY: parts are kept for good.
    unsafe { p.as_ref() }.map(|p| &p[n as usize % PART])
}

fn by_number(n: u32) -> Option<&'static Thing> {
    // SAFETY: what is taken out of the table is kept until nothing can name it any more.
    unsafe { place(n)?.load(Acquire).as_ref() }
}

/// The number of ours for an object, 0: it has none yet.
#[inline]
pub fn number(o: Obj) -> u32 {
    o.rd(NUMBER)
}
/// Ours for an object, if it has one.
#[inline]
pub fn find(o: Obj) -> Option<&'static Thing> {
    let t = by_number(o.rd(NUMBER))?;
    (t.serial == o.serial() && (t.view.0 == 0 || t.view == view_words(o))).then_some(t)
}

fn view_words(o: Obj) -> (u64, [u32; 6]) {
    (o.rd(0x30), o.rd(0x40))
}

/// The same for a view programs read or write, without looking whether it was changed in place: whoever does that sets it up again (`changed`).
#[inline]
pub fn shown_of(o: Obj) -> Option<&'static Shown> {
    let t = by_number(o.rd(NUMBER)).filter(|t| t.serial == o.serial()).unwrap_or_else(|| of(o));
    if CHECK.load(Relaxed) && t.view.0 != 0 && t.view != view_words(o) {
        log(1, &format!("a view changed in place unseen: {:x?} now {:x?}", t.view, view_words(o)));
    }
    match &t.what {
        What::Shown(s) => Some(s),
        _ => None,
    }
}
/// Whether views are looked at for changes nobody told of (`native check views`).
pub static CHECK: AtomicBool = AtomicBool::new(false);

/// A view has been set up again: what is ours of it is made anew if it is another one now.
pub fn changed(o: Obj) {
    if by_number(o.rd(NUMBER)).is_some_and(|t| t.serial == o.serial() && t.view.0 != 0 && t.view != view_words(o)) {
        forget(o);
    }
}

/// Ours for an object, made now if nobody has yet.
pub fn of(o: Obj) -> &'static Thing {
    find(o).unwrap_or_else(|| {
        LATE.fetch_add(1, Relaxed);
        adopt(o)
    })
}

/// The same for one whose address is remembered from now on.
pub fn remember(o: Obj) -> &'static Thing {
    let t = of(o);
    t.remembered.store(true, Relaxed);
    t
}

/// Makes ours for an object of the engine's.
pub fn adopt(o: Obj) -> &'static Thing {
    if matches!(o.kind(), kind::TARGET_VIEW..=kind::UNORDERED_VIEW) {
        // (One that was changed in place.)
        forget(o);
    }
    let what = make(o).unwrap_or_else(|e| {
        log(2, &format!("object {:#x} of kind {:#x}: {e}", o.0, o.kind()));
        What::Nothing
    });
    let view = if matches!(o.kind(), kind::TARGET_VIEW..=kind::UNORDERED_VIEW) { view_words(o) } else { (0, [0; 6]) };
    let held = if let What::Resource(h) = &what { Some((h.memory, h.size)) } else { None };
    if let What::Resource(h) = &what {
        super::look::made("made", h);
    }
    let t = Box::into_raw(Box::new(Thing { serial: o.serial(), view, what, remembered: AtomicBool::new(false) }));
    let n = {
        let mut g = NUMBERS.lock();
        g.0.pop().unwrap_or_else(|| {
            g.1 += 1;
            g.1 - 1
        })
    };
    if place(n).is_none() {
        let p: Box<Page> = Box::new([const { AtomicPtr::new(std::ptr::null_mut()) }; PART]);
        let p = Box::into_raw(p);
        if PARTS[n as usize / PART].compare_exchange(std::ptr::null_mut(), p, AcqRel, Acquire).is_err() {
            // SAFETY: never shared. (Another thread was faster.)
            drop(unsafe { Box::from_raw(p) });
        }
    }
    place(n).expect("a part").store(t, Release);
    // SAFETY: an object of the engine's, whose four bytes nothing else uses.
    unsafe { wr(o.0 + NUMBER, n) };
    if let Some((at, size)) = held.filter(|h| h.0 != 0) {
        PLACES.write().insert(at, (size, n));
    }
    // SAFETY: just made, and in the table.
    let t = unsafe { &*t };
    if let What::Resource(h) = &t.what {
        // (With its pixels from the beginning.)
        if h.desc.dimension != Dimension::Buffer && h.filled.load(Relaxed) {
            super::layer::met(h);
            super::spare::copied(h);
        }
    }
    t
}

/// An object goes: so does ours, once no tape can name it.
pub fn forget(o: Obj) {
    let n: u32 = o.rd(NUMBER);
    let Some(t) = by_number(n).filter(|t| t.serial == o.serial()) else { return };
    if let What::Resource(h) = &t.what {
        super::look::made("gone", h);
        let mut g = PLACES.write();
        if g.get(&h.memory).is_some_and(|p| p.1 == n) {
            g.remove(&h.memory);
        }
        drop(g);
        // (The engine lets go of its memory after this.)
        super::spare::gone(h);
    }
    if t.remembered.load(Relaxed) {
        super::known::stale();
    }
    // SAFETY: as above.
    unsafe { wr(o.0 + NUMBER, 0u32) };
    let t = place(n).expect("a part").swap(std::ptr::null_mut(), AcqRel);
    if t.is_null() {
        return;
    }
    NUMBERS.lock().0.push(n);
    // SAFETY: a box of `adopt`'s, taken out once.
    device().bury(unsafe { Box::from_raw(t) });
}

/// The resource an address lies in, and how far from its beginning.
pub fn at(address: u64) -> Option<(&'static Held, u64)> {
    let (n, into) = {
        let g = PLACES.read();
        let (at, (size, n)) = g.range(..=address).next_back()?;
        (address - at < *size).then_some((*n, address - at))?
    };
    match &by_number(n)?.what {
        What::Resource(h) => Some((h, into)),
        _ => None,
    }
}

/// Calls `f` for every resource there is, none of which goes meanwhile.
pub fn each(mut f: impl FnMut(&Held)) {
    let g = PLACES.read();
    for (_, n) in g.values() {
        if let Some(Thing { what: What::Resource(h), .. }) = by_number(*n) {
            f(h);
        }
    }
}

/// All resources there are.
pub fn resources() -> Vec<&'static Held> {
    let top = NUMBERS.lock().1;
    (1..top).filter_map(by_number).filter_map(|t| if let What::Resource(h) = &t.what { Some(h) } else { None }).collect()
}

// --- Making them ------------------------------------------------------------------------------------------------------------

fn make(o: Obj) -> Result<What, String> {
    Ok(match o.kind() {
        kind::BUFFER => What::Resource(buffer(o)?),
        kind::TEXTURE_1D | kind::TEXTURE_2D | kind::TEXTURE_3D => What::Resource(texture(o)?),
        kind::SHADER_VIEW => What::Shown(shown(o, js::shader_view(o).ok_or("a view of an unknown kind")?)?),
        kind::UNORDERED_VIEW => What::Shown(shown(o, js::unordered_view(o).ok_or("a view of an unknown kind")?)?),
        kind::TARGET_VIEW => target(o, js::target_view(o).ok_or("a view of an unknown kind")?, false)?,
        kind::DEPTH_VIEW => target(o, js::depth_view(o).ok_or("a view of an unknown kind")?, true)?,
        kind::SAMPLER => What::Sampler(sampler(&js::sampler(o))?),
        kind::RASTER => {
            let mut s = plain();
            let (lines, clamp) = js::raster(o, &mut s);
            What::Raster(s, lines, clamp)
        }
        kind::DEPTH => {
            let mut s = plain();
            js::depth(o, &mut s);
            What::Depth(s)
        }
        kind::BLEND => What::Blend(js::blend(o)),
        kind::LAYOUT => {
            let elements = js::elements(o);
            let mut slots: Vec<u32> = elements.iter().map(|e| e.slot).collect();
            slots.sort_unstable();
            slots.dedup();
            if slots.len() > VERTICES {
                return Err(format!("an input layout over {} buffers", slots.len()));
            }
            What::Layout(Laid { elements, slots, made: Mutex::new(Vec::new()) })
        }
        kind::VERTEX_PROGRAM | kind::PIXEL_PROGRAM | kind::COMPUTE_PROGRAM => What::Program(program(o)?),
        k => return Err(format!("kind {k:#x}")),
    })
}

/// State with nothing in it.
pub fn plain() -> RasterState {
    let face = StencilFace { ops: [0; 3], compare: Compare::Always as u8 };
    RasterState {
        cull_front: false,
        cull_back: false,
        front_ccw: false,
        bias: [0.0; 3],
        depth_test: false,
        depth_write: false,
        depth_compare: Compare::Always,
        stencil: false,
        stencil_read: 0,
        stencil_write: 0,
        front: face,
        back: face,
        stencil_ref: 0,
    }
}

/// The number of a sampler. (What programs get of it: `upscaling::numbered`.)
pub fn sampler(d: &SamplerDesc) -> Result<u32, String> {
    device().gpu.sampler(d)
}

fn buffer(o: Obj) -> Result<Held, String> {
    let desc = js::Resource::of(o).ok_or("a resource of an unknown kind")?;
    let memory = js::memory(o);
    let live = desc.usage == usage::DYNAMIC && desc.bind == bind::SHADER;
    let later = desc.misc & usage::MISC_LATER != 0;
    let reads = if desc.cpu & usage::CPU_READ != 0 { Some(Reads::new(&desc)?) } else { None };
    let held = |resource| Held { desc, resource, memory, size: desc.width as u64, words: [0; 8], written: AtomicBool::new(false), filled: AtomicBool::new(!later), live: live.then(Default::default), filling: Mutex::new(()), spared: AtomicBool::new(false), live_bytes: AtomicU32::new(desc.width), reads, given: Default::default() };
    if desc.bind & !bind::CONSTANT == 0 && desc.bind != 0 {
        return Ok(held(None));
    }
    // (Made without contents: whatever lay there before is nothing to anyone.)
    let empty = WITH_DATA.get() == Some(false) && desc.misc & usage::MISC_GIVEN == 0;
    let cpu = if desc.cpu & usage::CPU_READ != 0 {
        Cpu::Reads
    } else if desc.cpu != 0 {
        Cpu::Writes
    } else {
        Cpu::Nothing
    };
    let structured = desc.misc & usage::MISC_STRUCTURED != 0;
    let d = BufferDesc { size: desc.width, bind: desc.bind, stride: if structured { desc.stride } else { 0 }, cpu };
    let count = (structured && desc.bind & bind::UNORDERED != 0).then_some(0);
    let mut fill = |out: &mut [u8]| copy_from_guest(out, memory);
    let r = device().buffer(d, if cpu == Cpu::Reads || later || empty { None } else { Some(&mut fill) }, count)?;
    r.name.store(memory, Relaxed);
    Ok(held(Some(r)))
}

thread_local! {
    /// Whether what is being made on this thread is given its contents by its maker. (None: nobody said.)
    pub static WITH_DATA: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn texture(o: Obj) -> Result<Held, String> {
    let desc = js::Resource::of(o).ok_or("a resource of an unknown kind")?;
    let words = js::descriptor(o);
    let volume = desc.dimension == Dimension::D3;
    let cube = desc.misc & usage::MISC_CUBE != 0;
    let format = js::format(desc.format);
    let d = TextureDesc {
        kind: js::image_kind(desc.dimension),
        format,
        width: desc.width,
        height: desc.height,
        depth: if volume { desc.depth } else { 1 },
        layers: desc.layers,
        mips: desc.mips,
        samples: desc.samples,
        bind: desc.bind,
        cube,
    };
    let pixels = Pixels::of(&words, desc.mips, desc.layers, if volume { desc.depth } else { 0 }, cube);
    // What programs write may have its first contents from a file all the same: the light volumes of a few places (the Pit) do, and were black here until
    // 2026-12-25. Without pixels given or announced it begins empty.
    let written = desc.bind & (bind::TARGET | bind::DEPTH | bind::UNORDERED) != 0;
    let from_file = desc.misc & usage::MISC_LATER != 0;
    let drawn = written && !from_file && WITH_DATA.get() != Some(true);
    let later = desc.misc & (usage::MISC_LATER | usage::MISC_GIVEN) != 0;
    // (Made without pixels: what lay there before is nothing to anyone.)
    let empty = WITH_DATA.get() == Some(false) && desc.misc & usage::MISC_GIVEN == 0;
    let r = if drawn || desc.samples > 1 || later || empty {
        device().texture(d, None)?
    } else {
        if pixels.bytes != format.bytes() || !pixels.known() {
            log(1, &format!("a texture whose descriptor says something else than its description ({format:?}, {} bytes): {}", format.bytes(), pixels.say()));
        }
        device().texture(d, Some(&mut |mip, layer, out: &mut [u8]| pixels.read(pixels.t.base, mip, layer, out)))?
    };
    r.name.store(js::memory(o), Relaxed);
    let reads = if desc.cpu & usage::CPU_READ != 0 { Some(Reads::new(&desc)?) } else { None };
    Ok(Held { desc, resource: Some(r), memory: js::memory(o), size: pixels.size(), words, written: AtomicBool::new(written), filled: AtomicBool::new(!later || drawn), live: None, filling: Mutex::new(()), spared: AtomicBool::new(false), live_bytes: AtomicU32::new(0), reads, given: Default::default() })
}

/// Where a texture's levels lie.
pub fn pixels(h: &Held, words: &[u32; 8]) -> Pixels {
    Pixels::of(words, h.desc.mips, h.desc.layers, if h.desc.dimension == Dimension::D3 { h.desc.depth } else { 0 }, h.desc.misc & usage::MISC_CUBE != 0)
}

/// The native half of a view's resource.
fn behind(o: Obj) -> Result<&'static Held, String> {
    match &of(o.resource()).what {
        What::Resource(h) => Ok(h),
        _ => Err("a view of a resource that can't be had".into()),
    }
}

fn shown(o: Obj, shows: Shows) -> Result<Shown, String> {
    let h = behind(o)?;
    let of = h.resource.clone().ok_or("a view of a buffer of constants")?;
    let mut counts = false;
    let bytes = match shows {
        Shows::Buffer { format, first, count, flags } => {
            // (Asked of the engine's object: it may have got a size for its elements since it was made, `layer::structured`.)
            let stride = js::Resource::of(o.resource()).map_or(0, |d| d.stride);
            let one = match js::format(format).bytes() {
                0 if stride != 0 => stride,
                0 => 4,
                n => n,
            };
            counts = flags & 2 != 0;
            let from = first as u64 * one as u64;
            let size = (count as u64 * one as u64).min((h.desc.width as u64).saturating_sub(from));
            (from as u32, size as u32)
        }
        _ => (0, 0),
    };
    let levels = match shows {
        Shows::Texture { mip, mips, .. } => (mip as u16, (mips.min(of.mips().saturating_sub(mip)).max(1)) as u16),
        Shows::Buffer { .. } => (0, 1),
    };
    Ok(Shown {
        numbers: [const { AtomicU16::new(0) }; 10],
        levels,
        follows: AtomicU32::new(FOLLOWED - 1),
        live: h.live.is_some(),
        plain: matches!(shows, Shows::Buffer { format: 0, .. }),
        counts,
        bytes,
        shows,
        of,
    })
}

fn target(o: Obj, v: js::TargetView, depth: bool) -> Result<What, String> {
    let h = behind(o)?;
    let r = h.get().ok_or("a target that is a buffer")?;
    let t = r.texture.as_ref().ok_or("a target that is a buffer")?;
    let layers = v.layers.min(t.layers.saturating_sub(v.layer)).max(1);
    let f = if v.format == 0 { t.format } else { js::format(v.format) };
    let k = ViewKey {
        kind: if layers > 1 { ViewKind::D2Array } else { ViewKind::D2 },
        format: f,
        mip: v.mip as u16,
        mips: 1,
        layer: v.layer as u16,
        layers: layers as u16,
        usage: if depth { gpu::usage::DEPTH } else { gpu::usage::COLOR } as u8,
        swizzle: IDENTITY,
    };
    let view = r.view(device().gpu, &k)?;
    // SAFETY: the resource keeps its views, and is kept itself (`fixed`).
    let view = unsafe { &*Arc::as_ptr(&view) };
    Ok(What::Target(Target { resource: r, view, mip: v.mip as u16, layers: layers as u16 }, v.keeps_depth, v.keeps_stencil))
}

/// A program of the engine's, on its way to be compiled.
fn program(o: Obj) -> Result<Coded, String> {
    let at = js::program_file(o);
    // SAFETY: the engine's copy of a program's file, which says its own length. (None is longer than this.)
    let file = unsafe { std::slice::from_raw_parts(at as *const u8, 1 << 20) };
    let size = shaders::Program::size(file).ok_or("a program whose length isn't known")?;
    let file = &file[..size];
    let parsed = shaders::Program::parse(file)?;
    let sums = Sums::of(&parsed);
    let rays = super::rays::Part::of(&parsed, file);
    let stage = match parsed.stage {
        Stage::Vertex => "vs",
        Stage::Pixel => "ps",
        Stage::Compute => "cs",
    };
    let d = device();
    let sum = name_of(file);
    let told = super::told::blocks(file);
    let numbers = super::told::numbers(&told);
    let program = d.program(&format!("{stage}_{sum:016x}"), file, shaders::Options { numbers, ..d.options() });
    if !program.usable() {
        return Err(format!("{} can't be had", program.name));
    }
    super::prepare::loaded(sum, program);
    let part = super::between::Part::of(file, stage == "vs");
    let blocks = program.shader().constants.iter().map(|c| (told.iter().find(|t| t.0 == c.slot).map(|t| t.1), part.knows.iter().find(|k| k.0 == c.slot).map(|k| k.1))).collect();
    let mut slots = Vec::new();
    for e in &program.shader().table {
        let from = match e.kind {
            EntryKind::Sampler if e.slot >= shaders::FIXED_SAMPLERS => continue,
            EntryKind::Sampler => List::Samplers,
            EntryKind::RwTexture(..) | EntryKind::RwBuffer | EntryKind::RwTexels(_) | EntryKind::Counter => List::Writable,
            EntryKind::Texture(..) | EntryKind::Buffer | EntryKind::Texels(_) => List::Resources,
        };
        if !slots.contains(&(from, e.slot)) {
            slots.push((from, e.slot));
        }
    }
    let counters = program.shader().table.iter().filter(|e| e.kind == EntryKind::Counter).map(|e| e.slot).collect();
    Ok(Coded { program, role: super::upscaling::role(sum), told, numbers, part, rays, sums, blocks, forms: Mutex::new(Vec::new()), samplers: OnceLock::new(), slots, counters })
}

/// What a program's file is called in notes; tools find its real name by it (`re/names.py`).
pub fn name_of(file: &[u8]) -> u64 {
    file.iter().fold(0xCBF2_9CE4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01B3))
}

// --- Small things ------------------------------------------------------------------------------------------------------------

/// A quick sum of bytes.
pub fn sum(b: &[u8]) -> u64 {
    let mut h = [0x9E37_79B9_7F4A_7C15u64, 0xC2B2_AE3D_27D4_EB4F, 0x1656_67B1_9E37_79F9, 0x27D4_EB2F_1656_67C5];
    let mut l = b.chunks_exact(32);
    for c in &mut l {
        for (i, h) in h.iter_mut().enumerate() {
            let v = u64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap());
            *h = (*h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
        }
    }
    let rest = l.remainder().iter().fold(b.len() as u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01B3));
    h.iter().fold(rest, |a, x| (a ^ x).wrapping_mul(0xFF51_AFD7_ED55_8CCD).rotate_left(31))
}

/// The texture of the engine's back buffer this frame is drawn into, by its swap chain.
pub fn back_buffer(chain: u64) -> Option<Obj> {
    // SAFETY: the engine's swap chain: the frame's context, which says the number of the buffer; 0x48 bytes for each of these.
    unsafe {
        let context: u64 = rd(chain + 0x40 + rd::<u32>(chain + 0x38) as u64 % 3 * 8);
        let o: u64 = rd(chain + 0x90 + rd::<u32>(context + 0x4438) as u64 % 3 * 0x48);
        (o != 0).then_some(Obj(o))
    }
}
