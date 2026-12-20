//! The engine's graphics layer as it lies in memory: Direct3D 11 in all but name ("Js"). Offsets are those of the 01.03 program
//! (`docs/native/ENGINE.md`). Everything here only reads.

use super::patch::rd;
use gpu::{Blend, Compare, Filter, Format, ImageKind, RasterState, SamplerDesc, StencilFace, Topology, ViewKind, Viewport, Wrap};

/// An object of the layer, by its address.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Obj(pub u64);

/// The kinds of objects, by the number each says itself.
pub mod kind {
    pub const RASTER: u32 = 0x07;
    pub const BLEND: u32 = 0x08;
    pub const DEPTH: u32 = 0x09;
    pub const SAMPLER: u32 = 0x0A;
    pub const VERTEX_PROGRAM: u32 = 0x0B;
    pub const PIXEL_PROGRAM: u32 = 0x0C;
    pub const COMPUTE_PROGRAM: u32 = 0x0D;
    pub const LAYOUT: u32 = 0x11;
    pub const TEXTURE_1D: u32 = 0x12;
    pub const TEXTURE_2D: u32 = 0x13;
    pub const TEXTURE_3D: u32 = 0x14;
    pub const BUFFER: u32 = 0x15;
    pub const TARGET_VIEW: u32 = 0x16;
    pub const DEPTH_VIEW: u32 = 0x17;
    pub const SHADER_VIEW: u32 = 0x18;
    pub const UNORDERED_VIEW: u32 = 0x19;
}

/// Bits of a resource's description.
pub mod usage {
    pub const IMMUTABLE: u32 = 1;
    pub const DYNAMIC: u32 = 2;
    pub const STAGING: u32 = 3;
    pub const CPU_READ: u32 = 0x20000;
    pub const MISC_CUBE: u32 = 0x4;
    pub const MISC_RAW: u32 = 0x20;
    pub const MISC_STRUCTURED: u32 = 0x40;
    /// From a file, whose contents are still to be loaded into its memory.
    pub const MISC_LATER: u32 = 0x40000;
    /// In memory its maker hands over (of a buffer: which both sides reach). A texture gets its pixels by a copy there.
    pub const MISC_GIVEN: u32 = 0x80000;
}

// SAFETY of every function below: the engine's own objects, alive while it uses them.
impl Obj {
    #[inline]
    pub fn rd<T: Copy>(self, at: u64) -> T {
        unsafe { rd(self.0 + at) }
    }
    /// A number no other object ever has.
    #[inline]
    pub fn serial(self) -> u64 {
        self.rd(0x10)
    }
    #[inline]
    pub fn kind(self) -> u32 {
        self.rd(0x18)
    }
    /// The resource of a view.
    #[inline]
    pub fn resource(self) -> Obj {
        Obj(self.rd(0x30))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dimension {
    Buffer,
    D1,
    D2,
    D3,
}

/// A resource's description.
#[derive(Clone, Copy, Debug)]
pub struct Resource {
    pub dimension: Dimension,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mips: u32,
    pub layers: u32,
    pub samples: u32,
    pub format: u32,
    pub usage: u32,
    pub bind: u32,
    pub cpu: u32,
    pub misc: u32,
    pub stride: u32,
}

impl Resource {
    pub fn of(o: Obj) -> Option<Resource> {
        let w = |i: u64| o.rd::<u32>(0x180 + i * 4);
        let mut r = Resource { dimension: Dimension::Buffer, width: w(0), height: 1, depth: 1, mips: 1, layers: 1, samples: 1, format: 0, usage: 0, bind: 0, cpu: 0, misc: 0, stride: 0 };
        match o.rd::<u32>(0x124) {
            1 => (r.usage, r.bind, r.cpu, r.misc, r.stride) = (w(1), w(2), w(3), w(4), w(5)),
            2 => {
                r.dimension = Dimension::D1;
                (r.mips, r.layers, r.format, r.usage, r.bind, r.cpu, r.misc) = (w(1), w(2), w(3), w(4), w(5), w(6), w(7));
            }
            3 => {
                r.dimension = Dimension::D2;
                (r.height, r.mips, r.layers, r.format, r.samples, r.usage, r.bind, r.cpu, r.misc) = (w(1), w(2), w(3), w(4), w(5), w(7), w(8), w(9), w(10));
            }
            4 => {
                r.dimension = Dimension::D3;
                (r.height, r.depth, r.mips, r.format, r.usage, r.bind, r.cpu, r.misc) = (w(1), w(2), w(3), w(4), w(5), w(6), w(7), w(8));
            }
            _ => return None,
        }
        (r.mips, r.layers, r.samples) = (r.mips.max(1), r.layers.max(1), r.samples.max(1));
        Some(r)
    }
}

/// Where a resource's memory is (a buffer's, or a texture's first byte).
pub fn memory(o: Obj) -> u64 {
    o.rd(0x30)
}
/// Where a buffer's contents are now: constants move with each update.
pub fn contents(o: Obj) -> u64 {
    o.rd::<u64>(0x60) & 0xFFF_FFFF_FFFF
}
/// A number that changes with each new content the processor gives it.
pub fn version(o: Obj) -> u64 {
    o.rd(0x160)
}
/// A texture's descriptor, as the PS4 reads it.
pub fn descriptor(o: Obj) -> [u32; 8] {
    o.rd(0x70)
}

/// What a shader resource or unordered access view shows.
#[derive(Clone, Copy, Debug)]
pub enum Shows {
    /// Elements, first and how many; the format (0: the resource's structure, or plain words).
    Buffer { format: u32, first: u32, count: u32, flags: u32 },
    Texture { format: u32, kind: ViewKind, mip: u32, mips: u32, layer: u32, layers: u32 },
}

pub fn shader_view(o: Obj) -> Option<Shows> {
    let w = |i: u64| o.rd::<u32>(0x40 + i * 4);
    let t = |kind, layer, layers| Some(Shows::Texture { format: w(0), kind, mip: w(2), mips: w(3), layer, layers });
    match w(1) {
        1 => Some(Shows::Buffer { format: w(0), first: w(2), count: w(3), flags: 0 }),
        2 | 4 | 6 => t(ViewKind::D2, 0, 1),
        3 | 5 => t(ViewKind::D2Array, w(4), w(5)),
        7 => Some(Shows::Texture { format: w(0), kind: ViewKind::D2Array, mip: 0, mips: 1, layer: w(2), layers: w(3) }),
        8 => t(ViewKind::D3, 0, 1),
        9 => t(ViewKind::Cube, 0, 6),
        10 => t(ViewKind::CubeArray, w(4), w(5) * 6),
        11 => Some(Shows::Buffer { format: w(0), first: w(2), count: w(3), flags: w(4) }),
        _ => None,
    }
}

pub fn unordered_view(o: Obj) -> Option<Shows> {
    let w = |i: u64| o.rd::<u32>(0x40 + i * 4);
    let t = |kind, layer, layers| Some(Shows::Texture { format: w(0), kind, mip: w(2), mips: 1, layer, layers });
    match w(1) {
        1 => Some(Shows::Buffer { format: w(0), first: w(2), count: w(3), flags: w(4) }),
        2 | 4 => t(ViewKind::D2, 0, 1),
        3 | 5 => t(ViewKind::D2Array, w(3), w(4)),
        // (6: this layer's own number for volumes here.)
        6 | 8 => t(ViewKind::D3, 0, 1),
        _ => None,
    }
}

/// A target or depth view: format, level, first layer, layers, and (depth) whether depth and stencil are only tested.
#[derive(Clone, Copy, Debug)]
pub struct TargetView {
    pub format: u32,
    pub mip: u32,
    pub layer: u32,
    pub layers: u32,
    pub keeps_depth: bool,
    pub keeps_stencil: bool,
}

pub fn target_view(o: Obj) -> Option<TargetView> {
    let w = |i: u64| o.rd::<u32>(0x40 + i * 4);
    let (mip, layer, layers) = match w(1) {
        2 | 4 => (w(2), 0, 1),
        3 | 5 | 8 => (w(2), w(3), w(4)),
        6 => (0, 0, 1),
        7 => (0, w(2), w(3)),
        _ => return None,
    };
    Some(TargetView { format: w(0), mip, layer, layers: layers.max(1), keeps_depth: false, keeps_stencil: false })
}

pub fn depth_view(o: Obj) -> Option<TargetView> {
    let w = |i: u64| o.rd::<u32>(0x40 + i * 4);
    let (mip, layer, layers) = match w(1) {
        1 | 3 => (w(3), 0, 1),
        2 | 4 => (w(3), w(4), w(5)),
        5 => (0, 0, 1),
        6 => (0, w(3), w(4)),
        _ => return None,
    };
    Some(TargetView { format: w(0), mip, layer, layers: layers.max(1), keeps_depth: w(2) & 1 != 0, keeps_stencil: w(2) & 2 != 0 })
}

/// The layer's numbers of formats are DXGI's, but for a few of its own at the end.
pub fn format(n: u32) -> Format {
    match n {
        // (Ten bits of each colour, for the PS4's HDR output.)
        100 | 101 => Format(24),
        n if n < 100 => Format(n as u8),
        _ => Format::NONE,
    }
}

// --- States ---------------------------------------------------------------------------------------------------------------

pub fn blend(o: Obj) -> ([Blend; 8], bool) {
    let independent = o.rd::<u8>(0x31) != 0;
    // (The factors count on without D3D11's gap; alpha of the constant colour has no number there.)
    let factor = |n: u32| [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 14, 15, 16, 17, 18, 19][(n as usize).min(18)];
    let l = std::array::from_fn(|i| {
        let a = 0x34 + if independent { i as u64 * 0x20 } else { 0 };
        let w = |k: u64| o.rd::<u32>(a + k * 4);
        Blend { enable: o.rd::<u8>(a) != 0, color: [factor(w(1)), factor(w(2)), w(3) as u8 + 1], alpha: [factor(w(4)), factor(w(5)), w(6) as u8 + 1], mask: o.rd::<u8>(a + 0x1C) & 15 }
    });
    (l, o.rd::<u8>(0x30) != 0)
}

/// Culling, winding; whether only lines are drawn and whether depth is clamped instead of clipped.
pub fn raster(o: Obj, s: &mut RasterState) -> (bool, bool) {
    let cull = o.rd::<u32>(0x34);
    (s.cull_front, s.cull_back, s.front_ccw) = (cull == 2, cull == 3, o.rd::<u8>(0x38) != 0);
    (o.rd::<u32>(0x30) == 2, o.rd::<u8>(0x48) == 0)
}

pub fn depth(o: Obj, s: &mut RasterState) {
    let w = |i: u64| o.rd::<u32>(0x30 + i * 4);
    let face = |i: u64| StencilFace { ops: [w(i) as u8, w(i + 1) as u8, w(i + 2) as u8], compare: w(i + 3).saturating_sub(1) as u8 };
    (s.depth_test, s.depth_write, s.depth_compare) = (w(0) & 1 != 0, w(1) & 1 != 0, Compare::from_index(w(2).saturating_sub(1)));
    (s.stencil, s.stencil_read, s.stencil_write) = (w(3) & 1 != 0, (w(3) >> 8) as u8, (w(3) >> 16) as u8);
    (s.front, s.back) = (face(4), face(8));
}

pub fn sampler(o: Obj) -> SamplerDesc {
    let w = |i: u64| o.rd::<u32>(0x30 + i * 4);
    let f = |x: bool| if x { Filter::Linear } else { Filter::Nearest };
    let n = w(0) % 9;
    let (min, mag, mip) = if n == 8 { (Filter::Linear, Filter::Linear, Filter::Linear) } else { (f(n & 4 != 0), f(n & 2 != 0), f(n & 1 != 0)) };
    let wrap = |x: u32| [Wrap::Repeat, Wrap::Mirror, Wrap::Clamp, Wrap::Border, Wrap::MirrorOnce][(x as usize).min(4)];
    // (Ratios the PS4's samplers have: the next one up.)
    let an = if n == 8 { [1u8, 2, 4, 8, 16][match w(5) { 0 | 1 => 0, 2 => 1, 3 | 4 => 2, 5..=8 => 3, _ => 4 }] } else { 1 };
    // (Levels as that descriptor holds them: 0 to 16 in steps of 1/256. A bias is dropped by the engine, and so is a border's colour.)
    let lod = |x: u32| {
        let v = f32::from_bits(x);
        let v = if v >= 0.0 { if v <= 16.0 { v } else { 4095.0 / 256.0 } } else { 0.0 };
        ((v * 256.0) as u32).min(4095) as f32 / 256.0
    };
    SamplerDesc {
        min,
        mag,
        mip,
        wrap: [wrap(w(1)), wrap(w(2)), wrap(w(3))],
        anisotropy: an,
        compare: (w(0) >= 9).then(|| Compare::from_index(w(6).wrapping_sub(1) & 7)),
        bias: 0,
        min_lod: lod(w(11)).to_bits(),
        max_lod: lod(w(12)).to_bits(),
        border: [0; 4],
    }
}

/// A sampler that stands in a program as the PS4's own descriptor.
pub fn sampler_of(w: &[u32; 4]) -> SamplerDesc {
    let bits = |i: usize, at: u32, n: u32| w[i] >> at & ((1 << n) - 1);
    let linear = |x: u32| if x & 1 != 0 { Filter::Linear } else { Filter::Nearest };
    let wrap = |x: u32| [Wrap::Repeat, Wrap::Mirror, Wrap::Clamp, Wrap::MirrorOnce, Wrap::Clamp, Wrap::MirrorOnce, Wrap::Border, Wrap::MirrorOnce][x as usize];
    let anisotropic = bits(2, 20, 2) >= 2 || bits(2, 22, 2) >= 2;
    let lod = |x: u32| (x as f32 / 256.0).to_bits();
    let one = 1f32.to_bits();
    SamplerDesc {
        min: linear(bits(2, 22, 2)),
        mag: linear(bits(2, 20, 2)),
        mip: if bits(2, 26, 2) == 2 { Filter::Linear } else { Filter::Nearest },
        wrap: [wrap(bits(0, 0, 3)), wrap(bits(0, 3, 3)), wrap(bits(0, 6, 3))],
        anisotropy: if anisotropic { 1 << bits(0, 9, 3).min(4) } else { 1 },
        compare: (bits(0, 12, 3) != 0).then(|| Compare::from_index(bits(0, 12, 3))),
        bias: (((bits(2, 0, 14) << 18) as i32 >> 18) as f32 / 256.0).to_bits(),
        min_lod: lod(bits(1, 0, 12)),
        // (Without a filter between levels only the first is read.)
        max_lod: if bits(2, 26, 2) == 0 { lod(bits(1, 0, 12)) } else { lod(bits(1, 12, 12)) },
        border: match bits(3, 30, 2) {
            1 => [0, 0, 0, one],
            2 => [one; 4],
            _ => [0; 4],
        },
    }
}

/// An input layout's element: semantic and index, format, slot, offset, whether it advances per instance.
#[derive(Clone, Debug)]
pub struct Element {
    pub semantic: String,
    pub index: u32,
    pub format: u32,
    pub slot: u32,
    pub offset: u32,
    pub instance: bool,
}

pub fn elements(o: Obj) -> Vec<Element> {
    (0..o.rd::<u32>(0x430).min(32) as u64)
        .map(|i| {
            let a = 0x30 + i * 0x20;
            let w = |k: u64| o.rd::<u32>(a + 8 + k * 4);
            let mut s = String::new();
            let mut p = o.rd::<u64>(a);
            // SAFETY: a short text of the engine's.
            while let c @ 1.. = unsafe { rd::<u8>(p) } {
                s.push(c as char);
                p += 1;
            }
            Element { semantic: s, index: w(0), format: w(1), slot: w(2), offset: w(3), instance: w(4) != 0 }
        })
        .collect()
}

// --- Contexts --------------------------------------------------------------------------------------------------------------

/// Where the slots of a stage lie in a context.
#[derive(Clone, Copy)]
pub struct Slots {
    pub constants: u64,
    pub resources: u64,
    pub samplers: u64,
    pub writable: u64,
    pub counters: u64,
    /// The context forgets the counts a dispatch began with.
    pub forgets: bool,
}

/// The context a frame's graphics list is recorded through.
#[derive(Clone, Copy)]
pub struct Graphics(pub u64);

impl Graphics {
    fn rd<T: Copy>(self, at: u64) -> T {
        unsafe { rd(self.0 + at) }
    }
    fn obj(self, at: u64) -> Option<Obj> {
        let a = self.rd::<u64>(at);
        (a != 0).then_some(Obj(a))
    }
    /// 0 vertex, 1 pixel, 5 compute.
    pub fn slots(self, stage: u64) -> Slots {
        let c = self.0;
        Slots { constants: c + 0x280 + stage * 0x80, resources: c + 0x580 + stage * 0x400, samplers: c + 0x1D80 + stage * 0x80, writable: c + 0x2098, counters: c + 0x20D8, forgets: false }
    }
    pub fn vertex(self) -> Option<Obj> {
        self.obj(0x4698)
    }
    pub fn pixel(self) -> Option<Obj> {
        self.obj(0x4690)
    }
    pub fn compute(self) -> Option<Obj> {
        self.obj(0x4670)
    }
    /// The index buffer, whether its numbers have 32 bits, and its first byte.
    pub fn indices(self) -> Option<(Obj, bool, u32)> {
        Some((self.obj(0x58)?, self.rd::<u32>(0x60) != 57, self.rd(0x64)))
    }
    pub fn layout(self) -> Option<Obj> {
        self.obj(0x68)
    }
    /// A vertex buffer with the bytes between its elements and its first byte.
    pub fn vertices(self, slot: u64) -> Option<(Obj, u32, u32)> {
        Some((self.obj(0x70 + slot * 8)?, self.rd(0x170 + slot * 4), self.rd(0x1F0 + slot * 4)))
    }
    pub fn topology(self) -> Option<Topology> {
        Some(match self.rd::<u32>(0x4480) {
            1 => Topology::Points,
            2 => Topology::Lines,
            3 => Topology::LineStrip,
            4 => Topology::Triangles,
            5 => Topology::TriangleStrip,
            _ => return None,
        })
    }
    pub fn targets(self) -> [Option<Obj>; 8] {
        let n = self.rd::<u32>(0x4484).min(8) as usize;
        std::array::from_fn(|i| if i < n { self.obj(0x4488 + i as u64 * 8) } else { None })
    }
    pub fn depth_target(self) -> Option<Obj> {
        self.obj(0x44D0)
    }
    /// The first viewport, and the part of the picture it cuts out: whole texels.
    pub fn viewport(self) -> (Viewport, gpu::Rect) {
        let f: [f32; 6] = self.rd(0x44EC);
        let v = Viewport { x: f[0], y: f[1], width: f[2], height: f[3], min: f[4], max: f[5] };
        let (x, y, r, b) = (f[0] as i32, f[1] as i32, (f[0] + f[2]) as i32, (f[1] + f[3]) as i32);
        (v, gpu::Rect { x, y, width: (r - x).max(0) as u32, height: (b - y).max(0) as u32 })
    }
    pub fn raster(self) -> Option<Obj> {
        self.obj(0x46C8)
    }
    pub fn depth(self) -> Option<Obj> {
        self.obj(0x46E0)
    }
    pub fn stencil_ref(self) -> u8 {
        self.rd(0x46E8)
    }
    pub fn blend(self) -> Option<Obj> {
        self.obj(0x46F0)
    }
    pub fn blend_constants(self) -> [f32; 4] {
        self.rd(0x46F8)
    }
    /// How many instances the next draw has.
    pub fn instances(self) -> u32 {
        self.rd(0x4724)
    }
}

/// A context compute work is recorded through.
#[derive(Clone, Copy)]
pub struct Compute(pub u64);

impl Compute {
    pub fn slots(self) -> Slots {
        let c = self.0;
        Slots { constants: c + 0x21F8, resources: c + 0x1D18, samplers: c + 0x2178, writable: c + 0x2118, counters: c + 0x2158, forgets: true }
    }
    pub fn program(self) -> Option<Obj> {
        let a = unsafe { rd::<u64>(self.0 + 0x1D10) };
        (a != 0).then_some(Obj(a))
    }
}

/// The device's states for where none are bound: raster, blending, depth.
pub fn defaults(device: u64) -> [Obj; 3] {
    unsafe { [Obj(rd(device + 0x30278)), Obj(rd(device + 0x30280)), Obj(rd(device + 0x30288))] }
}

/// The program file an object was made from: it keeps a copy of its own. (The size stands in the file.)
pub fn program_file(o: Obj) -> u64 {
    o.rd(0xC8)
}

pub fn image_kind(d: Dimension) -> ImageKind {
    if d == Dimension::D3 { ImageKind::D3 } else { ImageKind::D2 }
}
