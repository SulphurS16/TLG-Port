//! The recording of a frame, by one thread.

use crate::device::{CHUNK, Device};
use crate::log::{Call, Keep, Log};
use crate::say as log;
use crate::order::{Step, Touch};
use crate::programs::{Kept, Look, Plain, PipelineKey, Program};
use crate::resource::{Resource, TextureDesc};
use crate::tape::{Amount, Bound, CONSTANTS, Dispatched, Drawn, Each, Event, Late, Memory, PassDone, Start, Tape, Target, Targets, VERTICES, Work};
use gpu::{Access, Blend, Format, RasterState, Rect, Region, Topology, Use, VertexLayout, View, Viewport, stages};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

/// A piece of the frame's memory: where to write it, and what to bind.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    pub ptr: *mut u8,
    pub at: Bound,
}

/// How a program uses a followed resource.
#[derive(Clone, Copy)]
pub struct Uses {
    pub resource: &'static Resource,
    pub mip: u16,
    pub mips: u16,
    /// It may write it too.
    pub writes: bool,
    /// It writes places no other program writes or reads: such programs may run at the same time.
    pub apart: bool,
}

/// A draw, whole.
pub struct Draw<'a> {
    pub vertex: &'static Arc<Program>,
    pub pixel: Option<&'static Arc<Program>>,
    pub targets: &'a Targets,
    /// Names the targets, and the blending: the same number, the same thing.
    pub targets_name: u64,
    pub blend_name: u64,
    pub blend: &'a ([Blend; 8], bool),
    pub blend_constants: [f32; 4],
    pub raster: RasterState,
    pub wireframe: bool,
    pub clamp_depth: bool,
    pub viewport: Viewport,
    pub scissor: Option<Rect>,
    pub topology: Topology,
    pub words: &'a [u32; 32],
    /// The vertex program's, then the pixel program's, each in the order of its file.
    pub constants: &'a [Bound],
    /// Numbers its maker has for these, for the log (`Again::told`); 0, or fewer than there are constants: none.
    pub told: &'a [u32],
    pub uses: &'a [Uses],
    pub layout: Option<&'a Arc<VertexLayout>>,
    pub vertex_buffers: &'a [Bound],
    /// With whether they are 32-bit ones.
    pub indices: Option<(Bound, bool)>,
    pub count: u32,
    pub instances: u32,
    pub first: u32,
    pub base: i32,
    pub first_instance: u32,
    /// Arguments in a buffer instead.
    pub indirect: Option<(&'static Resource, u32)>,
    /// For its maker, when it is recorded again (`Drew::mark`).
    pub mark: bool,
}

/// The pass under way.
struct Open {
    targets: Targets,
    name: u64,
    names: [usize; 9],
    /// How its depth is used: `Depth`, `DepthRead` or `DepthHalf`.
    depth: Access,
    look: ([Format; 8], Format, u8),
    area: (u32, u32),
}

struct Clear {
    target: Target,
    color: Option<[f32; 4]>,
    depth: Option<f32>,
    stencil: Option<u8>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Short {
    programs: [u32; 2],
    layout: u32,
    look: u32,
    topology: u32,
}

#[derive(Default)]
struct Last {
    kept: Option<(Short, &'static Kept)>,
    /// The blending, the pixel program's targets and flags the look was made for in this pass; its number.
    look: Option<(u64, u32, u32, u32)>,
    layout: Option<(usize, u32)>,
    raster: Option<(RasterState, u16)>,
    view: Option<((Viewport, Rect), u16)>,
    blend: Option<([f32; 4], u16)>,
}

const PASSED: usize = 16;
const NOTHING: (usize, u16, u16, Use) = (0, 0, 0, Use::NOTHING);
fn passed(t: &Touch) -> (usize, u16, u16, Use) {
    (t.resource as *const Resource as usize, t.mip, t.mips, t.to)
}

/// Who takes the frame's memory, by where in the program it is asked for: how often, how many bytes. Only noted while somebody wants to know.
pub static ROOMS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static TAKEN: parking_lot::Mutex<std::collections::BTreeMap<(&'static str, u32), (u64, u64)>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());

pub struct Recorder {
    dev: &'static Device,
    tape: Tape,
    pass: Option<Open>,
    clears: Vec<Clear>,
    at: u32,
    end: u32,
    chunk: u32,
    ptr: *mut u8,
    pipelines: HashMap<Short, &'static Kept, Plain>,
    looks: HashMap<u32, Look, Plain>,
    no_layout: Arc<VertexLayout>,
    last: Last,
    counting: bool,
    touches: Vec<Touch>,
    /// What draws of the pass under way have read and written besides its targets: the last few, which needn't be put in order again. (Whatever changes how one of them stands ends
    /// the pass.)
    passed: [(usize, u16, u16, Use); PASSED],
    passing: usize,
    said: HashMap<String, u32>,
    pub(crate) log: Log,
    pub(crate) keep: Option<Keep>,
    /// Of the next dispatch, and the last one given out; that of the log's last dispatch that was recorded again, and what it is now.
    batch: u32,
    batches: u32,
    pub(crate) again: (u32, u32),
    /// Names for whatever follows are wanted, for frame debuggers and traces.
    pub named: bool,
}

// SAFETY: one thread at a time records.
unsafe impl Send for Recorder {}

/// As much of a box as a level of a texture has, whole blocks where it is made of such. None: nothing of it, or there is no such level.
///
/// The card writes past the end of an image otherwise, over whatever lies there or into nothing, and then it is lost: copies are what none of the device's own limits guard. On the console such a copy is a program that
/// writes through a view, which drops what lies outside. (Looked for after the card was lost twice, 2026-12-28.)
fn within(t: &TextureDesc, g: &Region) -> Option<Region> {
    let layers = t.layers.max(1);
    if g.mip >= t.mips.max(1) || g.layer >= layers || g.offset.iter().any(|o| *o < 0) {
        return None;
    }
    let (s, block) = (t.size(g.mip), if t.format.is_block() { 4 } else { 1 });
    let size: [u32; 3] = std::array::from_fn(|i| g.size[i].min(s[i].next_multiple_of(if i < 2 { block } else { 1 }).saturating_sub(g.offset[i] as u32)));
    size.iter().all(|n| *n > 0).then_some(Region { size, layers: g.layers.min(layers - g.layer), ..*g })
}
/// Bytes from the first to the last of a box as rows: `row` texels from one to the next, `rows` of them from slice to slice (0: as many as it has). None: depth, which has other sizes in memory.
fn bytes_of(r: &Resource, g: &Region, row: u32, rows: u32) -> Option<u64> {
    let f = r.texture.as_ref()?.format;
    if !matches!(f.class(), gpu::FormatClass::Color | gpu::FormatClass::Block) {
        return None;
    }
    let ((n, wide), pitch) = (f.rows(g.size[0], g.size[1]), f.rows(if row == 0 { g.size[0] } else { row }, 1).1 as u64);
    let slice = pitch * f.rows(1, if rows == 0 { g.size[1] } else { rows }).0 as u64;
    Some(slice * (g.size[2] as u64 * g.layers as u64).saturating_sub(1) + pitch * (n as u64).saturating_sub(1) + wide as u64)
}

impl Recorder {
    /// `beside`: for compute work that runs beside the drawing, in an order of its own. Nothing is drawn there, and no image written.
    pub fn new(dev: &'static Device, beside: bool) -> Recorder {
        let mut r = Recorder {
            dev,
            tape: dev.tape(),
            pass: None,
            clears: Vec::new(),
            at: 0,
            end: 0,
            chunk: 0,
            ptr: std::ptr::null_mut(),
            pipelines: HashMap::with_hasher(Plain),
            looks: HashMap::with_hasher(Plain),
            no_layout: Arc::new(VertexLayout::default()),
            last: Last::default(),
            counting: false,
            touches: Vec::new(),
            passed: [NOTHING; PASSED],
            passing: 0,
            said: HashMap::new(),
            log: Log::default(),
            keep: None,
            batch: 0,
            batches: 0,
            again: (0, 0),
            named: false,
        };
        r.tape.order.begin(1);
        r.tape.order.lane = beside as usize;
        r.tape.beside = beside;
        r
    }

    /// From here on what is let go waits for this tape to run: it is about to name something.
    #[inline]
    fn names(&mut self) {
        if self.tape.number == 0 {
            self.tape.number = self.dev.begun();
        }
    }

    /// Something wrong, said a few times per kind.
    pub fn say(&mut self, what: &str) {
        let n = self.said.entry(what.to_string()).or_insert(0);
        *n += 1;
        if matches!(*n, 1 | 100 | 10000) {
            log(1, &format!("{what} ({n} times)"));
        }
    }

    /// Whatever is let go from here on waits until the tape has run that this is given to.
    pub fn hold(&self) -> Memory {
        Memory::new(self.dev.begun())
    }

    /// Everything is left as this recording found it: it can be run again after itself (`Device::make`).
    pub fn close(&mut self) {
        self.flush_clears(None);
        self.end_pass();
        self.tape.order.close();
    }

    /// Ends the frame: the tape, to be run.
    pub fn finish(&mut self) -> Tape {
        self.flush_clears(None);
        self.end_pass();
        let base = self.tape.order.end();
        if !self.ptr.is_null() {
            self.tape.spare = (self.chunk, self.at, self.end);
        }
        let t = std::mem::replace(&mut self.tape, self.dev.tape());
        self.tape.order.begin(base);
        (self.tape.order.lane, self.tape.beside) = (t.order.lane, t.beside);
        (self.at, self.end, self.ptr) = (0, 0, std::ptr::null_mut());
        let kept = self.last.kept.take();
        self.last = Last { kept, ..Default::default() };
        t
    }

    // --- The frame's memory -------------------------------------------------------------------------------------------

    #[track_caller]
    pub fn memory(&mut self, bytes: u32, align: u32) -> Option<Piece> {
        if ROOMS.load(Relaxed) {
            let l = std::panic::Location::caller();
            let mut g = TAKEN.lock();
            let e = g.entry((l.file(), l.line())).or_default();
            *e = (e.0 + 1, e.1 + bytes as u64);
        }
        let at = self.at.next_multiple_of(align);
        if self.ptr.is_null() || at + bytes > self.end {
            let c = match self.dev.take_chunk(bytes as u64) {
                Ok(c) => c,
                Err(e) => {
                    self.say(&e);
                    return None;
                }
            };
            self.tape.chunks.push(c);
            let b = &self.dev.chunk(c).buffer;
            // (Large pieces for themselves: the one under way goes on after them.)
            if bytes as u64 > CHUNK / 4 {
                return Some(Piece { ptr: b.ptr(), at: Bound::new(b, 0, bytes) });
            }
            (self.chunk, self.at, self.end, self.ptr) = (c, bytes, b.size as u32, b.ptr());
            return Some(Piece { ptr: self.ptr, at: Bound::new(b, 0, bytes) });
        }
        self.at = at + bytes;
        Some(Piece { ptr: self.ptr.wrapping_add(at as usize), at: Bound::new(&self.dev.chunk(self.chunk).buffer, at, bytes) })
    }

    /// Constants of the frame, from the engine's memory.
    ///
    /// # Safety
    /// `from` is readable for `size` bytes.
    #[track_caller]
    pub unsafe fn constants(&mut self, from: *const u8, size: u32) -> Option<Bound> {
        let align = self.dev.gpu.caps.uniform_align.max(16) as u32;
        let p = self.memory(size.next_multiple_of(16), align)?;
        // SAFETY: the caller's promise, and as many bytes as were just asked for.
        unsafe { std::ptr::copy_nonoverlapping(from, p.ptr, size as usize) };
        Some(p.at)
    }

    /// Bytes whose writer may still be at it: taken when the tape is run.
    ///
    /// # Safety
    /// `from` stays readable until then.
    pub unsafe fn late(&mut self, from: *const u8, to: &Piece) {
        self.tape.late.push(Late { from, to: to.ptr, size: to.at.size as usize });
    }

    // --- Passes -------------------------------------------------------------------------------------------------------

    fn end_pass(&mut self) {
        if self.pass.take().is_some() {
            self.passed = [NOTHING; PASSED];
            let n = (self.tape.draws.len() as u32, self.tape.events.len() as u32);
            let d = self.tape.passes.last_mut().expect("a pass");
            (d.draws.end, d.events.end) = n;
        }
    }

    /// The clears no pass has taken up become passes of their own; with targets, all but those these will take up.
    fn flush_clears(&mut self, keep: Option<&Targets>) {
        let mut i = 0;
        while i < self.clears.len() {
            let v = self.clears[i].target.view as *const View;
            if keep.is_some_and(|k| k.colors.iter().chain([&k.depth]).flatten().any(|t| std::ptr::eq(t.view, v))) {
                i += 1;
                continue;
            }
            let c = self.clears.remove(i);
            let mut t = Targets::default();
            if c.color.is_some() { t.colors[0] = Some(c.target) } else { t.depth = Some(c.target) }
            let rest = std::mem::replace(&mut self.clears, vec![c]);
            self.begin_pass(&t, 0, Access::Depth, None);
            self.clears = rest;
            self.end_pass();
        }
    }

    /// Clears of targets and of depth are held back until something is drawn to them, and are then how that begins.
    pub fn clear(&mut self, target: Target, color: Option<[f32; 4]>, depth: Option<f32>, stencil: Option<u8>) {
        if let Some(k) = self.keep {
            self.log.calls.push(Call::Clear { target, color, depth, stencil });
            if k == Keep::Only {
                return;
            }
        }
        self.names();
        if let Some(p) = &self.pass {
            let v = target.view as *const View as usize;
            let at = self.tape.draws.len() as u32;
            let layers = target.layers as u32;
            if let (Some(c), Some(i)) = (color, p.names[..8].iter().position(|n| *n == v)) {
                return self.tape.events.push((at, Event::Clear { colors: vec![(i as u32, c)], depth: None, stencil: None, layers }));
            }
            if color.is_none() && p.names[8] == v && p.depth == Access::Depth {
                return self.tape.events.push((at, Event::Clear { colors: vec![], depth, stencil, layers }));
            }
        }
        if let Some(c) = self.clears.iter_mut().find(|c| std::ptr::eq(c.target.view, target.view)) {
            (c.color, c.depth, c.stencil) = (color.or(c.color), depth.or(c.depth), stencil.or(c.stencil));
            return;
        }
        self.clears.push(Clear { target, color, depth, stencil });
    }

    /// Of the clears that are held back those that fit, as calls: they are for what is recorded next, wherever that goes.
    pub fn take_clears(&mut self, fits: impl Fn(&Target) -> bool) -> Vec<Call> {
        self.clears.extract_if(.., |c| fits(&c.target)).map(|c| Call::Clear { target: c.target, color: c.color, depth: c.depth, stencil: c.stencil }).collect()
    }

    fn begin_pass(&mut self, t: &Targets, name: u64, depth: Access, viewport: Option<&Viewport>) {
        self.end_pass();
        self.tape.order.pass(self.tape.passes.len() as u32);
        let (mut w, mut h, mut layers) = (u32::MAX, u32::MAX, u32::MAX);
        let mut look = ([Format::NONE; 8], Format::NONE, 1u8);
        let mut done = PassDone { colors: [None; 8], depth: None, width: 0, height: 0, layers: 1, draws: 0..0, events: 0..0, whole: self.counting };
        let clears = std::mem::take(&mut self.clears);
        let of = |x: &Target| clears.iter().find(|c| std::ptr::eq(c.target.view, x.view));
        for (i, x) in t.colors.iter().chain([&t.depth]).enumerate() {
            let Some(x) = x else { continue };
            let d: TextureDesc = x.resource.texture.expect("a target is an image");
            let s = d.size(x.mip as u32);
            (w, h, layers) = (w.min(s[0]), h.min(s[1]), layers.min(x.layers as u32));
            look.2 = d.samples.max(1) as u8;
            let c = of(x);
            let to = if i < 8 {
                look.0[i] = x.view.desc.format;
                done.colors[i] = Some((x.view, c.and_then(|c| c.color).map_or(Start::Keep, Start::Clear)));
                Access::Color
            } else {
                look.1 = x.view.desc.format.depth();
                let dep = c.and_then(|c| c.depth).map_or(Start::Keep, |d| Start::Clear([d, 0.0, 0.0, 0.0]));
                let ste = c.and_then(|c| c.stencil).map_or(Start::Keep, |s| Start::Clear([0.0, s as f32, 0.0, 0.0]));
                done.depth = Some((x.view, dep, ste, depth));
                depth
            };
            self.tape.order.in_pass(&Touch { resource: x.resource, mip: x.mip, mips: 1, to: to.into(), batch: 0 });
        }
        if w == u32::MAX {
            let v = viewport.copied().unwrap_or_default();
            (w, h, layers) = ((v.x + v.width).max(1.0) as u32, (v.y + v.height).max(1.0) as u32, 1);
        }
        (done.width, done.height, done.layers) = (w, h, layers.max(1));
        let n = (self.tape.draws.len() as u32, self.tape.events.len() as u32);
        (done.draws, done.events) = (n.0..n.0, n.1..n.1);
        self.tape.passes.push(done);
        self.pass = Some(Open { targets: *t, name, names: t.names(), depth, look, area: (w, h) });
        self.last.look = None;
    }

    // --- Drawing ------------------------------------------------------------------------------------------------------

    pub fn draw(&mut self, d: &Draw) {
        if let Some(k) = self.keep {
            self.log.draw(d);
            if k == Keep::Only {
                return;
            }
        }
        if d.indirect.is_none() && (d.count == 0 || d.instances == 0) || !d.vertex.usable() || d.pixel.is_some_and(|p| !p.usable()) {
            return;
        }
        self.names();
        if !self.clears.is_empty() {
            self.flush_clears(Some(d.targets));
        }
        // What it reads, in order with the pass it goes into.
        let r = &d.raster;
        let (depth_written, stencil_written) = (r.depth_test && r.depth_write, r.stencil && r.stencil_write != 0);
        let mut l = std::mem::take(&mut self.touches);
        l.clear();
        for u in d.uses {
            let to = if u.writes { Use::new(Access::Storage, stages::VERTEX | stages::PIXEL) } else { u.resource.read_access().into() };
            l.push(Touch { resource: u.resource, mip: u.mip, mips: u.mips, to, batch: 0 });
        }
        if let Some((b, _)) = d.indirect {
            l.push(Touch { resource: b, mip: 0, mips: 1, to: Access::Indirect.into(), batch: 0 });
        }
        let of_depth = |t: &Touch| d.targets.depth.is_some_and(|x| std::ptr::eq(x.resource, t.resource));
        // (Reading the depth whose stencil the pass writes is part of how that pass has it.)
        let fits = |o: &crate::order::Order, depth: Access, t: &Touch| depth == Access::DepthHalf && of_depth(t) || o.fits(t);
        let fresh = match &self.pass {
            Some(p) => {
                let unfit = match p.depth {
                    Access::DepthRead => depth_written || stencil_written,
                    Access::DepthHalf => depth_written,
                    _ => false,
                };
                p.name != d.targets_name || !self.clears.is_empty() || unfit || l.iter().any(|t| !self.passed.contains(&passed(t)) && !fits(&self.tape.order, p.depth, t))
            }
            None => true,
        };
        if fresh {
            let how = match (l.iter().any(of_depth), depth_written, stencil_written) {
                (true, false, false) => Access::DepthRead,
                (true, false, true) => Access::DepthHalf,
                _ => Access::Depth,
            };
            self.begin_pass(d.targets, d.targets_name, how, Some(&d.viewport));
        }
        let depth = self.pass.as_ref().map_or(Access::Depth, |p| p.depth);
        for t in &l {
            if self.passed.contains(&passed(t)) || depth == Access::DepthHalf && of_depth(t) {
                continue;
            }
            if self.tape.order.fits(t) {
                self.tape.order.in_pass(t);
                self.passed[self.passing % PASSED] = passed(t);
                self.passing += 1;
            } else {
                let s = format!("{} reads what it draws to: {}", d.pixel.map_or(&d.vertex.name, |p| &p.name), t.resource.say());
                self.say(&s);
            }
        }
        self.touches = l;
        let Some(pipeline) = self.pipeline(d) else { return };
        let p = self.pass.as_ref().expect("a pass");
        let full = Rect { x: 0, y: 0, width: p.area.0, height: p.area.1 };
        let sc = d.scissor.map_or(full, |r| clip(r, full));
        if sc.width == 0 || sc.height == 0 {
            return;
        }
        if d.constants.len() > CONSTANTS || d.vertex_buffers.len() > VERTICES {
            let s = format!("{} with {} constant and {} vertex buffers, room for {CONSTANTS} and {VERTICES}", d.vertex.name, d.constants.len(), d.vertex_buffers.len());
            return self.say(&s);
        }
        let raster = match self.last.raster {
            Some((s, n)) if s == d.raster => n,
            _ => number(&mut self.tape.rasters, d.raster, &mut self.last.raster),
        };
        let view = match self.last.view {
            Some((s, n)) if s == (d.viewport, sc) => n,
            _ => number(&mut self.tape.views, (d.viewport, sc), &mut self.last.view),
        };
        let blend = match self.last.blend {
            Some((s, n)) if s == d.blend_constants => n,
            _ => number(&mut self.tape.blends, d.blend_constants, &mut self.last.blend),
        };
        let bounds = self.tape.bounds.len() as u32;
        self.tape.bounds.extend_from_slice(d.vertex_buffers);
        self.tape.bounds.extend_from_slice(d.constants);
        let amount = match (d.indirect, d.indices.is_some()) {
            (Some((r, o)), i) => Amount::Indirect(Bound::new(r.raw_buffer().expect("a buffer"), o, 20), i),
            (None, true) => Amount::Indexed { count: d.count, instances: d.instances, first: d.first, base: d.base, first_instance: d.first_instance },
            (None, false) => Amount::Plain { count: d.count, instances: d.instances, first: d.first, first_instance: d.first_instance },
        };
        let (index, wide) = d.indices.unwrap_or((Bound::NONE, false));
        self.tape.draws.push(Drawn { pipeline, amount, index, wide, clamp: d.clamp_depth, topology: d.topology, raster, view, blend, words: *d.words, bounds, vertices: d.vertex_buffers.len() as u8, constants: d.constants.len() as u8 });
    }

    fn pipeline(&mut self, d: &Draw) -> Option<&'static Kept> {
        let drawn = d.pixel.map_or(0, |p| p.shader().targets as u32);
        let flags = d.wireframe as u32 | ((d.clamp_depth && !self.dev.gpu.caps.dynamic_clamp) as u32) << 1;
        let look = match self.last.look {
            Some((b, dr, f, n)) if b == d.blend_name && dr == drawn && f == flags => n,
            _ => {
                let p = self.pass.as_ref().expect("a pass");
                let (bound, coverage) = d.blend;
                let blend = std::array::from_fn(|i| {
                    if p.look.0[i] == Format::NONE || drawn & 1 << i == 0 {
                        Blend::default()
                    } else if bound[i].enable {
                        bound[i]
                    } else {
                        Blend { mask: bound[i].mask, ..Default::default() }
                    }
                });
                let l: Look = (blend, p.look.0, p.look.1, p.look.2, flags as u8 | (*coverage as u8) << 2);
                let n = self.dev.programs.looks.of(&l);
                self.looks.entry(n).or_insert(l);
                self.last.look = Some((d.blend_name, drawn, flags, n));
                n
            }
        };
        let layout = match d.layout {
            None => 0,
            Some(l) => {
                let a = Arc::as_ptr(l) as usize;
                match self.last.layout {
                    Some((b, n)) if a == b => n,
                    _ => {
                        let n = self.dev.programs.layouts.of(l);
                        self.last.layout = Some((a, n));
                        n
                    }
                }
            }
        };
        let class = match d.topology {
            Topology::LineStrip => Topology::Lines,
            Topology::TriangleStrip => Topology::Triangles,
            t => t,
        };
        let topology = match class {
            Topology::Points => 0,
            Topology::Lines => 1,
            _ => 2,
        };
        let key = Short { programs: [d.vertex.serial, d.pixel.map_or(0, |p| p.serial)], layout, look, topology };
        if let Some((k, p)) = self.last.kept {
            if k == key {
                return Some(p);
            }
        }
        let k = match self.pipelines.get(&key) {
            Some(k) => *k,
            None => {
                let l = d.layout.cloned().unwrap_or_else(|| self.no_layout.clone());
                // (What the vertex program doesn't write has the value the pixel program's file names for that.)
                let pixel = d.pixel.map(|p| match p.shader().locations & !d.vertex.shader().locations {
                    0 => p,
                    unfed => self.dev.program_as(p, |o| o.unfed = unfed),
                });
                let programs = [d.vertex.serial, pixel.map_or(0, |p| p.serial)];
                let k = self.dev.pipeline(PipelineKey { programs, layout: l, topology: class, look: self.looks[&look] }, d.vertex, pixel);
                self.pipelines.insert(key, k);
                k
            }
        };
        self.last.kept = Some((key, k));
        Some(k)
    }

    /// Samples are counted from here on into a query of the device's, or no longer. While they are, the pass isn't cut up.
    pub fn count_samples(&mut self, query: u32, on: bool) {
        self.counting = on;
        let at = self.tape.draws.len() as u32;
        if self.pass.is_some() {
            self.tape.passes.last_mut().expect("a pass").whole = true;
            self.tape.events.push((at, Event::Count(query, on)));
        }
    }

    /// What follows is drawn only where a word isn't zero (`not`: is zero); None: always again.
    pub fn condition(&mut self, word: Option<(Bound, bool)>) {
        let at = self.tape.draws.len() as u32;
        if self.pass.is_some() {
            self.tape.events.push((at, word.map_or(Event::Always, |(b, n)| Event::Condition(b, n))));
        }
    }

    pub fn name(&mut self, text: impl FnOnce() -> String) {
        if self.named {
            let at = self.tape.draws.len() as u32;
            self.tape.events.push((at, Event::Name(text())));
        }
    }

    // --- Other work ---------------------------------------------------------------------------------------------------

    fn work(&mut self, w: Work, l: &[Touch]) {
        self.names();
        // (Only what this touches has to be cleared before it.)
        if !self.clears.is_empty() && self.clears.iter().any(|c| l.iter().any(|t| std::ptr::eq(t.resource, c.target.resource))) {
            self.flush_clears(None);
        }
        for t in l.iter().filter(|t| t.to.writes() && !t.resource.followed()) {
            self.tape.order.follow(t.resource);
        }
        let n = self.tape.work.len() as u32;
        self.tape.work.push(Some(w));
        if self.tape.order.work(n, l) {
            self.end_pass();
        }
        // What nobody follows is left as programs read it: draws don't ask. What the processor reads is made ready for that.
        for t in l.iter().filter(|t| !t.resource.followed() || t.to.writes() && t.resource.read_back()) {
            let back = Touch { to: if t.resource.read_back() { Access::Host } else { t.resource.read_access() }.into(), ..*t };
            if t.to != back.to {
                let n = self.tape.work.len() as u32;
                self.tape.work.push(None);
                if self.tape.order.work(n, &[back]) {
                    self.end_pass();
                }
            }
        }
    }

    /// The next dispatch needs no order with the others of this number (`batch`) where they write the same things: they write other places of it, or what they add up comes out the same in any
    /// order. (An engine that puts its waits itself says so by not waiting between them.) What one writes and another reads stays in order.
    pub fn beside_each_other(&mut self, batch: u32) {
        self.batch = batch;
    }
    /// A number for that which nothing recorded so far has.
    pub fn new_batch(&mut self) -> u32 {
        self.batches = self.batches.wrapping_add(1).max(1);
        self.batches
    }

    /// A dispatch, of so many groups or of as many as a buffer says. (`told`: as in `Draw`.)
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch(&mut self, program: &'static Arc<Program>, words: &[u32; 32], constants: &[Bound], told: &[u32], uses: &[Uses], groups: [u32; 3], indirect: Option<(&'static Resource, u32)>) {
        let batch = std::mem::take(&mut self.batch);
        if let Some(k) = self.keep {
            self.log.dispatch(program, words, constants, told, uses, groups, indirect, batch);
            if k == Keep::Only {
                return;
            }
        }
        if indirect.is_none() && groups.contains(&0) || !program.usable() {
            return;
        }
        if constants.len() > CONSTANTS {
            let s = format!("{} with {} constant buffers, room for {CONSTANTS}", program.name, constants.len());
            return self.say(&s);
        }
        let mut l = std::mem::take(&mut self.touches);
        l.clear();
        for u in uses {
            let to = if u.writes { Use::new(if u.apart { Access::Apart } else { Access::Storage }, stages::COMPUTE) } else { u.resource.read_access().into() };
            match l.iter_mut().find(|t| std::ptr::eq(t.resource, u.resource) && t.mip < u.mip + u.mips && u.mip < t.mip + t.mips) {
                // (Read and written by one program: written.)
                Some(t) if t.to != to => {
                    let (a, b) = (t.mip.min(u.mip), (t.mip + t.mips).max(u.mip + u.mips));
                    *t = Touch { resource: u.resource, mip: a, mips: b - a, to: Use::new(Access::Storage, stages::COMPUTE), batch };
                }
                Some(_) => {}
                None => l.push(Touch { resource: u.resource, mip: u.mip, mips: u.mips, to, batch: if u.writes { batch } else { 0 } }),
            }
        }
        let mut at = Bound::NONE;
        if let Some((b, o)) = indirect {
            l.push(Touch { resource: b, mip: 0, mips: 1, to: Access::Indirect.into(), batch: 0 });
            at = Bound::new(b.raw_buffer().expect("a buffer"), o, 12);
        }
        let (n, bounds) = (self.tape.dispatches.len() as u32, self.tape.bounds.len() as u32);
        self.tape.bounds.extend_from_slice(constants);
        self.tape.dispatches.push(Dispatched { program, groups, indirect: at, words: *words, bounds, constants: constants.len() as u8 });
        self.work(Work::Dispatch(n), &l);
        self.touches = l;
    }

    fn buffer_at(&mut self, r: &'static Resource, offset: u32, size: u32) -> Option<Bound> {
        let Some(b) = r.raw_buffer() else {
            self.say("an image where a buffer belongs");
            return None;
        };
        if offset as u64 + size as u64 > b.size {
            let s = format!("bytes {offset} to {} of {}", offset as u64 + size as u64, r.say());
            self.say(&s);
            return None;
        }
        Some(Bound::new(b, offset, size))
    }

    /// New contents for part of a buffer, from the frame's memory.
    pub fn fill_buffer(&mut self, to: &'static Resource, offset: u32, from: Bound) {
        if let Some(k) = self.keep {
            self.log.calls.push(Call::FillBuffer { to, offset, from });
            if k == Keep::Only {
                return;
            }
        }
        let from = Bound { size: from.size & !3, ..from };
        if from.size == 0 {
            return;
        }
        if let Some(b) = self.buffer_at(to, offset, from.size) {
            self.work(Work::CopyBuffer { from, to: b }, &[whole(to, Access::CopyTo)]);
        }
    }

    /// The same for several places, which lie apart: from where in the piece, to where, bytes (whole words).
    pub fn fill_parts(&mut self, to: &'static Resource, from: Bound, parts: Vec<(u32, u32, u32)>) {
        if let Some(k) = self.keep {
            self.log.calls.push(Call::FillParts { to, from, parts: parts.clone() });
            if k == Keep::Only {
                return;
            }
        }
        let end = parts.iter().map(|p| p.1 as u64 + p.2 as u64).max().unwrap_or(0);
        if parts.is_empty() || self.buffer_at(to, 0, end.min(u32::MAX as u64) as u32).is_none() {
            return;
        }
        self.work(Work::CopyParts { from, to, parts }, &[whole(to, Access::CopyTo)]);
    }

    pub fn copy_buffer(&mut self, to: &'static Resource, offset: u32, from: &'static Resource, at: u32, size: u32) {
        if let Some(k) = self.keep {
            self.log.calls.push(Call::CopyBuffer { to, offset, from, at, size });
            if k == Keep::Only {
                return;
            }
        }
        if std::ptr::eq(to, from) {
            return self.say("a copy within one buffer");
        }
        let size = size.next_multiple_of(4);
        if let (Some(a), Some(b)) = (self.buffer_at(from, at, size), self.buffer_at(to, offset, size)) {
            self.work(Work::CopyBuffer { from: a, to: b }, &[whole(from, Access::CopyFrom), whole(to, Access::CopyTo)]);
        }
    }

    /// Words of the same value.
    pub fn fill(&mut self, to: &'static Resource, word: u32) {
        if let Some(k) = self.keep {
            self.log.calls.push(Call::Fill { to, word });
            if k == Keep::Only {
                return;
            }
        }
        let size = to.raw_buffer().map_or(0, |b| b.size as u32);
        if let Some(b) = self.buffer_at(to, 0, size) {
            self.work(Work::Fill { to: b, word }, &[whole(to, Access::CopyTo)]);
        }
    }

    /// The number of elements appended to a buffer: set, or copied into another buffer.
    pub fn set_counter(&mut self, of: &'static Resource, n: u32) {
        if let Some(k) = self.keep {
            self.log.calls.push(Call::SetCounter { of, n });
            if k == Keep::Only {
                return;
            }
        }
        let Some(c) = &of.counter else { return };
        let Some(p) = self.memory(4, 16) else { return };
        // SAFETY: four bytes, as asked for.
        unsafe { (p.ptr as *mut u32).write(n) };
        self.work(Work::CopyBuffer { from: p.at, to: Bound::new(c, 0, 4) }, &[whole(of, Access::CopyTo)]);
    }
    pub fn copy_counter(&mut self, to: &'static Resource, offset: u32, of: &'static Resource) {
        if let Some(k) = self.keep {
            self.log.calls.push(Call::CopyCounter { to, offset, of });
            if k == Keep::Only {
                return;
            }
        }
        let Some(c) = &of.counter else { return self.say("the count of a buffer that has none") };
        if let Some(b) = self.buffer_at(to, offset, 4) {
            self.work(Work::CopyBuffer { from: Bound::new(c, 0, 4), to: b }, &[whole(of, Access::CopyFrom), whole(to, Access::CopyTo)]);
        }
    }

    /// A box that is written, as much of it as the image has, and how its rows lie. None: nothing of it.
    fn held_in(&mut self, to: &'static Resource, g: Region, row: u32, rows: u32) -> Option<(Region, u32, u32)> {
        let Some(c) = to.texture.as_ref().and_then(|t| within(t, &g)) else {
            self.say(&format!("{:?} at {:?} of level {} of {}, which has no such place", g.size, g.offset, g.mip, to.say()));
            return None;
        };
        if c == g {
            return Some((g, row, rows));
        }
        self.say(&format!("{:?} at {:?} of level {} of {} cut to {:?}", g.size, g.offset, g.mip, to.say(), c.size));
        Some((c, if row == 0 { g.size[0] } else { row }, if rows == 0 { g.size[1] } else { rows }))
    }

    /// Rows of the frame's memory into a box of an image. `row`: texels from row to row, `rows`: rows from slice to slice; 0: tight.
    pub fn fill_image(&mut self, to: &'static Resource, g: Region, from: Bound, row: u32, rows: u32) {
        if let Some(k) = self.keep {
            self.log.calls.push(Call::FillImage { to, g, from, row, rows });
            if k == Keep::Only {
                return;
            }
        }
        let Some((g, row, rows)) = self.held_in(to, g, row, rows) else { return };
        if bytes_of(to, &g, row, rows).is_some_and(|n| n > from.size as u64) {
            return self.say(&format!("{} bytes for {:?} of {}", from.size, g.size, to.say()));
        }
        self.work(Work::ToImage { from, row, rows, to, region: g, stencil: false }, &[level(to, g.mip, Access::CopyTo)]);
    }
    pub fn buffer_to_image(&mut self, to: &'static Resource, g: Region, from: &'static Resource, offset: u32, row: u32, rows: u32) {
        if let Some(k) = self.keep {
            self.log.calls.push(Call::BufferToImage { to, g, from, offset, row, rows });
            if k == Keep::Only {
                return;
            }
        }
        let Some(b) = from.raw_buffer() else { return };
        let Some((g, row, rows)) = self.held_in(to, g, row, rows) else { return };
        if offset as u64 + bytes_of(to, &g, row, rows).unwrap_or(1) > b.size {
            return self.say(&format!("a picture of {:?} out of {} from {offset} on", g.size, from.say()));
        }
        self.work(Work::ToImage { from: Bound::new(b, offset, b.size as u32 - offset), row, rows, to, region: g, stencil: false }, &[whole(from, Access::CopyFrom), level(to, g.mip, Access::CopyTo)]);
    }
    /// A box of an image into a buffer, as tight rows.
    pub fn image_to_buffer(&mut self, to: &'static Resource, offset: u32, from: &'static Resource, g: Region, stencil: bool) {
        if let Some(k) = self.keep {
            self.log.calls.push(Call::ImageToBuffer { to, offset, from, g, stencil });
            if k == Keep::Only {
                return;
            }
        }
        let Some(b) = to.raw_buffer() else { return };
        // (Tight rows: a box that was cut wouldn't fill them as its reader takes them.)
        if from.texture.as_ref().and_then(|t| within(t, &g)) != Some(g) || offset as u64 + bytes_of(from, &g, 0, 0).unwrap_or(1) > b.size {
            return self.say(&format!("{:?} at {:?} of level {} of {} into {} from {offset} on", g.size, g.offset, g.mip, from.say(), to.say()));
        }
        self.work(Work::FromImage { from, region: g, to: Bound::new(b, offset, b.size as u32 - offset), stencil }, &[level(from, g.mip, Access::CopyFrom), whole(to, Access::CopyTo)]);
    }

    /// A box of one image into another of the same size.
    pub fn copy_image(&mut self, to: &'static Resource, b: Region, from: &'static Resource, a: Region) {
        if let Some(k) = self.keep {
            self.log.calls.push(Call::CopyImage { to, b, from, a });
            if k == Keep::Only {
                return;
            }
        }
        if std::ptr::eq(to, from) && a.mip == b.mip {
            return self.say("a copy within one level of an image");
        }
        let (Some(p), Some(q)) = (from.texture.as_ref().and_then(|t| within(t, &a)), to.texture.as_ref().and_then(|t| within(t, &b))) else {
            return self.say(&format!("a copy of {:?} from level {} of {} to level {} of {}, which has no such place", a.size, a.mip, from.say(), b.mip, to.say()));
        };
        let (size, layers) = (std::array::from_fn(|i| p.size[i].min(q.size[i])), p.layers.min(q.layers));
        if size != a.size || size != b.size || layers != a.layers || layers != b.layers {
            self.say(&format!("a copy of {:?} was cut to {size:?}: level {} of {} into level {} of {}", b.size, a.mip, from.say(), b.mip, to.say()));
        }
        let (a, b) = (Region { size, layers, ..a }, Region { size, layers, ..b });
        self.work(Work::CopyImage { from, a, to, b }, &[level(from, a.mip, Access::CopyFrom), level(to, b.mip, Access::CopyTo)]);
    }

    /// Makes a level of an image one colour, by its bits, outside any pass.
    pub fn clear_image(&mut self, to: &'static Resource, mip: u32, layer: u32, layers: u32, color: [u32; 4]) {
        self.work(Work::ClearColor { to, mip, layer, layers, color }, &[level(to, mip, Access::CopyTo)]);
    }
    pub fn clear_depth_image(&mut self, to: &'static Resource, mip: u32, layer: u32, layers: u32, depth: Option<f32>, stencil: Option<u8>) {
        self.work(Work::ClearDepth { to, mip, layer, layers, depth, stencil }, &[level(to, mip, Access::CopyTo)]);
    }

    /// Work of the caller's own: what it uses is brought into the accesses named first, whole, and is to be left in them. (It is recorded again where the driver had no memory for it the first time.)
    pub fn other(&mut self, uses: &[(&'static Resource, Access)], f: impl Fn(&mut gpu::Commands) + Send + Sync + 'static) {
        let l: Vec<Touch> = uses.iter().map(|u| whole(u.0, u.1)).collect();
        self.work(Work::Other(Box::new(f)), &l);
    }

    /// The same for work that is recorded anew each time the tape runs, and told which time that is.
    pub fn each(&mut self, uses: &[(&'static Resource, Access)], f: Each) {
        if let Some(k) = self.keep {
            self.log.each(uses, &f);
            if k == Keep::Only {
                return;
            }
        }
        let l: Vec<Touch> = uses.iter().map(|u| whole(u.0, u.1)).collect();
        self.stop();
        self.work(Work::Each(f), &l);
        self.stop();
    }

    /// Everything that comes after stands in steps of its own: nothing is put in front of what is recorded so far.
    pub fn stop(&mut self) {
        self.flush_clears(None);
        self.end_pass();
        self.tape.order.steps.push(Step::Run(Vec::new()));
    }

    /// How an image is left at the end of what is recorded so far.
    pub fn stands(&self, r: &'static Resource) -> Access {
        crate::order::now(r)
    }
    pub fn draws(&self) -> usize {
        self.tape.draws.len()
    }
    /// Draws, passes, pieces of work and steps so far.
    pub fn counts(&self) -> (usize, usize, usize, usize) {
        self.tape.counts()
    }
    pub fn device(&self) -> &'static Device {
        self.dev
    }
    pub fn frame(&self) -> u64 {
        self.dev.frame.load(Relaxed)
    }
    /// The targets of the pass under way.
    pub fn targets(&self) -> Option<&Targets> {
        self.pass.as_ref().map(|p| &p.targets)
    }
}

fn whole(r: &'static Resource, a: Access) -> Touch {
    Touch { resource: r, mip: 0, mips: r.mips() as u16, to: a.into(), batch: 0 }
}
fn level(r: &'static Resource, mip: u32, a: Access) -> Touch {
    Touch { resource: r, mip: mip as u16, mips: 1, to: a.into(), batch: 0 }
}

/// The number of a thing in its list, where it is put if it is new.
fn number<T: PartialEq + Copy>(l: &mut Vec<T>, x: T, last: &mut Option<(T, u16)>) -> u16 {
    let n = l.iter().rposition(|y| *y == x).unwrap_or_else(|| {
        l.push(x);
        l.len() - 1
    }) as u16;
    *last = Some((x, n));
    n
}

fn clip(r: Rect, a: Rect) -> Rect {
    let (x, y) = (r.x.max(0), r.y.max(0));
    let w = (r.x as i64 + r.width as i64).min(a.width as i64) - x as i64;
    let h = (r.y as i64 + r.height as i64).min(a.height as i64) - y as i64;
    Rect { x, y, width: w.max(0) as u32, height: h.max(0) as u32 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpu::ImageKind;

    fn texture(format: u8, width: u32, height: u32, mips: u32, layers: u32) -> TextureDesc {
        TextureDesc { kind: ImageKind::D2, format: Format(format), width, height, depth: 1, layers, mips, samples: 1, bind: 0, cube: false }
    }
    fn whole(mip: u32, layer: u32, w: u32, h: u32) -> Region {
        Region { mip, layer, layers: 1, offset: [0; 3], size: [w, h, 1] }
    }

    #[test]
    fn a_copy_stays_within_its_picture() {
        let t = texture(28, 256, 128, 3, 2);
        assert_eq!(within(&t, &whole(0, 0, 256, 128)), Some(whole(0, 0, 256, 128)));
        // A larger one is cut, as is what begins further on.
        assert_eq!(within(&t, &whole(1, 1, 256, 128)), Some(whole(1, 1, 128, 64)));
        assert_eq!(within(&t, &Region { offset: [200, 0, 0], ..whole(0, 0, 100, 8) }).map(|g| g.size), Some([56, 8, 1]));
        assert_eq!(within(&t, &Region { layers: 6, ..whole(0, 1, 8, 8) }).map(|g| g.layers), Some(1));
        // Levels, layers and places that aren't there.
        assert!(within(&t, &whole(3, 0, 1, 1)).is_none() && within(&t, &whole(0, 2, 1, 1)).is_none());
        assert!(within(&t, &Region { offset: [256, 0, 0], ..whole(0, 0, 4, 4) }).is_none() && within(&t, &Region { offset: [-1, 0, 0], ..whole(0, 0, 4, 4) }).is_none());
        // Whole blocks at the end of a small level.
        let b = texture(98, 10, 10, 4, 1);
        assert_eq!(within(&b, &whole(0, 0, 12, 12)), Some(whole(0, 0, 12, 12)));
        assert_eq!(within(&b, &whole(3, 0, 1, 1)), Some(whole(3, 0, 1, 1)));
        assert_eq!(within(&b, &whole(3, 0, 8, 8)), Some(whole(3, 0, 4, 4)));
    }
}
