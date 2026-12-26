//! What an engine recorded, kept call by call, so that any part of it can be recorded again with other numbers: a picture for another moment.
//!
//! `Recorder::keep` begins it: from then on every call is written down as it was given, and carried out too, or not (`Keep::Only`). `Recorder::again`
//! records a call of it once more, through the same way as the first time: what it touches is put in order anew. What the log names stays until the
//! tape has run that `Recorder::hold`'s answer was given to.

use crate::programs::Program;
use crate::recorder::{Draw, Uses};
use crate::resource::Resource;
use crate::tape::{Bound, CONSTANTS, Each, Target, Targets, VERTICES};
use gpu::{Access, Blend, RasterState, Rect, Region, Topology, VertexLayout, Viewport};
use std::sync::Arc;

/// What becomes of the calls that are written down.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Keep {
    /// They are carried out as ever.
    Too,
    /// They are only written down.
    Only,
}

type Parts = std::ops::Range<u32>;

/// A draw as it was given, its lists in the log's.
pub struct Drew {
    pub vertex: &'static Arc<Program>,
    pub pixel: Option<&'static Arc<Program>>,
    targets: u32,
    targets_name: u64,
    blend_name: u64,
    blend: u32,
    blend_constants: [f32; 4],
    raster: RasterState,
    wireframe: bool,
    clamp_depth: bool,
    pub viewport: Viewport,
    scissor: Option<Rect>,
    topology: Topology,
    pub words: [u32; 32],
    constants: Parts,
    uses: Parts,
    layout: Option<Arc<VertexLayout>>,
    vertex_buffers: [Bound; VERTICES],
    vertices: u8,
    indices: Option<(Bound, bool)>,
    count: u32,
    instances: u32,
    first: u32,
    base: i32,
    first_instance: u32,
    indirect: Option<(&'static Resource, u32)>,
    /// What its maker wanted to know of it now.
    pub mark: bool,
}

impl Drew {
    /// Which part of its indices (or corners) it draws: from where, how many.
    pub fn part(&self) -> (u32, u32) {
        (self.first, self.count)
    }
    pub fn stencil(&self) -> bool {
        self.raster.stencil
    }
}

pub struct Dispatched {
    pub program: &'static Arc<Program>,
    pub words: [u32; 32],
    constants: Parts,
    uses: Parts,
    groups: [u32; 3],
    indirect: Option<(&'static Resource, u32)>,
    batch: u32,
}

pub enum Call {
    /// Numbers in the log's lists.
    Draw(u32),
    Dispatch(u32),
    Clear { target: Target, color: Option<[f32; 4]>, depth: Option<f32>, stencil: Option<u8> },
    FillBuffer { to: &'static Resource, offset: u32, from: Bound },
    FillParts { to: &'static Resource, from: Bound, parts: Vec<(u32, u32, u32)> },
    CopyBuffer { to: &'static Resource, offset: u32, from: &'static Resource, at: u32, size: u32 },
    Fill { to: &'static Resource, word: u32 },
    SetCounter { of: &'static Resource, n: u32 },
    CopyCounter { to: &'static Resource, offset: u32, of: &'static Resource },
    FillImage { to: &'static Resource, g: Region, from: Bound, row: u32, rows: u32 },
    BufferToImage { to: &'static Resource, g: Region, from: &'static Resource, offset: u32, row: u32, rows: u32 },
    ImageToBuffer { to: &'static Resource, offset: u32, from: &'static Resource, g: Region, stencil: bool },
    CopyImage { to: &'static Resource, b: Region, from: &'static Resource, a: Region },
    /// Number in the log's list.
    Each(u32),
}

#[derive(Default)]
pub struct Log {
    pub calls: Vec<Call>,
    pub draws: Vec<Drew>,
    pub dispatches: Vec<Dispatched>,
    targets: Vec<(u64, Targets)>,
    blends: Vec<(u64, ([Blend; 8], bool))>,
    /// Constants, and the numbers their maker has for them.
    bounds: Vec<Bound>,
    told: Vec<u32>,
    uses: Vec<Uses>,
    each: Vec<(Vec<(&'static Resource, Access)>, Each)>,
}

/// What can be told anew of a draw or a dispatch before it is recorded again.
pub struct Again<'a> {
    pub words: &'a mut [u32; 32],
    /// The vertex program's, then the pixel program's, each in the order of its file.
    pub constants: &'a mut [Bound],
    /// The numbers their maker gave for them (`Draw::told`), 0: none.
    pub told: &'a [u32],
    pub uses: &'a mut Vec<Uses>,
    /// Of a draw.
    pub viewport: &'a mut Viewport,
    /// Of a draw: other targets than its own, with their name (`Draw::targets_name`).
    pub targets: &'a mut Option<(Targets, u64)>,
}

impl Log {
    pub fn clear(&mut self) {
        self.calls.clear();
        self.draws.clear();
        self.dispatches.clear();
        self.targets.clear();
        self.blends.clear();
        self.bounds.clear();
        self.told.clear();
        self.uses.clear();
        self.each.clear();
    }
    pub(crate) fn each(&mut self, uses: &[(&'static Resource, Access)], f: &Each) {
        self.calls.push(Call::Each(self.each.len() as u32));
        self.each.push((uses.to_vec(), f.clone()));
    }

    pub(crate) fn draw(&mut self, d: &Draw) {
        if self.targets.last().is_none_or(|t| t.0 != d.targets_name) {
            self.targets.push((d.targets_name, *d.targets));
        }
        if self.blends.last().is_none_or(|b| b.0 != d.blend_name) {
            self.blends.push((d.blend_name, *d.blend));
        }
        let mut vertex_buffers = [Bound::NONE; VERTICES];
        let n = d.vertex_buffers.len().min(VERTICES);
        vertex_buffers[..n].copy_from_slice(&d.vertex_buffers[..n]);
        let (constants, uses) = (self.constants_of(d.constants, d.told), add(&mut self.uses, d.uses));
        self.calls.push(Call::Draw(self.draws.len() as u32));
        self.draws.push(Drew {
            vertex: d.vertex,
            pixel: d.pixel,
            targets: self.targets.len() as u32 - 1,
            targets_name: d.targets_name,
            blend_name: d.blend_name,
            blend: self.blends.len() as u32 - 1,
            blend_constants: d.blend_constants,
            raster: d.raster,
            wireframe: d.wireframe,
            clamp_depth: d.clamp_depth,
            viewport: d.viewport,
            scissor: d.scissor,
            topology: d.topology,
            words: *d.words,
            constants,
            uses,
            layout: d.layout.cloned(),
            vertex_buffers,
            vertices: n as u8,
            indices: d.indices,
            count: d.count,
            instances: d.instances,
            first: d.first,
            base: d.base,
            first_instance: d.first_instance,
            indirect: d.indirect,
            mark: d.mark,
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dispatch(&mut self, program: &'static Arc<Program>, words: &[u32; 32], constants: &[Bound], told: &[u32], uses: &[Uses], groups: [u32; 3], indirect: Option<(&'static Resource, u32)>, batch: u32) {
        let (constants, uses) = (self.constants_of(constants, told), add(&mut self.uses, uses));
        self.calls.push(Call::Dispatch(self.dispatches.len() as u32));
        self.dispatches.push(Dispatched { program, words: *words, constants, uses, groups, indirect, batch });
    }

    fn constants_of(&mut self, l: &[Bound], told: &[u32]) -> Parts {
        let p = add(&mut self.bounds, l);
        self.told.extend_from_slice(&told[..told.len().min(l.len())]);
        self.told.resize(self.bounds.len(), 0);
        p
    }
    /// The numbers its maker has for its constants.
    pub fn told(&self, d: &Drew) -> &[u32] {
        &self.told[d.constants.start as usize..d.constants.end as usize]
    }

    /// The targets of a draw.
    pub fn targets(&self, d: &Drew) -> &Targets {
        &self.targets[d.targets as usize].1
    }
    /// Its constants, in the order of its programs' files.
    pub fn constants(&self, d: &Drew) -> &[Bound] {
        &self.bounds[d.constants.start as usize..d.constants.end as usize]
    }
    /// What a draw reads and writes besides.
    pub fn uses(&self, d: &Drew) -> &[Uses] {
        &self.uses[d.uses.start as usize..d.uses.end as usize]
    }
}

fn add<T: Copy>(to: &mut Vec<T>, l: &[T]) -> Parts {
    let a = to.len() as u32;
    to.extend_from_slice(l);
    a..to.len() as u32
}

impl crate::Recorder {
    /// From here on calls are written down, and carried out or not; None: no longer.
    pub fn keep(&mut self, how: Option<Keep>) {
        self.keep = how;
    }
    pub fn keeping(&self) -> Option<Keep> {
        self.keep
    }
    /// The log, to be read or emptied.
    pub fn log(&mut self) -> &mut Log {
        &mut self.log
    }
    /// The log so far, with one to go on in.
    pub fn take_log(&mut self, with: Log) -> Log {
        std::mem::replace(&mut self.log, with)
    }

    /// Records a call of a log's once more. `change` may tell a draw's or a dispatch's numbers anew, or have it left out (false). `lists`: for its
    /// own use, to be kept between calls.
    pub fn again(&mut self, l: &Log, c: &Call, lists: &mut Vec<Uses>, change: &mut dyn FnMut(&Call, Again) -> bool) {
        debug_assert!(self.keep.is_none());
        let mut constants = [Bound::NONE; CONSTANTS];
        match *c {
            Call::Draw(n) => {
                let d = &l.draws[n as usize];
                let (mut words, mut viewport, mut other) = (d.words, d.viewport, None);
                let from = &l.bounds[d.constants.start as usize..d.constants.end as usize];
                let constants = &mut constants[..from.len().min(CONSTANTS)];
                constants.copy_from_slice(&from[..constants.len()]);
                lists.clear();
                lists.extend_from_slice(l.uses(d));
                if !change(c, Again { words: &mut words, constants, told: l.told(d), uses: lists, viewport: &mut viewport, targets: &mut other }) {
                    return;
                }
                self.draw(&Draw {
                    vertex: d.vertex,
                    pixel: d.pixel,
                    targets: other.as_ref().map_or_else(|| l.targets(d), |t| &t.0),
                    targets_name: other.as_ref().map_or(d.targets_name, |t| t.1),
                    blend_name: d.blend_name,
                    blend: &l.blends[d.blend as usize].1,
                    blend_constants: d.blend_constants,
                    raster: d.raster,
                    wireframe: d.wireframe,
                    clamp_depth: d.clamp_depth,
                    viewport,
                    scissor: d.scissor,
                    topology: d.topology,
                    words: &words,
                    constants,
                    told: &[],
                    uses: lists,
                    layout: d.layout.as_ref(),
                    vertex_buffers: &d.vertex_buffers[..d.vertices as usize],
                    indices: d.indices,
                    count: d.count,
                    instances: d.instances,
                    first: d.first,
                    base: d.base,
                    first_instance: d.first_instance,
                    indirect: d.indirect,
                    mark: d.mark,
                });
            }
            Call::Dispatch(n) => {
                let d = &l.dispatches[n as usize];
                let mut words = d.words;
                let from = &l.bounds[d.constants.start as usize..d.constants.end as usize];
                let constants = &mut constants[..from.len().min(CONSTANTS)];
                constants.copy_from_slice(&from[..constants.len()]);
                lists.clear();
                lists.extend_from_slice(&l.uses[d.uses.start as usize..d.uses.end as usize]);
                if !change(c, Again { words: &mut words, constants, told: &l.told[d.constants.start as usize..d.constants.end as usize], uses: lists, viewport: &mut Viewport::default(), targets: &mut None }) {
                    return;
                }
                // (Those of one number in the log are of one here, but of none that was recorded before.)
                if d.batch != 0 {
                    if self.again.0 != d.batch {
                        self.again = (d.batch, self.new_batch());
                    }
                    self.beside_each_other(self.again.1);
                }
                self.dispatch(d.program, &words, constants, &[], lists, d.groups, d.indirect);
            }
            Call::Clear { target, color, depth, stencil } => self.clear(target, color, depth, stencil),
            Call::FillBuffer { to, offset, from } => self.fill_buffer(to, offset, from),
            Call::FillParts { to, from, ref parts } => self.fill_parts(to, from, parts.clone()),
            Call::CopyBuffer { to, offset, from, at, size } => self.copy_buffer(to, offset, from, at, size),
            Call::Fill { to, word } => self.fill(to, word),
            Call::SetCounter { of, n } => self.set_counter(of, n),
            Call::CopyCounter { to, offset, of } => self.copy_counter(to, offset, of),
            Call::FillImage { to, g, from, row, rows } => self.fill_image(to, g, from, row, rows),
            Call::BufferToImage { to, g, from, offset, row, rows } => self.buffer_to_image(to, g, from, offset, row, rows),
            Call::ImageToBuffer { to, offset, from, g, stencil } => self.image_to_buffer(to, offset, from, g, stencil),
            Call::CopyImage { to, b, from, a } => self.copy_image(to, b, from, a),
            Call::Each(n) => {
                let (uses, f) = &l.each[n as usize];
                self.each(uses, f.clone());
            }
        }
    }
}
