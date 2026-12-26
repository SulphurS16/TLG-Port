//! What a recorded frame is made of.

use crate::order::Order;
use crate::programs::{Kept, Program};
use crate::resource::Resource;
use gpu::{Access, Buffer, Commands, RasterState, Rect, Region, Topology, View, Viewport};
use std::sync::Arc;

/// Kinds of tapes that are timed apart.
pub const KINDS: usize = 4;
/// The most constant buffers a draw or dispatch has.
pub const CONSTANTS: usize = 20;
/// The most vertex buffers a draw has.
pub const VERTICES: usize = 4;

/// A part of a buffer. (A plain address: the buffer is kept by the device until every tape that can name it has run.)
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Bound {
    pub(crate) buffer: *const Buffer,
    pub offset: u32,
    pub size: u32,
}
// SAFETY: see above; buffers themselves may be shared.
unsafe impl Send for Bound {}
unsafe impl Sync for Bound {}

impl Bound {
    pub const NONE: Bound = Bound { buffer: std::ptr::null(), offset: 0, size: 0 };
    pub fn new(buffer: &Buffer, offset: u32, size: u32) -> Bound {
        Bound { buffer, offset, size }
    }
    /// The same place, for as many bytes as another part had.
    pub fn sized(self, size: u32) -> Bound {
        Bound { size, ..self }
    }
    /// Where it is, for tables.
    pub fn key(&self) -> (usize, u32) {
        (self.buffer as usize, self.offset)
    }
    /// Where the processor writes it, of a part of the frame's memory. (To be written only: it may lie on the card.)
    pub fn ptr(&self) -> Option<*mut u8> {
        // SAFETY: kept as `get` says; within the buffer, as whoever made this one was given it.
        self.get().map(|b| b.ptr()).filter(|p| !p.is_null()).map(|p| unsafe { p.add(self.offset as usize) })
    }
    pub fn get(&self) -> Option<&Buffer> {
        // SAFETY: kept by the device for as long as a tape can name it.
        unsafe { self.buffer.as_ref() }
    }
}

/// A target of drawing: the view, and which levels and layers it is.
#[derive(Clone, Copy)]
pub struct Target {
    pub resource: &'static Resource,
    pub view: &'static View,
    pub mip: u16,
    pub layers: u16,
}

#[derive(Clone, Copy, Default)]
pub struct Targets {
    pub colors: [Option<Target>; 8],
    pub depth: Option<Target>,
}

impl Targets {
    pub(crate) fn names(&self) -> [usize; 9] {
        std::array::from_fn(|i| if i < 8 { &self.colors[i] } else { &self.depth }.as_ref().map_or(0, |t| t.view as *const View as usize))
    }
}

/// How many, and from where.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Amount {
    Plain { count: u32, instances: u32, first: u32, first_instance: u32 },
    Indexed { count: u32, instances: u32, first: u32, base: i32, first_instance: u32 },
    /// Arguments in a buffer; whether the draw has indices.
    Indirect(Bound, bool),
}

/// One draw with everything it uses.
#[derive(Clone)]
pub(crate) struct Drawn {
    pub pipeline: &'static Kept,
    pub amount: Amount,
    pub index: Bound,
    pub wide: bool,
    /// Depth is clamped, not clipped (where that can be set while recording).
    pub clamp: bool,
    pub topology: Topology,
    /// Numbers in the tape's lists.
    pub raster: u16,
    pub view: u16,
    pub blend: u16,
    pub words: [u32; 32],
    /// Its vertex buffers and then its constants (those of the vertex program first, in the order of the programs' files) in the tape's list: from where, how many of each.
    pub bounds: u32,
    pub vertices: u8,
    pub constants: u8,
}

/// What happens in a pass besides drawing, before the draw of a number.
pub(crate) enum Event {
    Clear { colors: Vec<(u32, [f32; 4])>, depth: Option<f32>, stencil: Option<u8>, layers: u32 },
    /// Samples are counted from here on, into this query; or no longer.
    Count(u32, bool),
    /// What follows is drawn only where this word isn't zero (or is, if the second is true); or without a condition again.
    Condition(Bound, bool),
    Always,
    Name(String),
}

#[derive(Clone, Copy)]
pub(crate) enum Start {
    Keep,
    Clear([f32; 4]),
}

pub(crate) struct PassDone {
    pub colors: [Option<(&'static View, Start)>; 8],
    /// With how it is used: `Depth`, `DepthRead` or `DepthHalf`.
    pub depth: Option<(&'static View, Start, Start, Access)>,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub draws: std::ops::Range<u32>,
    pub events: std::ops::Range<u32>,
    /// Samples are counted in it: it is made in one piece.
    pub whole: bool,
}

pub(crate) struct Dispatched {
    pub program: &'static Arc<Program>,
    pub groups: [u32; 3],
    /// Groups from a buffer instead.
    pub indirect: Bound,
    pub words: [u32; 32],
    /// Its constants in the tape's list.
    pub bounds: u32,
    pub constants: u8,
}

/// Small dispatches of one program as one (`Device::together`).
pub(crate) struct Many {
    /// The program's form for that.
    pub program: &'static Arc<Program>,
    /// Where its table is: the buffer's number, the row the pieces begin at, the word the groups do.
    pub table: [u32; 3],
    pub groups: u32,
}

/// A piece of work outside of drawing.
pub(crate) enum Work {
    /// Its number in the tape's list.
    Dispatch(u32),
    /// The same in the list of those.
    Many(u32),
    CopyBuffer { from: Bound, to: Bound },
    /// Parts of a piece to places of a buffer: from where, to where, bytes.
    CopyParts { from: Bound, to: &'static Resource, parts: Vec<(u32, u32, u32)> },
    /// From rows in a buffer to an image (or back): the row's texels and the rows of a slice, 0 for tight ones.
    ToImage { from: Bound, row: u32, rows: u32, to: &'static Resource, region: Region, stencil: bool },
    FromImage { from: &'static Resource, region: Region, to: Bound, stencil: bool },
    CopyImage { from: &'static Resource, a: Region, to: &'static Resource, b: Region },
    ClearColor { to: &'static Resource, mip: u32, layer: u32, layers: u32, color: [u32; 4] },
    ClearDepth { to: &'static Resource, mip: u32, layer: u32, layers: u32, depth: Option<f32>, stencil: Option<u8> },
    Fill { to: Bound, word: u32 },
    Other(Box<dyn Fn(&mut Commands) + Send + Sync>),
    /// Recorded anew each time the tape runs, in a run of its own.
    Each(Each),
}
/// Work that is told which run of its tape it is recorded for, from 1 on.
pub type Each = Arc<dyn Fn(u32, &mut Commands) + Send + Sync>;

/// Bytes that are to be taken from `from` only when the tape is run: their writer may still be at it.
pub(crate) struct Late {
    pub from: *const u8,
    pub to: *mut u8,
    pub size: usize,
}

#[derive(Default)]
pub struct Tape {
    pub(crate) order: Order,
    pub(crate) draws: Vec<Drawn>,
    pub(crate) dispatches: Vec<Dispatched>,
    pub(crate) many: Vec<Many>,
    /// What draws and dispatches have bound, one after the other.
    pub(crate) bounds: Vec<Bound>,
    pub(crate) events: Vec<(u32, Event)>,
    pub(crate) passes: Vec<PassDone>,
    pub(crate) work: Vec<Option<Work>>,
    pub(crate) rasters: Vec<RasterState>,
    pub(crate) views: Vec<(Viewport, Rect)>,
    pub(crate) blends: Vec<[f32; 4]>,
    pub(crate) chunks: Vec<u32>,
    /// What nobody asked for of the last piece of the frame's memory: which piece, from which byte to which.
    pub(crate) spare: (u32, u32, u32),
    pub(crate) late: Vec<Late>,
    /// Compute work and copies between buffers, to be run beside the drawing.
    pub(crate) beside: bool,
    /// Its number among those that name things (`Device::bury`); 0: nothing is in it yet.
    pub(crate) number: u64,
    /// What it is to its maker, below `KINDS`: how long the device and the making of commands take is noted for each.
    pub kind: u8,
    /// The frame of its maker's it belongs to, and when it was given away to be run: told again with how long it took (`Timed`).
    pub frame: u64,
    pub given: Option<std::time::Instant>,
    /// Numbers of the same kind that end with its own (`Memory`).
    pub(crate) holds: Vec<u64>,
    /// Done when its commands are made, right before they go to the device: what changes until the last moment is written into the frame's memory then.
    pub last: Option<Box<dyn FnOnce() + Send>>,
}
// SAFETY: the addresses in it are kept until it has run. While it is run, several threads only read it (its pieces of work are
// taken out before that, and handed out one by one).
unsafe impl Send for Tape {}
unsafe impl Sync for Tape {}

/// What several tapes in a row name: pieces of the frame's memory, and whatever is let go from when this was begun (`Recorder::hold`). It has to be given to the last of
/// them.
#[must_use]
pub struct Memory {
    chunks: Vec<u32>,
    pub(crate) hold: u64,
}

impl Memory {
    pub(crate) fn new(hold: u64) -> Memory {
        Memory { chunks: Vec::new(), hold }
    }
}

impl Tape {
    /// The vertex buffers and the constants of a draw.
    #[inline]
    pub(crate) fn bound(&self, d: &Drawn) -> (&[Bound], &[Bound]) {
        self.bounds[d.bounds as usize..][..d.vertices as usize + d.constants as usize].split_at(d.vertices as usize)
    }
    /// The frame's memory it holds, for tapes that are run after it and name it too.
    pub fn lend_memory(&mut self, m: &mut Memory) {
        m.chunks.append(&mut self.chunks);
    }
    /// It goes when this tape has run.
    pub fn give_memory(&mut self, m: Memory) {
        self.chunks.extend(m.chunks);
        self.holds.push(m.hold);
    }
    pub(crate) fn clear(&mut self) {
        self.order.steps.clear();
        self.draws.clear();
        self.dispatches.clear();
        self.many.clear();
        self.bounds.clear();
        self.events.clear();
        self.passes.clear();
        self.work.clear();
        self.rasters.clear();
        self.views.clear();
        self.blends.clear();
        self.chunks.clear();
        self.spare = (0, 0, 0);
        self.late.clear();
        self.last = None;
        self.kind = 0;
        (self.frame, self.given) = (0, None);
    }
    /// Draws, passes, pieces of work, and steps they were put into.
    pub fn counts(&self) -> (usize, usize, usize, usize) {
        (self.draws.len(), self.passes.len(), self.work.len(), self.order.steps.len())
    }
}
