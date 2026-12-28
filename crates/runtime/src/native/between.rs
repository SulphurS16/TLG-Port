//! Pictures between two of the engine's frames.
//!
//! The engine's frame is recorded as ever up to where its scene begins: what is simulated, skinned and culled. From there on it is only written down (`frame::Log`): the scene,
//! its finishing (`finishing`), smoothing, the interface. When the engine is done with the frame, that is recorded once more, for any moment between the last frame and this one:
//! its commands are made once and run for each of the frame's pictures (`frame::Device::make`), at `part` 1/n, 2/n ... 1 of the way. Both ends are known, so nothing is guessed. The
//! last picture is the engine's own.
//!
//! What is told anew:
//! - The camera, and all that is worked out from it, by the names the programs have for their constants (`BLOCKS`, `retell`): the processor writes that for each picture just before it
//!   goes to the card (`Many::tell`).
//! - The places of things, by where they were and are (`PrevObjectToWorld`): the card works them out, a thousand at once (`crates/between`: `places.comp`).
//! - What the card moved: skins and trees in the wind, by the corners of the last frame, of which copies are kept (`Skin`); leaves, grass and feathers, whose places the
//!   engine keeps for two frames; particles, which know where they were (`Moved`). Some hundred pieces, all of them one run of `moved.comp` (`Pieces`).
//! - Where something was before, for its motion: in the picture before this one. How long the motion blur is goes up by as much.
//!
//! What goes on once a frame (particles, wetness) is done in the engine's part, before all pictures. Steps that go on from the last frame's results (light in the air,
//! reflections) keep that frame's camera as the one before.
//!
//! Shadow maps (`Shade`) are written down as well: what stands is drawn into them once and kept, what moves (characters, feathers, things) for each picture on top of that.
//! Leaves and grass count as standing there. What the engine picks for its camera (`see`) is picked for the last frame's too: it is still seen in the pictures between.
//!
//! `native between <n>|auto|off` (`TLG_BETWEEN=<n>|auto`): n pictures more for each frame, or as many as there is room for (`room`). `native between check`: tells how well the numbers told anew for the engine's own
//! moment fit the engine's. `native between zero`: one picture more, for the moment of the last frame: it has to look like that frame's own. What doesn't isn't told anew.

use super::js;
use super::layer::Layer;
use super::patch::{own, rd, wr};
use super::known::mix;
use super::things::Shown;
use super::view::View;
use super::{device, rays, turn, upscaling};
use between::{Camera, M4, between, inverse, mul, went, wide};
use frame::{Plain, Again, Bound, BufferDesc, Call, Cpu, Keep, Log, Memory, Piece, Resource, Target, Targets, Uses, ViewKey, bind};
use gpu::{Access, Format, Load, Pass, Pipeline, PipelineDesc, Region};
use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// Pictures between two frames: so many, or as many as there is room for (`AUTO`). (u32::MAX: not asked yet.)
static WANTED: AtomicU32 = AtomicU32::new(u32::MAX);
pub const AUTO: u32 = 1000;
pub const MOST: u32 = 15;
/// How many the frame under way gets.
static NOW: AtomicU32 = AtomicU32::new(0);
static CHECK: AtomicBool = AtomicBool::new(false);
static ZERO: AtomicBool = AtomicBool::new(false);

/// Frames with pictures between, frames without though there were to be, pictures, nanoseconds to record them (once a frame), places of things told anew, things drawn by another camera, things that moved
/// untold; pieces of what the card moved, and how many corners, rows and particles are in them.
pub static COUNTS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

pub fn wanted() -> u32 {
    let n = WANTED.load(Relaxed);
    if n != u32::MAX {
        return n;
    }
    let n = match std::env::var("TLG_BETWEEN") {
        Ok(v) if v == "auto" => AUTO,
        Ok(v) => v.parse::<u32>().unwrap_or(0).min(MOST),
        Err(_) => match crate::pc_settings::get("frames_between").as_str() {
            // (So many always, where the card can do them or not: the player's word. No more than a limit leaves room for: `allowed`.)
            v => number(v).unwrap_or(AUTO),
        },
    };
    WANTED.store(n, Relaxed);
    n
}
/// How many a word means: `3x` so many times the game's own frames, two between; or their number itself.
fn number(v: &str) -> Option<u32> {
    match v {
        "off" => Some(0),
        "auto" => Some(AUTO),
        _ => v.strip_suffix('x').map_or_else(|| v.parse::<u32>().ok(), |n| n.parse::<u32>().ok()?.checked_sub(1)).map(|n| n.min(MOST)),
    }
}
/// How many a limit leaves room for: it holds all pictures together, and the game is to keep thirty frames a second of its own (the owner, 2026-12-28). With three behind each at 60 it had fifteen, and moved and
/// answered like that. (After another port, `between::allowed` there.)
pub fn allowed(limit: Option<f64>) -> u32 {
    limit.map_or(MOST, |l| ((l / 29.5) as u32).saturating_sub(1).min(MOST))
}
/// The next frame gets so many (`flow` says, by what there is room for).
pub fn next(n: u32) {
    NOW.store(n.min(MOST), Relaxed);
}
pub fn switch(s: &str) -> Result<(), String> {
    if s == "check" {
        CHECK.store(true, Relaxed);
        return Ok(());
    }
    let n = if s == "zero" { 1 } else { number(s).ok_or("native between <n>|<n>x|auto|off|check|zero")? };
    ZERO.store(s == "zero", Relaxed);
    WANTED.store(n, Relaxed);
    crate::info!("native: {} between two frames", if n == AUTO { "as many pictures as there is room for".into() } else { format!("{n} pictures") });
    Ok(())
}

// --- What programs are told and do ---------------------------------------------------------------------------------------------------

/// What a block of constants knows of the camera and of places.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Knows {
    Node,
    Primitive,
    Picture,
    Particle,
    SmallParticle,
    Cascades,
    Occlusion,
    Tiles,
    Shadow,
    Decal,
}

/// By name, with a field that tells it from others of that name.
const BLOCKS: &[(&str, &str, u32, Knows)] = &[
    ("ConstantBufferNode", "ScreenToPrevScreen", 0x230, Knows::Node),
    ("ConstantBufferPrimitive", "PrevObjectToWorld", 0xe0, Knows::Primitive),
    ("ConstantBufferPostProcess", "PP_BlurParams", 0x1c0, Knows::Picture),
    ("VSC_Particle", "Ptcl_InvView", 0x1b0, Knows::Particle),
    ("VSC_Particle", "CameraRight", 0x30, Knows::SmallParticle),
    ("ConstantBufferCascades", "CascadeScreenToScreen", 0x100, Knows::Cascades),
    ("ConstBuf", "SSAO_WorldToCamera", 0x40, Knows::Occlusion),
    ("TileCullConstants", "CameraView", 0, Knows::Tiles),
    ("ConstantBufferShadow", "LightToScreen", 0, Knows::Shadow),
    ("ConstantBufferSSD", "SSD_ObjectToScreen", 0x80, Knows::Decal),
];

/// What a program is to the pictures between, by its file.
#[derive(Default, Clone)]
pub struct Part {
    /// Its blocks that know something, by slot.
    pub knows: Vec<(u8, Knows)>,
    /// It goes on once a frame.
    pub once: bool,
    /// It writes places of its own in what others of its kind write too: each particle its own. (The console runs them without a wait between them.)
    pub apart: bool,
    /// It goes on from the last frame's results, by that frame's camera.
    pub history: bool,
    /// Where it writes the corners of a mesh, for the frame's drawing and (skins) as they lie in the world.
    pub corners: Option<(u8, Option<u8>)>,
    /// It moves feathers.
    pub feathers: bool,
    /// Where it reads corners, where it reads those of the frame before, whether it draws particles.
    reads: Reads,
}

#[derive(Clone, Copy, Default, PartialEq, Debug)]
enum Reads {
    #[default]
    Nothing,
    /// A mesh, and maybe things placed by rows of numbers.
    Mesh,
    Particles,
}

impl Part {
    pub fn of(file: &[u8], vertex: bool) -> Part {
        let l = shaders::Program::blocks(file).unwrap_or_default();
        let has = |names: &[&str]| l.iter().any(|b| names.contains(&b.name.as_str()));
        let knows: Vec<_> = l.iter().filter_map(|b| BLOCKS.iter().find(|x| x.0 == b.name && b.fields.iter().any(|f| f.name == x.1 && f.offset == x.2)).map(|x| (b.slot as u8, x.3))).collect();
        let reads = match vertex {
            true if knows.iter().any(|k| k.1 == Knows::Particle) => Reads::Particles,
            true => Reads::Mesh,
            false => Reads::Nothing,
        };
        Part {
            apart: !vertex && has(&["CB_UpdateParticleCommon", "CB_StaticParticleCommon"]),
            once: has(&["CB_UpdateParticleCommon", "CB_StaticParticleCommon", "WetConstants", "ForceWetConstants", "GlobalWetConstants"]) || !vertex && has(&["VSC_Particle"]) && l.len() == 1,
            history: has(&["LightVolumeConstants"]) && has(&["ConstantBufferNode"]),
            corners: if has(&["SkinningConstants"]) { Some((2, Some(0))) } else if has(&["CB_ApplyCluster"]) { Some((0, None)) } else { None },
            feathers: l.iter().any(|b| b.name == "CB_Simulation" && b.fields.iter().any(|f| f.name == "cb_FurTick")),
            knows,
            reads,
        }
    }
    /// It draws particles.
    pub fn particles(&self) -> bool {
        self.reads == Reads::Particles
    }
    /// Whether slot `slot` of the vertex program at hand may hold something that moved.
    pub fn may_move(&self, slot: u8) -> bool {
        match self.reads {
            Reads::Nothing => false,
            Reads::Mesh => matches!(slot, CORNERS | OLD_CORNERS | ROWS | OLD_ROWS),
            Reads::Particles => slot == CORNERS,
        }
    }
}

/// The slots of vertex programs that hold what the card moved: corners; as they lay in the world a frame before; rows that place leaves, grass, feathers; those of a frame
/// before.
const CORNERS: u8 = 0;
const OLD_CORNERS: u8 = 88;
const ROWS: u8 = 81;
const OLD_ROWS: u8 = 82;

// --- What is kept while a frame is written down --------------------------------------------------------------------------------------------

/// A block of this frame's constants, as it was told.
struct Block {
    at: Bound,
    knows: Knows,
    /// The scene is drawn with it.
    used: bool,
    /// Of a thing that moved though the engine tells it as standing: where it was (in `State::strays`).
    stray: Option<u32>,
    /// Its numbers, in `State::numbers`.
    from: usize,
    size: usize,
    /// Of a thing: whether the scene's camera sees it by this (others are seen by another), once it was looked at.
    by_scene: Option<bool>,
}

/// A mesh whose corners the card writes: those of the last frame are kept.
struct Skin {
    now: &'static Resource,
    /// The same corners in the world, this frame's.
    world: Option<&'static Resource>,
    copy: Option<Arc<Resource>>,
    /// The frames whose corners the copy holds, and which wrote them last.
    has: u64,
    seen: u64,
}

/// How the elements of a buffer are read (`moved.comp`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kind {
    Corners,
    Rows,
    Particles,
    /// Corners as they lie in the world.
    World,
}
impl Kind {
    fn bytes(self) -> u32 {
        if self == Kind::Particles { 112 } else { 32 }
    }
    fn number(self) -> u32 {
        match self {
            Kind::Corners | Kind::World => 0,
            Kind::Rows => 1,
            Kind::Particles => 2,
        }
    }
}
/// The same for elements that are kept as they are: eight words.
const KEPT: u32 = 3;

/// The table of `moved.comp`: whose piece each group of 64 elements is, and the pieces.
#[derive(Default)]
struct Pieces {
    groups: Vec<u16>,
    pieces: Vec<[u32; 8]>,
}
impl Pieces {
    /// `buffers`: with what was, what is, what is to be. `which`: the share it is made for. `other`: where rows for the other share go as well, `NONE`.
    fn add(&mut self, buffers: [u32; 3], count: u32, kind: u32, which: u32, other: u32) {
        let (n, first) = (self.pieces.len(), self.groups.len());
        self.groups.resize(first + count.div_ceil(64) as usize, n as u16);
        self.pieces.push([buffers[0], buffers[1], buffers[2], count | kind << 30, which, first as u32, other, 0]);
    }
    fn words(&self) -> usize {
        self.groups.len().div_ceil(2) + self.pieces.len() * 8
    }
    fn write(&self, out: &mut [u32]) {
        let (groups, pieces) = out.split_at_mut(self.groups.len().div_ceil(2));
        for (o, g) in groups.iter_mut().zip(self.groups.chunks(2)) {
            *o = g[0] as u32 | (g.get(1).copied().unwrap_or(0) as u32) << 16;
        }
        for (o, p) in pieces.chunks_exact_mut(8).zip(&self.pieces) {
            o.copy_from_slice(p);
        }
    }
}

/// A buffer that isn't there.
const NONE: u32 = u32::MAX;

/// One run over a part of that table: its groups, and what it touches.
#[derive(Default)]
struct Run {
    first: u32,
    groups: u32,
    uses: Vec<(&'static Resource, Access)>,
}
/// What the card moved, for a frame's pictures, and what of it is kept for the next frame, with the table both are in.
struct Moves {
    table: &'static Resource,
    pieces: u32,
    pictures: Run,
    kept: Run,
}
/// Groups the card is asked for at a time (any card takes 65535).
const GROUPS: u32 = 32768;
impl Moves {
    fn run(&self, l: &mut Layer, r: &Run, moment: u32) -> Result<(), String> {
        if r.groups == 0 {
            return Ok(());
        }
        let [_, p] = programs()?;
        let words = [moment, self.table.words(device().gpu, 0, self.table.buffer.map_or(0, |b| b.size as u64))?, self.pieces];
        let (first, groups) = (r.first, r.groups);
        l.rec.other(&r.uses, move |c| {
            for at in (0..groups).step_by(GROUPS as usize) {
                c.compute(p, &[words[0], words[1], words[2], first + at], (groups - at).min(GROUPS), 1, 1);
            }
        });
        Ok(())
    }
}

/// A part of a buffer.
#[derive(Clone, Copy)]
struct Place {
    resource: &'static Resource,
    offset: u32,
    size: u32,
}
impl Place {
    fn of(v: &'static Shown) -> Place {
        Place { resource: v.resource(), offset: v.bytes.0, size: v.bytes.1 }
    }
    fn words(&self) -> Result<u32, String> {
        self.resource.words(device().gpu, self.offset as u64, self.size as u64)
    }
}

/// Something the card moved, as it is and as it was a frame before.
struct Moved {
    kind: Kind,
    before: Place,
    now: Place,
    /// It is read for the moment itself, for the picture before.
    wants: [bool; 2],
    /// What stands for these.
    stands: [Option<Place>; 2],
}

/// Buffers on the card: the numbers of the moment at hand (`moment.glsl`), the frame's things (`places.comp`), and what programs are told in place of the engine's constants: first the
/// blocks the processor tells, then the places of things.
#[derive(Default)]
struct Told {
    moment: Option<Arc<Resource>>,
    table: Option<Arc<Resource>>,
    told: Option<Arc<Resource>>,
    pieces: Option<Arc<Resource>>,
}

/// A number among a draw's words that names something that may have moved.
struct Read {
    draw: u32,
    word: u8,
    slot: u8,
    particles: bool,
    /// Its texels' format, where the program has them converted, else 0.
    format: u32,
    shown: &'static Shown,
}
/// The same, once it is known what: `old` 0 as it is, 1 as it was.
struct Patch {
    draw: u32,
    word: u8,
    old: u8,
    format: u32,
    moved: u32,
}

/// The frame's shadow maps, written down.
#[derive(Default)]
struct Shade {
    log: Log,
    reads: Vec<Read>,
    /// What of the draws moved, and who reads that; the draws that move at all; the blocks of constants with a place of theirs.
    patches: Vec<Patch>,
    moving: Vec<u32>,
    blocks: Vec<u32>,
    /// The maps they are drawn into.
    maps: Vec<&'static Resource>,
    /// Something is drawn into them by its stencil.
    stencil: bool,
}

/// Buffers of ours for one thing that moved, by the engine's.
struct Own {
    buffers: [Arc<Resource>; 2],
    used: u64,
}

#[derive(Default)]
pub struct State {
    /// Pictures between, for the frame under way.
    n: u32,
    /// Its scene is written down.
    writing: bool,
    /// It is one picture, and what its programs are told of the camera is noted: that is turned to where the mouse is right before it goes to the card (`Late`).
    turning: bool,
    /// The draw at hand goes into a shadow map: it is written down too.
    aside: bool,
    shade: Shade,
    /// What the shadow maps hold of what stands, by the engine's, and in which frame they were last used.
    stands: HashMap<u64, (Arc<Resource>, u64), Plain>,
    /// Rows that place feathers, this frame's.
    feathers: HashSet<u64, Plain>,
    hold: Option<Memory>,
    blocks: Vec<Block>,
    numbers: Vec<f32>,
    /// By the numbers of the frame's copies of constants: the block each is, from 1 on; 0: it is none that knows anything.
    copies: Vec<u32>,
    skins: HashMap<u64, Skin, Plain>,
    /// The things of the last frame that the engine told as standing, and that frame's number.
    places: Places,
    placed: u64,
    /// Room for this frame's.
    room: Places,
    strays: Vec<M4>,
    /// Of the draw at hand, then of all.
    reading: Vec<Read>,
    reads: Vec<Read>,
    moved: Vec<Moved>,
    patches: Vec<Patch>,
    /// Numbers of dispatches in the log that go on from the last frame.
    history: Vec<u32>,
    own: HashMap<(u64, Kind), Own, Plain>,
    told: Told,
    spare: Log,
    lists: Vec<Uses>,
    /// When the last frame was handed over, and how long the last ones took from one to the next, in seconds.
    last: Option<Instant>,
    each: f64,
}

/// Numbers of a frame that were told (`Many`), as room for a later one's: they come to a megabyte and more, which took new memory in every frame.
static SPARE: Mutex<Vec<Vec<f32>>> = Mutex::new(Vec::new());

/// A frame begins to be recorded.
pub fn frame_begins(l: &mut Layer) {
    let n = NOW.load(Relaxed);
    let hold = if n > 0 { Some(l.rec.hold()) } else { None };
    let b = &mut l.between;
    b.n = n;
    b.turning = n == 0 && turn::turning();
    b.hold = hold;
    b.writing = false;
    b.aside = false;
    b.shade.log.clear();
    b.shade.reads.clear();
    b.shade.maps.clear();
    b.feathers.clear();
    b.blocks.clear();
    if b.numbers.capacity() == 0 && (n > 0 || b.turning) {
        b.numbers = SPARE.lock().pop().unwrap_or_default();
    }
    b.numbers.clear();
    b.copies.clear();
    b.copies.push(0);
    b.reading.clear();
    b.reads.clear();
    b.moved.clear();
    b.patches.clear();
    b.history.clear();
    if n == 0 && !b.skins.is_empty() {
        device().bury(std::mem::take(&mut b.skins).into_values().filter_map(|s| s.copy).collect::<Vec<_>>());
        device().bury(std::mem::take(&mut b.own).into_values().map(|o| o.buffers).collect::<Vec<_>>());
        device().bury(std::mem::take(&mut b.stands).into_values().map(|s| s.0).collect::<Vec<_>>());
    }
}

impl State {
    /// Pictures between are to be made of the frame under way.
    pub fn on(&self) -> bool {
        self.n > 0
    }
    /// What the frame's programs are told of the camera is noted.
    pub fn notes(&self) -> bool {
        self.n > 0 || self.turning
    }
    pub fn writing(&self) -> bool {
        self.writing
    }
    /// How many pictures the frame under way gets.
    pub fn pictures(&self) -> u32 {
        self.n + 1
    }
    /// How many recordings on from the one under way that of the scene is.
    pub fn ahead(&self) -> u64 {
        self.writing as u64
    }
    /// Constants were copied for the card. Returns the number of the copy, from 1 on, by which the log names it: some programs read a block without its telling names, before or after one that has
    /// them, and are told the same (the eyes of the armoured ones lost their glow while only the others were).
    pub fn copied(&mut self) -> u32 {
        if self.n == 0 {
            return 0;
        }
        self.copies.push(0);
        self.copies.len() as u32 - 1
    }
    /// The block a copy is, from 1 on; 0: none.
    #[inline]
    fn block(&self, copy: u32) -> usize {
        self.copies.get(copy as usize).map_or(0, |n| *n as usize)
    }
    /// Copy `copy` is a block that knows something, its numbers `size` bytes at `from`. Returns the block's number, from 1 on.
    ///
    /// # Safety
    /// They can be read.
    pub unsafe fn told(&mut self, copy: u32, at: Bound, knows: Knows, from: *const u8, size: usize) -> u32 {
        let (n, first) = (size / 4, self.numbers.len());
        self.numbers.reserve(n);
        // SAFETY: the caller's promise, and room for as many.
        unsafe {
            std::ptr::copy_nonoverlapping(from, self.numbers.as_mut_ptr().add(first) as *mut u8, n * 4);
            self.numbers.set_len(first + n);
        }
        self.blocks.push(Block { at, knows, used: false, stray: None, from: first, size: n, by_scene: None });
        let block = self.blocks.len() as u32;
        if let Some(c) = self.copies.get_mut(copy as usize).filter(|_| copy != 0) {
            *c = block;
        }
        block
    }
    /// What was held back is recorded now, with these copies: their blocks count like those of the scene. (Looked up before the frame was written down, they didn't until 2026-12-27. So the blur of
    /// pictures between was that of a whole frame: too short for what moves by itself, and without its limit for what the mouse turns.)
    pub fn held(&mut self, copies: &[u32]) {
        if self.writing() {
            for n in copies.iter().map(|c| self.block(*c)).filter(|n| *n != 0).collect::<Vec<_>>() {
                self.uses(n as u32);
            }
        }
    }
    /// The scene is drawn with block `number`.
    pub fn uses(&mut self, number: u32) {
        self.blocks[number as usize - 1].used = true;
    }
    /// A dispatch writes the corners of a mesh.
    pub fn wrote(&mut self, now: &'static Resource, world: Option<&'static Resource>, frame: u64) {
        let s = self.skins.entry(now.serial).or_insert(Skin { now, world, copy: None, has: 0, seen: 0 });
        (s.world, s.seen) = (world, frame);
    }
    /// A draw begins; `aside`: into a shadow map.
    pub fn begins_draw(&mut self, aside: bool) {
        self.aside = aside;
        self.reading.clear();
    }
    /// What the draw at hand reads is to be noted.
    pub fn noting(&self) -> bool {
        self.writing || self.aside
    }
    /// A dispatch moves feathers, whose places are in this.
    pub fn moved_feathers(&mut self, rows: &'static Resource) {
        self.feathers.insert(rows.serial);
    }
    /// Whether one of these is a shadow map that is only written down so far.
    pub fn shaded(&self, uses: &[Uses]) -> bool {
        !self.shade.maps.is_empty() && uses.iter().any(|u| self.shade.maps.iter().any(|m| std::ptr::eq(*m, u.resource)))
    }
    /// The vertex program at hand reads something that may have moved.
    pub fn reads(&mut self, word: usize, slot: u8, format: u32, particles: bool, shown: &'static Shown) {
        self.reading.push(Read { draw: 0, word: word as u8, slot, particles, format, shown });
    }
    /// The draw at hand has been written down, as number `draw`.
    pub fn drew(&mut self, draw: u32) {
        let to = if self.aside { &mut self.shade.reads } else { &mut self.reads };
        to.extend(self.reading.drain(..).map(|r| Read { draw, ..r }));
    }
    /// The dispatch that is written down as number `dispatch` goes on from the last frame's results.
    pub fn goes_on(&mut self, dispatch: u32) {
        self.history.push(dispatch);
    }

    /// The frame is written down: what of it moved, and who reads that.
    fn resolve(&mut self, frame: u64) {
        let reads = std::mem::take(&mut self.reads);
        // Who is who, by the draws that name both.
        let mut rows: HashMap<u64, (Place, Place), Plain> = HashMap::default();
        let mut worlds: HashMap<u64, u64, Plain> = HashMap::default();
        for l in reads.chunk_by(|a, b| a.draw == b.draw) {
            let find = |slot: u8| l.iter().find(|r| r.slot == slot).map(|r| Place::of(r.shown));
            if let (Some(now), Some(before)) = (find(ROWS), find(OLD_ROWS)) {
                if now.size == before.size && now.resource.serial != before.resource.serial {
                    rows.insert(now.resource.serial, (before, now));
                }
            }
            if let (Some(now), Some(world)) = (find(CORNERS), find(OLD_CORNERS)) {
                worlds.insert(world.resource.serial, now.resource.serial);
            }
        }
        let before_of: HashMap<u64, u64, Plain> = rows.iter().map(|(now, (b, _))| (b.resource.serial, *now)).collect();
        let mut known: HashMap<(u64, Kind), u32, Plain> = HashMap::default();
        let shaded = std::mem::take(&mut self.shade.reads);
        self.shade.patches.clear();
        for (r, shade) in reads.iter().map(|r| (r, false)).chain(shaded.iter().map(|r| (r, true))) {
            let (p, serial) = (Place::of(r.shown), r.shown.resource().serial);
            // (Shadows of what only sways are drawn once a frame.)
            if shade && !match r.slot {
                CORNERS => self.skins.get(&serial).is_some_and(|s| s.world.is_some()),
                ROWS => self.feathers.contains(&serial),
                _ => false,
            } {
                continue;
            }
            let fits = |b: &Resource| b.buffer.is_some_and(|b| b.size >= p.offset + p.size) && b.serial != serial;
            let (key, old, make): (_, _, &dyn Fn() -> Option<(Place, Place)>) = match r.slot {
                CORNERS if r.particles => ((serial, Kind::Particles), 0, &|| Some((p, p))),
                CORNERS => ((serial, Kind::Corners), 0, &|| {
                    let s = self.skins.get(&serial).filter(|s| s.seen == frame && s.has + 1 == frame)?;
                    // SAFETY: buried before it goes.
                    let c: &'static Resource = unsafe { &*Arc::as_ptr(s.copy.as_ref()?) };
                    fits(c).then_some((Place { resource: c, ..p }, p))
                }),
                OLD_CORNERS => ((serial, Kind::World), 1, &|| {
                    let w = self.skins.get(worlds.get(&serial)?).filter(|s| s.seen == frame)?.world?;
                    fits(w).then_some((p, Place { resource: w, ..p }))
                }),
                ROWS => ((serial, Kind::Rows), 0, &|| rows.get(&serial).copied()),
                OLD_ROWS => ((before_of.get(&serial).copied().unwrap_or(0), Kind::Rows), 1, &|| rows.get(before_of.get(&serial)?).copied()),
                _ => continue,
            };
            let n = *known.entry(key).or_insert_with(|| match make() {
                Some((before, now)) => {
                    self.moved.push(Moved { kind: key.1, before, now, wants: [false; 2], stands: [None; 2] });
                    self.moved.len() as u32 - 1
                }
                // (It stands still, or nobody knows where it was.)
                None => u32::MAX,
            });
            if n != u32::MAX {
                self.moved[n as usize].wants[old as usize] = true;
                let to = if shade { &mut self.shade.patches } else { &mut self.patches };
                to.push(Patch { draw: r.draw, word: r.word, old, format: r.format, moved: n });
            }
        }
        (self.reads, self.shade.reads) = (reads, shaded);
        self.reads.clear();
        self.shade.reads.clear();
    }
}

/// The scene begins with the next draw: from here on the frame is only written down.
pub fn scene_begins(l: &mut Layer) {
    l.between.writing = true;
    let held = l.rec.take_clears(|_| true);
    // (What was written down so far are the shadow maps.)
    let with = std::mem::take(&mut l.between.shade.log);
    l.between.shade.log = l.rec.take_log(with);
    l.rec.log().clear();
    l.rec.log().calls.extend(held);
    l.rec.keep(Some(Keep::Only));
}

/// The draw at hand goes into shadow map `to`: it is written down with what clears that.
pub fn shadow_begins(l: &mut Layer, to: &'static Resource) {
    let held = l.rec.take_clears(|t| t.resource.is_depth());
    l.rec.log().calls.extend(held);
    if !l.between.shade.maps.iter().any(|m| std::ptr::eq(*m, to)) {
        l.between.shade.maps.push(to);
    }
    l.rec.keep(Some(Keep::Only));
}

/// Something needs the shadow maps before the scene begins, or no scene does: they are drawn now, whole, and stand for the frame.
pub fn shadows_now(l: &mut Layer) {
    if l.between.shade.maps.is_empty() {
        return;
    }
    let keep = l.rec.keeping();
    l.rec.keep(None);
    let mut log = if l.between.writing {
        std::mem::take(&mut l.between.shade.log)
    } else {
        let with = std::mem::take(&mut l.between.shade.log);
        l.rec.take_log(with)
    };
    let mut lists = std::mem::take(&mut l.between.lists);
    for c in &log.calls {
        l.rec.again(&log, c, &mut lists, &mut |_, _| true);
    }
    rays::maps(l, &log, &mut |_, _| {});
    log.clear();
    (l.between.lists, l.between.shade.log) = (lists, log);
    l.between.shade.maps.clear();
    l.between.shade.reads.clear();
    l.rec.keep(keep);
}

/// Finds out which draws of the shadow maps move.
fn shadows_mark(l: &mut Layer, far: f64) {
    let b = &mut l.between;
    let mut shade = std::mem::take(&mut b.shade);
    shade.moving.clear();
    shade.blocks.clear();
    // Which draws move: those that read something that moved, those of things that are elsewhere now.
    #[derive(Clone, Copy, PartialEq)]
    enum Thing {
        Unknown,
        Stands,
        Moves,
    }
    let mut things = vec![Thing::Unknown; b.blocks.len() + 1];
    // (A map that is cleared again within the frame serves several lights: it can't be kept.)
    let mut cleared: Vec<*const gpu::View> = Vec::new();
    let mut twice = false;
    let mut patches = shade.patches.iter().peekable();
    for c in &shade.log.calls {
        match c {
            Call::Clear { target, .. } => {
                let v = target.view as *const gpu::View;
                twice |= cleared.contains(&v);
                cleared.push(v);
            }
            Call::Draw(d) => {
                let mut moves = false;
                while patches.next_if(|p| p.draw <= *d).is_some() {
                    moves = true;
                }
                for n in shade.log.told(&shade.log.draws[*d as usize]).iter().map(|c| b.block(*c)).filter(|n| *n != 0) {
                    let t = &mut things[n];
                    if *t == Thing::Unknown {
                        let k = &b.blocks[n - 1];
                        let x = &b.numbers[k.from..k.from + k.size];
                        let moved = k.knows == Knows::Primitive && k.size >= 0x120 / 4 && x[0x50 / 4..0x90 / 4] != x[0xe0 / 4..0x120 / 4] && went(&m4(x, 0xe0), &m4(x, 0x50)) <= far;
                        if moved {
                            shade.blocks.push(n as u32 - 1);
                        }
                        *t = if moved { Thing::Moves } else { Thing::Stands };
                    }
                    moves |= *t == Thing::Moves;
                }
                if moves {
                    shade.moving.push(*d);
                }
            }
            _ => {}
        }
    }
    if twice {
        shade.moving.clear();
        shade.blocks.clear();
    }
    l.between.shade = shade;
}

/// The shadow maps with what stands, kept for all pictures of the frame; what moves is drawn for each (`shadows`). A map with something in it that moves is drawn beside itself, in one of ours.
fn shadows_stand(l: &mut Layer) {
    let (mut shade, frame) = (std::mem::take(&mut l.between.shade), l.frame);
    let mut moving = vec![false; shade.log.draws.len()];
    shade.moving.iter().for_each(|d| moving[*d as usize] = true);
    shade.stencil = shade.log.draws.iter().any(|d| d.stencil());
    shade.maps.retain(|m| shade.moving.iter().any(|d| shade.log.targets(&shade.log.draws[*d as usize]).depth.is_some_and(|t| std::ptr::eq(t.resource, *m))));
    let mut wrong = None;
    let mut aside: Vec<(&'static Resource, &'static Resource)> = Vec::new();
    for m in &shade.maps {
        let Some(d) = m.texture else { continue };
        let own = l.between.stands.get(&m.serial).filter(|s| s.0.texture == Some(d)).map(|s| s.0.clone());
        let own = match own.map_or_else(|| device().texture(d, None), Ok) {
            Ok(o) => o,
            Err(e) => {
                wrong = Some(e);
                continue;
            }
        };
        // SAFETY: buried before it goes.
        aside.push((*m, unsafe { &*Arc::as_ptr(&own) }));
        device().bury(l.between.stands.insert(m.serial, (own, frame)));
    }
    // (The same view of ours.)
    let mut seen: Vec<(*const gpu::View, Option<Target>)> = Vec::new();
    let mut ours = |t: &Target| -> Option<Target> {
        let v = t.view as *const gpu::View;
        if let Some(s) = seen.iter().find(|s| s.0 == v) {
            return s.1;
        }
        let own = aside.iter().find(|a| std::ptr::eq(a.0, t.resource)).and_then(|a| {
            let d = &t.view.desc;
            let key = ViewKey { kind: d.kind, format: d.format, mip: d.mip as u16, mips: d.mips as u16, layer: d.layer as u16, layers: d.layers as u16, usage: d.usage as u8, swizzle: d.swizzle };
            let view = a.1.view(device().gpu, &key).ok()?;
            // SAFETY: the image keeps its views, and is kept itself.
            Some(Target { resource: a.1, view: unsafe { &*Arc::as_ptr(&view) }, ..*t })
        });
        seen.push((v, own));
        own
    };
    let mut lists = std::mem::take(&mut l.between.lists);
    for c in &shade.log.calls {
        match c {
            Call::Draw(d) if moving[*d as usize] => {}
            Call::Draw(d) => {
                let other = shade.log.targets(&shade.log.draws[*d as usize]).depth.as_ref().and_then(&mut ours);
                l.rec.again(&shade.log, c, &mut lists, &mut |_, a| {
                    if let Some(t) = other {
                        *a.targets = Some((Targets { depth: Some(t), ..Default::default() }, t.view as *const gpu::View as u64));
                    }
                    true
                });
            }
            Call::Clear { target, color, depth, stencil } => l.rec.clear(ours(target).unwrap_or(*target), *color, *depth, *stencil),
            _ => l.rec.again(&shade.log, c, &mut lists, &mut |_, _| true),
        }
    }
    l.between.lists = lists;
    if let Some(e) = wrong {
        l.say(format!("no shadow map for what stands: {e}"));
    }
    l.between.shade = shade;
}

/// The program for that, by the images' format.
fn depth_program(format: Format) -> Result<&'static Pipeline, String> {
    static P: Mutex<Vec<(Format, &'static Pipeline)>> = Mutex::new(Vec::new());
    let g = device().gpu;
    let mut l = P.lock();
    if let Some(p) = l.iter().find(|p| p.0 == format) {
        return Ok(p.1);
    }
    let module = |b: &[u8]| g.module(&b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect::<Vec<u32>>());
    let (vertex, pixel) = (module(between::WHOLE)?, module(between::DEPTH)?);
    let p: &'static Pipeline = Box::leak(Box::new(g.graphics(&PipelineDesc { vertex: Some(&vertex), pixel: Some(&pixel), depth: format, samples: 1, ..Default::default() })?));
    l.push((format, p));
    Ok(p)
}
/// Everything of the port's own that pictures between need, made ahead (`prepare`).
pub fn ready_programs() -> Result<(), String> {
    programs()?;
    depth_program(Format::D32F).map(drop)
}
/// The depth of one image into another of the same size and kind, whole. (A copy takes the card four times as long, and drawing on top of it takes longer too.)
fn put_depth(l: &mut Layer, to: &'static Resource, from: &'static Resource) -> Result<(), String> {
    let d = to.texture.ok_or("a shadow map that is a buffer")?;
    let g = device().gpu;
    let format = d.format.depth();
    let p = depth_program(format)?;
    let [width, height, _] = d.size(0);
    let mut layers: Vec<(&'static gpu::View, u32)> = Vec::new();
    for layer in 0..d.layers as u16 {
        let key = |usage: u32, format| ViewKey { kind: gpu::ViewKind::D2, format, mip: 0, mips: 1, layer, layers: 1, usage: usage as u8, swizzle: gpu::IDENTITY };
        let (into, of) = (to.view(g, &key(gpu::usage::DEPTH, format))?, from.view(g, &key(gpu::usage::SAMPLED, format))?);
        // SAFETY: images keep their views, and are kept themselves.
        layers.push((unsafe { &*Arc::as_ptr(&into) }, of.sampled));
    }
    l.rec.other(&[(from, from.read_access()), (to, Access::Depth)], move |c| {
        for &(into, of) in &layers {
            c.begin(&Pass { colors: [None; 8], depth: Some((into, Load::Discard, Load::Discard, Access::Depth)), width, height, layers: 1, resumes: false, suspends: false });
            c.pipeline(p);
            c.plain_state();
            let s = gpu::RasterState { depth_test: true, depth_write: true, depth_compare: gpu::Compare::Always, ..super::things::plain() };
            c.raster(&s, None);
            c.topology(gpu::Topology::Triangles);
            c.viewports(&[gpu::Viewport { x: 0.0, y: 0.0, width: width as f32, height: height as f32, min: 0.0, max: 1.0 }], &[gpu::Rect { x: 0, y: 0, width, height }]);
            c.words(false, gpu::VERTEX_WORDS, &[of]);
            c.draw(3, 1, 0, 0);
            c.end();
        }
    });
    Ok(())
}

/// What moves, into the shadow maps, on top of what stands there. `anew`: the places of these things, as the light sees them.
fn shadows(l: &mut Layer, anew: &Anew, told: &'static Resource) {
    let shade = std::mem::take(&mut l.between.shade);
    for map in &shade.maps {
        let (Some(d), Some(own)) = (map.texture, l.between.stands.get(&map.serial)) else { continue };
        // SAFETY: buried before it goes.
        let from: &'static Resource = unsafe { &*Arc::as_ptr(&own.0) };
        if shade.stencil || d.mips != 1 || put_depth(l, map, from).is_err() {
            let g = Region { mip: 0, layer: 0, layers: d.layers, offset: [0; 3], size: d.size(0) };
            l.rec.copy_image(map, g, from, g);
        }
    }
    let (moved, mut lists) = (std::mem::take(&mut l.between.moved), std::mem::take(&mut l.between.lists));
    let mut said = None;
    let mut next = shade.patches.iter().peekable();
    for d in &shade.moving {
        l.rec.again(&shade.log, &Call::Draw(*d), &mut lists, &mut |_, mut a: Again| {
            anew.put(&mut a, false, told);
            while let Some(p) = next.next_if(|p| p.draw <= *d) {
                if p.draw == *d {
                    said = moved[p.moved as usize].name(p, &mut a).err().or(said.take());
                }
            }
            true
        });
    }
    (l.between.moved, l.between.lists, l.between.shade) = (moved, lists, shade);
    if let Some(e) = said {
        l.say(format!("something that moved stays as it is in the shadows: {e}"));
    }
}

impl Moved {
    /// Has a draw read what stands for it in the picture at hand.
    fn name(&self, p: &Patch, a: &mut Again) -> Result<(), String> {
        let engine = if p.old == 0 { self.now } else { self.before };
        let Some(s) = self.stands[p.old as usize] else { return Ok(()) };
        let n = if p.format == 0 { s.words()? } else { s.resource.texels(device().gpu, js::format(p.format), s.offset as u64, s.size as u64)?.read };
        let w = &mut a.words[p.word as usize / 2];
        *w = if p.word % 2 == 0 { *w & 0xFFFF_0000 | n } else { *w & 0xFFFF | n << 16 };
        a.uses.iter_mut().filter(|u| std::ptr::eq(u.resource, engine.resource)).for_each(|u| u.resource = s.resource);
        // (One nobody wrote after it was made isn't among the uses.)
        if !a.uses.iter().any(|u| std::ptr::eq(u.resource, s.resource)) {
            a.uses.push(Uses { resource: s.resource, mip: 0, mips: 1, writes: false, apart: false });
        }
        Ok(())
    }
}

// --- What the camera sees -------------------------------------------------------------------------------------------------------------

own! {
    see(also): 0xe0d720, fn(u64, u64, i32, u64, u32), see;
}

/// The engine picks what a view sees: `kind` 0 a camera, others light. The scene's view is the first of the frame (`task` holds them one after another); its six planes, that face
/// outward, lie at +0xd0, near, far, left, right, above, below, from the world to its screen at +0x10.
extern "sysv64" fn see(task: u64, view: u64, kind: i32, a: u64, b: u32) {
    let between = NOW.load(Relaxed) > 0;
    if kind == 0 && view == task + 800 && (between || turn::turning()) {
        // SAFETY: the engine's view, which this thread is about to use.
        unsafe { wr(view + 0xd0, open(rd(view + 0xd0), &wide(&rd(view + 0x10)), between)) };
    }
    own::see()(task, view, kind, a, b)
}

type Planes = [[f32; 4]; 6];

/// Planes that hold what is seen now and (`both`, for pictures between) what was seen by the camera of the frame before: of each two the wider one, set back so that both cameras stand within.
fn open(planes: Planes, whole: &M4, both: bool) -> Planes {
    /// The planes of the last frame, where its camera stood, where it looked.
    static LAST: Mutex<Option<(Planes, [f64; 3], [f64; 3])>> = Mutex::new(None);
    let Some(back) = inverse(whole) else { return planes };
    let at: [f64; 3] = std::array::from_fn(|c| back[2][c] / back[2][3]);
    let l = (0..3).map(|r| whole[r][3].powi(2)).sum::<f64>().sqrt();
    let ahead: [f64; 3] = std::array::from_fn(|r| whole[r][3] / l);
    let dot = |a: &[f64; 3], b: &[f64; 3]| (0..3).map(|i| a[i] * b[i]).sum::<f64>();
    let Some((old, stood, looked)) = LAST.lock().replace((planes, at, ahead)) else { return planes };
    let way = (0..3).map(|i| (at[i] - stood[i]).powi(2)).sum::<f64>().sqrt();
    // (Another camera, or none.)
    if turn::goes_on(&stood, &at) != Some(true) && (!(way < 2.0) || !(dot(&ahead, &looked) > 0.8)) {
        return planes;
    }
    // (Pictures are turned to where the mouse is by then: left, right, up, down.)
    let wider = turn::margins(&at);
    if !both && wider == [0.0; 4] {
        return planes;
    }
    let (old, stood, way) = if both { (old, stood, way) } else { (planes, at, 0.0) };
    let aside = 0.05 + turn::aside(&at);
    std::array::from_fn(|i| {
        let normal = |p: &[f32; 4]| -> [f64; 3] { std::array::from_fn(|c| p[c] as f64) };
        let (n, o) = (normal(&planes[i]), normal(&old[i]));
        if i < 2 {
            // (Near and far: the frame's own, a little back.)
            return [planes[i][0], planes[i][1], planes[i][2], planes[i][3].min(old[i][3]) - way as f32];
        }
        let n = if dot(&o, &ahead) < dot(&n, &ahead) { o } else { n };
        // Three tenths of a degree more, and what the mouse may ask for: turned away from where it looks.
        let across: [f64; 3] = std::array::from_fn(|c| ahead[c] - dot(&n, &ahead) * n[c]);
        let l = dot(&across, &across).sqrt().max(1e-9);
        let (s, c) = (0.0052 + wider[i - 2]).sin_cos();
        let n: [f64; 3] = std::array::from_fn(|k| n[k] * c - across[k] / l * s);
        [n[0] as f32, n[1] as f32, n[2] as f32, ((-dot(&n, &at)).min(-dot(&n, &stood)) - aside) as f32]
    })
}

// --- Telling anew ------------------------------------------------------------------------------------------------------------------

fn m4(b: &[f32], byte: usize) -> M4 {
    std::array::from_fn(|r| std::array::from_fn(|c| b[byte / 4 + 4 * r + c] as f64))
}
fn put(b: &mut [f32], byte: usize, m: &M4) {
    for r in 0..4 {
        for c in 0..4 {
            b[byte / 4 + 4 * r + c] = m[r][c] as f32;
        }
    }
}
fn close(a: &M4, b: &M4) -> bool {
    a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| (x - y).abs() <= 2e-3 * (1.0 + x.abs().max(y.abs())))
}

/// The cameras of a picture's moment.
struct Moment {
    /// Where between the last frame and this one: the picture, the one before it.
    part: f64,
    old: f64,
    /// How many times the way from the picture before is what goes on in a frame: as many as the frame has pictures, where they come evenly.
    pictures: f32,
    is_eye: Camera,
    /// The engine's camera of this frame, the moment's, that of the picture before: from the world to the view, from there to the picture, both in one, and back.
    now: Eye,
    is: Eye,
    was: Eye,
    /// From the moment's picture to this frame's, by the world.
    under: M4,
    over: M4,
    /// How directions that go with the camera turned from this frame to the moment, and to the picture before.
    turn: M4,
    old_turn: M4,
}

struct Eye {
    to_view: M4,
    to_picture: M4,
    whole: M4,
    back: M4,
    from_view: M4,
}
impl Eye {
    fn of(c: &Camera) -> Option<Eye> {
        let whole = c.whole();
        Some(Eye { to_view: c.to_view, to_picture: c.to_picture, whole, back: inverse(&whole)?, from_view: inverse(&c.to_view)? })
    }
}

impl Moment {
    /// Where picture `i` of `n` is between the two frames, and where the one before it.
    fn parts(i: u32, n: u32) -> (f64, f64) {
        if ZERO.load(Relaxed) { ((i - 1) as f64, 0.0) } else { (i as f64 / n as f64, (i - 1) as f64 / n as f64) }
    }
    /// `eyes`: the picture's camera and that of the one before, if they are others than those on the way from one frame's to the other's. `shift`: by how much the whole picture is
    /// shifted, in its own units (from -1 to 1), for an upscaler. The camera before is shifted alike: what stands has no motion.
    fn new(before: &Camera, now: &Camera, i: u32, n: u32, eyes: Option<(Camera, Camera)>, shift: (f64, f64)) -> Option<Moment> {
        let (part, old) = Moment::parts(i, n);
        let (is_eye, was_eye) = match eyes {
            Some(e) => e,
            None => (Camera::between(before, now, part)?, Camera::between(before, now, old)?),
        };
        let is_eye = is_eye.shifted(shift);
        let (is, was, end) = (Eye::of(&is_eye)?, Eye::of(&was_eye.shifted(shift))?, Eye::of(now)?);
        Some(Moment {
            part,
            old,
            pictures: n as f32,
            is_eye,
            under: mul(&is.back, &end.whole),
            over: mul(&end.back, &is.whole),
            turn: mul(&end.to_view, &is.from_view),
            old_turn: mul(&end.to_view, &was.from_view),
            now: end,
            is,
            was,
        })
    }
}

/// How far something may go in a frame of so many seconds: what went farther was put somewhere else.
fn far(seconds: f64) -> f64 {
    (100.0 * seconds).max(1.0)
}

/// A direction (or its opposite) turned.
fn turned(b: &mut [f32], from: usize, to: usize, m: &M4) {
    let v: [f64; 3] = std::array::from_fn(|c| b[from / 4 + c] as f64);
    for c in 0..3 {
        b[to / 4 + c] = (0..3).map(|k| v[k] * m[k][c]).sum::<f64>() as f32;
    }
}
fn place(b: &mut [f32], byte: usize, m: &M4) {
    for c in 0..3 {
        b[byte / 4 + c] = m[3][c] as f32;
    }
}

/// A block's numbers for a moment. `before`: the eye before the moment. False: they are right as they are. (Things' places are the card's: here they are only for `check`.)
fn retell(k: Knows, b: &mut [f32], m: &Moment, before: &Eye) -> bool {
    match k {
        Knows::Node => {
            // (Other cameras than the scene's: maps of light, the interface.)
            if !close(&m4(b, 0x50), &m.now.to_view) {
                return false;
            }
            put(b, 0x10, &m.is.whole);
            put(b, 0x50, &m.is.to_view);
            put(b, 0x90, &m.is.to_picture);
            if let Some(i) = inverse(&m.is.to_picture) {
                put(b, 0xd0, &i);
            }
            put(b, 0x110, &m.is.back);
            place(b, 0x150, &m.is.from_view);
            turned(b, 0x160, 0x220, &m.old_turn);
            turned(b, 0x160, 0x160, &m.turn);
            put(b, 0x1b0, &before.whole);
            place(b, 0x210, &before.from_view);
            put(b, 0x230, &mul(&m.is.back, &before.whole));
            put(b, 0x270, &before.back);
        }
        Knows::Primitive => {
            let (now, was) = (m4(b, 0x50), m4(b, 0xe0));
            if !close(&m4(b, 0x10), &mul(&now, &m.now.whole)) {
                return false;
            }
            let (at, old) = (between(&was, &now, m.part), between(&was, &now, m.old));
            put(b, 0x50, &at);
            put(b, 0xe0, &old);
            put(b, 0x10, &mul(&at, &m.is.whole));
            put(b, 0x90, &mul(&at, &m.is.to_view));
        }
        // (How much of the way between two pictures the shutter is open. The camera of the last frame stays: the reflections go on from that frame's picture.)
        Knows::Picture => b[0x1c0 / 4] *= m.pictures,
        Knows::Particle => {
            for at in [0x60, 0x70, 0x80] {
                turned(b, at, at, &m.turn);
            }
            if close(&m4(b, 0x1b0), &m.now.from_view) {
                put(b, 0x1b0, &m.is.from_view);
            }
            // (How long the camera's own part of their streaks is.)
            b[0xc4 / 4] *= m.pictures;
        }
        Knows::SmallParticle => {
            for at in [0x30, 0x40] {
                turned(b, at, at, &m.turn);
            }
        }
        Knows::Cascades => {
            for i in 0..4 {
                let n = mul(&m.under, &m4(b, 0x100 + 0x40 * i));
                put(b, 0x100 + 0x40 * i, &n);
            }
        }
        Knows::Occlusion => {
            put(b, 0x40, &m.is.to_view);
            put(b, 0x100, &m.is.back);
        }
        Knows::Tiles => put(b, 0, &m.is.to_view),
        // (From the picture to the light's.)
        Knows::Shadow => {
            let n = mul(&m.under, &m4(b, 0));
            put(b, 0, &n);
        }
        Knows::Decal => {
            let (to, from) = (mul(&m4(b, 0x80), &m.over), mul(&m.under, &m4(b, 0x40)));
            put(b, 0x80, &to);
            put(b, 0x40, &from);
        }
    }
    true
}

/// The numbers a block has where they can be checked: what is told anew for the engine's own moment has to be what the engine told.
fn check(l: &mut Layer, before: &Camera, now: &Camera) {
    let Some(m) = Moment::new(before, now, 1, 1, None, (0.0, 0.0)) else { return };
    let mut worst: std::collections::BTreeMap<(String, usize), (f64, f32, f32, u32)> = Default::default();
    let mut b = [0f32; 1104];
    for k in &l.between.blocks {
        let n = k.size.min(b.len());
        let from = &l.between.numbers[k.from..k.from + n];
        b[..n].copy_from_slice(from);
        if !retell(k.knows, &mut b[..n], &m, &m.was) {
            continue;
        }
        for (i, (x, y)) in from.iter().zip(&b[..n]).enumerate() {
            // (By rows: one small number among large ones may be off by as much as those are rounded.)
            let row = &from[i / 4 * 4..(i / 4 * 4 + 4).min(n)];
            let size = row.iter().fold(1e-3f32, |a, x| a.max(x.abs())) as f64;
            let off = (*x as f64 - *y as f64).abs() / size;
            let e = worst.entry((format!("{:?}", k.knows), i / 4 * 16)).or_default();
            if !(off <= e.0) {
                (e.0, e.1, e.2) = (off, *x, *y);
            }
            e.3 += 1;
        }
    }
    for ((k, row), (off, x, y, _)) in worst.iter().filter(|w| !(w.1.0 <= 1e-3)) {
        crate::info!("between: {k} at {row:#x}: {x} told as {y}, off by {off:.4}");
    }
    crate::info!("between: {} blocks checked, {} rows off", l.between.blocks.len(), worst.values().filter(|w| !(w.0 <= 1e-3)).count());
}

/// A thing's place as the engine tells it.
type Row = [u32; 16];
/// Things that stand: a sum of what is drawn (the program, its corners' number in the table, the part of its indices), one of that and the place, the place; and all of the second kind.
#[derive(Default)]
struct Places {
    list: Vec<(u64, u64, Row)>,
    all: HashSet<u64, Plain>,
}

/// Whether the scene's camera (`whole`: from the world to its picture) sees the thing a block of constants tells of.
fn by_scene(k: &mut Block, numbers: &[f32], whole: &M4) -> bool {
    *k.by_scene.get_or_insert_with(|| {
        let x = &numbers[k.from..k.from + k.size];
        close(&m4(x, 0x10), &mul(&m4(x, 0x50), whole))
    })
}

/// Finds out where things were that moved though the engine tells them as standing: it doesn't keep the last place of all (stones that break off and fall). A thing that
/// stands is where one of the same mesh was in the last frame, bit for bit; one that isn't came from the nearest place that nothing has any more.
fn strays(l: &mut Layer, log: &Log, now: &Camera, far: f64) {
    let whole = now.whole();
    let b = &mut l.between;
    b.strays.clear();
    let mut here = std::mem::take(&mut b.room);
    here.list.clear();
    here.all.clear();
    let goes_on = b.placed + 1 == l.frame;
    // Those that aren't where one was: their number in the list, their block.
    let mut new: Vec<(u32, u32)> = Vec::new();
    for d in &log.draws {
        let thing = |n: &usize| *n != 0 && { let k = &b.blocks[*n - 1]; k.knows == Knows::Primitive && k.size >= 0x120 / 4 };
        let Some(n) = log.told(d).iter().map(|c| b.block(*c)).find(thing) else { continue };
        let k = &mut b.blocks[n - 1];
        let x = &b.numbers[k.from..k.from + k.size];
        if x[0x50 / 4..0x90 / 4] != x[0xe0 / 4..0x120 / 4] || !by_scene(k, &b.numbers, &whole) {
            continue;
        }
        let row: Row = std::array::from_fn(|n| x[0x50 / 4 + n].to_bits());
        let of = d.part();
        let mesh = mix(mix(d.vertex.serial as u64, d.words[0] as u64), (of.0 as u64) << 32 | of.1 as u64);
        let both = row.chunks_exact(2).fold(mesh, |h, r| mix(h, (r[0] as u64) << 32 | r[1] as u64));
        if !here.all.insert(both) {
            continue;
        }
        if goes_on && !b.places.all.contains(&both) {
            new.push((here.list.len() as u32, n as u32 - 1));
        }
        here.list.push((mesh, both, row));
    }
    let wide = |r: &Row| -> M4 { std::array::from_fn(|i| std::array::from_fn(|c| f32::from_bits(r[4 * i + c]) as f64)) };
    // (Mostly all of them stand.)
    if !new.is_empty() {
        let old = &b.places.list;
        let mut order: Vec<u32> = (0..old.len() as u32).collect();
        order.sort_unstable_by_key(|i| old[*i as usize].0);
        new.sort_by_key(|n| here.list[n.0 as usize].0);
        for same in new.chunk_by(|x, y| here.list[x.0 as usize].0 == here.list[y.0 as usize].0) {
            let mesh = here.list[same[0].0 as usize].0;
            let from = order.partition_point(|i| old[*i as usize].0 < mesh);
            let mut gone: Vec<M4> = order[from..].iter().map(|i| &old[*i as usize]).take_while(|o| o.0 == mesh).filter(|o| !here.all.contains(&o.1)).map(|o| wide(&o.2)).collect();
            for &(n, i) in same {
                let at = wide(&here.list[n as usize].2);
                let Some((g, d)) = gone.iter().map(|g| went(g, &at)).enumerate().min_by(|a, b| a.1.total_cmp(&b.1)) else { break };
                if d <= far {
                    b.blocks[i as usize].stray = Some(b.strays.len() as u32);
                    b.strays.push(gone.swap_remove(g));
                }
            }
        }
    }
    b.room = std::mem::replace(&mut b.places, here);
    b.placed = l.frame;
    COUNTS[6].fetch_add(b.strays.len() as u64, Relaxed);
}

/// Names what of the scene is drawn with nothing told anew but the camera's own numbers, or not even those.
fn untold(l: &mut Layer, log: &Log, before: &Camera, now: &Camera) {
    let Some(m) = Moment::new(before, now, 1, 2, None, (0.0, 0.0)) else { return };
    let b = &l.between;
    let mut b1 = [0f32; 1104];
    let mut kinds: HashMap<(usize, u32), (Knows, bool, bool)> = HashMap::new();
    for k in &b.blocks {
        let n = k.size.min(b1.len());
        b1[..n].copy_from_slice(&b.numbers[k.from..k.from + n]);
        let moves = k.knows == Knows::Primitive && m4(&b1, 0x50) != m4(&b1, 0xe0);
        kinds.insert(k.at.key(), (k.knows, retell(k.knows, &mut b1[..n], &m, &m.was), moves));
    }
    let moved: std::collections::HashSet<u32> = b.patches.iter().map(|p| p.draw).collect();
    let mut found: std::collections::BTreeMap<String, u32> = Default::default();
    for (i, d) in log.draws.iter().enumerate() {
        let k: Vec<_> = log.constants(d).iter().filter_map(|c| kinds.get(&c.key())).collect();
        let place = k.iter().find(|k| k.0 == Knows::Primitive);
        let what = match place {
            Some(p) if !p.1 => "with a place by another camera",
            Some(p) if p.2 => "that moves",
            _ if moved.contains(&(i as u32)) => "with what moved",
            Some(_) => "that stands",
            None if k.iter().any(|k| k.1) => "with the camera alone",
            None => "without a camera",
        };
        *found.entry(format!("{what}: {} {}", d.vertex.name, d.pixel.map_or("-", |p| &p.name))).or_default() += 1;
    }
    let mut n: std::collections::BTreeMap<&str, u32> = Default::default();
    for (k, c) in &found {
        *n.entry(k.split(':').next().unwrap_or("")).or_default() += c;
        crate::info!("between: {c} x {k}");
    }
    crate::info!("between: draws {n:?}");
}

/// The camera of a scene as its constants have it.
fn camera(v: &View) -> Camera {
    Camera { to_view: wide(&v.to_camera), to_picture: wide(&v.to_picture) }
}

// --- The pictures --------------------------------------------------------------------------------------------------------------------

/// The card's programs: for the places of things, for corners, rows and particles.
fn programs() -> Result<&'static [Pipeline; 2], String> {
    static P: OnceLock<Result<[Pipeline; 2], String>> = OnceLock::new();
    P.get_or_init(|| {
        let g = device().gpu;
        let make = |b: &[u8]| -> Result<Pipeline, String> {
            let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            g.compute(&g.module(&w)?, 0)
        };
        Ok([make(between::PLACES)?, make(between::MOVED)?])
    })
    .as_ref()
    .map_err(|e| e.clone())
}

/// One of ours, of so many bytes at least.
fn room(of: &mut Option<Arc<Resource>>, size: u32) -> Result<&'static Resource, String> {
    if of.as_ref().is_none_or(|b| b.buffer.is_none_or(|b| b.size < size)) {
        let d = BufferDesc { size: (size + size / 4).next_multiple_of(65536), bind: bind::UNORDERED | bind::SHADER, stride: 4, cpu: Cpu::Nothing };
        device().bury(of.replace(device().buffer(d, None, None)?));
    }
    // SAFETY: buried before it goes.
    Ok(unsafe { &*Arc::as_ptr(of.as_ref().expect("just made")) })
}

/// Where programs find what stands for the engine's constants, by the numbers of their copies (`State::copied`): for the picture, and for steps that go on from the last frame, where that is something else.
#[derive(Default)]
struct Anew(Vec<(Bound, Bound)>);
impl Anew {
    fn with(copies: usize) -> Anew {
        Anew(vec![(Bound::NONE, Bound::NONE); copies])
    }
    /// Has a call read what stands for its constants.
    fn put(&self, a: &mut Again, goes_on: bool, told: &'static Resource) {
        let mut any = false;
        for (k, &n) in a.constants.iter_mut().zip(a.told).filter(|x| *x.1 != 0) {
            let Some(&(is, old)) = self.0.get(n as usize) else { continue };
            let to = if goes_on && old != Bound::NONE { old } else { is };
            if to != Bound::NONE {
                *k = to.sized(k.size.min(to.size));
                any = true;
            }
        }
        if any {
            a.uses.push(Uses { resource: told, mip: 0, mips: 1, writes: false, apart: false });
        }
    }
}

/// A block the processor tells for each picture: what it knows, whether the camera before is the last frame's, its numbers, where it goes (bytes).
struct Teller {
    knows: Knows,
    goes_on: bool,
    from: usize,
    size: usize,
    at: u32,
}

/// A frame that was written down: its pictures, to be recorded once for all.
pub struct Pictures {
    log: Log,
    before: Camera,
    now: Camera,
    /// How many, the engine's own included.
    pub n: u32,
    /// How far something may go in a frame.
    far: f64,
    scene: Anew,
    light: Anew,
    blocks: Vec<Teller>,
    /// Bytes of these, and how many things there are.
    bytes: u32,
    things: u32,
    moment: &'static Resource,
    table: &'static Resource,
    told: &'static Resource,
    moves: Moves,
}

/// What is told of a frame's pictures one after another (`Pictures::record`), on the way to the card.
pub struct Many {
    before: Camera,
    now: Camera,
    pub n: u32,
    far: f64,
    blocks: Vec<Teller>,
    numbers: Vec<f32>,
    bytes: u32,
    /// Memory for each picture's numbers, one behind the other.
    piece: Piece,
    each: u32,
    moment: &'static Resource,
    told: &'static Resource,
    /// By how much each is shifted for an upscaler, in texels of the scene; none: there is no upscaler.
    shifts: Vec<(f32, f32)>,
    /// The game's camera at both frames, while it takes the mouse: each picture is turned to where that is by then.
    turns: Option<(turn::Update, turn::Update)>,
    /// The camera the last frame's last picture had: what that left is found by it.
    history: Mutex<Option<Camera>>,
}
/// The camera of the last picture that went to the card, what it would have been without a late turn, and when the picture is shown.
static SHOWN: Mutex<Option<(Camera, Camera, Instant)>> = Mutex::new(None);
// SAFETY: the memory is the recording's, which is run by whoever has this.
unsafe impl Send for Many {}

/// Bytes of the moment's own numbers.
const MOMENT: u32 = 256;

/// The engine is done with its frame. `None`: it is recorded whole (nothing was written down, or nothing lies between the last frame and this one).
pub fn frame_ends(l: &mut Layer) -> Option<Pictures> {
    let now = Instant::now();
    let b = &mut l.between;
    let took = b.last.replace(now).map_or(0.0, |t| (now - t).as_secs_f64());
    b.each = if took <= 0.0 || took > 0.2 || b.each == 0.0 { took.clamp(0.0, 0.05) } else { b.each * 0.9 + took * 0.1 };
    if !b.writing {
        shadows_now(l);
        return None;
    }
    b.turning = false;
    let (far, n) = (far(b.each), b.n + 1);
    l.rec.keep(None);
    let spare = std::mem::take(&mut l.between.spare);
    let log = l.rec.take_log(spare);
    let two = upscaling::views(l).filter(|_| l.finishing.at_once).filter(|(now, before)| goes_on(before, now)).map(|(now, before)| (camera(&before), camera(&now)));
    let mut wrong = None;
    if let Some((before, now)) = two {
        let frame = l.frame;
        l.between.writing = false;
        l.between.resolve(frame);
        strays(l, &log, &now, far);
        if CHECK.swap(false, Relaxed) {
            check(l, &before, &now);
            untold(l, &log, &before, &now);
        }
        shadows_mark(l, far);
        match layout(l, &now, far) {
            Ok((scene, light, blocks, bytes, things, [moment, table, told], moves)) => {
                shadows_stand(l);
                COUNTS[0].fetch_add(1, Relaxed);
                return Some(Pictures { log, before, now, n, far, scene, light, blocks, bytes, things, moment, table, told, moves });
            }
            Err(e) => wrong = Some(e),
        }
    }
    if let Some(e) = wrong {
        l.say(format!("no pictures between: {e}"));
    }
    COUNTS[1].fetch_add(1, Relaxed);
    l.between.writing = true;
    shadows_now(l);
    l.between.writing = false;
    let mut lists = std::mem::take(&mut l.between.lists);
    for c in &log.calls {
        l.rec.again(&log, c, &mut lists, &mut |c, mut a| shifted(c, &log, &mut a));
    }
    l.between.lists = lists;
    copies(l, None);
    put_back(l, log);
    None
}

/// A frame of one picture: what its programs are told of the camera is told anew where it lies, right before the frame goes to the card, for a camera that looks where the mouse has it by then.
pub struct Late {
    before: Camera,
    now: Camera,
    turns: (turn::Update, turn::Update),
    /// What each block knows, its numbers, and where they lie for the card.
    blocks: Vec<(Knows, usize, usize, *mut f32)>,
    numbers: Vec<f32>,
}
// SAFETY: the memory is the recording's, which is run by whoever has this.
unsafe impl Send for Late {}

/// The engine is done with a frame of one picture. None: nothing of it is to be turned late.
pub fn late(l: &mut Layer) -> Option<Late> {
    if !std::mem::take(&mut l.between.turning) {
        return None;
    }
    let views = upscaling::views(l).filter(|_| l.finishing.at_once).filter(|(now, before)| goes_on(before, now));
    let turns = views.and_then(|(now, before)| before_and_now(&before.at.map(f64::from), &now.at.map(f64::from)));
    if turns.is_none() {
        turn::COUNTS[2].fetch_add(1, Relaxed);
    }
    let ((now, before), turns) = (views?, turns?);
    let b = &mut l.between;
    let blocks = b.blocks.iter().filter_map(|k| Some((k.knows, k.from, k.size, k.at.ptr()? as *mut f32))).collect();
    Some(Late { before: camera(&before), now: camera(&now), turns, blocks, numbers: std::mem::take(&mut b.numbers) })
}
/// The same camera, a frame later. (A quick hand turns the game's own by more than thirty degrees in a frame, and takes it two metres round: until 2026-12-26 that counted as a cut, and such a frame was
/// shown as it was, between others that were turned to where the mouse is.)
fn goes_on(before: &View, now: &View) -> bool {
    turn::goes_on(&before.at.map(f64::from), &now.at.map(f64::from)).unwrap_or_else(|| !now.cut(before, 0.0))
}
/// The game's camera at two frames' places.
fn before_and_now(before: &[f64; 3], now: &[f64; 3]) -> Option<(turn::Update, turn::Update)> {
    turn::at(before).zip(turn::at(now))
}

impl Late {
    /// It goes to the card now and is to be shown at `at`; `step`: how long the frame before it is there, as the blur of what moves has it.
    pub fn tell(self, at: Instant, step: Duration) {
        let (a, b) = &self.turns;
        let ([left, up], [aside, off]) = turn::late(a, b, 1.0, at, 0, Duration::ZERO);
        let is = self.now.turned(b.about, left, up, aside, off).unwrap_or(self.now);
        if turn::LOG.load(Relaxed) {
            crate::info!("turn: a frame's one picture is turned by {:.3} {:.3}, frames have {} and {}, the mouse at {}, {} blocks", left.to_degrees(), up.to_degrees(), a.say(), b.say(), turn::asked_so_far(), self.blocks.len());
        }
        let (was, since) = {
            let mut shown = SHOWN.lock();
            let last = shown.replace((is, self.now, at));
            match last {
                Some((is, plain, then)) if plain.to_view == self.before.to_view => (is, at.saturating_duration_since(then)),
                _ => (self.before, Duration::ZERO),
            }
        };
        if is.to_view == self.now.to_view && was.to_view == self.before.to_view {
            return;
        }
        let Some(mut m) = Moment::new(&self.before, &self.now, 1, 1, Some((is, was)), (0.0, 0.0)) else { return };
        // (As in `Many::tell`: what blurs with the camera goes by how fast that turns, not by how far it went.)
        if since > Duration::ZERO && step > Duration::ZERO {
            m.pictures = (step.as_secs_f32() / since.as_secs_f32().max(1e-4)).clamp(0.2, 2.0) * turn::blur(was.angle(&is), since, step, is.to_picture[0][0].abs());
        }
        let mut b = [0f32; 1104];
        for &(knows, from, size, to) in &self.blocks {
            let n = size.min(b.len());
            b[..n].copy_from_slice(&self.numbers[from..from + n]);
            if retell(knows, &mut b[..n], &m, &m.was) {
                // SAFETY: the block's place in the frame's memory, as many bytes as were copied there; the card hasn't begun with the frame.
                unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), to, n) };
            }
        }
    }
    /// The camera the picture has.
    pub fn view() -> Option<View> {
        SHOWN.lock().as_ref().and_then(|s| seen(&s.0))
    }
}
impl Drop for Late {
    fn drop(&mut self) {
        let mut g = SPARE.lock();
        if g.len() < 4 {
            g.push(std::mem::take(&mut self.numbers));
        }
    }
}

/// A frame that was written down is recorded as one picture after all: its draws shift for an upscaler as they would have.
fn shifted(c: &Call, log: &Log, a: &mut Again) -> bool {
    if let Call::Draw(d) = c {
        let d = &log.draws[*d as usize];
        if d.mark {
            if let Some((x, y)) = crate::sizes::scene_jitter(a.viewport.width, a.viewport.height, true) {
                (a.viewport.x, a.viewport.y) = (a.viewport.x + x, a.viewport.y + y);
            }
        }
    }
    true
}

/// What holds everything the frame named, for the last of its tapes.
pub fn hold(l: &mut Layer) -> Option<Memory> {
    l.between.hold.take()
}

fn put_back(l: &mut Layer, mut log: Log) {
    log.clear();
    l.between.spare = log;
}

type Laid = (Anew, Anew, Vec<Teller>, u32, u32, [&'static Resource; 3], Moves);

/// Where what stands for the frame's constants goes, and the table of its things, which is filled in the engine's part.
fn layout(l: &mut Layer, now: &Camera, far: f64) -> Result<Laid, String> {
    programs()?;
    let align = device().gpu.caps.uniform_align.max(16) as u32;
    let whole = now.whole();
    let (mut blocks, numbers) = (std::mem::take(&mut l.between.blocks), std::mem::take(&mut l.between.numbers));
    let r = (|| {
        let copies = &l.between.copies;
        let (mut scene, mut light) = (Anew::with(copies.len()), Anew::with(copies.len()));
        // (The copy each block is.)
        let mut copy_of = vec![0usize; blocks.len() + 1];
        copies.iter().enumerate().filter(|(_, b)| **b != 0).for_each(|(c, b)| copy_of[*b as usize] = c);
        // First what the processor tells.
        let goes_on = !l.between.history.is_empty();
        let (mut mine, mut at) = (Vec::new(), 0u32);
        // (The block's number, where its numbers go, how many bytes, where those for steps that go on.)
        let mut spots: Vec<(usize, u32, u32, Option<u32>)> = Vec::new();
        for (i, k) in blocks.iter().enumerate().filter(|(_, k)| k.used && k.knows != Knows::Primitive) {
            let size = k.size as u32 * 4;
            let mut also = None;
            for old in [false, true] {
                if old && !(goes_on && k.knows == Knows::Node) {
                    continue;
                }
                if old {
                    also = Some(at);
                } else {
                    spots.push((i + 1, at, size, None));
                }
                mine.push(Teller { knows: k.knows, goes_on: old, from: k.from, size: k.size, at });
                at += size.next_multiple_of(align);
            }
            spots.last_mut().expect("just put").3 = also;
        }
        let bytes = at;
        // Then the things: those of the scene, those that move in the shadows.
        let step = (between::NUMBERS as u32 * 4).next_multiple_of(align);
        let mut things: Vec<(u32, u32, usize, Option<u32>)> = Vec::new();
        for (i, k) in blocks.iter_mut().enumerate().filter(|(_, k)| k.used && k.knows == Knows::Primitive && k.size >= between::NUMBERS) {
            // (Others are seen by another camera than the scene's.)
            if !by_scene(k, &numbers, &whole) {
                COUNTS[5].fetch_add(1, Relaxed);
                continue;
            }
            let x = &numbers[k.from..k.from + between::NUMBERS];
            let stands = x[0x50 / 4..0x90 / 4] == x[0xe0 / 4..0x120 / 4];
            let what = if k.stray.is_some() { between::STRAY } else if stands || went(&m4(x, 0xe0), &m4(x, 0x50)) > far { between::STANDS } else { 0 };
            things.push((at, what, k.from, k.stray));
            spots.push((i + 1, at, between::NUMBERS as u32 * 4, None));
            at += step;
        }
        let of_scene = spots.len();
        for &i in &l.between.shade.blocks {
            let k = &blocks[i as usize];
            things.push((at, between::LIGHT, k.from, None));
            spots.push((i as usize + 1, at, between::NUMBERS as u32 * 4, None));
            at += step;
        }
        let words = between::THING;
        let told = room(&mut l.between.told.told, at.max(align))?;
        let table = room(&mut l.between.told.table, (things.len().max(1) * words * 4) as u32)?;
        let moment = room(&mut l.between.told.moment, MOMENT)?;
        let there = told.raw_buffer().ok_or("no buffer")?;
        for (i, (n, at, size, also)) in spots.into_iter().enumerate() {
            let b = |at: u32| Bound::new(there, at, size);
            let to = if i < of_scene { &mut scene } else { &mut light };
            to.0[copy_of[n]] = (b(at), also.map_or(Bound::NONE, b));
        }
        if !things.is_empty() {
            let p = l.rec.memory((things.len() * words * 4) as u32, 16).ok_or("no memory for the frame's things")?;
            // SAFETY: as many bytes as were just asked for.
            let out = unsafe { std::slice::from_raw_parts_mut(p.ptr as *mut u32, things.len() * words) };
            let mut one = [0u32; between::THING];
            for ((to, what, from, stray), out) in things.iter().zip(out.chunks_exact_mut(words)) {
                (one[0], one[1]) = (to / 4, *what);
                for (o, x) in one[4..].iter_mut().zip(&numbers[*from..from + between::NUMBERS]) {
                    *o = x.to_bits();
                }
                if let Some(s) = stray {
                    let s = &l.between.strays[*s as usize];
                    for r in 0..4 {
                        for c in 0..4 {
                            one[4 + 56 + 4 * r + c] = (s[r][c] as f32).to_bits();
                        }
                    }
                }
                out.copy_from_slice(&one);
            }
            l.rec.fill_buffer(table, 0, p.at);
        }
        COUNTS[4].fetch_add(things.len() as u64, Relaxed);
        let moves = moves(l, true)?;
        Ok((scene, light, mine, bytes, things.len() as u32, [moment, table, told], moves))
    })();
    (l.between.blocks, l.between.numbers) = (blocks, numbers);
    r
}

impl Pictures {
    /// Records the frame's picture for any moment, once. What is told of each: `Many`, for whoever runs the recording.
    pub fn record(&mut self, l: &mut Layer) -> Result<Many, String> {
        let t = Instant::now();
        let [places, _] = programs()?;
        let each = MOMENT + self.bytes.next_multiple_of(256);
        let piece = l.rec.memory(each * self.n, 256).ok_or("no memory for the pictures' numbers")?;
        let (moment, table, told) = (self.moment, self.table, self.told);
        let words = |r: &Resource| r.words(device().gpu, 0, r.buffer.map_or(0, |b| b.size as u64));
        if self.things > 0 {
            let w = [words(moment)?, words(table)?, words(told)?, self.things, 0];
            let groups = self.things.div_ceil(64);
            l.rec.other(&[(table, table.read_access()), (told, Access::Storage)], move |c| c.compute(places, &w, groups, 1, 1));
        }
        self.moves.run(l, &self.moves.pictures, words(moment)?)?;
        shadows(l, &self.light, told);
        self.rays(l);
        let b = &mut l.between;
        let (moved, patches, history, mut lists) = (std::mem::take(&mut b.moved), std::mem::take(&mut b.patches), std::mem::take(&mut b.history), std::mem::take(&mut b.lists));
        let mut next = patches.iter().peekable();
        let mut said = None;
        for c in &self.log.calls {
            l.rec.again(&self.log, c, &mut lists, &mut |c, mut a: Again| {
                self.scene.put(&mut a, matches!(c, Call::Dispatch(d) if history.contains(d)), told);
                let Call::Draw(d) = c else { return true };
                while let Some(p) = next.next_if(|p| p.draw <= *d) {
                    if p.draw == *d {
                        said = moved[p.moved as usize].name(p, &mut a).err().or(said.take());
                    }
                }
                true
            });
        }
        let b = &mut l.between;
        (b.moved, b.patches, b.history, b.lists) = (moved, patches, history, lists);
        let numbers = std::mem::take(&mut b.numbers);
        if let Some(e) = said {
            l.say(format!("something that moved stays as it is between: {e}"));
        }
        let ns = t.elapsed().as_nanos() as u64;
        COUNTS[2].fetch_add(self.n as u64, Relaxed);
        COUNTS[3].fetch_add(ns, Relaxed);
        let old = RECORDING.load(Relaxed);
        RECORDING.store(if old == 0 { ns } else { (old * 31 + ns) / 32 }, Relaxed);
        Ok(Many { before: self.before, now: self.now, n: self.n, far: self.far, blocks: std::mem::take(&mut self.blocks), numbers, bytes: self.bytes, piece, each, moment, told, shifts: upscaling::shifts(l, self.n), turns: self.turns(), history: Mutex::new(None) })
    }

    fn turns(&self) -> Option<(turn::Update, turn::Update)> {
        let l = self.before.at().zip(self.now.at()).and_then(|(a, b)| before_and_now(&a, &b));
        if l.is_none() {
            turn::COUNTS[2].fetch_add(self.n as u64, Relaxed);
        }
        l
    }

    /// What the frame's rays are told, for whatever moment it is run for, and the second set of the sun's maps with what they don't know.
    fn rays(&self, l: &mut Layer) {
        if !l.rays.on() {
            return;
        }
        let (moved, shade) = (std::mem::take(&mut l.between.moved), std::mem::take(&mut l.between.shade));
        let mut next = shade.patches.iter().peekable();
        rays::maps(l, &shade.log, &mut |d, a| {
            self.light.put(a, false, self.told);
            while let Some(p) = next.next_if(|p| p.draw <= d) {
                if p.draw == d {
                    let _ = moved[p.moved as usize].name(p, a);
                }
            }
        });
        let corners: HashMap<u64, &'static Resource, Plain> = moved.iter().filter(|m| m.kind == Kind::Corners).filter_map(|m| Some((m.now.resource.serial, m.stands[0]?.resource))).collect();
        rays::over(l, Some(rays::Anew {
            block: &|copy, scene| if scene { &self.scene } else { &self.light }.0.get(copy as usize).map(|b| b.0).filter(|b| *b != Bound::NONE),
            corners: &|r| corners.get(&r.serial).copied(),
        }));
        (l.between.moved, l.between.shade) = (moved, shade);
    }

    /// Records it as it was written down.
    pub fn record_whole(&self, l: &mut Layer) {
        let (shade, mut lists) = (std::mem::take(&mut l.between.shade), std::mem::take(&mut l.between.lists));
        rays::maps(l, &shade.log, &mut |_, _| {});
        for d in &shade.moving {
            l.rec.again(&shade.log, &Call::Draw(*d), &mut lists, &mut |_, _| true);
        }
        for c in &self.log.calls {
            l.rec.again(&self.log, c, &mut lists, &mut |c, mut a| shifted(c, &self.log, &mut a));
        }
        (l.between.shade, l.between.lists) = (shade, lists);
    }

    /// It has been recorded, and handed over: what the next frame needs of this one is kept.
    pub fn done(self, l: &mut Layer) {
        copies(l, Some(self.moves));
        put_back(l, self.log);
    }
}

impl Drop for Many {
    fn drop(&mut self) {
        let mut g = SPARE.lock();
        if g.len() < 4 {
            g.push(std::mem::take(&mut self.numbers));
        }
    }
}
impl Many {
    /// Picture `i` (from 1 on) goes to the card next, to be shown at `at`, `apart` after the one before it where they come evenly: its numbers, and what brings them to where the programs
    /// read them.
    pub fn tell(&self, i: u32, at: Instant, apart: Duration, c: &mut gpu::Commands) -> Result<(), String> {
        let jitter = self.shifts.get(i as usize - 1).copied().unwrap_or((0.0, 0.0));
        let (w, h) = crate::sizes::scene_size();
        let shift = (2.0 * jitter.0 as f64 / w.max(1) as f64, -2.0 * jitter.1 as f64 / h.max(1) as f64);
        let before = SHOWN.lock().as_ref().map(|s| at.saturating_duration_since(s.2));
        let eyes = self.eyes(i, at, apart).ok_or("a camera nobody can look through")?;
        *upscaling::PICTURE.lock() = (!self.shifts.is_empty()).then(|| upscaling::Picture { jitter, view: seen(&eyes.0), at });
        let angle = eyes.1.angle(&eyes.0);
        let mut m = Moment::new(&self.before, &self.now, i, self.n, Some(eyes), shift).ok_or("a camera nobody can look through")?;
        // (A camera that is turned to the moment has turned further in a picture that comes later. What blurs with that goes by how fast it is, not by how far it went.)
        if let (Some(t), true) = (before.filter(|_| self.turns.is_some()), apart > Duration::ZERO) {
            m.pictures *= (apart.as_secs_f32() / t.as_secs_f32().max(1e-4)).clamp(0.2, 2.0) * turn::blur(angle, t, apart, self.now.to_picture[0][0].abs());
        }
        if turn::LOG.load(Relaxed) {
            let told = self.blocks.iter().filter(|k| k.knows == Knows::Picture).map(|k| self.numbers[k.from + 0x1c0 / 4..k.from + 0x1d0 / 4].to_vec()).collect::<Vec<_>>();
            crate::info!("turn: picture {i} of {} turned by {:.3} since the last one, {:.1?} before, {:.1?} apart; its shutter {:.4} pictures, told {told:?}, lens {:.3}, shutter {:.3}", self.n, angle.to_degrees(), before, apart, m.pictures, self.now.to_picture[0][0], super::told::shutter());
        }
        // (What goes on from the last frame's results goes on from its last picture. Where that wasn't turned the engine's own numbers for it stay.)
        let history = (*self.history.lock()).as_ref().and_then(Eye::of);
        let numbers = between::numbers(m.part, m.old, self.far, &m.is_eye).ok_or("a camera nobody can look through")?;
        let first = (i - 1) * self.each;
        // SAFETY: a picture's part of the memory asked for in `record`, which nobody else writes.
        let out = unsafe { std::slice::from_raw_parts_mut(self.piece.ptr.add(first as usize) as *mut f32, (MOMENT + self.bytes) as usize / 4) };
        out[..64].copy_from_slice(&numbers);
        let mut b = [0f32; 1104];
        for k in &self.blocks {
            let n = k.size.min(b.len());
            let old = &self.numbers[k.from..k.from + n];
            b[..n].copy_from_slice(old);
            retell(k.knows, &mut b[..n], &m, history.as_ref().filter(|_| k.goes_on).unwrap_or(&m.was));
            if let (Knows::Picture, Some(h)) = (k.knows, &history) {
                put(&mut b, 0x200, &h.whole);
            }
            if k.goes_on && history.is_none() {
                // (The camera before is the last frame's, as the engine has it.)
                for r in [0x1b0..0x1f0, 0x210..0x230, 0x270..0x2b0usize] {
                    b[r.start / 4..r.end / 4].copy_from_slice(&old[r.start / 4..r.end / 4]);
                }
            }
            let to = (MOMENT + k.at) as usize / 4;
            out[to..to + n].copy_from_slice(&b[..n]);
        }
        let (from, moment, told) = (self.piece.at.get().ok_or("no memory")?, self.moment.raw_buffer().ok_or("no buffer")?, self.told.raw_buffer().ok_or("no buffer")?);
        let at = (self.piece.at.offset + first) as u64;
        // (The picture before still reads them.)
        c.everything();
        c.copy_buffer(from, at, moment, 0, MOMENT as u64);
        if self.bytes > 0 {
            c.copy_buffer(from, at + MOMENT as u64, told, 0, self.bytes as u64);
        }
        c.everything();
        Ok(())
    }

    /// The cameras of picture `i`, which is shown at `at`, and of the one before it, turned to where the mouse is.
    fn eyes(&self, i: u32, at: Instant, apart: Duration) -> Option<(Camera, Camera)> {
        let (part, old) = Moment::parts(i, self.n);
        let plain = Camera::between(&self.before, &self.now, part)?;
        let turned = self.turns.as_ref().filter(|_| !ZERO.load(Relaxed)).and_then(|(a, b)| {
            let ([left, up], [aside, off]) = turn::late(a, b, part, at, self.n - i, apart);
            let about = std::array::from_fn(|c| a.about[c] + (b.about[c] - a.about[c]) * part);
            plain.turned(about, left, up, aside, off)
        });
        let is = turned.unwrap_or(plain);
        let mut shown = SHOWN.lock();
        let was = match (&*shown, i) {
            // (The last frame's last picture, if this frame goes on from that one's camera.)
            (Some((is, plain, _)), 1) if plain.to_view == self.before.to_view => {
                *self.history.lock() = (is.to_view != plain.to_view).then_some(*is);
                *is
            }
            (_, 1) => self.before,
            (Some((is, ..)), _) => *is,
            _ => Camera::between(&self.before, &self.now, old)?,
        };
        *shown = Some((is, plain, at));
        if turn::LOG.load(Relaxed) {
            let look = |c: &Camera| c.look().unwrap_or_default().map(f64::to_degrees);
            let ([a, b], [x, y]) = (look(&plain), look(&is));
            // (And how far beside the middle of the picture the point is that it goes round, as the frames have it and as this picture has it.)
            let beside = |c: &Camera, u: &turn::Update| c.at().zip(c.look()).map_or(0.0, |(e, l)| ((u.about[0] - e[0]).atan2(u.about[2] - e[2]) - l[0]).to_degrees());
            let frames = self.turns.as_ref().map(|(a, b)| format!("{} to {}, beside {:.2} {:.2} {:.2}", a.say(), b.say(), beside(&self.before, a), beside(&self.now, b), beside(&is, b)));
            crate::info!("turn: picture {i} of {}: looks {a:.3} {b:.3}, turned to {x:.3} {y:.3}; frames {frames:?}; the mouse at {}; shown in {:.2} ms; {}", self.n, turn::asked_so_far(), at.saturating_duration_since(Instant::now()).as_secs_f64() * 1e3, self.turns.as_ref().map_or_else(String::new, |t| format!("frames have {} and {}", t.0.say(), t.1.say())));
        }
        Some((is, was))
    }

    /// The camera of the picture told last.
    pub fn view(&self) -> Option<View> {
        SHOWN.lock().as_ref().and_then(|s| seen(&s.0))
    }
}
/// A camera as the engine's programs name it.
fn seen(c: &Camera) -> Option<View> {
    let from = inverse(&c.to_view)?;
    let f = |m: &M4| m.map(|r| r.map(|x| x as f32));
    let row = |r: usize| std::array::from_fn(|c| from[r][c] as f32);
    Some(View { to_screen: f(&c.whole()), to_camera: f(&c.to_view), to_picture: f(&c.to_picture), at: row(3), direction: row(2) })
}

/// The table of what the card moved, for the moment and for the picture before it (`pictures`), and of this frame's corners, which are kept for the next one.
fn moves(l: &mut Layer, pictures: bool) -> Result<Moves, String> {
    let frame = l.frame;
    let (mut table, mut run, mut kept) = (Pieces::default(), Run::default(), Run::default());
    let mut wrong = None;
    let mut list = std::mem::take(&mut l.between.moved);
    for x in list.iter_mut().filter(|_| pictures) {
        let count = x.now.size / x.kind.bytes();
        let mut make = |which: usize, run: &mut Run| -> Result<Place, String> {
            let key = (x.now.resource.serial, x.kind);
            let o = l.between.own.get(&key);
            if o.is_none_or(|o| o.buffers[0].buffer.is_none_or(|b| b.size < x.now.size)) {
                let d = BufferDesc { size: x.now.size.next_multiple_of(4096), bind: bind::UNORDERED | bind::SHADER, stride: 4, cpu: Cpu::Nothing };
                let new = Own { buffers: [device().buffer(d, None, None)?, device().buffer(d, None, None)?], used: frame };
                device().bury(l.between.own.insert(key, new).map(|o| o.buffers));
            }
            let o = l.between.own.get_mut(&key).expect("just made");
            o.used = frame;
            // SAFETY: buried before it goes.
            let r: &'static Resource = unsafe { &*Arc::as_ptr(&o.buffers[which]) };
            run.uses.push((r, Access::Storage));
            Ok(Place { resource: r, offset: 0, size: x.now.size })
        };
        for which in 0..2 {
            x.stands[which] = None;
            if x.wants[which] {
                match make(which, &mut run) {
                    Ok(s) => x.stands[which] = Some(s),
                    Err(e) => wrong = Some(e),
                }
            }
        }
        let (before, now) = (x.before.words()?, x.now.words()?);
        COUNTS[8 + x.kind.number() as usize].fetch_add(count as u64 * x.stands.iter().flatten().count() as u64, Relaxed);
        match x.stands {
            // (Rows are read once for both.)
            [Some(a), Some(b)] if x.kind == Kind::Rows => table.add([before, now, a.words()?], count, x.kind.number(), between::PART, b.words()?),
            both => {
                for (s, share) in both.iter().zip([between::PART, between::OLD]) {
                    if let Some(s) = s {
                        table.add([before, now, s.words()?], count, x.kind.number(), share, NONE);
                    }
                }
            }
        }
        if x.stands.iter().any(|s| s.is_some()) {
            run.uses.push((x.now.resource, x.now.resource.read_access()));
            if !std::ptr::eq(x.before.resource, x.now.resource) {
                run.uses.push((x.before.resource, x.before.resource.read_access()));
            }
        }
    }
    l.between.moved = list;
    run.groups = table.groups.len() as u32;
    kept.first = run.groups;
    for s in l.between.skins.values_mut().filter(|s| s.seen == frame) {
        let Some(size) = s.now.buffer.map(|b| b.size) else { continue };
        if s.copy.is_none() {
            let d = BufferDesc { size, bind: bind::UNORDERED | bind::SHADER, stride: 4, cpu: Cpu::Nothing };
            match device().buffer(d, None, None) {
                Ok(b) => s.copy = Some(b),
                Err(e) => {
                    wrong = Some(e);
                    continue;
                }
            }
        }
        // SAFETY: buried before it goes.
        let c: &'static Resource = unsafe { &*Arc::as_ptr(s.copy.as_ref().expect("just made")) };
        // (Others are copied one by one.)
        if size % 32 == 0 {
            let (from, to) = (s.now.words(device().gpu, 0, size as u64)?, c.words(device().gpu, 0, size as u64)?);
            table.add([from, from, to], size / 32, KEPT, 0, NONE);
            kept.uses.push((s.now, s.now.read_access()));
            kept.uses.push((c, Access::Storage));
        }
    }
    kept.groups = table.groups.len() as u32 - kept.first;
    COUNTS[7].fetch_add(table.pieces.len() as u64, Relaxed);
    if let Some(e) = wrong {
        l.say(format!("something that moved stays as it is between: {e}"));
    }
    if table.pieces.len() > u16::MAX as usize {
        return Err(format!("{} pieces that moved", table.pieces.len()));
    }
    let bytes = (table.words().max(1) * 4) as u32;
    let to = room(&mut l.between.told.pieces, bytes)?;
    if !table.pieces.is_empty() {
        let p = l.rec.memory(bytes, 16).ok_or("no memory for what moved")?;
        // SAFETY: as many bytes as were just asked for.
        table.write(unsafe { std::slice::from_raw_parts_mut(p.ptr as *mut u32, table.words()) });
        l.rec.fill_buffer(to, 0, p.at);
    }
    run.uses.push((to, to.read_access()));
    kept.uses.push((to, to.read_access()));
    Ok(Moves { table: to, pieces: table.groups.len().div_ceil(2) as u32, pictures: run, kept })
}

/// Keeps this frame's corners of what the card moves, for the next one; what hasn't been seen for a while goes.
fn copies(l: &mut Layer, laid: Option<Moves>) {
    let frame = l.frame;
    let done = laid.map_or_else(|| moves(l, false), Ok).and_then(|m| m.run(l, &m.kept, 0));
    if let Err(e) = done {
        l.say(format!("no copies of meshes for the pictures between: {e}"));
        return;
    }
    let mut skins = std::mem::take(&mut l.between.skins);
    for s in skins.values_mut().filter(|s| s.seen == frame) {
        let (Some(size), Some(c)) = (s.now.buffer.map(|b| b.size), &s.copy) else { continue };
        if size % 32 != 0 {
            // SAFETY: buried before it goes.
            l.rec.copy_buffer(unsafe { &*Arc::as_ptr(c) }, 0, s.now, 0, size);
        }
        s.has = frame;
    }
    if frame % 64 == 0 {
        skins.retain(|_, s| {
            let keep = s.seen + 120 > frame;
            if !keep {
                device().bury(s.copy.take());
            }
            keep
        });
        l.between.stands.retain(|_, s| {
            let keep = s.1 + 120 > frame;
            if !keep {
                device().bury(s.0.clone());
            }
            keep
        });
        l.between.own.retain(|_, o| {
            let keep = o.used + 120 > frame;
            if !keep {
                device().bury(o.buffers.clone());
            }
            keep
        });
    }
    l.between.skins = skins;
}

/// Milliseconds it takes to record a frame's pictures, smoothed (0: none was yet).
pub fn recording() -> f64 {
    RECORDING.load(Relaxed) as f64 / 1e6
}
static RECORDING: AtomicU64 = AtomicU64::new(0);

pub fn status() -> Option<String> {
    let c = COUNTS.each_ref().map(|c| c.swap(0, Relaxed));
    let each = |x: u64| x as f64 / c[0].max(1) as f64;
    if c[0] + c[1] == 0 && turn::turned() {
        return Some(turn::status());
    }
    (c[0] + c[1] > 0).then(|| format!("{} frames with pictures between, {} without, {} pictures, {:.2} ms to record a frame's, {:.0} places in it ({:.0} by other cameras), {} things moved untold, {:.0} pieces moved by the card with {:.0} thousand corners, {:.0} rows and {:.0} particles; {}", c[0], c[1], c[2], each(c[3]) / 1e6, each(c[4]), each(c[5]), c[6], each(c[7]), each(c[8]) / 1e3, each(c[9]) / 1e3, each(c[10]) / 1e3, turn::status()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever the limit, the game keeps thirty frames of its own; the page's words are times its own frames.
    #[test]
    fn a_limit_leaves_the_game_thirty_frames() {
        assert_eq!([30.0, 59.94, 60.0, 90.0, 120.0, 144.0, 165.0, 240.0].map(|l| allowed(Some(l))), [0, 1, 1, 2, 3, 3, 4, 7]);
        assert_eq!(allowed(None), MOST);
        for l in 30..=1000 {
            assert!(l as f64 / (allowed(Some(l as f64)) + 1) as f64 >= 29.5, "{l}");
        }
        assert_eq!(["off", "auto", "2x", "3x", "4x", "3", "x"].map(number), [Some(0), Some(AUTO), Some(1), Some(2), Some(3), Some(3), None]);
    }

    /// A camera at `at` turned by `yaw` degrees, 60 degrees wide: from the world to its screen, and its planes as the engine makes them.
    fn camera(yaw: f64, at: [f64; 3]) -> (M4, Planes) {
        let (s, c) = yaw.to_radians().sin_cos();
        let to_world: M4 = [[c, 0.0, -s, 0.0], [0.0, 1.0, 0.0, 0.0], [s, 0.0, c, 0.0], [at[0], at[1], at[2], 1.0]];
        let k = 1.0 / 30f64.to_radians().tan();
        let m = mul(&inverse(&to_world).unwrap(), &[[k, 0.0, 0.0, 0.0], [0.0, k, 0.0, 0.0], [0.0, 0.0, 1.0001, 1.0], [0.0, 0.0, -0.10001, 0.0]]);
        let p = [[0.0, 0.0, -1.0, 0.0], [0.0, 0.0, 1.0, -1.0], [-1.0, 0.0, 0.0, -1.0], [1.0, 0.0, 0.0, -1.0], [0.0, 1.0, 0.0, -1.0], [0.0, -1.0, 0.0, -1.0]].map(|q: [f64; 4]| {
            let v: [f64; 4] = std::array::from_fn(|r| (0..4).map(|c| m[r][c] * q[c]).sum());
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            v.map(|x| (x / l) as f32)
        });
        (m, p)
    }

    #[test]
    fn each_group_finds_its_piece() {
        let mut t = Pieces::default();
        for (i, n) in [1u32, 64, 65, 200, 7].into_iter().enumerate() {
            t.add([i as u32, 10, 20], n, i as u32 % 4, 1, NONE);
        }
        assert_eq!(t.groups, [0, 1, 2, 2, 3, 3, 3, 3, 4]);
        let mut w = vec![0; t.words()];
        t.write(&mut w);
        // As the card reads it.
        let pieces = t.groups.len().div_ceil(2);
        let l: Vec<(u32, u32, u32)> = (0..t.groups.len()).map(|g| {
            let p = pieces + 8 * (w[g >> 1] >> (16 * (g & 1)) & 0xFFFF) as usize;
            (w[p], w[p + 3] & 0x3FFF_FFFF, (g as u32 - w[p + 5]) * 64)
        }).collect();
        assert_eq!(l, [(0, 1, 0), (1, 64, 0), (2, 65, 0), (2, 65, 64), (3, 200, 0), (3, 200, 64), (3, 200, 128), (3, 200, 192), (4, 7, 0)]);
    }

    #[test]
    fn what_either_camera_sees_is_picked() {
        let (a, b) = (camera(0.0, [10.0, 2.0, -3.0]), camera(7.0, [10.3, 2.0, -3.1]));
        open(a.1, &a.0, true);
        let p = open(b.1, &b.0, true);
        let seen = |m: &M4, x: [f64; 3]| {
            let v: [f64; 4] = std::array::from_fn(|c| (0..3).map(|r| x[r] * m[r][c]).sum::<f64>() + m[3][c]);
            v[3] > 0.2 && v[0].abs() < v[3] && v[1].abs() < v[3] && v[2] > 0.0 && v[2] < v[3]
        };
        let (mut n, mut more) = (0, 0);
        for i in 0..40 {
            for j in 0..40 {
                let x = [10.0 + 60.0 * (i as f64 / 20.0 - 1.0), 2.0 + 3.0 * (j as f64 / 20.0 - 1.0), 20.0 + j as f64];
                let within = p.iter().all(|q| (0..3).map(|c| q[c] as f64 * x[c]).sum::<f64>() + q[3] as f64 <= 0.0);
                if seen(&a.0, x) || seen(&b.0, x) {
                    n += 1;
                    assert!(within, "{x:?}");
                } else if within {
                    more += 1;
                }
            }
        }
        // (And little more than that.)
        assert!(n > 100 && more * 20 < n, "{n} seen, {more} more");
    }
}
