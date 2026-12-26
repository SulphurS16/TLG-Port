//! Ray-traced shadows of the sun and ambient occlusion in this game's frame: what there is for rays to meet, and where the results go. The rays are the `rays` crate's.
//!
//! - **What rays know** (`Shape`): what the engine draws with plain corners (three floats, 32 bytes apart) and one matrix, and what it has put together from many things into one mesh; nothing with holes.
//!   Each mesh is sorted once, however often it stands somewhere (`State::kept`); what the card moves within itself (skins, cloth, trees in the wind) anew for each picture. They come from the draws into
//!   the lights' maps, which have the world on all sides, and from the scene's own.
//! - **What they don't know** (leaves, grass, feathers, whatever else has holes) stays with the sun's maps: the engine's lookup is shown a second set of them with only that (`State::maps`), and what rays
//!   find goes in where it is darker. A mesh that isn't sorted yet is drawn there too, so nothing is ever without a shadow.
//! - **Where**: behind the step that looks the sun's maps up, whose result all lights and characters take (the mask, `Step::Sun`); and in front of the one that puts the engine's occlusion together, which
//!   finds an image of ours in the place of its small one (`Step::Occlusion`). Fog, light in the air and water keep the maps.
//! - **Pictures between two frames** run the same recording again with other numbers: the rays' part is made anew for each (`frame::Recorder::each`), sorts what moved where that is by then, and reads the
//!   camera on the card. Each picture sends its own rays and goes on from the one before.
//!
//! `native rays shadows|occlusion|check|reach|many|width|far|power ...`: `control`.

use super::between;
use super::js::{Graphics, Slots};
use super::known::mix;
use super::layer::Layer;
use super::things::{self, Coded};
use super::{device, patch::rd};
use frame::{Bound, Call, Each, Log, Plain, Resource, Target, Targets, TextureDesc, Uses, ViewKey, bind};
use gpu::{Access, Commands, Topology, View};
use parking_lot::Mutex;
use rays::{Built, Caster, Joined, Kind, Light, Mesh, Model, Scene, Seen, Want};
use shaders::{EntryKind, ResourceKind, Stage};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};

/// What is wanted: the sun's shadows; the occlusion for every pixel (1), for every second one across and down (2), or not (0).
static SHADOWS: AtomicBool = AtomicBool::new(false);
static OCCLUSION: AtomicU32 = AtomicU32::new(0);
/// How far the occlusion's rays go (metres), how many a point sends (0: two, or four where only every second one across and down does); how wide the sun is (degrees across), how far off things cast its
/// shadows.
static REACH: AtomicU32 = AtomicU32::new(1.2f32.to_bits());
static MANY: AtomicU32 = AtomicU32::new(0);
static WIDTH: AtomicU32 = AtomicU32::new(0.6f32.to_bits());
static FAR: AtomicU32 = AtomicU32::new(800f32.to_bits());
/// The occlusion to this power is as strong on the whole as the game's own.
static POWER: AtomicU32 = AtomicU32::new(1.3f32.to_bits());
/// Instead of the occlusion whether the triangles lie where the picture shows them.
static CHECK: AtomicBool = AtomicBool::new(false);
/// The next frame's draws are told, with what rays know of them.
static LIST: AtomicBool = AtomicBool::new(false);
static ASKED: AtomicBool = AtomicBool::new(false);
static FAILED: AtomicBool = AtomicBool::new(false);
/// Counted up when a recording was lost: whatever was sorted before is sorted again (`Model::there`). From 1 on.
static LIFE: AtomicU64 = AtomicU64::new(1);

/// Whether the card can.
pub fn can() -> bool {
    super::usable() && device().gpu.caps.rays
}
/// The player's choices.
pub fn choose() {
    SHADOWS.store(crate::pc_settings::get("ray_traced_shadows") == "on", Relaxed);
    let o = match crate::pc_settings::get("ray_traced_ao").as_str() {
        "on" => 1,
        "half" => 2,
        _ => 0,
    };
    OCCLUSION.store(o, Relaxed);
}

/// What a program is to the rays, by its file.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum Step {
    #[default]
    None,
    /// It looks up in the sun's maps what the sun reaches.
    Sun,
    /// It puts the occlusion together.
    Occlusion,
}
/// How a vertex program has its corners.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum Shape {
    /// In a way rays don't follow: in many places at once, moved by the wind or by the program itself.
    #[default]
    Other,
    Plain,
    /// Through a list that names a corner and a matrix for each.
    Joined,
}
#[derive(Clone, Copy, Default, Debug)]
pub struct Part {
    pub step: Step,
    pub shape: Shape,
}
/// Lists of a vertex program that say nothing of where its corners are.
const BESIDE: [&str; 9] = ["Uv1", "MaskCtrlUv", "WetBuf", "prevSkinnedVertexBuffer0", "RepeatUv", "MultiUv", "ColorSetFur", "FacialBuf", "PaintBuf"];
impl Part {
    pub fn of(p: &shaders::Program, file: &[u8]) -> Part {
        let has = |n: &str| p.resources.iter().any(|r| r.name == n);
        let blocks = shaders::Program::blocks(file).unwrap_or_default();
        let told = |n: &str| blocks.iter().any(|b| b.name == n);
        let mut x = Part::default();
        match p.stage {
            Stage::Pixel if has("ShadowMapArray") && has("ZBufferTex") && told("ConstantBufferCascades") => x.step = Step::Sun,
            Stage::Pixel if has("SSaoTex") && has("OriginalDepthTex") => x.step = Step::Occlusion,
            Stage::Vertex if has("vertexBuffer0") && told("ConstantBufferPrimitive") && !told("ConstantBufferCustomShader") => {
                let others: Vec<&str> = p.resources.iter().filter(|r| r.kind != ResourceKind::Constants).map(|r| r.name.as_str()).filter(|n| *n != "vertexBuffer0" && !BESIDE.contains(n)).collect();
                x.shape = match others.len() {
                    0 => Shape::Plain,
                    2 if has("vertexBuffer1") && has("indexBuffer") => Shape::Joined,
                    _ => Shape::Other,
                };
            }
            _ => {}
        }
        x
    }
}
/// Where these are bound.
const CORNERS: u8 = 0;
const MATRICES: u8 = 40;
const ENTRIES: u8 = 41;
/// Bytes of a corner. In the block of a thing: from it to the world, and the number of its first corner (or entry).
const STEP: u32 = 32;
const PLACE: usize = 0x50;
const BASE: usize = 0xD0;

// --- What is known of a frame while it is recorded ------------------------------------------------------------------------------------

/// A part of a buffer.
#[derive(Clone, Copy)]
struct Piece {
    of: &'static Resource,
    offset: u32,
    size: u32,
}
impl Piece {
    fn at(&self) -> u64 {
        self.of.raw_buffer().map_or(0, |b| b.address + self.offset as u64)
    }
}
/// Something that was drawn and that rays know.
struct Cast {
    model: Option<Arc<Model>>,
    corners: Piece,
    /// The first corner (or entry of `joined`).
    base: u32,
    /// The entries and the matrices.
    joined: Option<(Piece, Piece)>,
    indices: u64,
    wide: bool,
    count: u32,
    /// Its block, with the number of that copy (`between`), and whether it was the scene's draw.
    block: (Bound, u32),
    of_scene: bool,
}
struct Kept {
    model: Arc<Model>,
    seen: u64,
}
/// What is told of a frame to those who make its rays, when it is handed over.
#[derive(Default)]
struct Told {
    casters: Vec<Caster>,
    /// The scene's camera, and the sun's maps.
    camera: u64,
    sun: u64,
}
/// A frame, for its rays.
struct Frame {
    number: u64,
    told: Mutex<Told>,
}

#[derive(Default)]
pub struct State {
    /// For this frame.
    on: bool,
    shadows: bool,
    occlusion: u32,
    number: u64,
    life: u64,
    of: Option<Arc<Frame>>,
    list: Vec<Cast>,
    /// What is in it already: the mesh and where it stands.
    there: HashSet<u64, Plain>,
    kept: HashMap<u64, Kept, Plain>,
    /// Triangles so far that are sorted for each picture.
    moving: u32,
    camera: Option<(Bound, u32)>,
    sun: Option<(Bound, u32)>,
    /// The engine's image of the sun's maps, by its number, and the second set beside it.
    of_sun: Option<(u64, TextureDesc)>,
    maps: Option<(u64, Arc<Resource>)>,
    /// Nothing is in it yet.
    empty: bool,
    /// How the engine cleared its own this frame (a view of it, the depth): to "all lit" before it draws into them, to "all in shadow" where the sun has no part, as inside of buildings.
    clears: Vec<(Target, f32)>,
    /// Draws into them.
    into: u32,
    /// Draws into the sun's maps of what rays don't know: numbers in the log the pictures between go by, where that is on; else in one of ours.
    unknown: Vec<u32>,
    drawn: bool,
    spare: Log,
    lists: Vec<Uses>,
    /// What the occlusion's step is shown.
    result: Option<Arc<Resource>>,
    /// The steps that were there already.
    done: [bool; 2],
}
/// More triangles than this don't get sorted for each picture.
const MOVING: u32 = 2_500_000;

/// What is drawn at the moment.
pub struct Drawing<'a> {
    pub vertex: &'static Coded,
    pub pixel: Option<&'static Arc<frame::Program>>,
    pub topology: Topology,
    pub indices: Option<(Bound, bool)>,
    pub count: u32,
    pub instances: u32,
    pub first: u32,
    pub base: i32,
    pub indirect: bool,
    /// The image it goes into where that is a light's map; None: it is the scene's.
    pub map: Option<&'a Target>,
}

impl State {
    pub fn on(&self) -> bool {
        self.on
    }
    /// Whether what rays don't know is drawn into this map once more.
    fn second(&self, map: &Target) -> bool {
        self.shadows && self.maps.as_ref().is_some_and(|m| m.0 == map.resource.serial)
    }
}

/// A frame begins to be recorded.
pub fn frame_begins(l: &mut Layer) {
    let wanted = !FAILED.load(Relaxed) && device().gpu.caps.rays && usable();
    let (shadows, occlusion) = (wanted && SHADOWS.load(Relaxed), if wanted { OCCLUSION.load(Relaxed) } else { 0 });
    let s = &mut l.rays;
    let on = shadows || occlusion != 0;
    if on != s.on {
        crate::info!("native: rays {}", if on { "are sent from now on" } else { "are sent no longer" });
        if !on {
            let old = std::mem::take(s);
            device().bury((old.maps.map(|m| m.1), old.result));
            WORK.lock().off = true;
        }
    }
    s.on = on;
    if !on {
        return;
    }
    (s.shadows, s.occlusion) = (shadows && s.of_sun.is_some(), occlusion);
    s.number += 1;
    s.life = LIFE.load(Relaxed);
    s.of = Some(Arc::new(Frame { number: s.number, told: Mutex::default() }));
    s.list.clear();
    s.there.clear();
    s.unknown.clear();
    s.clears.clear();
    (s.moving, s.drawn, s.done, s.into) = (0, false, [false; 2], 0);
    (s.camera, s.sun) = (None, None);
    if s.number % 256 == 0 {
        let now = s.number;
        s.kept.retain(|_, k| k.seen + 1200 > now);
    }
    // The second set is as the first.
    if let Some((of, d)) = s.of_sun.filter(|_| shadows) {
        if s.maps.as_ref().is_none_or(|m| m.0 != of) {
            let old = s.maps.take();
            device().bury(old.map(|m| m.1));
            match device().texture(d, None) {
                Ok(t) => {
                    crate::info!("native: a second set of the sun's maps for what rays don't know, {} x {} x {}", d.width, d.height, d.layers);
                    (s.maps, s.empty) = (Some((of, t)), true);
                }
                Err(e) => {
                    s.shadows = false;
                    fail(&e);
                }
            }
        }
    }
}
/// (The console's own programs are read by names, which all versions of the game have.)
fn usable() -> bool {
    device().gpu.caps.storage_read_any
}

fn view_of(at: &Slots, slot: u8) -> Option<&'static things::Shown> {
    // SAFETY: a slot of one of the engine's contexts.
    let a: u64 = unsafe { rd(at.resources + slot as u64 * 8) };
    if a == 0 { None } else { things::shown_of(super::js::Obj(a)) }
}
fn piece(at: &Slots, slot: u8) -> Option<Piece> {
    let v = view_of(at, slot)?;
    let of = v.resource();
    of.raw_buffer()?;
    Some(Piece { of, offset: v.bytes.0, size: v.bytes.1 })
}

/// Something is drawn, with its programs' slots gathered. Returns whether rays know all of it.
pub fn draws(l: &mut Layer, c: &Graphics, d: &Drawing) -> bool {
    if d.map.is_some_and(|m| l.rays.of_sun.as_ref().is_some_and(|s| s.0 == m.resource.serial)) {
        l.rays.into += 1;
    }
    // The scene's camera, as its things are told it.
    let shader = d.vertex.program.shader();
    let slot = |n: u8| shader.constants.iter().position(|c| c.slot == n).map(|i| (l.constants[i], l.copies[i]));
    if d.map.is_none() && l.rays.camera.is_none() && d.vertex.part.knows.iter().any(|k| *k == (0, between::Knows::Node)) {
        l.rays.camera = slot(0);
    }
    if d.map.is_none() && l.rays.occlusion == 0 {
        return true;
    }
    if LIST.load(Relaxed) {
        let told = l.contents(c, 0, 1).map_or([0f32; 16], |t| unsafe { rd(t + PLACE as u64) });
        crate::info!(
            "native: rays: {} {} {:?} {}x{} from {} base {}{} {} at {:.1?} size {:.2}", if d.map.is_some() { "map" } else { "scene" }, d.vertex.program.name, d.vertex.rays.shape, d.count, d.instances, d.first, d.base,
            if d.indirect { " indirect" } else { "" }, d.pixel.map_or("-".into(), |p| format!("{}{}", p.name, if p.shader().discards { " with holes" } else { "" })), &told[12..15], (told[0] * told[0] + told[1] * told[1] + told[2] * told[2]).sqrt()
        );
    }
    let shape = d.vertex.rays.shape;
    let whole = d.pixel.is_none_or(|p| !p.shader().discards && !p.shader().writes_depth);
    if shape == Shape::Other || !whole || d.indirect || d.instances != 1 || d.topology != Topology::Triangles || d.count < 3 {
        return false;
    }
    let (Some(block), Some((indices, wide))) = (slot(1), d.indices) else { return false };
    let Some(told) = l.contents(c, 0, 1) else { return false };
    let at = c.slots(0);
    let Some(corners) = piece(&at, CORNERS) else { return false };
    let joined = match shape {
        Shape::Joined => match (piece(&at, ENTRIES), piece(&at, MATRICES)) {
            (Some(a), Some(b)) => Some((a, b)),
            _ => return false,
        },
        _ => None,
    };
    // SAFETY: the block a thing is told by, which has 304 bytes.
    let (base, place): (u32, [u64; 8]) = unsafe { (rd(told + BASE as u64), rd(told + PLACE as u64)) };
    let Some(base) = base.checked_add_signed(d.base) else { return false };
    let Some(b) = indices.get() else { return false };
    let from = indices.offset as u64 + d.first as u64 * if wide { 4 } else { 2 };
    if from + d.count as u64 * if wide { 4 } else { 2 } > b.size {
        return false;
    }
    let count = d.count / 3 * 3;
    // The mesh, and the mesh where it stands.
    let mut mesh = mix(corners.of.serial, (corners.offset as u64) << 32 | base as u64);
    mesh = mix(mix(mesh, b.address + from), (count as u64) << 1 | wide as u64);
    if let Some((a, m)) = &joined {
        mesh = mix(mix(mesh, mix(a.of.serial, a.offset as u64)), mix(m.of.serial, m.offset as u64));
    }
    // (What the card or the processor writes again and again: a skin, cloth, a tree in the wind.)
    let moves = moving(corners.of);
    let s = &mut l.rays;
    let here = place.iter().fold(mesh, |h, w| mix(h, *w));
    if moves && joined.is_some() || moves && s.moving + count / 3 > MOVING {
        return false;
    }
    let mut known = true;
    let model = if moves {
        None
    } else {
        let k = s.kept.entry(mesh).or_insert_with(|| Kept { model: Arc::default(), seen: 0 });
        k.seen = s.number;
        known = k.model.there(s.life);
        Some(k.model.clone())
    };
    if s.there.insert(here) {
        if moves {
            s.moving += count / 3;
        }
        s.list.push(Cast { model, corners, base, joined, indices: b.address + from, wide, count, block, of_scene: d.map.is_none() });
    }
    known
}
/// The engine clears one of its depth images.
pub fn cleared(l: &mut Layer, t: &Target, depth: f32) {
    if l.rays.of_sun.as_ref().is_some_and(|s| s.0 == t.resource.serial) {
        l.rays.clears.push((*t, depth));
    }
}

/// Whether something writes a buffer again and again.
fn moving(r: &Resource) -> bool {
    r.followed()
}

/// The draw at hand goes into a light's map, and rays don't know it: whether it is drawn into the second set as well.
pub fn aside(l: &mut Layer, map: &Target) -> bool {
    l.rays.second(map)
}
/// The number of that draw in the log of the pictures between.
pub fn unknown(l: &mut Layer, draw: u32) {
    l.rays.unknown.push(draw);
}

// --- The second set of the sun's maps ---------------------------------------------------------------------------------------------------

/// The same part of another image of the same kind.
fn like(t: &Target, own: &'static Resource) -> Option<Target> {
    let d = &t.view.desc;
    let key = ViewKey { kind: d.kind, format: d.format, mip: d.mip as u16, mips: d.mips as u16, layer: d.layer as u16, layers: d.layers as u16, usage: d.usage as u8, swizzle: d.swizzle };
    let view = own.view(device().gpu, &key).ok()?;
    // SAFETY: the image keeps its views, and is kept itself (`State::maps`, buried before it goes).
    Some(Target { resource: own, view: unsafe { &*Arc::as_ptr(&view) }, ..*t })
}
/// Our second set.
fn second(l: &Layer) -> Option<&'static Resource> {
    // SAFETY: buried before it goes.
    l.rays.maps.as_ref().map(|m| unsafe { &*Arc::as_ptr(&m.1) })
}
/// Clears it as the engine cleared its own; what that left as it was stays here, too.
fn clear(l: &mut Layer, own: &'static Resource) {
    let Some(d) = own.texture else { return };
    let mut to: Vec<(Target, f32)> = Vec::new();
    if std::mem::take(&mut l.rays.empty) {
        for layer in 0..d.layers as u16 {
            let key = ViewKey { kind: gpu::ViewKind::D2, format: d.format.depth(), mip: 0, mips: 1, layer, layers: 1, usage: gpu::usage::DEPTH as u8, swizzle: gpu::IDENTITY };
            let Ok(view) = own.view(device().gpu, &key) else { continue };
            // SAFETY: as in `like`.
            to.push((Target { resource: own, view: unsafe { &*Arc::as_ptr(&view) }, mip: 0, layers: 1 }, 1.0));
        }
        to.iter().for_each(|(t, z)| l.rec.clear(*t, None, Some(*z), Some(0)));
    }
    for (t, z) in std::mem::take(&mut l.rays.clears) {
        if let Some(t) = like(&t, own) {
            l.rec.clear(t, None, Some(z), Some(0));
        }
    }
}
/// Draws what rays don't know into the second set: numbers of draws in a log. `change`: what is told anew of each.
pub fn maps(l: &mut Layer, log: &Log, change: &mut dyn FnMut(u32, &mut frame::Again)) {
    let Some(own) = second(l).filter(|_| l.rays.shadows) else { return };
    clear(l, own);
    let (list, mut lists) = (std::mem::take(&mut l.rays.unknown), std::mem::take(&mut l.rays.lists));
    // (The same view of ours.)
    let mut seen: Vec<(*const View, Option<Target>)> = Vec::new();
    for d in &list {
        let Some(x) = log.draws.get(*d as usize) else { continue };
        let Some(t) = log.targets(x).depth else { continue };
        let v = t.view as *const View;
        let to = match seen.iter().find(|s| s.0 == v) {
            Some(s) => s.1,
            None => {
                let o = like(&t, own);
                seen.push((v, o));
                o
            }
        };
        let Some(to) = to else { continue };
        l.rec.again(log, &Call::Draw(*d), &mut lists, &mut |_, mut a| {
            change(*d, &mut a);
            *a.targets = Some((Targets { depth: Some(to), ..Default::default() }, to.view as *const View as u64));
            true
        });
    }
    (l.rays.unknown, l.rays.lists) = (list, lists);
    l.rays.unknown.clear();
    l.rays.drawn = true;
}

// --- The two steps ---------------------------------------------------------------------------------------------------------------------

/// The place of a slot among a program's numbers.
fn word(p: &frame::Program, slot: u8) -> Option<usize> {
    let s = p.shader();
    let first = shaders::region(s.stage).word as usize;
    s.table.iter().position(|e| e.slot == slot && matches!(e.kind, EntryKind::Texture(..))).map(|i| 2 * first + i)
}
fn number(words: &[u32; 32], at: usize) -> u32 {
    words[at / 2] >> (16 * (at % 2)) & 0xFFFF
}
fn tell(words: &mut [u32; 32], at: usize, n: u32) {
    let w = &mut words[at / 2];
    *w = if at % 2 == 0 { *w & 0xFFFF_0000 | n } else { *w & 0xFFFF | n << 16 };
}
/// A block of the pixel program's, which come after the vertex program's.
fn block(l: &Layer, vertex: &frame::Program, pixel: &frame::Program, slot: u8) -> Option<(Bound, u32)> {
    let i = vertex.shader().constants.len() + pixel.shader().constants.iter().position(|c| c.slot == slot)?;
    Some((*l.constants.get(i)?, *l.copies.get(i)?))
}

/// What a draw of one of the steps has besides.
pub struct At<'a> {
    pub vertex: &'a frame::Program,
    pub pixel: &'a frame::Program,
    pub targets: &'a Targets,
    /// The channels it writes.
    pub channels: u8,
}

/// In front of one of the steps' draws: what it reads is ours where rays have a part in it. Returns what comes behind it.
pub fn before(l: &mut Layer, c: &Graphics, step: Step, at: &At) -> Option<Behind> {
    let r = match step {
        Step::Sun if !l.rays.done[0] => sun(l, c, at),
        Step::Occlusion if !l.rays.done[1] && l.rays.occlusion != 0 => occlusion(l, c, at).map(|_| None),
        _ => Ok(None),
    };
    match r {
        Ok(b) => b,
        Err(e) => {
            fail(&e);
            None
        }
    }
}
pub struct Behind {
    uses: [(&'static Resource, Access); 2],
    work: Each,
}
/// Behind it.
pub fn behind(l: &mut Layer, b: Behind) {
    l.rec.each(&b.uses, b.work);
}

fn jitter(l: &Layer, size: (u32, u32)) -> (f32, f32) {
    // (Of a frame that is written down each picture's camera has it.)
    if l.between.writing() { (0.0, 0.0) } else { crate::sizes::scene_jitter(size.0 as f32, size.1 as f32, true).unwrap_or((0.0, 0.0)) }
}

fn sun(l: &mut Layer, c: &Graphics, at: &At) -> Result<Option<Behind>, String> {
    l.rays.done[0] = true;
    let slots = c.slots(1);
    let (Some(depth), Some(maps)) = (view_of(&slots, 0), view_of(&slots, 1)) else { return Ok(None) };
    let (of, map) = (maps.resource(), at.targets.colors[0]);
    let Some(d) = of.texture else { return Ok(None) };
    l.rays.of_sun = SHADOWS.load(Relaxed).then_some((of.serial, d));
    // (Nothing was drawn into the maps: the sun has no part in it, and the engine's own say so.)
    let ready = l.rays.shadows && l.rays.into > 0 && l.rays.maps.as_ref().is_some_and(|m| m.0 == of.serial);
    let (Some(own), Some(to), true) = (second(l), map, ready) else { return Ok(None) };
    let (Some(camera), Some(cascades)) = (block(l, at.vertex, at.pixel, 0), block(l, at.vertex, at.pixel, 5)) else { return Ok(None) };
    (l.rays.camera, l.rays.sun) = (Some(camera), Some(cascades));
    if !l.rays.drawn && !l.between.on() {
        // (The engine's own maps are done: what of them rays don't know goes into the second set now.)
        let with = std::mem::take(&mut l.rays.spare);
        let mut log = l.rec.take_log(with);
        l.rays.unknown = (0..log.draws.len() as u32).collect();
        self::maps(l, &log, &mut |_, _| {});
        log.clear();
        l.rays.spare = log;
    }
    // The second set for the first.
    let entry = at.pixel.shader().table.iter().find(|e| e.slot == 1 && matches!(e.kind, EntryKind::Texture(..))).ok_or("no maps in the sun's lookup")?;
    let n = maps.number_of(entry.kind, own)?;
    let w = word(at.pixel, 1).ok_or("no maps in the sun's lookup")?;
    tell(&mut l.words, w, n);
    l.uses.retain(|u| !std::ptr::eq(u.resource, of));
    l.uses.push(Uses { resource: own, mip: 0, mips: 1, writes: false, apart: false });
    let (depth_of, depth_at) = (depth.resource(), number(&l.words, word(at.pixel, 0).ok_or("no depth in the sun's lookup")?));
    let [w, h, _] = depth_of.texture.ok_or("a depth that is a buffer")?.size(0);
    let size = (w, h);
    let (shift, frame, channels) = (jitter(l, size), l.rays.of.clone().ok_or("no frame")?, at.channels);
    let work: Each = Arc::new(move |run, c: &mut Commands| {
        let want = |w: &Work, t: &Told| w.want(t, size, shift, depth_at, 0, 1);
        WORK.lock().run(c, &frame, run, Kind::Shadows, &want, &mut |w, c| w.light()?.put(c, to.view, size, channels));
    });
    Ok(Some(Behind { uses: [(depth_of, depth_of.read_access()), (to.resource, Access::Color)], work }))
}

fn occlusion(l: &mut Layer, c: &Graphics, at: &At) -> Result<(), String> {
    l.rays.done[1] = true;
    let slots = c.slots(1);
    let (Some(depth), Some(normals), Some(engines)) = (view_of(&slots, 8), view_of(&slots, 1), view_of(&slots, 7)) else { return Ok(()) };
    if l.rays.camera.is_none() {
        return Ok(());
    }
    let [w, h, _] = depth.resource().texture.ok_or("a depth that is a buffer")?.size(0);
    let (size, every) = ((w, h), l.rays.occlusion);
    let mine = (w.div_ceil(every), h.div_ceil(every));
    // Ours, for the step to look at.
    const R16: u8 = 54;
    let d = TextureDesc { kind: gpu::ImageKind::D2, format: gpu::Format(R16), width: mine.0, height: mine.1, depth: 1, layers: 1, mips: 1, samples: 1, bind: bind::SHADER | bind::UNORDERED, cube: false };
    if l.rays.result.as_ref().is_none_or(|r| r.texture != Some(d)) {
        let new = device().texture(d, None)?;
        device().bury(l.rays.result.replace(new));
    }
    // SAFETY: buried before it goes.
    let own: &'static Resource = unsafe { &*Arc::as_ptr(l.rays.result.as_ref().ok_or("no image")?) };
    let key = |usage: u32| ViewKey { kind: gpu::ViewKind::D2, format: d.format, mip: 0, mips: 1, layer: 0, layers: 1, usage: usage as u8, swizzle: gpu::IDENTITY };
    let (read, write) = (own.view(device().gpu, &key(gpu::usage::SAMPLED))?.sampled, own.view(device().gpu, &key(gpu::usage::STORAGE))?.storage);
    let at_of = |slot: u8| word(at.pixel, slot).ok_or("a step without its images");
    let (w8, w1, w7) = (at_of(8)?, at_of(1)?, at_of(7)?);
    let (depth_at, normals_at, engines_at) = (number(&l.words, w8), number(&l.words, w1), number(&l.words, w7));
    let uses = [(depth.resource(), depth.resource().read_access()), (normals.resource(), Access::Read), (engines.resource(), Access::Read), (own, Access::Storage)];
    let (shift, frame) = (jitter(l, size), l.rays.of.clone().ok_or("no frame")?);
    let work: Each = Arc::new(move |run, c: &mut Commands| {
        let want = |w: &Work, t: &Told| w.want(t, size, shift, depth_at, normals_at, every);
        WORK.lock().run(c, &frame, run, Kind::Occlusion, &want, &mut |w, c| {
            w.light()?.mix(c, write, mine, engines_at, f32::from_bits(POWER.load(Relaxed)));
            Ok(())
        });
    });
    l.rec.each(&uses, work);
    tell(&mut l.words, w7, read);
    let of = engines.resource();
    l.uses.retain(|u| !std::ptr::eq(u.resource, of));
    l.uses.push(Uses { resource: own, mip: 0, mips: 1, writes: false, apart: false });
    Ok(())
}

/// The frame is about to be handed over: what its rays are told. `anew`: of a frame with pictures between, where a block's numbers are for the picture (the number of its copy, whether it was the scene's), and
/// where the corners of something that moved are.
pub fn over(l: &mut Layer, anew: Option<Anew>) {
    LIST.store(ASKED.swap(false, Relaxed), Relaxed);
    let s = &mut l.rays;
    let Some(f) = s.of.as_ref().filter(|_| s.on) else { return };
    let to = |b: &(Bound, u32), scene: bool| -> u64 {
        let b = anew.as_ref().and_then(|a| (a.block)(b.1, scene)).unwrap_or(b.0);
        b.get().map_or(0, |x| x.address + b.offset as u64)
    };
    let mut t = f.told.lock();
    t.casters.clear();
    t.casters.reserve(s.list.len());
    for x in &s.list {
        let corners = if x.model.is_some() { x.corners } else { anew.as_ref().and_then(|a| (a.corners)(x.corners.of)).map_or(x.corners, |of| Piece { of, offset: 0, size: x.corners.size }) };
        let (first, room) = if x.joined.is_some() { (0, x.corners.size / STEP) } else { (x.base as u64 * STEP as u64, (x.corners.size / STEP).saturating_sub(x.base)) };
        let joined = x.joined.as_ref().map(|(a, m)| Joined { list: a.at() + x.base as u64 * 4, entries: (a.size / 4).saturating_sub(x.base), matrices: m.at(), most: m.size / 64 });
        let mesh = Mesh { corners: corners.at() + first, step: STEP, room, indices: x.indices, wide: x.wide, count: x.count, joined };
        let place = to(&x.block, x.of_scene);
        if mesh.good() && place != 0 && joined.is_none_or(|j| j.entries > 0 && j.most > 0) {
            t.casters.push(Caster { mesh, model: x.model.clone(), place: place + PLACE as u64 });
        }
    }
    t.camera = s.camera.as_ref().map_or(0, |b| to(b, true));
    t.sun = s.sun.as_ref().map_or(0, |b| to(b, true));
}
/// Where what stands for the engine's own is, in a frame with pictures between.
pub struct Anew<'a> {
    pub block: &'a dyn Fn(u32, bool) -> Option<Bound>,
    pub corners: &'a dyn Fn(&'static Resource) -> Option<&'static Resource>,
}

// --- While the commands are made ----------------------------------------------------------------------------------------------------------

/// The port's own programs for rays, made ahead where the card has rays (`prepare`).
pub fn ready_programs() -> Result<(), String> {
    let g = device().gpu;
    if g.caps.rays {
        (Scene::new(g)?, Light::new(g)?);
    }
    Ok(())
}

/// What makes the rays, on the thread that hands recordings over, one after another.
struct Work {
    scene: Option<Scene>,
    light: Option<Light>,
    /// Nobody asks for rays any more: what is held goes.
    off: bool,
    /// The picture at hand: its frame, its run, what its rays are asked of.
    of: (u64, u32),
    built: Option<Built>,
    /// The step made last, to know one that is made once more.
    last: (u64, u32, Option<Kind>),
    /// Recordings that weren't sent, so far.
    lost: u64,
    told: Option<std::time::Instant>,
    cpu: std::time::Duration,
    pictures: u32,
    casters: usize,
}
static WORK: Mutex<Work> = Mutex::new(Work { scene: None, light: None, off: false, of: (0, 0), built: None, last: (0, 0, None), lost: 0, told: None, cpu: std::time::Duration::ZERO, pictures: 0, casters: 0 });

type Wants<'a> = &'a dyn Fn(&Work, &Told) -> Want;
type Puts<'a> = &'a mut dyn FnMut(&mut Work, &mut Commands) -> Result<(), String>;

fn fail(e: &str) {
    if !FAILED.swap(true, Relaxed) {
        crate::error!("native: rays stop: {e}");
    }
}

impl Work {
    fn light(&mut self) -> Result<&mut Light, String> {
        self.light.as_mut().ok_or_else(|| "no light".into())
    }

    fn want(&self, t: &Told, size: (u32, u32), shift: (f32, f32), depth: u32, normals: u32, every: u32) -> Want {
        let f = |x: &AtomicU32| f32::from_bits(x.load(Relaxed));
        // (Of the camera's block: from the world to the view +0x50, from there to the picture +0x90, where it is +0x150. Of the sun's: from the world to its first map +0, how far each reaches +0x200, how many +0x240.)
        let sun = |by: u64| if t.sun != 0 { t.sun + by } else { 0 };
        let seen = Seen { to_view: t.camera + 0x50, to_picture: t.camera + 0x90, at: t.camera + 0x150, to_light: sun(0), reaches: sun(0x200), maps: sun(0x240), shift };
        Want { size, seen, depth, normals, none: 1.0, every, rays: match MANY.load(Relaxed) { 0 => 2 * every, n => n.min(64) }, reach: f(&REACH), width: (f(&WIDTH) * 0.5).to_radians().sin(), far: f(&FAR) }
    }

    /// The rays of one kind for run `run` of a frame's recording; `put` puts what they found where it belongs.
    fn run(&mut self, c: &mut Commands, f: &Frame, run: u32, kind: Kind, want: Wants, put: Puts) {
        let t = std::time::Instant::now();
        if let Err(e) = self.picture(c, f, run, kind, want, put) {
            fail(&e);
        }
        self.cpu += t.elapsed();
    }

    fn picture(&mut self, c: &mut Commands, f: &Frame, run: u32, kind: Kind, want: Wants, put: Puts) -> Result<(), String> {
        if self.off {
            (self.scene, self.light, self.built, self.off) = (None, None, None, false);
        }
        let g = device().gpu;
        let lost = device().lost_recordings();
        if self.lost != lost {
            // (What a recording sorted that never went to the card isn't there.)
            self.lost = lost;
            LIFE.fetch_add(1, Relaxed);
        }
        if self.scene.is_none() {
            self.scene = Some(Scene::new(g)?);
            self.light = Some(Light::new(g)?);
        }
        let t = f.told.lock();
        if t.camera == 0 {
            return Ok(());
        }
        let want = want(self, &t);
        let (Some(scene), Some(light)) = (&mut self.scene, &mut self.light) else { return Ok(()) };
        // (The driver had no memory for it the first time.)
        if self.last == (f.number, run, Some(kind)) {
            scene.undo();
            self.of = (0, 0);
        }
        self.last = (f.number, run, Some(kind));
        if self.of != (f.number, run) {
            self.of = (f.number, run);
            self.pictures += 1;
            self.casters = t.casters.len();
            c.everything();
            light.begin(c, want.size, &want.seen);
            let life = LIFE.load(Relaxed);
            self.built = light.timed(c, 0, |_, c| scene.build(c, &t.casters, life))?;
        }
        drop(t);
        let Some(b) = self.built else { return Ok(()) };
        light.checks = CHECK.load(Relaxed);
        light.trace(c, &b, kind, &want)?;
        put(self, c)?;
        self.tell();
        Ok(())
    }

    fn tell(&mut self) {
        if self.told.is_some_and(|t| t.elapsed().as_secs() < 5) {
            return;
        }
        if let (Some(s), Some(l), Some(b)) = (&self.scene, &self.light, &self.built) {
            let t = l.times;
            crate::info!(
                "native: rays: {} places of {} things ({} thousand triangles move in themselves; {} meshes to come); {} MiB kept; of the card {:.2} ms for triangles, shadows {:.2} + {:.2}, occlusion {:.2} + {:.2}; {:.0} us to record",
                b.places, self.casters, b.moving / 1000, b.missing, s.bytes >> 20, t.trees, t.shadows[0], t.shadows[1], t.occlusion[0], t.occlusion[1], self.cpu.as_secs_f64() * 1e6 / self.pictures.max(1) as f64
            );
        }
        (self.told, self.cpu, self.pictures) = (Some(std::time::Instant::now()), Default::default(), 0);
    }
}

/// `native rays ...`: shadows on|off, occlusion on|half|off, check on|off, list, reach METRES, many N, width DEGREES, far METRES, power N.
pub fn control(l: &[&str]) {
    let f = |i: usize| l.get(i).and_then(|v| v.parse::<f32>().ok());
    match (l.first().copied(), l.get(1).copied()) {
        (Some("shadows"), v) => SHADOWS.store(v != Some("off"), Relaxed),
        (Some("occlusion"), v) => OCCLUSION.store(if v == Some("off") { 0 } else { 1 + (v == Some("half")) as u32 }, Relaxed),
        (Some("check"), v) => CHECK.store(v != Some("off"), Relaxed),
        (Some("list"), _) => ASKED.store(true, Relaxed),
        (Some("reach"), _) => REACH.store(f(1).unwrap_or(1.2).to_bits(), Relaxed),
        (Some("many"), _) => MANY.store(f(1).unwrap_or(0.0) as u32, Relaxed),
        (Some("width"), _) => WIDTH.store(f(1).unwrap_or(0.6).to_bits(), Relaxed),
        (Some("power"), _) => POWER.store(f(1).unwrap_or(1.3).to_bits(), Relaxed),
        (Some("far"), _) => FAR.store(f(1).unwrap_or(800.0).to_bits(), Relaxed),
        _ => crate::warn!("native: rays shadows|occlusion|check|reach|many|width|far|power ..."),
    }
}
