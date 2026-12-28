//! The engine's graphics layer, its Direct3D 11 in all but name, function by function into our recorder. Its contexts hold what is
//! bound; a draw or dispatch reads that as it is at that moment, so nothing has to be followed call by call.
//!
//! Only the functions that make and forget objects and copy constants are still the game's: nothing writes the PS4's commands.

use super::js::{Compute, Dimension, Graphics, Obj, Slots};
use super::patch::{inside, own, rd, within, wr};
use super::known::{self, Few, Input, Known, Table};
use super::things::{self, Coded, Held, Shown, Sums, What};
use crate::hle::libs::videoout;
use super::{between, device, finishing, flow, frames, js, look, rays, told, upscaling, usable};
use frame::{Bound, BufferDesc, Cpu, Draw, Keep, Program, Recorder, Resource, Targets, Uses, VERTICES, bind};
use gpu::{Format, Region, View};
use parking_lot::Mutex;
use shaders::{EntryKind, FIXED_SAMPLERS, region};
use smallvec::SmallVec;
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering::*;

own! {
    create_buffer(also): 0x146ddd0, fn(u64, u64, u64, u64) -> u64, create_buffer;
    create_texture_1d(also): 0x1477740, fn(u64, u64, u64, u64) -> u64, create_texture_1d;
    create_texture_2d(also): 0x1477370, fn(u64, u64, u64, u64) -> u64, create_texture_2d;
    create_texture_3d(also): 0x1476850, fn(u64, u64, u64, u64) -> u64, create_texture_3d;
    create_texture_from_file(also): 0x1495f20, fn(u64, u64, u64, u64, u32) -> u64, create_texture_from_file;
    create_compute_program(also): 0x1473890, fn(u64, u64, u64, u64) -> u64, create_compute_program;
    create_pixel_program(also): 0x1490440, fn(u64, u64, u64, u64) -> u64, create_pixel_program;
    create_vertex_program(also): 0x149b400, fn(u64, u64, u64, u64) -> u64, create_vertex_program;
    load_texture(also): 0xc982e0, fn(u64, u64, u64) -> u64, load_texture;
    load_buffer(also): 0xe20000, fn(u64, u64, u64), load_buffer;
    destroyed(also): 0x14785d0, fn(u64), destroyed;

    draw: 0x1488220, fn(u64, u32, u32), draw;
    draw_indexed: 0x148e080, fn(u64, u32, u32, u32, u32), draw_indexed;
    draw_instanced: 0x148e1d0, fn(u64, u32, u32, u32, u32), draw_instanced;
    draw_indirect: 0x148e340, fn(u64, u64, u32), draw_indirect;
    draw_batch(also): 0xc71680, fn(u64, u64, u64, u64, u64, u64, u64, u64, u64), draw_batch;
    clear_target: 0x1483380, fn(u64, u64, u64), clear_target;
    clear_depth: 0x14860c0, fn(u64, u64, u32, u32, f32), clear_depth;

    dispatch_wait: 0x1479810, fn(u64, u32, u32, u32), dispatch_wait;
    dispatch: 0x147e340, fn(u64, u32, u32, u32), dispatch;
    dispatch_indirect: 0x148dec0, fn(u64, u64, u32), dispatch_indirect;
    async_dispatch_wait: 0x146f5f0, fn(u64, u32, u32, u32), async_dispatch_wait;
    async_dispatch: 0x14711c0, fn(u64, u32, u32, u32), async_dispatch;
    copy_count: 0x147e770, fn(u64, u64, u64, u64), copy_count;
    async_copy_count: 0x1471530, fn(u64, u64, u64), async_copy_count;

    copy_part: 0x147eb00, fn(u64, u64, u32, u64, u32), copy_part;
    async_copy: 0x14717c0, fn(u64, u64, u64), async_copy;
    copy_depth: 0x148e800, fn(u64, u64, u64), copy_depth;
    copy_bytes: 0x1480b70, fn(u64, u64, u64, u32), copy_bytes;
    async_copy_bytes: 0x1473340, fn(u64, u64, u64, u32), async_copy_bytes;
    map: 0x147f990, fn(u64, u64, u32, u32, u32, u32, u64) -> u64, map;
    async_map(also): 0x1473600, fn(u64, u64), async_map;
    compute_map(also): 0x1471ce0, fn(u64, u64, u32, u32, u32, u64) -> u64, compute_map;
    compute_map_sized(also): 0x1471e00, fn(u64, u64, u32, u32, u32, u32, u64) -> u64, compute_map_sized;
    wait_for_compute: 0x1473180, fn(u64), wait_for_compute;
    update(also): 0x1480f90, fn(u64, u64, u32, u64, u64), update;
    upload: 0xc458b0, fn(u64, u64, u64, u32), upload;

    present: 0xc4dfa0, fn(u64, u64), present;

    before_frame(also): 0xc49540, fn(u64, u64, u32), before_frame;
    take_back(also): 0xc4c570, fn(u64, u64), take_back;
    copy_whole(also): 0x147e860, fn(u64, u64, u64), copy_whole;
    create_unordered_view(also): 0x14999e0, fn(u64, u64, u64) -> u64, create_unordered_view;
    create_shader_view(also): 0x1493620, fn(u64, u64, u64) -> u64, create_shader_view;
    prepare_draw: 0x1488580, fn(u64, u32, u32) -> u64, prepare_draw;
    commit_draw: 0x14a4ab0, fn(u64), commit_draw;
    decompress: 0x147c680, fn(u64, u64), decompress;
    flush: 0x147b920, fn(u64, u32), flush;
    wait_work: 0x147e510, fn(u64), wait_work;
    async_wait_work: 0x14712d0, fn(u64), async_wait_work;
    wait_resource: 0x1479db0, fn(u64, u64), wait_resource;
    wait_fence: 0x1480e20, fn(u64, u64), wait_fence;
    async_wait_fence: 0x1472050, fn(u64, u64), async_wait_fence;
    submit_compute: 0x1472ed0, fn(u64, u64), submit_compute;
    set_up_view(also): 0x1491080, fn(u64) -> u64, set_up_view;
}

/// Where the engine keeps its device.
const DEVICE: u64 = 0x5b03558;
/// Contents that nobody writes but the recording.
const KEEP: u32 = u32::MAX;

/// A recording under way: the frame, or (1) the compute work the engine does outside of one, on other threads at the same time.
pub struct Layer {
    pub rec: Recorder,
    /// Which of the two.
    lane: usize,
    /// Counts frames, from 1.
    pub frame: u64,
    /// The number what is recorded now will have (`frames`). Pieces of its memory are its own.
    number: u64,
    /// Something recorded now is read by the processor.
    pub read_back: bool,
    pub(super) words: [u32; 32],
    /// Of the draw or dispatch at hand, with the numbers of their copies (`between::State::copied`).
    pub(super) constants: Vec<Bound>,
    pub(super) copies: Vec<u32>,
    /// What programs' slots and draws' buffers came to (`known`).
    known: Table<Known>,
    inputs: Table<Input>,
    programs: Few<&'static Coded, 512>,
    layouts: Few<&'static things::Laid, 128>,
    /// The targets and the states bound last, by their addresses.
    targets: Aimed,
    states: Stood,
    /// Buffers of constants, by their address.
    blocks: Vec<Block>,
    /// Of those the engine asked for memory to write to: where, the version that was for, the object's own number.
    mapped: HashMap<u64, (u64, u64, u64)>,
    pub(super) uses: Vec<Uses>,
    /// What is recorded, line by line, while a trace runs.
    pub trace: Option<Vec<String>>,
    /// Names of what the draw or dispatch at hand reads, for its line.
    read: String,
    said: HashMap<String, u32>,
    pub counts: Counts,
    pub upscaling: upscaling::State,
    pub finishing: finishing::State,
    pub between: between::State,
    pub rays: rays::State,
    /// The dispatch at hand is one the engine waits for at once.
    waits: bool,
    /// The number of what it does without a wait in between: that needs no order for what it writes (`Recorder::beside_each_other`). What one writes and another reads is always in order by itself.
    batch: u32,
    sums: OwnSums,
}

/// Buffers of ours in place of the one the engine adds its cloth's normals up in (`Layer::own_sums`).
#[derive(Default)]
struct OwnSums {
    /// By their size: all there are, and how many the frame has taken.
    l: HashMap<u32, (Vec<Arc<Resource>>, usize)>,
    frame: u64,
    /// The engine's, and what stands for it now.
    now: Option<(&'static Resource, &'static Resource)>,
}

/// A buffer of constants as it is now (`Layer::constant`), by the number of ours for it. The engine has one for nearly each thing it draws, some thousands in a frame.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Block {
    /// The object's own number.
    serial: u64,
    /// The version of its contents and the recording they were copied for, where that is, its number among what is noted for the pictures between (`between`), 0: none.
    version: u64,
    number: u64,
    at: Bound,
    noted: u32,
    size: u32,
    /// Where they were copied from, and the number of the copy.
    from: u64,
    copy: u32,
}
/// How far apart the engine's objects for them lie.
const ROW: u64 = 0x320;
impl Block {
    const NONE: Block = Block { serial: 0, version: 0, number: 0, at: Bound::NONE, noted: 0, size: 0, from: 0, copy: 0 };
}

/// The targets bound last.
struct Aimed {
    of: [u64; 9],
    now: u64,
    targets: Targets,
    name: u64,
    /// Whether depth and stencil are only tested.
    keeps: (bool, bool),
}
/// The states bound last: raster, blending, depth.
struct Stood {
    of: [u64; 3],
    now: u64,
    raster: gpu::RasterState,
    wireframe: bool,
    clamp_depth: bool,
    blend: Option<&'static ([gpu::Blend; 8], bool)>,
}

/// Since the start: draws and dispatches recorded, buffers written by the processor.
#[derive(Default, Clone, Copy)]
pub struct Counts {
    pub draws: u64,
    pub dispatches: u64,
    pub maps: u64,
    pub map_bytes: u64,
    pub copies: u64,
    /// Programs whose slots were remembered, and those looked up.
    pub looks: (u64, u64),
}

impl Counts {
    /// Those of both recordings.
    pub fn and(&self, o: &Counts) -> Counts {
        Counts { draws: self.draws + o.draws, dispatches: self.dispatches + o.dispatches, maps: self.maps + o.maps, map_bytes: self.map_bytes + o.map_bytes, copies: self.copies + o.copies, looks: (self.looks.0 + o.looks.0, self.looks.1 + o.looks.1) }
    }
}

static LAYERS: [Mutex<Option<Layer>>; 2] = [const { Mutex::new(None) }; 2];

/// Which recording a context of the engine's goes to.
fn lane(context: u64) -> usize {
    // SAFETY: the engine's device, and the context it keeps for work outside of frames.
    (context == unsafe { rd::<u64>(rd::<u64>(super::patch::base() + DEVICE) + OUTSIDE) }) as usize
}
const OUTSIDE: u64 = 0x30258;

pub fn begin(lane: usize, rec: Recorder) {
    *LAYERS[lane].lock() = Some(Layer {
        rec,
        lane,
        frame: 1,
        number: if lane == 0 { 1 } else { 1 | frames::BESIDE },
        read_back: false,
        words: [0; 32],
        constants: Vec::new(),
        copies: Vec::new(),
        known: Table::new(if lane == 0 { 8192 } else { 512 }),
        inputs: Table::new(if lane == 0 { 8192 } else { 64 }),
        programs: Few::new(),
        layouts: Few::new(),
        targets: Aimed { of: [0; 9], now: 0, targets: Targets::default(), name: 0, keeps: (false, false) },
        states: Stood { of: [0; 3], now: 0, raster: things::plain(), wireframe: false, clamp_depth: false, blend: None },
        blocks: vec![Block::NONE; 1 << 14],
        mapped: HashMap::new(),
        uses: Vec::new(),
        trace: None,
        read: String::new(),
        said: HashMap::new(),
        counts: Counts::default(),
        upscaling: Default::default(),
        finishing: Default::default(),
        between: Default::default(),
        rays: Default::default(),
        waits: false,
        batch: 1,
        sums: Default::default(),
    });
}

pub fn with<R>(f: impl FnOnce(&mut Layer) -> R) -> Option<R> {
    LAYERS[0].lock().as_mut().map(f)
}
/// The same for the work outside of frames.
pub fn with_beside<R>(f: impl FnOnce(&mut Layer) -> R) -> Option<R> {
    LAYERS[1].lock().as_mut().map(f)
}

/// What `Layer::look` finds: the program's form, what of it may have moved, what the processor writes whenever it likes.
type Looked = (&'static Arc<Program>, SmallVec<[known::Read; 1]>, SmallVec<[&'static Resource; 1]>);
/// What `Layer::input` finds: the buffers and how many, the indices and whether they have 32 bits, the layout.
type Given = ([Bound; VERTICES], usize, Option<(Bound, bool)>, Option<*const Arc<gpu::VertexLayout>>);

enum Amount {
    Plain { count: u32, instances: u32, first: u32 },
    Indexed { count: u32, instances: u32, first: u32, base: u32 },
    Indirect { buffer: Obj, offset: u32 },
}

/// The object in a slot.
#[inline]
fn bound(at: u64, slot: u8) -> Option<Obj> {
    // SAFETY: a slot of one of the engine's contexts.
    let a: u64 = unsafe { rd(at + slot as u64 * 8) };
    (a != 0).then_some(Obj(a))
}

fn shown(at: u64, slot: u8) -> Result<&'static Shown, String> {
    let o = bound(at, slot).ok_or_else(|| format!("nothing bound to slot {slot}"))?;
    things::shown_of(o).ok_or_else(|| format!("a view in slot {slot} that can't be had"))
}

fn held(o: Obj) -> Result<&'static Held, String> {
    match &things::of(o).what {
        What::Resource(h) => Ok(h),
        _ => Err("a resource that can't be had".into()),
    }
}

fn coded(o: Obj) -> Result<&'static Coded, String> {
    match &things::of(o).what {
        What::Program(c) if c.program.usable() => Ok(c),
        What::Program(c) => Err(format!("{} can't be had", c.program.name)),
        _ => Err("a program that can't be had".into()),
    }
}

impl Layer {
    /// Something that doesn't go as it should: said a few times per kind.
    pub fn say(&mut self, what: String) {
        let n = self.said.get(&what).copied().unwrap_or(0) + 1;
        if matches!(n, 1 | 100 | 10000) {
            super::log(1, &format!("{what} ({n} times, frame {})", self.frame));
        }
        self.said.insert(what, n);
    }

    /// Hands what is recorded so far over, to be run. Returns its number.
    pub fn hand_over(&mut self, after: Option<frames::After>) -> u64 {
        self.hand_over_as(after, |_| {})
    }
    /// Hands over what is recorded so far, to be run several times (`frames::send_often`). Returns its number.
    pub fn hand_over_often(&mut self, often: frames::Often, change: impl FnOnce(&mut frame::Tape)) -> u64 {
        self.rec.close();
        let mut tape = self.rec.finish();
        (tape.frame, tape.given) = (super::latency::recorded(), Some(std::time::Instant::now()));
        change(&mut tape);
        let n = frames::send_often(tape, often);
        debug_assert_eq!(n, self.number);
        self.number = n + 1;
        self.read_back = false;
        n
    }
    /// The same; `change` has the recording before it goes.
    pub fn hand_over_as(&mut self, after: Option<frames::After>, change: impl FnOnce(&mut frame::Tape)) -> u64 {
        let mut tape = self.rec.finish();
        (tape.frame, tape.given) = (super::latency::recorded(), Some(std::time::Instant::now()));
        change(&mut tape);
        let n = frames::send(self.lane != 0, tape, after);
        debug_assert_eq!(n, self.number);
        self.number = n + 1;
        self.read_back = false;
        n
    }

    /// The lines of the trace under way, and a new one if more frames are to be traced.
    pub fn next_trace(&mut self) -> Option<Vec<String>> {
        let lines = self.trace.take();
        if look::TRACE.load(Relaxed) > 0 {
            look::TRACE.fetch_sub(1, Relaxed);
            self.trace = Some(Vec::new());
        } else if look::FOLLOW.lock().is_some() {
            self.trace = Some(Vec::new());
        }
        lines
    }

    /// Where what is written to a resource goes: of one the processor reads, to the buffer for this recording's contents.
    fn target(&mut self, h: &'static Held) -> Option<&'static Resource> {
        match &h.reads {
            Some(r) => {
                self.read_back = true;
                // (Of a frame that is written down the last recording does it.)
                Some(r.to_write(self.number + self.between.ahead()))
            }
            None => h.get(),
        }
    }

    fn note(&mut self, line: impl FnOnce(&Layer) -> String) {
        if self.trace.is_some() {
            let l = line(self);
            self.trace.as_mut().expect("a trace").push(l);
        }
    }

    /// The contents of a buffer of constants as they are now, copied once for each content and recording. `told`: with numbers in it that count by the frame. `knows`: it has something of the
    /// camera or of places. Returns the number of the copy too, 0: it is none.
    fn constant(&mut self, o: Obj, told: Option<&'static told::Block>, knows: Option<between::Knows>) -> Result<(Bound, u32), String> {
        let serial = o.serial();
        let mut i = things::number(o) as usize;
        if self.blocks.get(i).is_none_or(|b| b.serial != serial) {
            let h = held(o)?;
            if let Some(r) = h.get().filter(|_| h.was_written()) {
                self.uses.push(Uses { resource: r, mip: 0, mips: 1, writes: false, apart: false });
                return Ok((Bound::new(r.raw_buffer().ok_or("an image as constants")?, 0, h.desc.width), 0));
            }
            i = things::number(o) as usize;
            if i >= self.blocks.len() {
                self.blocks.resize((i + 1).next_power_of_two(), Block::NONE);
            }
            // (What something else may write is looked at each time.)
            self.blocks[i] = Block { serial: if h.get().is_none() { serial } else { 0 }, size: h.desc.width.min(65536), ..Block::NONE };
        }
        let version = js::version(o);
        if self.blocks[i].number != self.number {
            // (The engine takes these objects from a row, one after the other, that was last used three frames ago: what it and this look at of those a little further on is fetched, their
            // contents too, which are written to the same places again. Where it isn't so nothing is lost.)
            let next = o.0 + 3 * ROW;
            [0, 0x40, 0x140, 0x180].iter().for_each(|line| known::fetch((next + line) as *const u8));
            known::fetch(self.blocks.as_ptr().wrapping_add(i + 3) as *const u8);
            if let Some(n) = self.blocks.get(i + 2) {
                (0..n.size.min(512) as u64).step_by(64).for_each(|line| known::fetch((n.from + line) as *const u8));
            }
        }
        let b = &mut self.blocks[i];
        let size = b.size;
        let copy = b.number != self.number || b.version != version;
        let knows = knows.filter(|_| self.between.notes());
        if copy || knows.is_some() && b.noted == 0 {
            // (Where the engine was told to write them, or its own memory.)
            let mapped = self.mapped.get(&o.0).filter(|m| m.1 == version && m.2 == o.serial()).map_or(0, |m| m.0);
            let from = if mapped != 0 { mapped } else { js::contents(o) } as *const u8;
            // SAFETY: the engine's memory for this buffer, as long as it says.
            let told = unsafe { told.and_then(|t| t.told(from, size as usize)) };
            let from = told.as_ref().map_or(from, |b| b.as_ptr() as *const u8);
            if copy {
                b.from = if mapped != 0 { mapped } else { js::contents(o) };
                // SAFETY: as above.
                b.at = unsafe { self.rec.constants(from, size) }.ok_or("no memory for constants")?;
                (b.number, b.version, b.noted, b.copy) = (self.number, version, 0, self.between.copied());
            }
            if let Some(k) = knows {
                // SAFETY: as above.
                b.noted = unsafe { self.between.told(b.copy, b.at, k, from, size as usize) };
            }
        }
        if knows.is_some() && self.between.writing() {
            self.between.uses(b.noted);
        }
        Ok((b.at, b.copy))
    }
    /// A buffer of constants gets its next contents from `at`, or has got others without another version.
    fn unkeep(&mut self, o: Obj, at: Option<u64>) {
        if let Some(at) = at {
            self.mapped.insert(o.0, (at, js::version(o), o.serial()));
        }
        if let Some(b) = self.blocks.get_mut(things::number(o) as usize) {
            b.number = 0;
        }
    }

    /// Where the engine has the numbers of a block of the draw at hand.
    pub(super) fn contents(&self, c: &Graphics, stage: u64, slot: u8) -> Option<u64> {
        let o = bound(c.slots(stage).constants, slot)?;
        self.blocks.get(things::number(o) as usize).filter(|b| b.serial == o.serial() && b.from != 0).map(|b| b.from)
    }

    /// A program the engine has bound.
    #[inline]
    fn program(&mut self, o: Obj) -> Result<&'static Coded, String> {
        self.programs.of(o, known::now(), |o| {
            let c = coded(o)?;
            things::remember(o);
            Ok(c)
        })
    }

    /// What a stage's slots hold, in the order its program wants it. Returns the form of the program that fits.
    fn gather(&mut self, s: &Slots, coded: &'static Coded) -> Result<&'static Arc<Program>, String> {
        let sum = self.sum(s, coded);
        self.gather_by(s, coded, sum)
    }
    /// The sum its slots are remembered by, which is on its way from memory then. 0: they are to be looked up. (Notes are made of each thing while a trace runs, and by the finishing.)
    #[inline]
    fn sum(&self, s: &Slots, coded: &'static Coded) -> u64 {
        if self.trace.is_some() || self.finishing.holding() {
            return 0;
        }
        let sum = known::sum(s, coded, upscaling::finer_now());
        self.known.fetch(sum);
        sum
    }
    fn gather_by(&mut self, s: &Slots, coded: &'static Coded, sum: u64) -> Result<&'static Arc<Program>, String> {
        let plain = sum != 0;
        let now = known::now();
        let p = match if plain { self.known.find(sum, now) } else { None } {
            Some(k) => {
                self.counts.looks.0 += 1;
                k.tell(&mut self.words);
                self.uses.extend_from_slice(&k.uses);
                if self.between.noting() {
                    k.reads.iter().for_each(|r| self.between.reads(r.0 as usize, r.1, r.2, r.3, r.4));
                }
                let p = k.program;
                if !k.live.is_empty() {
                    let l = k.live.clone();
                    l.iter().try_for_each(|r| self.live(r))?;
                }
                p
            }
            None => {
                let before = self.uses.len();
                let (p, reads, live) = self.look(s, coded)?;
                if plain {
                    self.counts.looks.1 += 1;
                    let shader = p.shader();
                    // (What was looked up may have come to be followed just now.)
                    let k = Known::new(known::now(), p, region(shader.stage).word as usize, shader.table.len().div_ceil(2), &self.words, &self.uses[before..], reads, live);
                    self.known.put(sum, known::now(), k);
                }
                p
            }
        };
        let shader = p.shader();
        for (n, c) in shader.constants.iter().enumerate() {
            if c.slot == shaders::NUMBERS {
                let b = told::block(coded.numbers);
                // SAFETY: a block of our own.
                let at = unsafe { self.rec.constants(b.as_ptr() as *const u8, c.bytes) }.ok_or("no memory for constants")?;
                self.constants.push(at);
                self.copies.push(0);
                continue;
            }
            let o = bound(s.constants, c.slot).ok_or_else(|| format!("{}: no constants in slot {}", p.name, c.slot))?;
            let (told, knows) = coded.blocks.get(n).copied().unwrap_or_default();
            let (at, copy) = self.constant(o, told, knows)?;
            if self.trace.is_some() {
                let h = held(o)?;
                let m = self.mapped.get(&o.0).filter(|m| m.1 == js::version(o) && m.2 == o.serial()).map_or(0, |m| m.0);
                // SAFETY: the engine's memory for this buffer.
                let words = unsafe { std::slice::from_raw_parts(if m != 0 { m } else { js::contents(o) } as *const u32, h.desc.width.min(4096) as usize / 4) };
                let sum = words.iter().fold(0x811C_9DC5u32, |s, w| (s ^ w).wrapping_mul(0x0100_0193));
                self.read += &format!(" b{}={:x}#{sum:08x}", c.slot, o.0);
                // (What the finishing steps are told, whole: 152 numbers.)
                if c.slot == 7 && words.len() == 152 {
                    self.read += &words.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join("").replacen("", "!", 1);
                }
            }
            self.constants.push(at);
            self.copies.push(copy);
        }
        Ok(p)
    }

    /// Looks each of a program's slots up. Returns its form, what of it may have moved, and what the processor writes whenever it likes.
    fn look(&mut self, s: &Slots, coded: &'static Coded) -> Result<Looked, String> {
        let (mut read, mut written) = (0u128, 0u16);
        for e in &coded.program.shader().table {
            match e.kind {
                EntryKind::Buffer if shown(s.resources, e.slot)?.converts(e.stride) => read |= 1 << e.slot,
                EntryKind::RwBuffer if shown(s.writable, e.slot)?.converts(e.stride) => written |= 1 << e.slot,
                _ => {}
            }
        }
        let p = coded.form(read, written);
        if !p.usable() {
            return Err(format!("{} can't be had for what is bound", p.name));
        }
        let shader = p.shader();
        let first = region(shader.stage).word as usize;
        let (mut reads, mut live) = (SmallVec::new(), SmallVec::new());
        for (i, e) in shader.table.iter().enumerate() {
            let wrong = |x: String| format!("{}, slot {}: {x}", p.name, e.slot);
            let n = match e.kind {
                EntryKind::Sampler if e.slot >= FIXED_SAMPLERS => upscaling::numbered(coded.fixed_sampler((e.slot - FIXED_SAMPLERS) as usize, &shader.samplers).map_err(wrong)?),
                EntryKind::Sampler => match bound(s.samplers, e.slot).map(|o| &things::remember(o).what) {
                    Some(What::Sampler(n)) => upscaling::numbered(*n),
                    _ => return Err(wrong("no sampler".into())),
                },
                _ => {
                    let writes = matches!(e.kind, EntryKind::RwTexture(..) | EntryKind::RwBuffer | EntryKind::RwTexels(_) | EntryKind::Counter);
                    let at = if writes { s.writable } else { s.resources };
                    let v = shown(at, e.slot).map_err(wrong)?;
                    things::remember(bound(at, e.slot).expect("something bound"));
                    let r = v.resource();
                    if v.followed() {
                        if v.live {
                            self.live(r)?;
                            live.push(r);
                        }
                        self.uses.push(v.uses(writes));
                    }
                    if self.finishing.holding() {
                        self.finishing.names(2 * first + i, v, e.kind);
                    }
                    if coded.part.may_move(e.slot) && matches!(e.kind, EntryKind::Buffer | EntryKind::Texels(_)) {
                        let format = match (e.kind, v.shows) {
                            (EntryKind::Texels(_), js::Shows::Buffer { format, .. }) => format,
                            _ => 0,
                        };
                        let x = (2 * first + i, e.slot, format, coded.part.particles(), v);
                        if self.between.noting() {
                            self.between.reads(x.0, x.1, x.2, x.3, x.4);
                        }
                        reads.push((x.0 as u8, x.1, x.2, x.3, x.4));
                    }
                    if self.trace.is_some() {
                        self.read += &format!(" {}{}={:x}", if writes { 'u' } else { 't' }, e.slot, r.name.load(Relaxed));
                    }
                    match e.kind {
                        EntryKind::Texture(d, _) => v.sampled(d),
                        EntryKind::RwTexture(d, _) => v.stored(d),
                        EntryKind::Buffer | EntryKind::RwBuffer => v.words(),
                        EntryKind::Texels(_) => v.texels(false),
                        EntryKind::RwTexels(_) => v.texels(true),
                        _ => r.counter.as_ref().map(|c| c.index).ok_or("a count of a buffer that has none".into()),
                    }
                    .map_err(wrong)?
                }
            };
            let w = &mut self.words[first + i / 2];
            *w = if i % 2 == 0 { *w & 0xFFFF_0000 | n } else { *w & 0xFFFF | n << 16 };
        }
        Ok((p, reads, live))
    }

    /// The buffers of a draw's corners and their numbers.
    fn input(&mut self, c: &Graphics, fetched: bool, indexed: bool) -> Result<Given, String> {
        let now = known::now();
        let laid = if fetched {
            let o = c.layout().ok_or("no input layout")?;
            Some(self.layouts.of(o, now, |o| match &things::remember(o).what {
                What::Layout(l) => Ok(l),
                _ => Err("an input layout that can't be had".into()),
            })?)
        } else {
            None
        };
        let mut sum = known::mix(laid.map_or(0, |l| l as *const _ as u64), indexed as u64);
        for slot in laid.iter().flat_map(|l| &l.slots) {
            let (o, stride, offset) = c.vertices(*slot as u64).map_or((0, 0, 0), |v| (v.0.0, v.1, v.2));
            sum = known::mix(known::mix(sum, o), (stride as u64) << 32 | offset as u64);
        }
        if indexed {
            let (o, wide, offset) = c.indices().ok_or("no indices")?;
            sum = known::mix(known::mix(sum, o.0), (wide as u64) << 32 | offset as u64);
        }
        let sum = sum | 1;
        if let Some(i) = self.inputs.find(sum, now) {
            self.uses.extend_from_slice(&i.uses);
            return Ok((i.buffers, i.count as usize, i.indices, i.layout.as_ref().map(|l| l as *const _)));
        }
        let before = self.uses.len();
        let mut buffers = [Bound::NONE; VERTICES];
        let (mut n, mut layout) = (0, None);
        if let Some(l) = laid {
            let mut strides = [0u32; VERTICES];
            for (i, slot) in l.slots.iter().enumerate() {
                let Some((o, stride, offset)) = c.vertices(*slot as u64) else { continue };
                things::remember(o);
                let h = held(o)?;
                h.first_used()?;
                let r = h.get().ok_or("constants as vertices")?;
                let b = r.raw_buffer().ok_or("an image as vertices")?;
                strides[i] = stride;
                buffers[i] = Bound::new(b, offset, (b.size as u32).saturating_sub(offset));
                if r.followed() {
                    self.uses.push(Uses { resource: r, mip: 0, mips: 1, writes: false, apart: false });
                }
            }
            n = l.slots.len();
            layout = Some(l.with(&strides));
        }
        let mut indices = None;
        if indexed {
            let (o, wide, offset) = c.indices().ok_or("no indices")?;
            things::remember(o);
            let h = held(o)?;
            h.first_used()?;
            let r = h.get().ok_or("constants as indices")?;
            let b = r.raw_buffer().ok_or("an image as indices")?;
            if offset != 0 {
                self.say(format!("indices from byte {offset}"));
            }
            indices = Some((Bound::new(b, offset, (b.size as u32).saturating_sub(offset)), wide));
            if r.followed() {
                self.uses.push(Uses { resource: r, mip: 0, mips: 1, writes: false, apart: false });
            }
        }
        let now = known::now();
        self.inputs.put(sum, now, Input::new(now, buffers, n, indices, layout, &self.uses[before..]));
        let layout = self.inputs.find(sum, now).and_then(|i| i.layout.as_ref()).map(|l| l as *const _);
        Ok((buffers, n, indices, layout))
    }

    /// The targets the engine has bound (`self.targets`).
    fn aim(&mut self, c: &Graphics) -> Result<(), String> {
        let mut of = [0u64; 9];
        for (i, o) in c.targets().into_iter().chain([c.depth_target()]).enumerate() {
            of[i] = o.map_or(0, |o| o.0);
        }
        let now = known::now();
        if self.targets.of == of && self.targets.now == now {
            return Ok(());
        }
        let mut a = Aimed { of, now, targets: Targets::default(), name: 1, keeps: (false, false) };
        for (i, o) in of.iter().enumerate().filter(|o| *o.1 != 0) {
            let What::Target(t, depth, stencil) = &things::remember(Obj(*o)).what else { return Err("a target that can't be had".into()) };
            if i < 8 {
                a.targets.colors[i] = Some(*t);
            } else {
                a.targets.depth = Some(*t);
                a.keeps = (*depth, *stencil);
            }
            a.name = (a.name ^ (t.view as *const View as u64) ^ (i as u64) << 56).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(31);
        }
        a.now = known::now();
        self.targets = a;
        Ok(())
    }

    /// The states the engine has bound (`self.states`).
    fn stand(&mut self, c: &Graphics) -> Result<(), String> {
        // SAFETY: the engine's pointer to its device.
        let [raster, blend, depth] = js::defaults(unsafe { rd(super::patch::base() + DEVICE) });
        let of = [c.raster().unwrap_or(raster).0, c.blend().unwrap_or(blend).0, c.depth().unwrap_or(depth).0];
        let now = known::now();
        if self.states.of == of && self.states.now == now {
            return Ok(());
        }
        let [r, b, d] = of.map(|o| &things::remember(Obj(o)).what);
        let (What::Raster(raster, wireframe, clamp_depth), What::Blend(blend), What::Depth(depth)) = (r, b, d) else { return Err("a state that can't be had".into()) };
        let raster = gpu::RasterState { cull_front: raster.cull_front, cull_back: raster.cull_back, front_ccw: raster.front_ccw, ..*depth };
        self.states = Stood { of, now: known::now(), raster, wireframe: *wireframe, clamp_depth: *clamp_depth, blend: Some(blend) };
        Ok(())
    }

    /// A buffer the processor writes whenever it likes: what it holds when the frame is handed over, for everything that reads it
    /// in this recording.
    fn live(&mut self, r: &'static Resource) -> Result<(), String> {
        let Some((h, 0)) = things::at(r.name.load(Relaxed)) else { return Ok(()) };
        let Some(seen) = h.live.as_ref().map(|l| &l[self.lane]) else { return Ok(()) };
        if seen.load(Relaxed) == things::TOLD {
            return Ok(());
        }
        let bytes = h.live_bytes.load(Relaxed).min(h.desc.width).next_multiple_of(4);
        if seen.swap(self.number, Relaxed) != self.number && bytes != 0 {
            let p = self.rec.memory(bytes, 16).ok_or("no memory for contents")?;
            // SAFETY: the buffer's own memory, which the engine keeps beyond the frame.
            unsafe { self.rec.late(h.memory as *const u8, &p) };
            self.rec.fill_buffer(r, 0, p.at);
        }
        Ok(())
    }

    fn fresh(&mut self) {
        self.constants.clear();
        self.copies.clear();
        self.uses.clear();
        self.read.clear();
    }

    fn draw(&mut self, c: Graphics, amount: Amount) -> Result<(), String> {
        if !upscaling::begun(self) {
            if let Some((motion, depth)) = surfaces(&c) {
                upscaling::surfaces(self, motion, depth, &c.slots(0));
                if self.between.on() {
                    between::scene_begins(self);
                }
            }
        }
        self.fresh();
        // (Into a shadow map, before the scene.)
        let map = if self.between.on() && !self.between.writing() && c.targets().iter().all(|t| t.is_none()) {
            c.depth_target().and_then(|o| match &things::of(o).what {
                What::Target(t, ..) => Some(t.resource),
                _ => None,
            })
        } else {
            None
        };
        self.between.begins_draw(map.is_some());
        let coded = self.program(c.vertex().ok_or("no vertex program")?)?;
        let ahead = match c.pixel() {
            Some(o) => {
                let x = self.program(o)?;
                Some((x, self.sum(&c.slots(1), x)))
            }
            None => None,
        };
        let vertex = self.gather(&c.slots(0), coded)?;
        let (mut role, mut step) = (upscaling::Role::Any, rays::Step::None);
        let pixel = match ahead {
            Some((x, sum)) => {
                (role, step) = (x.role, x.rays.step);
                if role != upscaling::Role::Any {
                    // (The smoothing, and the last draw: they go on from the finishing's result.)
                    finishing::give(self);
                }
                if role != upscaling::Role::Any && upscaling::leaves_out(self, role) {
                    return Ok(());
                }
                // (The finishing may have begun or ended just now.)
                let sum = if self.finishing.holding() { 0 } else { sum };
                Some(self.gather_by(&c.slots(1), x, sum)?)
            }
            None => None,
        };
        // Targets.
        self.aim(&c)?;
        let (targets, name, keeps) = (self.targets.targets, self.targets.name, self.targets.keeps);
        if self.finishing.holding() {
            finishing::drawing(self, targets.colors[4].is_some() && targets.depth.is_some());
        }
        // States.
        self.stand(&c)?;
        let (wireframe, clamp_depth) = (self.states.wireframe, self.states.clamp_depth);
        let blend = self.states.blend.expect("a state");
        let raster = gpu::RasterState {
            stencil_ref: c.stencil_ref(),
            depth_write: self.states.raster.depth_write && !keeps.0,
            stencil_write: if keeps.1 { 0 } else { self.states.raster.stencil_write },
            ..self.states.raster
        };
        // Inputs.
        let shader = vertex.shader();
        let fetched = !shader.vertex_inputs.is_empty();
        let (buffers, n, indices, layout) = self.input(&c, fetched, !matches!(amount, Amount::Plain { .. }))?;
        // SAFETY: it is `self.inputs`', where nothing is put before this draw is recorded.
        let layout: Option<&Arc<gpu::VertexLayout>> = layout.map(|l| unsafe { &*l });
        // (The console adds the base to what it fetches, not to the program's count of vertices.)
        let based = fetched || shader.reads_base;
        let (mut count, mut instances, mut first, mut base, mut indirect) = (0, 0, 0, 0, None);
        match amount {
            Amount::Plain { count: c, instances: i, first: f } => (count, instances, first) = (c, i, if based { f } else { 0 }),
            Amount::Indexed { count: c, instances: i, first: f, base: b } => (count, instances, first, base) = (c, i, f, if based { b as i32 } else { 0 }),
            Amount::Indirect { buffer, offset } => indirect = Some((held(buffer)?.get().ok_or("constants as arguments")?, offset)),
        }
        let (mut viewport, mut scissor) = c.viewport();
        let topology = c.topology().ok_or("a topology nobody knows")?;
        if crate::sizes::ui_area_active() && topology == gpu::Topology::Triangles && targets.depth.is_none() && targets.colors[0].is_some_and(|t| videoout::is_display_buffer(t.resource.name.load(Relaxed))) {
            let size = targets.colors[0].map_or([1; 3], |t| t.resource.texture.map_or([1; 3], |x| x.size(0)));
            let (w, h) = (size[0] as f32, size[1] as f32);
            let area = if super::hud::mine() { crate::sizes::hud_area(w, h) } else { crate::sizes::ui_area(w, h) };
            (viewport, scissor) = interface(viewport, scissor, w, h, area);
        }
        if role == upscaling::Role::Sprite && targets.depth.is_none() {
            if let (Some(t), Some(p)) = (targets.colors[0], upscaling::first_texture(c.slots(1).resources, 0)) {
                if videoout::is_display_buffer(t.resource.name.load(Relaxed)) && upscaling::scales(self, p, t.resource) {
                    return Ok(());
                }
            }
        }
        // (The scene's own draws shift by a part of a texel from picture to picture while an upscaler is at work. Of a frame that is written down each picture's camera does that.)
        let shift = if targets.depth.is_some() { crate::sizes::scene_jitter(viewport.width, viewport.height, raster.depth_test) } else { None };
        if let Some((x, y)) = shift.filter(|_| !self.between.writing()) {
            (viewport.x, viewport.y) = (viewport.x + x, viewport.y + y);
        }
        self.note(|l| {
            let t: Vec<String> = targets.colors.iter().chain([&targets.depth]).map(|t| t.as_ref().map_or("-".into(), |t| format!("{:x}.{}", t.resource.name.load(Relaxed), t.mip))).collect();
            format!("draw {} {} {count}x{instances} from {first} base {base}{} to {} view {}x{} reads{}", vertex.name, pixel.map_or("-", |p| &p.name), if indirect.is_some() { " indirect" } else { "" }, t.join(" "), viewport.width, viewport.height, l.read)
        });
        self.counts.draws += 1;
        if upscaling::active() && targets.depth.is_some() {
            upscaling::draws(self, coded.part.particles(), &targets);
        }
        if let Some(m) = map {
            between::shadow_begins(self, m);
        } else if self.between.on() && !self.between.writing() && self.between.shaded(&self.uses) {
            between::shadows_now(self);
        }
        // (What rays know of it; what they don't is drawn into the second set of the sun's maps as well.)
        let (mut aside, mut behind) = (false, None);
        if let (true, Some(depth)) = (self.rays.on(), &targets.depth) {
            let light = targets.colors.iter().all(|t| t.is_none()) && !upscaling::begun(self);
            if light || targets.colors[4].is_some() && raster.depth_test && raster.depth_write {
                let d = rays::Drawing { vertex: coded, pixel, topology, indices, count, instances, first, base, indirect: indirect.is_some(), map: light.then_some(depth) };
                aside = !rays::draws(self, &c, &d) && light && rays::aside(self, depth);
            }
            if let (Some(p), true) = (pixel, step != rays::Step::None) {
                behind = rays::before(self, &c, step, &rays::At { vertex, pixel: p, targets: &targets, channels: blend.0[0].mask });
            }
        } else if let (true, Some(p), rays::Step::Occlusion) = (self.rays.on(), pixel, step) {
            rays::before(self, &c, step, &rays::At { vertex, pixel: p, targets: &targets, channels: blend.0[0].mask });
        }
        let twice = aside && self.rec.keeping().is_none();
        if twice {
            self.rec.keep(Some(Keep::Too));
        }
        self.rec.draw(&Draw {
            vertex,
            pixel,
            targets: &targets,
            targets_name: name,
            blend_name: blend as *const _ as u64,
            blend,
            blend_constants: c.blend_constants(),
            raster,
            wireframe,
            clamp_depth,
            viewport,
            scissor: Some(scissor),
            topology,
            words: &self.words,
            constants: &self.constants,
            told: &self.copies,
            uses: &self.uses,
            layout,
            vertex_buffers: &buffers[..n],
            indices,
            count,
            instances,
            first,
            base,
            first_instance: 0,
            indirect,
            mark: shift.is_some(),
        });
        if twice {
            self.rec.keep(None);
        }
        if self.between.noting() {
            let n = self.rec.log().draws.len() as u32 - 1;
            self.between.drew(n);
            if aside {
                rays::unknown(self, n);
            }
            if map.is_some() {
                self.rec.keep(None);
            }
        }
        if let Some(b) = behind {
            rays::behind(self, b);
        }
        Ok(())
    }

    fn dispatch(&mut self, s: Slots, program: Option<Obj>, groups: [u32; 3], indirect: Option<(Obj, u32)>) -> Result<(), String> {
        let coded = self.program(program.ok_or("no program")?)?;
        // (What goes on once a frame is done with the engine's part, not with each picture.)
        let aside = coded.part.once && self.between.writing();
        if aside {
            self.rec.keep(None);
        }
        let r = self.dispatch_as(s, coded, groups, indirect);
        if aside {
            self.rec.keep(Some(Keep::Only));
        }
        r
    }
    fn dispatch_as(&mut self, s: Slots, coded: &'static Coded, groups: [u32; 3], indirect: Option<(Obj, u32)>) -> Result<(), String> {
        if coded.role == upscaling::Role::Brightness {
            if let Some(light) = upscaling::first_texture(s.resources, 0) {
                if !finishing::begins(self, light) {
                    upscaling::scene_done(self, light);
                }
            }
        }
        self.fresh();
        // Counts that are to begin anew.
        for &slot in &coded.counters {
            // SAFETY: the context's counts, one for each slot.
            let n: u32 = unsafe { rd(s.counters + slot as u64 * 4) };
            if n != KEEP {
                self.rec.set_counter(shown(s.writable, slot)?.resource(), n);
            }
        }
        let p = self.gather(&s, coded)?;
        if let Some(x) = coded.sums {
            self.own_sums(&s, x, p, groups[0])?;
        }
        if coded.part.apart || coded.sums == Some(Sums::Adds) {
            self.uses.iter_mut().for_each(|u| u.apart = u.writes);
        }
        for u in self.uses.iter().filter(|u| u.writes) {
            if !u.resource.noted.load(Relaxed) {
                u.resource.noted.store(true, Relaxed);
            }
        }
        let indirect = match indirect {
            Some((o, at)) => Some((held(o)?.get().ok_or("constants as arguments")?, at)),
            None => None,
        };
        self.note(|l| format!("dispatch {} {groups:?}{}{}{}", p.name, if indirect.is_some() { " indirect" } else { "" }, l.read, if l.waits { " and waits" } else { "" }));
        self.counts.dispatches += 1;
        if self.finishing.holding() {
            let (words, constants, uses) = (self.words, std::mem::take(&mut self.constants), std::mem::take(&mut self.uses));
            let picture = coded.told.iter().any(|t| t.1.picture());
            let copies = std::mem::take(&mut self.copies);
            finishing::keep(self, picture, p, &words, &constants, &copies, &uses, groups, indirect);
            self.copies = copies;
            (self.constants, self.uses) = (constants, uses);
            return Ok(());
        }
        if self.between.on() && !self.between.writing() && self.between.shaded(&self.uses) {
            between::shadows_now(self);
        }
        self.rec.beside_each_other(self.batch);
        self.rec.dispatch(p, &self.words, &self.constants, &self.copies, &self.uses, groups, indirect);
        if self.between.on() {
            if coded.part.feathers {
                if let Ok(v) = shown(s.writable, 0) {
                    self.between.moved_feathers(v.resource());
                }
            }
            if let Some((corners, world)) = coded.part.corners {
                if let Ok(v) = shown(s.writable, corners) {
                    let world = world.and_then(|w| shown(s.writable, w).ok()).map(|v| v.resource());
                    self.between.wrote(v.resource(), world, self.frame);
                }
            }
            if coded.part.history && self.between.writing() {
                let n = self.rec.log().dispatches.len() as u32 - 1;
                self.between.goes_on(n);
            }
        }
        Ok(())
    }

    /// The engine works out the normals of its cloth mesh by mesh: it clears one buffer, adds up in it, and writes what comes out. All meshes use the same one, so each had to wait for the last:
    /// three steps for each of a dozen and more, 0.2 ms of the card's time in which it did next to nothing. Each gets a buffer of its own here, and they go side by side.
    fn own_sums(&mut self, s: &Slots, what: Sums, p: &'static Arc<Program>, groups: u32) -> Result<(), String> {
        let (at, slot) = if what == Sums::Ends { (s.resources, 0) } else { (s.writable, 0) };
        let v = shown(at, slot)?;
        let engine = v.resource();
        if what == Sums::Begins {
            if self.sums.frame != self.frame {
                self.sums.l.values_mut().for_each(|l| l.1 = 0);
                self.sums.frame = self.frame;
            }
            let size = (groups * 64 * 12).next_power_of_two().max(1 << 16);
            let whole = engine.buffer.is_some_and(|b| v.bytes == (0, b.size)) && groups > 0;
            let l = self.sums.l.entry(size).or_default();
            if whole && l.1 == l.0.len() {
                l.0.push(device().buffer(BufferDesc { size, bind: bind::UNORDERED | bind::SHADER, stride: 0, cpu: Cpu::Nothing }, None, None)?);
            }
            // SAFETY: they are never let go.
            self.sums.now = whole.then(|| (engine, unsafe { &*Arc::as_ptr(&l.0[l.1]) }));
            l.1 += whole as usize;
        }
        let Some((_, ours)) = self.sums.now.filter(|n| std::ptr::eq(n.0, engine)) else { return Ok(()) };
        let kind = if what == Sums::Ends { EntryKind::Buffer } else { EntryKind::RwBuffer };
        let shader = p.shader();
        let i = shader.table.iter().position(|e| e.kind == kind && e.slot == slot).ok_or("a sum in no slot")?;
        let n = ours.words(device().gpu, 0, ours.buffer.map_or(0, |b| b.size as u64))?;
        let w = &mut self.words[region(shader.stage).word as usize + i / 2];
        *w = if i % 2 == 0 { *w & 0xFFFF_0000 | n } else { *w & 0xFFFF | n << 16 };
        self.uses.retain(|u| !std::ptr::eq(u.resource, engine));
        self.uses.push(Uses { resource: ours, mip: 0, mips: 1, writes: what != Sums::Ends, apart: false });
        Ok(())
    }

    /// The processor was given memory to write a resource's next contents to. They may still be written when the list is handed
    /// over, so they are taken then, and go where they belong at this place of the list.
    fn written(&mut self, o: Obj, part: u32, from: u64, row: u32, bytes: u32) -> Result<(), String> {
        let h = held(o)?;
        h.written.store(h.desc.bind & bind::CONSTANT == 0, Relaxed);
        if h.desc.bind & bind::CONSTANT != 0 {
            self.unkeep(o, Some(from));
            if let Some(r) = h.get() {
                r.noted.store(false, Relaxed);
            }
            return Ok(());
        }
        let r = h.get().ok_or("nothing to write to")?;
        let (size, texture) = match h.desc.dimension {
            Dimension::Buffer => (if bytes == 0 { h.desc.width } else { bytes.min(h.desc.width) }, None),
            _ => {
                let t = r.texture.as_ref().ok_or("a texture that is none")?;
                let (mip, layer) = (part % t.mips, part / t.mips);
                let s = t.size(mip);
                (row * t.format.rows(s[0], s[1]).0 * s[2], Some((Region { mip, layer, layers: 1, offset: [0; 3], size: s }, t.format)))
            }
        };
        if let Some(l) = h.live.as_ref().filter(|_| from != h.memory) {
            l.iter().for_each(|l| l.store(things::TOLD, Relaxed));
        }
        self.counts.maps += 1;
        self.counts.map_bytes += size as u64;
        let p = self.rec.memory(size.next_multiple_of(4), 16).ok_or("no memory for contents")?;
        // SAFETY: the memory the engine was given, which lasts beyond the frame.
        unsafe { self.rec.late(from as *const u8, &p) };
        match texture {
            None => self.rec.fill_buffer(r, 0, p.at),
            Some((g, f)) => {
                let block = if f.is_block() { 4 } else { 1 };
                self.rec.fill_image(r, g, p.at, row / f.bytes() * block, 0);
            }
        }
        self.note(|_| format!("written {:x} part {part}, {size} bytes at {from:x} for {:x?}", h.memory, super::patch::callers(4)));
        Ok(())
    }

    /// Memory of ours for the processor to write a resource's next contents to, straight where the device reads it; they go where
    /// they belong at this place of the list. `again`: what was given last in this recording, to go on with.
    fn give(&mut self, o: Obj, part: u32, again: bool, bytes: u32) -> Result<(u64, u32, u32), String> {
        let h = held(o)?;
        // SAFETY (here and below): only the recording touches these.
        let given = unsafe { &mut *h.given[self.lane].get() };
        if h.desc.bind & bind::CONSTANT != 0 {
            // (They are copied for the recordings that use them, as they are then.)
            let p = given.shadow.get_or_insert_with(|| vec![0u64; (h.desc.width as usize).div_ceil(8)]).as_ptr() as u64;
            self.unkeep(o, Some(p));
            return Ok((p, h.desc.width, 0));
        }
        h.written.store(true, Relaxed);
        let r = h.get().ok_or("nothing to write to")?;
        let (size, row, slice, texture) = match h.desc.dimension {
            Dimension::Buffer => (if bytes == 0 { h.desc.width } else { bytes.min(h.desc.width) }, h.desc.width, 0, None),
            _ => {
                let t = r.texture.as_ref().ok_or("a texture that is none")?;
                let (mip, layer) = (part % t.mips, part / t.mips);
                let s = t.size(mip);
                let (rows, row) = t.format.rows(s[0], s[1]);
                (rows * row * s[2], row, rows * row, Some(Region { mip, layer, layers: 1, offset: [0; 3], size: s }))
            }
        };
        if again && given.number == self.number && given.size >= size {
            return Ok((given.ptr, row, slice));
        }
        self.counts.maps += 1;
        self.counts.map_bytes += size as u64;
        let p = self.rec.memory(size.next_multiple_of(4), 64).ok_or("no memory for contents")?;
        if let Some(l) = &h.live {
            l.iter().for_each(|l| l.store(things::TOLD, Relaxed));
        }
        (given.number, given.ptr, given.size) = (self.number, p.ptr as u64, size);
        match texture {
            None => self.rec.fill_buffer(r, 0, p.at),
            Some(g) => self.rec.fill_image(r, g, p.at, 0, 0),
        }
        self.note(|_| format!("given for {:x} part {part}, {size} bytes", h.memory));
        Ok((p.ptr as u64, row, slice))
    }

    /// New contents for the first `size` bytes of a buffer, from the engine's memory as it is now; `parts` (first byte, bytes): nothing else has changed since the last time.
    fn fill(&mut self, o: Obj, from: u64, size: u32, parts: Option<Vec<(u32, u32)>>) -> Result<(), String> {
        let h = held(o)?;
        h.written.store(true, Relaxed);
        let r = h.get().ok_or("nothing to write to")?;
        let size = size.min(h.desc.width) & !3;
        if let Some(l) = &h.live {
            l.iter().for_each(|l| l.store(things::TOLD, Relaxed));
        }
        let whole = parts.is_none();
        let parts = parts.unwrap_or_else(|| vec![(0, size)]);
        let parts: Vec<(u32, u32)> = parts.into_iter().filter(|p| p.0 < size).map(|p| (p.0, p.1.min(size - p.0))).collect();
        let bytes: u32 = parts.iter().map(|p| p.1).sum();
        self.counts.maps += 1;
        self.counts.map_bytes += bytes as u64;
        self.note(|_| format!("array for {:x}, {bytes} of {size} bytes in {} parts", h.memory, parts.len()));
        if bytes == 0 {
            return Ok(());
        }
        let p = self.rec.memory(bytes, 64).ok_or("no memory for contents")?;
        // (A map may go on from it: `give`.)
        // SAFETY: only the recording touches it.
        let given = unsafe { &mut *h.given[self.lane].get() };
        (given.number, given.ptr, given.size) = if whole { (self.number, p.ptr as u64, size) } else { (0, 0, 0) };
        let mut at = 0;
        let mut l = Vec::with_capacity(parts.len());
        for (first, n) in parts {
            // SAFETY: the engine's array, as long as it says; the piece holds all parts one after the other.
            unsafe { std::ptr::copy_nonoverlapping((from + first as u64) as *const u8, p.ptr.add(at as usize), n as usize) };
            l.push((at, first, n));
            at += n;
        }
        self.rec.fill_parts(r, p.at, l);
        Ok(())
    }

    /// What the processor finds in a resource it reads: the newest contents the device is done with.
    fn read(&mut self, o: Obj, part: u32) -> Result<(u64, u32, u32), String> {
        let h = held(o)?;
        let r = h.reads.as_ref().ok_or("something to read that can't be")?;
        let p = r.part(part).ok_or("no such part to read")?;
        Ok((r.newest() + p.offset as u64, p.row, p.slice))
    }

    fn copy(&mut self, to: Obj, to_part: u32, from: Obj, from_part: u32) -> Result<(), String> {
        let (a, b) = (held(to)?, held(from)?);
        self.counts.copies += 1;
        self.note(|_| format!("copy {:x} part {from_part} to {:x} part {to_part}", b.memory, a.memory));
        let x = self.target(a).ok_or("a copy into constants")?;
        a.written.store(true, Relaxed);
        if a.desc.bind & bind::CONSTANT != 0 {
            self.unkeep(to, None);
        }
        if a.desc.dimension == Dimension::Buffer {
            if a.desc.width != b.desc.width && a.reads.is_some() {
                // (What is missing is to read as nothing, not as what was there before.)
                self.rec.fill(x, 0);
            }
            return match b.get() {
                Some(y) => {
                    self.rec.copy_buffer(x, 0, y, 0, a.desc.width.min(b.desc.width));
                    Ok(())
                }
                None => {
                    let (c, _) = self.constant(from, None, None)?;
                    self.rec.fill_buffer(x, 0, c);
                    Ok(())
                }
            };
        }
        let y = b.get().ok_or("a copy out of constants")?;
        let u = y.texture.as_ref().ok_or("a texture that is none")?;
        let n = from_part % u.mips;
        let size = u.size(n);
        let g = |mip, layer| Region { mip, layer, layers: 1, offset: [0; 3], size };
        if let Some(r) = &a.reads {
            let part = r.part(to_part).ok_or("no such part to read")?;
            self.rec.image_to_buffer(x, part.offset, y, g(n, from_part / u.mips), false);
            return Ok(());
        }
        let t = x.texture.as_ref().ok_or("a texture that is none")?;
        let m = to_part % t.mips;
        if x.is_depth() == y.is_depth() {
            self.rec.copy_image(x, g(m, to_part / t.mips), y, g(n, from_part / u.mips));
            return Ok(());
        }
        self.by_buffer(x, g(m, to_part / t.mips), y, g(n, from_part / u.mips), u.format)
    }

    /// A copy between depth and colour goes through a buffer.
    fn by_buffer(&mut self, to: &'static Resource, b: Region, from: &'static Resource, a: Region, f: Format) -> Result<(), String> {
        let (rows, row) = f.rows(a.size[0], a.size[1]);
        let between = look::between(rows * row)?;
        self.rec.image_to_buffer(between, 0, from, a, false);
        self.rec.buffer_to_image(to, b, between, 0, 0, 0);
        Ok(())
    }

    /// A compressed picture was moved into one that is described larger: the engine has the new one as wide and high as the tiles it lies in (1920x1080 becomes 1920x1088), and shows all of it. The files hold zeros
    /// there, which show nothing. What the card had there before was shown instead: eight lines of noise under the credits, a pink rim and a seam around the pages of the old book while loading (until 2026-12-28).
    fn beyond(&mut self, r: &'static Resource, mip: u32, layer: u32, had: [u32; 3]) -> Result<(), String> {
        let Some(t) = r.texture.as_ref().filter(|t| t.format.is_block()) else { return Ok(()) };
        let (has, had) = (t.size(mip), had.map(|n| n.next_multiple_of(4)));
        for (offset, size) in [([0, had[1]], [has[0], has[1].saturating_sub(had[1])]), ([had[0], 0], [has[0].saturating_sub(had[0]), had[1].min(has[1])])] {
            if size[0] == 0 || size[1] == 0 {
                continue;
            }
            let (rows, row) = t.format.rows(size[0], size[1]);
            let p = self.rec.memory(rows * row, 16).ok_or("no memory for a picture's rim")?;
            // SAFETY: a piece of the frame's memory of that size, which nobody else writes.
            unsafe { p.ptr.write_bytes(0, (rows * row) as usize) };
            self.rec.fill_image(r, Region { mip, layer, layers: 1, offset: [offset[0] as i32, offset[1] as i32, 0], size: [size[0], size[1], 1] }, p.at, 0, 0);
        }
        Ok(())
    }

    /// Bytes from address to address, as the engine's code asks for them in a few places.
    fn bytes(&mut self, to: u64, from: u64, size: u32) -> Result<(), String> {
        let (a, at) = things::at(to).ok_or_else(|| format!("{size} bytes to memory of no resource"))?;
        self.counts.copies += 1;
        self.note(|_| format!("bytes {from:x} to {to:x}, {size}"));
        let x = self.target(a).ok_or("bytes into constants")?;
        let source = things::at(from).and_then(|(b, f)| Some((b, b.get()?, f)));
        // (The engine moves what it has loaded from files to other memory, to keep that in one piece.)
        a.filled.store(true, Release);
        if let Some((b, ..)) = source {
            b.ready()?;
        }
        if a.desc.dimension == Dimension::Buffer {
            // SAFETY: both are the engine's memory, as many bytes as it says, whole by now.
            unsafe { std::ptr::copy(from as *const u8, to as *mut u8, size as usize) };
        }
        match (a.desc.dimension, source) {
            (Dimension::Buffer, Some((b, y, f))) if b.desc.dimension == Dimension::Buffer => self.rec.copy_buffer(x, at as u32, y, f as u32, size),
            (Dimension::Buffer, None) => {
                let p = self.rec.memory(size.next_multiple_of(4), 16).ok_or("no memory for contents")?;
                // SAFETY: memory the engine says it copies from; it lasts beyond the frame.
                unsafe { self.rec.late(from as *const u8, &p) };
                self.rec.fill_buffer(x, at as u32, p.at);
            }
            (_, Some((b, y, f))) if b.desc.dimension != Dimension::Buffer => {
                // Whole levels, one after the other in both.
                let (p, q) = (things::pixels(a, &a.words), things::pixels(b, &b.words));
                let mut done = 0u64;
                while done < size as u64 {
                    let ((m, l, n), (o, k, _)) = (p.at(at + done).ok_or("bytes into the middle of a level")?, q.at(f + done).ok_or("bytes out of the middle of a level")?);
                    let s = y.texture.as_ref().expect("a texture").size(o);
                    let g = |mip, layer| Region { mip, layer, layers: 1, offset: [0; 3], size: s };
                    // (Cube maps have two layers more in memory than faces.)
                    if l < a.desc.layers && k < b.desc.layers {
                        self.rec.copy_image(x, g(m, l), y, g(o, k));
                        self.beyond(x, m, l, s)?;
                    }
                    done += n;
                }
                super::spare::copied(a);
            }
            _ => return Err(format!("{size} bytes between a texture and a buffer")),
        }
        Ok(())
    }
}

/// The scene's surfaces, if a draw goes into them: five targets or more, the last one how points moved, and depth.
fn surfaces(c: &Graphics) -> Option<(&'static Resource, &'static Resource)> {
    let l = c.targets();
    l[4]?;
    let target = |o: Obj| match &things::of(o).what {
        What::Target(t, ..) => Some(t.resource),
        _ => None,
    };
    let motion = l[4..].iter().flatten().filter_map(|o| target(*o)).last()?;
    motion.texture.filter(|t| t.format.0 == 34)?;
    Some((motion, target(c.depth_target()?)?))
}

/// The game's interface (menus, hints, subtitles) is lists of triangles drawn over the finished picture. It goes into an area of its
/// own there: the size chosen for it, and 16:9 on wider pictures. The hints have another.
fn interface(v: gpu::Viewport, s: gpu::Rect, w: f32, h: f32, (ax, ay, aw, ah): (f32, f32, f32, f32)) -> (gpu::Viewport, gpu::Rect) {
    let (kx, ky) = (aw / w, ah / h);
    let at = |x: i32, a: f32, k: f32| (a + x as f32 * k).round() as i32;
    let (x0, y0) = (at(s.x, ax, kx).max(0), at(s.y, ay, ky).max(0));
    let (x1, y1) = (at(s.x + s.width as i32, ax, kx).min(w as i32), at(s.y + s.height as i32, ay, ky).min(h as i32));
    (
        gpu::Viewport { x: ax + v.x * kx, y: ay + v.y * ky, width: v.width * kx, height: v.height * ky, ..v },
        gpu::Rect { x: x0, y: y0, width: (x1 - x0).max(0) as u32, height: (y1 - y0).max(0) as u32 },
    )
}

// --- Textures of the port's own -----------------------------------------------------------------------------------------------
// The port draws its texts and button pictures into textures the game has loaded from its archive. It knows them by their shape.

#[derive(Clone, Copy, PartialEq)]
enum Ours {
    Texts,
    Buttons,
}
fn ours(h: &Held) -> Option<Ours> {
    let d = &h.desc;
    if d.dimension != Dimension::D2 || d.mips > 1 || d.layers > 1 {
        return None;
    }
    match js::format(d.format).0 {
        27..=29 => Some(Ours::Texts),
        97..=99 if (d.width, d.height) == (256, 128) => Some(Ours::Buttons),
        _ => None,
    }
}

/// Whether it is one of those.
pub fn the_ports(h: &Held) -> bool {
    ours(h).is_some()
}

/// A texture has its pixels now, at `h.memory`.
fn loaded(h: &Held) {
    match ours(h) {
        Some(Ours::Texts) => crate::pc_files::note_image(h.memory, h.desc.width, h.desc.height),
        Some(Ours::Buttons) => crate::pc_prompts::note_texture(h.memory),
        None => {}
    }
}

/// Those the engine loads in other ways are met when they are made with their pixels, when their bytes are moved to them, or when something
/// first draws with them. That can be in the middle of recording, so they are looked at after the frame.
static MET: Mutex<Vec<u64>> = Mutex::new(Vec::new());
pub fn met(h: &Held) {
    if ours(h).is_some() {
        MET.lock().push(h.memory);
    }
}
pub fn look_at_met() {
    for a in std::mem::take(&mut *MET.lock()) {
        if let Some((h, 0)) = things::at(a) {
            loaded(h);
        }
    }
}

/// New texels of the port's for rows of one of the game's textures, as tight rows.
pub fn texels(address: u64, first: u32, rows: u32, data: &[u8]) {
    if !usable() {
        return;
    }
    let Some((h, 0)) = things::at(address) else { return };
    record("texels of the port's", |l| {
        let r = h.get().ok_or("nothing to write to")?;
        let t = r.texture.ok_or("a texture that is none")?;
        let (n, row) = t.format.rows(t.width, rows);
        if data.len() != (n * row) as usize {
            return Err(format!("{} bytes for {n} rows of {row}", data.len()));
        }
        let p = l.rec.memory(n * row, 16).ok_or("no memory for contents")?;
        // SAFETY: as many bytes as were just asked for.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), p.ptr, data.len()) };
        l.rec.fill_image(r, Region { mip: 0, layer: 0, layers: 1, offset: [0, first as i32, 0], size: [t.width, rows, 1] }, p.at, 0, 0);
        Ok(())
    });
}

/// The same for all of one, as it lies in the game's memory by now.
pub fn reread(address: u64) {
    if !usable() {
        return;
    }
    let Some((h, 0)) = things::at(address) else { return };
    let Some(t) = h.get().and_then(|r| r.texture) else { return };
    let (n, row) = t.format.rows(t.width, t.height);
    let mut data = vec![0u8; (n * row) as usize];
    let p = things::pixels(h, &h.words);
    p.read(p.t.base, 0, 0, &mut data);
    texels(address, 0, t.height, &data);
}

// --- The functions ----------------------------------------------------------------------------------------------------------

/// Nothing is drawn or worked out on the card (`native blind on`): how fast the game is without that.
pub static BLIND: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Records, if this run draws natively and the engine isn't within one of its own functions already.
fn record(what: &str, f: impl FnOnce(&mut Layer) -> Result<(), String>) {
    record_in(0, what, f);
}
fn record_in(lane: usize, what: &str, f: impl FnOnce(&mut Layer) -> Result<(), String>) {
    if BLIND.load(Relaxed) && lane == 0 && matches!(what, "left out" | "a batch" | "a dispatch" | "a clear") {
        return;
    }
    if usable() {
        if let Some(l) = LAYERS[lane].lock().as_mut() {
            if let Err(e) = f(l) {
                l.say(format!("{what}: {e}"));
            }
        }
    }
}

extern "sysv64" fn create_buffer(d: u64, desc: u64, data: u64, out: u64) -> u64 {
    let r = own::create_buffer()(d, desc, data, out);
    made_with(out, data);
    r
}
extern "sysv64" fn create_texture_1d(d: u64, desc: u64, data: u64, out: u64) -> u64 {
    let r = own::create_texture_1d()(d, desc, data, out);
    made_with(out, data);
    r
}
extern "sysv64" fn create_texture_2d(d: u64, desc: u64, data: u64, out: u64) -> u64 {
    let r = own::create_texture_2d()(d, desc, data, out);
    made_with(out, data);
    r
}
extern "sysv64" fn create_texture_3d(d: u64, desc: u64, data: u64, out: u64) -> u64 {
    let r = own::create_texture_3d()(d, desc, data, out);
    made_with(out, data);
    r
}
extern "sysv64" fn create_texture_from_file(d: u64, words: u64, data: u64, out: u64, bind: u32) -> u64 {
    let r = {
        // (It is made through one of the others.)
        let _w = within();
        own::create_texture_from_file()(d, words, data, out, bind)
    };
    made_with(out, data);
    r
}
/// A texture from a file, with its pixels.
extern "sysv64" fn load_texture(texture: u64, how: u64, file: u64) -> u64 {
    let r = own::load_texture()(texture, how, file);
    // SAFETY: the engine's own texture, which holds the layer's.
    let o = Obj(unsafe { rd(texture + 0x40) });
    if usable() && o.0 != 0 {
        if let What::Resource(h) = &things::of(o).what {
            if let Err(e) = h.ready() {
                super::log(2, &format!("the pixels of a texture: {e}"));
            }
            loaded(h);
        }
    }
    r
}
/// A mesh's buffer is made and its file read into it: whole when this is through. (A place's meshes are hundreds of megabytes. Left to the first draw that needs them, they held up a frame by up to
/// 0.3 seconds as a place began, and by 20 ms each time a part of it came in while playing.)
extern "sysv64" fn load_buffer(files: u64, name: u64, to: u64) {
    own::load_buffer()(files, name, to);
    // SAFETY: the engine's own place for what it loads: the layer's buffer, if it was to be one.
    let o = Obj(unsafe { rd(to + 0x28) });
    if usable() && o.0 != 0 {
        if let What::Resource(h) = &things::of(o).what {
            if let Err(e) = h.ready() {
                super::log(2, &format!("the contents of a buffer: {e}"));
            }
        }
    }
}
extern "sysv64" fn create_compute_program(d: u64, file: u64, size: u64, out: u64) -> u64 {
    let r = own::create_compute_program()(d, file, size, out);
    made(out);
    r
}
extern "sysv64" fn create_pixel_program(d: u64, file: u64, size: u64, out: u64) -> u64 {
    let r = own::create_pixel_program()(d, file, size, out);
    made(out);
    r
}
extern "sysv64" fn create_vertex_program(d: u64, file: u64, size: u64, out: u64) -> u64 {
    let r = own::create_vertex_program()(d, file, size, out);
    made(out);
    r
}

/// `made` for a texture, `data` where its pixels lie or none.
fn made_with(out: u64, data: u64) {
    things::WITH_DATA.set(Some(data != 0));
    made(out);
    things::WITH_DATA.set(None);
}

/// An object was made, and is handed out only after this: ours is there before anyone uses it.
fn made(out: u64) {
    if !usable() || out == 0 || inside() {
        return;
    }
    // SAFETY: where the engine wants the object's address.
    let o = Obj(unsafe { rd(out) });
    if o.0 != 0 {
        things::adopt(o);
    }
}

extern "sysv64" fn destroyed(o: u64) {
    if usable() {
        things::forget(Obj(o));
    }
    own::destroyed()(o);
}

thread_local! {
    /// The context a batch is being drawn through, whose draws the engine writes past its own layer.
    static BATCH: Cell<u64> = const { Cell::new(0) };
}

/// The game's library is asked for a draw: those of a batch come only this way.
pub fn emitted(count: u32) {
    let c = BATCH.get();
    if c != 0 {
        let g = Graphics(c);
        record("a batch", |l| l.draw(g, Amount::Plain { count, instances: g.instances(), first: 0 }));
    }
}

/// It is asked for a dispatch: that goes past us.
pub fn emitted_dispatch() {
    if usable() {
        let who = super::patch::callers(8);
        with(|l| l.say(format!("a dispatch past the layer, from {who:x?}")));
    }
}

/// The engine gets a draw of a batch ready, which it then writes itself: the words of that go nowhere.
extern "sysv64" fn prepare_draw(_c: u64, _a: u32, _b: u32) -> u64 {
    1
}
extern "sysv64" fn commit_draw(_c: u64) {}

/// (A draw whose program names an empty slot is none: the engine leaves it out too.)
fn drawn(c: u64, amount: Amount) {
    record("left out", |l| l.draw(Graphics(c), amount));
}
extern "sysv64" fn draw(c: u64, count: u32, first: u32) {
    drawn(c, Amount::Plain { count, instances: 1, first });
}
extern "sysv64" fn draw_indexed(c: u64, count: u32, first: u32, base: u32, _x: u32) {
    drawn(c, Amount::Indexed { count, instances: 1, first, base });
}
extern "sysv64" fn draw_instanced(c: u64, count: u32, instances: u32, first: u32, base: u32) {
    drawn(c, Amount::Indexed { count, instances, first, base });
}
extern "sysv64" fn draw_indirect(c: u64, buffer: u64, offset: u32) {
    drawn(c, Amount::Indirect { buffer: Obj(buffer), offset });
}
#[allow(clippy::too_many_arguments)]
extern "sysv64" fn draw_batch(renderer: u64, b: u64, c: u64, d: u64, e: u64, f: u64, g: u64, h: u64, i: u64) {
    // SAFETY: the renderer keeps the context of the frame there.
    let old = BATCH.replace(unsafe { rd(renderer + 0x2D8) });
    own::draw_batch()(renderer, b, c, d, e, f, g, h, i);
    BATCH.set(old);
}

extern "sysv64" fn clear_target(_c: u64, view: u64, color: u64) {
    // SAFETY: four floats.
    let k: [f32; 4] = unsafe { rd(color) };
    record("a clear", |l| {
        let What::Target(t, ..) = &things::of(Obj(view)).what else { return Err("a target that can't be had".into()) };
        l.note(|_| format!("clear {:x}.{} {k:?}", t.resource.name.load(Relaxed), t.mip));
        l.rec.clear(*t, Some(k), None, None);
        Ok(())
    });
}
extern "sysv64" fn clear_depth(_c: u64, view: u64, flags: u32, stencil: u32, depth: f32) {
    record("a clear", |l| {
        let What::Target(t, ..) = &things::of(Obj(view)).what else { return Err("a target that can't be had".into()) };
        l.note(|_| format!("clear {:x}.{} depth {depth} stencil {} of {flags}", t.resource.name.load(Relaxed), t.mip, stencil & 255));
        l.rec.clear(*t, None, (flags & 1 != 0).then_some(depth), (flags & 2 != 0).then_some(stencil as u8));
        if l.rays.on() && flags & 1 != 0 {
            rays::cleared(l, t, depth);
        }
        Ok(())
    });
}

fn dispatched(lane: usize, s: Slots, program: Option<Obj>, groups: [u32; 3], indirect: Option<(Obj, u32)>, waits: bool) {
    if indirect.is_some() || groups[0] != 0 {
        record_in(lane, "a dispatch", |l| {
            l.waits = waits;
            let r = l.dispatch(s, program, groups, indirect);
            if waits {
                l.batch = l.rec.new_batch();
            }
            r
        });
        noted(s, program);
    }
}

/// What the engine's own dispatch leaves behind: each view that counts remembers the slot it was used in, and the counts of a compute
/// context are to go on from here.
fn noted(s: Slots, program: Option<Obj>) {
    let Some(mask) = program.map(|p| p.rd::<u32>(0x100) & 0xFF) else { return };
    for slot in (0..8u8).filter(|i| mask & 1 << i != 0) {
        let Some(o) = bound(s.writable, slot) else { continue };
        if o.rd::<u32>(0x44) == 1 && o.rd::<u32>(0x50) & 2 != 0 {
            // SAFETY: the engine's view and the context's counts.
            unsafe {
                wr(o.0 + 0x84, slot as u32);
                if s.forgets {
                    wr(s.counters + slot as u64 * 4, KEEP);
                }
            }
        }
    }
}
extern "sysv64" fn dispatch_wait(c: u64, x: u32, y: u32, z: u32) {
    dispatched(0, Graphics(c).slots(5), Graphics(c).compute(), [x, y, z], None, true);
}
extern "sysv64" fn dispatch(c: u64, x: u32, y: u32, z: u32) {
    dispatched(0, Graphics(c).slots(5), Graphics(c).compute(), [x, y, z], None, false);
}
extern "sysv64" fn dispatch_indirect(c: u64, buffer: u64, offset: u32) {
    dispatched(0, Graphics(c).slots(5), Graphics(c).compute(), [0; 3], Some((Obj(buffer), offset)), false);
}
extern "sysv64" fn async_dispatch_wait(c: u64, x: u32, y: u32, z: u32) {
    dispatched(lane(c), Compute(c).slots(), Compute(c).program(), [x, y, z], None, true);
}
extern "sysv64" fn async_dispatch(c: u64, x: u32, y: u32, z: u32) {
    dispatched(lane(c), Compute(c).slots(), Compute(c).program(), [x, y, z], None, false);
}

/// The number of elements appended through a view, into the first word of a buffer. A view not yet used, and one whose count is
/// to begin anew, have the count they begin with.
fn counted(lane: usize, counters: u64, to: u64, view: u64) {
    record_in(lane, "a count", |l| {
        let x = held(Obj(to))?;
        let r = l.target(x).ok_or("a count into constants")?;
        x.written.store(true, Relaxed);
        let o = Obj(view);
        let slot: u32 = o.rd(0x84);
        // SAFETY: the context's counts.
        let begins = if slot == KEEP { o.rd::<u32>(0x88) } else { unsafe { rd(counters + (slot as u64 & 7) * 4) } };
        if slot == KEEP || begins != KEEP {
            let p = l.rec.memory(4, 16).ok_or("no memory for a count")?;
            // SAFETY: four bytes, as asked for.
            unsafe { (p.ptr as *mut u32).write(if begins == KEEP { 0 } else { begins }) };
            l.rec.fill_buffer(r, 0, p.at);
            return Ok(());
        }
        let What::Shown(v) = &things::of(o).what else { return Err("a view that can't be had".into()) };
        l.rec.copy_counter(r, 0, v.resource());
        Ok(())
    });
}
extern "sysv64" fn copy_count(c: u64, to: u64, _x: u64, view: u64) {
    counted(0, c + 0x20D8, to, view);
}
extern "sysv64" fn async_copy_count(c: u64, to: u64, view: u64) {
    counted(lane(c), c + 0x2158, to, view);
}

/// The whole of a resource. The engine's own function refuses a buffer of another size and goes on as if it had copied: a mesh that has
/// grown still had its old buffer, and what the processor then read was anything, which now and then ended the game when an area
/// was loaded. Here what fits is copied.
extern "sysv64" fn copy_whole(c: u64, to: u64, from: u64) {
    let (a, b) = (js::Resource::of(Obj(to)), js::Resource::of(Obj(from)));
    match (a, b) {
        (Some(x), Some(y)) if to != from && x.dimension == Dimension::Buffer && y.dimension == Dimension::Buffer => {
            if x.width != y.width {
                record("a copy between sizes", |l| {
                    l.say(format!("a copy between buffers of {} and {} bytes", y.width, x.width));
                    Ok(())
                });
            }
            record("a copy", |l| l.copy(Obj(to), 0, Obj(from), 0));
        }
        _ => own::copy_whole()(c, to, from),
    }
}

/// Views of a buffer's elements say no format: those have the size its maker gave them. The engine's loader makes buffers ahead, and a
/// mesh may by now want another kind than when that was done: then no size is there, and the engine divided by it. It follows
/// from the view, which shows all elements.
fn structured(resource: u64, view: u64) {
    if resource == 0 || view == 0 {
        return;
    }
    let o = Obj(resource);
    // SAFETY: the engine's description of the view: format, kind, first element, how many.
    let [format, kind, first, count]: [u32; 4] = unsafe { rd(view) };
    let Some(d) = js::Resource::of(o).filter(|d| d.dimension == Dimension::Buffer) else { return };
    let all = first.saturating_add(count);
    if format != 0 || kind != 1 || d.misc & (js::usage::MISC_STRUCTURED | js::usage::MISC_RAW) != 0 || all == 0 {
        return;
    }
    let stride = (d.width / all).clamp(4, 2048) & !3;
    super::log(1, &format!("a buffer of {} bytes (bind {:#x}, misc {:#x}) is seen as {all} elements, which it wasn't made for: {stride} bytes each", d.width, d.bind, d.misc));
    // SAFETY: the resource's description, as its maker would have filled it in.
    unsafe {
        wr(o.0 + 0x190, d.misc | js::usage::MISC_STRUCTURED);
        wr(o.0 + 0x194, stride);
    }
}
extern "sysv64" fn create_unordered_view(resource: u64, view: u64, out: u64) -> u64 {
    structured(resource, view);
    own::create_unordered_view()(resource, view, out)
}
extern "sysv64" fn create_shader_view(resource: u64, view: u64, out: u64) -> u64 {
    structured(resource, view);
    own::create_shader_view()(resource, view, out)
}

extern "sysv64" fn copy_part(_c: u64, to: u64, to_part: u32, from: u64, from_part: u32) {
    record("a copy", |l| l.copy(Obj(to), to_part, Obj(from), from_part));
}
extern "sysv64" fn async_copy(c: u64, to: u64, from: u64) {
    record_in(lane(c), "a copy", |l| l.copy(Obj(to), 0, Obj(from), 0));
}
extern "sysv64" fn copy_depth(_c: u64, to: u64, from: u64) {
    record("a copy of depth", |l| l.copy(Obj(to), 0, Obj(from), 0));
}
extern "sysv64" fn copy_bytes(_w: u64, to: u64, from: u64, size: u32) {
    record("a copy of bytes", |l| l.bytes(to, from, size));
}
extern "sysv64" fn async_copy_bytes(w: u64, to: u64, from: u64, size: u32) {
    // (Images go with the drawing: the other queue has nothing to do with them.)
    let buffer = things::at(to).is_some_and(|(h, _)| h.desc.dimension == Dimension::Buffer);
    record_in(if buffer { lane(w) } else { 0 }, "a copy of bytes", |l| l.bytes(to, from, size));
    if !buffer {
        crate::pc_files::moved(from, to);
        crate::pc_prompts::moved(from, to);
        if let Some((h, 0)) = things::at(to) {
            met(h);
        }
    }
}

/// How a resource is mapped: to be read.
const READ: u32 = 1;

/// What a map has given out, if it is for writing.
fn mapped(lane: usize, o: u64, part: u32, out: u64, bytes: u32) {
    // SAFETY: the engine's answer: an address, bytes from row to row.
    let (at, row): (u64, u32) = unsafe { (rd(out), rd(out + 8)) };
    if at != 0 {
        record_in(lane, "a map", |l| l.written(Obj(o), part, at, row, bytes));
    }
}
/// The engine wants what is given out to go on from what it got last.
const GOES_ON: u32 = 5;

/// Answers a map with an address, the bytes from row to row and from slice to slice.
fn answer(what: &str, out: u64, f: impl FnOnce(&mut Layer) -> Result<(u64, u32, u32), String>) -> u64 {
    let r = with(|l: &mut Layer| {
        f(l).unwrap_or_else(|e| {
            l.say(format!("{what}: {e}"));
            (0, 0, 0)
        })
    });
    let (at, row, slice) = r.unwrap_or((0, 0, 0));
    // SAFETY: the engine's answer, three fields.
    unsafe {
        wr(out, at);
        wr(out + 8, row);
        wr(out + 12, slice);
    }
    if at == 0 { 0xFFFF_FFFE } else { 0 }
}

extern "sysv64" fn map(_c: u64, o: u64, part: u32, how: u32, _flags: u32, bytes: u32, out: u64) -> u64 {
    if how == READ && js::Resource::of(Obj(o)).is_some_and(|d| d.cpu & js::usage::CPU_READ != 0) {
        return answer("a map to read", out, |l| l.read(Obj(o), part));
    }
    answer("a map", out, |l| l.give(Obj(o), part, how == GOES_ON, bytes))
}
/// Memory of the engine's own for new contents, or what the device wrote. Only the work outside of frames asks this way.
extern "sysv64" fn async_map(o: u64, out: u64) {
    let d = js::Resource::of(Obj(o));
    if d.is_some_and(|d| d.cpu & js::usage::CPU_READ != 0) {
        answer("a map to read", out, |l| l.read(Obj(o), 0));
        return;
    }
    own::async_map()(o, out);
    // (Nothing says what for. What the processor may only write is written.)
    if usable() && d.is_some_and(|d| d.cpu != 0) {
        mapped(1, o, 0, out, 0);
    }
}
extern "sysv64" fn compute_map(c: u64, o: u64, part: u32, how: u32, flags: u32, out: u64) -> u64 {
    let r = own::compute_map()(c, o, part, how, flags, out);
    if how != READ {
        mapped(lane(c), o, part, out, 0);
    }
    r
}
extern "sysv64" fn compute_map_sized(c: u64, o: u64, part: u32, how: u32, flags: u32, bytes: u32, out: u64) -> u64 {
    let r = own::compute_map_sized()(c, o, part, how, flags, bytes, out);
    if how != READ {
        mapped(lane(c), o, part, out, bytes);
    }
    r
}
/// New contents for a texture's part, as tight rows. (Constants get a new piece of the frame's memory, which their descriptor then
/// points to: nothing to do for them.)
extern "sysv64" fn update(c: u64, o: u64, part: u32, area: u64, data: u64) {
    if usable() && js::Resource::of(Obj(o)).is_some_and(|d| d.dimension != Dimension::Buffer) {
        return record("an update", |l| {
            if area != 0 {
                return Err("only an area of a texture".into());
            }
            let h = held(Obj(o))?;
            h.written.store(true, Relaxed);
            let r = h.get().ok_or("nothing to write to")?;
            let t = r.texture.as_ref().ok_or("a texture that is none")?;
            let (mip, layer) = (part % t.mips, part / t.mips);
            let s = t.size(mip);
            let (rows, row) = t.format.rows(s[0], s[1]);
            let size = rows * row * s[2];
            let p = l.rec.memory(size, 16).ok_or("no memory for contents")?;
            // SAFETY: the caller's pixels, as many as the part has.
            unsafe { std::ptr::copy_nonoverlapping(data as *const u8, p.ptr, size as usize) };
            l.rec.fill_image(r, Region { mip, layer, layers: 1, offset: [0; 3], size: s }, p.at, 0, 0);
            Ok(())
        });
    }
    own::update()(c, o, part, area, data);
}

/// The renderer hands one of its arrays to the card, once a frame: a buffer (its object at +0x20, the frame it was last filled in at +0x38), and an array in the processor's memory (+0x40 of
/// the kinds 1 and 2, bytes of an element, elements, where they lie at +0x50).
extern "sysv64" fn upload(buffer: u64, _c: u64, array: u64, _flags: u32) {
    // SAFETY: the engine's objects, as its own function reads them.
    let (kind, each, count, frame, last) = unsafe { (rd::<u32>(array + 0x40), rd::<u32>(array + 0x44), rd::<u32>(array + 0x48), rd::<u64>(rd::<u64>(super::patch::base() + RENDERER) + 0x3C0), rd::<u64>(buffer + 0x38)) };
    if !matches!(kind, 1 | 2) || frame == last {
        return;
    }
    let size = each.wrapping_mul(count);
    if size == 0 {
        // (Not noted as handed over: it may be again in this frame, with something in it.)
        return;
    }
    // SAFETY: as above.
    let (o, from) = unsafe { (Obj(rd(buffer + 0x20)), rd::<u64>(array + 0x50)) };
    record("an array for the card", |l| l.fill(o, from, size, super::leaves::changed(array, count, o.serial())));
    // SAFETY: as above.
    unsafe { wr(buffer + 0x38, frame) };
}
/// Where the engine keeps its renderer.
const RENDERER: u64 = 0x589EED8;

/// The engine waits for work of a compute context.
extern "sysv64" fn wait_for_compute(label: u64) {
    flow::wait(label);
}

/// The engine's compute work before its frame.
extern "sysv64" fn before_frame(renderer: u64, scene: u64, on: u32) {
    // (It is called for the frame, and again as a job of its own for the work beside it.)
    if on == 0 {
        flow::begins();
        super::screen::steer_hdr(renderer);
    }
    look::note(|| format!("compute work begins, scene {scene:x}, {on}"));
    own::before_frame()(renderer, scene, on);
    if on == 0 {
        flow::began(scene);
    }
}
/// The engine takes back what its compute work found out.
extern "sysv64" fn take_back(renderer: u64, scene: u64) {
    look::note(|| format!("results taken back, scene {scene:x}"));
    look::fit_results(renderer, scene);
    own::take_back()(renderer, scene);
    look::note(|| format!("results taken, scene {scene:x}"));
}
extern "sysv64" fn submit_compute(c: u64, label: u64) {
    flow::submit(c, label);
}

/// A view whose description was changed in place becomes that.
extern "sysv64" fn set_up_view(view: u64) -> u64 {
    let r = own::set_up_view()(view);
    things::changed(Obj(view));
    r
}

// What only orders the PS4's work, or brings its targets out of their packed form: ours come in order by what they touch, but for what is written by several without a wait in between (`Layer::batch`).
/// The engine waits for the work it has started so far.
fn waited(lane: usize, what: impl FnOnce() -> String) {
    record_in(lane, "a wait", |l| {
        l.batch = l.rec.new_batch();
        l.note(|_| what());
        Ok(())
    });
}
extern "sysv64" fn decompress(_c: u64, view: u64) {
    waited(0, || format!("waits: decompress {view:x}"));
}
extern "sysv64" fn flush(_c: u64, what: u32) {
    waited(0, || format!("waits: flush {what:x}"));
}
extern "sysv64" fn wait_work(_c: u64) {
    waited(0, || "waits: work".into());
}
extern "sysv64" fn async_wait_work(c: u64) {
    waited(lane(c), || "waits: async work".into());
}
extern "sysv64" fn wait_resource(_c: u64, o: u64) {
    waited(0, || format!("waits: resource {:x}", js::memory(Obj(o))));
}
extern "sysv64" fn wait_fence(_c: u64, fence: u64) {
    waited(0, || format!("waits: fence {fence:x}"));
}
extern "sysv64" fn async_wait_fence(c: u64, fence: u64) {
    waited(lane(c), || format!("waits: async fence {fence:x}"));
}

/// The engine hands its frame over.
extern "sysv64" fn present(renderer: u64, scene: u64) {
    flow::present(renderer, scene);
}
