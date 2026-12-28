//! Programs and pipelines. A program is translated and compiled by helpers of the device's own from the moment it is known; a draw
//! joins what is ready into its pipeline at once, and a helper makes a better one of it later. So the first time something is
//! drawn costs no more than the next, unless it comes before the helpers got there.

use crate::device::Device;
use crate::say as log;
use crate::store::{Shared, Store};
use gpu::{Blend, Format, Part, Pipeline, PipelineDesc, Topology, VertexLayout};
use parking_lot::{Condvar, Mutex, RwLock};
use shaders::{Options, Shader, Stage};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

/// Addresses and small numbers spread enough by a multiplication.
#[derive(Default, Clone)]
pub struct Plain;
pub struct PlainHasher(u64);
impl std::hash::BuildHasher for Plain {
    type Hasher = PlainHasher;
    fn build_hasher(&self) -> PlainHasher {
        PlainHasher(0)
    }
}
impl std::hash::Hasher for PlainHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        let mut w = b.chunks_exact(8);
        for c in &mut w {
            self.write_u64(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let mut last = [0u8; 8];
        last[..w.remainder().len()].copy_from_slice(w.remainder());
        self.write_u64(u64::from_le_bytes(last) ^ (b.len() as u64) << 56);
    }
    fn write_u64(&mut self, v: u64) {
        let x = (v ^ self.0).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = x ^ x >> 32;
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }
}

/// What the helpers need from the port around them.
#[derive(Clone, Copy)]
pub struct Helpers {
    /// How many threads.
    pub count: usize,
    /// Run by each as it starts, with its number (a name, a lower priority).
    pub begin: fn(usize),
    /// Keeps the pipeline cache for the next start, where the device can't give out what it made of each program by itself (`Device::keep_in`).
    pub save: fn(Vec<u8>),
}

/// What of a program (or two) is kept under a name: its part of pipelines as it is, with wireframe or clamped depth, a compute program, a whole pipeline.
const FRONT: u8 = 0;
const PIXEL: u8 = 4;
const COMPUTE: u8 = 5;
const WHOLE: u8 = 6;

/// A sum that is the same in every run and every build.
fn sum(h: u64, b: &[u8]) -> u64 {
    b.iter().fold(h, |h, b| (h ^ *b as u64).wrapping_mul(0x100_0000_01B3))
}
const BEGIN: u64 = 0xCBF2_9CE4_8422_2325;

pub struct Program {
    pub serial: u32,
    /// What notes and tools call it by.
    pub name: String,
    pub stage: Stage,
    file: Arc<[u8]>,
    pub options: Options,
    /// Its file and options as one number, the same in every run.
    id: u64,
    made: OnceLock<Option<Shader>>,
    part: Mutex<Compiled>,
    compute: OnceLock<Option<Pipeline>>,
    /// Its form that does many dispatches as one.
    many: OnceLock<&'static Arc<Program>>,
}

/// A program's part of pipelines: there while any pipeline uses it, for good only where the cache doesn't bring it back quickly.
#[derive(Default)]
struct Compiled {
    used: Weak<Part>,
    kept: Option<Arc<Part>>,
}

impl Program {
    fn translated(&self) -> &Option<Shader> {
        self.made.get_or_init(|| {
            let r = shaders::Program::parse(&self.file).and_then(|p| shaders::translate(&p, &self.options));
            match r {
                Ok(s) if s.warnings.is_empty() => Some(s),
                Ok(s) => {
                    log(2, &format!("{} is left out: {}", self.name, s.warnings.join("; ")));
                    None
                }
                Err(e) => {
                    log(2, &format!("{} is left out: {e}", self.name));
                    None
                }
            }
        })
    }
    /// Whether anything can be drawn with it. (Waits for the translation.)
    pub fn usable(&self) -> bool {
        self.translated().is_some()
    }
    /// What it reads and writes. Only of a usable one.
    pub fn shader(&self) -> &Shader {
        self.translated().as_ref().expect("a usable program")
    }
    pub fn file(&self) -> &[u8] {
        &self.file
    }
}

/// A pipeline for good; a better one takes its place once a helper has made it.
pub(crate) struct Kept {
    now: AtomicPtr<Pipeline>,
    /// It has been tried and can't be made.
    refused: AtomicBool,
    making: Mutex<()>,
    key: PipelineKey,
    pub vertex: &'static Arc<Program>,
    pub pixel: Option<&'static Arc<Program>>,
}
impl Kept {
    /// What it is known by in the store.
    fn id(&self) -> u64 {
        sum(self.vertex.id ^ self.pixel.map_or(0, |p| p.id.rotate_left(17)), format!("{:?} {:?} {:?}", self.key.layout, self.key.topology, self.key.look).as_bytes())
    }
    /// Good for the recording that asks; None: not made yet, or it can't be.
    pub fn get(&self) -> Option<&'static Pipeline> {
        // SAFETY: one that is replaced lives on until no recording has it any more (`Device::bury`).
        unsafe { self.now.load(Acquire).as_ref() }
    }
}

/// Numbers for good for things that are compared at every draw.
pub(crate) struct Numbers<T>(RwLock<HashMap<T, u32, Plain>>);
impl<T: std::hash::Hash + Eq + Clone> Numbers<T> {
    fn new() -> Numbers<T> {
        Numbers(RwLock::new(HashMap::with_hasher(Plain)))
    }
    /// From 1 on.
    pub fn of(&self, x: &T) -> u32 {
        if let Some(n) = self.0.read().get(x) {
            return *n;
        }
        let mut g = self.0.write();
        let n = g.len() as u32 + 1;
        *g.entry(x.clone()).or_insert(n)
    }
}

/// What a pipeline puts out: everything of its key but programs, layout and topology. The last: wireframe, depth clamped instead of
/// clipped (where that can't be set while recording), coverage from alpha.
pub(crate) type Look = ([Blend; 8], [Format; 8], Format, u8, u8);

/// All that picks a pipeline.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct PipelineKey {
    pub programs: [u32; 2],
    pub layout: Arc<VertexLayout>,
    pub topology: Topology,
    pub look: Look,
}
impl PipelineKey {
    /// All but the programs, as words: what a pipeline was made for in one run, for another.
    fn write(&self) -> String {
        let (blend, colors, depth, samples, flags) = &self.look;
        let list = |l: Vec<String>| if l.is_empty() { "-".to_string() } else { l.join(",") };
        let layout = [
            list(self.layout.attributes.iter().map(|a| format!("{}.{}.{}.{}", a.location, a.buffer, a.format.0, a.offset)).collect()),
            list(self.layout.buffers.iter().map(|b| format!("{}.{}.{}", b.0, b.1, b.2 as u8)).collect()),
        ];
        let topology = match self.topology {
            Topology::Points => 0,
            Topology::Lines => 1,
            Topology::LineStrip => 2,
            Topology::Triangles => 3,
            Topology::TriangleStrip => 4,
            Topology::Patches(n) => 100 + n as u32,
        };
        let blends = blend.iter().map(|b| format!("{}{:02x}{}{}", b.enable as u8, b.mask, b.color.map(|x| format!("{x:02x}")).concat(), b.alpha.map(|x| format!("{x:02x}")).concat())).collect::<Vec<_>>();
        // (Mostly the same for all: only as many as differ.)
        let n = blends.iter().rposition(|b| *b != blends[7]).map_or(1, |i| i + 2).min(8);
        format!("{} {} {topology} {} {} {} {samples} {flags}", layout[0], layout[1], blends[..n].join(","), colors.map(|c| c.0.to_string()).join("."), depth.0)
    }
    fn read(programs: [u32; 2], t: &str) -> Option<PipelineKey> {
        let w: Vec<&str> = t.split(' ').collect();
        let [attributes, buffers, topology, blend, colors, depth, samples, flags] = w[..] else { return None };
        let list = |t: &str| -> Option<Vec<Vec<u32>>> { if t == "-" { Some(vec![]) } else { t.split(',').map(|x| x.split('.').map(|n| n.parse().ok()).collect()).collect() } };
        let attributes = list(attributes)?.iter().map(|a| Some(gpu::Attribute { location: *a.first()? as u8, buffer: *a.get(1)? as u8, format: Format(*a.get(2)? as u8), offset: *a.get(3)? as u16 })).collect::<Option<Vec<_>>>()?;
        let buffers = list(buffers)?.iter().map(|b| Some((*b.first()? as u8, *b.get(1)? as u16, *b.get(2)? != 0))).collect::<Option<Vec<_>>>()?;
        let topology = match topology.parse::<u32>().ok()? {
            0 => Topology::Points,
            1 => Topology::Lines,
            2 => Topology::LineStrip,
            3 => Topology::Triangles,
            4 => Topology::TriangleStrip,
            n => Topology::Patches(n.checked_sub(100)? as u8),
        };
        let mut blends = Vec::new();
        for b in blend.split(',') {
            let hex = |i: usize| u8::from_str_radix(b.get(i..i + 2)?, 16).ok();
            blends.push(Blend { enable: b.starts_with('1'), mask: hex(1)?, color: [hex(3)?, hex(5)?, hex(7)?], alpha: [hex(9)?, hex(11)?, hex(13)?] });
        }
        let formats: Vec<u8> = colors.split('.').map(|c| c.parse().ok()).collect::<Option<_>>()?;
        let look = (std::array::from_fn(|i| blends[i.min(blends.len() - 1)]), std::array::from_fn(|i| Format(formats.get(i).copied().unwrap_or(0))), Format(depth.parse().ok()?), samples.parse().ok()?, flags.parse().ok()?);
        Some(PipelineKey { programs, layout: Arc::new(VertexLayout { attributes, buffers }), topology, look })
    }
    /// Everything but the programs.
    fn desc(&self) -> PipelineDesc<'static> {
        let (blend, colors, depth, samples, flags) = self.look;
        PipelineDesc {
            layout: (*self.layout).clone(),
            topology: self.topology,
            blend,
            colors,
            depth,
            samples,
            wireframe: flags & 1 != 0,
            clamp_depth: flags & 2 != 0,
            alpha_to_coverage: flags & 4 != 0,
            ..Default::default()
        }
    }
}

enum Job {
    Program(Arc<Program>),
    /// A vertex program's part of pipelines in another form than the usual (`make_front`), only to be kept.
    Front(&'static Arc<Program>, u8),
    Pipeline(&'static Kept),
    Better(&'static Kept),
    /// Only to be kept (`Device::prepare_pair`).
    Whole(Box<Kept>),
}

#[derive(Default)]
struct Jobs {
    /// What a draw waits for first, then programs, better pipelines when there is nothing else.
    wanted: VecDeque<Job>,
    first: VecDeque<Job>,
    later: VecDeque<Job>,
    running: u32,
}

type FrontKey = (u32, u8);
/// By the hash of the file and the options.
type ProgramKey = (u64, Options);

pub(crate) struct Programs {
    all: RwLock<HashMap<ProgramKey, &'static Arc<Program>>>,
    pipelines: RwLock<HashMap<PipelineKey, &'static Kept>>,
    pub layouts: Numbers<VertexLayout>,
    pub looks: Numbers<Look>,
    fronts: Mutex<HashMap<FrontKey, Option<Arc<Part>>>>,
    no_pixel: OnceLock<Option<Arc<Part>>>,
    jobs: Mutex<Jobs>,
    wake: Condvar,
    /// `Device::prepares`.
    prepares: AtomicBool,
    /// Pipelines joined in this run that lie nowhere in one piece, how many of them are written down, and where that goes (`Device::note_met`).
    met: Mutex<Vec<&'static Kept>>,
    noted: AtomicU32,
    notes: OnceLock<std::path::PathBuf>,
    /// Whether parts are kept: where making one again from the cache takes long.
    keep: AtomicBool,
    pub asked: AtomicU32,
    pub done: AtomicU32,
    /// Something has been compiled since the cache was last kept.
    changed: AtomicBool,
    /// Where what the driver makes is kept, each by itself, and what the names there begin with.
    store: OnceLock<(Arc<Store>, u64)>,
    pub made: AtomicU64,
    pub made_ns: AtomicU64,
    /// Those that came whole from the store, and those joined from parts: how many (from bit 40 on), and the microseconds that took.
    pub ways: [AtomicU64; 2],
    pub slowest_ns: AtomicU64,
}

impl Programs {
    pub fn new() -> Programs {
        Programs {
            all: RwLock::new(HashMap::new()),
            pipelines: RwLock::new(HashMap::new()),
            layouts: Numbers::new(),
            looks: Numbers::new(),
            fronts: Mutex::new(HashMap::new()),
            no_pixel: OnceLock::new(),
            jobs: Mutex::new(Jobs::default()),
            wake: Condvar::new(),
            prepares: AtomicBool::new(false),
            met: Mutex::new(Vec::new()),
            noted: AtomicU32::new(0),
            notes: OnceLock::new(),
            keep: AtomicBool::new(false),
            asked: AtomicU32::new(0),
            done: AtomicU32::new(0),
            changed: AtomicBool::new(false),
            store: OnceLock::new(),
            made: AtomicU64::new(0),
            made_ns: AtomicU64::new(0),
            ways: Default::default(),
            slowest_ns: AtomicU64::new(0),
        }
    }
}

impl Device {
    pub(crate) fn start_helpers(&'static self, h: Helpers) {
        for i in 0..h.count.max(1) {
            // (Translating takes a deep stack.)
            let _ = std::thread::Builder::new().name(format!("helper {i}")).stack_size(16 << 20).spawn(move || {
                (h.begin)(i);
                self.help(h, i == 0);
            });
        }
    }

    /// From now on what the driver makes of programs is kept in this folder, each by itself: made once, it is there in half a millisecond in every later run, and nothing of it is in memory before
    /// something is drawn with it. False: the device gives nothing to keep (or the folder can't be written to), and its own cache is kept instead.
    pub fn keep_in(&self, folder: &std::path::Path) -> bool {
        let options = format!("{:?}", self.options());
        let mark = [shaders::TRANSLATOR, gpu::MADE_BY, &options].iter().fold(BEGIN, |h, s| sum(h, s.as_bytes()));
        match Store::open(self.gpu, folder, mark) {
            Ok(s) => {
                let s = Arc::new(s);
                log(0, &format!("{} pipelines and parts of them are kept from earlier runs, {} MiB (translator {mark:016x})", s.count(), s.bytes() >> 20));
                self.gpu.keep_with(Box::new(Shared(s.clone())));
                self.programs.store.set((s, mark)).is_ok()
            }
            Err(e) => {
                log(1, &format!("what the driver makes can't be kept: {e}"));
                false
            }
        }
    }
    /// Something about the store that a player would feel: the first so many times.
    fn told(what: impl FnOnce() -> String) {
        static SAID: AtomicU32 = AtomicU32::new(0);
        if SAID.fetch_add(1, Relaxed) < 300 {
            log(0, &format!("programs: {}", what()));
        }
    }
    /// Programs so far of which nothing lies in the store. (Where pipelines aren't joined from parts only those that compute are kept by themselves.)
    pub fn unkept(&self) -> Vec<String> {
        let kind = |p: &Program| match p.stage {
            Stage::Compute => COMPUTE,
            Stage::Pixel => PIXEL,
            _ => FRONT,
        };
        self.all_programs().iter().filter(|p| self.gpu.caps.parts || p.stage == Stage::Compute).filter(|p| !self.kept(p.id, kind(p)).is_some_and(|(s, name)| s.has_key(&name))).map(|p| format!("{}{}", p.name, if p.usable() { "" } else { " (not usable)" })).collect()
    }
    /// All of them are being made ahead: nothing about that is worth a word.
    pub fn prepares(&self) {
        self.programs.prepares.store(true, Relaxed);
    }
    /// What the names in the store begin with, if there is one: another number, and all is made anew.
    pub fn kept_by(&self) -> Option<u64> {
        self.programs.store.get().map(|s| s.1)
    }
    /// The store, and the name something in it has.
    fn kept(&self, id: u64, kind: u8) -> Option<(&Arc<Store>, Vec<u8>)> {
        self.programs.store.get().map(|(s, mark)| (s, [&mark.to_le_bytes()[..], &id.to_le_bytes(), &[kind]].concat()))
    }
    /// The program of that number, with the form it is in, for the log.
    fn named(&self, id: u64) -> String {
        self.all_programs().iter().find(|p| p.id == id).map_or("not yet known".into(), |p| format!("{} {:?}", p.name, p.options))
    }
    /// Something the driver makes: from the store by its name (`known`, with the driver's key), or made and then named there.
    fn made<T>(&self, id: u64, kind: u8, known: impl FnOnce(&[u8]) -> Option<T>, make: impl FnOnce() -> Result<T, String>, key: impl FnOnce(&T) -> Option<Vec<u8>>) -> Result<T, String> {
        let kept = self.kept(id, kind);
        let t = Instant::now();
        let there = kept.as_ref().and_then(|(s, name)| s.key(name));
        let lay = there.is_some();
        if let Some(x) = there.and_then(|k| known(&k)) {
            if t.elapsed() > Duration::from_millis(20) {
                Self::told(|| format!("one of kind {kind} came from the store in {:.1} ms ({id:016x}, {})", t.elapsed().as_secs_f64() * 1e3, self.named(id)));
            }
            return Ok(x);
        }
        // (Where the driver hands nothing out, what is kept is found on this way too, from the program itself.)
        let before = gpu::compiled_here();
        let x = make()?;
        let anew = gpu::compiled_here() != before;
        if kept.is_some() && anew && !self.programs.prepares.load(Relaxed) {
            Self::told(|| format!("one of kind {kind} was made anew in {:.1} ms, {} ({id:016x}, {})", t.elapsed().as_secs_f64() * 1e3, if lay { "the driver didn't take what was kept" } else { "it wasn't in the store" }, self.named(id)));
        }
        if let (Some((s, name)), Some(k)) = (kept, key(&x).filter(|_| anew || !lay)) {
            s.keep_key(&name, &k);
        }
        Ok(x)
    }
    /// Reads the store through once (`Store::read_through`).
    pub fn read_store(&self) {
        if let Some((s, _)) = self.programs.store.get() {
            s.read_through();
        }
    }

    /// What was used so far beyond what programs' files say: lines `f <file's sum> <read> <written> <unfed> <many>` for each program in each of its forms, in the order they were met, then
    /// `d <vertex> <pixel or -> <the rest>` for each pipeline, with the places of its programs among those lines. (The sum is the one `prepare_pair`'s caller knows files by.)
    pub fn known(&self) -> String {
        let l: Vec<&'static Kept> = self.programs.pipelines.read().values().copied().filter(|k| k.get().is_some()).collect();
        Self::listed(&self.all_programs(), &l)
    }
    fn listed(all: &[&'static Arc<Program>], pairs: &[&'static Kept]) -> String {
        use std::fmt::Write;
        let mut t = String::new();
        for p in all {
            let o = &p.options;
            let _ = writeln!(t, "f {:x} {:x} {:x} {:x} {:x}", sum(BEGIN, &p.file), o.texels, o.rw_texels, o.unfed, o.many as u32);
        }
        for k in pairs {
            let at = |p: &Arc<Program>| all.iter().position(|x| x.serial == p.serial).map_or("-".to_string(), |i| i.to_string());
            let _ = writeln!(t, "d {} {} {}", at(k.vertex), k.pixel.map_or("-".to_string(), at), k.key.write());
        }
        t
    }
    /// Pipelines this run had to join are written down in this file, as `known` has them: before the next one they can be made in one piece.
    pub fn note_met(&self, file: std::path::PathBuf) {
        let _ = self.programs.notes.set(file);
    }
    /// Does so now, if there are new ones. (A helper does it every few seconds; the end of the run asks for it.)
    pub fn write_met(&self) {
        let l = self.programs.met.lock().clone();
        let (Some(f), true) = (self.programs.notes.get(), self.programs.noted.swap(l.len() as u32, Relaxed) != l.len() as u32) else { return };
        let mut of: Vec<&'static Arc<Program>> = l.iter().flat_map(|k| [Some(k.vertex), k.pixel]).flatten().collect();
        of.sort_by_key(|p| p.serial);
        of.dedup_by_key(|p| p.serial);
        if let Err(e) = std::fs::write(f, Self::listed(&of, &l)) {
            log(1, &format!("{}: {e}", f.display()));
        }
    }
    /// Has the pipeline of two programs made and kept, that was drawn with elsewhere (`rest`: as `known` has it). False: that can't be read.
    pub fn prepare_pair(&self, vertex: &'static Arc<Program>, pixel: Option<&'static Arc<Program>>, rest: &str) -> bool {
        let Some(key) = PipelineKey::read([vertex.serial, pixel.map_or(0, |p| p.serial)], rest) else { return false };
        self.programs.asked.fetch_add(1, Relaxed);
        let mut g = self.programs.jobs.lock();
        g.later.push_back(Job::Whole(Box::new(Kept { now: AtomicPtr::new(std::ptr::null_mut()), refused: AtomicBool::new(false), making: Mutex::new(()), key, vertex, pixel })));
        drop(g);
        self.programs.wake.notify_one();
        true
    }

    /// The same for a vertex program by itself, for pipelines that clamp depth where that can't be said while recording (`Caps::dynamic_clamp`).
    pub fn prepare_clamped(&self, vertex: &'static Arc<Program>) {
        self.programs.asked.fetch_add(1, Relaxed);
        self.programs.jobs.lock().later.push_back(Job::Front(vertex, 2));
        self.programs.wake.notify_one();
    }
    /// Has the pipeline of two programs ready before anything is drawn with it, behind all that is needed now. (As `prepare_pair`, for this run.)
    pub fn make_ready(&self, vertex: &'static Arc<Program>, pixel: Option<&'static Arc<Program>>, rest: &str) -> bool {
        let Some(k) = PipelineKey::read([vertex.serial, pixel.map_or(0, |p| p.serial)], rest) else { return false };
        self.pipeline_for(k, vertex, pixel, true);
        true
    }

    /// All programs so far.
    pub fn all_programs(&self) -> Vec<&'static Arc<Program>> {
        let mut l: Vec<_> = self.programs.all.read().values().copied().collect();
        l.sort_by_key(|p| p.serial);
        l
    }

    /// What this device wants of a translation, with nothing special about any slot.
    pub fn options(&self) -> Options {
        let c = &self.gpu.caps;
        Options { flush_denormals: c.flush_denormals, keep_nan: c.keep_nan, robust: c.robust, ..Default::default() }
    }

    /// The program of a file, compiled by the helpers from now on. `options`: `Device::options`, with the slots marked whose views
    /// need their format converted.
    pub fn program(&self, name: &str, file: &[u8], options: Options) -> &'static Arc<Program> {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut h = DefaultHasher::new();
        file.hash(&mut h);
        let k = (h.finish(), options);
        if let Some(p) = self.programs.all.read().get(&k) {
            return p;
        }
        let mut g = self.programs.all.write();
        if let Some(p) = g.get(&k) {
            return p;
        }
        let stage = shaders::Program::parse(file).map_or(Stage::Vertex, |p| p.stage);
        let same = g.iter().find(|(x, _)| x.0 == k.0).map(|(_, p)| p.file.clone());
        let p: &'static Arc<Program> = Box::leak(Box::new(Arc::new(Program {
            serial: g.len() as u32 + 1,
            name: name.to_string(),
            stage,
            file: same.unwrap_or_else(|| file.into()),
            options,
            id: sum(sum(BEGIN, file), format!("{options:?}").as_bytes()),
            made: OnceLock::new(),
            part: Mutex::new(Compiled::default()),
            compute: OnceLock::new(),
            many: OnceLock::new(),
        })));
        g.insert(k, p);
        drop(g);
        self.ask(Job::Program(p.clone()));
        p
    }
    /// The same program for other options.
    pub fn program_as(&self, p: &Program, change: impl FnOnce(&mut Options)) -> &'static Arc<Program> {
        let mut o = p.options;
        change(&mut o);
        self.program(&p.name, &p.file, o)
    }

    fn ask(&self, j: Job) {
        let mut g = self.programs.jobs.lock();
        match &j {
            Job::Pipeline(_) => g.wanted.push_back(j),
            Job::Program(_) => {
                self.programs.asked.fetch_add(1, Relaxed);
                g.first.push_back(j)
            }
            Job::Better(_) | Job::Whole(_) | Job::Front(..) => g.later.push_back(j),
        }
        drop(g);
        self.programs.wake.notify_one();
    }

    /// Programs compiled so far, and all asked for.
    pub fn compiled(&self) -> (u32, u32) {
        (self.programs.done.load(Relaxed), self.programs.asked.load(Relaxed))
    }

    fn help(&self, h: Helpers, saves: bool) {
        let p = &self.programs;
        let mut saved = Instant::now();
        loop {
            let j = {
                let mut g = p.jobs.lock();
                loop {
                    let j = g.wanted.pop_front().or_else(|| g.first.pop_front()).or_else(|| g.later.pop_front());
                    if j.is_some() {
                        g.running += 1;
                        break j;
                    }
                    if saves && g.running == 0 && p.store.get().is_none() && p.changed.load(Relaxed) && saved.elapsed() > Duration::from_secs(10) {
                        break None;
                    }
                    if saves {
                        p.wake.wait_for(&mut g, Duration::from_secs(5));
                        if p.noted.load(Relaxed) != p.met.lock().len() as u32 {
                            parking_lot::MutexGuard::unlocked(&mut g, || self.write_met());
                        }
                    } else {
                        p.wake.wait(&mut g);
                    }
                }
            };
            let Some(j) = j else {
                p.changed.store(false, Relaxed);
                (h.save)(self.gpu.cache_data());
                saved = Instant::now();
                continue;
            };
            match j {
                Job::Program(x) => {
                    self.compile(&x);
                    p.done.fetch_add(1, Relaxed);
                }
                Job::Pipeline(k) => {
                    self.ready(k);
                }
                Job::Front(x, flags) => {
                    if x.usable() && self.gpu.caps.parts {
                        self.make_front(x, flags);
                    }
                    p.done.fetch_add(1, Relaxed);
                }
                Job::Whole(k) => {
                    if k.vertex.usable() && k.pixel.is_none_or(|p| p.usable()) {
                        let _ = self.whole(&k).map_err(|e| log(1, &format!("{e} ({} + {})", k.vertex.name, k.pixel.map_or("nothing", |p| &p.name))));
                    }
                    p.done.fetch_add(1, Relaxed);
                }
                Job::Better(k) => {
                    if let Ok(x) = self.join(k, true) {
                        let old = k.now.swap(Box::into_raw(Box::new(x)), AcqRel);
                        if !old.is_null() {
                            // SAFETY: a box of `ready`'s or from here, taken out once.
                            self.bury(unsafe { Box::from_raw(old) });
                        }
                    }
                }
            }
            p.changed.store(true, Relaxed);
            p.jobs.lock().running -= 1;
        }
    }

    /// Compiles a program ahead; the device's cache has it afterwards.
    fn compile(&self, p: &Arc<Program>) {
        if !p.usable() {
            return;
        }
        if p.stage == Stage::Compute {
            self.compute(p);
            return;
        }
        if !self.gpu.caps.parts {
            return;
        }
        // (It lies ready on the disk: there in a moment when something is drawn with it.)
        if self.kept(p.id, if p.stage == Stage::Pixel { PIXEL } else { FRONT }).is_some_and(|(s, name)| s.has_key(&name)) {
            return;
        }
        let mut g = p.part.lock();
        if g.kept.is_some() || g.used.strong_count() != 0 {
            return;
        }
        let Some(x) = self.make_part(p) else { return };
        // How long one takes from the cache says whether parts must be kept: on the first few.
        if p.serial < 32 && !self.programs.keep.load(Relaxed) {
            drop(x);
            let t = Instant::now();
            let again = self.make_part(p);
            if t.elapsed() > Duration::from_millis(3) {
                log(0, &format!("programs stay compiled in memory: {:.1} ms from the cache", t.elapsed().as_secs_f64() * 1e3));
                self.programs.keep.store(true, Relaxed);
                g.kept = again.map(Arc::new);
            }
        } else if self.programs.keep.load(Relaxed) {
            g.kept = Some(Arc::new(x));
        }
    }

    fn make_part(&self, p: &Program) -> Option<Part> {
        if p.stage != Stage::Pixel {
            return self.make_front(p, 0);
        }
        let known = |k: &[u8]| self.gpu.part_known(&PipelineDesc { pixel: Some(&self.gpu.no_module()), samples: 1, ..Default::default() }, k);
        let make = || self.gpu.module(&p.shader().spirv).and_then(|m| self.gpu.part_pixel(&PipelineDesc { pixel: Some(&m), samples: 1, ..Default::default() }));
        self.made(p.id, PIXEL, known, make, |x| x.key().map(<[u8]>::to_vec)).map_err(|e| log(2, &format!("{e} ({})", p.name))).ok()
    }
    /// A vertex program's part of pipelines (`flags`: 1 wireframe, 2 clamped depth).
    fn make_front(&self, p: &Program, flags: u8) -> Option<Part> {
        fn of(m: &gpu::Module, flags: u8) -> PipelineDesc<'_> {
            PipelineDesc { vertex: Some(m), wireframe: flags & 1 != 0, clamp_depth: flags & 2 != 0, samples: 1, ..Default::default() }
        }
        let known = |k: &[u8]| self.gpu.part_known(&of(&self.gpu.no_module(), flags), k);
        let make = || self.gpu.module(&p.shader().spirv).and_then(|m| self.gpu.part_front(&of(&m, flags)));
        self.made(p.id, FRONT + (flags & 3), known, make, |x| x.key().map(<[u8]>::to_vec)).map_err(|e| log(2, &format!("{e} ({})", p.name))).ok()
    }

    /// A program's part, made if no helper has been there yet (from the cache if one has).
    fn part(&self, p: &Program) -> Option<Arc<Part>> {
        let mut g = p.part.lock();
        if let Some(x) = g.used.upgrade().or_else(|| g.kept.clone()) {
            return Some(x);
        }
        let x = Arc::new(self.make_part(p)?);
        g.used = Arc::downgrade(&x);
        if self.programs.keep.load(Relaxed) {
            g.kept = Some(x.clone());
        }
        Some(x)
    }

    fn front(&self, p: &Arc<Program>, flags: u8) -> Option<Arc<Part>> {
        if flags == 0 {
            return self.part(p);
        }
        let mut g = self.programs.fronts.lock();
        let k = (p.serial, flags);
        if let Some(x) = g.get(&k) {
            return x.clone();
        }
        let x = self.make_front(p, flags).map(Arc::new);
        g.insert(k, x.clone());
        x
    }

    /// A pipeline in one piece.
    fn whole(&self, k: &Kept) -> Result<Pipeline, String> {
        let d = k.key.desc();
        let known = |key: &[u8]| {
            let no = self.gpu.no_module();
            self.gpu.graphics_known(&PipelineDesc { vertex: Some(&no), pixel: k.pixel.map(|_| &no), ..d.clone() }, key)
        };
        let make = || {
            let v = self.gpu.module(&k.vertex.shader().spirv)?;
            let p = k.pixel.map(|p| self.gpu.module(&p.shader().spirv)).transpose()?;
            self.gpu.graphics(&PipelineDesc { vertex: Some(&v), pixel: p.as_ref(), ..d.clone() })
        };
        self.made(k.id(), WHOLE, known, make, |x| x.key().map(<[u8]>::to_vec))
    }
    fn join(&self, k: &Kept, best: bool) -> Result<Pipeline, String> {
        let d = k.key.desc();
        if !self.gpu.caps.parts {
            return self.whole(k);
        }
        // (A driver that fails at a part, or at joining them, may manage it in one piece.)
        match self.joined(k, &d, best) {
            Err(e) if !best => self.whole(k).inspect(|_| log(1, &format!("{e} ({}): made in one piece", k.vertex.name))),
            r => r,
        }
    }
    fn joined(&self, k: &Kept, d: &PipelineDesc, best: bool) -> Result<Pipeline, String> {
        let front = self.front(k.vertex, k.key.look.4 & 3).ok_or("no vertex program")?;
        let pixel = match k.pixel {
            Some(x) => self.part(x),
            None => self.programs.no_pixel.get_or_init(|| self.gpu.part_pixel(&PipelineDesc { samples: 1, ..Default::default() }).ok().map(Arc::new)).clone(),
        }
        .ok_or("no pixel program")?;
        let (input, output) = (self.gpu.part_input(d)?, self.gpu.part_output(d)?);
        self.gpu.join([Arc::new(input), front, pixel, Arc::new(output)], best)
    }

    /// The pipeline of a key, on its way: a helper makes it from now on.
    pub(crate) fn pipeline(&self, k: PipelineKey, vertex: &'static Arc<Program>, pixel: Option<&'static Arc<Program>>) -> &'static Kept {
        self.pipeline_for(k, vertex, pixel, false)
    }
    /// `ahead`: nothing is drawn with it yet.
    fn pipeline_for(&self, k: PipelineKey, vertex: &'static Arc<Program>, pixel: Option<&'static Arc<Program>>, ahead: bool) -> &'static Kept {
        if let Some(x) = self.programs.pipelines.read().get(&k) {
            return x;
        }
        let mut g = self.programs.pipelines.write();
        if let Some(x) = g.get(&k) {
            return x;
        }
        let x: &'static Kept = Box::leak(Box::new(Kept { now: AtomicPtr::new(std::ptr::null_mut()), refused: AtomicBool::new(false), making: Mutex::new(()), key: k.clone(), vertex, pixel }));
        g.insert(k, x);
        drop(g);
        if ahead {
            self.programs.jobs.lock().later.push_back(Job::Pipeline(x));
            self.programs.wake.notify_one();
        } else {
            self.ask(Job::Pipeline(x));
        }
        x
    }

    /// A pipeline, made here and now if nobody has yet; None: it can't be (said once).
    pub(crate) fn ready(&self, k: &'static Kept) -> Option<&'static Pipeline> {
        if let Some(p) = k.get() {
            return Some(p);
        }
        if k.refused.load(Acquire) {
            return None;
        }
        let _one = k.making.lock();
        if let Some(p) = k.get() {
            return Some(p);
        }
        let t = Instant::now();
        // (In one piece from the store, where it lies there: nothing better comes after that.)
        let whole = self.kept(k.id(), WHOLE).is_some_and(|(s, name)| s.has_key(&name)).then(|| self.whole(k).ok()).flatten();
        let best = whole.is_some();
        match whole.map_or_else(|| self.join(k, false), Ok) {
            Ok(p) => {
                let ns = t.elapsed().as_nanos() as u64;
                self.programs.ways[!best as usize].fetch_add(1 << 40 | (ns / 1000).min((1 << 30) - 1), Relaxed);
                self.waited(t, || format!("{} + {}{}", k.vertex.name, k.pixel.map_or("nothing", |p| &p.name), if best { ", whole from the store" } else { "" }));
                self.programs.made.fetch_add(1, Relaxed);
                self.programs.made_ns.fetch_add(ns, Relaxed);
                self.programs.slowest_ns.fetch_max(ns, Relaxed);
                self.programs.changed.store(true, Relaxed);
                k.now.store(Box::into_raw(Box::new(p)), Release);
                if self.gpu.caps.parts && !best {
                    if self.programs.store.get().is_some() {
                        // (Not made better while the game runs: NVIDIA's driver takes nothing that is kept of a program while another pipeline with it is being compiled, and everything else with that
                        // program waited for a second. It is written down instead, and made whole before the next start.)
                        self.programs.met.lock().push(k);
                    } else {
                        self.ask(Job::Better(k));
                    }
                }
            }
            Err(e) => {
                log(2, &format!("{e} ({} + {})", k.vertex.name, k.pixel.map_or("nothing", |p| &p.name)));
                k.refused.store(true, Release);
            }
        }
        k.get()
    }

    /// Something was waited for since `t` that a frame needs: said where a player would see it, the first so many times.
    fn waited(&self, t: Instant, what: impl FnOnce() -> String) {
        static SAID: AtomicU32 = AtomicU32::new(0);
        if t.elapsed() > Duration::from_millis(8) && SAID.fetch_add(1, Relaxed) < 200 {
            log(0, &format!("a program was made as something needed it, {:.1} ms: {}", t.elapsed().as_secs_f64() * 1e3, what()));
        }
    }
    /// The pipeline of a compute program, for a dispatch that needs it now.
    pub(crate) fn compute_now<'a>(&self, p: &'a Program) -> Option<&'a Pipeline> {
        if let Some(x) = p.compute.get() {
            return x.as_ref();
        }
        let t = Instant::now();
        let x = self.compute(p);
        self.waited(t, || p.name.clone());
        x
    }

    /// The form of a compute program that does many dispatches as one, once a helper has it ready (from when it is first wanted).
    pub(crate) fn many(&self, p: &Program) -> Option<&'static Arc<Program>> {
        let m = p.many.get_or_init(|| self.program_as(p, |o| o.many = true));
        m.compute.get()?.as_ref().map(|_| *m)
    }

    /// The pipeline of a compute program.
    pub(crate) fn compute<'a>(&self, p: &'a Program) -> Option<&'a Pipeline> {
        p.compute
            .get_or_init(|| {
                let s = p.shader();
                let make = || self.gpu.module(&s.spirv).and_then(|m| self.gpu.compute(&m, s.lanes));
                self.made(p.id, COMPUTE, |k| self.gpu.compute_known(k, s.lanes), make, |x| x.key().map(<[u8]>::to_vec)).map_err(|e| log(2, &format!("{e} ({})", p.name))).ok()
            })
            .as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_pipeline_is_made_for_can_be_written_down_and_read() {
        let mut blend = [Blend { enable: false, color: [2, 1, 1], alpha: [2, 1, 1], mask: 15 }; 8];
        let mut colors = [Format::NONE; 8];
        (colors[0], colors[1]) = (Format(10), Format(28));
        let layout = VertexLayout { attributes: vec![gpu::Attribute { location: 3, buffer: 1, format: Format(6), offset: 12 }], buffers: vec![(1, 32, false), (2, 16, true)] };
        for (topology, enabled) in [(Topology::Triangles, None), (Topology::TriangleStrip, Some(0)), (Topology::Points, Some(6)), (Topology::Patches(4), Some(7))] {
            blend.iter_mut().for_each(|b| b.enable = false);
            if let Some(i) = enabled {
                (blend[i].enable, blend[i].color, blend[i].mask) = (true, [5, 6, 1], 7);
            }
            let k = PipelineKey { programs: [4, 9], layout: Arc::new(layout.clone()), topology, look: (blend, colors, Format(40), 1, 2) };
            let t = k.write();
            assert!(t.split(' ').count() == 8 && PipelineKey::read([4, 9], &t).as_ref() == Some(&k), "{t}");
        }
        let k = PipelineKey { programs: [1, 0], layout: Arc::default(), topology: Topology::Triangles, look: Default::default() };
        assert_eq!(PipelineKey::read([1, 0], &k.write()), Some(k));
        assert!(PipelineKey::read([1, 0], "- - 3").is_none() && PipelineKey::read([1, 0], "- - 9 0 0 0 1 0").is_none());
    }
}
