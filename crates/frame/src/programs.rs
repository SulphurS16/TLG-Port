//! Programs and pipelines. A program is translated and compiled by helpers of the device's own from the moment it is known; a draw
//! joins what is ready into its pipeline at once, and a helper makes a better one of it later. So the first time something is
//! drawn costs no more than the next, unless it comes before the helpers got there.

use crate::device::Device;
use crate::say as log;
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
    /// Keeps the pipeline cache for the next start.
    pub save: fn(Vec<u8>),
}

pub struct Program {
    pub serial: u32,
    /// What notes and tools call it by.
    pub name: String,
    pub stage: Stage,
    file: Arc<[u8]>,
    options: Options,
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
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct PipelineKey {
    pub programs: [u32; 2],
    pub layout: Arc<VertexLayout>,
    pub topology: Topology,
    pub look: Look,
}
impl PipelineKey {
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
    Pipeline(&'static Kept),
    Better(&'static Kept),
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
    /// Whether parts are kept: where making one again from the cache takes long.
    keep: AtomicBool,
    pub asked: AtomicU32,
    pub done: AtomicU32,
    /// Something has been compiled since the cache was last kept.
    changed: AtomicBool,
    pub made: AtomicU64,
    pub made_ns: AtomicU64,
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
            keep: AtomicBool::new(false),
            asked: AtomicU32::new(0),
            done: AtomicU32::new(0),
            changed: AtomicBool::new(false),
            made: AtomicU64::new(0),
            made_ns: AtomicU64::new(0),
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
            Job::Better(_) => g.later.push_back(j),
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
                    if saves && g.running == 0 && p.changed.load(Relaxed) && saved.elapsed() > Duration::from_secs(10) {
                        break None;
                    }
                    if saves {
                        p.wake.wait_for(&mut g, Duration::from_secs(5));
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
        let pixel = p.stage == Stage::Pixel;
        let r = self.gpu.module(&p.shader().spirv).and_then(|m| {
            let d = PipelineDesc { vertex: (!pixel).then_some(&m), pixel: pixel.then_some(&m), samples: 1, ..Default::default() };
            if pixel { self.gpu.part_pixel(&d) } else { self.gpu.part_front(&d) }
        });
        r.map_err(|e| log(2, &format!("{e} ({})", p.name))).ok()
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
        let r = self.gpu.module(&p.shader().spirv).and_then(|m| self.gpu.part_front(&PipelineDesc { vertex: Some(&m), wireframe: flags & 1 != 0, clamp_depth: flags & 2 != 0, samples: 1, ..Default::default() }));
        let x = r.map_err(|e| log(2, &format!("{e} ({})", p.name))).ok().map(Arc::new);
        g.insert(k, x.clone());
        x
    }

    fn join(&self, k: &Kept, best: bool) -> Result<Pipeline, String> {
        let d = k.key.desc();
        let whole = || {
            let v = self.gpu.module(&k.vertex.shader().spirv)?;
            let p = k.pixel.map(|p| self.gpu.module(&p.shader().spirv)).transpose()?;
            self.gpu.graphics(&PipelineDesc { vertex: Some(&v), pixel: p.as_ref(), ..d.clone() })
        };
        if !self.gpu.caps.parts {
            return whole();
        }
        // (A driver that fails at a part, or at joining them, may manage it in one piece.)
        match self.joined(k, &d, best) {
            Err(e) if !best => whole().inspect(|_| log(1, &format!("{e} ({}): made in one piece", k.vertex.name))),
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
        self.ask(Job::Pipeline(x));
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
        match self.join(k, false) {
            Ok(p) => {
                let ns = t.elapsed().as_nanos() as u64;
                self.programs.made.fetch_add(1, Relaxed);
                self.programs.made_ns.fetch_add(ns, Relaxed);
                self.programs.slowest_ns.fetch_max(ns, Relaxed);
                self.programs.changed.store(true, Relaxed);
                k.now.store(Box::into_raw(Box::new(p)), Release);
                if self.gpu.caps.parts {
                    self.ask(Job::Better(k));
                }
            }
            Err(e) => {
                log(2, &format!("{e} ({} + {})", k.vertex.name, k.pixel.map_or("nothing", |p| &p.name)));
                k.refused.store(true, Release);
            }
        }
        k.get()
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
                self.gpu.module(&s.spirv).and_then(|m| self.gpu.compute(&m, s.lanes)).map_err(|e| log(2, &format!("{e} ({})", p.name))).ok()
            })
            .as_ref()
    }
}
