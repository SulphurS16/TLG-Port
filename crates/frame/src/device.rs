//! What outlives a frame: resources and what they are made of, the memory frames write into, programs, and the running of tapes.

use crate::build::Piece;
use crate::crew::Crew;
use crate::profile::{Marks, Profile};
use crate::programs::{Helpers, Programs};
use crate::resource::{BufferDesc, Cpu, Resource, Store, TextureDesc, bind, image_desc};
use crate::tape::{Bound, KINDS, Tape};
use gpu::{Access, Buffer, Commands, Due, Gpu, Region, Rest, Submission};
use parking_lot::Mutex;
use std::any::Any;
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, Ordering::*};

/// Bytes of a piece of frames' memory.
pub(crate) const CHUNK: u64 = 4 << 20;
const MAX_CHUNKS: usize = 4096;

pub(crate) struct Chunk {
    pub buffer: Buffer,
    /// Larger than a piece, for one use.
    big: bool,
}

struct Uploads {
    cmd: Option<Commands>,
    /// All of it once more, should the driver have no memory for the recording in the end.
    again: Vec<Copying>,
    /// Memory for contents on their way, and how much of it is given out.
    staging: Option<(Arc<Buffer>, u64)>,
    /// Images written so far, to become readable when this is run.
    images: Vec<Arc<Resource>>,
    buffers: bool,
    /// The buffers written so far, by their serials: who writes one again comes after that.
    written: HashSet<u64>,
    bytes: u64,
}

type Copying = Box<dyn Fn(&mut Commands) + Send>;

impl Uploads {
    /// Records something, and remembers it.
    fn copy(&mut self, f: impl Fn(&mut Commands) + Send + 'static) {
        f(self.cmd.as_mut().expect("a batch begun"));
        self.again.push(Box::new(f));
    }
}

/// A piece of the memory for contents. Whoever asked for it fills it in its own time, and nobody waits for that: large ones take milliseconds.
struct Place {
    buffer: Arc<Buffer>,
    at: u64,
    bytes: u64,
}
impl Place {
    fn out(&mut self) -> &mut [u8] {
        // SAFETY: this piece is given out once, and lives as long as its buffer.
        unsafe { std::slice::from_raw_parts_mut(self.buffer.ptr().add(self.at as usize), self.bytes as usize) }
    }
}

/// What a part of an image is to it.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    /// The first: nothing in the image counts yet.
    First,
    /// Another of a new image, whose parts are written once each.
    Next,
    /// One that may have been written before.
    Again,
}

#[derive(Default)]
pub struct Stats {
    pub frames: AtomicU64,
    pub draws: AtomicU64,
    pub passes: AtomicU64,
    pub work: AtomicU64,
    pub steps: AtomicU64,
    pub stops: AtomicU64,
    /// Nanoseconds of making commands, of it waiting for pipelines, and of handing over.
    pub build_ns: AtomicU64,
    pub submit_ns: AtomicU64,
    pub refused: AtomicU64,
    /// Dispatches that went as one with others, and as how many.
    pub joined: [AtomicU64; 2],
    /// Nanoseconds the device worked on frames it has said the time of.
    pub device_ns: AtomicU64,
    pub device_frames: AtomicU64,
    /// Nanoseconds a tape of each kind takes the device, and whoever makes its commands and hands them over: the mean of the last ones.
    pub kinds: [[AtomicU64; 2]; KINDS],
}

/// A recording the card is through with.
#[derive(Clone, Copy, Debug)]
pub struct Timed {
    /// As its maker said (`Tape::kind`, `Tape::frame`).
    pub kind: u8,
    pub frame: u64,
    /// How long it lay before its commands were made, and when it was handed over.
    pub lay: std::time::Duration,
    pub handed: std::time::Instant,
    /// When it began and when it was over, by the card's clock.
    pub begun: u64,
    pub over: u64,
}
/// First contents of things that went by themselves, and work beside the drawing: kinds of their own, timed only while somebody looks (`TIME_ALL`).
pub const CONTENTS: u8 = 4;
pub const BESIDE: u8 = 5;
pub static TIME_ALL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Told of each.
pub static TIMED: std::sync::OnceLock<fn(&Timed)> = std::sync::OnceLock::new();
/// One the card hasn't said the times of yet: the two questions, its submission, and what is known of it.
struct Asked(u32, u32, u64, Timed);

/// What is copied from here on comes after what was copied before.
fn after_copies(c: &mut Commands) {
    c.buffers(Access::CopyTo, Access::CopyTo);
    c.barriers();
}

/// Lets a mean go on.
fn mean(m: &AtomicU64, ns: u64) {
    let old = m.load(Relaxed);
    m.store(if old == 0 { ns } else { (old * 15 + ns) / 16 }, Relaxed);
}

/// The commands of a tape that is run several times.
pub struct Made {
    pieces: Vec<Piece>,
    runs: u32,
    /// Asked by its last run.
    marks: Option<Marks>,
    /// The frame's memory it names; its number, and those that end with it.
    chunks: Vec<u32>,
    numbers: Vec<u64>,
    /// The last time it was run.
    last: u64,
    kind: u8,
    frame: u64,
    lay: std::time::Duration,
}

pub struct Device {
    pub gpu: &'static Gpu,
    chunks: Vec<AtomicPtr<Chunk>>,
    chunk_count: AtomicU32,
    free_chunks: Mutex<Vec<u32>>,
    /// Larger pieces no longer in use, with the frame since when.
    free_big: Mutex<Vec<(u64, u32)>>,
    /// Chunks a submission still reads.
    busy: Mutex<Vec<(u64, u32)>>,
    uploads: Mutex<Uploads>,
    pub(crate) programs: Programs,
    /// What was let go, until every tape begun before that has become commands. (Those then hold it back themselves.)
    graveyard: Rest<Box<dyn Any + Send>>,
    pub frame: AtomicU64,
    /// Beginnings and ends of frames the device hasn't said the time of yet.
    times: Mutex<VecDeque<Asked>>,
    pub(crate) zeros: Buffer,
    pub(crate) crew: Crew,
    tapes: Mutex<Vec<Tape>>,
    /// One submission after the other, in each order.
    running: Mutex<()>,
    running_beside: Mutex<()>,
    /// The last submission that gave buffers their first contents: work beside the drawing comes after it.
    uploaded: AtomicU64,
    /// Such contents that were taken for a submission which hasn't been handed over yet.
    uploading: AtomicU64,
    pub stats: Stats,
    pub(crate) profile: Mutex<Profile>,
    /// Small dispatches of one program go to the device as one.
    pub joins: AtomicBool,
    /// Recordings that couldn't be made whole, and weren't sent.
    pub(crate) lost: AtomicU64,
}

impl Device {
    /// `crew`: threads that help make commands.
    pub fn new(gpu: &'static Gpu, helpers: Helpers, crew: usize) -> Result<&'static Device, String> {
        let d = Device {
            gpu,
            chunks: (0..MAX_CHUNKS).map(|_| AtomicPtr::new(std::ptr::null_mut())).collect(),
            chunk_count: AtomicU32::new(0),
            free_chunks: Mutex::new(Vec::new()),
            free_big: Mutex::new(Vec::new()),
            busy: Mutex::new(Vec::new()),
            uploads: Mutex::new(Uploads { cmd: None, again: Vec::new(), staging: None, images: Vec::new(), buffers: false, written: HashSet::new(), bytes: 0 }),
            programs: Programs::new(),
            graveyard: Rest::default(),
            frame: AtomicU64::new(1),
            times: Mutex::new(VecDeque::new()),
            zeros: gpu.buffer(65536, true)?,
            crew: Crew::new(crew),
            tapes: Mutex::new(Vec::new()),
            running: Mutex::new(()),
            running_beside: Mutex::new(()),
            uploaded: AtomicU64::new(0),
            uploading: AtomicU64::new(0),
            stats: Stats::default(),
            profile: Mutex::default(),
            joins: AtomicBool::new(true),
            lost: AtomicU64::new(0),
        };
        let d: &'static Device = Box::leak(Box::new(d));
        let zeros = gpu.patiently(|| {
            let mut c = gpu.commands()?;
            c.fill_buffer(&d.zeros, 0, 65536, 0);
            c.buffers(Access::CopyTo, Access::Arguments);
            Ok(c.finish())
        });
        if zeros.broken() {
            return Err("no memory for the first recording".into());
        }
        gpu.submit(vec![zeros], &[], None)?;
        d.start_helpers(helpers);
        Ok(d)
    }

    // --- Resources ----------------------------------------------------------------------------------------------------

    /// Keeps something for the tapes and recordings that may still name it.
    pub fn bury<T: Send + 'static>(&self, x: T) {
        self.graveyard.put(Box::new(x));
    }
    /// A tape begins to name things: its number (`Tape::number`).
    pub(crate) fn begun(&self) -> u64 {
        self.graveyard.begin()
    }
    /// It is commands now, or was thrown away.
    fn done_with(&self, t: &mut Tape) {
        if t.number != 0 {
            self.graveyard.end(std::mem::take(&mut t.number));
        }
        t.holds.drain(..).for_each(|n| self.graveyard.end(n));
    }

    /// `count`: elements appended to it so far, for a buffer that counts them.
    /// `fill` writes its contents; without it there is nothing in it.
    pub fn buffer(&self, d: BufferDesc, fill: Option<&mut dyn FnMut(&mut [u8])>, count: Option<u32>) -> Result<Arc<Resource>, String> {
        let table = d.bind & (bind::SHADER | bind::UNORDERED | bind::STREAM) != 0;
        let b = if d.cpu == Cpu::Reads { self.gpu.readback_buffer(d.size as u64)? } else { self.gpu.buffer(d.size as u64, table)? };
        let mut r = Resource::new(Store::Buffer(b), Some(d), None);
        if count.is_some() {
            r.counter = Some(self.gpu.buffer(16, true)?);
        }
        let r = Arc::new(r);
        if let Some(n) = count {
            let mut p = self.place(16)?;
            p.out().fill(0);
            p.out()[..4].copy_from_slice(&n.to_le_bytes());
            self.copy_from(p, |u, b, at| {
                Self::to_buffers(u);
                let (b, r) = (b.clone(), r.clone());
                u.copy(move |c| c.copy_buffer(&b, at, r.counter.as_ref().expect("a count"), 0, 16));
            })?;
        }
        match fill {
            Some(f) => self.upload_buffer(&r, d.size, f)?,
            // (Video memory holds what was there before; a program that reads what nobody wrote is to find zeros, every time.)
            None if d.cpu != Cpu::Reads => self.clean(|u| {
                Self::to_buffers(u);
                u.written.insert(r.serial);
                let r = r.clone();
                u.copy(move |c| c.fill_buffer(r.raw_buffer().unwrap(), 0, (d.size as u64).next_multiple_of(4).min(r.raw_buffer().unwrap().size), 0));
            })?,
            // SAFETY: new memory the processor sees, as large as asked for.
            None => unsafe { r.raw_buffer().unwrap().ptr().write_bytes(0, d.size as usize) },
        }
        Ok(r)
    }

    /// `fill`: writes level `mip` of layer `layer` (slices of a 3D image one after another) as tight rows of blocks. Without it the
    /// image is black and empty.
    pub fn texture(&self, d: TextureDesc, fill: Option<&mut dyn FnMut(u32, u32, &mut [u8])>) -> Result<Arc<Resource>, String> {
        let i = self.gpu.image(&image_desc(&d))?;
        let r = Arc::new(Resource::new(Store::Image(i), None, Some(d)));
        match fill {
            Some(f) if d.samples <= 1 => {
                let mut part = Part::First;
                for layer in 0..d.layers {
                    for mip in 0..d.mips {
                        let size = d.size(mip);
                        let (rows, row) = d.format.rows(size[0], size[1]);
                        let bytes = rows as u64 * row as u64 * size[2] as u64;
                        let mut p = self.place(bytes)?;
                        f(mip, layer, p.out());
                        self.copy_from(p, |u, b, at| {
                            Self::writable(u, &r, part);
                            let (b, r) = (b.clone(), r.clone());
                            u.copy(move |c| c.copy_to_image(&b, at, 0, 0, r.image().unwrap(), &Region { mip, layer, layers: 1, offset: [0; 3], size }, false));
                        })?;
                        part = Part::Next;
                    }
                }
            }
            _ => self.clean(|u| {
                Self::writable(u, &r, Part::First);
                let r = r.clone();
                u.copy(move |c| {
                    let i = r.image().unwrap();
                    for m in 0..d.mips {
                        if r.is_depth() {
                            c.clear_depth(i, m, 0, d.layers, Some(0.0), Some(0));
                        } else if d.format.class() == gpu::FormatClass::Color {
                            c.clear_image(i, m, 0, d.layers, [0; 4]);
                        }
                    }
                });
            })?,
        }
        Ok(r)
    }

    /// New contents for one level and layer (of a volume all its slices) of an image only programs read: there before anything
    /// recorded that hasn't run yet. `f` writes tight rows of blocks.
    pub fn upload_texture(&self, r: &Arc<Resource>, mip: u32, layer: u32, f: impl FnOnce(&mut [u8])) -> Result<(), String> {
        let d = r.texture.ok_or("pixels for a buffer")?;
        let size = d.size(mip);
        let (rows, row) = d.format.rows(size[0], size[1]);
        let mut p = self.place(rows as u64 * row as u64 * size[2] as u64)?;
        f(p.out());
        self.copy_from(p, |u, b, at| {
            Self::writable(u, r, Part::Again);
            let (b, r) = (b.clone(), r.clone());
            u.copy(move |c| c.copy_to_image(&b, at, 0, 0, r.image().unwrap(), &Region { mip, layer, layers: 1, offset: [0; 3], size }, false));
        })
    }

    fn clean(&self, f: impl FnOnce(&mut Uploads)) -> Result<(), String> {
        let mut u = self.uploads.lock();
        self.begin_uploads(&mut u)?;
        f(&mut u);
        Ok(())
    }

    fn begin_uploads(&self, u: &mut Uploads) -> Result<(), String> {
        if u.cmd.is_none() {
            u.cmd = Some(self.gpu.commands()?);
        }
        Ok(())
    }

    /// This batch writes buffers. (One that was emptied by the last batch may get its contents by this one: after that.)
    fn to_buffers(u: &mut Uploads) {
        if !std::mem::replace(&mut u.buffers, true) {
            u.copy(after_copies);
        }
    }

    /// An image of this batch of uploads, made ready for a part of it to be written.
    fn writable(u: &mut Uploads, r: &Arc<Resource>, part: Part) {
        let first = !u.images.iter().any(|x| Arc::ptr_eq(x, r));
        // (One that was made empty in this batch is written again: without an order between the two it could stay empty. Found by the validation layer on 2026-12-26. And a new image's parts may be
        // spread over two batches: the second begins with what the first has left in it.)
        if first || part == Part::Again {
            let r = r.clone();
            u.copy(move |c| {
                c.image(r.image().unwrap(), if !first { Access::CopyTo } else if part == Part::First { Access::Nothing } else { r.read_access() }, Access::CopyTo);
                c.barriers();
            });
        }
        if first {
            u.images.push(r.clone());
        }
    }

    /// Memory for so many bytes of contents.
    fn place(&self, bytes: u64) -> Result<Place, String> {
        let need = bytes.next_multiple_of(64);
        let take = |u: &mut Uploads| {
            let s = u.staging.as_mut().filter(|s| s.1 + need <= s.0.size)?;
            s.1 += need;
            Some(Place { buffer: s.0.clone(), at: s.1 - need, bytes })
        };
        if let Some(p) = take(&mut self.uploads.lock()) {
            return Ok(p);
        }
        let new = Arc::new(self.gpu.staging_buffer(need.max(16 << 20))?);
        let mut u = self.uploads.lock();
        // (Another thread may have been here as well: what is left of its one, or of the last, is as good. The one that goes lives until all its pieces have been copied.)
        if let Some(p) = take(&mut u) {
            return Ok(p);
        }
        u.staging = Some((new, need));
        Ok(Place { buffer: u.staging.as_ref().unwrap().0.clone(), at: 0, bytes })
    }
    /// What was written there goes where `f` has the next batch of uploads copy it.
    fn copy_from(&self, p: Place, f: impl FnOnce(&mut Uploads, &Arc<Buffer>, u64)) -> Result<(), String> {
        self.clean(|u| {
            u.bytes += p.bytes;
            f(u, &p.buffer, p.at)
        })
    }

    /// Contents for a buffer no tape has used yet: its first `bytes` bytes, which `f` writes.
    pub fn upload_buffer(&self, r: &Arc<Resource>, bytes: u32, f: impl FnOnce(&mut [u8])) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        let mut p = self.place(bytes as u64)?;
        f(p.out());
        self.copy_from(p, |u, b, at| {
            Self::to_buffers(u);
            if !u.written.insert(r.serial) {
                u.copy(after_copies);
            }
            let (b, r) = (b.clone(), r.clone());
            u.copy(move |c| c.copy_buffer(&b, at, r.raw_buffer().unwrap(), 0, bytes as u64));
        })
    }

    /// What was given to resources outside of recordings, to be submitted next, and whether buffers are among them: whoever takes those says when they have been (`handed_over`).
    fn take_uploads(&'static self) -> Option<(Submission, bool)> {
        let mut u = self.uploads.lock();
        let mut c = u.cmd.take()?;
        if u.buffers {
            self.uploading.fetch_add(1, AcqRel);
        }
        let images = std::mem::take(&mut u.images);
        u.written.clear();
        let buffers = std::mem::take(&mut u.buffers);
        let again = std::mem::take(&mut u.again);
        let bytes = std::mem::take(&mut u.bytes);
        drop(u);
        if bytes > 64 << 20 {
            crate::say(0, &format!("contents of {} MiB in {} pieces go to the card at once", bytes >> 20, again.len()));
        }
        let end = |c: &mut Commands| {
            for r in &images {
                c.image(r.image().unwrap(), Access::CopyTo, r.read_access());
            }
            if buffers {
                c.buffers(Access::CopyTo, Access::Arguments);
            }
        };
        end(&mut c);
        let mut s = c.finish();
        if s.broken() {
            crate::say(1, &format!("contents for the card, {} pieces, are recorded again", again.len()));
            s = self.gpu.patiently(|| {
                let mut c = self.gpu.commands()?;
                again.iter().for_each(|f| f(&mut c));
                end(&mut c);
                Ok(c.finish())
            });
        }
        // (They need nothing of what is sent with them.)
        Some((s.apart(), buffers))
    }

    /// The contents that came since the last submission, in front of what is submitted now: whether buffers are among them, and where the card notes its time for them, while somebody looks.
    fn with_uploads(&'static self, subs: &mut Vec<Submission>) -> Result<(bool, Option<(u32, u32)>), String> {
        let Some((s, buffers)) = self.take_uploads() else { return Ok((false, None)) };
        let mut came = None;
        if TIME_ALL.load(Relaxed)
            && let (Some(a), Some(b)) = (self.gpu.query(gpu::Query::Time), self.gpu.query(gpu::Query::Time))
        {
            subs.push(self.note_time(a)?);
            subs.push(s);
            subs.push(self.note_time(b)?);
            came = Some((a, b));
        } else {
            subs.push(s);
        }
        Ok((buffers, came))
    }
    fn contents_asked(&self, came: Option<(u32, u32)>, n: u64) {
        if let Some((a, b)) = came {
            self.times.lock().push_back(Asked(a, b, n, Timed { kind: CONTENTS, frame: 0, lay: Default::default(), handed: std::time::Instant::now(), begun: 0, over: 0 }));
        }
    }

    /// A recording that only notes the time.
    fn note_time(&'static self, q: u32) -> Result<Submission, String> {
        let mut c = self.gpu.commands()?;
        c.note_time(q);
        Ok(c.finish().apart())
    }

    /// The first contents of buffers are part of submission `n`.
    fn handed_over(&self, n: u64) {
        self.uploaded.fetch_max(n, AcqRel);
        self.uploading.fetch_sub(1, AcqRel);
    }

    // --- Frames' memory -----------------------------------------------------------------------------------------------

    pub(crate) fn chunk(&self, id: u32) -> &'static Chunk {
        // SAFETY: chunks in use are never freed.
        unsafe { &*self.chunks[id as usize].load(Acquire) }
    }

    pub(crate) fn take_chunk(&self, bytes: u64) -> Result<u32, String> {
        let big = bytes > CHUNK;
        if !big {
            if let Some(c) = self.free_chunks.lock().pop() {
                return Ok(c);
            }
        } else {
            // (The same few sizes are asked for again and again: one of those, not just any that is large enough.)
            let mut g = self.free_big.lock();
            if let Some(i) = g.iter().position(|f| self.chunk(f.1).buffer.size == bytes.next_multiple_of(16)) {
                return Ok(g.swap_remove(i).1);
            }
        }
        let buffer = if big { self.gpu.staging_buffer(bytes)? } else { self.gpu.upload_buffer(CHUNK)? };
        let c = Box::into_raw(Box::new(Chunk { buffer, big }));
        // (Numbers of big ones freed before are taken again.)
        for i in 0..self.chunk_count.load(Acquire) as usize {
            if self.chunks[i].compare_exchange(std::ptr::null_mut(), c, AcqRel, Relaxed).is_ok() {
                return Ok(i as u32);
            }
        }
        let i = self.chunk_count.fetch_add(1, AcqRel);
        if i as usize >= MAX_CHUNKS {
            return Err("frames hold too much memory".into());
        }
        match self.chunks[i as usize].compare_exchange(std::ptr::null_mut(), c, AcqRel, Relaxed) {
            Ok(_) => Ok(i),
            Err(_) => {
                // SAFETY: never shared. (Another thread looking for a free number took this one meanwhile.)
                drop(unsafe { Box::from_raw(c) });
                self.take_chunk(bytes)
            }
        }
    }

    fn give_chunk(&self, id: u32) {
        if self.chunk(id).big {
            self.free_big.lock().push((self.frame.load(Relaxed), id));
        } else {
            self.free_chunks.lock().push(id);
        }
    }

    // --- Running ------------------------------------------------------------------------------------------------------

    pub(crate) fn tape(&self) -> Tape {
        self.tapes.lock().pop().unwrap_or_default()
    }

    /// Runs a finished tape after everything before it in its order. Returns the submission's number.
    pub fn run(&'static self, mut t: Tape) -> Result<u64, String> {
        for l in t.late.drain(..) {
            // SAFETY: both were good when this was asked for, and are to stay so until now (`Recorder::late`).
            unsafe { std::ptr::copy_nonoverlapping(l.from, l.to, l.size) };
        }
        let r = if t.beside { self.run_beside(&mut t) } else { self.run_drawing(&mut t) };
        self.done_with(&mut t);
        if r.is_ok() {
            t.clear();
            self.tapes.lock().push(t);
        }
        r
    }

    fn run_drawing(&'static self, t: &mut Tape) -> Result<u64, String> {
        let _one = self.running.lock();
        let t0 = std::time::Instant::now();
        let lay = t.given.map_or(Default::default(), |g| t0 - g);
        let mut subs = Vec::new();
        let begun = self.gpu.query(gpu::Query::Time);
        if let Some(q) = begun {
            subs.push(self.note_time(q)?);
        }
        let mut first = false;
        if let Some((s, buffers)) = self.take_uploads() {
            subs.push(s);
            first = buffers;
        }
        let (draws, passes, work, steps) = t.counts();
        let marks = self.marks(t);
        let mut l = Vec::new();
        let stops = self.build(t, &mut l, false, marks.as_ref())?;
        if !self.pieces(&l, 1, &mut subs) {
            subs.push(self.only_order(t));
        }
        drop(l);
        let mut asked = None;
        if let Some(a) = begun {
            match self.gpu.query(gpu::Query::Time) {
                Some(b) => {
                    subs.push(self.note_time(b)?);
                    asked = Some((a, b));
                }
                None => self.gpu.forget(gpu::Query::Time, a),
            }
        }
        if let Some(f) = t.last.take() {
            f();
        }
        let t1 = std::time::Instant::now();
        let n = self.gpu.submit(subs, &[], None)?;
        if let Some((a, b)) = asked {
            self.times.lock().push_back(Asked(a, b, n, Timed { kind: t.kind, frame: t.frame, lay, handed: t1, begun: 0, over: 0 }));
        }
        if first {
            self.handed_over(n);
        }
        let s = &self.stats;
        for (to, v) in [(&s.draws, draws), (&s.passes, passes), (&s.work, work), (&s.steps, steps), (&s.stops, stops)] {
            to.fetch_add(v as u64, Relaxed);
        }
        s.build_ns.fetch_add((t1 - t0).as_nanos() as u64, Relaxed);
        if let Some(m) = marks {
            self.asked(m, t.kind, n);
        }
        s.submit_ns.fetch_add(t1.elapsed().as_nanos() as u64, Relaxed);
        mean(&s.kinds[t.kind as usize % KINDS][1], t0.elapsed().as_nanos() as u64);
        self.busy.lock().extend(t.chunks.iter().map(|&c| (n, c)));
        Ok(n)
    }

    /// Makes a tape's commands, to be run several times one after the other: it leaves everything as it finds it (`Recorder::close`). What it names stays until `forget`.
    pub fn make(&'static self, mut t: Tape) -> Result<Made, String> {
        let t0 = std::time::Instant::now();
        let lay = t.given.map_or(Default::default(), |g| t0 - g);
        for l in t.late.drain(..) {
            // SAFETY: as in `run`.
            unsafe { std::ptr::copy_nonoverlapping(l.from, l.to, l.size) };
        }
        let (draws, passes, work, steps) = t.counts();
        let mut pieces = Vec::new();
        let marks = self.marks(&t);
        let stops = self.build(&mut t, &mut pieces, true, marks.as_ref());
        let m = Made { pieces, runs: 0, marks, chunks: std::mem::take(&mut t.chunks), numbers: t.holds.drain(..).chain((t.number != 0).then_some(t.number)).collect(), last: 0, kind: t.kind, frame: t.frame, lay };
        t.number = 0;
        t.clear();
        self.tapes.lock().push(t);
        let s = &self.stats;
        match stops {
            Ok(n) => {
                for (to, v) in [(&s.draws, draws), (&s.passes, passes), (&s.work, work), (&s.steps, steps), (&s.stops, n)] {
                    to.fetch_add(v as u64, Relaxed);
                }
                let ns = t0.elapsed().as_nanos() as u64;
                s.build_ns.fetch_add(ns, Relaxed);
                mean(&s.kinds[m.kind as usize % KINDS][1], ns);
                Ok(m)
            }
            Err(e) => {
                self.forget(m);
                Err(e)
            }
        }
    }

    /// How many recordings weren't sent, because the driver had no memory for all of them: whoever keeps something they were to make makes it again.
    pub fn lost_recordings(&self) -> u64 {
        self.lost.load(Relaxed)
    }

    /// Runs it, after what `before` records for this time. Returns the submission's number.
    pub fn run_made(&'static self, m: &mut Made, mut before: impl FnMut(&mut Commands)) -> Result<u64, String> {
        let _one = self.running.lock();
        let t0 = std::time::Instant::now();
        let mut subs = Vec::with_capacity(m.pieces.len() + 5);
        let (first, came) = self.with_uploads(&mut subs)?;
        let begun = self.gpu.query(gpu::Query::Time);
        if let Some(q) = begun {
            subs.push(self.note_time(q)?);
        }
        subs.push(self.gpu.patiently(|| {
            let mut c = self.gpu.commands()?;
            before(&mut c);
            Ok(c.finish())
        }));
        m.runs += 1;
        // (A run that can't be sent leaves everything as it found it, as one that is sent does: `Recorder::close`.)
        self.pieces(&m.pieces, m.runs, &mut subs);
        let mut asked = None;
        if let Some(a) = begun {
            match self.gpu.query(gpu::Query::Time) {
                Some(b) => {
                    subs.push(self.note_time(b)?);
                    asked = Some((a, b, std::time::Instant::now()));
                }
                None => self.gpu.forget(gpu::Query::Time, a),
            }
        }
        let n = self.gpu.submit(subs, &[], None)?;
        if let Some((a, b, handed)) = asked {
            self.times.lock().push_back(Asked(a, b, n, Timed { kind: m.kind, frame: m.frame, lay: m.lay, handed, begun: 0, over: 0 }));
        }
        if first {
            self.handed_over(n);
        }
        self.contents_asked(came, n);
        m.last = n;
        self.stats.submit_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        Ok(n)
    }

    /// It isn't run any more: what it names may go once the device is through with it.
    pub fn forget(&self, m: Made) {
        self.busy.lock().extend(m.chunks.iter().map(|&c| (m.last, c)));
        if let Some(q) = m.marks.filter(|_| m.last != 0) {
            self.asked(q, m.kind, m.last);
        }
        drop(m.pieces);
        m.numbers.iter().for_each(|&n| self.graveyard.end(n));
    }

    /// Runs a tape beside the drawing: everything that is drawn by tapes run from now on comes after it. It comes after nothing but the
    /// first contents of buffers; that drawing still under way has no use for what it writes is for who records it to know.
    fn run_beside(&'static self, t: &mut Tape) -> Result<u64, String> {
        let _one = self.running_beside.lock();
        // (Also what the drawing has taken along and not handed over yet: the loader moves buffers by copies here. Such a copy ran before its target's first contents, zeros, which then
        // lay on top of it for good: whole bodies were missing after an area was loaded again, until 2026-12-25.)
        let pending = {
            let u = self.uploads.lock();
            u.cmd.is_some() && u.buffers || self.uploading.load(Acquire) != 0
        };
        if pending {
            let _drawing = self.running.lock();
            if let Some((s, buffers)) = self.take_uploads() {
                let n = self.timed(CONTENTS, vec![s], |c| self.gpu.submit(c, &[], None), || self.gpu.commands())?;
                if buffers {
                    self.handed_over(n);
                }
            }
        }
        let s = self.build_beside(t, !self.gpu.caps.beside)?;
        let n = self.timed(BESIDE, vec![s], |c| self.gpu.submit_beside(c, self.uploaded.load(Acquire)), || self.gpu.commands_beside())?;
        self.busy.lock().extend(t.chunks.iter().map(|&c| (n, c)));
        Ok(n)
    }

    /// Hands recordings over, between two that note the card's time while somebody looks.
    fn timed(&'static self, kind: u8, mut l: Vec<Submission>, send: impl FnOnce(Vec<Submission>) -> Result<u64, String>, make: impl Fn() -> Result<Commands, String>) -> Result<u64, String> {
        let mut asked = None;
        if TIME_ALL.load(Relaxed)
            && let (Some(a), Some(b)) = (self.gpu.query(gpu::Query::Time), self.gpu.query(gpu::Query::Time))
        {
            let note = |q: u32| make().map(|mut c| {
                c.note_time(q);
                c.finish().apart()
            });
            l.insert(0, note(a)?);
            l.push(note(b)?);
            asked = Some((a, b));
        }
        let handed = std::time::Instant::now();
        let n = send(l)?;
        if let Some((a, b)) = asked {
            self.times.lock().push_back(Asked(a, b, n, Timed { kind, frame: 0, lay: Default::default(), handed, begun: 0, over: 0 }));
        }
        Ok(n)
    }

    /// Runs one recording of the caller's own after everything so far (a copy out for a picture, say), waiting for and signalling
    /// what a window's images ask for.
    pub fn run_for(&'static self, wait: &[gpu::Semaphore], signal: Option<gpu::Semaphore>, mut f: impl FnMut(&mut Commands)) -> Result<u64, String> {
        let _one = self.running.lock();
        let mut subs = Vec::new();
        let (first, came) = self.with_uploads(&mut subs)?;
        subs.push(self.gpu.patiently(|| {
            let mut c = self.gpu.commands()?;
            f(&mut c);
            Ok(c.finish())
        }));
        let n = self.gpu.submit(subs, wait, signal)?;
        if first {
            self.handed_over(n);
        }
        self.contents_asked(came, n);
        Ok(n)
    }

    /// Once a frame: gives back what is no longer used.
    pub fn end_frame(&self) {
        let frame = self.frame.fetch_add(1, AcqRel) + 1;
        self.stats.frames.fetch_add(1, Relaxed);
        let mut back = Vec::new();
        self.gpu.finished();
        self.busy.lock().retain(|&(n, c)| {
            let over = self.gpu.over(n);
            if over {
                back.push(c);
            }
            !over
        });
        back.into_iter().for_each(|c| self.give_chunk(c));
        {
            let mut g = self.times.lock();
            while let Some(&Asked(a, b, n, told)) = g.front() {
                // (The second is there only once the first is.)
                let done = self.gpu.over(n);
                let Some(y) = self.gpu.answer(gpu::Query::Time, b) else {
                    if !done {
                        break;
                    }
                    // (A recording of the two was left out: nobody will answer.)
                    [a, b].iter().for_each(|&q| self.gpu.forget(gpu::Query::Time, q));
                    g.pop_front();
                    continue;
                };
                let x = self.gpu.answer(gpu::Query::Time, a).unwrap_or(y);
                let ns = (y.saturating_sub(x) as f64 * self.gpu.caps.timestamps_ns) as u64;
                if let Some(f) = TIMED.get() {
                    f(&Timed { begun: x, over: y, ..told });
                }
                if (told.kind as usize) < KINDS {
                    self.stats.device_ns.fetch_add(ns, Relaxed);
                    mean(&self.stats.kinds[told.kind as usize][0], ns);
                    self.stats.device_frames.fetch_add(1, Relaxed);
                }
                g.pop_front();
            }
        }
        // (Dropped outside of its lock: what goes may let other things go.)
        let Due { over, lost } = self.graveyard.due(|| [0; 2], [0; 2], std::time::Instant::now());
        if let Some(n) = lost {
            crate::say(1, &format!("tape {n} wasn't run for half a minute: what was let go since doesn't wait for it any longer"));
        }
        drop(over);
        // Large pieces nobody has wanted for a while are given back.
        self.free_big.lock().retain(|&(since, id)| {
            let keep = since + 300 > frame;
            if !keep {
                let p = self.chunks[id as usize].swap(std::ptr::null_mut(), AcqRel);
                // SAFETY: the device is past it and nothing names it.
                drop(unsafe { Box::from_raw(p) });
            }
            keep
        });
        self.gpu.collect();
    }

    /// The whole of a buffer that stands for what isn't bound.
    pub fn nothing(&self) -> Bound {
        Bound::new(&self.zeros, 0, 65536)
    }

    /// Pipelines made so far, the time that took and the slowest since the last look, in nanoseconds.
    pub fn pipelines_made(&self) -> (u64, u64, u64) {
        (self.programs.made.load(Relaxed), self.programs.made_ns.load(Relaxed), self.programs.slowest_ns.swap(0, Relaxed))
    }

    /// Pipelines that came whole from the store, and those joined from parts, since the last look: how many, and milliseconds for one. (Whoever made them, helpers too.)
    pub fn pipelines_by_way(&self) -> [(u64, f64); 2] {
        self.programs.ways.each_ref().map(|w| {
            let w = w.swap(0, Relaxed);
            (w >> 40, (w & ((1 << 40) - 1)) as f64 / 1e3 / (w >> 40).max(1) as f64)
        })
    }

    /// Of the blocks of frames' memory those on the card itself, and all.
    pub fn chunks_on_card(&self) -> (usize, usize) {
        // SAFETY: as in `frame_memory`.
        let l = || (0..self.chunk_count.load(Acquire) as usize).filter_map(|i| unsafe { self.chunks[i].load(Acquire).as_ref() });
        (l().filter(|c| c.buffer.on_card()).count(), l().count())
    }
    /// Bytes of frames' memory made so far.
    pub fn frame_memory(&self) -> u64 {
        (0..self.chunk_count.load(Acquire) as usize).filter_map(|i| unsafe { self.chunks[i].load(Acquire).as_ref() }).map(|c| c.buffer.size).sum()
    }
}
