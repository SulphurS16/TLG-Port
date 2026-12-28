//! What the driver made of a program, handed out in pieces and taken back in another run (`VK_KHR_pipeline_binary`). Each piece stands for
//! itself, so whoever keeps them can keep each program apart.
//!
//! **NVIDIA's dictionary.** After some 870 programs a process of NVIDIA's driver (621.40) begins to pack its pieces with a dictionary it makes
//! for itself (zstd's, 2 MB), gives that along as one more piece, the same name in every process, and then doesn't take it back in another one:
//! whatever was packed with it is lost to all other processes. So such a piece is unpacked with the dictionary it came with and kept without one
//! (`plain`), and handed back as a frame of zstd's that holds the program as it is (`framed`): the driver takes that as it takes the small
//! programs it packs without a dictionary itself. What is made while playing is kept too that way. (How: another port; without
//! zstd's own library: their another port.)
//!
//! (From another port, `crates/gpu/src/vk/pieces.rs`.)
//!
//! **A driver that hands nothing out** (NVIDIA's before 565, AMD's for cards before the RX 5000, Intel's) keeps what it makes in caches (`VkPipelineCache`). Each pipeline gets a small one of its own there, kept in the
//! same place (`Apart`): to make it again it has to be given its programs, and finds the rest.

use super::{Gpu, err};
use ash::vk;
use std::cell::Cell;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// Whoever keeps pieces between runs. All keys are the driver's.
pub trait Keeper: Send + Sync {
    /// Which pieces a pipeline is made of; `pipeline` stands for everything that makes it what it is.
    fn of(&self, pipeline: &[u8]) -> Option<Vec<Vec<u8>>>;
    fn piece(&self, key: &[u8]) -> Option<Vec<u8>>;
    fn has_piece(&self, key: &[u8]) -> bool;
    fn keep_piece(&self, key: &[u8], data: &[u8]);
    /// After all its pieces.
    fn keep(&self, pipeline: &[u8], pieces: &[Vec<u8>]);
    /// The driver doesn't take what was kept of this one: neither it nor its pieces are there any more.
    fn forget(&self, pipeline: &[u8]);
}

// The interface's structures, which the bindings don't know yet, each with its kind in front.
#[repr(C)]
struct Key {
    ty: i32,
    next: *mut c_void,
    size: u32,
    key: [u8; 32],
}
impl Key {
    fn new(of: &[u8]) -> Key {
        let mut key = [0; 32];
        let n = of.len().min(32);
        key[..n].copy_from_slice(&of[..n]);
        Key { ty: 1000483003, next: std::ptr::null_mut(), size: n as u32, key }
    }
    fn bytes(&self) -> Vec<u8> {
        self.key[..self.size.min(32) as usize].to_vec()
    }
}
#[repr(C)]
struct Data {
    size: usize,
    at: *const c_void,
}
#[repr(C)]
struct KeysAndData {
    count: u32,
    keys: *const Key,
    data: *const Data,
}
#[repr(C)]
struct Create {
    ty: i32,
    next: *const c_void,
    from: *const KeysAndData,
    pipeline: vk::Pipeline,
    info: *const c_void,
}
/// `count` handles of pieces: those made, or those a pipeline is made of.
#[repr(C)]
struct Handles {
    ty: i32,
    next: *mut c_void,
    count: u32,
    at: *mut u64,
}
/// A structure that names one thing.
#[repr(C)]
struct One {
    ty: i32,
    next: *mut c_void,
    of: u64,
}
const CREATE: i32 = 1000483001;
const MADE_OF: i32 = 1000483002;
const RELEASE: i32 = 1000483005;
const ASK: i32 = 1000483006;
const FOR_KEY: i32 = 1000483007;
const HANDLES: i32 = 1000483009;
const FLAGS: i32 = 1000470005;
/// The pipeline's pieces will be asked for.
const CAPTURE: u64 = 0x8000_0000;

type Nothing = *const c_void;
pub(crate) struct Pieces {
    device: vk::Device,
    create: unsafe extern "system" fn(vk::Device, *const Create, Nothing, *mut Handles) -> vk::Result,
    destroy: unsafe extern "system" fn(vk::Device, u64, Nothing),
    key: unsafe extern "system" fn(vk::Device, *const One, *mut Key) -> vk::Result,
    data: unsafe extern "system" fn(vk::Device, *const One, *mut Key, *mut usize, *mut c_void) -> vk::Result,
    release: unsafe extern "system" fn(vk::Device, *const One, Nothing) -> vk::Result,
    /// The driver's dictionaries met, by their numbers.
    dictionaries: Mutex<HashMap<u32, Arc<Vec<u8>>>>,
    /// Pipelines made of kept pieces; made anew and kept; kept ones the driver didn't take; made anew and not kept.
    pub counts: [AtomicUsize; 4],
    told: AtomicUsize,
    /// How often a piece was asked for again, as the driver was at another pipeline.
    pub again: AtomicUsize,
}

/// How a pipeline is asked for: of kept pieces, compiled so that its pieces can be kept, or compiled with the driver's own cache, or with one of its own (`Apart`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum How {
    Pieces,
    Kept,
    Cached,
    Apart(vk::PipelineCache),
}

thread_local!(static COMPILED: Cell<u32> = const { Cell::new(0) });
/// How many pipelines and parts this thread has had compiled so far, those left out that were found kept.
pub fn compiled_here() -> u32 {
    COMPILED.with(|c| c.get())
}
fn compiled() {
    COMPILED.with(|c| c.set(c.get() + 1));
}

/// Pipelines being compiled right now, and how many were done so far.
///
/// NVIDIA's driver (621.40) takes no kept pipeline while a program of it is being compiled in another one (VK_PIPELINE_COMPILE_REQUIRED), and takes it a moment later. So who is refused while
/// something is being compiled asks again once that is over, instead of compiling it anew. (Found in another port, 2026-12-24, and in their ports of another port and
/// another port, where one place had 13 programs made anew so, single frames up to 116 ms.)
#[derive(Default)]
pub(crate) struct Compiling {
    now: Mutex<(u32, u64)>,
    less: parking_lot::Condvar,
}
impl Compiling {
    /// While what comes back lives, one more is.
    pub fn begin(&self) -> impl Drop + '_ {
        struct End<'a>(&'a Compiling);
        impl Drop for End<'_> {
            fn drop(&mut self) {
                let mut g = self.0.now.lock();
                *g = (g.0 - 1, g.1 + 1);
                drop(g);
                self.0.less.notify_all();
            }
        }
        self.now.lock().0 += 1;
        End(self)
    }
    /// How many were done so far, and whether any is under way.
    fn seen(&self) -> (u64, bool) {
        let g = self.now.lock();
        (g.1, g.0 > 0)
    }
    /// Until one more than `done` is done, or none is under way, or it has taken too long.
    fn wait(&self, done: u64, end: std::time::Instant) {
        let mut g = self.now.lock();
        while g.1 == done && g.0 > 0 && !self.less.wait_until(&mut g, end).timed_out() {}
    }
}

impl Pieces {
    /// None: the device wasn't opened with the extension. (What tells this device with this driver from all others, `Gpu::holds_for`, isn't asked of the interface, which has a
    /// key for that, `vkGetPipelineKeyKHR` without a pipeline: NVIDIA's 621.40 comes back from that call with half of a register
    /// changed that it has to leave as it was, found by another port.)
    pub fn new(instance: &ash::Instance, device: vk::Device) -> Option<Pieces> {
        // SAFETY: the functions by their names, as the interface's header declares them.
        unsafe {
            let f = |name: &std::ffi::CStr| instance.get_device_proc_addr(device, name.as_ptr());
            Some(Pieces {
                device,
                create: std::mem::transmute::<unsafe extern "system" fn(), _>(f(c"vkCreatePipelineBinariesKHR")?),
                destroy: std::mem::transmute::<unsafe extern "system" fn(), _>(f(c"vkDestroyPipelineBinaryKHR")?),
                key: std::mem::transmute::<unsafe extern "system" fn(), _>(f(c"vkGetPipelineKeyKHR")?),
                data: std::mem::transmute::<unsafe extern "system" fn(), _>(f(c"vkGetPipelineBinaryDataKHR")?),
                release: std::mem::transmute::<unsafe extern "system" fn(), _>(f(c"vkReleaseCapturedPipelineDataKHR")?),
                dictionaries: Mutex::default(),
                counts: Default::default(),
                told: AtomicUsize::new(0),
                again: AtomicUsize::new(0),
            })
        }
    }
    /// The key of a pipeline by what it is to be made from.
    fn key_of(&self, info: *const c_void) -> Option<Vec<u8>> {
        let (one, mut k) = (One { ty: FOR_KEY, next: info as *mut c_void, of: 0 }, Key::new(&[]));
        // SAFETY: the caller's structure of the interface's. (`One`'s last word lies behind what is looked at.)
        let r = unsafe { (self.key)(self.device, &one, &mut k) };
        (r == vk::Result::SUCCESS && k.size > 0).then(|| k.bytes())
    }
    /// The handles `create` makes; `known`: how many there will be.
    fn handles(&self, c: &Create, known: Option<usize>) -> Result<Vec<u64>, String> {
        let mut h = Handles { ty: HANDLES, next: std::ptr::null_mut(), count: 0, at: std::ptr::null_mut() };
        // SAFETY: structures of this function's and its caller's.
        unsafe {
            if known.is_none() {
                err("count of pieces", (self.create)(self.device, c, std::ptr::null(), &mut h).result())?;
            }
            let mut l = vec![0u64; known.unwrap_or(h.count as usize)];
            (h.count, h.at) = (l.len() as u32, l.as_mut_ptr());
            let r = (self.create)(self.device, c, std::ptr::null(), &mut h);
            if r != vk::Result::SUCCESS {
                self.drop_all(&l);
                return Err(format!("pieces: {r}"));
            }
            Ok(l)
        }
    }
    fn drop_all(&self, l: &[u64]) {
        // SAFETY: made by `create`, or nothing (which is allowed).
        l.iter().for_each(|h| unsafe { (self.destroy)(self.device, *h, std::ptr::null()) });
    }
    /// The first few times the driver doesn't take what was kept, the log says what it said.
    fn refused(&self, what: &str) {
        if self.told.fetch_add(1, Relaxed) < 6 {
            crate::say(1, &format!("what was kept of a program isn't taken: {what}"));
        }
    }
    /// The driver's handle of a kept piece.
    fn handle(&self, key: &[u8], k: &dyn Keeper) -> Option<u64> {
        let b = k.piece(key)?;
        let b = framed(&b).unwrap_or(b);
        let (keys, data) = (Key::new(key), Data { size: b.len(), at: b.as_ptr() as *const c_void });
        let one = KeysAndData { count: 1, keys: &keys, data: &data };
        let c = Create { ty: CREATE, next: std::ptr::null(), from: &one, pipeline: vk::Pipeline::null(), info: std::ptr::null() };
        self.handles(&c, Some(1)).inspect_err(|e| self.refused(&format!("a piece of {} bytes: {e}", b.len()))).ok()?.first().copied()
    }
    /// Has a pipeline made of kept pieces. None: they aren't all there, or the driver doesn't take them.
    fn from(&self, keys: &[Vec<u8>], k: &dyn Keeper, compiling: &Compiling, make: Make) -> Option<vk::Pipeline> {
        let mut h: Vec<u64> = keys.iter().map_while(|key| self.handle(key, k)).collect();
        let mut of = Handles { ty: MADE_OF, next: std::ptr::null_mut(), count: h.len() as u32, at: h.as_mut_ptr() };
        let end = std::time::Instant::now() + std::time::Duration::from_secs(1);
        let r = loop {
            if h.len() != keys.len() {
                break None;
            }
            let before = compiling.seen();
            match make(&raw mut of as *mut c_void, How::Pieces) {
                Ok(p) => break Some(p),
                // (`Compiling`: refused because of another one, perhaps.)
                Err(_) if (before.1 || compiling.seen().0 != before.0) && std::time::Instant::now() < end => {
                    self.again.fetch_add(1, Relaxed);
                    compiling.wait(before.0, end);
                }
                Err(e) => {
                    self.refused(&e);
                    break None;
                }
            }
        };
        self.drop_all(&h);
        r
    }
    /// Keeps the pieces of a pipeline that was made to give them.
    fn give(&self, p: vk::Pipeline, pipeline: &[u8], k: &dyn Keeper) -> Result<(), String> {
        let h = self.handles(&Create { ty: CREATE, next: std::ptr::null(), from: std::ptr::null(), pipeline: p, info: std::ptr::null() }, None)?;
        let l = self.kept_of(&h, k);
        self.drop_all(&h);
        // SAFETY: the caller's pipeline.
        let _ = unsafe { (self.release)(self.device, &One { ty: RELEASE, next: std::ptr::null_mut(), of: ash::vk::Handle::as_raw(p) }, std::ptr::null()) };
        k.keep(pipeline, &l?);
        Ok(())
    }
    /// The names of these pieces but the dictionaries, those that weren't kept yet kept now.
    fn kept_of(&self, handles: &[u64], k: &dyn Keeper) -> Result<Vec<Vec<u8>>, String> {
        // (The names and sizes first: a dictionary's 2 MB are asked for only where a piece needs one that wasn't met before.)
        let ask = |h: u64, n: Option<usize>| -> Result<(Vec<u8>, usize, Vec<u8>), String> {
            let (ask, mut key) = (One { ty: ASK, next: std::ptr::null_mut(), of: h }, Key::new(&[]));
            let (mut d, mut size) = (vec![0u8; n.unwrap_or(0)], n.unwrap_or(0));
            // SAFETY: room for as much as the driver said.
            err("a piece", unsafe { (self.data)(self.device, &ask, &mut key, &mut size, if n.is_some() { d.as_mut_ptr() as *mut c_void } else { std::ptr::null_mut() }) }.result())?;
            d.truncate(size);
            Ok((key.bytes(), size, d))
        };
        let all = handles.iter().map(|h| ask(*h, None).map(|(k, n, _)| (*h, k, n))).collect::<Result<Vec<_>, _>>()?;
        let mut l = Vec::new();
        for (h, key, n) in all.iter().filter(|x| !is_dictionary(&x.1)) {
            if !k.has_piece(key) {
                let d = ask(*h, Some(*n))?.2;
                match packed_with(&d) {
                    None => k.keep_piece(key, &d),
                    Some(id) => {
                        if !self.dictionaries.lock().contains_key(&id) {
                            for (h, _, n) in all.iter().filter(|x| is_dictionary(&x.1)) {
                                let x = ask(*h, Some(*n))?.2;
                                if let Some(id) = dictionary_number(&x) {
                                    self.dictionaries.lock().insert(id, Arc::new(x));
                                }
                            }
                        }
                        let dictionary = self.dictionaries.lock().get(&id).cloned().ok_or("the driver packed a program with a dictionary it doesn't give")?;
                        k.keep_piece(key, &plain(&d, &dictionary).ok_or("the driver packed a program in a way the port doesn't know")?);
                    }
                }
            }
            l.push(key.clone());
        }
        if l.is_empty() { Err("the driver gave no pieces".into()) } else { Ok(l) }
    }
}

/// The driver's caches, a small one for each pipeline or part of one, where it hands nothing out.
///
/// *A small one for each*: from a few large ones NVIDIA's driver found one program in a hundred again, from small ones every one. *What many have in common once*: its dictionary of 2 MiB lies in the cache of every program that is
/// packed with it, 3.4 GB of them after two minutes of a preparation. (Both found in another port, `crates/gpu/src/vk/binary.rs`, `Apart`, 1c7996e9 of 2026-12-28, from where this comes.)
#[derive(Default)]
pub(crate) struct Apart {
    common: Mutex<HashMap<[u8; 8], Arc<Vec<u8>>>>,
    /// Found, compiled and kept, compiled and not kept.
    pub counts: [AtomicUsize; 3],
}
/// How large a piece is that many of them have in common.
const COMMON: usize = 2 << 20;
/// Where it begins: with a dictionary of zstd's, and all of it there.
fn cut(d: &[u8]) -> Option<usize> {
    let most = d.len().checked_sub(COMMON)?;
    (0..=most).find(|&i| d[i] == 0x37 && dictionary_number(&d[i..]).is_some())
}
impl Apart {
    /// The pipeline the port knows by `own`, which `make` asks the driver for with a cache: the one that knows it, or an empty one, which is kept then. With the name it is kept by.
    fn made(&self, dev: &ash::Device, own: u64, k: &dyn Keeper, make: Make) -> Result<(vk::Pipeline, Option<Vec<u8>>), String> {
        let name = [b"own ", &own.to_le_bytes()[..]].concat();
        let had = if k.has_piece(&name) { k.piece(&name).and_then(|b| self.whole(&b, k)).unwrap_or_default() } else { Vec::new() };
        // SAFETY: a cache of ours, whose data the driver looks at before it takes it.
        let empty = || unsafe { dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) };
        // SAFETY: the same.
        let cache = if had.is_empty() { empty() } else { unsafe { dev.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(&had), None) }.or_else(|_| empty()) };
        let cache = err("a program's cache", cache)?;
        let t = std::time::Instant::now();
        let p = make(std::ptr::null_mut(), How::Apart(cache));
        let mut n = 0usize;
        // SAFETY: the cache above; only how much it is.
        let as_much = unsafe { (dev.fp_v1_0().get_pipeline_cache_data)(dev.handle(), cache, &mut n, std::ptr::null_mut()) } == vk::Result::SUCCESS && n == had.len();
        // (Found: nothing new is in it. Or it was there at once: some drivers may note something each time.)
        let known = !had.is_empty() && (as_much || t.elapsed() < std::time::Duration::from_millis(3));
        let mut kept = known;
        if p.is_ok() && !known {
            compiled();
            // SAFETY: the cache above.
            let d = unsafe { dev.get_pipeline_cache_data(cache) }.unwrap_or_default();
            if !d.is_empty() {
                self.keep(&name, &d, k);
                kept = k.has_piece(&name);
            }
        }
        // SAFETY: ours, and nobody else knows it.
        unsafe { dev.destroy_pipeline_cache(cache, None) };
        self.counts[if known { 0 } else if kept { 1 } else { 2 }].fetch_add(1, Relaxed);
        p.map(|p| (p, kept.then_some(name)))
    }
    /// Which piece of many (8 bytes, zeros: none), where in it that was (u64), what is left.
    fn keep(&self, name: &[u8], d: &[u8], k: &dyn Keeper) {
        let mut pieces = vec![name.to_vec()];
        let data = match cut(d) {
            None => [&[0; 16], d].concat(),
            Some(at) => {
                let p = &d[at..at + COMMON];
                let own = p.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, b| (h ^ *b as u64).wrapping_mul(0x100_0000_01B3)).max(1).to_le_bytes();
                let named = [b"common ", &own[..]].concat();
                if self.common.lock().insert(own, Arc::new(p.to_vec())).is_none() && !k.has_piece(&named) {
                    k.keep_piece(&named, p);
                }
                pieces.push(named);
                [&own[..], &(at as u64).to_le_bytes(), &d[..at], &d[at + COMMON..]].concat()
            }
        };
        k.keep_piece(name, &data);
        k.keep(name, &pieces);
    }
    /// What `keep` was given.
    fn whole(&self, x: &[u8], k: &dyn Keeper) -> Option<Vec<u8>> {
        let (own, x) = x.split_first_chunk::<8>()?;
        let (at, rest) = x.split_first_chunk::<8>()?;
        if *own == [0; 8] {
            return Some(rest.to_vec());
        }
        let there = self.common.lock().get(own).cloned();
        let common = match there {
            Some(c) => c,
            None => {
                let c = Arc::new(k.piece(&[b"common ", &own[..]].concat())?);
                self.common.lock().insert(*own, c.clone());
                c
            }
        };
        let (before, behind) = rest.split_at_checked(u64::from_le_bytes(*at) as usize)?;
        Some([before, &common, behind].concat())
    }
}

/// The name NVIDIA's driver gives its dictionary, whatever that holds.
fn is_dictionary(key: &[u8]) -> bool {
    key.windows(8).any(|w| w == b"_NVDICT_")
}
/// The number of a dictionary of zstd's.
fn dictionary_number(d: &[u8]) -> Option<u32> {
    (d.get(..4)? == [0x37, 0xA4, 0x30, 0xEC]).then(|| u32::from_le_bytes(d[4..8].try_into().unwrap()))
}
/// How a frame of zstd's begins.
const FRAME: [u8; 4] = [0x28, 0xB5, 0x2F, 0xFD];
/// The number of the dictionary a piece is packed with: its size unpacked (a word), then a frame whose head names one. None: with none, or it isn't of
/// that form.
fn packed_with(d: &[u8]) -> Option<u32> {
    let f = d.get(4..)?.strip_prefix(&FRAME)?;
    // (The head's first byte: bits 0 and 1 how long the number is, bit 5 whether a byte for the window is left out in front of it.)
    let h = *f.first()?;
    let (n, at) = ([0usize, 1, 2, 4][(h & 3) as usize], 1 + (h & 0x20 == 0) as usize);
    let id = f.get(at..at + n)?.iter().rev().fold(0u32, |v, &b| v << 8 | b as u32);
    (id != 0).then_some(id)
}
/// How a piece begins that was unpacked and is kept packed anew, without a dictionary; then come its size unpacked (a word) and it itself, deflated.
const DEFLATED: &[u8] = b"DEFLATED";
fn plain(d: &[u8], dictionary: &[u8]) -> Option<Vec<u8>> {
    use ruzstd::decoding::{BlockDecodingStrategy, Dictionary, FrameDecoder};
    let n = u32::from_le_bytes(d.get(..4)?.try_into().ok()?);
    let (mut f, mut from) = (FrameDecoder::new(), &d[4..]);
    f.add_dict(Dictionary::decode_dict(dictionary).ok()?).ok()?;
    f.init(&mut from).ok()?;
    f.decode_blocks(&mut from, BlockDecodingStrategy::All).ok()?;
    let x = f.collect().filter(|x| x.len() == n as usize)?;
    Some([DEFLATED, &n.to_le_bytes(), &miniz_oxide::deflate::compress_to_vec(&x, 6)].concat())
}
/// What the driver takes for such a piece: its size, then a frame of zstd's that holds it as it is, block by block. None: it was kept as the driver gave it.
fn framed(d: &[u8]) -> Option<Vec<u8>> {
    // (A block holds no more.)
    const BLOCK: usize = 128 << 10;
    let d = d.strip_prefix(DEFLATED)?;
    let n = u32::from_le_bytes(d.get(..4)?.try_into().ok()?);
    let x = miniz_oxide::inflate::decompress_to_vec_with_limit(&d[4..], n as usize).ok().filter(|x| x.len() == n as usize)?;
    if std::env::var("GPU_PIECES").is_ok_and(|v| v == "packed") {
        let mut o = n.to_le_bytes().to_vec();
        o.extend(ruzstd::encoding::compress_to_vec(&x[..], ruzstd::encoding::CompressionLevel::Fastest));
        return Some(o);
    }
    let blocks = x.len().div_ceil(BLOCK).max(1);
    let mut o = Vec::with_capacity(16 + x.len() + 3 * blocks);
    o.extend(n.to_le_bytes());
    // (One segment, its size in four bytes, no dictionary, no sum; the size.)
    o.extend(FRAME);
    o.push(0xA0);
    o.extend(n.to_le_bytes());
    for i in 0..blocks {
        let b = &x[i * BLOCK..x.len().min((i + 1) * BLOCK)];
        o.extend(&((b.len() as u32) << 3 | (i + 1 == blocks) as u32).to_le_bytes()[..3]);
        o.extend(b);
    }
    Some(o)
}

type Make<'a> = &'a dyn Fn(*mut c_void, How) -> Result<vk::Pipeline, String>;
impl Gpu {
    /// Names what kept pieces hold for: this device with this driver, and which of the two ways it is (`Apart`).
    pub fn pieces_hold_for(&self) -> String {
        format!("{}{}", self.holds_for, if self.pieces.is_some() { "" } else { "-caches" })
    }
    /// From now on the pieces of all programs' pipelines go to `k`, and come from there.
    pub fn keep_with(&self, k: Box<dyn Keeper>) {
        let _ = self.keeper.set(k);
    }
    /// Pipelines made of kept pieces; made anew and kept; kept ones the driver didn't take; made anew and not kept.
    pub fn kept_counts(&self) -> [usize; 4] {
        let of = |i: usize| self.apart.counts[i].load(Relaxed);
        self.pieces.as_ref().map_or([of(0), of(1), 0, of(2)], |p| [0, 1, 2, 3].map(|i| p.counts[i].load(Relaxed)))
    }
    /// The pipeline whose pieces are kept by this key, made of them; what it is made from needs no programs then. None: they aren't there, or the driver
    /// doesn't take them.
    pub(crate) fn known(&self, key: &[u8], make: Make) -> Option<vk::Pipeline> {
        let (p, k) = self.pieces.as_ref().zip(self.keeper.get())?;
        let x = p.from(&k.of(key)?, &**k, &self.compiling, make);
        p.counts[if x.is_some() { 0 } else { 2 }].fetch_add(1, Relaxed);
        if x.is_none() {
            k.forget(key);
        }
        x
    }
    /// Has a pipeline made, of kept pieces where there are some; with the key they are kept by (None: they aren't). `info`: what it is made from; `flags`: its
    /// flags; `own`: what the port knows it by; `make` makes it, with one more structure in front of those that hang on `info` (null: none), and with a cache of the driver's own or not.
    pub(crate) fn kept(&self, info: *const c_void, flags: vk::PipelineCreateFlags, own: u64, make: Make) -> Result<(vk::Pipeline, Option<Vec<u8>>), String> {
        let (p, k) = match (&self.pieces, self.keeper.get()) {
            (Some(p), Some(k)) => (p, k),
            (None, Some(k)) => return self.apart.made(&self.dev, own, &**k, make),
            _ => return make(std::ptr::null_mut(), How::Cached).inspect(|_| compiled()).map(|x| (x, None)),
        };
        let Some(key) = p.key_of(info) else { return make(std::ptr::null_mut(), How::Cached).inspect(|_| compiled()).map(|x| (x, None)) };
        if let Some(x) = self.known(&key, make) {
            return Ok((x, Some(key)));
        }
        compiled();
        let mut f = One { ty: FLAGS, next: std::ptr::null_mut(), of: flags.as_raw() as u64 | CAPTURE };
        let x = make(&raw mut f as *mut c_void, How::Kept)?;
        let kept = p.give(x, &key, &**k);
        p.counts[if kept.is_ok() { 1 } else { 3 }].fetch_add(1, Relaxed);
        if let Err(e) = &kept
            && p.told.fetch_add(1, Relaxed) < 6
        {
            crate::say(1, &format!("a program isn't kept: {e}"));
        }
        Ok((x, kept.is_ok().then_some(key)))
    }
}

/// Puts a structure in front of those a structure of the interface's leads to.
///
/// # Safety
/// `extra` is null or a structure of the interface's; `next` is what the other one leads to.
pub(crate) unsafe fn in_front(extra: *mut c_void, next: *const c_void) -> *const c_void {
    if extra.is_null() {
        return next;
    }
    // SAFETY: each such structure begins with its kind and where the next one lies.
    unsafe { (*(extra as *mut vk::BaseInStructure)).p_next = next as *const vk::BaseInStructure };
    extra
}

#[cfg(test)]
mod tests {
    use super::*;

    /// zstd's own library packed these with a dictionary it had made of such texts (`tools/dictionary.py`): 20,000 bytes, and what it looks like.
    const DICTIONARY: &[u8] = include_bytes!("pieces-test.dictionary");
    const PACKED: &[u8] = include_bytes!("pieces-test.packed");

    /// A keeper in memory.
    #[derive(Default)]
    struct Heap(Mutex<HashMap<Vec<u8>, Vec<u8>>>);
    impl Keeper for Heap {
        fn of(&self, _: &[u8]) -> Option<Vec<Vec<u8>>> {
            None
        }
        fn piece(&self, key: &[u8]) -> Option<Vec<u8>> {
            self.0.lock().get(key).cloned()
        }
        fn has_piece(&self, key: &[u8]) -> bool {
            self.0.lock().contains_key(key)
        }
        fn keep_piece(&self, key: &[u8], data: &[u8]) {
            self.0.lock().insert(key.to_vec(), data.to_vec());
        }
        fn keep(&self, _: &[u8], _: &[Vec<u8>]) {}
        fn forget(&self, _: &[u8]) {}
    }

    #[test]
    fn what_many_caches_hold_is_kept_once() {
        let (a, k) = (Apart::default(), Heap::default());
        let common: Vec<u8> = [&[0x37, 0xA4, 0x30, 0xEC, 9, 9, 9, 9][..], &(0..COMMON - 8).map(|i| (i * 31 % 251) as u8).collect::<Vec<_>>()].concat();
        let first = [b"head of one", &common[..], b"program one"].concat();
        let second = [b"another head", &common[..], b"two"].concat();
        for (n, d) in [(&b"one"[..], &first[..]), (b"two", &second), (b"three", b"with nothing of it"), (b"four", &common[..COMMON - 1])] {
            a.keep(n, d, &k);
        }
        assert!(k.0.lock().values().map(|v| v.len()).sum::<usize>() < 2 * COMMON + 200);
        // Another run, which knows nothing but what was kept.
        let a = Apart::default();
        for (n, d) in [(&b"one"[..], &first[..]), (b"two", &second), (b"three", b"with nothing of it"), (b"four", &common[..COMMON - 1])] {
            assert!(a.whole(&k.piece(n).unwrap(), &k).unwrap() == d);
        }
        assert!(a.whole(b"short", &k).is_none());
    }

    #[test]
    fn a_program_is_kept_without_the_dictionary() {
        let id = dictionary_number(DICTIONARY).unwrap();
        assert_eq!(packed_with(PACKED), Some(id));
        let kept = plain(PACKED, DICTIONARY).unwrap();
        let back = framed(&kept).unwrap();
        // (The size, then a frame without a dictionary.)
        assert_eq!((&back[..4], packed_with(&back)), (&PACKED[..4], None));
        let mut f = ruzstd::decoding::FrameDecoder::new();
        let mut out = vec![0; u32::from_le_bytes(back[..4].try_into().unwrap()) as usize];
        assert_eq!(f.decode_all(&back[4..], &mut out).unwrap(), out.len());
        let text: Vec<u8> = (0..4000u32).flat_map(|i| format!("program {} word {} of 77;", i % 97, i * 77 % 1013).into_bytes()).collect();
        assert_eq!(out, text);
        assert!(plain(PACKED, &DICTIONARY[..100]).is_none());
        // What isn't of that form stays as it is.
        assert_eq!((packed_with(b"\0\0\0\0anything"), packed_with(b""), dictionary_number(b""), framed(b"as the driver gave it")), (None, None, None, None));
        assert!(is_dictionary(b"\x23\x4d_NVDICT_\xff") && !is_dictionary(b"\x23\x4d"));
    }
}
