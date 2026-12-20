//! Looking at what is drawn: pictures of everything drawn to, a frame's steps line by line, numbers, and contents that changed
//! without anyone telling us. For development and tests.

use super::layer::{Counts, Layer};
use super::things::{self, Held};
use super::{device, js, log};
use frame::{BufferDesc, Cpu, Resource, bind};
use gpu::{ImageKind, Region};
use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};

/// Asked for, to be taken up at the next end of a frame: a name for pictures of everything drawn to, the number of the next frame
/// and of how many one after the other.
pub static DUMP: Mutex<Option<(String, u32, u32)>> = Mutex::new(None);
/// Frames still to be written down, line by line.
pub static TRACE: AtomicU32 = AtomicU32::new(0);
pub static REPORT: AtomicBool = AtomicBool::new(false);
/// Asked for: look whether memory of resources has changed without our knowing.
pub static VERIFY: AtomicBool = AtomicBool::new(false);

/// A buffer for what can only be copied by way of one. What is in it lasts until it is asked for again.
pub fn between(size: u32) -> Result<&'static Resource, String> {
    static ONE: Mutex<Option<Arc<Resource>>> = Mutex::new(None);
    let mut g = ONE.lock();
    if g.as_ref().is_none_or(|b| b.bytes() < size as u64) {
        let b = device().buffer(BufferDesc { size: size.next_power_of_two(), bind: bind::UNORDERED, stride: 0, cpu: Cpu::Nothing }, None, None)?;
        if let Some(old) = g.replace(b) {
            device().bury(old);
        }
    }
    // SAFETY: buried above before it goes.
    Ok(unsafe { &*Arc::as_ptr(g.as_ref().expect("a buffer")) })
}

/// A picture on its way out, or (with where it lies in the game's memory and its size) a buffer.
pub struct Shot {
    buffer: Arc<Resource>,
    name: String,
    memory: Option<(u64, u32)>,
}

fn folder(name: &str) -> Option<PathBuf> {
    let d = crate::run_dir()?.join(format!("native_{name}"));
    std::fs::create_dir_all(&d).ok()?;
    Some(d)
}

/// Has every image that is drawn to or ever written copied out as it is at this place of the list: its largest level, the first
/// layers, slices of volumes. Named by where it lies in the game's memory, as the old renderer names its own.
pub fn take(l: &mut Layer) -> Vec<Shot> {
    let mut out = Vec::new();
    let mut all: Vec<&'static Held> = things::resources();
    all.sort_by_key(|h| h.memory);
    for h in all {
        let Some(r) = h.get() else { continue };
        // (With textures the processor or a copy has written after they were made.)
        let Some(t) = r.texture.filter(|t| (t.bind & (bind::TARGET | bind::DEPTH | bind::UNORDERED) != 0 || r.followed()) && t.samples <= 1) else { continue };
        let f = if r.is_depth() { t.format.depth() } else { t.format };
        let (rows, row) = f.rows(t.width, t.height);
        // (Depth comes out alone, as its own 32 or 16 bits.)
        let row = if r.is_depth() { t.width * if f.0 == 55 { 2 } else { 4 } } else { row };
        let parts: Vec<u32> = if t.kind == ImageKind::D3 { [0, 1, 4, 16, 32, t.depth - 1].into_iter().filter(|z| *z < t.depth).collect() } else { (0..t.layers.min(6)).collect() };
        for p in parts {
            let b = match device().buffer(BufferDesc { size: rows * row, bind: 0, stride: 0, cpu: Cpu::Reads }, None, None) {
                Ok(b) => b,
                Err(e) => {
                    log(1, &format!("no picture: {e}"));
                    continue;
                }
            };
            let (layer, z) = if t.kind == ImageKind::D3 { (0, p as i32) } else { (p, 0) };
            // SAFETY: it is kept until the picture is written, after this frame has run.
            let to: &'static Resource = unsafe { &*Arc::as_ptr(&b) };
            l.rec.image_to_buffer(to, 0, r, Region { mip: 0, layer, layers: 1, offset: [0, 0, z], size: [t.width, t.height, 1] }, false);
            out.push(Shot { buffer: b, name: format!("img_{:x}_{}x{}_l{p}_{}", h.memory, t.width, t.height, f.name()), memory: None });
        }
    }
    take_buffers(l, &mut out);
    out
}

/// The same for every buffer programs write.
pub fn take_buffers(l: &mut Layer, out: &mut Vec<Shot>) {
    for h in things::resources() {
        let Some(r) = h.get() else { continue };
        let peeked = || PEEK.lock().iter().any(|p| p.0 == h.memory);
        if r.buffer.is_none_or(|b| b.bind & bind::UNORDERED == 0) && !(r.buffer.is_some() && peeked()) || h.size > 16 << 20 {
            continue;
        }
        let size = h.size as u32 & !3;
        let Ok(b) = device().buffer(BufferDesc { size, bind: 0, stride: 0, cpu: Cpu::Reads }, None, None) else { continue };
        // SAFETY: as above.
        let to: &'static Resource = unsafe { &*Arc::as_ptr(&b) };
        l.rec.copy_buffer(to, 0, r, 0, size);
        out.push(Shot { buffer: b, name: format!("buf_{:x}_{size}_{}", h.memory, h.desc.stride), memory: Some((h.memory, size)) });
    }
}

/// Frames still to be watched: after each, the buffers programs write are compared with the old renderer's, and those that depart
/// from them for the first time are named.
pub static WATCH: AtomicU32 = AtomicU32::new(0);
/// Words to be printed after each of these frames: a buffer, the first byte, how many.
pub static PEEK: Mutex<Vec<(u64, u32, u32)>> = Mutex::new(Vec::new());
static APART: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// Every watched frame begins with the old renderer's buffers: what departs then does so within one frame, by its own fault and not
/// by what came before. Counted for each program.
pub static ALIKE: AtomicBool = AtomicBool::new(false);
static FAULTS: Mutex<Option<HashMap<String, Fault>>> = Mutex::new(None);
#[derive(Default)]
struct Fault {
    frames: u32,
    last: u64,
    buffers: HashSet<u64>,
    words: usize,
    worst: f32,
    example: String,
}
/// The programs that wrote buffers last, while that runs.
pub static WRITERS: Mutex<Option<HashMap<u64, String>>> = Mutex::new(None);

/// Buffers still to be compared with the old renderer's, once it has drawn the frame too: its number, where they go (nowhere: only
/// watched).
static BUFFERS: Mutex<Option<(u64, Option<PathBuf>, Vec<Shot>)>> = Mutex::new(None);

/// Has this frame's buffers compared.
pub fn watch(shots: Vec<Shot>) {
    *BUFFERS.lock() = Some((crate::gpu::FLIPS_QUEUED.load(Relaxed) + 1, None, shots));
}

/// The game's frame has been handed over to the old renderer. Waits until that has done it, and compares what both have in
/// every buffer programs write (it hands its own over when the game's memory is read).
pub fn compare_buffers() {
    let Some((flip, dir, shots)) = BUFFERS.lock().take() else { return };
    let t = std::time::Instant::now();
    while crate::gpu::FRAMES.load(Relaxed) < flip && t.elapsed().as_secs() < 60 {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let mut text = String::new();
    let mut known = APART.lock();
    let known = known.get_or_insert_with(HashSet::new);
    let mut new = Vec::new();
    for s in shots {
        let (memory, size) = s.memory.expect("a buffer");
        let mut theirs = vec![0u32; size as usize / 4];
        // SAFETY: plain words, as many as they are; ours is memory the processor sees.
        let (raw, ours) = unsafe { (std::slice::from_raw_parts_mut(theirs.as_mut_ptr() as *mut u8, size as usize), std::slice::from_raw_parts(s.buffer.raw_buffer().expect("a buffer").ptr() as *const u32, size as usize / 4)) };
        crate::gpu::resources::copy_from_guest(raw, memory);
        // (Bytes and half floats say so by the distance of their elements.)
        let one = things::at(memory).map_or(0, |(h, _)| h.desc.stride);
        let far = |a: u32, b: u32| {
            let near = |x: f32, y: f32, e: f32| (x - y).abs() <= e * x.abs().max(y.abs()).max(1e-3);
            a != b
                && match one {
                    1 => a.to_le_bytes().iter().zip(b.to_le_bytes()).any(|(x, y)| x.abs_diff(y) > 1),
                    2 => [0, 16].iter().any(|s| !near(half(a >> s), half(b >> s), 2e-3)),
                    _ => !near(f32::from_bits(a), f32::from_bits(b), 1e-3),
                }
        };
        for (_, at, n) in PEEK.lock().iter().filter(|p| p.0 == memory) {
            let say = |l: &[u32]| l.iter().skip(*at as usize / 4).take(*n as usize).map(|w| format!("{:.5}", f32::from_bits(*w))).collect::<Vec<_>>().join(" ");
            log(0, &format!("peek: frame {flip}, {memory:x}+{at:#x}: theirs {} | ours {}", say(&theirs), say(ours)));
        }
        let apart = ours.iter().zip(&theirs).filter(|(a, b)| a != b).count();
        let much = ours.iter().zip(&theirs).filter(|(a, b)| far(**a, **b)).count();
        let first = ours.iter().zip(&theirs).position(|(a, b)| far(*a, *b)).map_or(-1, |i| i as i64 * 4);
        let _ = writeln!(text, "{memory:x} {size} {apart} {much} {first} {}", s.name);
        let Some(dir) = &dir else {
            if ALIKE.load(Relaxed) {
                if much != 0 && FAULTS.lock().is_some() {
                    let who = WRITERS.lock().as_ref().and_then(|w| w.get(&memory).cloned()).unwrap_or_default();
                    let mut g = FAULTS.lock();
                    let f = g.get_or_insert_with(HashMap::new).entry(who).or_default();
                    f.frames += (f.last != flip) as u32;
                    f.last = flip;
                    f.buffers.insert(memory);
                    f.words += much;
                    for (i, (a, b)) in ours.iter().zip(&theirs).enumerate().filter(|(_, (a, b))| far(**a, **b)) {
                        let (x, y) = (f32::from_bits(*a), f32::from_bits(*b));
                        let d = (x - y).abs();
                        let d = if d.is_finite() { d } else { f32::MAX };
                        if d > f.worst || f.example.is_empty() {
                            f.worst = d;
                            f.example = format!("frame {flip}, {} byte {}: theirs {y} ({b:#x}), ours {x} ({a:#x})", s.name, i * 4);
                        }
                    }
                }
                if apart != 0 {
                    if let Some(r) = things::at(memory).and_then(|(h, _)| h.resource.as_ref()) {
                        let _ = device().upload_buffer(r, 0, raw);
                    }
                }
                device().bury(s.buffer);
                continue;
            }
            if much != 0 && known.insert(memory) {
                let who = WRITERS.lock().as_ref().and_then(|w| w.get(&memory).cloned()).unwrap_or_default();
                let i = first as usize / 4;
                new.push(format!("{} {much} words, first at {first} (theirs {:#x}, ours {:#x}), written by {who}", s.name, theirs[i], ours[i]));
            } else if much == 0 {
                known.remove(&memory);
            }
            device().bury(s.buffer);
            continue;
        };
        if apart != 0 {
            let _ = std::fs::write(dir.join(format!("{}.old.bin", s.name)), &*raw);
            // SAFETY: as above.
            let _ = std::fs::write(dir.join(format!("{}.new.bin", s.name)), unsafe { std::slice::from_raw_parts(ours.as_ptr() as *const u8, size as usize) });
        }
        device().bury(s.buffer);
    }
    let Some(dir) = dir else {
        // (The first began as it was.)
        FAULTS.lock().get_or_insert_with(HashMap::new);
        if WATCH.load(Relaxed) == 0 {
            if let Some(m) = FAULTS.lock().take() {
                let mut l: Vec<_> = m.into_iter().collect();
                l.sort_by_key(|x| std::cmp::Reverse(x.1.words));
                new = l.iter().map(|(who, f)| format!("{who}: {} frames, {} buffers, {} words; {}", f.frames, f.buffers.len(), f.words, f.example)).collect();
            }
            log(0, "watch: over");
        }
        if !new.is_empty() {
            log(0, &format!("watch: frame {flip}, {} buffers apart, {} of them new", known.len(), new.len()));
            if let Some(mut f) = crate::run_dir().and_then(|d| std::fs::OpenOptions::new().create(true).append(true).open(d.join("native_watch.txt")).ok()) {
                use std::io::Write;
                for l in &new {
                    let _ = writeln!(f, "{flip} {l}");
                }
            }
        }
        return;
    };
    let _ = std::fs::write(dir.join("buffers.txt"), text);
    log(0, &format!("buffers compared in {}", dir.display()));
}

/// The half float in the lower 16 bits.
fn half(v: u32) -> f32 {
    let (e, m) = (v >> 10 & 31, v & 1023);
    let x = match e {
        0 => m as f32 / 16777216.0,
        31 => return if m == 0 { f32::INFINITY } else { f32::NAN },
        _ => f32::from_bits((e + 112) << 23 | m << 13),
    };
    if v & 0x8000 != 0 { -x } else { x }
}

/// Writes them, once the device has been there.
pub fn write(shots: Vec<Shot>, name: &str, back: u64) {
    let Some(d) = folder(name) else { return };
    let (shots, buffers): (Vec<Shot>, Vec<Shot>) = shots.into_iter().partition(|s| s.memory.is_none() || super::on_its_own());
    *BUFFERS.lock() = Some((crate::gpu::FLIPS_QUEUED.load(Relaxed) + 1, Some(d.clone()), buffers));
    let n = shots.len();
    for s in shots {
        let b = s.buffer.raw_buffer().expect("a buffer");
        let size = s.buffer.bytes() as usize;
        // SAFETY: memory the processor sees, written by the copies that have just run.
        let bytes = unsafe { std::slice::from_raw_parts(b.ptr(), size) };
        let _ = std::fs::write(d.join(format!("{}.bin", s.name)), bytes);
        device().bury(s.buffer);
    }
    let _ = std::fs::write(d.join("back.txt"), format!("{back:x}\n"));
    log(0, &format!("{n} pictures in {} (the back buffer is {back:x})", d.display()));
}

/// Writes a frame's lines, beside its pictures if it has any.
pub fn trace(lines: Vec<String>, frame: u64, name: Option<&str>) {
    let p = match name {
        Some(n) => folder(n).map(|d| d.join("trace.txt")),
        None => crate::run_dir().map(|d| d.join(format!("native_trace_{frame}.txt"))),
    };
    let Some(p) = p else { return };
    let mut s = String::new();
    for (i, l) in lines.iter().enumerate() {
        let _ = writeln!(s, "{i} {l}");
    }
    let _ = std::fs::write(&p, s);
    log(0, &format!("{} lines in {}", lines.len(), p.display()));
}

/// A text (an address, a program's name): lines of every frame that hold it are kept in one file, where they differ from the frame
/// before.
pub static FOLLOW: Mutex<Option<(String, Vec<String>)>> = Mutex::new(None);
pub fn follow(lines: &[String], frame: u64) {
    let mut g = FOLLOW.lock();
    let Some((text, last)) = g.as_mut() else { return };
    let now: Vec<String> = lines.iter().filter(|l| l.contains(text.as_str())).cloned().collect();
    if now == *last {
        return;
    }
    if let Some(mut f) = crate::run_dir().and_then(|d| std::fs::OpenOptions::new().create(true).append(true).open(d.join("native_follow.txt")).ok()) {
        use std::io::Write;
        let _ = writeln!(f, "frame {frame}: {} lines", now.len());
        for l in &now {
            let _ = writeln!(f, "  {l}");
        }
    }
    *last = now;
}

/// Resources nobody has told us were written, whose memory isn't what it was when they were made.
pub fn verify() {
    let (mut n, mut bytes, mut changed) = (0, 0u64, 0);
    for h in things::resources() {
        let Some(r) = h.get() else { continue };
        if h.written.load(Relaxed) || h.sum.load(Relaxed) == 0 {
            continue;
        }
        n += 1;
        bytes += h.size;
        if things::sum_now(h) != h.sum.load(Relaxed) {
            changed += 1;
            if changed <= 200 {
                log(1, &format!("changed unseen: {} (usage {}, processor {:#x}, misc {:#x})", r.say(), h.desc.usage, h.desc.cpu, h.desc.misc));
            }
        }
    }
    log(0, &format!("{changed} of {n} resources changed unseen ({} MiB looked at)", bytes >> 20));
    let l: Vec<&Held> = things::resources().into_iter().filter(|h| h.desc.misc & js::usage::MISC_LATER != 0).collect();
    let late = things::FILLED_LATE.each_ref().map(|n| n.load(Relaxed));
    log(0, &format!("{} resources from files, {} not used yet and without contents; fetched only at their first use: {} buffers, {} textures", l.len(), l.iter().filter(|h| !h.filled.load(Relaxed)).count(), late[0], late[1]));
}

/// Who in the game's code waits for the device and who reads what it has written: counted from `native census` on, written down by
/// the next.
static CENSUS: Mutex<Option<HashMap<(&'static str, u64, u64), (u64, std::time::Duration)>>> = Mutex::new(None);
static COUNTING: AtomicBool = AtomicBool::new(false);

pub fn census(what: &'static str, object: u64, took: std::time::Duration) {
    if !COUNTING.load(Relaxed) {
        return;
    }
    let who = super::patch::caller();
    let memory = if object == 0 { 0 } else { js::memory(js::Obj(object)) };
    if let Some(m) = CENSUS.lock().as_mut() {
        let e = m.entry((what, who, memory)).or_default();
        (e.0, e.1) = (e.0 + 1, e.1 + took);
    }
}

/// Begins to count, or writes down what was counted and ends.
pub fn toggle_census() {
    if !COUNTING.swap(true, Relaxed) {
        *CENSUS.lock() = Some(HashMap::new());
        return;
    }
    COUNTING.store(false, Relaxed);
    let Some(m) = CENSUS.lock().take() else { return };
    let mut l: Vec<_> = m.into_iter().collect();
    l.sort_by_key(|x| x.0);
    for ((what, who, memory), (n, took)) in l {
        let name = things::at(memory).and_then(|(h, _)| h.get()).map_or(String::new(), |r| r.say());
        log(0, &format!("census: {what} from +{who:#x}, {n} times, {:.2} ms each: {name}", took.as_secs_f64() * 1e3 / n as f64));
    }
}

/// Says when something that is drawn to or written is made and when it goes, while `native made` is on.
pub static MADE: AtomicBool = AtomicBool::new(false);
pub fn made(what: &str, h: &Held) {
    if MADE.load(Relaxed) && h.desc.bind & (bind::TARGET | bind::DEPTH | bind::UNORDERED) != 0 {
        log(0, &format!("{what} {:x}: {}, from {:x?}", h.memory, h.get().map_or(String::new(), |r| r.say()), super::patch::callers(4)));
    }
}

/// Every few seconds, or when asked: how it goes.
pub fn report(c: Counts, steps: (usize, usize, usize, usize)) {
    struct Last {
        at: std::time::Instant,
        frames: u64,
        counts: Counts,
        ns: [u64; 4],
    }
    static LAST: Mutex<Option<Last>> = Mutex::new(None);
    let d = device();
    let s = &d.stats;
    let mut g = LAST.lock();
    if !REPORT.swap(false, Relaxed) && g.as_ref().is_some_and(|l| l.at.elapsed().as_secs() < 10) {
        return;
    }
    let frames = s.frames.load(Relaxed);
    let ns = [&s.build_ns, &s.submit_ns, &s.device_ns, &s.device_frames].map(|x| x.load(Relaxed));
    if let Some(l) = g.as_ref() {
        let n = (frames - l.frames).max(1) as f64;
        let made = d.pipelines_made();
        let (done, all) = d.compiled();
        let (used, reserved) = d.gpu.memory_used();
        log(
            0,
            &format!(
                "{:.1} frames a second; per frame {:.0} draws, {:.0} dispatches, {:.0} copies, {:.0} maps ({:.0} KiB); the last: {} draws in {} passes, {} pieces of work, {} steps; made in {:.2} ms, handed over in {:.2}, the device {:.2}; \
                 draws only the engine made {}, only we {}; {} of {} programs compiled, {} pipelines (slowest {:.1} ms), {} draws refused; objects met late {}; memory {} of {} MiB, frames' {} MiB",
                n / l.at.elapsed().as_secs_f64(),
                (c.draws - l.counts.draws) as f64 / n,
                (c.dispatches - l.counts.dispatches) as f64 / n,
                (c.copies - l.counts.copies) as f64 / n,
                (c.maps - l.counts.maps) as f64 / n,
                (c.map_bytes - l.counts.map_bytes) as f64 / n / 1024.0,
                steps.0,
                steps.1,
                steps.2,
                steps.3,
                (ns[0] - l.ns[0]) as f64 / 1e6 / n,
                (ns[1] - l.ns[1]) as f64 / 1e6 / n,
                (ns[2] - l.ns[2]) as f64 / 1e6 / (ns[3] - l.ns[3]).max(1) as f64,
                c.only_theirs,
                c.only_ours,
                done,
                all,
                made.0,
                made.2 as f64 / 1e6,
                s.refused.load(Relaxed),
                things::LATE.load(Relaxed),
                used >> 20,
                reserved >> 20,
                d.frame_memory() >> 20,
            ),
        );
    }
    if super::on_its_own() {
        let l: Vec<String> = super::alone::TIMES.iter().zip(super::alone::TIME_NAMES).map(|(t, name)| format!("{name} {:.2}", t.0.swap(0, Relaxed) as f64 / 1e6 / t.1.swap(0, Relaxed).max(1) as f64)).collect();
        log(0, &format!("milliseconds each: {}", l.join(", ")));
    }
    *g = Some(Last { at: std::time::Instant::now(), frames, counts: c, ns });
}

/// Words of eight bytes of the game's memory, as they are now. Where: an address, `+offset` in its program, and `[...]` around
/// either for what a pointer there points to, with offsets after it: `[+59f2b40]+190`.
pub fn words(at: &str, count: u64) -> Result<(), String> {
    fn find(s: &str) -> Result<u64, String> {
        let hex = |v: &str| u64::from_str_radix(v.trim_start_matches("0x"), 16).map_err(|_| format!("{v}: a number in hex"));
        if let Some(end) = s.strip_prefix('[').and(s.rfind(']')) {
            let p = find(&s[1..end])?;
            let v = read(p).ok_or_else(|| format!("{p:#x} can't be read"))?;
            return Ok(v + if s.len() > end + 1 { hex(s[end + 1..].trim_start_matches('+'))? } else { 0 });
        }
        match s.strip_prefix('+') {
            Some(o) => Ok(super::patch::base() + hex(o)?),
            None => hex(s),
        }
    }
    fn read(a: u64) -> Option<u64> {
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let (mut v, mut n) = (0u64, 0usize);
        // SAFETY: asked of the system, which says no where nothing can be read.
        let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), a as *const _, &raw mut v as *mut _, 8, &mut n) };
        (ok != 0 && n == 8).then_some(v)
    }
    let a = find(at)?;
    for i in (0..count.min(256)).step_by(4) {
        let l: Vec<String> = (i..(i + 4).min(count)).map(|k| read(a + k * 8).map_or("-".into(), |v| format!("{v:016x}"))).collect();
        log(0, &format!("words {:x}: {}", a + i * 8, l.join(" ")));
    }
    Ok(())
}

/// Whether the results the engine is about to take back fit the lists they belong to: each names the place of its object there. (With
/// the diary: results of another frame once ended the game.)
pub fn check_results(renderer: u64, scene: u64) {
    use super::js::Obj;
    use super::patch::rd;
    // SAFETY: the engine's renderer and scene; the fields its own function reads next.
    unsafe {
        let word: u64 = rd(renderer + 0x2C0);
        if word == 0 {
            return;
        }
        super::alone::wait(word);
        let slot = |at: u64| match &things::of(Obj(rd(renderer + at))).what {
            things::What::Resource(h) => h.reads.as_ref(),
            _ => None,
        };
        // (What lies where: the list of objects and its length in the scene; count, entries, their size, where the number stands.)
        let lists: [(&str, u64, u64, u64, u64, u64, u32); 4] = [
            ("boxes", 0x31E30, 0x31E38, 0x26F8, 0x26F0, 0x70, 0x6A),
            ("rays", 0x31E60, 0x31E68, 0x27A8, 0x27A0, 0x90, 0x82),
            ("tracking", 0x31E48, 0x31E50, 0x28B0, 0x2840, 0x28, 0x26),
            ("tracking hits", 0x31E48, 0x31E50, 0x2870, 0x2868, 0x30, 0x2A),
        ];
        for (name, list, length, count, entries, size, at) in lists {
            let n: u32 = rd(scene + length);
            if n == 0 || name == "boxes" && rd::<u32>(renderer + 10000) == 0 {
                continue;
            }
            let (Some(c), Some(e)) = (slot(count), slot(entries)) else { continue };
            let found = rd::<u32>(c.newest()).min(1024) as u64;
            let objects: u64 = rd(scene + list);
            let order = slot(0x28A8);
            for i in 0..found {
                let k = if name != "tracking" { i } else { order.map_or(i, |o| rd::<u32>(o.newest() + i * 4) as u64) };
                let place: u16 = rd(e.newest() + k * size + at as u64);
                if place as u32 >= n || rd::<u64>(objects + place as u64 * 8) == 0 {
                    log(
                        2,
                        &format!(
                            "results that don't fit: {name}, entry {i} of {found} (number {k}) names object {place} of {n}; count written by {}; entries by {}; order by {}; the word {:#x}",
                            c.say(),
                            e.say(),
                            order.map_or(String::new(), |o| o.say()),
                            rd::<u64>(word)
                        ),
                    );
                    tell_diary();
                    break;
                }
            }
        }
    }
}

/// The last steps of frames and results, with when and on which thread, kept while `TLG_NATIVE_DIARY=1`: what went before
/// something that only happens now and then.
static DIARY: Mutex<std::collections::VecDeque<(std::time::Instant, String)>> = Mutex::new(std::collections::VecDeque::new());
pub fn diary() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TLG_NATIVE_DIARY").is_ok_and(|v| v == "1"))
}
pub fn note(what: impl FnOnce() -> String) {
    if !diary() {
        return;
    }
    let mut g = DIARY.lock();
    if g.len() >= 80 {
        g.pop_front();
    }
    g.push_back((std::time::Instant::now(), format!("[{}] {}", crate::log::thread_name(), what())));
}
pub fn tell_diary() {
    let g = DIARY.lock();
    let Some(last) = g.back().map(|x| x.0) else { return };
    for (t, s) in g.iter() {
        log(0, &format!("diary: {:8.3} ms {s}", -((last - *t).as_secs_f64() * 1e3)));
    }
}
