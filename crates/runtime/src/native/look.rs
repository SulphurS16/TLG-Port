//! Looking at what is drawn: pictures of everything drawn to, a frame's steps line by line, numbers. For development and tests.

use super::layer::{Counts, Layer};
use super::things::{self, Held};
use super::{device, log};
use frame::{BufferDesc, Cpu, Resource, bind};
use gpu::{ImageKind, Region};
use parking_lot::Mutex;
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

/// Begins to count who takes the frames' memory, or tells.
pub fn rooms(on: bool) {
    use frame::{ROOMS, TAKEN};
    static SINCE: Mutex<u64> = Mutex::new(0);
    let frames = device().stats.frames.load(Relaxed);
    if on {
        TAKEN.lock().clear();
        *SINCE.lock() = frames;
        return ROOMS.store(true, Relaxed);
    }
    ROOMS.store(false, Relaxed);
    let n = (frames - *SINCE.lock()).max(1) as f64;
    let mut l: Vec<_> = std::mem::take(&mut *TAKEN.lock()).into_iter().collect();
    l.sort_by_key(|x| std::cmp::Reverse(x.1.1));
    let all: u64 = l.iter().map(|x| x.1.1).sum();
    let l: Vec<String> = l.iter().map(|((f, line), (times, bytes))| format!("{}:{line} {:.0} times {:.1} KiB", f.rsplit(['/', '\\']).next().unwrap_or(f), *times as f64 / n, *bytes as f64 / n / 1024.0)).collect();
    let (card, there) = device().chunks_on_card();
    log(0, &format!("the frames' memory, {n} frames, {:.0} KiB each ({card} of {there} blocks on the card): {}", all as f64 / n / 1024.0, l.join(", ")));
}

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

/// A picture or a buffer on its way out.
pub struct Shot {
    buffer: Arc<Resource>,
    name: String,
}

fn folder(name: &str) -> Option<PathBuf> {
    let d = crate::run_dir()?.join(format!("native_{name}"));
    std::fs::create_dir_all(&d).ok()?;
    Some(d)
}

/// Has every image that is drawn to or ever written copied out as it is at this place of the list: its largest level, the first
/// layers, slices of volumes, and every buffer programs write. Named by where it lies in the game's memory.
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
            out.push(Shot { buffer: b, name: format!("img_{:x}_{}x{}_l{p}_{}", h.memory, t.width, t.height, f.name()) });
        }
    }
    for h in things::resources() {
        let Some(r) = h.get() else { continue };
        if r.buffer.is_none_or(|b| b.bind & bind::UNORDERED == 0) || h.size > 16 << 20 {
            continue;
        }
        let size = h.size as u32 & !3;
        let Ok(b) = device().buffer(BufferDesc { size, bind: 0, stride: 0, cpu: Cpu::Reads }, None, None) else { continue };
        // SAFETY: as above.
        let to: &'static Resource = unsafe { &*Arc::as_ptr(&b) };
        l.rec.copy_buffer(to, 0, r, 0, size);
        out.push(Shot { buffer: b, name: format!("buf_{:x}_{size}_{}", h.memory, h.desc.stride) });
    }
    out
}

/// Writes them, once the device has been there.
pub fn write(shots: Vec<Shot>, name: &str) {
    let Some(d) = folder(name) else { return };
    let n = shots.len();
    for s in shots {
        let b = s.buffer.raw_buffer().expect("a buffer");
        let size = s.buffer.bytes() as usize;
        // SAFETY: memory the processor sees, written by the copies that have just run.
        let bytes = unsafe { std::slice::from_raw_parts(b.ptr(), size) };
        let _ = std::fs::write(d.join(format!("{}.bin", s.name)), bytes);
        device().bury(s.buffer);
    }
    log(0, &format!("{n} pictures and buffers in {}", d.display()));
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
    if let Some(l) = d.profiled() {
        l.iter().for_each(|l| log(0, &format!("card: {l}")));
    }
    things::LATE_CONTENTS.lock().frame_over();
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
                 {} of {} programs compiled, {} pipelines (slowest {:.1} ms), {} draws refused; objects met late {}; memory {} of {} MiB, frames' {} MiB; this program may have {} MiB; {} lists of commands; {:.1} % of {:.0} programs' slots remembered, {} times something went; {:.0} dispatches a frame went as {:.0}",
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
                done,
                all,
                made.0,
                made.2 as f64 / 1e6,
                s.refused.load(Relaxed),
                things::LATE.load(Relaxed),
                used >> 20,
                reserved >> 20,
                d.frame_memory() >> 20,
                d.gpu.card_budget().map_or(0, |b| b.0 >> 20),
                d.gpu.recorders(),
                (c.looks.0 - l.counts.looks.0) as f64 * 100.0 / ((c.looks.0 + c.looks.1) - (l.counts.looks.0 + l.counts.looks.1)).max(1) as f64,
                ((c.looks.0 + c.looks.1) - (l.counts.looks.0 + l.counts.looks.1)) as f64 / n,
                super::known::gone(),
                s.joined[0].swap(0, Relaxed) as f64 / n,
                s.joined[1].swap(0, Relaxed) as f64 / n,
            ),
        );
        let [whole, joined] = d.pipelines_by_way();
        if whole.0 + joined.0 != 0 {
            log(0, &format!("pipelines: {} whole from the store in {:.2} ms each, {} joined from parts in {:.2}", whole.0, whole.1, joined.0, joined.1));
        }
        log(0, &super::newborn::told());
        log(0, &super::spare::told());
        log(0, &things::LATE_CONTENTS.lock().told());
    }
    {
        let l: Vec<String> = super::flow::TIMES.iter().zip(super::flow::TIME_NAMES).map(|(t, name)| format!("{name} {:.2}", t.0.swap(0, Relaxed) as f64 / 1e6 / t.1.swap(0, Relaxed).max(1) as f64)).collect();
        log(0, &format!("milliseconds each: {}", l.join(", ")));
    }
    if let Some(b) = super::between::status() {
        log(0, &b);
        log(0, &super::showing::status());
    }
    if super::between::wanted() > 0 {
        log(0, &super::flow::status());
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

/// The results the engine is about to take back name the place of their object in lists of the scene's. They have to fit them: as an area is taken down a list gets shorter while the card is still at work for
/// the longer one, and the engine took whatever lay behind the end (0xc4c570; it ended the game once in some hundred changes of area, with a place in nothing, 2026-12-26). Results that don't fit are
/// dropped for this frame, all of their kind: what they are for (where rays, steps and paws meet the ground) is asked for again in the next.
pub fn fit_results(renderer: u64, scene: u64) {
    use super::js::Obj;
    use super::patch::{rd, wr};
    /// So many the engine takes at the most.
    const MOST: u32 = 0x2000;
    // SAFETY: the engine's renderer and scene; the fields its own function reads next.
    unsafe {
        let word: u64 = rd(renderer + 0x2C0);
        if word == 0 {
            return;
        }
        super::flow::wait(word);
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
            if c.newest() == 0 || e.newest() == 0 {
                continue;
            }
            let found = rd::<u32>(c.newest()).min(MOST) as u64;
            let objects: u64 = rd(scene + list);
            let order = slot(0x28A8);
            let (entries, order_at) = (e.newest(), order.map(|o| o.newest()).filter(|_| name == "tracking"));
            for i in 0..found {
                let k = order_at.map_or(i, |o| rd::<u32>(o + i * 4) as u64);
                let place = if k < MOST as u64 { rd::<u16>(entries + k * size + at as u64) as u32 } else { u32::MAX };
                if place < n && rd::<u64>(objects + place as u64 * 8) != 0 {
                    continue;
                }
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
                    log(1, &format!("results that don't fit are dropped: {name}, entry {i} of {found} names object {place} of {n}; count written by {}; entries by {}", c.say(), e.say()));
                    tell_diary();
                }
                wr(c.newest(), 0u32);
                break;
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

/// Every resource there is, into `resources.txt`: where it lies in the game's memory, how long it is, what it is, whether its contents have come here, whether anything has written it since, whether the
/// processor may read or write it, its format and size. (`tools/native/ram.py` says how much of that is in the PC's memory.)
pub fn resources() -> Result<(), String> {
    let mut s = String::new();
    for h in things::resources() {
        let d = &h.desc;
        let what = if d.dimension == super::js::Dimension::Buffer { "buffer" } else { "texture" };
        let _ = writeln!(
            s,
            "{:x}\t{:x}\t{what}\t{}\t{}\t{:x}\t{}\t{}\t{:x}\t{}x{}x{} {}+{}\tbind {:x} misc {:x} usage {:x} spared {}",
            h.memory,
            h.size,
            h.filled.load(Relaxed) as u8,
            h.was_written() as u8,
            d.cpu,
            h.live.is_some() as u8,
            h.resource.is_some() as u8,
            d.format,
            d.width,
            d.height,
            d.depth,
            d.mips,
            d.layers,
            d.bind,
            d.misc,
            d.usage,
            h.spared.load(Relaxed) as u8
        );
    }
    for v in crate::mem::map_read().vmas.values() {
        let _ = writeln!(s, "area\t{:x}\t{:x}\t{:?} {} prot {:x}", v.start, v.size, v.kind, v.name, v.prot);
    }
    std::fs::write(crate::run_dir().ok_or("no folder")?.join("resources.txt"), s).map_err(|e| e.to_string())
}

/// Buffers and textures whose contents on the card aren't those that lie in the game's memory now (`native stale`), of textures the first levels, all layers. What arrived after one
/// was made and was told to nobody shows here.
pub fn stale() {
    stale_buffers();
    let d = device();
    let (mut n, mut bad, mut bytes) = (0, 0, 0u64);
    things::each(|h| {
        if h.desc.dimension == super::js::Dimension::Buffer || h.was_written() || !h.filled.load(Relaxed) {
            return;
        }
        let Some((r, t)) = h.get().and_then(|r| r.texture.map(|t| (r, t))) else { return };
        let Some(image) = r.image().filter(|_| t.samples <= 1) else { return };
        let p = things::pixels(h, &h.words);
        let (rows, row) = t.format.rows(t.width, t.height);
        let one = (rows * row * t.depth.max(1)) as usize;
        let Ok(b) = d.gpu.readback_buffer(one as u64) else { return };
        n += 1;
        for layer in 0..t.layers {
            let g = gpu::Region { mip: 0, layer, layers: 1, offset: [0; 3], size: [t.width, t.height, t.depth.max(1)] };
            let sent = d.run_for(&[], None, |c| {
                c.image(image, gpu::Access::Read, gpu::Access::CopyFrom);
                c.barriers();
                c.copy_from_image(image, &g, &b, 0, false);
                c.image(image, gpu::Access::CopyFrom, gpu::Access::Read);
                c.barriers();
            });
            if !sent.is_ok_and(|n| d.gpu.wait(n)) {
                return;
            }
            let mut now = vec![0u8; one];
            p.read(p.t.base, 0, layer, &mut now);
            // SAFETY: mapped, as large, the card done with it.
            let had = unsafe { std::slice::from_raw_parts(b.ptr(), one) };
            bytes += one as u64;
            let off = now.iter().zip(had).filter(|(a, b)| a != b).count();
            if off != 0 {
                bad += 1;
                let zeros = had.iter().filter(|x| **x == 0).count();
                log(1, &format!("not as in memory: {:x} {:?} {}x{}x{} layer {layer} of {}, {} levels, {:?}, misc {:#x}: {off} of {one} bytes ({zeros} zeros here, {} there)", h.memory, h.desc.dimension, t.width, t.height, t.depth, t.layers, t.mips, t.format, h.desc.misc, now.iter().filter(|x| **x == 0).count()));
            }
        }
    });
    log(0, &format!("{n} textures compared with the game's memory, {} MiB: {bad} layers of them differ", bytes >> 20));
}

fn stale_buffers() {
    let d = device();
    let (mut n, mut bad, mut bytes) = (0, 0, 0u64);
    things::each(|h| {
        if h.desc.dimension != super::js::Dimension::Buffer || h.was_written() || !h.filled.load(Relaxed) || h.desc.width == 0 {
            return;
        }
        let Some(from) = h.get().filter(|r| !r.read_back()).and_then(|r| r.raw_buffer()) else { return };
        let one = h.desc.width as usize & !3;
        let Ok(b) = d.gpu.readback_buffer(one as u64) else { return };
        let sent = d.run_for(&[], None, |c| {
            c.everything();
            c.copy_buffer(from, 0, &b, 0, one as u64);
            c.everything();
        });
        if !sent.is_ok_and(|n| d.gpu.wait(n)) {
            return;
        }
        let mut now = vec![0u8; one];
        crate::mem::copy_from_guest(&mut now, h.memory);
        // SAFETY: mapped, as large, the card done with it.
        let had = unsafe { std::slice::from_raw_parts(b.ptr(), one) };
        n += 1;
        bytes += one as u64;
        let off = now.iter().zip(had).filter(|(a, b)| a != b).count();
        if off != 0 {
            bad += 1;
            let first = now.iter().zip(had).position(|(a, b)| a != b).unwrap_or(0);
            log(1, &format!("not as in memory: {:x} a buffer of {one} bytes, bind {:#x}, misc {:#x}, usage {}, processor {:#x}: {off} bytes differ from byte {first} on ({} zeros here, {} there)", h.memory, h.desc.bind, h.desc.misc, h.desc.usage, h.desc.cpu, had.iter().filter(|x| **x == 0).count(), now.iter().filter(|x| **x == 0).count()));
        }
    });
    log(0, &format!("{n} buffers compared with the game's memory, {} MiB: {bad} of them differ", bytes >> 20));
}

/// What is known of the resource at an address: `native thing <address>`; of a texture also how much of it is nothing, here and in the game's memory.
pub fn thing(a: u64) -> Result<(), String> {
    let (h, at) = things::at(a).ok_or("nothing there")?;
    let d = &h.desc;
    log(0, &format!("{:x} (+{at:#x}): {:?} {}x{}x{}, {} layers, {} levels, {:?}, bind {:#x}, misc {:#x}, usage {}, processor {:#x}; written {}, filled {}; {}", h.memory, d.dimension, d.width, d.height, d.depth, d.layers, d.mips, super::js::format(d.format), d.bind, d.misc, d.usage, d.cpu, h.was_written(), h.filled.load(Relaxed), things::pixels(h, &h.words).say()));
    let Some((r, t)) = h.get().and_then(|r| r.texture.map(|t| (r, t))) else { return Ok(()) };
    let image = r.image().ok_or("no image")?;
    let v = device();
    let (rows, row) = t.format.rows(t.width, t.height);
    let one = (rows * row * t.depth.max(1)) as usize;
    let b = v.gpu.readback_buffer(one as u64)?;
    let n = v.run_for(&[], None, |c| {
        c.image(image, gpu::Access::Read, gpu::Access::CopyFrom);
        c.barriers();
        c.copy_from_image(image, &gpu::Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [t.width, t.height, t.depth.max(1)] }, &b, 0, false);
        c.image(image, gpu::Access::CopyFrom, gpu::Access::Read);
        c.barriers();
    })?;
    v.gpu.wait(n);
    let mut now = vec![0u8; one];
    let p = things::pixels(h, &h.words);
    p.read(p.t.base, 0, 0, &mut now);
    // SAFETY: mapped, as large, the card done with it.
    let had = unsafe { std::slice::from_raw_parts(b.ptr(), one) };
    let zeros = |x: &[u8]| x.iter().filter(|v| **v == 0).count();
    log(0, &format!("  {one} bytes: {} differ from the game's memory, {} zeros here, {} there; first here {:02x?}, there {:02x?}", now.iter().zip(had).filter(|(a, b)| a != b).count(), zeros(had), zeros(&now), &had[..16.min(one)], &now[..16.min(one)]));
    if let Some(dir) = crate::run_dir() {
        let _ = std::fs::write(dir.join(format!("thing_{:x}.bin", h.memory)), had);
    }
    Ok(())
}
