//! Where everything is, frame by frame, for comparing how the game goes at several frame rates (`bytime`): the camera, the boy, Trico and every
//! bone of theirs.
//!
//! The engine names its objects by a table of symbols (main+0x1716230, 32 bytes each: the name, at +0x18 the object that has it). An object keeps
//! its class at +0x18 (whose first word is the class it derives from), its parts at +0x40 (how many at +0x48), its place in the world as a matrix
//! at +0xF0, the position its last row. A skeleton is a part of an object, or a part of a part; its bones are objects too (+0x238, how many
//! +0x240), each with the number of its name at +0x210.
//!
//! `pretend track <seconds of the game's> <name>` writes `track_<name>.bin` into the run's folder: "TLGTRACK", how many things there are, for each its name's
//! length, its name and the number of the bone it hangs on (none: -1), then for each frame the step the game took, the camera's position, pitch and
//! yaw, and each thing's position (all `f32`). `pretend who` lists the objects that have names. Read by `tools/native/tracks.py`.

use crate::debug_mem::host_or_guest_readable as there;
use parking_lot::Mutex;
use std::io::Write;

const SYMBOLS: u64 = 0x1716230;
/// Where the engine keeps the classes of skeletons and of what may hold one.
const SKELETON: u64 = 0x59B1DE8;
const HOLDER: u64 = 0x59B1A20;

fn word(a: u64) -> u64 {
    if there(a, 8) { unsafe { std::ptr::read_volatile(a as *const u64) } } else { 0 }
}
fn half(a: u64) -> u32 {
    if there(a, 4) { unsafe { std::ptr::read_volatile(a as *const u32) } } else { 0 }
}
fn base() -> u64 {
    crate::title_patches::base()
}

/// Whether an object is of a class, or of one that derives from it.
fn is(o: u64, class: u64) -> bool {
    let mut c = word(o + 0x18);
    for _ in 0..24 {
        if c == 0 {
            return false;
        }
        if c == class {
            return true;
        }
        c = word(c);
    }
    false
}
fn parts(o: u64) -> Vec<u64> {
    let (l, n) = (word(o + 0x40), half(o + 0x48));
    if l == 0 || n > 4096 || !there(l, n as u64 * 8) {
        return Vec::new();
    }
    (0..n as u64).map(|i| word(l + i * 8)).filter(|p| *p != 0).collect()
}
fn skeleton(o: u64) -> Option<u64> {
    let (skeleton, holder) = (word(base() + SKELETON), word(base() + HOLDER));
    if skeleton == 0 {
        return None;
    }
    let l = parts(o);
    l.iter().copied().find(|&p| is(p, skeleton)).or_else(|| l.iter().filter(|&&p| holder != 0 && is(p, holder)).flat_map(|&p| parts(p)).find(|&p| is(p, skeleton)))
}
fn bones(s: u64) -> Vec<u64> {
    let (l, n) = (word(s + 0x238), half(s + 0x240));
    if l == 0 || n > 4096 || !there(l, n as u64 * 8) {
        return Vec::new();
    }
    (0..n as u64).map(|i| word(l + i * 8)).collect()
}

/// The object with this name now; else one whose name begins with it, that has bones and is somewhere.
fn named(name: &str) -> Option<u64> {
    let of = |i: u32| word(base() + SYMBOLS + i as u64 * 32 + 0x18);
    crate::title_patches::symbol_ids(name).into_iter().map(of).find(|o| *o != 0).or_else(|| {
        let mut i = 0u32;
        std::iter::from_fn(|| {
            i += 1;
            there(base() + SYMBOLS + i as u64 * 32, 32).then_some(i)
        })
        .map(|i| (i, of(i)))
        // (Past the table's end there is something else: first whether it has an object, then its name.)
        .filter(|&(_, o)| o != 0 && there(o, 0x130) && position(o).iter().any(|x| x.is_finite() && *x != 0.0))
        .find(|&(i, o)| there(word(base() + SYMBOLS + i as u64 * 32), 8) && crate::title_patches::symbol_name(i).starts_with(name) && skeleton(o).is_some_and(|s| !bones(s).is_empty()))
        .map(|x| x.1)
    })
}
/// All that have bones, are somewhere, and whose names begin with this.
fn all_named(start: &str) -> Vec<(String, u64)> {
    (1..0x10_0000u32)
        .map_while(|i| there(base() + SYMBOLS + i as u64 * 32, 32).then(|| (i, word(base() + SYMBOLS + i as u64 * 32 + 0x18))))
        .filter(|&(i, o)| o != 0 && there(o, 0x130) && there(word(base() + SYMBOLS + i as u64 * 32), 8) && crate::title_patches::symbol_name(i).starts_with(start))
        .filter(|&(_, o)| position(o).iter().any(|x| x.is_finite() && *x != 0.0) && skeleton(o).is_some_and(|s| !bones(s).is_empty()))
        .map(|(i, o)| (crate::title_patches::symbol_name(i), o))
        .collect()
}
fn position(o: u64) -> [f32; 3] {
    if !there(o + 0x120, 12) {
        return [f32::NAN; 3];
    }
    // SAFETY: checked readable; the game may be writing it, which a comparison over many frames bears.
    unsafe { std::ptr::read_volatile((o + 0x120) as *const [f32; 3]) }
}

/// Where the boy is, by what the game's camera follows. None: it has none yet.
pub fn boy() -> Option<[f32; 3]> {
    let c = crate::title_patches::camera_object();
    // SAFETY: three numbers of the camera's, checked readable.
    (c != 0 && there(c + 0x22B0, 12)).then(|| unsafe { std::ptr::read_volatile((c + 0x22B0) as *const [f32; 3]) })
}

/// All named objects: into `who.txt`.
pub fn who() {
    let mut out = String::new();
    for i in 1..0x10_0000u64 {
        let e = base() + SYMBOLS + i * 32;
        if !there(e, 32) {
            break;
        }
        let o = word(e + 0x18);
        if o == 0 || !there(o, 0x130) {
            continue;
        }
        let n = skeleton(o).map_or(0, |s| bones(s).len());
        out += &format!("{:#x} {:?} {} parts {} bones {}\n", o, position(o), crate::title_patches::symbol_name(i as u32), parts(o).len(), n);
    }
    crate::info!("track: {} named objects (who.txt)", out.lines().count());
    if let Some(d) = crate::run_dir() {
        let _ = std::fs::write(d.join("who.txt"), out);
    }
}

struct Track {
    name: String,
    left: f64,
    things: Vec<u64>,
    out: std::io::BufWriter<std::fs::File>,
}
static TRACK: Mutex<Option<Track>> = Mutex::new(None);

/// `of`: whose bones, by name, commas between them (the start of a name will do, for whatever is somewhere; with a star behind it all of those, without their bones); else `TLG_TRACK_OF`, the boy
/// and Trico.
pub fn start(seconds: f64, name: &str, of: Option<&str>) -> Result<(), String> {
    let name: String = name.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
    let of = of.map(String::from).or_else(|| std::env::var("TLG_TRACK_OF").ok()).unwrap_or_else(|| "Player,Condor".into());
    let mut things: Vec<(String, i32, u64)> = Vec::new();
    for n in of.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        if let Some(start) = n.strip_suffix('*') {
            things.extend(all_named(start).into_iter().map(|(n, o)| (n, -1, o)));
            continue;
        }
        let Some(o) = named(n) else {
            crate::info!("track: no object named {n} now");
            continue;
        };
        things.push((n.to_string(), -1, o));
        let l = skeleton(o).map(bones).unwrap_or_default();
        let first = things.len() as i32;
        // (A bone's parts that are bones hang on it.)
        let mut on = vec![-1i32; l.len()];
        for (i, &b) in l.iter().enumerate() {
            for p in parts(b) {
                if let Some(k) = l.iter().position(|x| *x == p) {
                    on[k] = first + i as i32;
                }
            }
        }
        things.extend(l.iter().enumerate().map(|(i, &b)| (format!("{n}/{}", crate::title_patches::symbol_name(half(b + 0x210))), on[i], b)));
    }
    let d = crate::run_dir().ok_or("no folder for this run")?;
    let mut out = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(d.join(format!("track_{name}.bin"))).map_err(|e| e.to_string())?);
    let mut head = b"TLGTRACK".to_vec();
    head.extend((things.len() as u32).to_le_bytes());
    for (n, on, _) in &things {
        head.extend((n.len() as u32).to_le_bytes());
        head.extend(n.as_bytes());
        head.extend(on.to_le_bytes());
    }
    out.write_all(&head).map_err(|e| e.to_string())?;
    crate::info!("track {name}: {} things over {seconds} s", things.len());
    *TRACK.lock() = Some(Track { name, left: seconds, things: things.into_iter().map(|t| t.2).collect(), out });
    crate::bytime::wake();
    Ok(())
}

/// Before each frame: where everything is by now, `last` after the frame before.
pub fn frame(last: f32) {
    let mut g = TRACK.lock();
    let Some(t) = g.as_mut() else { return };
    let mut row = vec![last];
    let c = crate::title_patches::camera_object();
    let f = |o: u64| if c != 0 && there(c + o, 4) { unsafe { std::ptr::read_volatile((c + o) as *const f32) } } else { f32::NAN };
    row.extend([f(0x2370), f(0x2374), f(0x2378), f(0x2240), f(0x2244)]);
    t.things.iter().for_each(|&o| row.extend(position(o)));
    let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
    let _ = t.out.write_all(&bytes);
    t.left -= last as f64;
    if t.left <= 0.0 {
        let _ = t.out.flush();
        crate::info!("track {}: written", t.name);
        *g = None;
    }
}
