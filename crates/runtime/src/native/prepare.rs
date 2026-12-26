//! Has the graphics driver make all of the game's shader programs before it is played: `tlg --prepare`, which the launcher starts.
//!
//! One takes the driver a twentieth of a second, some a whole one, and a new player's first hours would need a thousand of them: without this the picture stood still wherever something was seen for the
//! first time. What was made is kept (`frame`'s store), so this is needed once, and again after an update of the graphics driver, or of the port if that changes them; with everything there it is over in a
//! moment.
//!
//! **All of them are made**, not those that play was seen to use: the game's archives name 24,656, but only some 3,500 are different, so there is nothing to guess. They are read from the player's own copy, the
//! update's in the place of the game's. `known.txt` (made by `tools/native/known.py` from test runs: `native known`) says what their files don't: in which other forms play uses some of them, by what is
//! bound, and which two were drawn with together and into what, for whole pipelines. Names (a sum of each file) and numbers, nothing a program could be made from. What isn't on the list is made when it is
//! first drawn with, as ever.
//!
//! (After another port, `crates/ifl/src/prepare.rs`, but for the list.)

use super::{device, things, told};
use crate::pc_files;
use frame::Program;
use shaders::Stage;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::time::{Duration, Instant};
use tlg_config::{Values, exit, game, paths::Paths};

const KNOWN: &str = include_str!("known.txt");

/// The game's program names it by that.
type Name = u64;

/// Every different program of the player's copy, the update's files in the place of the game's: by name.
fn programs(folders: &[PathBuf]) -> Vec<(Name, Vec<u8>)> {
    let mut l: Vec<(Name, Vec<u8>)> = Vec::new();
    let mut seen = HashSet::new();
    let mut take = |file: &[u8]| {
        // (Two of them are of another kind, which nothing is drawn with.)
        let Some(size) = shaders::Program::size(file).filter(|s| (64..=file.len()).contains(s)) else { return false };
        let file = &file[..size];
        let n = things::name_of(file);
        if seen.contains(&n) {
            return true;
        }
        let good = shaders::Program::parse(file).is_ok();
        if good {
            seen.insert(n);
            l.push((n, file.to_vec()));
        }
        good
    };
    pc_files::all_of(folders, ".sb").iter().for_each(|f| _ = take(f));
    // Some fifty more lie in the game's own program: the engine's, for its menus, copies and clearing.
    if let Some(b) = folders.iter().find_map(|f| std::fs::read(f.join("eboot.bin")).ok()) {
        for at in inside(&b) {
            // (Its head's length goes by what it holds: from the word that marks it back to where such a file begins.)
            let _ = (0x10..=0x60).step_by(4).filter_map(|back| at.checked_sub(back)).filter(|o| b[*o..].starts_with(&[0, 4])).any(|o| take(&b[o..b.len().min(o + (1 << 17))]));
        }
    }
    l
}
/// Where programs' heads lie in the game's program: `Shdr`, but not the info block's `OrbShdr`.
fn inside(b: &[u8]) -> Vec<usize> {
    let mut l = Vec::new();
    let mut at = 3;
    while let Some(i) = b.get(at..).and_then(|x| x.iter().position(|c| *c == b'S')) {
        at += i;
        if b[at..].starts_with(b"Shdr") && &b[at - 3..at] != b"Orb" {
            l.push(at);
        }
        at += 1;
    }
    l
}

/// Where it stands that everything was made for this card, its driver, this translator and this list.
fn mark(folder: &Path) -> Option<PathBuf> {
    let by = device().kept_by()?;
    let list = KNOWN.bytes().fold(by, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01B3));
    let card = device().gpu.pieces_hold_for()?;
    Some(folder.join(format!("prepared-{card}-{list:016x}")))
}
/// Everything is there: play meets nothing the driver has to make first. (Where the driver gives nothing to keep nobody can tell, and nothing is prepared.)
pub fn is_prepared() -> bool {
    super::store_folder().and_then(|f| mark(&f)).is_none_or(|m| m.is_file())
}

/// What runs so far had to join as something was drawn with it (`frame::Device::note_met`): files `met-<when>.txt` in the store's folder, as `known.txt` is written.
pub fn note_met() {
    if let Some(f) = super::store_folder().filter(|_| device().kept_by().is_some()) {
        let when = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        device().note_met(f.join(format!("met-{when}.txt")));
    }
}
fn met(folder: &Path) -> Vec<PathBuf> {
    let l = std::fs::read_dir(folder).into_iter().flatten().flatten().map(|e| e.path());
    l.filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("met-") && n.ends_with(".txt"))).collect()
}

fn say(t: &str) {
    println!("{t}");
    let _ = std::io::stdout().flush();
}

/// Makes everything that isn't kept yet. Says how far it is on the standard output, `<done> <of>`, a line at a time, and `ready` at the end. Whoever started it ends it by a word or by closing its standard
/// input: what is made by then is kept.
pub fn run(paths: &Paths, values: &Values) -> u32 {
    let Some((g, u)) = game::find(paths, values).filter(|(g, u)| game::problems(g, u.as_deref()).is_empty()) else { return exit::FILES };
    if let Err(e) = super::open_device(true) {
        say(&e);
        return exit::START;
    }
    let d = device();
    std::thread::spawn(|| {
        // (A program that is being compiled as this one ends is no sign of a driver that crashes in it: `gpu`'s guard.)
        let _ = std::io::stdin().lock().read_line(&mut String::new());
        device().gpu.ended();
        crate::end_now(0);
    });
    let Some(folder) = super::store_folder().filter(|_| d.kept_by().is_some()) else {
        // (Nothing it makes could be kept.)
        say("ready");
        return exit::FINE;
    };
    let done = mark(&folder);
    let met = met(&folder);
    if done.as_ref().is_some_and(|m| m.is_file()) && met.is_empty() {
        say("ready");
        return exit::FINE;
    }
    let t = Instant::now();
    d.prepares();
    // The port's own first: they are few, and in every picture.
    super::own_programs();
    let folders: Vec<PathBuf> = [u, Some(g)].into_iter().flatten().collect();
    let all = programs(&folders);
    let read = t.elapsed();
    if all.len() < 1000 {
        say("the game's archives can't be read");
        return exit::FILES;
    }
    let mut known = Known::read(KNOWN);
    met.iter().filter_map(|f| std::fs::read_to_string(f).ok()).for_each(|t| known.add(Known::read(&t)));
    // What play was seen to need first, in the order it was met; then the rest, what draws before what computes.
    let place: HashMap<Name, usize> = known.forms.iter().enumerate().rev().map(|(i, f)| (f.0, i)).collect();
    let mut order: Vec<usize> = (0..all.len()).collect();
    order.sort_by_key(|&i| place.get(&all[i].0).copied().unwrap_or(usize::MAX));
    let mut made: HashMap<Name, &'static Arc<Program>> = HashMap::new();
    for i in order {
        let (n, file) = &all[i];
        let numbers = told::numbers(&told::blocks(file));
        let stage = match shaders::Program::parse(file).map(|p| p.stage) {
            Ok(Stage::Vertex) => "vs",
            Ok(Stage::Pixel) => "ps",
            _ => "cs",
        };
        made.insert(*n, d.program(&format!("{stage}_{n:016x}"), file, shaders::Options { numbers, ..d.options() }));
    }
    // Their other forms, then those drawn with together.
    let forms: Vec<Option<&'static Arc<Program>>> = known.forms.iter().map(|f| made.get(&f.0).map(|p| if f.is_plain() { *p } else { d.program_as(p, |o| (o.texels, o.rw_texels, o.unfed, o.many) = (f.1, f.2, f.3, f.4)) })).collect();
    let mut pairs = 0;
    for p in &known.pairs {
        let of = |i: Option<usize>| i.and_then(|i| forms.get(i).copied().flatten());
        let Some(v) = of(Some(p.vertex)) else { continue };
        if p.pixel.is_some() && of(p.pixel).is_none() {
            continue;
        }
        if d.prepare_pair(v, of(p.pixel), &p.rest) {
            pairs += 1;
        }
    }
    // How far it is.
    static STOPPED: AtomicBool = AtomicBool::new(false);
    let (mut last, mut moved) = (0, Instant::now());
    loop {
        let (n, of) = d.compiled();
        if n >= of {
            break;
        }
        say(&format!("{n} {of}"));
        if n != last {
            (last, moved) = (n, Instant::now());
        }
        // (A driver that never comes back from one of them: the rest is there, and play goes without it, or tries once more.)
        if moved.elapsed() > Duration::from_secs(180) {
            STOPPED.store(true, Relaxed);
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    super::log(0, &format!("prepared: {} programs, {} of {} forms, {pairs} of {} pairs in {:.1} s ({:.1} s to read them)", all.len(), forms.iter().flatten().count(), known.forms.len(), known.pairs.len(), t.elapsed().as_secs_f64(), read.as_secs_f64()));
    let without = d.unkept();
    if !without.is_empty() {
        super::log(1, &format!("nothing is kept of {}: {}", without.len(), without.iter().take(200).cloned().collect::<Vec<_>>().join(" ")));
    }
    if let Some(m) = done.filter(|_| !STOPPED.load(Relaxed)) {
        let _ = std::fs::write(m, []);
        met.iter().for_each(|f| _ = std::fs::remove_file(f));
    }
    say("ready");
    d.gpu.ended();
    exit::FINE
}

/// A form of a program: its name; the typed slots that are read by their view's format, and written; the inputs the vertex program lacks; many dispatches as one.
#[derive(Clone, Debug, PartialEq)]
struct Form(Name, u128, u16, u32, bool);
impl Form {
    fn is_plain(&self) -> bool {
        (self.1, self.2, self.3, self.4) == (0, 0, 0, false)
    }
}
/// Two programs that were drawn with together, by their numbers among the forms, and what else their pipeline was made for (`frame::Device::known`).
#[derive(Clone, Debug, PartialEq)]
struct Pair {
    vertex: usize,
    pixel: Option<usize>,
    rest: String,
}
#[derive(Default)]
struct Known {
    forms: Vec<Form>,
    pairs: Vec<Pair>,
}
impl Known {
    /// Another list's behind this one's.
    fn add(&mut self, o: Known) {
        let place: Vec<usize> = o
            .forms
            .into_iter()
            .map(|f| {
                self.forms.iter().position(|x| *x == f).unwrap_or_else(|| {
                    self.forms.push(f);
                    self.forms.len() - 1
                })
            })
            .collect();
        for p in o.pairs {
            let Some(vertex) = place.get(p.vertex).copied() else { continue };
            let p = Pair { vertex, pixel: p.pixel.and_then(|i| place.get(i).copied()), rest: p.rest };
            if !self.pairs.contains(&p) {
                self.pairs.push(p);
            }
        }
    }
    /// Lines `f <name> <read> <written> <unfed> <many>` and `d <vertex> <pixel or -> <rest>`, numbers of names and forms in hex, places in the list of forms as they are.
    fn read(text: &str) -> Known {
        let mut k = Known::default();
        for l in text.lines() {
            let mut w = l.split(' ');
            match w.next() {
                Some("f") => {
                    let mut hex = || u128::from_str_radix(w.next().unwrap_or("0"), 16).unwrap_or(0);
                    k.forms.push(Form(hex() as u64, hex(), hex() as u16, hex() as u32, hex() != 0));
                }
                Some("d") => {
                    let (v, p) = (w.next().and_then(|v| v.parse().ok()), w.next().unwrap_or("-"));
                    if let Some(vertex) = v {
                        k.pairs.push(Pair { vertex, pixel: p.parse().ok(), rest: w.collect::<Vec<_>>().join(" ") });
                    }
                }
                _ => {}
            }
        }
        k
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programs_are_found_inside_another() {
        assert_eq!(inside(b"xxxxShdr..OrbShdr..S..Shdr"), [4, 22]);
        assert!(inside(b"Shd").is_empty() && inside(b"").is_empty());
    }

    #[test]
    fn the_list_is_whole() {
        let k = Known::read(KNOWN);
        assert!(k.forms.iter().all(|f| f.0 != 0));
        for p in &k.pairs {
            assert!(p.vertex < k.forms.len() && p.pixel.is_none_or(|i| i < k.forms.len()) && !p.rest.is_empty(), "{p:?}");
        }
        assert_eq!(k.forms.len() + k.pairs.len(), KNOWN.lines().filter(|l| l.starts_with("f ") || l.starts_with("d ")).count());
        let one = Known::read("# text\nf 1f 0 0 0 0\nf 20 3 1 0 1\nd 0 1 a b\nd 1 - c\n");
        assert_eq!((one.forms[1].clone(), one.pairs[0].pixel, one.pairs[1].pixel, &one.pairs[0].rest[..]), (Form(0x20, 3, 1, 0, true), Some(1), None, "a b"));
        assert!(one.forms[0].is_plain() && !one.forms[1].is_plain());
        // Another one behind it: what is new, by its places in the list that comes of it.
        let mut both = Known::read("f 1f 0 0 0 0\nf 20 3 1 0 1\nd 0 1 a b\n");
        both.add(Known::read("f 20 3 1 0 1\nf 30 0 0 0 0\nf 1f 0 0 0 0\nd 2 0 a b\nd 1 0 c\n"));
        assert_eq!((both.forms.len(), both.pairs.len()), (3, 2));
        assert_eq!(both.pairs[1], Pair { vertex: 2, pixel: Some(1), rest: "c".into() });
    }
}
