//! Has the graphics driver make all of the game's shader programs before it is played: `tlg --prepare`, which the launcher starts at the player's word (the owner, 2026-12-28: never by itself). `tlg --prepared` says whether
//! they are there.
//!
//! One takes the driver a twentieth of a second, some a whole one, and a new player's first hours would need a thousand of them: without this the picture stood still wherever something was seen for the
//! first time. What was made is kept (`frame`'s store), so this is needed once, and again after an update of the graphics driver, or of the port if that changes them; with everything there it is over in a
//! moment.
//!
//! **All of them are made**, not those that play was seen to use: the game's archives name 24,656, but only some 3,500 are different, so there is nothing to guess. They are read from the player's own copy, the
//! update's in the place of the game's. In which other form each is used, and which two are drawn with together, their files tell by rules (`rules`). `known.txt` (made by `tools/native/known.py` from test
//! runs: `native known`) says what play was seen to use, for whole pipelines and what the rules can't know. Names (a sum of each file) and numbers, nothing a program could be made from.
//!
//! **While the game loads** what belongs together is made ready from what is kept (`loaded`), so that a place seen for the first time doesn't fetch a hundred pipelines from the disk in its first pictures.
//!
//! (After another port, `crates/ifl/src/prepare.rs`, but for the list.)

use super::{device, rules, things, told};
use crate::pc_files;
use frame::Program;
use parking_lot::Mutex;
use shaders::Stage;
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::time::{Duration, Instant};
use tlg_config::{Values, exit, game, paths::Paths};

pub(super) const KNOWN: &str = include_str!("known.txt");
/// The version of the port that last changed what is prepared: its own programs, the rules, how things are drawn with them. One that changes nothing of that leaves this as it is, and what a player prepared before the update
/// counts on. (The packaging script refuses a release whose drawing has changed since.)
const SINCE: &str = "0.9.0";

/// The game's program names it by that.
type Name = u64;

/// Every different program of the player's copy, the update's files in the place of the game's: by name; and all files' names, with the places of their programs in that list.
fn programs(folders: &[PathBuf]) -> (Vec<(Name, Vec<u8>)>, Vec<(String, usize)>) {
    let mut l: Vec<(Name, Vec<u8>)> = Vec::new();
    let mut seen: HashMap<Name, usize> = HashMap::new();
    let mut take = |file: &[u8]| -> Option<usize> {
        // (Two of them are of another kind, which nothing is drawn with.)
        let size = shaders::Program::size(file).filter(|s| (64..=file.len()).contains(s))?;
        let file = &file[..size];
        let n = things::name_of(file);
        if let Some(i) = seen.get(&n) {
            return Some(*i);
        }
        shaders::Program::parse(file).ok()?;
        seen.insert(n, l.len());
        l.push((n, file.to_vec()));
        Some(l.len() - 1)
    };
    let mut files = Vec::new();
    for (name, f) in pc_files::all_of(folders, ".sb") {
        files.extend(take(&f).map(|i| (name, i)));
    }
    // Some fifty more lie in the game's own program: the engine's, for its menus, copies and clearing.
    if let Some(b) = folders.iter().find_map(|f| std::fs::read(f.join("eboot.bin")).ok()) {
        for at in inside(&b) {
            // (Its head's length goes by what it holds: from the word that marks it back to where such a file begins.)
            let _ = (0x10..=0x60).step_by(4).filter_map(|back| at.checked_sub(back)).filter(|o| b[*o..].starts_with(&[0, 4])).any(|o| take(&b[o..b.len().min(o + (1 << 17))]).is_some());
        }
    }
    (l, files)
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
    let list = KNOWN.bytes().chain(rules::VERSION.to_le_bytes()).chain(SINCE.bytes()).fold(by, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01B3));
    let card = device().gpu.pieces_hold_for();
    // (What is prepared goes by what the card can do, too: another number where a driver can more now, or less.)
    let can = &device().gpu.caps;
    let can = ["", "w"][!can.parts as usize].to_string() + ["", "c"][!can.dynamic_clamp as usize];
    Some(folder.join(format!("prepared-{card}{can}-{list:016x}")))
}
/// Everything is there: play meets nothing the driver has to make first. (Where nothing can be kept, as the folder can't be written to, nobody can tell, and nothing is prepared.)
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

/// Says `ready` if everything is there. Makes nothing.
pub fn tell(paths: &Paths, values: &Values) -> u32 {
    if game::find(paths, values).is_none_or(|(g, u)| !game::problems(&g, u.as_deref()).is_empty()) {
        return exit::FILES;
    }
    if let Err(e) = super::open_device(true) {
        say(&e);
        return exit::START;
    }
    if is_prepared() {
        say("ready");
    }
    device().gpu.ended();
    exit::FINE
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
    // How far it is, a line at a time, from here on: some forms are asked for only once their programs are translated. (Until all are, about as many as there were for this card are taken for all.)
    static ASKED: AtomicBool = AtomicBool::new(false);
    static OVER: AtomicBool = AtomicBool::new(false);
    std::thread::spawn(|| {
        while !OVER.load(Acquire) {
            let (n, of) = device().compiled();
            let of = if ASKED.load(Acquire) { of } else { of.max(if device().gpu.caps.parts { 5000 } else { 12_000 }) };
            say(&format!("{} {of}", n.min(of)));
            std::thread::sleep(Duration::from_millis(100));
        }
    });
    let folders: Vec<PathBuf> = [u, Some(g)].into_iter().flatten().collect();
    let (all, files) = programs(&folders);
    let read = t.elapsed();
    if all.len() < 1000 {
        say("the game's archives can't be read");
        return exit::FILES;
    }
    let mut known = Known::ours();
    met.iter().filter_map(|f| std::fs::read_to_string(f).ok()).for_each(|t| known.add(Known::read(&t)));
    // What play was seen to need first, in the order it was met; then the rest, what draws before what computes.
    let place: HashMap<Name, usize> = known.forms.iter().enumerate().rev().map(|(i, f)| (f.0, i)).collect();
    let mut order: Vec<usize> = (0..all.len()).collect();
    order.sort_by_key(|&i| place.get(&all[i].0).copied().unwrap_or(usize::MAX));
    let mut made: HashMap<Name, &'static Arc<Program>> = HashMap::new();
    for i in order {
        let (n, file) = &all[i];
        made.insert(*n, as_loaded(*n, file));
    }
    // Their other forms: those met, and those the rules say; compute programs also so that many small jobs go as one. Then those drawn with together.
    let mut forms: Vec<Option<&'static Arc<Program>>> = known.forms.iter().map(|f| made.get(&f.0).map(|p| f.of(p))).collect();
    let mut used: Vec<&'static Arc<Program>> = Vec::with_capacity(all.len());
    for (n, _) in &all {
        let p = made[n];
        // (The translation, less than a millisecond each: whoever compiles it waits for it here.)
        let u = by_rule(p);
        used.push(u);
        if p.stage == Stage::Compute && p.usable() {
            d.program_as(u, |o| o.many = true);
        }
        // (Where depth can't be clamped by a word in the recording, that is another part of the pipeline: shadows are drawn so.)
        if p.stage == Stage::Vertex && !d.gpu.caps.dynamic_clamp {
            d.prepare_clamped(u);
        }
    }
    let mut pairs = 0;
    if !d.gpu.caps.parts {
        // (No program can be compiled by itself there but those that compute: every two that belong together, in every way the like was drawn.)
        for (v, p, rest) in rules::pairs(&files) {
            let first = known.forms.len();
            known.forms.extend([v, p].map(|i| Form(all[i].0, used[i].options.texels, used[i].options.rw_texels, 0, false)));
            forms.extend([Some(used[v]), Some(used[p])]);
            known.pairs.push(Pair { vertex: first, pixel: Some(first + 1), rest });
        }
        // (Their shadows clamp depth, or don't.)
        if !d.gpu.caps.dynamic_clamp {
            let clamped: Vec<Pair> = known.pairs.iter().filter_map(|p| Some(Pair { rest: format!("{} 2", p.rest.strip_suffix(" 0").filter(|r| r.ends_with(" 40 1"))?), ..p.clone() })).collect();
            known.pairs.extend(clamped);
        }
    }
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
    static STOPPED: AtomicBool = AtomicBool::new(false);
    ASKED.store(true, Release);
    let (mut last, mut moved) = (0, Instant::now());
    loop {
        let (n, of) = d.compiled();
        if n >= of {
            break;
        }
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
    OVER.store(true, Release);
    say("ready");
    d.gpu.ended();
    exit::FINE
}

/// The form of a program the rules say it is used in: itself for most.
fn by_rule(p: &'static Arc<Program>) -> &'static Arc<Program> {
    let f = p.usable().then(|| shaders::Program::parse(p.file()).ok().map(|x| rules::form(&x, &p.shader().table))).flatten().unwrap_or_default();
    if f == (0, 0) { p } else { device().program_as(p, |o| (o.texels, o.rw_texels) = f) }
}

/// A program of the player's copy as the game's own loading makes it (`things`).
fn as_loaded(n: Name, file: &[u8]) -> &'static Arc<Program> {
    let numbers = told::numbers(&told::blocks(file));
    let stage = match shaders::Program::parse(file).map(|p| p.stage) {
        Ok(Stage::Vertex) => "vs",
        Ok(Stage::Pixel) => "ps",
        _ => "cs",
    };
    device().program(&format!("{stage}_{n:016x}"), file, shaders::Options { numbers, ..device().options() })
}

/// What play was seen to draw with together, waiting for its programs to be loaded (`loaded`).
struct Waiting {
    known: Known,
    /// The pairs each program is in, and the programs that are there.
    of: HashMap<Name, Vec<u32>>,
    there: HashMap<Name, &'static Arc<Program>>,
}
static WAITING: Mutex<Option<Waiting>> = Mutex::new(None);

/// The game has loaded a program: the form it will be used in is made ready, and all pipelines whose other half is there as well. The helpers do that behind everything somebody waits for, while the place
/// still loads. (Until 2026-12-28 each was fetched from the store as something was first drawn with it: half a millisecond to a whole one each, a hundred and more in the first pictures of a new place.)
pub fn loaded(name: Name, p: &'static Arc<Program>) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("TLG_READY").is_ok_and(|v| v == "off")) {
        by_rule(p);
        let mut g = WAITING.lock();
        let w = g.get_or_insert_with(|| {
            // (With what this player's runs met beside that. It was prepared with the rest until 2026-12-28, each time the launcher was opened.)
            let mut known = Known::ours();
            super::store_folder().iter().flat_map(|f| met(f)).filter_map(|f| std::fs::read_to_string(f).ok()).for_each(|t| known.add(Known::read(&t)));
            let mut of: HashMap<Name, Vec<u32>> = HashMap::new();
            for (i, p) in known.pairs.iter().enumerate() {
                for f in [Some(p.vertex), p.pixel].into_iter().flatten() {
                    of.entry(known.forms[f].0).or_default().push(i as u32);
                }
            }
            Waiting { known, of, there: HashMap::new() }
        });
        if w.there.insert(name, p).is_some() {
            return;
        }
        for i in w.of.get(&name).into_iter().flatten() {
            let k = &w.known.pairs[*i as usize];
            let half = |i: usize| w.there.get(&w.known.forms[i].0).map(|p| w.known.forms[i].of(p));
            let Some(v) = half(k.vertex) else { continue };
            match k.pixel.map(half) {
                None => _ = device().make_ready(v, None, &k.rest),
                Some(Some(p)) => _ = device().make_ready(v, Some(p), &k.rest),
                Some(None) => {}
            }
        }
    }
}

/// A form of a program: its name; the typed slots that are read by their view's format, and written; the inputs the vertex program lacks; many dispatches as one.
#[derive(Clone, Debug, PartialEq)]
struct Form(Name, u128, u16, u32, bool);
impl Form {
    fn is_plain(&self) -> bool {
        (self.1, self.2, self.3, self.4) == (0, 0, 0, false)
    }
    /// That form of a program.
    fn of(&self, p: &'static Arc<Program>) -> &'static Arc<Program> {
        if self.is_plain() { p } else { device().program_as(p, |o| (o.texels, o.rw_texels, o.unfed, o.many) = (self.1, self.2, self.3, self.4)) }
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
    /// The port's own list with what the rules say of its pairs (`rules::channels`).
    fn ours() -> Known {
        let mut k = Known::read(KNOWN);
        let more: Vec<Pair> = k.pairs.iter().flat_map(|p| rules::channels(&p.rest).into_iter().map(|rest| Pair { rest, ..p.clone() })).collect();
        for p in more {
            if !k.pairs.contains(&p) {
                k.pairs.push(p);
            }
        }
        k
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
        // What was met with one channel is there with each.
        let ours = Known::ours();
        assert!(ours.pairs.len() > k.pairs.len() && ours.pairs[..k.pairs.len()] == k.pairs[..]);
        assert!(ours.pairs.iter().all(|p| rules::channels(&p.rest).into_iter().all(|rest| ours.pairs.contains(&Pair { rest, ..p.clone() }))));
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
