//! Each picture is finished as soon as its scene is drawn, not a frame later.
//!
//! The engine finishes a scene's picture within the next frame's list: brightness, glow, focus, blur and tone before that frame's own scene, smoothing and the interface
//! after it. On the console that let the card work on two things at once; it also showed every picture a whole frame late. Here the first
//! part is held back when it is recorded (`keep`), and done once the frame's own scene is there (`give`), on that scene: what it reads of the
//! one before by name, its depth and its motion, of which there are two that take turns, is this one's then. Everything else has the same
//! name in both. The numbers it is told are those of the frame it is recorded in, which is the scene's now.
//!
//! Where no scene follows (a menu, a loading screen), or something else happens between, it is done as the engine has it.
//! `native finish late|now` (`TLG_FINISH=late`): the engine's way, to compare.

use super::layer::Layer;
use super::things::Shown;
use super::upscaling;
use frame::{Bound, Resource, Uses};
use shaders::EntryKind;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

static NOW: AtomicBool = AtomicBool::new(true);
/// Pictures finished at once, and as the engine has it though it was to be otherwise.
pub static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub fn switch(s: &str) -> Result<(), String> {
    NOW.store(match s { "now" => true, "late" => false, _ => return Err("native finish now|late".into()) }, Relaxed);
    crate::info!("native: a picture is finished {}", if s == "now" { "with its own scene" } else { "a frame later, as the engine does it" });
    Ok(())
}
fn on() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    NOW.load(Relaxed) && *E.get_or_init(|| std::env::var("TLG_FINISH").map_or(true, |v| v != "late"))
}

/// Of the two the engine keeps of each scene.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Which {
    Depth,
    Motion,
}

/// A piece of the finishing, whole.
struct Step {
    program: &'static Arc<frame::Program>,
    words: [u32; 32],
    constants: Vec<Bound>,
    /// The numbers of their copies (`between::State::copied`).
    copies: Vec<u32>,
    uses: Vec<Uses>,
    groups: [u32; 3],
    indirect: Option<(&'static Resource, u32)>,
    /// Entries of its table that name what the scene before left, by where their numbers lie among the words.
    of_before: Vec<(usize, &'static Shown, EntryKind, Which)>,
}

#[derive(Default)]
pub struct State {
    /// Steps are held back now.
    holding: bool,
    held: Vec<Step>,
    /// The scene's light, which it all begins with.
    light: Option<&'static Resource>,
    /// Depth and motion of the scene before.
    before: Option<[&'static Resource; 2]>,
    /// Entries of the step at hand that name them.
    names: Vec<(usize, &'static Shown, EntryKind, Which)>,
    /// This frame's picture is of this frame's scene.
    pub at_once: bool,
}

impl State {
    pub fn holding(&self) -> bool {
        self.holding
    }
    /// Entry `i` of the table of the step at hand shows this. (`word`: where its number lies.)
    pub fn names(&mut self, word: usize, v: &'static Shown, kind: EntryKind) {
        let Some(b) = &self.before else { return };
        let r: *const Resource = v.resource();
        let which = if std::ptr::eq(r, b[0]) { Which::Depth } else if std::ptr::eq(r, b[1]) { Which::Motion } else { return };
        self.names.push((word, v, kind, which));
    }
}

/// The finishing of the last scene begins (its brightness is taken). True: it is held back from here on.
pub fn begins(l: &mut Layer, light: &'static Resource) -> bool {
    let Some([depth, motion]) = upscaling::before(l).filter(|_| on() && l.finishing.held.is_empty()) else { return false };
    let f = &mut l.finishing;
    (f.holding, f.light, f.before) = (true, Some(light), Some([depth, motion]));
    f.names.clear();
    true
}

/// A dispatch while they are held back. `picture`: it is told the numbers for the finished picture.
#[allow(clippy::too_many_arguments)]
pub fn keep(l: &mut Layer, picture: bool, program: &'static Arc<frame::Program>, words: &[u32; 32], constants: &[Bound], copies: &[u32], uses: &[Uses], groups: [u32; 3], indirect: Option<(&'static Resource, u32)>) {
    let of_before = std::mem::take(&mut l.finishing.names);
    // (Focus is told them too, but works with memory its lanes share. The step after it is the last before the scene: tone.)
    if picture && program.shader().group_memory == 0 {
        l.finishing.holding = false;
    }
    l.finishing.held.push(Step { program, words: *words, constants: constants.to_vec(), copies: copies.to_vec(), uses: uses.to_vec(), groups, indirect, of_before });
}

/// Something is drawn while they are held back: the frame's own scene has begun without a last step, or part of the finishing is drawn. That stays
/// where the engine has it, with all before it.
pub fn drawing(l: &mut Layer, scene: bool) {
    if scene {
        l.finishing.holding = false;
    } else {
        l.say("part of a picture's finishing is drawn: it is finished as the engine does it".into());
        give(l);
    }
}

/// What is drawn next goes on from what was held back: it is done now, on this frame's scene if there is one.
pub fn give(l: &mut Layer) {
    if l.finishing.held.is_empty() {
        l.finishing.holding = false;
        return;
    }
    let held = std::mem::take(&mut l.finishing.held);
    l.finishing.holding = false;
    let now = upscaling::drawn(l);
    l.finishing.at_once = now.is_some();
    COUNTS[now.is_none() as usize].fetch_add(1, Relaxed);
    if let Some(light) = l.finishing.light.take() {
        upscaling::scene_done(l, light);
    }
    let before = l.finishing.before;
    for mut s in held {
        if let (Some(now), Some(before)) = (now, before) {
            for (word, v, kind, which) in &s.of_before {
                let r = now[*which as usize];
                match v.number_of(*kind, r) {
                    Ok(n) => {
                        let w = &mut s.words[word / 2];
                        *w = if word % 2 == 0 { *w & 0xFFFF_0000 | n } else { *w & 0xFFFF | n << 16 };
                    }
                    Err(e) => l.say(format!("{} can't be shown the scene's own {which:?}: {e}", s.program.name)),
                }
            }
            for u in &mut s.uses {
                for (a, b) in before.iter().zip(now) {
                    if std::ptr::eq(u.resource, *a) {
                        u.resource = b;
                    }
                }
            }
        }
        l.between.held(&s.copies);
        l.rec.dispatch(s.program, &s.words, &s.constants, &s.copies, &s.uses, s.groups, s.indirect);
    }
}
