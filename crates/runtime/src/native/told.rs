//! Numbers a frame that the engine hands to its programs, made numbers a time (`shares`).
//!
//! What the card moves goes by the frame in many places: how much of its speed a feather or a blade of grass keeps, how far the pictures of a
//! fluttering leaf go on, how quickly a wet coat shows, how much of the last picture stays in the shafts of light, how long the motion blur is. The engine puts these numbers into
//! its blocks of constants; a program's file names every block and field. So they are changed on their way to the card, by name (`BLOCKS`). A few
//! more stand in the programs themselves: these are read from a block of ours (`WRITTEN`, `shaders::Options::numbers`).
//!
//! (How each of them works: `docs/native/ENGINE.md`, "By the frame".)

use crate::shares::{Goes, force, gone, length, of};
use parking_lot::Mutex;
use shaders::{Number, Program};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// A block of constants whose numbers count by the frame.
pub struct Block {
    name: &'static str,
    /// A field that tells it from others of its name, and where that lies.
    with: (&'static str, u32),
    /// Changes the block's numbers for a frame `k` times as long as the console's.
    tell: fn(&mut [f32], f32),
}

/// Where a field lies among a block's numbers.
const fn at(byte: usize) -> usize {
    byte / 4
}

const BLOCKS: &[Block] = &[
    Block { name: "CB_Simulation", with: ("cb_FurTick", 0x1b0), tell: feathers },
    Block { name: "CB_Simulation", with: ("cb_AnimSpeed", 0x100), tell: grass },
    Block { name: "CB_AnimCluster", with: ("cb_AnimParam", 0x10), tell: |b, k| pictures(&mut b[at(0x10)..], k) },
    Block { name: "SkinningConstants", with: ("WindParams", 0x30), tell: skins },
    Block { name: "WetConstants", with: ("ObjectWetParam", 0), tell: |b, k| one(b, 4, Goes::Takes, k) },
    Block { name: "GlobalWetConstants", with: ("WetParam", 0), tell: dries },
    Block { name: "AmbientLightingConstants", with: ("ALParams", 0x140), tell: |b, k| one(b, 0x140, Goes::Takes, k) },
    Block { name: "ConstantBufferPostProcess", with: ("PP_BlurParams", 0x1c0), tell: picture },
];

fn one(b: &mut [f32], byte: usize, goes: Goes, k: f32) {
    if let Some(v) = b.get_mut(at(byte)) {
        *v = of(*v, goes, k);
    }
}

/// What swings (the engine's `SwingParam`, four rows of numbers from `byte` on): v = friction x (v + dt x (hardness x way back + gravity x dt x 30 + ...)).
/// Returns how many times the forces count.
fn swing(b: &mut [f32], byte: usize, k: f32) -> f32 {
    let friction = b[at(byte + 0x3c)];
    let a = force(friction, k);
    b[at(byte + 0x20)] *= a;
    // (The program takes the step twice for gravity.)
    b[at(byte + 0x30)] *= a / k;
    one(b, byte + 0x3c, Goes::Keeps, k);
    a
}

/// The feathers (`cs_simfur`): dry and wet, still and in wind; and how fast they bristle.
fn feathers(b: &mut [f32], k: f32) {
    for g in [0x30, 0x70, 0x100, 0x140] {
        swing(b, g, k);
    }
    one(b, 0x1f0, Goes::Takes, k);
    one(b, 0x1f4, Goes::Takes, k);
}

/// The grass (`cs_simgrass`). The wind's force is told through how strongly it takes hold; what is measured by that force goes along.
fn grass(b: &mut [f32], k: f32) {
    let a = swing(b, 0x30, k);
    swing(b, 0x70, k);
    for row in [0xb0, 0xc0, 0xd0, 0xe0] {
        for x in 0..3 {
            b[at(row) + x] *= a;
        }
    }
    // (From which wind on it swings in another way, and from which back again; from which on its pictures run on undamped.)
    for x in [0x3c, 0x68, 0x7c, 0xa8, 0x11c] {
        b[at(x)] *= a;
    }
    // Its pictures: so many for so much wind; how much slower without any; how much faster with it, and at most.
    b[at(0x100)] *= k / a;
    one(b, 0x104, Goes::Keeps, k);
    b[at(0x108)] *= k * k;
    b[at(0x10c)] *= k;
    b[at(0x110)] *= k;
    b[at(0x114)] *= k;
    one(b, 0x118, Goes::Keeps, k);
}

/// Pictures that run with the wind: fewer than x a frame are none, y are the most, w for so much wind.
fn pictures(b: &mut [f32], k: f32) {
    for x in [0, 1, 3] {
        b[x] *= k;
    }
}

/// The skins (`cs_skinning`): the blur of parts that move, and the pictures of cloth in the wind.
fn skins(b: &mut [f32], k: f32) {
    one(b, 0x24, Goes::Way, k);
    pictures(&mut b[at(0x30)..], k);
}

/// What is wet dries (`cs_wetelapse`): each corner of a mesh loses so much of its wetness a frame. That is kept in half floats, whose steps are 1/2048 at "all wet": a thirtieth of a second's loss is about
/// one of them, an eighth of it isn't half of one and nothing at all, and at more than some seventy frames a second what was wet stayed wet for good. So it dries as often as on the console, each time
/// by as much, and not at all in the frames between.
fn dries(b: &mut [f32], k: f32) {
    static TURNS: Mutex<(u64, i32)> = Mutex::new((u64::MAX, 1));
    let turns = {
        // (All meshes of a frame alike, whatever the game's own thread is at by then.)
        let mut t = TURNS.lock();
        let frame = super::latency::recorded();
        if t.0 != frame {
            *t = (frame, gone());
        }
        t.1
    };
    b[0] *= turns as f32 / k;
}

/// The part of one of the console's frames the engine's shutter is open, as it told last. (Half of it is what cameras do; nothing told yet.)
static SHUTTER: AtomicU32 = AtomicU32::new(0x3f00_0000);
pub fn shutter() -> f32 {
    // (The game's is below zero, -0.3, for which way it blurs. Taken as it is that was almost shut, and what turns by the mouse was blurred six times as far as it may, until 2026-12-27.)
    f32::from_bits(SHUTTER.load(Relaxed)).abs().clamp(0.05, 2.0)
}

/// The finished picture: how much of a frame's way the shutter is open, and how much of the last picture stays in the shafts of light.
fn picture(b: &mut [f32], k: f32) {
    if let Some(v) = b.get(at(0x1c0)) {
        SHUTTER.store(v.to_bits(), Relaxed);
    }
    one(b, 0x1c0, Goes::Way, k);
    one(b, 0x1f8, Goes::Keeps, k);
}

/// The blocks of a program that are told anew, by slot.
pub fn blocks(file: &[u8]) -> Vec<(u8, &'static Block)> {
    let l = Program::blocks(file).unwrap_or_default();
    l.iter().filter_map(|b| BLOCKS.iter().find(|x| x.name == b.name && b.fields.iter().any(|f| f.name == x.with.0 && f.offset == x.with.1)).map(|x| (b.slot as u8, x))).collect()
}

impl Block {
    /// It is the one for the finished picture.
    pub fn picture(&self) -> bool {
        self.with.0 == "PP_BlurParams"
    }
    /// The block's bytes for this frame; None: they are right as they are.
    ///
    /// # Safety
    /// `size` bytes are at `from`.
    pub unsafe fn told(&self, from: *const u8, size: usize) -> Option<Vec<f32>> {
        let k = length();
        if k == 1.0 || size < 0x10 {
            return None;
        }
        let mut b = vec![0f32; size.div_ceil(4)];
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(from, b.as_mut_ptr() as *mut u8, size) };
        (self.tell)(&mut b, k);
        Some(b)
    }
}

// --- Numbers in the programs --------------------------------------------------------------------------------------------------------

/// What a number of a program does once a frame.
#[derive(Clone, Copy)]
enum Does {
    By(Goes),
    /// The square of a way made in a frame: a limit for what counts as standing still.
    Square,
}
use Does::*;

const fn number(v: f32, only: &'static str) -> Number {
    Number { bits: v.to_bits(), only }
}

/// Feathers at rest: how much of their speed they keep, how fast they come to it and what is still a rest; how their angles, their size follow.
static FEATHERS: [Number; 7] = [number(0.6, ""), number(0.006, ""), number(-0.0004, ""), number(0.05, ""), number(0.3, "v_mov_b32"), number(0.8, "v_mul_f32"), number(0.1, "")];
static FEATHERS_DO: [Does; 7] = [By(Goes::Keeps), By(Goes::Takes), Square, By(Goes::Takes), By(Goes::Takes), By(Goes::Keeps), By(Goes::Takes)];
/// Grass that is trodden on: how much of that it keeps, how fast it is; how many pictures it goes on without any wind.
static GRASS: [Number; 3] = [number(0.6, ""), number(0.1, ""), number(0.19 / 32.0, "")];
static GRASS_DO: [Does; 3] = [By(Goes::Keeps), By(Goes::Takes), By(Goes::Adds)];

/// By the block that tells the program: its numbers.
static WRITTEN: &[(&str, &[Number], &[Does])] = &[("cb_FurTick", &FEATHERS, &FEATHERS_DO), ("cb_AnimSpeed", &GRASS, &GRASS_DO)];

/// The numbers of a program that are read from a block of ours.
pub fn numbers(blocks: &[(u8, &'static Block)]) -> &'static [Number] {
    WRITTEN.iter().find(|w| blocks.iter().any(|b| b.1.with.0 == w.0)).map_or(&[], |w| w.1)
}

/// That block for this frame.
pub fn block(numbers: &'static [Number]) -> [f32; 8] {
    let k = length();
    let mut b = [0.0; 8];
    let does = WRITTEN.iter().find(|w| w.1 == numbers).map_or(&[][..], |w| w.2);
    for ((b, n), d) in b.iter_mut().zip(numbers).zip(does) {
        let v = f32::from_bits(n.bits);
        *b = match d {
            By(g) => of(v, *g, k),
            Square => v * k * k,
        };
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    /// v and x of what hangs on a spring in the wind, stepped as `cs_simgrass` does it, eight times for one of the console's.
    #[test]
    fn small_steps_add_up() {
        let k = 0.125f32;
        let mut b = vec![0f32; 72];
        (b[at(0x50)], b[at(0x60)], b[at(0x6c)]) = (3.0, 0.1, 0.6);
        b[at(0xb0)] = 2.0;
        b[at(0x70 + 0x3c)] = 0.75;
        let step = |b: &[f32], v: &mut f32, x: &mut f32, dt: f32, from: f32| {
            let (h, g, f, wind) = (b[at(0x50)], b[at(0x60)], b[at(0x6c)], b[at(0xb0)]);
            *v = f * (*v + dt * (h * from + wind + 30.0 * dt * g * -9.8));
            *x += dt * *v;
        };
        // (The spring's pull held for the console's step: what is left is that the way goes on evenly within it.)
        let (mut v, mut x) = (0.5f32, 0.2f32);
        step(&b, &mut v, &mut x, 1.0 / 30.0, -0.2);
        let (mut u, mut y) = (0.5f32, 0.2f32);
        let mut c = b.clone();
        grass(&mut c, k);
        for _ in 0..8 {
            step(&c, &mut u, &mut y, k / 30.0, -0.2);
        }
        assert!((u - v).abs() < 1e-3, "{u} {v}");
        assert!((y - x).abs() < 6e-3, "{y} {x}");
    }

    #[test]
    fn numbers_and_what_they_do() {
        for w in WRITTEN {
            assert_eq!(w.1.len(), w.2.len());
            assert!(w.1.len() <= 8);
        }
        assert_eq!(block(&GRASS)[..3], [0.6, 0.1, 0.19 / 32.0]);
    }
}
