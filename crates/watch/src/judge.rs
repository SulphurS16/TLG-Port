//! What the grids say: patches of cells that go together, faults of one picture, and what belongs together of them over a while.
//!
//! The thresholds are from sequences of another port's pictures at 1280x720 (2026-12-23): with nothing wrong the largest patch had up to 15 points of
//! strength (once 40, in a fight), a mist that ended inside every second picture 550 to 730; walls that lost a tenth of their light 570 to 590, and up to
//! 35 with nothing wrong. Strengths are for a grid of 920 cells, whatever the picture's size.

use crate::{CELL, EACH};
use std::collections::VecDeque;

/// What the card says of a cell of a picture (`judge.comp`): points, sums of 255ths.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cell {
    /// Points neither the picture before nor the one after shows, how far they are off, those plainly.
    pub foreign: u32,
    pub foreign_by: u32,
    pub foreign_far: u32,
    /// Points both show and it lacks.
    pub missing: u32,
    pub missing_by: u32,
    pub missing_far: u32,
    /// Points of the picture after it that it doesn't show.
    pub new: u32,
    pub new_by: u32,
    /// The cell's points that lie in all three pictures, and the sums of their colours (1023rds) in the one before, in it, in the one after.
    pub same: u32,
    pub colors: [[u32; 3]; 3],
    /// How bright the place itself is (255ths, summed) in the one before, in it, in the one after.
    pub place: [u32; 3],
    /// Of the picture after it: its detail, how far it is off at the same place.
    pub detail: u32,
    pub apart: u32,
    /// Where it was in this one, from the one after, in points.
    pub way: [i16; 2],
    /// Where things move: how the picture goes along with the one before at the very same place, that against itself (255ths squared, 16ths of them), over how many points.
    pub old: i32,
    pub old_by: u32,
    pub old_points: u32,
    /// How much of it moves by itself, of 64 (nothing where the game doesn't say).
    pub moving: u32,
}

impl From<&[u32; EACH]> for Cell {
    fn from(n: &[u32; EACH]) -> Cell {
        Cell {
            foreign: n[0],
            foreign_by: n[1],
            missing: n[2],
            missing_by: n[3],
            new: n[4],
            new_by: n[5],
            same: n[6],
            colors: std::array::from_fn(|p| std::array::from_fn(|c| n[13 + 3 * p + c])),
            place: [n[7], n[8], n[22]],
            detail: n[9],
            apart: n[10],
            foreign_far: n[11],
            missing_far: n[12],
            way: [n[23] as u16 as i16, (n[23] >> 16) as u16 as i16],
            old: n[24] as i32,
            old_by: n[25],
            old_points: n[26],
            moving: n[27],
        }
    }
}

/// Points of a whole cell.
const POINTS: f32 = (CELL * CELL) as f32;

impl Cell {
    /// How much of it only this picture shows or lacks: 255ths a point.
    fn alone(&self) -> f32 {
        (self.foreign_by + self.missing_by) as f32 / POINTS
    }
    /// How much of the picture before stands in this one at its old place, where this one should have moved on: 0 nothing, 1 all of it.
    pub fn double(&self) -> f32 {
        // (With as good as nothing in it, a cell's way is anyone's guess.)
        if self.old_points < 48 || (self.detail as f32) < 2.0 * PLAIN * POINTS { 0.0 } else { self.old as f32 / self.old_by.max(1) as f32 }
    }
    /// By how much the same thing is brighter (darker: below 0) in the picture after it, in 255ths.
    fn goes_on(&self) -> f32 {
        if (self.same as f32) < POINTS / 4.0 {
            return 0.0;
        }
        (0..3).map(|c| self.colors[2][c] as f32 - self.colors[1][c] as f32).sum::<f32>() / 3.0 / self.same as f32 * 255.0 / 1023.0
    }
    /// How much darker (below 0) or brighter the same thing is than in the middle of before and after, in 255ths, less what before and after may differ by.
    fn shade(&self) -> f32 {
        if (self.same as f32) < POINTS / 4.0 {
            return 0.0;
        }
        let mean = |p: usize, c: usize| self.colors[p][c] as f32 / self.same as f32 * 255.0 / 1023.0;
        let off = (0..3).map(|c| mean(1, c) - (mean(0, c) + mean(2, c)) / 2.0).sum::<f32>() / 3.0;
        let apart = (0..3).map(|c| (mean(0, c) - mean(2, c)).abs()).sum::<f32>() / 3.0;
        off.signum() * (off.abs() - 0.5 * apart).max(0.0)
    }
    /// The same of the place itself, wherever its parts came from.
    fn shade_here(&self) -> f32 {
        let [b, m, a] = self.place.map(|v| v as f32 / POINTS);
        let off = m - (b + a) / 2.0;
        off.signum() * (off.abs() - 0.5 * (b - a).abs()).max(0.0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// Something only this picture shows, or it alone lacks.
    Flash,
    /// A part of it darker or brighter than before and after.
    Shade,
    /// Parts of a picture that stayed where they were, or are where they come next, while the rest is on its way: torn, or not moved along.
    Behind,
    /// A picture that goes back on the way the others go: an older one shown again.
    Back,
    /// The same picture twice while all moves.
    Twice,
    /// Pictures in between that aren't half way.
    Uneven,
    /// Something there from one picture to the next, or gone, with nothing like it before or after.
    Pop,
    /// Ghosting: the picture before shows through where things have moved on.
    Double,
    /// A place in a scene that stands, however small, that doesn't come to rest: a thing whose light goes up and down from picture to picture at random, or
    /// that is there in one picture and not in the next, again and again (only the game's own frames show it, those between don't).
    Flicker,
    /// A place in a scene that stands that is always brighter, or always darker, in the pictures between than in the game's own. No flame does that. (Another port.)
    Unlike,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Flash => "flash",
            Kind::Shade => "shade",
            Kind::Behind => "behind",
            Kind::Back => "back",
            Kind::Twice => "twice",
            Kind::Uneven => "uneven",
            Kind::Pop => "pop",
            Kind::Double => "double",
            Kind::Flicker => "flicker",
            Kind::Unlike => "unlike",
        }
    }
}

/// A box in points: from, to.
pub type Area = [u32; 4];

/// One fault of one picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Found {
    pub kind: Kind,
    pub number: u64,
    pub span: u64,
    /// How strong; how many cells.
    pub by: f32,
    pub cells: u32,
    pub at: Area,
    /// In what part of the last pictures it was so (`Flicker` only; near 1: every other picture is the odd one).
    pub often: f32,
}

/// Faults that belong together: the same kind at the same place, one soon after another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Event {
    pub worst: Found,
    /// The first and the last picture, and in how many.
    pub first: u64,
    pub last: u64,
    pub times: u32,
    /// All they covered.
    pub at: Area,
    /// Counted by the watch, from 1 on.
    pub id: u32,
}

/// A patch of cells that touch.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Patch {
    cells: u32,
    by: f32,
    at: [u32; 4],
}

/// The patches of the cells above 0, the strongest first: how many cells, the sum of what they are.
fn patches(v: &[f32], grid: (u32, u32)) -> Vec<Patch> {
    let (w, h) = (grid.0 as usize, grid.1 as usize);
    let mut seen = vec![false; v.len()];
    let mut out = Vec::new();
    let mut todo = Vec::new();
    for s in 0..v.len() {
        if v[s] <= 0.0 || seen[s] {
            continue;
        }
        seen[s] = true;
        todo.push(s);
        let mut p = Patch { cells: 0, by: 0.0, at: [u32::MAX, u32::MAX, 0, 0] };
        while let Some(i) = todo.pop() {
            let (x, y) = (i % w, i / w);
            p.cells += 1;
            p.by += v[i];
            p.at = [p.at[0].min(x as u32), p.at[1].min(y as u32), p.at[2].max(x as u32), p.at[3].max(y as u32)];
            let mut go = |j: usize| {
                if v[j] > 0.0 && !seen[j] {
                    seen[j] = true;
                    todo.push(j);
                }
            };
            if x > 0 { go(i - 1) }
            if x + 1 < w { go(i + 1) }
            if y > 0 { go(i - w) }
            if y + 1 < h { go(i + w) }
        }
        out.push(p);
    }
    out.sort_by(|a, b| b.by.total_cmp(&a.by));
    out
}

/// The middle one of the ways of the cells with something in them.
fn usual(ways: &[[i16; 2]], detail: &[f32]) -> [f32; 2] {
    std::array::from_fn(|k| {
        let mut l: Vec<i16> = ways.iter().zip(detail).filter(|x| *x.1 >= PLAIN).map(|x| x.0[k]).collect();
        if l.is_empty() {
            return 0.0;
        }
        let m = l.len() / 2;
        *l.select_nth_unstable(m).1 as f32
    })
}

fn long(v: [f32; 2]) -> f32 {
    v[0].hypot(v[1])
}

/// Below so much detail (255ths a point) a cell's way says nothing.
const PLAIN: f32 = 2.0;
/// Strength from which a patch counts, by kind: between neighbours, and four pictures apart.
const FLASH: [f32; 2] = [30.0, 90.0];
const SHADE: [f32; 2] = [60.0, 260.0];
/// Cells (of 920) such a patch has at least where it is wide and faint.
const WIDE: f32 = 12.0;
/// From so much of the picture before on a part counts as double; so many of them (of 920) together are a fault.
const DOUBLE: f32 = 0.2;
const DOUBLES: f32 = 5.0;
/// Pictures without another that end an event.
const OVER: u64 = 90;
/// `Kind::Flicker`: over about so many pictures.
const BACK_BY: f32 = 25.0;
/// A cell that by so much (255ths a point) shows what both its neighbours don't, or lacks it, in such a part of them.
const CHANGES: f32 = 2.0;
const OFTEN: f32 = 0.25;
/// A cell with more of it (of 64) moving by itself doesn't stand. (This and the next from another port.)
const STIRS: u32 = 2;
/// What only one picture shows, or lacks, counts where the place as a whole is so much brighter or darker too (255ths).
const BLINKS: f32 = 1.0;
/// A cell whose light goes on by so much from one picture to the next, and so far up as well as down a picture on average. (another port's street, 2026-12-23,
/// 100 pictures with the camera standing: a pot and two bollards that had other things' light in two of five frames 1.2 to 2.6, everything else below 0.1.)
const STEP: f32 = 0.8;
const UP_AND_DOWN: f32 = 0.12;
/// In such a part of the pictures its light has to go on. (Those had 0.35 to 0.45.)
const GOES_ON: f32 = 0.2;
/// Strength from which such a place is told.
const FLICKER: f32 = 2.0;
/// `Kind::Unlike`: by so much (255ths a point) on average, so much of all that changes there one way, and as strong all together.
const LEANS: f32 = 0.6;
const ONE_WAY: f32 = 0.7;
const UNLIKE: f32 = 3.0;
/// Most of a picture new (this share of its cells): another scene.
const CUT: f32 = 0.4;

/// How restless a cell has been.
#[derive(Clone, Copy, Debug, Default)]
struct Restless {
    /// In what part of the last pictures it was the odd one, and by how much a picture.
    odd: [f32; 2],
    /// In what part its light went on, how far up and how far down a picture.
    steps: [f32; 3],
    /// How much brighter it is in pictures between than in those around them (and in those around them than in it, the other way round), and that without its sign.
    leans: [f32; 2],
}
impl Restless {
    fn lean(&mut self, by: f32) {
        self.leans[0] += (by - self.leans[0]) / BACK_BY;
        self.leans[1] += (by.abs() - self.leans[1]) / BACK_BY;
    }
    /// How much brighter (darker: below 0) pictures between always are there.
    fn unlike(&self) -> f32 {
        if self.leans[0].abs() >= LEANS && self.leans[0].abs() >= ONE_WAY * self.leans[1] { self.leans[0] } else { 0.0 }
    }
    fn next(&mut self, odd: f32, step: f32) {
        let go = |v: &mut f32, to: f32| *v += (to - *v) / BACK_BY;
        go(&mut self.odd[0], (odd > 0.0) as u32 as f32);
        go(&mut self.odd[1], odd);
        go(&mut self.steps[0], (step != 0.0) as u32 as f32);
        go(&mut self.steps[1], step.max(0.0));
        go(&mut self.steps[2], (-step).max(0.0));
    }
    /// How much it counts, and in what part of the pictures it was so.
    fn counts(&self) -> (f32, f32) {
        let odd = if self.odd[0] >= OFTEN { self.odd[1] } else { 0.0 };
        let both = self.steps[1].min(self.steps[2]);
        let steps = if both >= UP_AND_DOWN && self.steps[0] >= GOES_ON { 4.0 * both } else { 0.0 };
        if odd > steps { (odd, self.odd[0]) } else { (steps, if steps > 0.0 { self.steps[0] } else { 0.0 }) }
    }
}

/// What was said of a picture and the one after it, for those that come.
struct Past {
    number: u64,
    /// From the picture after it to it, by the later one's cells; how much detail that one has there; how much of it was new.
    ways: Vec<[i16; 2]>,
    detail: Vec<f32>,
    new: Vec<f32>,
    usual: [f32; 2],
    /// How bright the later one is, 255ths a point.
    light: f32,
}

/// Counts over a stretch of the same settings.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Seen {
    pub pictures: u64,
    /// Of them standing (the usual way none) and moving; their detail, and how far a standing one is from the next (255ths a point, summed).
    pub still: u64,
    pub moving: u64,
    pub detail: [f64; 2],
    pub restless: f64,
    /// Pictures in between while all moves, and how far on their way they were (summed; a half is right).
    pub between: u64,
    pub on_the_way: f64,
    /// Parts of pictures that move, and how many of them show the picture before as well (`DOUBLE`), in pictures between and in the game's own.
    pub parts: [u64; 2],
    pub double: [u64; 2],
}

pub struct Judge {
    size: (u32, u32),
    grid: (u32, u32),
    past: VecDeque<Past>,
    open: Vec<Event>,
    ids: u32,
    uneven: VecDeque<u64>,
    /// The last picture's `ease`.
    eased: f32,
    /// Pictures after which another scene began.
    cuts: VecDeque<u64>,
    restless: Vec<Restless>,
    pub seen: Seen,
}

impl Judge {
    pub fn new(size: (u32, u32), grid: (u32, u32)) -> Judge {
        Judge { size, grid, past: VecDeque::new(), open: Vec::new(), ids: 0, uneven: VecDeque::new(), eased: 1.0, cuts: VecDeque::new(), restless: vec![Restless::default(); (grid.0 * grid.1) as usize], seen: Seen::default() }
    }

    /// Of the pictures it looks at.
    pub fn size(&self) -> (u32, u32) {
        self.size
    }
    /// Events counted so far.
    pub fn ids(&self) -> u32 {
        self.ids
    }

    fn area(&self, p: &Patch) -> Area {
        [p.at[0] * CELL, p.at[1] * CELL, ((p.at[2] + 1) * CELL).min(self.size.0), ((p.at[3] + 1) * CELL).min(self.size.1)]
    }

    /// What is wrong with picture `number`, put between those `span` before and after it. `between`: it was drawn between two of the game's own. `ease`: how
    /// much stronger than usual something has to be to count, 1 and up: with a quick camera whatever stands right before it goes by within a picture.
    pub fn look(&mut self, number: u64, span: u64, cells: &[Cell], between: bool, ease: f32) -> Vec<Found> {
        let grid = self.grid;
        if cells.len() != grid.0 as usize * grid.1 as usize {
            return Vec::new();
        }
        let (scale, far) = (920.0 / cells.len() as f32, (span > 1) as usize);
        let mut out = Vec::new();
        // (Across a cut nothing is compared but with the direct neighbours: a scene that begins as another ends, and its light settling, is no fault.)
        if span > 1 && self.cuts.iter().any(|c| *c + span >= number && *c < number + span) {
            return out;
        }
        let mut put = |kind, p: &Patch, at: Area| out.push(Found { kind, number, span, by: p.by * scale, cells: p.cells, at, often: 0.0 });
        // (Another scene from the next picture on, which has next to nothing of the one before: what this one lacks of either says nothing.)
        let share = cells.iter().filter(|c| c.new_by as f32 > 4.0 * POINTS).count() as f32 / cells.len() as f32;
        let sum = |f: fn(&Cell) -> u32| cells.iter().map(|c| f(c) as u64).sum::<u64>();
        let cut = share >= CUT && 2 * sum(|c| c.missing_by) < sum(|c| c.new_by);
        // Only here, or only here not.
        let v: Vec<f32> = cells.iter().map(|c| c.alone() - 2.5).collect();
        if !cut && let Some(p) = patches(&v, grid).first().filter(|p| p.by * scale >= FLASH[far] * ease) {
            put(Kind::Flash, p, self.area(p));
        }
        // Darker, brighter. (While all of the picture fades, parts of it are like others elsewhere: then only what is so at the place itself, too.)
        let light = |p: usize| cells.iter().map(|c| c.place[p] as f64).sum::<f64>();
        let fades = (light(0) - light(2)).abs() > 0.08 * light(0).max(light(2));
        for sign in if cut { [].as_slice() } else { [-1.0f32, 1.0].as_slice() } {
            let v: Vec<f32> = cells.iter().map(|c| (if fades { (sign * c.shade()).min(sign * c.shade_here()) } else { sign * c.shade() }) - 1.0).collect();
            if let Some(p) = patches(&v, grid).first().filter(|p| p.by * scale >= SHADE[far] * ease && p.cells as f32 * scale >= WIDE) {
                put(Kind::Shade, p, self.area(p));
            }
        }
        if span != 1 {
            return out;
        }
        let ways: Vec<[i16; 2]> = cells.iter().map(|c| c.way).collect();
        let detail: Vec<f32> = cells.iter().map(|c| c.detail as f32 / POINTS).collect();
        let new: Vec<f32> = cells.iter().map(|c| c.new_by as f32 / POINTS).collect();
        let on = usual(&ways, &detail);
        // (By the width of a picture of 1280.)
        let points = self.size.0 as f32 / 1280.0;
        let mean = |v: &[f32]| v.iter().map(|x| *x as f64).sum::<f64>() / v.len() as f64;
        // (Where all goes by quickly a few parts seem to stand.)
        let slack = ease.sqrt().clamp(1.0, 5.0);
        self.seen.pictures += 1;
        let moves = long(on) >= 1.5 * points;
        self.seen.detail[moves as usize] += mean(&detail);
        if moves {
            self.seen.moving += 1;
        } else {
            self.seen.still += 1;
            self.seen.restless += cells.iter().map(|c| c.apart as f64).sum::<f64>() / (POINTS as f64 * cells.len() as f64);
        }
        // What shows through of the one before. (Not where all only begins to move behind this one: it is as the one before, as it should be.)
        let begins = self.past.back().is_some_and(|p| p.number + 1 == number && long(p.usual) < 0.25 * long(on));
        let v: Vec<f32> = cells.iter().map(|c| if c.double() >= DOUBLE && !begins { c.double().min(1.0) } else { 0.0 }).collect();
        let k = !between as usize;
        self.seen.parts[k] += cells.iter().filter(|c| !begins && c.old_points >= 48 && c.detail as f32 >= 2.0 * PLAIN * POINTS).count() as u64;
        self.seen.double[k] += v.iter().filter(|x| **x > 0.0).count() as u64;
        if !cut && let Some(p) = patches(&v, grid).first().filter(|p| p.cells as f32 * scale >= DOUBLES * slack) {
            // (Strong as a flash of as many cells is.)
            out.push(Found { kind: Kind::Double, number, span, by: 10.0 * p.by * scale, cells: p.cells, at: self.area(p), often: 0.0 });
        }
        // How far it is on the way from the one before to the one after.
        if let Some(l) = self.past.back().filter(|p| p.number + 1 == number) {
            let (a, b) = (l.usual, on);
            let whole = [a[0] + b[0], a[1] + b[1]];
            let step = long(whole);
            let one_way = a[0] * b[0] + a[1] * b[1];
            // (Back, and on again: a camera that shakes does so too, but not once between steps that go on.)
            let earlier = self.past.iter().rev().nth(1).map_or([0.0; 2], |p| p.usual);
            if one_way < 0.0 && long(a).min(long(b)) >= 2.0 * points * slack && earlier[0] * b[0] + earlier[1] * b[1] > 0.0 && long(earlier) >= 1.5 * points {
                out.push(Found { kind: Kind::Back, number, span, by: long(a) / points, cells: cells.len() as u32, at: [0, 0, self.size.0, self.size.1], often: 0.0 });
            }
            let twice = long(a) <= 0.1 * long(b).min(long(earlier)) && long(b).min(long(earlier)) >= 2.0 * points && earlier[0] * b[0] + earlier[1] * b[1] > 0.0;
            // (A turn that goes on: both steps point the same way, or one is none.)
            if step >= 6.0 * points && one_way >= 0.0 {
                let usual_part = (a[0] * whole[0] + a[1] * whole[1]) / (step * step);
                if between {
                    self.seen.between += 1;
                    self.seen.on_the_way += usual_part as f64;
                }
                if between && (usual_part - 0.5).abs() > 0.2 {
                    self.uneven.push_back(number);
                    while self.uneven.front().is_some_and(|n| n + 60 < number) {
                        self.uneven.pop_front();
                    }
                    if self.uneven.len() >= 5 {
                        out.push(Found { kind: Kind::Uneven, number, span, by: 100.0 * (usual_part - 0.5).abs(), cells: cells.len() as u32, at: [0, 0, self.size.0, self.size.1], often: 0.0 });
                    }
                }
            }
            // Parts that stand still for this one picture, where they moved into the one before it and move on out of it, while others go on. All of it: the
            // picture before once more.
            if let Some(e) = self.past.iter().rev().nth(1).filter(|p| p.number + 2 == number) {
                let f = |w: [i16; 2]| [w[0] as f32, w[1] as f32];
                // (Some: whether it stands.)
                let l: Vec<Option<bool>> = (0..cells.len())
                    .map(|i| {
                        let (a, b, c) = (f(e.ways[i]), f(l.ways[i]), f(ways[i]));
                        let least = long(a).min(long(c));
                        if l.detail[i] < 2.0 * PLAIN || least < 2.0 * points || a[0] * c[0] + a[1] * c[1] < 0.5 * long(a) * long(c) {
                            return None;
                        }
                        let part = (a[0] * b[0] + a[1] * b[1]) / (long(a) * long(a));
                        if long(b) <= 0.2 * least { Some(true) } else { (0.4..2.5).contains(&part).then_some(false) }
                    })
                    .collect();
                let count = |v: bool| l.iter().filter(|x| **x == Some(v)).count();
                let (stand, go_on) = (count(true), count(false));
                if twice && stand > 9 * go_on {
                    out.push(Found { kind: Kind::Twice, number, span, by: long(b) / points, cells: stand as u32, at: [0, 0, self.size.0, self.size.1], often: 0.0 });
                }
                let v: Vec<f32> = l.iter().map(|x| (*x == Some(true)) as u32 as f32).collect();
                if let Some(p) = patches(&v, grid).first().filter(|p| p.by * scale >= 6.0 * slack && go_on as f32 * scale >= 60.0) {
                    out.push(Found { kind: Kind::Behind, number, span, by: p.by * scale, cells: p.cells, at: self.area(p), often: 0.0 });
                }
            }
        }
        // Places that don't come to rest, small ones too (a pot, a bollard: two to four cells), while the picture stands and they do.
        let mut now = vec![false; cells.len()];
        // (Most of the picture goes on at once, brighter, darker or another one: a fade, a lamp, a cut. Nothing of that says something of a place.)
        let all_at_once = cells.iter().filter(|c| c.goes_on().abs() > STEP || c.alone() > CHANGES).count() as f32 > 0.3 * cells.len() as f32;
        for ((r, c), now) in self.restless.iter_mut().zip(cells).zip(&mut now) {
            // (Not where something moves by itself, grass in the wind: `moving`.)
            let stands = !moves && !all_at_once && c.moving <= STIRS && long([c.way[0] as f32, c.way[1] as f32]) < 1.5 * points;
            // (What only this picture shows, or lacks, counts where the place as a whole says so too: plants that sway close by show something else in every picture.)
            let odd = c.shade().abs().max(if c.shade_here().abs() > BLINKS { c.alone() - 1.0 } else { 0.0 });
            let odd = if stands && odd > CHANGES { odd } else { 0.0 };
            let step = if stands { c.goes_on() } else { 0.0 };
            let step = if step.abs() > STEP { step } else { 0.0 };
            *now = odd > 0.0 || step != 0.0;
            r.next(odd, step);
            r.lean(if !stands { 0.0 } else if between { c.shade() } else { -c.shade() });
        }
        // (Said with a picture between.)
        for sign in if between { [-1.0f32, 1.0].as_slice() } else { &[] } {
            let v: Vec<f32> = self.restless.iter().map(|r| (sign * r.unlike()).max(0.0)).collect();
            if let Some(p) = patches(&v, grid).first().filter(|p| p.by * scale >= UNLIKE) {
                out.push(Found { kind: Kind::Unlike, number, span, by: p.by * scale, cells: p.cells, at: self.area(p), often: sign * p.by / p.cells as f32 });
            }
        }
        let v: Vec<f32> = self.restless.iter().map(|r| r.counts().0).collect();
        for p in patches(&v, grid).iter().take(12).filter(|p| p.by * scale >= FLICKER) {
            let l: Vec<usize> = (p.at[1]..=p.at[3]).flat_map(|y| (p.at[0]..=p.at[2]).map(move |x| (y * grid.0 + x) as usize)).filter(|&i| v[i] > 0.0).collect();
            // (Told with a picture that shows it.)
            if l.iter().any(|&i| now[i]) {
                let often = l.iter().map(|&i| self.restless[i].counts().1).fold(0.0, f32::max);
                out.push(Found { kind: Kind::Flicker, number, span, by: p.by * scale, cells: p.cells, at: self.area(p), often });
            }
        }
        if new.iter().filter(|n| **n > 4.0).count() as f32 >= CUT * new.len() as f32 {
            self.cuts.push_back(number);
            if self.cuts.len() > 16 {
                self.cuts.pop_front();
            }
        }
        self.past.push_back(Past { number, ways, detail, new, usual: on, light: (light(2) / (POINTS as f64 * cells.len() as f64)) as f32 });
        // Something new at once in the third last picture, with as good as nothing new at the place before and since.
        if self.past.len() >= 8 {
            let k = self.past.len() - 4;
            let there = &self.past[k];
            // (Most of the picture new: another scene, not a thing in this one. So is one that goes black, or comes from there.)
            let black = self.past.iter().skip(k - 1).take(2).any(|p| p.light < 3.0);
            let share = there.new.iter().filter(|n| **n > 4.0).count() as f32 / there.new.len() as f32;
            if share < CUT && !black && self.past.iter().zip(self.past.iter().skip(1)).all(|(a, b)| a.number + 1 == b.number) {
                let v: Vec<f32> = (0..there.new.len())
                    .map(|i| {
                        let most = self.past.iter().enumerate().filter(|x| x.0 != k).map(|x| x.1.new[i]).fold(0f32, f32::max);
                        there.new[i] - 4.0 - 4.0 * most
                    })
                    .collect();
                if let Some(p) = patches(&v, grid).first().filter(|p| p.by * scale >= 1.5 * FLASH[0] * ease.max(self.eased)) {
                    // (The grid's pictures: what was new is in the one after.)
                    let f = Found { kind: Kind::Pop, number: there.number + 1, span, by: p.by * scale, cells: p.cells, at: self.area(p), often: 0.0 };
                    out.push(f);
                }
            }
            self.past.pop_front();
        }
        self.eased = ease;
        out
    }

    /// Puts a fault to those it belongs to. Whether pictures of it are worth keeping: it is new, or much worse than what was kept.
    pub fn put(&mut self, f: Found) -> (Event, bool) {
        let touch = |a: &Area, b: &Area| a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
        // (Seen in one picture against its neighbours and against those further off: one fault.)
        // (Places that don't come to rest are each one of their own, however near to each other.)
        let place = f.kind == Kind::Flicker;
        if let Some(e) = self.open.iter_mut().find(|e| e.worst.kind == f.kind && touch(if place { &e.worst.at } else { &e.at }, &f.at) && f.number <= e.last + OVER && f.number + OVER >= e.first) {
            e.times += (f.number != e.last) as u32;
            (e.first, e.last) = (e.first.min(f.number), e.last.max(f.number));
            if !place {
                e.at = [e.at[0].min(f.at[0]), e.at[1].min(f.at[1]), e.at[2].max(f.at[2]), e.at[3].max(f.at[3])];
            }
            let worse = f.by > 2.0 * e.worst.by;
            if worse {
                e.worst = f;
            }
            if place {
                e.worst.often = e.worst.often.max(f.often);
            }
            return (*e, worse);
        }
        self.ids += 1;
        let e = Event { worst: f, first: f.number, last: f.number, times: 1, at: f.at, id: self.ids };
        self.open.push(e);
        (e, true)
    }

    /// The events that are over by picture `number` (all: `u64::MAX`).
    pub fn over(&mut self, number: u64) -> Vec<Event> {
        let (done, open) = self.open.drain(..).partition(|e| number == u64::MAX || e.last + OVER < number);
        self.open = open;
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const GRID: (u32, u32) = (40, 23);
    const SIZE: (u32, u32) = (1280, 720);

    /// A picture of a scene that moves by `way`, with nothing wrong.
    fn plain(way: [i16; 2]) -> Vec<Cell> {
        vec![Cell { same: 1024, colors: [[1024 * 300; 3]; 3], place: [1024 * 75; 3], detail: 1024 * 6, way, ..Cell::default() }; 920]
    }
    fn within(l: &mut [Cell], at: [usize; 4], f: impl Fn(&mut Cell)) {
        for y in at[1]..=at[3] {
            for x in at[0]..=at[2] {
                f(&mut l[y * 40 + x]);
            }
        }
    }

    #[test]
    fn nothing_wrong_says_nothing() {
        let mut j = Judge::new(SIZE, GRID);
        for n in 2..40 {
            assert_eq!(j.look(n, 1, &plain([8, 0]), n % 2 == 0, 1.0), vec![]);
            assert_eq!(j.look(n, 4, &plain([32, 0]), n % 2 == 0, 1.0), vec![]);
        }
        assert_eq!((j.seen.pictures, j.seen.moving, j.seen.between), (38, 38, 18));
        assert!((j.seen.on_the_way / j.seen.between as f64 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn a_thing_gone_for_one_picture() {
        let mut j = Judge::new(SIZE, GRID);
        let mut l = plain([0, 0]);
        within(&mut l, [10, 5, 12, 6], |c| (c.missing, c.missing_by) = (700, 700 * 40));
        let f = j.look(7, 1, &l, false, 1.0);
        assert_eq!((f.len(), f[0].kind, f[0].cells, f[0].at), (1, Kind::Flash, 6, [320, 160, 416, 224]));
        // (A few cells a little off, as in any fight, are nothing.)
        let mut l = plain([0, 0]);
        within(&mut l, [10, 5, 12, 6], |c| (c.foreign, c.foreign_by) = (200, 200 * 30));
        assert_eq!(j.look(8, 1, &l, false, 1.0), vec![]);
    }

    #[test]
    fn a_light_out_for_one_picture() {
        let mut j = Judge::new(SIZE, GRID);
        let dim = |by: u32| {
            let mut l = plain([2, 0]);
            within(&mut l, [20, 2, 34, 11], |c| c.colors[1] = [1024 * (300 - by); 3]);
            l
        };
        // (16 of 1023: four of 255.)
        let f = j.look(3, 1, &dim(16), true, 1.0);
        assert_eq!((f.len(), f[0].kind, f[0].cells, f[0].at), (1, Kind::Shade, 150, [640, 64, 1120, 384]));
        assert_eq!(j.look(4, 1, &dim(3), true, 1.0), vec![]);
        // On its way from bright to dark it is no fault.
        let mut l = plain([2, 0]);
        within(&mut l, [20, 2, 34, 11], |c| c.colors = [[1024 * 340; 3], [1024 * 310; 3], [1024 * 300; 3]]);
        assert_eq!(j.look(5, 1, &l, true, 1.0), vec![]);
    }

    #[test]
    fn what_stays_behind() {
        // (Look n says how picture n + 1 moved from picture n.) A cloud that stays in every picture between while all turns by 10, and goes 20 with the next.
        let cloud = |way: i16, at: [usize; 4]| {
            let mut l = plain([10, 0]);
            within(&mut l, at, |c| c.way = [way, 0]);
            l
        };
        let run = |ways: [i16; 6], at| {
            let mut j = Judge::new(SIZE, GRID);
            (0..6).flat_map(|n| j.look(n as u64 + 3, 1, &cloud(ways[n], at), false, 1.0)).map(|f| (f.kind, f.number, f.cells, f.at)).collect::<Vec<_>>()
        };
        let l = run([20, 0, 20, 0, 20, 0], [10, 5, 18, 9]);
        assert_eq!(l, [(Kind::Behind, 5, 45, [320, 160, 608, 320]), (Kind::Behind, 7, 45, [320, 160, 608, 320])]);
        // The interface stands in all of them, a thing of its own goes its own way: no fault.
        assert_eq!(run([0; 6], [10, 5, 18, 9]), []);
        assert_eq!(run([-6, -6, -5, -6, -7, -6], [10, 5, 18, 9]), []);
        // Torn: the larger, lower part of one picture is the one before's.
        assert_eq!(run([10, 10, 0, 20, 10, 10], [0, 9, 39, 22]), [(Kind::Behind, 6, 560, [0, 288, 1280, 720])]);
    }

    #[test]
    fn the_same_picture_twice() {
        let mut j = Judge::new(SIZE, GRID);
        let l: Vec<_> = (3..12).flat_map(|n| j.look(n, 1, &plain([if n == 7 { 0 } else { 5 }, 0]), false, 1.0)).map(|f| (f.kind, f.number)).collect();
        // (Look 7 says picture 8 didn't move from 7.)
        assert_eq!(l, [(Kind::Twice, 8)]);
        // A camera that stops, or starts, does nothing wrong.
        let mut j = Judge::new(SIZE, GRID);
        assert_eq!((3..12).flat_map(|n| j.look(n, 1, &plain([if n > 6 { 0 } else { 5 }, 0]), false, 1.0)).count(), 0);
        let mut j = Judge::new(SIZE, GRID);
        assert_eq!((3..12).flat_map(|n| j.look(n, 1, &plain([if n < 6 { 0 } else { 5 }, 0]), false, 1.0)).count(), 0);
    }

    #[test]
    fn pictures_between_that_are_not_half_way() {
        let mut j = Judge::new(SIZE, GRID);
        let mut found = Vec::new();
        for n in 2..30 {
            // (Every picture between is a fifth of the way on.)
            found.extend(j.look(n, 1, &plain([if n % 2 == 1 { 4 } else { 16 }, 0]), n % 2 == 0, 1.0));
        }
        assert!(!found.is_empty() && found.iter().all(|f| f.kind == Kind::Uneven && (f.by - 30.0).abs() < 1e-3), "{found:?}");
        assert!((j.seen.on_the_way / j.seen.between as f64 - 0.2).abs() < 1e-6);
    }

    #[test]
    fn an_older_picture_once_more() {
        let mut j = Judge::new(SIZE, GRID);
        let mut found = Vec::new();
        // (All go on by 8, one goes back to where the one before the last was.)
        for n in 2..20 {
            found.extend(j.look(n, 1, &plain([[8, -8, 24][(n + 1 == 10) as usize + 2 * (n == 10) as usize], 0]), false, 1.0));
        }
        assert_eq!(found.iter().map(|f| (f.kind, f.number, f.by)).collect::<Vec<_>>(), [(Kind::Back, 10, 8.0)]);
    }

    #[test]
    fn something_there_at_once() {
        let mut j = Judge::new(SIZE, GRID);
        let mut found = Vec::new();
        for n in 2..30 {
            let mut l = plain([0, 0]);
            if n == 15 {
                within(&mut l, [4, 4, 7, 7], |c| (c.new, c.new_by) = (900, 900 * 30));
            }
            // (A fire: new all the time.)
            within(&mut l, [30, 10, 32, 12], |c| (c.new, c.new_by) = (500, 500 * 30));
            found.extend(j.look(n, 1, &l, false, 1.0));
        }
        assert_eq!(found.iter().map(|f| (f.kind, f.number, f.at)).collect::<Vec<_>>(), [(Kind::Pop, 16, [128, 128, 256, 256])]);
    }

    #[test]
    fn a_small_thing_that_keeps_changing() {
        // (The light of picture n, in 1023rds.) A pot with another thing's light in some frames; a glare only every other picture has; a lamp that goes out; a man who
        // walks past; the rest stands.
        let pot = |n: u64| 300 - [0, 0, 12, 12, 12, 0, 0, 0, 24, 0, 0, 24, 12][(n * 7 % 13) as usize];
        let cells = |n: u64, way: i16| {
            let mut l = plain([way, 0]);
            within(&mut l, [20, 12, 20, 14], |c| c.colors = [n - 1, n, n + 1].map(|n| [1024 * pot(n); 3]));
            within(&mut l, [5, 5, 6, 5], |c| {
                if n % 2 == 1 { (c.foreign, c.foreign_by) = (300, 1024 * 8) } else { (c.missing, c.missing_by) = (300, 1024 * 8) }
                c.place = [n - 1, n, n + 1].map(|n| 1024 * (100 + 4 * (n % 2) as u32));
            });
            // (The same as the pot, on something the game says is on its way.)
            within(&mut l, [35, 12, 35, 14], |c| (c.colors, c.moving) = ([n - 1, n, n + 1].map(|n| [1024 * pot(n); 3]), 9));
            // (Grass that sways before the camera: something else in every picture, and yet as bright.)
            within(&mut l, [20, 18, 24, 21], |c| (c.foreign, c.foreign_by, c.place) = (600, 1024 * 12, [n - 1, n, n + 1].map(|n| 1024 * 100 + 600 * (n % 9) as u32)));
            within(&mut l, [30, 5, 31, 6], |c| c.colors = [n - 1, n, n + 1].map(|n| [1024 * 300u32.saturating_sub(4 * n as u32).max(100); 3]));
            within(&mut l, [10, 18, 12, 21], |c| (c.colors, c.way) = ([[1024 * 300; 3], [1024 * 200; 3], [1024 * (200 + 50 * (n % 3) as u32); 3]], [12, 0]));
            l
        };
        let mut j = Judge::new(SIZE, GRID);
        let l: Vec<Found> = (2..200).flat_map(|n| j.look(n, 1, &cells(n, 0), n % 2 == 0, 1.0)).filter(|f| f.kind == Kind::Flicker).collect();
        let at = |f: &Found| (f.at[0] / CELL, f.at[1] / CELL);
        let mut places: Vec<_> = l.iter().map(at).collect();
        places.sort();
        places.dedup();
        assert!(l[0].number > 4, "{:?}", l[0]);
        assert_eq!(places, [(5, 5), (20, 12)]);
        let of = |p| l.iter().filter(|f| at(f) == p).last().unwrap();
        assert!((0.25..0.8).contains(&of((20, 12)).often) && of((20, 12)).by > 2.0, "{:?}", of((20, 12)));
        assert!(of((5, 5)).often > 0.95, "every other picture: {:?}", of((5, 5)));
        // While the camera moves the cells don't hold still: nothing is said.
        let mut j = Judge::new(SIZE, GRID);
        assert_eq!((2..150).flat_map(|n| j.look(n, 1, &cells(n, 9), n % 2 == 0, 1.0)).filter(|f| f.kind == Kind::Flicker).count(), 0);
    }

    #[test]
    fn a_cut_is_no_flash() {
        // Black, then from picture 10 on another scene, which grows darker at once: against the pictures four before and after it differs from both.
        let whole = |f: fn(&mut Cell)| {
            let mut l = plain([0, 0]);
            l.iter_mut().for_each(f);
            l
        };
        let mut j = Judge::new(SIZE, GRID);
        let mut found = Vec::new();
        for n in 2..20u64 {
            let near = if n == 9 { whole(|c| (c.new, c.new_by) = (1024, 1024 * 90)) } else { plain([0, 0]) };
            found.extend(j.look(n, 1, &near, false, 1.0));
            if n >= 5 {
                let far = if (10..14).contains(&(n - 3)) { whole(|c| (c.foreign, c.foreign_by) = (1024, 1024 * 12)) } else { plain([0, 0]) };
                found.extend(j.look(n - 3, 4, &far, false, 1.0));
            }
        }
        assert_eq!(found, []);
        // (Without a cut before it, it is one.)
        assert_eq!(j.look(40, 4, &whole(|c| (c.foreign, c.foreign_by) = (1024, 1024 * 12)), false, 1.0)[0].kind, Kind::Flash);
    }

    #[test]
    fn a_fade_and_a_cut_are_no_faults() {
        // The title goes dark, and parts of it are found again in darker places: at the place itself it is on its way.
        let mut j = Judge::new(SIZE, GRID);
        let mut l = plain([0, 0]);
        l.iter_mut().for_each(|c| c.place = [1024 * 60, 1024 * 30, 0]);
        within(&mut l, [10, 5, 29, 12], |c| c.colors[1] = [1024 * 200; 3]);
        assert_eq!(j.look(3, 1, &l, false, 1.0), vec![]);
        l.iter_mut().for_each(|c| c.place = [1024 * 60, 1024 * 30, 1024 * 60]);
        assert_eq!(j.look(4, 1, &l, false, 1.0).iter().map(|f| f.kind).collect::<Vec<_>>(), [Kind::Shade]);
        // The loading screen's last words, black, then the world: all of it new. The same with a picture of nothing in one scene: a fault.
        let mut l = plain([0, 0]);
        l.iter_mut().for_each(|c| (c.new, c.new_by) = (1000, 1000 * 40));
        within(&mut l, [10, 5, 12, 6], |c| (c.missing, c.missing_by) = (700, 700 * 40));
        assert_eq!(j.look(5, 1, &l, false, 1.0), vec![]);
        l.iter_mut().for_each(|c| (c.missing, c.missing_by) = (1000, 1000 * 40));
        assert_eq!(j.look(6, 1, &l, false, 1.0).iter().map(|f| f.kind).collect::<Vec<_>>(), [Kind::Flash]);
    }

    #[test]
    fn pictures_in_between_that_are_always_darker_somewhere() {
        // A lamp's glare that is a little weaker in every picture in between, and a flame that is another one in each of the game's frames, which the picture after it shows again.
        let flame = |n: u64| 300 + [0, 40, 10, 70, 30, 55, 5][(n / 2 % 7) as usize];
        let glare = |n: u64| if n % 2 == 0 { 392 } else { 400 };
        let mut j = Judge::new(SIZE, GRID);
        let mut found = Vec::new();
        for n in 2..200u64 {
            let mut l = plain([0, 0]);
            within(&mut l, [8, 8, 9, 9], |c| c.colors = [n - 1, n, n + 1].map(|n| [1024 * glare(n); 3]));
            within(&mut l, [20, 12, 20, 13], |c| c.colors = [n - 1, n, n + 1].map(|n| [1024 * flame(n + 1); 3]));
            found.extend(j.look(n, 1, &l, n % 2 == 0, 1.0).into_iter().filter(|f| f.kind == Kind::Unlike));
        }
        assert!(!found.is_empty() && found.iter().all(|f| f.at == [256, 256, 320, 320] && f.number % 2 == 0), "{found:?}");
        let by = found.last().unwrap().often;
        assert!((by + 8.0 * 255.0 / 1023.0).abs() < 0.1, "{by}");
        // (What the flame does is no fault of a picture in between.)
        assert_eq!(found.iter().filter(|f| f.at[0] >= 640).count(), 0);
    }

    #[test]
    fn the_picture_before_shows_through() {
        let mut j = Judge::new(SIZE, GRID);
        let mut found = Vec::new();
        for n in 2..20 {
            let mut l = plain([8, 0]);
            // (All of it moves; in one picture six tenths of the last one stand in a corner of it, elsewhere next to nothing.)
            l.iter_mut().for_each(|c| (c.old, c.old_by, c.old_points) = (-300, 60_000, 400));
            if n == 9 {
                within(&mut l, [4, 4, 8, 7], |c| c.old = 36_000);
                // (Too few points to say.)
                within(&mut l, [20, 4, 28, 7], |c| (c.old, c.old_points) = (36_000, 40));
            }
            found.extend(j.look(n, 1, &l, n % 2 == 1, 1.0));
        }
        assert_eq!(found.iter().map(|f| (f.kind, f.number, f.cells, f.at, f.by.round())).collect::<Vec<_>>(), [(Kind::Double, 9, 20, [128, 128, 288, 256], 120.0)]);
        assert_eq!((j.seen.double, j.seen.parts[1]), ([20, 0], 9 * 920));
        // The camera stands, and turns from picture 30 on: that one is as the one before, and no fault.
        let turns = || {
            let mut l = plain([8, 0]);
            l.iter_mut().for_each(|c| (c.old, c.old_by, c.old_points) = (60_000, 60_000, 400));
            l
        };
        assert_eq!(j.look(29, 1, &plain([0, 0]), false, 1.0), []);
        assert_eq!(j.look(30, 1, &turns(), false, 1.0), []);
        // (It did move before the next one, so there it is one.)
        assert_eq!(j.look(31, 1, &turns(), true, 1.0)[0].kind, Kind::Double);
    }

    #[test]
    fn faults_that_belong_together() {
        let mut j = Judge::new(SIZE, GRID);
        let f = |number, by, x: u32| Found { kind: Kind::Flash, number, span: 1, by, cells: 9, at: [x, 100, x + 100, 200], often: 0.0 };
        assert!(j.put(f(10, 100.0, 0)).1);
        for n in 1..20 {
            assert!(!j.put(f(10 + 2 * n, 110.0, 20)).1);
        }
        assert!(j.put(f(60, 500.0, 40)).1, "much worse");
        let (e, new) = j.put(f(61, 100.0, 600));
        assert!(new && e.id == 2, "elsewhere");
        assert_eq!(j.over(100), vec![]);
        let l = j.over(152);
        assert_eq!((l.len(), l[0].id), (2, 1));
        assert_eq!((l[0].times, l[0].first, l[0].last, l[0].worst.number, l[0].at), (21, 10, 60, 60, [0, 100, 140, 200]));
        assert_eq!(j.over(u64::MAX), vec![]);
    }
}
