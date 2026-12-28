//! The triangles, sorted for rays.

use crate::{Uploads, program, two};
use gpu::{Access, Buffer, Build, Commands, Gpu, Pipeline, Query, Tree, TreeBuild, Triangles};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// A mesh as an engine draws it.
#[derive(Clone, Copy, Debug)]
pub struct Mesh {
    /// The place (three floats) of the corner an index of 0 names, the bytes to the next one, how many there can be.
    pub corners: u64,
    pub step: u32,
    pub room: u32,
    /// The first of `count` indices, of 32 bits or 16.
    pub indices: u64,
    pub wide: bool,
    pub count: u32,
    /// Several things in one mesh.
    pub joined: Option<Joined>,
}
/// How a mesh that several things were put together into names its corners: each index an entry of a list, whose lower 22 bits name the corner and whose upper 10 the matrix that one goes by.
#[derive(Clone, Copy, Debug)]
pub struct Joined {
    /// The entry an index of 0 names, and how many there can be.
    pub list: u64,
    pub entries: u32,
    /// 4 x 4 for row vectors, and how many there are.
    pub matrices: u64,
    pub most: u32,
}
impl Mesh {
    fn triangles(&self, rows: u64) -> Triangles {
        Triangles { vertices: self.corners, stride: self.step, most: self.room.max(1) - 1, indices: self.indices, wide: self.wide, triangles: self.count / 3, opaque: true, rows }
    }
    pub fn good(&self) -> bool {
        self.count >= 3 && self.corners != 0 && self.indices != 0 && self.step >= 12 && self.room > 0
    }
}

/// A mesh that stays as it is within itself: sorted once, for as long as somebody has this.
#[derive(Default)]
pub struct Model {
    tree: Mutex<Option<Tree>>,
    /// The scene's life it was sorted in, 0: not yet.
    life: AtomicU64,
    /// The build that last looked at it.
    turn: AtomicU64,
}
impl Model {
    /// Whether rays know it. (`life`: what the caller counts up when recordings were lost: whatever was sorted before is to be sorted again.)
    #[inline]
    pub fn there(&self, life: u64) -> bool {
        self.life.load(Relaxed) == life
    }
}

/// A mesh somewhere in the world.
#[derive(Clone)]
pub struct Caster {
    pub mesh: Mesh,
    /// None: it moves within itself, and is sorted for each picture.
    pub model: Option<Arc<Model>>,
    /// The address of the matrix that puts it into the world, 4 x 4 for row vectors.
    pub place: u64,
}

/// What a picture's rays are asked of.
#[derive(Clone, Copy, Debug, Default)]
pub struct Built {
    pub tree: u64,
    pub places: u32,
    /// Triangles that move within themselves, sorted for this picture.
    pub moving: u32,
    /// Triangles sorted in this picture to be kept, and meshes that are still to come.
    pub new: u32,
    pub missing: u32,
}

pub struct Scene {
    gpu: &'static Gpu,
    place: Pipeline,
    rows: Pipeline,
    pose: Pipeline,
    uploads: Uploads,
    turn: u64,
    /// So many triangles and meshes are sorted in a picture to be kept, at least one mesh.
    pub budget: (u32, usize),
    /// Those just sorted: which tree each has (its address), and the question how small that can become.
    asked: Vec<(Arc<Model>, u64, u32)>,
    /// Those the last recording sorted, or moved into less memory.
    fresh: Vec<Arc<Model>>,
    // Memory each picture works in:
    scratch: Option<Buffer>,
    corners: Option<Buffer>,
    turned: Option<Buffer>,
    places: Option<Buffer>,
    top: Option<(Tree, u32)>,
    moving: Option<Tree>,
    /// Bytes of the trees made so far, as they became.
    pub bytes: u64,
}

impl Drop for Scene {
    fn drop(&mut self) {
        self.asked.drain(..).for_each(|a| self.gpu.forget(Query::Size, a.2));
    }
}

/// Memory that is as large as it has to be: its address.
fn grown(gpu: &'static Gpu, b: &mut Option<Buffer>, bytes: u64) -> Result<u64, String> {
    if b.as_ref().is_none_or(|b| b.size < bytes) {
        *b = Some(gpu.buffer((bytes + bytes / 2).max(1 << 20), false)?);
    }
    Ok(b.as_ref().map_or(0, |b| b.address))
}

impl Scene {
    pub fn new(gpu: &'static Gpu) -> Result<Scene, String> {
        if !gpu.caps.rays {
            return Err("the graphics card or its driver has no ray tracing".into());
        }
        Ok(Scene {
            gpu,
            place: program(gpu, include_bytes!("../shaders/place.comp.spv"))?,
            rows: program(gpu, include_bytes!("../shaders/rows.comp.spv"))?,
            pose: program(gpu, include_bytes!("../shaders/pose.comp.spv"))?,
            uploads: Uploads::new(gpu),
            turn: 0,
            budget: (500_000, 128),
            asked: Vec::new(),
            fresh: Vec::new(),
            scratch: None,
            corners: None,
            turned: None,
            places: None,
            top: None,
            moving: None,
            bytes: 0,
        })
    }

    /// The last recording is made once more, or wasn't handed over: what it sorted isn't there, nor what it moved.
    pub fn undo(&mut self) {
        self.fresh.drain(..).for_each(|m| m.life.store(0, Relaxed));
    }

    /// Records what makes a picture's triangles ready for rays. None: there are none.
    pub fn build(&mut self, c: &mut Commands, l: &[Caster], life: u64) -> Result<Option<Built>, String> {
        let gpu = self.gpu;
        self.turn += 1;
        self.uploads.turn();
        self.fresh.clear();
        // (The picture before worked in the same memory, and what is sorted now was brought by copies and programs.)
        c.everything();
        // Trees whose size is known by now move into as little as they need. (Each by its own size: a mesh may have been sorted again since it was asked for, and the card writes past the end of too little memory,
        // which nothing guards here.)
        let mut moved = 0;
        let mut asked = std::mem::take(&mut self.asked);
        let fresh = &mut self.fresh;
        asked.retain(|(m, of, q)| {
            if moved >= 48 {
                return true;
            }
            let Some(size) = gpu.answer(Query::Size, *q) else { return true };
            let mut t = m.tree.lock().unwrap_or_else(|e| e.into_inner());
            if let (Some(from), true) = (t.as_ref().filter(|t| size > 0 && size < t.size && t.address == *of), m.there(life)) {
                if let Ok(to) = gpu.tree(size, false) {
                    c.compact(from, &to);
                    self.bytes -= from.size - size;
                    // (The old one rests until no recording names it.)
                    *t = Some(to);
                    fresh.push(m.clone());
                    moved += 1;
                }
            }
            false
        });
        self.asked = asked;
        let mut built = Built::default();
        let mut entries: Vec<[u64; 2]> = Vec::with_capacity(l.len() + 1);
        let mut new: Vec<(Arc<Model>, Triangles, u64)> = Vec::new();
        let mut jobs: Vec<(Mesh, u64)> = Vec::new();
        let mut moving: Vec<&Caster> = Vec::new();
        let (mut left, mut posed) = (self.budget.0, 0u64);
        for x in l {
            let Some(m) = &x.model else {
                moving.push(x);
                continue;
            };
            let mut t = m.tree.lock().unwrap_or_else(|e| e.into_inner());
            if !m.there(life) {
                let n = x.mesh.count / 3;
                if m.turn.swap(self.turn, Relaxed) == self.turn || !new.is_empty() && (n > left || new.len() >= self.budget.1) {
                    built.missing += 1;
                    continue;
                }
                left = left.saturating_sub(n);
                let from = match x.mesh.joined {
                    None => x.mesh.triangles(0),
                    Some(_) => {
                        // (Its corners are worked out one for each index, and only looked at by this build.)
                        jobs.push((x.mesh, posed));
                        let t = Triangles { vertices: posed, stride: 12, most: x.mesh.count - 1, indices: 0, wide: false, triangles: n, opaque: true, rows: 0 };
                        posed += (x.mesh.count as u64 * 12).next_multiple_of(16);
                        t
                    }
                };
                let s = gpu.size_of(&[from], Build::Keep);
                let tree = gpu.tree(s.tree, false)?;
                self.bytes += tree.size;
                *t = Some(tree);
                m.life.store(life, Relaxed);
                self.fresh.push(m.clone());
                built.new += n;
                new.push((m.clone(), from, s.scratch));
            }
            if let Some(t) = &*t {
                entries.push([t.address, x.place]);
            }
        }
        // What moves within itself: one tree for all of it.
        let mut anew: Vec<Triangles> = Vec::new();
        let mut anew_scratch = 0;
        if !moving.is_empty() {
            let rows = grown(gpu, &mut self.turned, moving.len() as u64 * 48)?;
            let from: Vec<[u64; 2]> = moving.iter().map(|x| [x.place, 0]).collect();
            let from = two(self.uploads.longs(&from)?);
            let to = two(rows);
            c.compute(&self.rows, &[from[0], from[1], to[0], to[1], moving.len() as u32], (moving.len() as u32).div_ceil(64), 1, 1);
            anew = moving.iter().enumerate().map(|(i, x)| x.mesh.triangles(rows + i as u64 * 48)).collect();
            built.moving = anew.iter().map(|t| t.triangles).sum();
            let s = gpu.size_of(&anew, Build::Quick);
            if self.moving.as_ref().is_none_or(|t| t.size < s.tree) {
                self.moving = Some(gpu.tree(s.tree + s.tree / 2, false)?);
            }
            anew_scratch = s.scratch;
            entries.push([self.moving.as_ref().map_or(0, |t| t.address), 0]);
        }
        let count = entries.len() as u32;
        if count == 0 {
            return Ok(None);
        }
        if self.top.as_ref().is_none_or(|t| t.1 < count) {
            let most = (count + count / 4).next_power_of_two().max(1024);
            self.top = Some((gpu.tree(gpu.size_of_top(most).tree, true)?, most));
        }
        let Some((top, most)) = &self.top else { return Ok(None) };
        let align = gpu.caps.scratch_align.max(1);
        let need = new.iter().map(|w| w.2.next_multiple_of(align)).sum::<u64>() + anew_scratch.next_multiple_of(align);
        let scratch = grown(gpu, &mut self.scratch, need.max(gpu.size_of_top(*most).scratch) + align)?.next_multiple_of(align);
        let places = grown(gpu, &mut self.places, count as u64 * 64)?;
        if !jobs.is_empty() {
            let corners = grown(gpu, &mut self.corners, posed)?;
            c.pipeline(&self.pose);
            for (m, at) in &jobs {
                let Some(j) = m.joined else { continue };
                let (a, b, d, e, f) = (two(m.indices), two(j.list), two(m.corners), two(j.matrices), two(corners + at));
                c.words(true, 0, &[a[0], a[1], b[0], b[1], d[0], d[1], e[0], e[1], f[0], f[1], m.count, m.wide as u32, m.step, m.room.max(1) - 1, j.entries.max(1) - 1, j.most.max(1) - 1]);
                c.dispatch(m.count.div_ceil(64), 1, 1);
            }
            // (Now that it is known where they are.)
            new.iter_mut().filter(|w| w.1.indices == 0).for_each(|w| w.1.vertices += corners);
        }
        let from = two(self.uploads.longs(&entries)?);
        let to = two(places);
        c.compute(&self.place, &[from[0], from[1], to[0], to[1], count], count.div_ceil(64), 1, 1);
        c.buffers(Access::Storage, Access::Build);
        c.buffers(Access::Build, Access::Build);
        c.barriers();
        let mut at = scratch;
        {
            let kept: Vec<_> = new.iter().map(|w| (w.0.tree.lock().unwrap_or_else(|e| e.into_inner()), [w.1], w.2)).collect();
            let mut builds: Vec<TreeBuild> = Vec::with_capacity(kept.len() + 1);
            for (t, from, s) in &kept {
                let Some(to) = t.as_ref() else { continue };
                builds.push(TreeBuild { to, from, how: Build::Keep, scratch: at });
                at += s.next_multiple_of(align);
            }
            if let (false, Some(to)) = (anew.is_empty(), &self.moving) {
                builds.push(TreeBuild { to, from: &anew, how: Build::Quick, scratch: at });
            }
            if !builds.is_empty() {
                c.build(&builds);
                c.buffers(Access::Build, Access::Build);
                c.barriers();
            }
            for ((m, ..), (t, ..)) in new.iter().zip(&kept) {
                if let (Some(q), Some(t)) = (gpu.query(Query::Size), t.as_ref()) {
                    c.ask_size(t, q);
                    self.asked.push((m.clone(), t.address, q));
                }
            }
        }
        c.build_top(top, places, count, scratch);
        c.buffers(Access::Build, Access::Trace);
        c.barriers();
        (built.tree, built.places) = (top.address, count);
        Ok(Some(built))
    }
}
