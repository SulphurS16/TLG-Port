//! The rays, and what becomes of them.

use crate::{Built, Uploads, module, program, two};
use gpu::{Access, Blend, Buffer, Commands, Format, Gpu, IDENTITY, Image, ImageDesc, ImageKind, Load, Module, Pass, Pipeline, PipelineDesc, Query, Rect, Topology, View, ViewDesc, ViewKind, Viewport, usage};
use std::collections::VecDeque;

/// How a picture is seen, by the addresses of what the engine's programs are told (matrices are 4 x 4, for row vectors).
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    /// From the world to the view, from there to the picture, and where the eye is.
    pub to_view: u64,
    pub to_picture: u64,
    pub at: u64,
    /// From the world to the light's map (its depth grows away from the light); 0: there is none.
    pub to_light: u64,
    /// Four distances: how far from the eye each of the light's maps reaches, and how many there are.
    pub reaches: u64,
    pub maps: u64,
    /// By how much the picture is shifted in pixels, besides what its matrices have of it.
    pub shift: (f32, f32),
}

/// What is wanted of a picture.
#[derive(Clone, Copy, Debug)]
pub struct Want {
    pub size: (u32, u32),
    pub seen: Seen,
    /// Places in the table, to be read by programs now: the depth, and the picture's normals in the world (0 to 1 for -1 to 1).
    pub depth: u32,
    pub normals: u32,
    /// The depth where nothing is.
    pub none: f32,
    /// At every pixel (1), or at every second one across and down (2).
    pub every: u32,
    /// Occlusion: the rays of a point, and how far they go.
    pub rays: u32,
    pub reach: f32,
    /// Shadows: the sine of half the light's width, and how far off things cast them.
    pub width: f32,
    pub far: f32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Shadows,
    /// (Asks for the picture's normals.)
    Occlusion,
}

/// Milliseconds of the device, of pictures some time ago: the triangles made ready, the rays and filters of the shadows, those of the occlusion.
#[derive(Clone, Copy, Debug, Default)]
pub struct Times {
    pub trees: f32,
    pub shadows: [f32; 2],
    pub occlusion: [f32; 2],
}

struct Picture {
    _image: Image,
    view: View,
}
impl Picture {
    fn at(&self) -> u32 {
        self.view.storage
    }
}

/// Values at every pixel or every second one, put together over pictures.
struct Channel {
    every: u32,
    now: Picture,
    past: [Picture; 2],
    far: [Picture; 2],
    work: Picture,
    done: Picture,
    /// Whether `past` holds the last picture's.
    holds: bool,
    /// The numbers of the picture it was last worked out for, and which picture that was.
    told: u64,
    of: u64,
}

pub struct Light {
    gpu: &'static Gpu,
    camera: Pipeline,
    ao: Pipeline,
    /// For development: whether the triangles lie where the picture shows them, in place of the occlusion.
    check: Option<Pipeline>,
    pub checks: bool,
    shadow: Pipeline,
    gather: Pipeline,
    blur: Pipeline,
    mix: Pipeline,
    full: Module,
    put: Module,
    puts: Vec<((Format, u8), Pipeline)>,
    uploads: Uploads,
    /// How this picture is seen, and what is kept of that for the next one's.
    eye: Buffer,
    last: Buffer,
    new: bool,
    occlusion: Option<Channel>,
    shadows: Option<Channel>,
    size: (u32, u32),
    number: u64,
    /// Pairs of the device's times under way, and what lies between them (`Times`, in order).
    asked: VecDeque<(usize, u32, u32)>,
    pub times: Times,
}

impl Drop for Light {
    fn drop(&mut self) {
        self.asked.iter().for_each(|q| [q.1, q.2].iter().for_each(|q| self.gpu.forget(Query::Time, *q)));
    }
}

/// Bytes of `Camera` and `Last` (`shaders/common.glsl`, `shaders/camera.comp`).
const CAMERA: u64 = 176;

impl Light {
    pub fn new(gpu: &'static Gpu) -> Result<Light, String> {
        Ok(Light {
            gpu,
            camera: program(gpu, include_bytes!("../shaders/camera.comp.spv"))?,
            ao: program(gpu, include_bytes!("../shaders/ao.comp.spv"))?,
            check: None,
            checks: false,
            shadow: program(gpu, include_bytes!("../shaders/shadow.comp.spv"))?,
            gather: program(gpu, include_bytes!("../shaders/gather.comp.spv"))?,
            blur: program(gpu, include_bytes!("../shaders/blur.comp.spv"))?,
            mix: program(gpu, include_bytes!("../shaders/mix.comp.spv"))?,
            full: module(gpu, include_bytes!("../shaders/full.vert.spv"))?,
            put: module(gpu, include_bytes!("../shaders/put.frag.spv"))?,
            puts: Vec::new(),
            uploads: Uploads::new(gpu),
            eye: gpu.buffer(CAMERA, false)?,
            last: gpu.buffer(CAMERA, false)?,
            new: true,
            occlusion: None,
            shadows: None,
            size: (0, 0),
            number: 0,
            asked: Default::default(),
            times: Times::default(),
        })
    }

    fn picture(&self, c: &mut Commands, format: u8, every: u32) -> Result<Picture, String> {
        let (w, h) = (self.size.0.div_ceil(every), self.size.1.div_ceil(every));
        let image = self.gpu.image(&ImageDesc { kind: ImageKind::D2, format: Format(format), width: w, height: h, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::STORAGE, cube: false })?;
        let view = self.gpu.view(&image, &ViewDesc { kind: ViewKind::D2, format: Format(format), mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: IDENTITY, usage: usage::STORAGE })?;
        c.image(&image, Access::Nothing, Access::Storage);
        Ok(Picture { _image: image, view })
    }
    fn channel(&self, c: &mut Commands, every: u32) -> Result<Channel, String> {
        // (Two halves, one whole.)
        const RG16: u8 = 34;
        const R32: u8 = 41;
        let mut p = |f| self.picture(c, f, every);
        Ok(Channel { every, now: p(RG16)?, past: [p(RG16)?, p(RG16)?], far: [p(R32)?, p(R32)?], work: p(RG16)?, done: p(RG16)?, holds: false, told: 0, of: 0 })
    }

    /// A new picture: reads the times that have come, and has the device work out how it is seen. Whatever comes before in the recording is over and seen.
    pub fn begin(&mut self, c: &mut Commands, size: (u32, u32), s: &Seen) {
        self.uploads.turn();
        self.number += 1;
        while let Some((what, a, b)) = self.asked.front().copied() {
            let Some(end) = self.gpu.answer(Query::Time, b) else { break };
            self.asked.pop_front();
            let start = self.gpu.answer(Query::Time, a).unwrap_or(end);
            let ms = (end.saturating_sub(start) as f64 * self.gpu.caps.timestamps_ns / 1e6) as f32;
            let t = &mut self.times;
            let x = match what {
                0 => &mut t.trees,
                1 | 2 => &mut t.shadows[what - 1],
                _ => &mut t.occlusion[(what - 3) & 1],
            };
            *x = if *x == 0.0 { ms } else { *x + (ms - *x) * 0.05 };
        }
        if self.new {
            c.fill_buffer(&self.last, 0, CAMERA, 0);
            c.buffers(Access::CopyTo, Access::Storage);
            c.barriers();
            self.new = false;
        }
        let mut w: Vec<u32> = [s.to_view, s.to_picture, s.at, s.to_light, s.reaches, s.maps, self.last.address, self.eye.address].iter().flat_map(|a| two(*a)).collect();
        w.extend([size.0, size.1, s.shift.0.to_bits(), s.shift.1.to_bits()]);
        c.compute(&self.camera, &w, 1, 1, 1);
        c.buffers(Access::Storage, Access::Storage);
        c.barriers();
    }
    /// What `f` records takes the device so long (`Times`, by its place there).
    pub fn timed<T>(&mut self, c: &mut Commands, what: usize, f: impl FnOnce(&mut Light, &mut Commands) -> T) -> T {
        let (Some(a), Some(b)) = (self.gpu.query(Query::Time), self.gpu.query(Query::Time)) else { return f(self, c) };
        c.note_time(a);
        let r = f(self, c);
        c.note_time(b);
        self.asked.push_back((what, a, b));
        r
    }

    /// Sends the rays and works out one kind for the picture begun last. The result waits for `put` or `mix`.
    pub fn trace(&mut self, c: &mut Commands, scene: &Built, kind: Kind, w: &Want) -> Result<(), String> {
        if self.size != w.size {
            self.size = w.size;
            (self.occlusion, self.shadows) = (None, None);
        }
        let mut h = match if kind == Kind::Shadows { self.shadows.take() } else { self.occlusion.take() }.filter(|h| h.every == w.every) {
            Some(h) => h,
            None => self.channel(c, w.every)?,
        };
        // (What it holds is the last picture's, or nobody knows where that was seen from.)
        h.holds &= h.of + 1 == self.number;
        h.of = self.number;
        let b = f32::to_bits;
        let (camera, tree) = (two(self.eye.address), two(scene.tree));
        h.told = self.uploads.words(&[
            camera[0], camera[1], tree[0], tree[1], w.size.0, w.size.1, w.depth, w.normals, b(w.none), self.number as u32 & 0xFFFF, w.rays, b(w.reach), b(w.width), b(w.far), 0, 0,
        ])?;
        let told = two(h.told);
        let (x, y) = (w.size.0.div_ceil(h.every).div_ceil(8), w.size.1.div_ceil(h.every).div_ceil(8));
        // (The picture before worked in the same images.)
        c.buffers(Access::Storage, Access::Storage);
        c.barriers();
        let first = if kind == Kind::Shadows { 1 } else { 3 };
        if self.checks && self.check.is_none() {
            self.check = Some(program(self.gpu, include_bytes!("../shaders/check.comp.spv"))?);
        }
        self.timed(c, first, |l, c| {
            if kind == Kind::Shadows {
                c.compute(&l.shadow, &[told[0], told[1], h.now.at()], x, y, 1);
            } else {
                c.compute(l.check.as_ref().filter(|_| l.checks).unwrap_or(&l.ao), &[told[0], told[1], h.now.at(), h.every], x, y, 1);
            }
            c.buffers(Access::Storage, Access::Storage);
            c.barriers();
        });
        self.timed(c, first + 1, |l, c| {
            let (shadows, most) = if kind == Kind::Shadows { (1, 12) } else { (0, 32) };
            c.compute(&l.gather, &[told[0], told[1], h.now.at(), h.past[0].at(), h.past[1].at(), h.far[0].at(), h.far[1].at(), h.every, most, !h.holds as u32], x, y, 1);
            for (across, down) in [(1u32, 0u32), (0, 1)] {
                c.buffers(Access::Storage, Access::Storage);
                c.barriers();
                let (from, beside, to) = if across == 1 { (&h.past[1], &h.now, &h.work) } else { (&h.work, &h.work, &h.done) };
                c.compute(&l.blur, &[told[0], told[1], from.at(), h.past[1].at(), beside.at(), to.at(), h.far[1].at(), h.every, across, down, shadows], x, y, 1);
            }
            c.buffers(Access::Storage, Access::Storage);
            c.barriers();
        });
        h.past.swap(0, 1);
        h.far.swap(0, 1);
        h.holds = true;
        if kind == Kind::Shadows { self.shadows = Some(h) } else { self.occlusion = Some(h) }
        Ok(())
    }

    /// The shadows into channels of a target that can be drawn to now and is as large as the picture, where they are darker than what is there.
    pub fn put(&mut self, c: &mut Commands, to: &View, size: (u32, u32), channels: u8) -> Result<(), String> {
        let key = (to.desc.format, channels);
        if !self.puts.iter().any(|p| p.0 == key) {
            let mut d = PipelineDesc { vertex: Some(&self.full), pixel: Some(&self.put), samples: 1, ..Default::default() };
            d.colors[0] = to.desc.format;
            // (One times each, the lesser of the two.)
            d.blend[0] = Blend { enable: true, color: [2, 2, 4], alpha: [2, 2, 4], mask: channels };
            self.puts.push((key, self.gpu.graphics(&d)?));
        }
        let (Some(h), Some(p)) = (&self.shadows, self.puts.iter().find(|p| p.0 == key)) else { return Ok(()) };
        // (Programs of pixels read what those before wrote.)
        c.buffers(Access::Storage, Access::Read);
        c.barriers();
        let mut pass = Pass { colors: [None; 8], depth: None, width: size.0, height: size.1, layers: 1, resumes: false, suspends: false };
        pass.colors[0] = Some((to, Load::Keep));
        c.begin(&pass);
        c.pipeline(&p.1);
        c.plain_state();
        c.topology(Topology::Triangles);
        c.viewports(&[Viewport { x: 0.0, y: 0.0, width: size.0 as f32, height: size.1 as f32, min: 0.0, max: 1.0 }], &[Rect { x: 0, y: 0, width: size.0, height: size.1 }]);
        let f = two(h.told);
        c.words(false, gpu::VERTEX_WORDS, &[f[0], f[1], h.done.at(), h.far[0].at()]);
        c.draw(3, 1, 0, 0);
        c.end();
        Ok(())
    }

    /// The occlusion into an image of the caller's (its place in the table, for programs that write; its size), together with the engine's own (its place, to be read): that stays where the picture shows
    /// something the triangles don't have. `power`: to this one it is as strong as the engine's.
    pub fn mix(&mut self, c: &mut Commands, to: u32, size: (u32, u32), engines: u32, power: f32) {
        let Some(h) = &self.occlusion else { return };
        let f = two(h.told);
        let from = if self.checks { &h.now } else { &h.done };
        c.compute(&self.mix, &[f[0], f[1], from.at(), h.now.at(), h.far[0].at(), h.every, size.0, size.1, to, engines, self.checks as u32, power.to_bits()], size.0.div_ceil(8), size.1.div_ceil(8), 1);
    }
}
