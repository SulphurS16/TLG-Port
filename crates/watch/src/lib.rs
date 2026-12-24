//! Watches a game's pictures as they are shown. Each is put on the card between the one before it and the one after it, and once more between those four before
//! and after: how every part of it moved is looked for (`moved.comp`), and what of it neither of the others shows, or both show and it lacks, is counted
//! (`judge.comp`) in a grid of cells of 32 points. The processor reads the grids and says what flashes, flickers, disappears, pops, tears or stands still
//! ([`judge`]). The last pictures stay on the card a while, so that those a fault is seen in can be kept; of all others nothing is left.
//!
//! Nothing here knows the game: it takes finished pictures, in an ordinary display's terms, HDR10's or linear light.
//!
//! From another port (`crates/watch` there, 2026-12-24), by way of another port, whose `gpu` is nearest to this one's; what moves by itself (`moving.comp`)
//! from another port. The shaders' SPIR-V lies beside their source (`tools/shaders.sh`).

pub mod judge;

use gpu::{Access, Buffer, Commands, Format, Gpu, IDENTITY, Image, ImageDesc, ImageKind, Pipeline, Region, View, ViewDesc, ViewKind, usage};

/// A cell of the grid, in points of the picture (`look.glsl`).
pub const CELL: u32 = 32;
/// Numbers the card says of each cell (`judge.comp`).
pub const EACH: usize = 28;
/// How many pictures lie between a picture and the two it is compared with.
pub const SPANS: [u64; 2] = [1, 4];
/// Pictures that stay on the card: the widest span's three, and as many as may pass until a fault in them is known (hundreds are shown in a second); more
/// where they are small.
const STAY: usize = 18;
const ROOM: u64 = 300 << 20;
/// As far off is no difference, and as far off is a plain one (of 1).
const NEAR: f32 = 5.0 / 255.0;
const FAR: f32 = 32.0 / 255.0;

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// An image of the watch's own with its place in the table.
struct Own {
    image: Image,
    view: View,
}

impl Own {
    fn new(gpu: &'static Gpu, size: (u32, u32), format: Format, written: bool) -> Result<Own, String> {
        let u = usage::SAMPLED | if written { usage::STORAGE } else { 0 };
        let d = ImageDesc { kind: ImageKind::D2, format, width: size.0, height: size.1, depth: 1, layers: 1, mips: 1, samples: 1, usage: u, cube: false };
        let image = gpu.image(&d)?;
        let view = gpu.view(&image, &ViewDesc { kind: ViewKind::D2, format, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: IDENTITY, usage: u })?;
        Ok(Own { image, view })
    }
}

/// A picture that stays on the card.
struct Kept {
    number: u64,
    /// Made between two others.
    made: bool,
    /// How much of each cell moves by itself.
    own: Buffer,
    /// As it was shown; its brightness four and sixteen times smaller.
    whole: Own,
    small: [Own; 2],
    /// Where its parts were so many pictures before (`SPANS`).
    ways: [Buffer; SPANS.len()],
}

/// The card's word on one picture, there once the work it was recorded with is done.
pub struct Look {
    /// The picture, and how many lie between it and those it was compared with.
    pub number: u64,
    pub span: u64,
    pub grid: (u32, u32),
    cells: Buffer,
}

impl Look {
    /// Its cells, row by row. (Only when the work is done.)
    pub fn cells(&self) -> Vec<judge::Cell> {
        let n = self.grid.0 as usize * self.grid.1 as usize;
        // SAFETY: mapped, as large, written by the card before.
        let l = unsafe { std::slice::from_raw_parts(self.cells.ptr() as *const [u32; EACH], n) };
        l.iter().map(judge::Cell::from).collect()
    }
}

/// A picture on its way back from the card, for a file: rows of four bytes a point (eight for a window of linear light).
pub struct Copy {
    pub number: u64,
    pub size: (u32, u32),
    pub format: Format,
    pub buffer: Buffer,
}

pub struct Watch {
    gpu: &'static Gpu,
    programs: [Pipeline; 4],
    size: (u32, u32),
    format: Format,
    linear: bool,
    kept: Vec<Kept>,
    /// The steps' ways before the last, and the cells as the card counts them.
    steps: [Buffer; 2],
    cells: Buffer,
    next: usize,
    spare: Vec<Buffer>,
}

impl Watch {
    /// For pictures of this size and format; `linear`: in linear light, 80 nits the unit.
    pub fn new(gpu: &'static Gpu, size: (u32, u32), format: Format, linear: bool) -> Result<Watch, String> {
        if size.0 < 4 * CELL || size.1 < 4 * CELL {
            return Err(format!("pictures of {}x{} are too small to watch", size.0, size.1));
        }
        let program = |b: &[u8]| gpu.module(&words(b)).and_then(|m| gpu.compute(&m, 0));
        let programs = [program(include_bytes!("../shaders/smaller.comp.spv"))?, program(include_bytes!("../shaders/moved.comp.spv"))?, program(include_bytes!("../shaders/judge.comp.spv"))?, program(include_bytes!("../shaders/moving.comp.spv"))?];
        let grid = (size.0.div_ceil(CELL), size.1.div_ceil(CELL));
        let (ways, cells) = (8 * grid.0 as u64 * grid.1 as u64, 4 * EACH as u64 * grid.0 as u64 * grid.1 as u64);
        let mut kept = Vec::new();
        let stay = STAY.max((ROOM / (size.0 as u64 * size.1 as u64 * format.bytes().max(4) as u64)) as usize).min(64);
        for _ in 0..stay {
            let small = |by: u32| Own::new(gpu, (size.0.div_ceil(by), size.1.div_ceil(by)), Format(54), true);
            kept.push(Kept { number: 0, made: false, own: gpu.buffer(4 * grid.0 as u64 * grid.1 as u64, true)?, whole: Own::new(gpu, size, format, false)?, small: [small(4)?, small(16)?], ways: [gpu.buffer(ways, true)?, gpu.buffer(ways, true)?] });
        }
        Ok(Watch { gpu, programs, size, format, linear, kept, steps: [gpu.buffer(ways, true)?, gpu.buffer(ways, true)?], cells: gpu.buffer(cells, true)?, next: 0, spare: Vec::new() })
    }

    /// Whether it was made for such pictures.
    pub fn fits(&self, size: (u32, u32), format: Format, linear: bool) -> bool {
        (self.size, self.format, self.linear) == (size, format, linear)
    }

    pub fn size(&self) -> (u32, u32) {
        self.size
    }

    pub fn grid(&self) -> (u32, u32) {
        (self.size.0.div_ceil(CELL), self.size.1.div_ceil(CELL))
    }

    /// Bytes of the card's memory it holds.
    pub fn bytes(&self) -> u64 {
        let ways: u64 = self.steps.iter().map(|b| b.size).sum::<u64>() + self.cells.size;
        self.kept.iter().map(|k| k.whole.image.bytes() + k.small.iter().map(|s| s.image.bytes()).sum::<u64>() + k.ways.iter().map(|b| b.size).sum::<u64>() + k.own.size).sum::<u64>() + ways
    }

    fn of(&self, number: u64) -> Option<usize> {
        self.kept.iter().position(|k| number > 0 && k.number == number)
    }

    /// Takes the picture `image` (readable for copies now) as number `number`, one more than the last (from 1 on), `made` between two others or not, and records what
    /// there is to say of the pictures before it that it completes. `motion`: the game's own picture of how far each point went since the frame before, as a share of the
    /// picture: its place in the table, readable now.
    pub fn take(&mut self, c: &mut Commands, image: &Image, number: u64, made: bool, motion: Option<u32>) -> Result<Vec<Look>, String> {
        let i = self.next;
        self.next = (i + 1) % self.kept.len();
        c.label("the watch");
        let (size, grid) = (self.size, self.grid());
        let all = Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [size.0, size.1, 1] };
        let k = &mut self.kept[i];
        (k.number, k.made) = (number, made);
        c.image(&k.whole.image, Access::Nothing, Access::CopyTo);
        c.barriers();
        c.copy_image(image, &all, &k.whole.image, &all);
        c.image(&k.whole.image, Access::CopyTo, Access::Read);
        let mut from = k.whole.view.sampled;
        for (step, s) in k.small.iter().enumerate() {
            c.image(&s.image, Access::Nothing, Access::Storage);
            c.barriers();
            let (w, h) = (s.image.desc.width, s.image.desc.height);
            c.compute(&self.programs[0], &[w, h, from, s.view.storage, (step == 0) as u32, self.linear as u32], w.div_ceil(8), h.div_ceil(8), 1);
            c.image(&s.image, Access::Storage, Access::Read);
            from = s.view.sampled;
        }
        match motion {
            Some(m) => c.compute(&self.programs[3], &[size.0, size.1, grid.0, grid.1, k.own.index, m], grid.0.div_ceil(8), grid.1.div_ceil(8), 1),
            None => {
                c.fill_buffer(&k.own, 0, k.own.size, 0);
                c.buffers(Access::CopyTo, Access::Storage);
            }
        }
        let coarse = (grid.0.div_ceil(2), grid.1.div_ceil(2));
        let mut looks = Vec::new();
        for (at, span) in SPANS.into_iter().enumerate() {
            let Some(m) = number.checked_sub(span).and_then(|n| self.of(n)) else { continue };
            let (now, then) = (&self.kept[i], &self.kept[m]);
            // (Sixteen times smaller, four times, as it is: each step looks around what the one before found. Then by the pattern alone.)
            let steps = [
                (&self.steps[1], &self.steps[0], coarse, coarse, 0),
                (&self.steps[0], &self.steps[1], grid, coarse, 1),
                (&self.steps[1], &self.steps[0], grid, grid, 2),
                (&self.steps[0], &now.ways[at], grid, grid, 3),
            ];
            for (before, to, n, old, what) in steps {
                c.buffers(Access::Storage, Access::Storage);
                c.barriers();
                let place = |k: &Kept| if what >= 2 { k.whole.view.sampled } else { k.small[1 - what as usize].view.sampled };
                c.compute(&self.programs[1], &[before.index, to.index, n.0, n.1, old.0, old.1, place(now), place(then), what, self.linear as u32], n.0, n.1, 1);
            }
            let Some(f) = number.checked_sub(2 * span).and_then(|n| self.of(n)) else { continue };
            let bytes = 4 * EACH as u64 * grid.0 as u64 * grid.1 as u64;
            let back = match self.spare.pop() {
                Some(b) => b,
                None => self.gpu.readback_buffer(bytes)?,
            };
            c.buffers(Access::Storage, Access::CopyTo);
            c.barriers();
            c.fill_buffer(&self.cells, 0, bytes, 0);
            c.buffers(Access::CopyTo, Access::Storage);
            c.barriers();
            let mut w = vec![size.0, size.1, grid.0, grid.1, now.ways[at].index, then.ways[at].index, self.cells.index];
            w.extend([self.kept[f].whole.view.sampled, then.whole.view.sampled, now.whole.view.sampled, self.linear as u32 | (then.made as u32) << 1, NEAR.to_bits(), FAR.to_bits(), then.own.index]);
            c.compute(&self.programs[2], &w, size.0.div_ceil(8), size.1.div_ceil(8), 1);
            c.buffers(Access::Storage, Access::CopyFrom);
            c.barriers();
            c.copy_buffer(&self.cells, 0, &back, 0, bytes);
            c.buffers(Access::CopyTo, Access::Storage);
            looks.push(Look { number: number - span, span, grid, cells: back });
        }
        c.barriers();
        c.label_end();
        Ok(looks)
    }

    /// The buffer of a look that was read, for another.
    pub fn read(&mut self, l: Look) {
        if self.spare.len() < 32 && l.grid == self.grid() {
            self.spare.push(l.cells);
        }
    }

    /// Whether the picture is still on the card.
    pub fn has(&self, number: u64) -> bool {
        self.of(number).is_some()
    }

    /// Records the copy of a picture that is still there, for a file.
    pub fn keep(&self, c: &mut Commands, number: u64) -> Result<Option<Copy>, String> {
        let Some(i) = self.of(number) else { return Ok(None) };
        let wide = if self.format == Format::RGBA16F { 8 } else { 4 };
        let buffer = self.gpu.readback_buffer(self.size.0 as u64 * self.size.1 as u64 * wide)?;
        let image = &self.kept[i].whole.image;
        c.image(image, Access::Read, Access::CopyFrom);
        c.barriers();
        c.copy_from_image(image, &Region { mip: 0, layer: 0, layers: 1, offset: [0; 3], size: [self.size.0, self.size.1, 1] }, &buffer, 0, false);
        c.image(image, Access::CopyFrom, Access::Read);
        c.barriers();
        Ok(Some(Copy { number, size: self.size, format: self.format, buffer }))
    }
}
