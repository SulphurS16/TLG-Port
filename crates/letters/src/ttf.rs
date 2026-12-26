//! Letters of a TrueType or OpenType font: each is read and drawn when it is first asked for, so that a font with every sign of Chinese costs nothing but its file. What one
//! font lacks another one has.

use crate::{Letter, Letters, cover};
use ttf_parser::{GlyphId, OutlineBuilder, Tag};

pub struct Face {
    face: ttf_parser::Face<'static>,
    /// Asked in turn for letters this one lacks.
    others: Vec<Face>,
}

/// Collects an outline as edges, to the right and down, `k` pixels a unit.
struct Edges {
    out: Vec<[f32; 4]>,
    first: (f32, f32),
    at: (f32, f32),
    k: f32,
    shift: f32,
}
impl Edges {
    fn to(&mut self, x: f32, y: f32) {
        if self.at != (x, y) {
            self.out.push([self.at.0, self.at.1, x, y]);
            self.at = (x, y);
        }
    }
    fn place(&self, x: f32, y: f32) -> (f32, f32) {
        (x * self.k + self.shift, -y * self.k)
    }
    /// A curve in as many pieces as keep it within a tenth of a pixel.
    fn curve(&mut self, bend: f32, at: impl Fn(f32) -> (f32, f32)) {
        let n = ((bend * 2.5).sqrt().ceil() as usize).clamp(1, 24);
        for i in 1..=n {
            let p = at(i as f32 / n as f32);
            self.to(p.0, p.1);
        }
    }
}
impl OutlineBuilder for Edges {
    fn move_to(&mut self, x: f32, y: f32) {
        self.close();
        self.at = self.place(x, y);
        self.first = self.at;
    }
    fn line_to(&mut self, x: f32, y: f32) {
        let p = self.place(x, y);
        self.to(p.0, p.1);
    }
    fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        let (a, b, c) = (self.at, self.place(cx, cy), self.place(x, y));
        let q = |t: f32, a: f32, b: f32, c: f32| (1.0 - t) * (1.0 - t) * a + 2.0 * t * (1.0 - t) * b + t * t * c;
        self.curve((a.0 - 2.0 * b.0 + c.0).abs() + (a.1 - 2.0 * b.1 + c.1).abs(), |t| (q(t, a.0, b.0, c.0), q(t, a.1, b.1, c.1)));
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (a, b, c, d) = (self.at, self.place(x1, y1), self.place(x2, y2), self.place(x, y));
        let q = |t: f32, a: f32, b: f32, c: f32, d: f32| {
            let s = 1.0 - t;
            s * s * s * a + 3.0 * s * s * t * b + 3.0 * s * t * t * c + t * t * t * d
        };
        let bend = (a.0 - 2.0 * b.0 + c.0).abs() + (a.1 - 2.0 * b.1 + c.1).abs() + (b.0 - 2.0 * c.0 + d.0).abs() + (b.1 - 2.0 * c.1 + d.1).abs();
        self.curve(bend * 1.5, |t| (q(t, a.0, b.0, c.0, d.0), q(t, a.1, b.1, c.1, d.1)));
    }
    fn close(&mut self) {
        let f = self.first;
        self.to(f.0, f.1);
    }
}

impl Face {
    /// `index`: which one of a collection. `weight`: 400 is regular, 700 bold, for a font that has them all in one.
    pub fn new(file: &'static [u8], index: u32, weight: f32) -> Result<Face, String> {
        let mut face = ttf_parser::Face::parse(file, index).map_err(|e| e.to_string())?;
        face.set_variation(Tag::from_bytes(b"wght"), weight);
        Ok(Face { face, others: Vec::new() })
    }
    pub fn or(mut self, other: Face) -> Face {
        self.others.push(other);
        self
    }
    /// The font that has a letter, and the letter in it.
    fn find(&self, c: char) -> Option<(&ttf_parser::Face<'static>, GlyphId)> {
        self.face.glyph_index(c).map(|g| (&self.face, g)).or_else(|| self.others.iter().find_map(|f| f.find(c)))
    }
    pub fn has(&self, c: char) -> bool {
        self.find(c).is_some()
    }
}

impl Letters for Face {
    fn step(&self, c: char, _next: Option<char>) -> f32 {
        self.find(c).and_then(|(f, g)| Some(f.glyph_hor_advance(g)? as f32 / f.units_per_em() as f32)).unwrap_or(0.5)
    }
    fn letter(&self, c: char, size: f32, shift: f32) -> Option<Letter> {
        let (f, g) = self.find(c)?;
        let mut e = Edges { out: Vec::new(), first: (0.0, 0.0), at: (0.0, 0.0), k: size / f.units_per_em() as f32, shift };
        f.outline_glyph(g, &mut e);
        e.close();
        Some(cover(&e.out, 8))
    }
}
