//! A picture to draw panels, lines, small pictures and texts on: red, green, blue and alpha a pixel, to lie over something else.

use crate::{Letter, Letters};
use std::collections::HashMap;

pub type Colour = [f32; 4];

pub struct Paper {
    pub width: u32,
    pub height: u32,
    /// Row by row, the colour not yet weighed by its alpha.
    pub pixels: Vec<u8>,
    /// Letters drawn before, by font, letter, size and place within a pixel (in quarters).
    letters: HashMap<(usize, char, u32, u8), Letter>,
}

/// Where a text stands about its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Middle,
    Right,
}

impl Paper {
    pub fn new(width: u32, height: u32) -> Paper {
        Paper { width, height, pixels: vec![0; width as usize * height as usize * 4], letters: HashMap::new() }
    }

    /// Lays a colour over a pixel; its alpha times `much`.
    pub fn dot(&mut self, x: i32, y: i32, c: Colour, much: f32) {
        let a = c[3] * much;
        if a <= 0.0 || x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return;
        }
        let i = (y as usize * self.width as usize + x as usize) * 4;
        let p = &mut self.pixels[i..i + 4];
        let under = p[3] as f32 / 255.0 * (1.0 - a);
        let all = a + under;
        for k in 0..3 {
            p[k] = ((c[k] * a + p[k] as f32 / 255.0 * under) / all * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        p[3] = (all * 255.0).round().min(255.0) as u8;
    }

    /// A rectangle from corner to corner, its edges where they are within a pixel; `alpha`: how much at which part of its width and height (0 to 1).
    pub fn shade(&mut self, [x0, y0, x1, y1]: [f32; 4], c: Colour, alpha: impl Fn(f32, f32) -> f32) {
        let part = |i: i32, a: f32, b: f32| (b.min(i as f32 + 1.0) - a.max(i as f32)).clamp(0.0, 1.0);
        for y in (y0.floor() as i32).max(0)..(y1.ceil() as i32).min(self.height as i32) {
            for x in (x0.floor() as i32).max(0)..(x1.ceil() as i32).min(self.width as i32) {
                let at = alpha(((x as f32 + 0.5 - x0) / (x1 - x0)).clamp(0.0, 1.0), ((y as f32 + 0.5 - y0) / (y1 - y0)).clamp(0.0, 1.0));
                self.dot(x, y, c, part(x, x0, x1) * part(y, y0, y1) * at);
            }
        }
    }
    pub fn fill(&mut self, r: [f32; 4], c: Colour) {
        // (Pixels covered whole by a colour nothing shines through: written, not mixed.)
        let whole = [r[0].ceil().max(0.0), r[1].ceil().max(0.0), r[2].floor().min(self.width as f32), r[3].floor().min(self.height as f32)];
        if c[3] < 1.0 || whole[2] <= whole[0] || whole[3] <= whole[1] {
            return self.shade(r, c, |_, _| 1.0);
        }
        let p = [c[0], c[1], c[2], 1.0].map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8);
        for y in whole[1] as usize..whole[3] as usize {
            let row = y * self.width as usize * 4;
            self.pixels[row + whole[0] as usize * 4..row + whole[2] as usize * 4].as_chunks_mut::<4>().0.fill(p);
        }
        for edge in [[r[0], r[1], r[2], whole[1]], [r[0], whole[3], r[2], r[3]], [r[0], whole[1], whole[0], whole[3]], [whole[2], whole[1], r[2], whole[3]]] {
            if edge[2] > edge[0] && edge[3] > edge[1] {
                self.shade(edge, c, |_, _| 1.0);
            }
        }
    }
    /// A rectangle's outline, so many pixels wide, inside it.
    pub fn frame(&mut self, [x0, y0, x1, y1]: [f32; 4], wide: f32, c: Colour) {
        for r in [[x0, y0, x1, y0 + wide], [x0, y1 - wide, x1, y1], [x0, y0 + wide, x0 + wide, y1 - wide], [x1 - wide, y0 + wide, x1, y1 - wide]] {
            self.fill(r, c);
        }
    }

    /// A text standing on the line `y`, with a shadow of so many pixels (0: none). How wide it is.
    #[allow(clippy::too_many_arguments)]
    pub fn text<L: Letters>(&mut self, f: &L, t: &str, x: f32, y: f32, size: f32, side: Side, c: Colour, shadow: f32) -> f32 {
        let w = f.width(t, size);
        let x = match side {
            Side::Left => x,
            Side::Middle => x - w / 2.0,
            Side::Right => x - w,
        };
        let mut letters = std::mem::take(&mut self.letters);
        for (off, c) in [(shadow, [0.0, 0.0, 0.0, c[3] * 0.8]), (0.0, c)].into_iter().skip(usize::from(shadow <= 0.0)) {
            let mut at = x + off;
            let mut l = t.chars().peekable();
            while let Some(k) = l.next() {
                let quarter = (at.fract().rem_euclid(1.0) * 4.0) as u8;
                let g = letters.entry((f as *const L as usize, k, size.to_bits(), quarter)).or_insert_with(|| f.letter(k, size, quarter as f32 / 4.0).unwrap_or(Letter { x: 0, y: 0, width: 0, cover: Vec::new() }));
                let (gx, gy) = (at.floor() as i32 + g.x, (y + off).round() as i32 + g.y);
                for (i, v) in g.cover.iter().enumerate().filter(|(_, v)| **v > 0.0) {
                    self.dot(gx + (i % g.width) as i32, gy + (i / g.width) as i32, c, v.min(1.0));
                }
                at += f.step(k, l.peek().copied()) * size;
            }
        }
        self.letters = letters;
        w
    }

    /// A small square picture (`side` pixels each way) put into a square of `size`, its upper left corner there.
    pub fn picture(&mut self, p: &[[u8; 4]], side: usize, x: f32, y: f32, size: f32) {
        if p.len() < side * side || side < 2 {
            return;
        }
        for py in y.floor() as i32..(y + size).ceil() as i32 {
            for px in x.floor() as i32..(x + size).ceil() as i32 {
                let of = |v: f32| (v * side as f32 / size - 0.5).clamp(0.0, side as f32 - 1.001);
                let (u, v) = (of(px as f32 + 0.5 - x), of(py as f32 + 0.5 - y));
                let (i, j, fu, fv) = (u as usize, v as usize, u.fract(), v.fract());
                let mut c = [0f32; 4];
                for (q, w) in [(j * side + i, (1.0 - fu) * (1.0 - fv)), (j * side + i + 1, fu * (1.0 - fv)), ((j + 1) * side + i, (1.0 - fu) * fv), ((j + 1) * side + i + 1, fu * fv)] {
                    let a = p[q][3] as f32 / 255.0 * w;
                    for k in 0..3 {
                        c[k] += p[q][k] as f32 / 255.0 * a;
                    }
                    c[3] += a;
                }
                if c[3] > 0.0 {
                    self.dot(px, py, [c[0] / c[3], c[1] / c[3], c[2] / c[3], c[3]], 1.0);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_lie_over_each_other() {
        let mut p = Paper::new(4, 2);
        p.fill([0.0, 0.0, 2.5, 1.0], [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(p.pixels[0..4], [255; 4]);
        // (A pixel half covered.)
        assert_eq!(p.pixels[8..12], [255, 255, 255, 128]);
        assert_eq!(p.pixels[12..], [0; 20]);
        p.dot(0, 0, [0.0, 0.0, 0.0, 0.5], 1.0);
        assert_eq!(p.pixels[0..4], [128, 128, 128, 255]);
        p.dot(-1, 5, [1.0; 4], 1.0);
        p.picture(&[[255, 0, 0, 255]; 4], 2, 0.0, 1.0, 1.0);
        assert_eq!(p.pixels[16..20], [255, 0, 0, 255]);
    }
}
