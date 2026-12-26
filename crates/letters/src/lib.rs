//! (From another port, `crates/letters`, 2026-12-24, whole; this port has no such movie so far and uses `ttf` and `paper`.)
//!
//! Letters from a font as Flash movies and Scaleform's hold them (SWF's `DefineFont3`: outlines of lines and quadratic curves), drawn as coverage, 0 to 1 a pixel. A game's
//! own menu font, read from the player's copy, writes what the port says in the game's picture on every system.

use std::collections::HashMap;

pub mod paper;
pub mod ttf;

/// A font for every system: Inter (Rasmus Andersson, SIL Open Font License 1.1, its text beside it).
pub static INTER: &[u8] = include_bytes!("../font/InterVariable.ttf");

/// A font to write with.
pub trait Letters {
    /// How far on the next letter stands, for a size of 1.
    fn step(&self, c: char, next: Option<char>) -> f32;
    /// A letter standing at 0, 0 (moved right by `shift` pixels): where its picture begins, its width, and the coverage row by row.
    fn letter(&self, c: char, size: f32, shift: f32) -> Option<Letter>;
    fn width(&self, text: &str, size: f32) -> f32 {
        let mut l = text.chars().peekable();
        let mut w = 0.0;
        while let Some(c) = l.next() {
            w += self.step(c, l.peek().copied());
        }
        w * size
    }
}

/// The font's own units in the height of an em.
const EM: f32 = 20480.0;
/// Lines a pixel's row is looked at along.
const LINES: usize = 5;

pub struct Font {
    data: Vec<u8>,
    /// Where each letter's outline is in `data`, and how far on the next one stands.
    glyphs: HashMap<char, (u32, u32, i16)>,
    /// How much closer or farther two letters stand than that.
    kerning: HashMap<(char, char), i16>,
    pub name: String,
    /// Above and below the line the letters stand on, for a size of 1.
    pub ascent: f32,
    pub descent: f32,
}

struct Bits<'a> {
    d: &'a [u8],
    at: usize,
}
impl Bits<'_> {
    fn u(&mut self, n: u32) -> Option<u32> {
        let mut v = 0;
        for _ in 0..n {
            v = v << 1 | (*self.d.get(self.at >> 3)? >> (7 - (self.at & 7)) & 1) as u32;
            self.at += 1;
        }
        Some(v)
    }
    fn s(&mut self, n: u32) -> Option<f32> {
        let v = self.u(n)?;
        Some(if n > 0 && v >> (n - 1) & 1 != 0 { v as i64 - (1i64 << n) } else { v as i64 } as f32)
    }
}

fn u16_at(d: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(d.get(o..o + 2)?.try_into().ok()?))
}
fn u32_at(d: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(d.get(o..o + 4)?.try_into().ok()?))
}

impl Font {
    /// The font with the most letters in an uncompressed movie (`FWS`, `GFX`).
    pub fn read(movie: &[u8]) -> Result<Font, String> {
        if movie.len() < 21 || !(&movie[..3] == b"GFX" || &movie[..3] == b"FWS") {
            return Err("not an uncompressed movie".into());
        }
        // The header: 8 bytes, the stage (four numbers of so many bits), the frame rate and count.
        let mut p = 8 + (5 + (movie[8] >> 3) as usize * 4).div_ceil(8) + 4;
        let mut best: Option<Font> = None;
        while let Some(h) = u16_at(movie, p) {
            p += 2;
            let mut n = (h & 63) as usize;
            if n == 63 {
                n = u32_at(movie, p).ok_or("it ends in a tag")? as usize;
                p += 4;
            }
            let body = movie.get(p..p + n).ok_or("it ends in a tag")?;
            p += n;
            match h >> 6 {
                0 => break,
                75 => {
                    let f = Font::of(body).ok_or("a font that isn't one")?;
                    if best.as_ref().is_none_or(|b| b.glyphs.len() < f.glyphs.len()) {
                        best = Some(f);
                    }
                }
                _ => {}
            }
        }
        best.ok_or_else(|| "no font in it".into())
    }

    /// A `DefineFont3` tag's contents.
    fn of(d: &[u8]) -> Option<Font> {
        let (flags, named) = (*d.get(2)?, *d.get(4)? as usize);
        let name = String::from_utf8_lossy(d.get(5..5 + named)?).trim_end_matches('\0').to_string();
        let n = u16_at(d, 5 + named)? as usize;
        let table = 7 + named;
        let wide = flags & 8 != 0;
        let offset = |i: usize| if wide { u32_at(d, table + 4 * i).map(|v| v as usize) } else { u16_at(d, table + 2 * i).map(|v| v as usize) };
        let codes = table + offset(n)?;
        let code_size = if flags & 4 != 0 { 2 } else { 1 };
        let code = |i: usize| if code_size == 2 { u16_at(d, codes + 2 * i) } else { d.get(codes + i).map(|v| *v as u16) };
        let letters: Vec<char> = (0..n).map(|i| code(i).and_then(|c| char::from_u32(c as u32)).unwrap_or('\0')).collect();
        let (mut ascent, mut descent, mut advances, mut kerning) = (0.88 * EM, 0.12 * EM, vec![EM as i16; n], HashMap::new());
        if flags & 0x80 != 0 {
            let l = codes + code_size * n;
            (ascent, descent) = (u16_at(d, l)? as f32, u16_at(d, l + 2)? as f32);
            for (i, a) in advances.iter_mut().enumerate() {
                *a = u16_at(d, l + 6 + 2 * i)? as i16;
            }
            // (Each letter's bounds, of so many bits each, to come to the pairs behind them.)
            let mut at = l + 6 + 2 * n;
            for _ in 0..n {
                at += (5 + (*d.get(at)? >> 3) as usize * 4).div_ceil(8);
            }
            let pairs = u16_at(d, at).unwrap_or(0) as usize;
            let of = |o: usize| char::from_u32(if code_size == 2 { u16_at(d, o)? as u32 } else { *d.get(o)? as u32 });
            for i in 0..pairs {
                let o = at + 2 + i * (2 * code_size + 2);
                if let (Some(a), Some(b), Some(k)) = (of(o), of(o + code_size), u16_at(d, o + 2 * code_size)) {
                    kerning.insert((a, b), k as i16);
                }
            }
        }
        let mut glyphs = HashMap::with_capacity(n);
        for (i, c) in letters.iter().enumerate() {
            glyphs.insert(*c, ((table + offset(i)?) as u32, (table + offset(i + 1)?) as u32, advances[i]));
        }
        let end = table + offset(n)?;
        Some(Font { data: d.get(..end)?.to_vec(), glyphs, kerning, name, ascent: ascent / EM, descent: descent / EM })
    }

    pub fn len(&self) -> usize {
        self.glyphs.len()
    }
    pub fn is_empty(&self) -> bool {
        self.glyphs.is_empty()
    }
    pub fn has(&self, c: char) -> bool {
        self.glyphs.contains_key(&c)
    }
    /// How far on the next letter stands, for a size of 1. (One the font lacks is as wide as an en.)
    pub fn step(&self, c: char, next: Option<char>) -> f32 {
        let kern = next.and_then(|n| self.kerning.get(&(c, n))).copied().unwrap_or(0);
        self.glyphs.get(&c).map_or(0.5, |g| (g.2 as f32 + kern as f32) / EM)
    }
    pub fn width(&self, text: &str, size: f32) -> f32 {
        let mut l = text.chars().peekable();
        let mut w = 0.0;
        while let Some(c) = l.next() {
            w += self.step(c, l.peek().copied());
        }
        w * size
    }

    /// A letter's outline: edges from point to point (to the right and down, in ems, from where it stands on its line).
    fn edges(&self, c: char, size: f32) -> Option<Vec<[f32; 4]>> {
        let &(from, to, _) = self.glyphs.get(&c)?;
        let mut b = Bits { d: self.data.get(from as usize..to as usize)?, at: 0 };
        let (fills, lines) = (b.u(4)?, b.u(4)?);
        let (mut x, mut y) = (0.0f32, 0.0f32);
        let mut out = Vec::new();
        let k = size / EM;
        let mut edge = |a: (f32, f32), b: (f32, f32)| out.push([a.0 * k, a.1 * k, b.0 * k, b.1 * k]);
        loop {
            if b.u(1)? == 0 {
                let what = b.u(5)?;
                if what == 0 {
                    break;
                }
                if what & 1 != 0 {
                    let n = b.u(5)?;
                    (x, y) = (b.s(n)?, b.s(n)?);
                }
                for (bit, n) in [(2, fills), (4, fills), (8, lines)] {
                    if what & bit != 0 {
                        b.u(n)?;
                    }
                }
                if what & 16 != 0 {
                    return None; // (New styles: not in a letter.)
                }
                continue;
            }
            let straight = b.u(1)? == 1;
            let n = b.u(4)? + 2;
            let p = (x, y);
            if straight {
                let (dx, dy) = if b.u(1)? == 1 { (b.s(n)?, b.s(n)?) } else if b.u(1)? == 1 { (0.0, b.s(n)?) } else { (b.s(n)?, 0.0) };
                (x, y) = (x + dx, y + dy);
                edge(p, (x, y));
            } else {
                let c = (x + b.s(n)?, y + b.s(n)?);
                (x, y) = (c.0 + b.s(n)?, c.1 + b.s(n)?);
                // As many pieces as keep it within a tenth of a pixel of the curve.
                let off = ((p.0 - 2.0 * c.0 + x).abs() + (p.1 - 2.0 * c.1 + y).abs()) * k;
                let n = ((off * 2.5).sqrt().ceil() as usize).clamp(1, 24);
                let mut from = p;
                for i in 1..=n {
                    let t = i as f32 / n as f32;
                    let q = |a: f32, b: f32, c: f32| (1.0 - t) * (1.0 - t) * a + 2.0 * t * (1.0 - t) * b + t * t * c;
                    let to = (q(p.0, c.0, x), q(p.1, c.1, y));
                    edge(from, to);
                    from = to;
                }
            }
        }
        Some(out)
    }

    /// A letter standing at 0, 0 (moved right by `shift` pixels): where its picture begins, its width, and the coverage row by row.
    pub fn letter(&self, c: char, size: f32, shift: f32) -> Option<Letter> {
        let mut e = self.edges(c, size)?;
        e.iter_mut().for_each(|e| {
            e[0] += shift;
            e[2] += shift;
        });
        Some(cover(&e, LINES))
    }

    /// Writes a text that starts at `x` and stands on the line `y`: calls `put` with every pixel touched and how much of it is covered.
    pub fn write(&self, text: &str, x: f32, y: f32, size: f32, mut put: impl FnMut(i32, i32, f32)) -> f32 {
        let mut at = x;
        let mut l = text.chars().peekable();
        while let Some(c) = l.next() {
            let whole = at.floor();
            if let Some(g) = self.letter(c, size, at - whole) {
                for (i, v) in g.cover.iter().enumerate().filter(|(_, v)| **v > 0.0) {
                    put(whole as i32 + g.x + (i % g.width) as i32, y.round() as i32 + g.y + (i / g.width) as i32, v.min(1.0));
                }
            }
            at += self.step(c, l.peek().copied()) * size;
        }
        at - x
    }
}

/// The coverage of an outline (edges from point to point, to the right and down in pixels), each row of pixels looked at along so many lines.
pub fn cover(e: &[[f32; 4]], lines: usize) -> Letter {
    let bound = |i: usize, f: fn(f32, f32) -> f32, v: f32| e.iter().fold(v, |v, e| f(f(v, e[i]), e[i + 2]));
    let (x0, y0) = (bound(0, f32::min, f32::MAX).floor(), bound(1, f32::min, f32::MAX).floor());
    let (x1, y1) = (bound(0, f32::max, f32::MIN).ceil(), bound(1, f32::max, f32::MIN).ceil());
    if x1 <= x0 || y1 <= y0 {
        return Letter { x: 0, y: 0, width: 0, cover: Vec::new() };
    }
    let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let mut cover = vec![0f32; w * h];
    let mut crossings: Vec<(f32, i32)> = Vec::new();
    for l in 0..h * lines {
        let y = y0 + (l as f32 + 0.5) / lines as f32;
        crossings.clear();
        for &[ax, ay, bx, by] in e {
            let way = if ay <= y && by > y { 1 } else if by <= y && ay > y { -1 } else { continue };
            crossings.push((ax + (y - ay) / (by - ay) * (bx - ax) - x0, way));
        }
        crossings.sort_by(|a, b| a.0.total_cmp(&b.0));
        // Inside is where more edges have gone one way than the other.
        let (mut wound, mut since) = (0, 0.0);
        for &(x, way) in &crossings {
            if wound == 0 {
                since = x;
            }
            wound += way;
            if wound == 0 {
                span(&mut cover[l / lines * w..][..w], since, x, 1.0 / lines as f32);
            }
        }
    }
    Letter { x: x0 as i32, y: y0 as i32, width: w, cover }
}

impl Letters for Font {
    fn step(&self, c: char, next: Option<char>) -> f32 {
        Font::step(self, c, next)
    }
    fn letter(&self, c: char, size: f32, shift: f32) -> Option<Letter> {
        Font::letter(self, c, size, shift)
    }
}

pub struct Letter {
    pub x: i32,
    pub y: i32,
    pub width: usize,
    pub cover: Vec<f32>,
}

/// Covers a row from `a` to `b`, `much` where a pixel is covered whole.
fn span(row: &mut [f32], a: f32, b: f32, much: f32) {
    let (a, b) = (a.clamp(0.0, row.len() as f32), b.clamp(0.0, row.len() as f32));
    let (i, j) = (a as usize, b as usize);
    if i == j {
        if let Some(p) = row.get_mut(i) {
            *p += (b - a) * much;
        }
        return;
    }
    row[i] += (i as f32 + 1.0 - a) * much;
    row[i + 1..j].iter_mut().for_each(|p| *p += much);
    if let Some(p) = row.get_mut(j) {
        *p += (b - j as f32) * much;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Out {
        d: Vec<u8>,
        n: usize,
    }
    impl Out {
        fn u(&mut self, v: i64, n: u32) {
            for i in (0..n).rev() {
                if self.n % 8 == 0 {
                    self.d.push(0);
                }
                let l = self.d.len() - 1;
                self.d[l] |= ((v >> i & 1) as u8) << (7 - self.n % 8);
                self.n += 1;
            }
        }
    }

    /// A movie with a font of two letters: A, a square half an em wide with a square hole; B, half a circle's worth of curve over a line.
    fn movie() -> Vec<u8> {
        let shape = |f: &dyn Fn(&mut Out)| {
            let mut o = Out { d: vec![], n: 0 };
            o.u(1, 4);
            o.u(0, 4);
            f(&mut o);
            o.u(0, 6);
            o.d
        };
        let moved = |o: &mut Out, x: i64, y: i64| {
            o.u(0b000101, 6); // a fill on one side, a place
            o.u(17, 5);
            o.u(x, 17);
            o.u(y, 17);
            o.u(1, 1);
        };
        let line = |o: &mut Out, x: i64, y: i64| {
            o.u(0b11, 2);
            o.u(15, 4);
            o.u(1, 1);
            o.u(x, 17);
            o.u(y, 17);
        };
        let a = shape(&|o| {
            moved(o, 0, 0);
            for (x, y) in [(10240, 0), (0, -10240), (-10240, 0), (0, 10240)] {
                line(o, x, y);
            }
            moved(o, 2560, -2560);
            for (x, y) in [(0, -5120), (5120, 0), (0, 5120), (-5120, 0)] {
                line(o, x, y);
            }
        });
        let b = shape(&|o| {
            moved(o, 0, 0);
            line(o, 10240, 0);
            o.u(0b10, 2);
            o.u(15, 4);
            for v in [-5120, -10240, -5120, 10240] {
                o.u(v, 17);
            }
        });
        let mut body = vec![1, 0, 0x8C, 0, 4];
        body.extend(b"Test");
        body.extend(2u16.to_le_bytes());
        let first = 12;
        for o in [first, first + a.len(), first + a.len() + b.len()] {
            body.extend((o as u32).to_le_bytes());
        }
        body.extend(&a);
        body.extend(&b);
        for v in [b'A' as u16, b'B' as u16, 16384, 4096, 0, 12288, 10240] {
            body.extend(v.to_le_bytes());
        }
        body.extend([0, 0]); // two bounds of no bits
        body.extend(1u16.to_le_bytes());
        for v in [b'A' as u16, b'B' as u16, (-2048i16) as u16] {
            body.extend(v.to_le_bytes());
        }
        let mut m = b"GFX\x0b\0\0\0\0".to_vec();
        m.extend([0, 0, 0, 1, 0]);
        m.extend((75u16 << 6 | 63).to_le_bytes());
        m.extend((body.len() as u32).to_le_bytes());
        m.extend(&body);
        m.extend([0, 0]);
        m.resize(m.len().max(21), 0);
        m
    }

    #[test]
    fn letters_are_read_and_drawn() {
        let f = Font::read(&movie()).unwrap();
        assert_eq!((f.len(), f.name.as_str(), f.ascent, f.descent), (2, "Test", 0.8, 0.2));
        assert!((f.width("AB", 20480.0) - (12288.0 - 2048.0 + 10240.0)).abs() < 0.1);
        // At 16 pixels an em: 8 by 8 pixels, a hole of 4 by 4 in the middle.
        let a = f.letter('A', 16.0, 0.0).unwrap();
        assert_eq!((a.x, a.y, a.width, a.cover.len()), (0, -8, 8, 64));
        for (i, c) in a.cover.iter().enumerate() {
            let inside = (2..6).contains(&(i % 8)) && (2..6).contains(&(i / 8));
            assert!((c - if inside { 0.0 } else { 1.0 }).abs() < 1e-3, "pixel {i}: {c}");
        }
        // Half a pixel to the right, its edges cover halves.
        let a = f.letter('A', 16.0, 0.5).unwrap();
        assert!(a.width == 9 && (a.cover[0] - 0.5).abs() < 1e-3 && (a.cover[8] - 0.5).abs() < 1e-3);
        // The curve's area: two thirds of the triangle around it (8 wide, 8 high) twice over.
        let b = f.letter('B', 16.0, 0.0).unwrap();
        let area: f32 = b.cover.iter().sum();
        assert!((area - 2.0 / 3.0 * 8.0 * 8.0 / 2.0).abs() < 0.6, "{area}");
        assert!(f.letter('C', 16.0, 0.0).is_none() && Font::read(b"no").is_err());
    }
}
