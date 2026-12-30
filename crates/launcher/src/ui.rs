//! The launcher's controls: those of the system's own dialogs, as another launcher has them, drawn by the processor so that they are the same on every system and need no graphics
//! driver. Each picture is made by saying what is on it (`button`, `combo`, ...), which also says what the player did to it. Lengths are in ninety-sixths of an inch, places x, y, width, height.
//! (From another port; what is greyed out, and why, from their another port.)

use crate::words::Words;
use letters::paper::{Colour, Paper, Side};
use std::collections::HashMap;
use std::time::Instant;

/// From corner to corner, inside this module; `at` makes one of x, y, width, height.
type Rect = [f32; 4];
pub type Place = (f32, f32, f32, f32);
pub type Id = u64;

/// A control's own number, from a name nothing else on the page has.
pub fn id(name: &str) -> Id {
    name.bytes().fold(0xCBF2_9CE4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01B3)) | 1
}

const fn hex(c: u32) -> Colour {
    [(c >> 16 & 255) as f32 / 255.0, (c >> 8 & 255) as f32 / 255.0, (c & 255) as f32 / 255.0, 1.0]
}
/// The colours of Windows 11's own controls, read from a picture of them.
const BACK: Colour = hex(0xF0F0F0);
const WHITE: Colour = hex(0xFFFFFF);
pub const TEXT: Colour = hex(0x000000);
const OFF: Colour = hex(0x9D9D9D);
pub const DIM: Colour = hex(0x5A5A5A);
pub const BAD: Colour = hex(0xB3261E);
const BLUE: Colour = hex(0x005FB8);
/// An entry of an open list, and how many are seen at once; a row of a table and its head.
const ENTRY: f32 = 17.0;
const SEEN: usize = 16;
const ROW: f32 = 19.0;
const HEAD: f32 = 24.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Key {
    Up,
    Down,
    Left,
    Right,
    Ok,
    Back,
    Next,
    Previous,
    NextTab,
    PreviousTab,
    Erase,
}

#[derive(Clone, Debug, Default)]
pub struct Input {
    pub pointer: Option<(f32, f32)>,
    /// The pointer has moved: what is under it counts, not what the keys chose.
    pub moved: bool,
    pub click: bool,
    pub held: bool,
    pub wheel: f32,
    pub key: Option<Key>,
    pub text: String,
}

/// What stays from one picture to the next.
#[derive(Default)]
pub struct Stay {
    focus: Id,
    /// Keys or a controller are in use: what they are on is framed.
    keys: bool,
    open: Option<Open>,
    /// Of each table: the row chosen, and how far it is rolled.
    tables: HashMap<Id, (usize, f32)>,
    pull: Option<(Id, f32)>,
    edit: Option<(Id, String)>,
    /// The row pressed last, and when: twice in a row opens it.
    last: Option<(Id, usize, Instant)>,
}
struct Open {
    id: Id,
    lit: usize,
    first: usize,
}
impl Stay {
    /// Another page: nothing of the last one's is open.
    pub fn turn(&mut self) {
        (self.open, self.edit, self.pull, self.last, self.focus) = (None, None, None, None, 0);
    }
    pub fn writing(&self) -> bool {
        self.edit.is_some()
    }
}

/// What the player did in a table.
#[derive(Default)]
pub struct Table {
    pub chosen: usize,
    /// The row's tick was pressed.
    pub ticked: Option<usize>,
    /// The row was pressed twice, in this column, or chosen with Enter.
    pub opened: Option<(usize, usize)>,
}

pub struct Ui<'a> {
    pub paper: &'a mut Paper,
    words: &'a dyn Words,
    /// Pixels for a length of 1.
    k: f32,
    pub input: Input,
    stay: &'a mut Stay,
    places: Vec<(Id, Rect)>,
    clip: Rect,
    /// A list that lies over everything: where, its entries, the lit one, the first seen.
    over: Option<(Rect, Vec<String>, usize, usize)>,
    /// What the control under the pointer, or the keys, is for.
    pub hint: Option<String>,
    /// What is drawn from here on does nothing now, and why: greyed out.
    pub off: Option<String>,
    /// Nothing on the page answers (something lies over it).
    pub deaf: bool,
    /// The next list gives back its present entry too when that is chosen again.
    pub again: bool,
}

fn at((x, y, w, h): Place) -> Rect {
    [x, y, x + w, y + h]
}
fn within(r: Rect, p: (f32, f32)) -> bool {
    p.0 >= r[0] && p.0 < r[2] && p.1 >= r[1] && p.1 < r[3]
}
fn cut(r: Rect, c: Rect) -> Rect {
    [r[0].max(c[0]), r[1].max(c[1]), r[2].min(c[2]), r[3].min(c[3])]
}

impl<'a> Ui<'a> {
    pub fn new(paper: &'a mut Paper, words: &'a dyn Words, k: f32, input: Input, stay: &'a mut Stay) -> Ui<'a> {
        if input.key.is_some() {
            stay.keys = true;
        } else if input.moved || input.click {
            stay.keys = false;
        }
        let clip = [0.0, 0.0, paper.width as f32 / k, paper.height as f32 / k];
        let mut u = Ui { paper, words, k, input, stay, places: Vec::new(), clip, over: None, hint: None, off: None, deaf: false, again: false };
        u.fill(clip, BACK);
        u
    }
    pub fn size(&self) -> (f32, f32) {
        (self.paper.width as f32 / self.k, self.paper.height as f32 / self.k)
    }

    // ---- Drawn -----------------------------------------------------------------------------------------------------------------------------------------------

    fn fill(&mut self, r: Rect, c: Colour) {
        let r = cut(r, self.clip);
        if r[2] > r[0] && r[3] > r[1] {
            self.paper.fill(r.map(|v| (v * self.k).round()), c);
        }
    }
    /// A box with round corners, its edge one pixel or more wide, the lower edge of another colour.
    fn round(&mut self, r: Rect, corner: f32, inside: Colour, edge: Colour, low: Colour) {
        let k = self.k;
        let (r, clip) = (r.map(|v| (v * k).round()), self.clip.map(|v| (v * k).round()));
        let (corner, line) = (corner * k, k.round().max(1.0));
        let (hw, hh) = ((r[2] - r[0]) / 2.0, (r[3] - r[1]) / 2.0);
        let (cx, cy) = (r[0] + hw, r[1] + hh);
        // How far a place is outside of the box (inside: less than 0).
        let far = |x: f32, y: f32, less: f32| {
            let c = (corner - less).max(0.0);
            let (dx, dy) = ((x - cx).abs() - (hw - less - c), (y - cy).abs() - (hh - less - c));
            (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt() + dx.max(dy).min(0.0) - c
        };
        let part = |d: f32| (0.5 - d).clamp(0.0, 1.0);
        for y in r[1].max(clip[1]) as i32..r[3].min(clip[3]) as i32 {
            for x in r[0].max(clip[0]) as i32..r[2].min(clip[2]) as i32 {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let outer = part(far(px, py, 0.0));
                let inner = part(far(px, py, line));
                if outer > 0.0 {
                    self.paper.dot(x, y, if py > r[3] - line { low } else { edge }, outer);
                }
                if inner > 0.0 {
                    self.paper.dot(x, y, inside, inner);
                }
            }
        }
    }
    fn line(&mut self, a: (f32, f32), b: (f32, f32), wide: f32, c: Colour) {
        let k = self.k;
        stroke(self.paper, (a.0 * k, a.1 * k), (b.0 * k, b.1 * k), wide * k, c, self.clip.map(|v| v * k));
    }
    pub fn width(&self, t: &str) -> f32 {
        self.words.width(t, self.k, false) / self.k
    }
    /// In the letters of a button that is `main`.
    pub fn width_main(&self, t: &str) -> f32 {
        self.words.width(t, self.k, true) / self.k
    }
    /// A line of text in the middle of the place's height, cut with dots where it is too long.
    fn text(&mut self, r: Rect, t: &str, side: Side, c: Colour, bold: bool) {
        let k = self.k;
        let mut t = std::borrow::Cow::Borrowed(t);
        let mut w = self.words.width(&t, k, bold);
        let room = (r[2] - r[0]) * k;
        if w > room + 1.0 {
            let mut l: Vec<char> = t.chars().collect();
            while l.len() > 1 && w > room {
                l.pop();
                t = format!("{}...", l.iter().collect::<String>().trim_end()).into();
                w = self.words.width(&t, k, bold);
            }
        }
        let x = match side {
            Side::Left => r[0] * k,
            Side::Middle => (r[0] + r[2]) * k / 2.0 - w / 2.0,
            Side::Right => r[2] * k - w,
        };
        self.words.write(self.paper, &t, x, (r[1] + r[3]) * k / 2.0, k, bold, c, self.clip.map(|v| v * k));
    }

    pub fn label(&mut self, r: Place, t: &str, c: Colour) {
        self.text(at(r), t, Side::Left, c, false);
    }
    /// A text of several lines from a place on, so wide. Where it ends.
    pub fn paragraph(&mut self, x: f32, y: f32, wide: f32, t: &str, c: Colour) -> f32 {
        let mut y = y;
        for part in t.lines() {
            let mut line = String::new();
            for word in tlg_config::words::pieces(part) {
                if !line.is_empty() && self.width(&format!("{line}{}", word.trim_end())) > wide {
                    self.label((x, y, wide + 4.0, 16.0), line.trim_end(), c);
                    line.clear();
                    y += 16.0;
                }
                line.push_str(word);
            }
            self.label((x, y, wide + 4.0, 16.0), line.trim_end(), c);
            y += 16.0;
        }
        y
    }

    // ---- What the player does -----------------------------------------------------------------------------------------------------------------------------------

    fn over(&self, r: Rect) -> bool {
        let r = cut(r, self.clip);
        !self.deaf && self.stay.open.is_none() && self.stay.pull.is_none() && self.input.pointer.is_some_and(|p| within(r, p))
    }
    /// A place that answers: whether it is lit, and was pressed. `help`: what it is for.
    fn place(&mut self, id: Id, r: Rect, help: &str) -> (bool, bool) {
        if self.deaf {
            return (false, false);
        }
        self.places.push((id, r));
        let over = self.over(r);
        let on = self.stay.keys && self.stay.focus == id;
        if over && self.input.click {
            self.stay.focus = id;
        }
        if (over && !self.stay.keys || on) && !help.is_empty() {
            self.hint = Some(help.to_string());
        }
        let pressed = over && self.input.click || on && self.stay.open.is_none() && self.input.key == Some(Key::Ok);
        (over && !self.stay.keys || on, pressed)
    }
    /// The keys are on one of these: the first, unless they are on another of them already.
    pub fn keys_on(&mut self, ids: &[Id]) {
        if !ids.contains(&self.stay.focus) {
            self.stay.focus = ids[0];
        }
    }
    fn focused(&self, id: Id) -> bool {
        !self.deaf && self.stay.keys && self.stay.focus == id
    }
    /// The frame around what the keys are on.
    fn mark(&mut self, id: Id, r: Rect) {
        if self.focused(id) {
            let (r, c) = ([r[0] - 2.0, r[1] - 2.0, r[2] + 2.0, r[3] + 2.0], TEXT);
            for e in [[r[0], r[1], r[2], r[1] + 1.0], [r[0], r[3] - 1.0, r[2], r[3]], [r[0], r[1], r[0] + 1.0, r[3]], [r[2] - 1.0, r[1], r[2], r[3]]] {
                self.fill(e, c);
            }
        }
    }

    /// `main`: the one Enter is for, its words larger.
    pub fn button(&mut self, id: Id, r: Place, t: &str, main: bool, works: bool) -> bool {
        self.button_for(id, r, t, main, works, "")
    }
    /// The same with what it is for. Its words may be two lines.
    pub fn button_for(&mut self, id: Id, r: Place, t: &str, main: bool, works: bool, help: &str) -> bool {
        let r = at(r);
        let (lit, pressed) = if works { self.place(id, r, help) } else { (false, false) };
        // (The system draws it one smaller than its place.)
        let b = [r[0] + 1.0, r[1] + 1.0, r[2] - 1.0, r[3] - 1.0];
        let down = lit && self.input.held;
        let (inside, edge, low) = match (works, down, lit, main) {
            (false, ..) => (0xF9F9F9, 0xE9E9E9, 0xE9E9E9),
            (_, true, ..) => (0xCCE4F7, 0x005499, 0x005499),
            (_, _, true, _) => (0xE0EEF9, 0x0078D4, 0x0078D4),
            (_, _, _, true) => (0xFDFDFD, 0x0078D4, 0x006BBE),
            _ => (0xFDFDFD, 0xD0D0D0, 0xBABABA),
        };
        self.round(b, 4.0, hex(inside), hex(edge), hex(low));
        let (lines, mid) = (t.lines().count().max(1) as f32, (r[1] + r[3]) / 2.0);
        for (i, l) in t.lines().enumerate() {
            let (y, high) = (mid + 15.0 * (i as f32 - lines / 2.0), 15.0);
            self.text([r[0] + 4.0, y, r[2] - 4.0, y + high], l, Side::Middle, if works { TEXT } else { OFF }, main);
        }
        self.mark(id, b);
        pressed
    }
    /// A box with a tick in it or not, and what it is for beside it. What it is now, when it was pressed.
    pub fn check(&mut self, id: Id, r: Place, t: &str, on: bool, help: &str) -> Option<bool> {
        // (As wide as its words: what lies beside them isn't it.)
        let r = at((r.0, r.1, (17.0 + self.width(t) + 4.0).min(r.2), r.3));
        if self.dead(r) {
            self.tick(r[0], (r[1] + r[3]) / 2.0, on, false, true);
            self.text([r[0] + 17.0, r[1], r[2] + 2.0, r[3]], t, Side::Left, OFF, false);
            return None;
        }
        let (lit, pressed) = self.place(id, r, help);
        let turned = pressed || self.focused(id) && matches!(self.input.key, Some(Key::Left | Key::Right));
        self.tick(r[0], (r[1] + r[3]) / 2.0, on, lit, false);
        self.text([r[0] + 17.0, r[1], r[2] + 2.0, r[3]], t, Side::Left, TEXT, false);
        self.mark(id, r);
        turned.then_some(!on)
    }
    /// Whether what lies there does nothing now (`off`); why is said while the pointer is over it.
    fn dead(&mut self, r: Rect) -> bool {
        let Some(why) = self.off.clone() else { return false };
        if !self.deaf && !self.stay.keys && self.over(r) {
            self.hint = Some(why);
        }
        true
    }
    fn tick(&mut self, x: f32, mid: f32, on: bool, lit: bool, dead: bool) {
        let y = (mid - 6.5).round();
        let b = [x, y, x + 13.0, y + 13.0];
        if dead {
            self.round(b, 3.0, hex(0xF6F6F6), hex(0xC4C4C4), hex(0xC4C4C4));
            if on {
                self.line((x + 3.2, y + 6.6), (x + 5.4, y + 8.8), 1.1, hex(0xA8A8A8));
                self.line((x + 5.4, y + 8.8), (x + 9.8, y + 4.4), 1.1, hex(0xA8A8A8));
            }
        } else if on {
            let c = if lit { hex(0x196EBF) } else { BLUE };
            self.round(b, 3.0, c, c, c);
            self.line((x + 3.2, y + 6.6), (x + 5.4, y + 8.8), 1.1, WHITE);
            self.line((x + 5.4, y + 8.8), (x + 9.8, y + 4.4), 1.1, WHITE);
        } else {
            self.round(b, 3.0, hex(if lit { 0xEBEBEB } else { 0xF3F3F3 }), hex(0x626262), hex(0x626262));
        }
    }
    /// One of several, from a list that opens. Which one, when another was chosen.
    pub fn combo(&mut self, id: Id, r: Place, values: &[String], now: usize, help: &str) -> Option<usize> {
        // (As high as its words want, whatever its place.)
        let r = at((r.0, r.1, r.2, 23.0));
        let dead = self.dead(r);
        let works = values.len() > 1 && !dead;
        let (lit, pressed) = if works { self.place(id, r, help) } else { (self.over(r), false) };
        if !works && !dead && lit && !help.is_empty() {
            self.hint = Some(help.to_string());
        }
        let (inside, edge, low) = if !works { (0xFAFAFA, 0xEAEAEA, 0xEAEAEA) } else if lit { (0xE0EEF9, 0x0078D4, 0x0078D4) } else { (0xFDFDFD, 0xD2D2D2, 0xBCBCBC) };
        self.round(r, 1.5, hex(inside), hex(edge), hex(low));
        self.text([r[0] + 4.0, r[1], r[2] - 20.0, r[3]], values.get(now).map_or("", String::as_str), Side::Left, if works { TEXT } else { OFF }, false);
        let (x, y, c) = (r[2] - 9.5, (r[1] + r[3]) / 2.0, hex(if works { 0x5D5D5D } else { 0xBDBDBD }));
        self.line((x - 4.0, y - 1.6), (x, y + 2.4), 1.0, c);
        self.line((x, y + 2.4), (x + 4.0, y - 1.6), 1.0, c);
        self.mark(id, r);
        if self.deaf {
            return None;
        }
        let n = values.len();
        let seen = n.min(SEEN);
        if self.stay.open.as_ref().is_some_and(|o| o.id == id) {
            // (Below the box, or above it where there is more room.)
            let high = seen as f32 * ENTRY + 2.0;
            let y = if r[3] + high <= self.size().1 { r[3] } else { (r[1] - high).max(0.0) };
            let list = [r[0], y, r[2], y + high];
            let mut o = self.stay.open.take().unwrap();
            let entry = |p: (f32, f32), first: usize| within(list, p).then(|| first + (((p.1 - y - 1.0) / ENTRY).max(0.0) as usize).min(seen - 1));
            o.first = (o.first as f32 - self.input.wheel).clamp(0.0, (n - seen) as f32) as usize;
            let under = self.input.pointer.and_then(|p| entry(p, o.first));
            if let (Some(e), true) = (under, self.input.moved || self.input.wheel != 0.0) {
                o.lit = e;
            }
            // (What was done in the list is done: nothing under it answers to it too.)
            let (key, click) = (self.input.key.take(), std::mem::take(&mut self.input.click));
            match key {
                Some(Key::Up) => o.lit = o.lit.saturating_sub(1),
                Some(Key::Down) => o.lit = (o.lit + 1).min(n - 1),
                Some(Key::Ok) => return (o.lit != now || self.again).then_some(o.lit),
                Some(Key::Back) => return None,
                _ => {}
            }
            if key.is_some() {
                o.first = o.first.clamp((o.lit + 1).saturating_sub(seen), o.lit);
            }
            if click {
                return under.filter(|e| *e != now || self.again);
            }
            self.over = Some((list, values.to_vec(), o.lit, o.first));
            self.stay.open = Some(o);
            return None;
        }
        if pressed {
            self.stay.open = Some(Open { id, lit: now, first: now.saturating_sub(SEEN / 2).min(n - seen) });
            self.input.click = false;
            return None;
        }
        match self.input.key {
            Some(Key::Left) if self.focused(id) && now > 0 => Some(now - 1),
            Some(Key::Right) if self.focused(id) && now + 1 < n => Some(now + 1),
            _ => None,
        }
    }
    /// A line that is only shown: the end of what is too long says more than its beginning.
    pub fn shown(&mut self, r: Place, t: &str) {
        let r = at(r);
        self.round(r, 3.0, BACK, hex(0xE0E0E0), hex(0xA0A0A0));
        let mut l: Vec<char> = t.chars().collect();
        while l.len() > 4 && self.width(&l.iter().collect::<String>()) > r[2] - r[0] - 12.0 {
            l.drain(..if l.starts_with(&['.', '.', '.']) { 4 } else { 1 });
            l.splice(..0, ['.', '.', '.']);
        }
        self.text([r[0] + 6.0, r[1], r[2] - 2.0, r[3]], &l.iter().collect::<String>(), Side::Left, TEXT, false);
    }
    /// A line to write in. What it says, once it is done.
    pub fn edit(&mut self, id: Id, r: Place, now: &str, most: usize, help: &str) -> Option<String> {
        let r = at(r);
        let (_, pressed) = self.place(id, r, help);
        let mut done = None;
        if self.stay.edit.as_ref().is_some_and(|e| e.0 == id) {
            let (_, mut t) = self.stay.edit.take().unwrap();
            t.extend(self.input.text.chars().filter(|c| !c.is_control()));
            if self.input.key == Some(Key::Erase) {
                t.pop();
            }
            t = t.chars().take(most).collect();
            match self.input.key {
                Some(Key::Back) => {}
                Some(Key::Ok | Key::Up | Key::Down | Key::Next | Key::Previous) => done = Some(t),
                _ if self.input.click && !within(r, self.input.pointer.unwrap_or_default()) => done = Some(t),
                _ => self.stay.edit = Some((id, t)),
            }
        } else if pressed {
            self.stay.edit = Some((id, now.to_string()));
        }
        let writing = self.stay.edit.as_ref().filter(|e| e.0 == id).map(|e| e.1.clone());
        self.round(r, 3.0, WHITE, hex(0xE4E4E4), if writing.is_some() { BLUE } else { hex(0x838383) });
        let inside = [r[0] + 6.0, r[1], r[2] - 4.0, r[3]];
        if let Some(t) = &writing {
            self.fill([r[0] + 2.0, r[3] - 2.0, r[2] - 2.0, r[3] - 1.0], BLUE);
            self.text(inside, t, Side::Left, TEXT, false);
            let x = (inside[0] + self.width(t)).min(inside[2]);
            self.fill([x, r[1] + 5.0, x + 1.0, r[3] - 5.0], TEXT);
        } else {
            let t = done.as_deref().unwrap_or(now).to_string();
            self.text(inside, &t, Side::Left, TEXT, false);
        }
        self.mark(id, r);
        done.filter(|t| t != now)
    }
    /// The pages' names in a row. Which one, when another was chosen.
    pub fn tabs(&mut self, r: Place, names: &[String], now: usize) -> Option<usize> {
        let r = at(r);
        let mut chosen = match self.input.key {
            Some(Key::NextTab) if !self.deaf => Some((now + 1) % names.len()),
            Some(Key::PreviousTab) if !self.deaf => Some((now + names.len() - 1) % names.len()),
            _ => None,
        };
        let (edge, inside, lit) = (hex(0xE5E5E5), hex(0xF9F9F9), hex(0xF3F3F3));
        let (top, low) = (r[1] + 2.0, r[1] + 22.0);
        let words: f32 = names.iter().map(|n| self.width(n)).sum();
        // (Closer together where a language's words are long.)
        let room = ((r[2] - r[0] - 6.0 - words) / names.len() as f32).clamp(3.0, 14.0);
        let mut x = r[0] + 2.0;
        let mut one = [0.0; 4];
        for (i, n) in names.iter().enumerate() {
            let w = (self.width(n) + room).round();
            let t = [x, top, x + w + 1.0, low];
            let over = self.over(t);
            if over && self.input.click {
                chosen = Some(i);
            }
            if i == now {
                one = [x - 2.0, r[1], x + w + 3.0, low + 1.0];
            } else {
                self.fill(t, edge);
                self.fill([t[0] + 1.0, t[1] + 1.0, t[2] - 1.0, t[3]], if over { inside } else { lit });
                self.text([t[0], t[1], t[2], t[3] + 1.0], n, Side::Middle, TEXT, false);
            }
            x += w;
        }
        // The page's upper edge under them, which the chosen one is a part of.
        self.fill([r[0], low, r[2] - 2.0, low + 7.0], edge);
        self.fill([r[0] + 1.0, low + 1.0, r[2] - 3.0, low + 6.0], inside);
        self.fill([one[0], one[1], one[2], low], edge);
        self.fill([one[0] + 1.0, one[1] + 1.0, one[2] - 1.0, low + 1.0], inside);
        self.text([one[0], one[1], one[2], one[3] - 1.0], &names[now], Side::Middle, TEXT, false);
        chosen.filter(|c| *c != now)
    }
    /// Rows under the heads of their columns (name and width), one of them chosen; `ticks`: each row has a tick before it.
    pub fn table(&mut self, id: Id, r: Place, columns: &[(String, f32)], rows: &[Vec<String>], ticks: Option<&[bool]>) -> Table {
        let r = at(r);
        self.fill(r, hex(0x828790));
        let inside = [r[0] + 1.0, r[1] + 1.0, r[2] - 1.0, r[3] - 1.0];
        self.fill(inside, WHITE);
        let mut x = inside[0];
        for (n, w) in columns {
            self.text([x + 7.0, inside[1], x + w - 6.0, inside[1] + HEAD], n, Side::Left, TEXT, false);
            x += w;
            self.fill([x - 1.0, inside[1], x, inside[1] + HEAD], hex(0xE5E5E5));
        }
        let (lit, _) = self.place(id, r, "");
        let (mut chosen, mut to) = self.stay.tables.get(&id).copied().unwrap_or_default();
        chosen = chosen.min(rows.len().saturating_sub(1));
        let body = [inside[0], inside[1] + HEAD, inside[2], inside[3]];
        let all = body[3] - body[1];
        let high = rows.len() as f32 * ROW;
        let most = (high - all).max(0.0);
        let mut out = Table::default();
        if lit && !self.stay.keys {
            to -= self.input.wheel * ROW * 3.0;
        }
        if self.focused(id) && self.stay.open.is_none() && !rows.is_empty() {
            // (Up and down go through the rows, and on to the next control from the last one.)
            let step = match self.input.key { Some(Key::Down) if chosen + 1 < rows.len() => 1, Some(Key::Up) if chosen > 0 => -1, _ => 0 };
            if step != 0 {
                chosen = (chosen as i32 + step) as usize;
                self.input.key = None;
            }
            to = to.clamp((chosen as f32 + 1.0) * ROW - all, chosen as f32 * ROW);
            if self.input.key == Some(Key::Ok) {
                match ticks { Some(_) => out.ticked = Some(chosen), None => out.opened = Some((chosen, 1)) }
            }
        }
        let bar = [body[2] - 17.0, body[1], body[2], body[3]];
        if most > 0.0 {
            let long = (all * all / high).max(28.0);
            let y = body[1] + (all - long) * (to / most).clamp(0.0, 1.0);
            let on = self.over(bar);
            if on && self.input.click {
                let p = self.input.pointer.unwrap().1;
                self.stay.pull = Some((id, if (y..y + long).contains(&p) { p - y } else { long / 2.0 }));
            }
            let pulled = self.stay.pull.filter(|p| p.0 == id);
            if let (Some((_, from)), Some(p)) = (pulled, self.input.pointer) {
                to = (p.1 - from - body[1]) / (all - long).max(1.0) * most;
            }
            self.fill(bar, BACK);
            let (wide, y) = (if on || pulled.is_some() { 6.0 } else { 2.0 }, body[1] + (all - long) * (to / most).clamp(0.0, 1.0));
            let mid = (bar[0] + bar[2]) / 2.0;
            self.round([mid - wide / 2.0, y + 2.0, mid + wide / 2.0, y + long - 2.0], wide / 2.0, hex(0x858585), hex(0x858585), hex(0x858585));
        }
        to = to.clamp(0.0, most);
        let clip = self.clip;
        self.clip = cut(clip, [body[0], body[1], if most > 0.0 { bar[0] } else { body[2] }, body[3]]);
        for (i, row) in rows.iter().enumerate() {
            let y = body[1] + i as f32 * ROW - to;
            if y + ROW < body[1] || y > body[3] {
                continue;
            }
            let line = [body[0], y, body[2], y + ROW];
            let over = self.over(line);
            if over && self.input.click {
                let p = self.input.pointer.unwrap();
                chosen = i;
                if ticks.is_some() && p.0 < body[0] + 22.0 {
                    out.ticked = Some(i);
                } else if self.stay.last.is_some_and(|l| (l.0, l.1) == (id, i) && l.2.elapsed().as_millis() < 500) {
                    let mut x = body[0];
                    let c = columns.iter().position(|c| { x += c.1; p.0 < x }).unwrap_or(columns.len() - 1);
                    out.opened = Some((i, c));
                    self.stay.last = None;
                } else {
                    self.stay.last = Some((id, i, Instant::now()));
                }
            }
            let mine = i == chosen;
            if mine || over {
                self.fill([line[0] + 1.0, line[1], line[2] - 1.0, line[3]], hex(if mine { 0xCCE8FF } else { 0xE5F3FF }));
            }
            let mut x = body[0];
            for (c, (_, w)) in columns.iter().enumerate() {
                let first = if c == 0 && ticks.is_some() { 24.0 } else { 7.0 };
                self.text([x + first, y, x + w - 6.0, y + ROW], row.get(c).map_or("", String::as_str), Side::Left, TEXT, false);
                x += w;
            }
            if let Some(t) = ticks {
                self.tick(body[0] + 5.0, y + ROW / 2.0, t[i], over, false);
            }
        }
        self.clip = clip;
        self.mark(id, r);
        self.stay.tables.insert(id, (chosen, to));
        out.chosen = chosen;
        out
    }
    /// A box over the page for a question: the text's part and the buttons' below it. The page under it is darker.
    pub fn sheet(&mut self, r: Place, foot: f32) {
        let (w, h) = self.size();
        self.fill([0.0, 0.0, w, h], [0.0, 0.0, 0.0, 0.25]);
        let r = at(r);
        self.round([r[0] - 1.0, r[1] - 1.0, r[2] + 1.0, r[3] + 1.0], 1.0, WHITE, hex(0x8A8A8A), hex(0x8A8A8A));
        self.fill([r[0], r[3] - foot, r[2], r[3]], BACK);
    }

    /// Ends the picture: the open list over it, and where the keys go next. Whether another picture has to follow at once.
    pub fn end(mut self) -> bool {
        if !self.input.held {
            self.stay.pull = None;
        }
        if let Some((r, values, lit, first)) = self.over.take() {
            self.clip = [0.0, 0.0, self.size().0, self.size().1];
            self.fill(r, hex(0x646464));
            self.fill([r[0] + 1.0, r[1] + 1.0, r[2] - 1.0, r[3] - 1.0], WHITE);
            let more = values.len() > SEEN;
            for (i, v) in values.iter().enumerate().skip(first).take(SEEN) {
                let y = r[1] + 1.0 + (i - first) as f32 * ENTRY;
                let e = [r[0] + 1.0, y, r[2] - if more { 18.0 } else { 1.0 }, y + ENTRY];
                if i == lit {
                    self.fill(e, hex(0x0078D7));
                }
                self.text([e[0] + 3.0, y, e[2] - 4.0, e[3]], v, Side::Left, if i == lit { WHITE } else { TEXT }, false);
            }
            if more {
                let bar = [r[2] - 18.0, r[1] + 1.0, r[2] - 1.0, r[3] - 1.0];
                self.fill(bar, BACK);
                let (from, long, all) = (first as f32 / values.len() as f32, SEEN as f32 / values.len() as f32, bar[3] - bar[1]);
                self.fill([bar[0] + 7.0, bar[1] + all * from + 2.0, bar[0] + 9.0, bar[1] + all * (from + long) - 2.0], hex(0x858585));
            }
        }
        let was = (self.stay.focus, self.stay.open.is_some());
        if self.stay.open.is_none() && self.stay.edit.is_none() && let Some(k) = self.input.key {
            self.stay.focus = next(&self.places, self.stay.focus, k);
        }
        // (A place that isn't there any more: the first one the keys find.)
        if self.stay.keys && !self.places.iter().any(|p| p.0 == self.stay.focus) {
            self.stay.focus = self.places.first().map_or(0, |p| p.0);
        }
        was != (self.stay.focus, self.stay.open.is_some()) || self.stay.pull.is_some()
    }
}

/// The place the keys come to from another.
fn next(places: &[(Id, Rect)], from: Id, k: Key) -> Id {
    let Some(i) = places.iter().position(|p| p.0 == from) else {
        return if matches!(k, Key::Up | Key::Down | Key::Left | Key::Right | Key::Next | Key::Previous) { places.first().map_or(0, |p| p.0) } else { from };
    };
    let n = places.len();
    let a = places[i].1;
    let mid = |r: Rect| ((r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0);
    let same_row = |r: &Rect| (mid(*r).1 - mid(a).1).abs() < 10.0;
    match k {
        Key::Next => places[(i + 1) % n].0,
        Key::Previous => places[(i + n - 1) % n].0,
        Key::Up | Key::Down => {
            let way = if k == Key::Down { 1.0 } else { -1.0 };
            let far = |r: &Rect| {
                let (dx, dy) = ((mid(*r).0 - mid(a).0).abs(), (mid(*r).1 - mid(a).1) * way);
                dy * 3.0 + (dx - (a[2] - a[0]) / 2.0 - (r[2] - r[0]) / 2.0).max(0.0)
            };
            places.iter().filter(|p| !same_row(&p.1) && (mid(p.1).1 - mid(a).1) * way > 0.0).min_by(|p, q| far(&p.1).total_cmp(&far(&q.1))).map_or(from, |p| p.0)
        }
        Key::Left | Key::Right => {
            let way = if k == Key::Right { 1.0 } else { -1.0 };
            let far = |r: &Rect| (mid(*r).0 - mid(a).0) * way;
            places.iter().filter(|p| same_row(&p.1) && far(&p.1) > 1.0).min_by(|p, q| far(&p.1).total_cmp(&far(&q.1))).map_or(from, |p| p.0)
        }
        _ => from,
    }
}

/// A straight line with round ends, in pixels.
fn stroke(p: &mut Paper, a: (f32, f32), b: (f32, f32), wide: f32, c: Colour, clip: Rect) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let long = dx * dx + dy * dy;
    let r = wide / 2.0;
    for y in (a.1.min(b.1) - r - 1.0).max(clip[1]).floor() as i32..=(a.1.max(b.1) + r + 1.0).min(clip[3] - 1.0).ceil() as i32 {
        for x in (a.0.min(b.0) - r - 1.0).floor() as i32..=(a.0.max(b.0) + r + 1.0).ceil() as i32 {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let t = (((px - a.0) * dx + (py - a.1) * dy) / long).clamp(0.0, 1.0);
            let d = ((px - a.0 - dx * t).powi(2) + (py - a.1 - dy * t).powi(2)).sqrt();
            p.dot(x, y, c, (r + 0.5 - d).clamp(0.0, 1.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_go_from_row_to_row() {
        let p = [(1, [0.0, 0.0, 10.0, 10.0]), (2, [100.0, 0.0, 110.0, 10.0]), (3, [100.0, 40.0, 110.0, 50.0]), (4, [0.0, 80.0, 10.0, 90.0])];
        assert_eq!((next(&p, 1, Key::Right), next(&p, 2, Key::Left), next(&p, 2, Key::Down), next(&p, 3, Key::Down), next(&p, 4, Key::Down)), (2, 1, 3, 4, 4));
        assert_eq!((next(&p, 1, Key::Up), next(&p, 4, Key::Next), next(&p, 9, Key::Down)), (1, 1, 1));
    }
}
