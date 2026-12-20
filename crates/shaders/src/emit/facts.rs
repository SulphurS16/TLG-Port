//! What is known of a program's values before it runs, from a walk over its blocks until nothing changes any more:
//! * which scalar registers hold lane masks and which numbers. On the console a mask has a bit for each lane of a wave; here each
//!   invocation is a lane by itself and keeps its own bit, so a mask read as a number would be wrong: that is an error;
//! * how far the lanes may disagree about a value (`Spread`), which decides what a branch on it means;
//! * which accesses to group memory only park a register of the lane's own there and fetch it again;
//! * which results may be written by lanes at rest as well, because nothing reads what they had there (`Facts::free`).

use super::regs;
use gcn::{Enc, Inst, OP_EXEC_LO, OP_LITERAL, OP_M0, OP_SCC, OP_VCC_LO, OP_VGPR0, sop_is_64};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ops::Range;

/// Among which lanes a value may differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Spread {
    /// The same in every lane.
    None,
    /// The same in the four lanes of a quad.
    Quad,
    Lane,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Not written yet, or a constant that is good as either.
    Any,
    Number,
    Mask,
    /// Words of a descriptor or pointer.
    Sharp,
    /// One or the other, by the way taken.
    Mixed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Scalar {
    kind: Kind,
    spread: Spread,
}
const NUMBER: Scalar = Scalar { kind: Kind::Number, spread: Spread::None };

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Vector {
    spread: Spread,
    /// 1: the upper half of "how many lanes are below this one", 2: that number, 3: four times it.
    lane: u8,
    /// Copied from a scalar register or a constant.
    copy: bool,
}
const LOADED: Vector = Vector { spread: Spread::Lane, lane: 0, copy: false };

#[derive(Clone, PartialEq)]
struct State {
    /// The scalar registers, then SCC.
    s: [Scalar; 129],
    v: [Vector; 256],
    /// Scalar registers kept in lanes of vector registers.
    kept: BTreeMap<(u16, u32), Scalar>,
    /// By pair of scalar registers: the pairs (a bit each) whose mask surely lies within this one's.
    within: [u64; 64],
}

const SCC: usize = 128;

#[derive(Default)]
pub struct Facts {
    masks: HashSet<u32>,
    branches: HashMap<u32, Spread>,
    parked: HashSet<u32>,
    free: HashSet<u32>,
    /// Instructions after which only lanes are at work that were before.
    narrows: HashSet<u32>,
    any: HashSet<u32>,
    /// Registers in a row that hold constants from the one an indexed read counts from.
    tables: HashMap<u32, u32>,
    /// By block: the scalar registers that hold lane masks when it begins.
    begins: Vec<u128>,
    pub errors: Vec<String>,
}

impl Facts {
    /// Whether the 64-bit scalar operation at `pc` is one on lane masks.
    pub fn on_masks(&self, pc: u32) -> bool {
        self.masks.contains(&pc)
    }
    /// How far lanes may disagree about the branch at `pc`.
    pub fn branch(&self, pc: u32) -> Spread {
        self.branches.get(&pc).copied().unwrap_or(Spread::Lane)
    }
    /// Whether the group memory access at `pc` is a lane's own parked register.
    pub fn parked(&self, pc: u32) -> bool {
        self.parked.contains(&pc)
    }
    /// Whether lanes at rest may write the result of `pc` too.
    pub fn free(&self, pc: u32) -> bool {
        self.free.contains(&pc)
    }
    /// Whether the compare at `pc` asks if any lane's bit is set.
    pub fn asks_all(&self, pc: u32) -> bool {
        self.any.contains(&pc)
    }
    /// How many registers the indexed read at `pc` finds filled with constants, from its first on.
    pub fn table(&self, pc: u32) -> u32 {
        self.tables.get(&pc).copied().unwrap_or(0)
    }
    /// The scalar registers (a bit each) that hold lane masks where a block begins.
    pub fn masks_at(&self, block: usize) -> u128 {
        self.begins[block]
    }
}

fn join_kind(a: Kind, b: Kind) -> Kind {
    match (a, b) {
        (Kind::Any, x) | (x, Kind::Any) => x,
        (a, b) if a == b => a,
        _ => Kind::Mixed,
    }
}
fn join(a: Scalar, b: Scalar) -> Scalar {
    Scalar { kind: join_kind(a.kind, b.kind), spread: a.spread.max(b.spread) }
}

impl State {
    /// Meets another way into the same block; whether anything changed.
    fn meet(&mut self, o: &State) -> bool {
        let before = self.clone();
        for (a, b) in self.s.iter_mut().zip(&o.s) {
            *a = join(*a, *b);
        }
        for (a, b) in self.v.iter_mut().zip(&o.v) {
            *a = Vector { spread: a.spread.max(b.spread), lane: if a.lane == b.lane { a.lane } else { 0 }, copy: a.copy && b.copy };
        }
        for (k, b) in &o.kept {
            let a = self.kept.entry(*k).or_insert(*b);
            *a = join(*a, *b);
        }
        for (a, b) in self.within.iter_mut().zip(&o.within) {
            *a &= b;
        }
        *self != before
    }
    fn exec(&self) -> Scalar {
        self.s[OP_EXEC_LO as usize]
    }
    fn scalar(&self, op: u16) -> Scalar {
        match op {
            0..=127 => self.s[op as usize],
            128 | 193 => Scalar { kind: Kind::Any, spread: Spread::None },
            OP_SCC => Scalar { kind: Kind::Number, spread: self.s[SCC].spread },
            gcn::OP_VCCZ => Scalar { kind: Kind::Number, spread: self.s[OP_VCC_LO as usize].spread },
            gcn::OP_EXECZ => Scalar { kind: Kind::Number, spread: self.exec().spread },
            _ => NUMBER,
        }
    }
    fn set(&mut self, r: u16, n: u16, x: Scalar) {
        for k in r..(r + n).min(128) {
            self.s[k as usize] = x;
            // (A new value lies within nothing known, nor anything within it: `relate` says otherwise.)
            let p = k as usize / 2;
            self.within[p] = 0;
            self.within.iter_mut().for_each(|w| *w &= !(1 << p));
        }
    }

    /// The masks a mask operand lies within, and those that lie within it, itself among both.
    fn relations(&self, op: u16) -> Relations {
        if op >= 128 {
            return Relations::default();
        }
        let p = op as usize / 2;
        let above = (0..64).filter(|&m| self.within[m] >> p & 1 != 0).fold(1 << p, |a, m| a | 1u64 << m);
        Relations { above, below: self.within[p] | 1 << p }
    }
    /// Notes what is known of the mask just written to pair `d`.
    fn relate(&mut self, d: u16, r: Relations) {
        let p = d as usize / 2;
        let others = !(1u64 << p);
        self.within[p] = r.below & others;
        for m in 0..64 {
            if r.above & others & 1 << m != 0 {
                self.within[m] |= 1 << p;
            }
        }
    }
}

/// The pairs whose masks a mask lies within, and those that lie within it.
#[derive(Clone, Copy, Default)]
struct Relations {
    above: u64,
    below: u64,
}
impl Relations {
    fn and(self, o: Relations) -> Relations {
        Relations { above: self.above | o.above, below: self.below & o.below }
    }
    fn or(self, o: Relations) -> Relations {
        Relations { above: self.above & o.above, below: self.below | o.below }
    }
    /// One of the two.
    fn either(self, o: Relations) -> Relations {
        Relations { above: self.above & o.above, below: self.below & o.below }
    }
    /// This without some of it, or with more.
    fn less(self) -> Relations {
        Relations { above: self.above, below: 0 }
    }
    fn more(self) -> Relations {
        Relations { above: 0, below: self.below }
    }
    fn within_exec(self) -> bool {
        self.above >> 63 != 0
    }
}

struct Walk<'a> {
    facts: Option<&'a mut Facts>,
}

impl Walk<'_> {
    fn note(&mut self, f: impl FnOnce(&mut Facts)) {
        if let Some(x) = self.facts.as_deref_mut() {
            f(x);
        }
    }

    /// After an instruction that writes a mask: how it lies to others, `before` it was written.
    fn relate(&mut self, s: &mut State, i: &Inst, d: u16, before: Relations) {
        if d == OP_EXEC_LO && before.within_exec() {
            self.note(|f| {
                f.narrows.insert(i.pc);
            });
        }
        s.relate(d, before);
    }

    /// A scalar source read as a number.
    fn number(&mut self, s: &State, i: &Inst, op: u16) -> Spread {
        let x = s.scalar(op);
        if !matches!(x.kind, Kind::Any | Kind::Number) {
            self.note(|f| f.errors.push(format!("{:#x}: {} reads {} as a number, which holds {:?}", i.pc, i.name(), gcn::operand_name(op, i.lit), x.kind)));
        }
        x.spread
    }

    fn step(&mut self, s: &mut State, i: &Inst) {
        match i.enc {
            Enc::Sop2 if sop_is_64(i.enc, i.op) => {
                let (a, b) = (s.scalar(i.ssrc0()), s.scalar(i.ssrc1()));
                let logic = matches!(i.op, 11 | 15 | 17 | 19 | 21 | 23 | 25 | 27 | 29);
                // (Beside a mask anything is one: a program keeps the old value for lanes at rest, rubbish the first time.)
                let kind = if a.kind == Kind::Mask || b.kind == Kind::Mask { Kind::Mask } else { join_kind(a.kind, b.kind) };
                let mut x = join(a, b);
                if logic && matches!(kind, Kind::Mask | Kind::Any) {
                    self.note(|f| {
                        f.masks.insert(i.pc);
                    });
                    x.kind = Kind::Mask;
                } else if !(i.op == 11 && kind == Kind::Sharp) {
                    self.number(s, i, i.ssrc0());
                    self.number(s, i, i.ssrc1());
                    x.kind = Kind::Number;
                }
                // (s_cselect reads SCC; it and s_bfm write none.)
                if i.op == 11 {
                    x.spread = x.spread.max(s.s[SCC].spread);
                } else if i.op != 37 {
                    s.s[SCC] = x;
                }
                let (p, q) = (s.relations(i.ssrc0()), s.relations(i.ssrc1()));
                let how = match i.op {
                    11 => p.either(q),
                    15 => p.and(q),
                    17 => p.or(q),
                    21 => p.less(),
                    23 => p.more(),
                    _ => Relations::default(),
                };
                s.set(i.sdst(), 2, x);
                self.relate(s, i, i.sdst(), how);
            }
            Enc::Sop2 => {
                // (Adding to a pointer, word by word, gives one: the program's way to its own constants.)
                let pointer = matches!(i.op, 0 | 4) && [i.ssrc0(), i.ssrc1()].iter().any(|&o| s.scalar(o).kind == Kind::Sharp);
                let mut spread = if pointer { Spread::None } else { self.number(s, i, i.ssrc0()).max(self.number(s, i, i.ssrc1())) };
                if matches!(i.op, 4 | 5 | 10) && !pointer {
                    spread = spread.max(s.s[SCC].spread);
                }
                let x = Scalar { kind: Kind::Number, spread };
                // (All but s_cselect, s_bfm and s_mul write SCC.)
                if !matches!(i.op, 10 | 36 | 38) {
                    s.s[SCC] = x;
                }
                s.set(i.sdst(), 1, if pointer { Scalar { kind: Kind::Sharp, spread } } else { x });
            }
            Enc::Sopk => {
                let d = i.sdst();
                match i.op {
                    0 => s.set(d, 1, NUMBER),
                    2 => {
                        let x = Scalar { kind: Kind::Number, spread: self.number(s, i, d).max(s.s[SCC].spread) };
                        s.set(d, 1, x);
                    }
                    3..=14 => {
                        let spread = self.number(s, i, d);
                        s.s[SCC] = Scalar { kind: Kind::Number, spread };
                    }
                    15 | 16 => {
                        let x = Scalar { kind: Kind::Number, spread: self.number(s, i, d) };
                        s.set(d, 1, x);
                        if i.op == 15 {
                            s.s[SCC] = x;
                        }
                    }
                    _ => {}
                }
            }
            Enc::Sop1 => self.sop1(s, i),
            Enc::Sopc => {
                let spread = self.number(s, i, i.ssrc0()).max(self.number(s, i, i.ssrc1()));
                s.s[SCC] = Scalar { kind: Kind::Number, spread };
            }
            Enc::Sopp if (4..=9).contains(&i.op) => {
                let x = match i.op {
                    4 | 5 => s.s[SCC],
                    6 | 7 => s.s[OP_VCC_LO as usize],
                    _ => s.exec(),
                };
                if i.op >= 6 && !matches!(x.kind, Kind::Mask | Kind::Any) {
                    self.note(|f| f.errors.push(format!("{:#x}: {} on a {:?}", i.pc, i.name(), x.kind)));
                }
                self.note(|f| {
                    f.branches.insert(i.pc, x.spread);
                });
            }
            Enc::Smrd if i.op < 13 => {
                let spread = if i.smrd_const_offset().is_none() { self.number(s, i, i.smrd_offset() as u16) } else { Spread::None };
                let n = 1u16 << (i.op & 7).min(4);
                // (Whole descriptors. A buffer's third word says how many elements it has.)
                let kind = if i.op < 8 && n >= 4 { Kind::Sharp } else { Kind::Number };
                s.set(i.sdst(), n, Scalar { kind, spread });
                if i.op == 2 {
                    s.set(i.sdst() + 2, 1, Scalar { kind: Kind::Number, spread });
                }
            }
            Enc::Vopc | Enc::Vop1 | Enc::Vop2 | Enc::Vop3 => self.vector(s, i),
            Enc::Ds => {
                if !i.ds_gds() && i.op != 53 && s.v[i.ds_addr() as usize].lane == 3 {
                    self.note(|f| {
                        f.parked.insert(i.pc);
                    });
                }
                self.loaded(s, i);
            }
            _ => self.loaded(s, i),
        }
    }

    fn loaded(&mut self, s: &mut State, i: &Inst) {
        if let Some((d, n)) = regs::written(i) {
            for k in d..(d + n).min(256) {
                s.v[k as usize] = LOADED;
            }
        }
    }

    fn sop1(&mut self, s: &mut State, i: &Inst) {
        let (d, a) = (i.sdst(), i.ssrc0());
        match i.op {
            3 => {
                let x = s.scalar(a);
                s.set(d, 1, x);
            }
            4 => {
                let (x, y) = if a < 127 { (s.scalar(a), s.scalar(a + 1)) } else { (s.scalar(a), s.scalar(a)) };
                let how = s.relations(a);
                s.set(d, 1, x);
                s.set(d + 1, 1, y);
                self.relate(s, i, d, how);
            }
            8 | 10 => {
                let mut x = s.scalar(a);
                if matches!(x.kind, Kind::Mask | Kind::Any) {
                    self.note(|f| {
                        f.masks.insert(i.pc);
                    });
                    x.kind = Kind::Mask;
                    if i.op == 10 {
                        x.spread = x.spread.min(Spread::Quad);
                    }
                } else {
                    self.number(s, i, a);
                }
                s.s[SCC] = x;
                let how = if i.op == 10 { s.relations(a).more() } else { Relations::default() };
                s.set(d, 2, x);
                self.relate(s, i, d, how);
            }
            31 => s.set(d, 2, Scalar { kind: Kind::Sharp, spread: Spread::None }),
            // (The call of the fetch program: its results are in their registers from the start.)
            33 => {}
            36..=43 => {
                let x = s.scalar(a);
                if !matches!(x.kind, Kind::Mask | Kind::Any) {
                    self.note(|f| f.errors.push(format!("{:#x}: {} of a {:?}", i.pc, i.name(), x.kind)));
                }
                let old = s.exec();
                let new = Scalar { kind: Kind::Mask, spread: old.spread.max(x.spread) };
                let (whole, p) = (s.relations(OP_EXEC_LO), s.relations(a));
                let how = match i.op {
                    36 => p.and(whole),
                    37 => p.or(whole),
                    39 => p.less(),
                    _ => Relations::default(),
                };
                // (The source may be where the old EXEC goes: what is said of it then is said of something gone.)
                let gone = !(1u64 << (d / 2));
                s.set(d, 2, old);
                s.relate(d, whole);
                let mut how = Relations { above: how.above & gone, below: how.below & gone };
                if i.op == 36 {
                    how.above |= 1 << (d / 2);
                }
                s.set(OP_EXEC_LO, 2, new);
                self.relate(s, i, OP_EXEC_LO, how);
                s.s[SCC] = new;
            }
            _ => {
                let wide = sop_is_64(i.enc, i.op);
                let mut x = Scalar { kind: Kind::Number, spread: self.number(s, i, a) };
                if matches!(i.op, 5 | 6) {
                    x.spread = x.spread.max(s.s[SCC].spread).max(s.scalar(d).spread);
                }
                if matches!(i.op, 7 | 13..=16 | 52) {
                    s.s[SCC] = x;
                }
                s.set(d, 1 + wide as u16, x);
            }
        }
    }

    fn vector(&mut self, s: &mut State, i: &Inst) {
        let op = i.vop3_equiv().unwrap_or(0);
        let exec = s.exec();
        // Scalar registers kept in lanes.
        if let Some((write, g, lane)) = i.const_lane_op() {
            if write {
                let x = s.scalar(i.src(0));
                s.kept.insert((g, lane), x);
            } else {
                let x = s.kept.get(&(g, lane)).copied().unwrap_or(Scalar { kind: Kind::Mixed, spread: Spread::Lane });
                s.set(i.vdst(), 1, x);
            }
            return;
        }
        let compare = op < 0x100;
        let asks = compare && matches!(op >> 4, 0xA | 0xB | 0xE | 0xF) && i.src(0) < OP_VGPR0 && s.scalar(i.src(0)).kind == Kind::Mask;
        if asks {
            if i.src(1) == 128 && matches!(op & 15, 2 | 5) {
                self.note(|f| {
                    f.any.insert(i.pc);
                });
            } else {
                self.note(|f| f.errors.push(format!("{:#x}: {} of a lane mask", i.pc, i.name())));
            }
        }
        let mut spread = Spread::None;
        if !asks {
            for k in 0..regs::sources(i) {
                let o = i.src(k);
                let mask = match op {
                    0x100 | 0x128..=0x12A => k == 2,
                    // (How many lanes of a mask are below this one.)
                    0x123 | 0x124 => k == 0,
                    _ => false,
                };
                spread = spread.max(if o >= OP_VGPR0 {
                    s.v[(o - OP_VGPR0) as usize].spread
                } else if mask || o == OP_LITERAL {
                    s.scalar(o).spread
                } else {
                    self.number(s, i, o)
                });
            }
            // (The short forms take their mask from VCC; multiply and accumulate reads what it writes.)
            if matches!((i.enc, i.op), (Enc::Vop2, 0 | 40..=42)) {
                spread = spread.max(s.scalar(OP_VCC_LO).spread);
            }
            if matches!(op, 0x106 | 0x11F) {
                spread = spread.max(s.v[i.vdst() as usize].spread);
            }
        }
        let mask = Scalar { kind: Kind::Mask, spread: spread.max(exec.spread) };
        if compare {
            // (Lanes at rest say no.)
            let how = s.relations(OP_EXEC_LO).less();
            let d = if i.enc == Enc::Vop3 { i.vdst() } else { i.vopc_sdst() };
            s.set(d, 2, mask);
            self.relate(s, i, d, how);
            if op >> 4 & 1 == 1 {
                let how = s.relations(d);
                s.set(OP_EXEC_LO, 2, mask);
                self.relate(s, i, OP_EXEC_LO, Relations { above: how.above | 1 << 63, ..how });
            }
            return;
        }
        // Carries.
        match i.enc {
            Enc::Vop2 if (37..=42).contains(&i.op) => s.set(OP_VCC_LO, 2, mask),
            Enc::Vop3 if i.is_vop3b() => s.set(i.sdst(), 2, mask),
            _ => {}
        }
        if op == 0x182 {
            let x = Scalar { kind: Kind::Number, spread };
            s.set(i.vdst(), 1, x);
            return;
        }
        if op == 0x1C3 {
            self.number(s, i, OP_M0);
            spread = Spread::Lane;
            // (A table of constants is as long as the run of registers filled with such; others say it by their index.)
            let first = i.src(0).saturating_sub(OP_VGPR0) as usize;
            let run = s.v[first..].iter().take_while(|v| v.copy).count() as u32;
            self.note(|f| {
                f.tables.insert(i.pc, run);
            });
        }
        let all = |k: usize| i.src(k) == 193 || i.src(k) == OP_LITERAL && i.lit == Some(u32::MAX);
        let of = |s: &State, k: usize| if i.src(k) >= OP_VGPR0 { s.v[(i.src(k) - OP_VGPR0) as usize].lane } else { 0 };
        let lane = match op {
            0x124 if all(0) && i.src(1) == 128 => 1,
            0x123 if all(0) && of(s, 1) == 1 => 2,
            0x11A if i.src(0) == 130 && of(s, 1) == 2 => 3,
            0x181 => of(s, 0),
            _ => 0,
        };
        if lane == 0 {
            // (Anything but the way to a parked register.)
            let counts = matches!(op, 0x123 | 0x124) && all(0);
            if counts || (0..regs::sources(i)).any(|k| of(s, k) != 0) {
                self.note(|f| f.errors.push(format!("{:#x}: {} of the lane's number, which is here only followed to parked registers", i.pc, i.name())));
            }
        }
        if let Some((d, n)) = regs::written(i) {
            for k in d..(d + n).min(256) {
                let copy = op == 0x181 && i.src(0) < OP_VGPR0;
                s.v[k as usize] = Vector { spread: if exec.spread == Spread::None { spread } else { Spread::Lane }, lane, copy };
            }
        }
    }
}

/// Where each block leads, by the ranges of its instructions. A conditional branch: where it goes when taken, then the next.
pub fn successors(code: &[Inst], ranges: &[Range<usize>]) -> Vec<Vec<usize>> {
    let at: HashMap<u32, usize> = ranges.iter().enumerate().filter(|(_, r)| !r.is_empty()).map(|(b, r)| (code[r.start].pc, b)).collect();
    let mut out = Vec::with_capacity(ranges.len());
    for (b, r) in ranges.iter().enumerate() {
        let mut v = Vec::new();
        match r.clone().map(|k| &code[k]).find(|i| i.is_endpgm() || i.branch_target().is_some()) {
            Some(i) if i.is_endpgm() => {}
            Some(i) => {
                v.extend(i.branch_target().and_then(|t| at.get(&t).copied()));
                if i.op != 2 && b + 1 < ranges.len() {
                    v.push(b + 1);
                }
            }
            None if b + 1 < ranges.len() => v.push(b + 1),
            None => {}
        }
        out.push(v);
    }
    out
}

/// The instructions of a block that run: those after a branch or the program's end don't.
fn body(code: &[Inst], r: &Range<usize>) -> Range<usize> {
    let end = r.clone().find(|&k| code[k].is_endpgm() || code[k].branch_target().is_some()).map_or(r.end, |k| k + 1);
    r.start..end
}

/// `sharps`: how many of the first scalar registers hold descriptors and pointers from the start; `numbers`: the registers (some
/// of those too) that hold numbers then, the same for all lanes.
pub fn find(code: &[Inst], ranges: &[Range<usize>], sharps: u16, numbers: &[u16]) -> Facts {
    let next = successors(code, ranges);
    let mut start = State { s: [Scalar { kind: Kind::Any, spread: Spread::None }; 129], v: [LOADED; 256], kept: BTreeMap::new(), within: [0; 64] };
    start.set(0, sharps, Scalar { kind: Kind::Sharp, spread: Spread::None });
    for &r in numbers {
        start.set(r, 1, NUMBER);
    }
    start.set(OP_EXEC_LO, 2, Scalar { kind: Kind::Mask, spread: Spread::None });
    let mut entry: Vec<Option<State>> = vec![None; ranges.len()];
    entry[0] = Some(start);
    let mut work = vec![0];
    while let Some(b) = work.pop() {
        let mut s = entry[b].clone().expect("a block on the list was reached");
        let mut w = Walk { facts: None };
        for k in body(code, &ranges[b]) {
            w.step(&mut s, &code[k]);
        }
        for &n in &next[b] {
            let changed = match &mut entry[n] {
                Some(e) => e.meet(&s),
                e => {
                    *e = Some(s.clone());
                    true
                }
            };
            if changed && !work.contains(&n) {
                work.push(n);
            }
        }
    }
    let mut facts = Facts::default();
    for (b, r) in ranges.iter().enumerate() {
        let mask = |s: &State| (0..128).filter(|&k| s.s[k].kind == Kind::Mask).fold(0, |m, k| m | 1 << k);
        facts.begins.push(entry[b].as_ref().map_or(0, mask));
        let Some(mut s) = entry[b].clone() else { continue };
        let mut w = Walk { facts: Some(&mut facts) };
        for k in body(code, r) {
            w.step(&mut s, &code[k]);
        }
    }
    free_writes(code, ranges, &next, &mut facts);
    facts
}

/// Whether a program reads scalar register `r` as it was at the start.
pub fn reads_first(code: &[Inst], ranges: &[Range<usize>], r: u32) -> bool {
    let next = successors(code, ranges);
    let (mut seen, mut work) = (vec![false; ranges.len()], vec![0]);
    while let Some(b) = work.pop() {
        if std::mem::replace(&mut seen[b], true) {
            continue;
        }
        let mut over = false;
        for i in body(code, &ranges[b]).map(|k| &code[k]) {
            let mut reads = false;
            regs::scalar_read(i, &mut |d, n| reads |= (d..d + n).contains(&r));
            if reads {
                return true;
            }
            if regs::scalar_written(i).is_some_and(|(d, n)| (d..d + n).contains(&r)) {
                over = true;
                break;
            }
        }
        if !over {
            work.extend(&next[b]);
        }
    }
    false
}

/// A set of vector registers.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct Set([u128; 2]);
impl Set {
    fn run(first: u32, n: u32) -> Set {
        let mut s = Set::default();
        for k in first..(first + n).min(256) {
            s.0[k as usize >> 7] |= 1 << (k & 127);
        }
        s
    }
    fn or(self, o: Set) -> Set {
        Set([self.0[0] | o.0[0], self.0[1] | o.0[1]])
    }
    fn without(self, o: Set) -> Set {
        Set([self.0[0] & !o.0[0], self.0[1] & !o.0[1]])
    }
    fn meets(self, o: Set) -> bool {
        self.0[0] & o.0[0] != 0 || self.0[1] & o.0[1] != 0
    }
}

/// The vector registers still read from a place on: by the lanes now at work, and by those now at rest.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
struct Live {
    work: Set,
    rest: Set,
}

impl Live {
    fn or(self, o: Live) -> Live {
        Live { work: self.work.or(o.work), rest: self.rest.or(o.rest) }
    }
    /// From after an instruction to before it; whether nobody misses, in the lanes at rest, what it would overwrite there.
    fn back(&mut self, i: &Inst, narrows: &HashSet<u32>) -> bool {
        let w = regs::written(i).map_or(Set::default(), |(d, n)| Set::run(d, n));
        let mut r = Set::default();
        regs::read(i, &mut |d, n| r = r.or(Set::run(d, n)));
        let free = !self.rest.meets(w);
        if regs::writes_exec(i) {
            // (Who is at work behind it may have been either before; who was at rest stays so if it only sends lanes to rest.)
            let all = self.work.or(self.rest);
            *self = Live { work: all, rest: if narrows.contains(&i.pc) { self.rest } else { all } };
        } else {
            self.work = self.work.without(w);
        }
        self.work = self.work.or(r);
        free
    }
}

/// The instructions whose results nobody misses in the lanes at rest: the hardware leaves their registers alone, but nothing
/// reads those before they are written anew. Writing them in every lane saves choosing between old and new.
fn free_writes(code: &[Inst], ranges: &[Range<usize>], next: &[Vec<usize>], facts: &mut Facts) {
    let mut entry = vec![Live::default(); ranges.len()];
    let exit = |entry: &[Live], b: usize| next[b].iter().fold(Live::default(), |l, &n| l.or(entry[n]));
    loop {
        let mut changed = false;
        for b in (0..ranges.len()).rev() {
            let mut l = exit(&entry, b);
            for k in body(code, &ranges[b]).rev() {
                l.back(&code[k], &facts.narrows);
            }
            changed |= l != entry[b];
            entry[b] = l;
        }
        if !changed {
            break;
        }
    }
    for b in 0..ranges.len() {
        let mut l = exit(&entry, b);
        for k in body(code, &ranges[b]).rev() {
            if l.back(&code[k], &facts.narrows) {
                facts.free.insert(code[k].pc);
            }
        }
    }
}
