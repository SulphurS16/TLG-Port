//! GCN machine code to SPIR-V, one program at a time.
//!
//! Each SPIR-V invocation is one lane of the console's waves, as a wave of one: scalar registers are copies of its own (what
//! feeds them is the same for all lanes, so they agree), and EXEC, VCC and the other lane masks are one yes or no. What a lane
//! does never depends on which others share its wave, the console's compiler sees to that; the few places where lanes do look
//! at each other (group memory, quads, "does any lane") are in `lanes`.
//!
//! Registers are no variables here: the translation follows each one's value through the program, with a phi where ways meet.
//! Values keep their type (a number's bits, a float, a yes or no) until something wants them otherwise, and what nothing uses
//! is dropped at the end (`prune`).
//!
//! The arithmetic is this port's first translator's (`gcn::translate`), right in every area of the game for months.

mod alu;
mod cfg;
mod facts;
mod images;
mod lanes;
mod memory;
mod prune;
mod regs;
mod stage;
#[cfg(test)]
mod tests;

use crate::program::{Program, Stage, register};
use crate::slots::{self, Slot};
use crate::{Num, Options, Shader, Tests};
use gcn::analysis::{Plan, analyze};
use gcn::{Enc, Inst, OP_EXEC_LO, OP_LITERAL, OP_SCC, OP_VGPR0};
use lanes::Access;
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, InsertPoint, Instruction, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, ExecutionMode, ExecutionModel, GlslStd450Op as GL, Op, StorageClass, Word};
use std::collections::{BTreeMap, HashMap, HashSet};

pub(crate) type R<T> = Result<T, String>;

pub(crate) struct Types {
    pub b: Word,
    pub u: Word,
    pub i: Word,
    pub f: Word,
    pub v2f: Word,
    pub v3f: Word,
    pub v4f: Word,
    pub v3u: Word,
    pub v4u: Word,
    pub v2i: Word,
    pub v3i: Word,
    pub v4i: Word,
}

/// Where a register's value is kept apart from the registers themselves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Place {
    /// A scalar register in a lane of a vector register (`v_writelane`).
    Lane(u32, u32),
    /// A register of the lane's own in group memory, by its offset.
    Parked(u32),
}

/// A register, wherever it is kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Register {
    S(u32),
    V(u32),
    Scc,
    Kept(Place),
    /// How many votes the group has held, modulo three (`lanes`).
    Turn,
}

/// The registers' values at one place of the program. 0: nothing was written there yet.
#[derive(Clone)]
pub(crate) struct Registers {
    s: [Word; 128],
    v: [Word; 256],
    scc: Word,
    kept: BTreeMap<Place, Word>,
    turn: Word,
    /// What the group's lanes did with their memory since they last waited for each other.
    pub open: Access,
}

/// A block several ways lead to, each with the registers as it leaves them.
pub(crate) struct Join {
    pub label: Word,
    pub ways: Vec<(Word, Registers)>,
}

/// A loop's first block: the registers the loop writes, each with its phi and the value from before.
struct Head {
    label: Word,
    from: Word,
    phis: Vec<(Register, Word, Word)>,
}

/// What a value is worked out from.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    op: u32,
    ty: Word,
    args: [Word; 4],
}
/// Marks the operations of GLSL.std.450 in a key.
const EXTENDED: u32 = 1 << 16;

pub(crate) struct T<'a> {
    pub b: Builder,
    pub t: Types,
    glsl: Word,
    pub p: &'a Program,
    pub o: &'a Options,
    pub plan: &'a Plan,
    pub map: &'a slots::Map,
    pub facts: &'a facts::Facts,
    pub ways: &'a [lanes::Way],
    /// The registers here, and the block this is.
    pub r: Registers,
    pub block: Word,
    /// Blocks by their labels.
    places: HashMap<Word, usize>,
    /// The instruction being translated.
    pub pc: u32,
    /// The type of each value.
    types: Vec<Word>,
    constants: HashMap<(Word, u32), Word>,
    known: HashMap<Word, u32>,
    /// The largest number a value can be, and how many of its lowest bits are surely 0, where something is known of them.
    most: HashMap<Word, u32>,
    zeros: HashMap<Word, u32>,
    /// Floats that surely fit a half.
    pub small: HashSet<Word>,
    /// Pairs of floats packed into halves: the two.
    pub halves: HashMap<Word, [Word; 2]>,
    /// Values worked out so far that hold here, by what they come from, in the order they were made.
    made: HashMap<Key, Word>,
    order: Vec<Key>,
    /// What made a value, for the few operations something asks about.
    source: HashMap<Word, (Op, Word, Word)>,
    pub memory: memory::Memory,
    pub images: images::Images,
    pub stage: stage::Interface,
    pub lanes: lanes::Lanes,
    pub warnings: Vec<String>,
}

/// The builder only fails outside a function or block, which would be a fault of ours.
pub(crate) fn must<X, E: std::fmt::Debug>(r: Result<X, E>) -> X {
    r.expect("inside a block of the program")
}

impl Registers {
    pub fn get(&self, r: Register) -> Word {
        match r {
            Register::S(k) => self.s[k as usize],
            Register::V(k) => self.v[k as usize],
            Register::Scc => self.scc,
            Register::Kept(p) => self.kept.get(&p).copied().unwrap_or(0),
            Register::Turn => self.turn,
        }
    }
    pub fn put(&mut self, r: Register, v: Word) {
        match r {
            Register::S(k) => self.s[k as usize] = v,
            Register::V(k) => self.v[k as usize] = v,
            Register::Scc => self.scc = v,
            Register::Kept(p) => {
                self.kept.insert(p, v);
            }
            Register::Turn => self.turn = v,
        }
    }
}

// ---------------------------------------------------------------------------
// Values

impl T<'_> {
    pub fn pixel(&self) -> bool {
        self.p.stage == Stage::Pixel
    }
    pub fn compute(&self) -> bool {
        self.p.stage == Stage::Compute
    }

    pub fn type_of(&self, v: Word) -> Word {
        self.types.get(v as usize).copied().unwrap_or(0)
    }
    pub fn typed(&mut self, v: Word, ty: Word) -> Word {
        if self.types.len() <= v as usize {
            self.types.resize(v as usize + 64, 0);
        }
        self.types[v as usize] = ty;
        v
    }

    fn constant(&mut self, ty: Word, bits: u32) -> Word {
        if let Some(&w) = self.constants.get(&(ty, bits)) {
            return w;
        }
        let w = if ty != self.t.b {
            self.b.constant_bit32(ty, bits)
        } else if bits != 0 {
            self.b.constant_true(ty)
        } else {
            self.b.constant_false(ty)
        };
        self.constants.insert((ty, bits), w);
        self.known.insert(w, bits);
        self.typed(w, ty)
    }
    pub fn u(&mut self, v: u32) -> Word {
        self.constant(self.t.u, v)
    }
    pub fn i(&mut self, v: i32) -> Word {
        self.constant(self.t.i, v as u32)
    }
    pub fn f(&mut self, v: f32) -> Word {
        self.constant(self.t.f, v.to_bits())
    }
    pub fn bool(&mut self, v: bool) -> Word {
        self.constant(self.t.b, v as u32)
    }

    /// The bits of a value that is a constant.
    pub fn known(&self, v: Word) -> Option<u32> {
        self.known.get(&v).copied()
    }
    /// The largest number a value can be.
    pub fn most(&self, v: Word) -> u32 {
        self.known(v).or_else(|| self.most.get(&v).copied()).unwrap_or(u32::MAX)
    }
    pub fn at_most(&mut self, v: Word, k: u32) {
        self.most.insert(v, k);
    }
    /// How many of a number's lowest bits are surely 0.
    pub fn zeros(&self, v: Word) -> u32 {
        self.known(v).map(|k| k.trailing_zeros()).or_else(|| self.zeros.get(&v).copied()).unwrap_or(0)
    }

    /// Adds an instruction to the block; its result, if it has one.
    pub fn push(&mut self, op: Op, ty: Option<Word>, operands: Vec<Operand>) -> Word {
        let id = ty.map(|_| self.b.id());
        must(self.b.insert_into_block(InsertPoint::End, Instruction::new(op, ty, id, operands)));
        match (id, ty) {
            (Some(id), Some(ty)) => self.typed(id, ty),
            _ => 0,
        }
    }

    fn once(&mut self, key: Key, make: impl FnOnce(&mut Self) -> Word) -> Word {
        if let Some(&v) = self.made.get(&key) {
            return v;
        }
        let v = make(self);
        self.made.insert(key, v);
        self.order.push(key);
        v
    }
    /// A place in the order of values made: `forget_after` drops those made since, which hold only where they were made.
    fn mark(&self) -> usize {
        self.order.len()
    }
    fn forget_after(&mut self, mark: usize) {
        for k in self.order.drain(mark..) {
            self.made.remove(&k);
        }
    }

    /// The result of an operation that always gives the same for the same arguments: worked out once where it holds.
    pub fn make(&mut self, ty: Word, op: Op, args: &[Word]) -> Word {
        if let Some(v) = self.simple(op, args) {
            return v;
        }
        let mut key = Key { op: op as u32, ty, args: [0; 4] };
        key.args[..args.len()].copy_from_slice(args);
        self.once(key, |tr| {
            let v = tr.push(op, Some(ty), args.iter().map(|&a| Operand::IdRef(a)).collect());
            if matches!(op, Op::Bitcast | Op::LogicalNot | Op::LogicalAnd) {
                tr.source.insert(v, (op, args[0], args.get(1).copied().unwrap_or(0)));
            }
            tr.learn(op, args, v);
            v
        })
    }

    /// The same for an operation of GLSL.std.450.
    pub fn glsl(&mut self, ty: Word, op: GL, args: &[Word]) -> Word {
        if let (GL::UMin | GL::UMax, &[a, b]) = (op, args) {
            if let (Some(x), Some(y)) = (self.known(a), self.known(b)) {
                return self.u(if op == GL::UMin { x.min(y) } else { x.max(y) });
            }
            if op == GL::UMin && self.known(b).is_some_and(|b| self.most(a) <= b) {
                return a;
            }
        }
        let mut key = Key { op: op as u32 | EXTENDED, ty, args: [0; 4] };
        key.args[..args.len()].copy_from_slice(args);
        self.once(key, |tr| {
            let mut operands = vec![Operand::IdRef(tr.glsl), Operand::LiteralExtInstInteger(op as u32)];
            operands.extend(args.iter().map(|&a| Operand::IdRef(a)));
            let v = tr.push(Op::ExtInst, Some(ty), operands);
            if op == GL::UMin {
                let k = tr.most(args[0]).min(tr.most(args[1]));
                tr.at_most(v, k);
            }
            v
        })
    }

    /// Part `k` of a vector or structure.
    pub fn part(&mut self, ty: Word, whole: Word, k: u32) -> Word {
        self.once(Key { op: Op::CompositeExtract as u32, ty, args: [whole, k, 0, 0] }, |tr| tr.push(Op::CompositeExtract, Some(ty), vec![Operand::IdRef(whole), Operand::LiteralBit32(k)]))
    }

    /// Loads memory nothing changes while the program runs.
    pub fn load_once(&mut self, ty: Word, at: Word) -> Word {
        self.make(ty, Op::Load, &[at])
    }

    /// What needs no instruction: constants, and what leaves a value as it is.
    fn simple(&mut self, op: Op, args: &[Word]) -> Option<Word> {
        let (a, b) = (args[0], args.get(1).copied().unwrap_or(0));
        let (x, y) = (self.known(a), self.known(b));
        Some(match (op, x, y) {
            (Op::IAdd, Some(x), Some(y)) => self.u(x.wrapping_add(y)),
            (Op::ISub, Some(x), Some(y)) => self.u(x.wrapping_sub(y)),
            (Op::IMul, Some(x), Some(y)) => self.u(x.wrapping_mul(y)),
            (Op::BitwiseAnd, Some(x), Some(y)) => self.u(x & y),
            (Op::BitwiseOr, Some(x), Some(y)) => self.u(x | y),
            (Op::BitwiseXor, Some(x), Some(y)) => self.u(x ^ y),
            (Op::Not, Some(x), _) => self.u(!x),
            (Op::ShiftLeftLogical, Some(x), Some(y)) if y < 32 => self.u(x << y),
            (Op::ShiftRightLogical, Some(x), Some(y)) if y < 32 => self.u(x >> y),
            (Op::BitFieldUExtract, Some(x), Some(at)) => {
                let w = self.known(args[2])?;
                self.u(if w >= 32 { x } else { x.checked_shr(at).unwrap_or(0) & ((1 << w) - 1) })
            }
            (Op::IEqual, Some(x), Some(y)) => self.bool(x == y),
            (Op::INotEqual, Some(x), Some(y)) => self.bool(x != y),
            (Op::ULessThan, Some(x), Some(y)) => self.bool(x < y),
            (Op::ULessThan, _, Some(y)) if self.most(a) < y => self.bool(true),
            (Op::UGreaterThan, _, Some(y)) if self.most(a) <= y => self.bool(false),
            (Op::IAdd | Op::BitwiseOr | Op::BitwiseXor | Op::ISub | Op::ShiftLeftLogical | Op::ShiftRightLogical, _, Some(0)) => a,
            (Op::IAdd | Op::BitwiseOr | Op::BitwiseXor, Some(0), _) => b,
            (Op::IMul, _, Some(1)) | (Op::BitwiseAnd, _, Some(u32::MAX)) => a,
            (Op::IMul, Some(1), _) | (Op::BitwiseAnd, Some(u32::MAX), _) => b,
            (Op::IMul | Op::BitwiseAnd, _, Some(0)) => b,
            (Op::IMul | Op::BitwiseAnd, Some(0), _) => a,
            // (A mask that takes nothing away.)
            (Op::BitwiseAnd, _, Some(y)) if y.trailing_ones() > 0 && y & y.wrapping_add(1) == 0 && self.most(a) <= y => a,
            (Op::LogicalNot, Some(x), _) => self.bool(x == 0),
            (Op::LogicalNot, None, _) => match self.source.get(&a) {
                Some(&(Op::LogicalNot, from, _)) => from,
                _ => return None,
            },
            (Op::LogicalAnd, Some(x), _) => return Some(if x != 0 { b } else { a }),
            (Op::LogicalAnd, _, Some(y)) => return Some(if y != 0 { a } else { b }),
            (Op::LogicalOr, Some(x), _) => return Some(if x != 0 { a } else { b }),
            (Op::LogicalOr, _, Some(y)) => return Some(if y != 0 { b } else { a }),
            (Op::LogicalAnd | Op::LogicalOr, ..) if a == b => a,
            (Op::LogicalAnd, ..) => match (self.source.get(&a), self.source.get(&b)) {
                // (x and y) and y
                (Some(&(Op::LogicalAnd, p, q)), _) if p == b || q == b => a,
                (_, Some(&(Op::LogicalAnd, p, q))) if p == a || q == a => b,
                _ => return None,
            },
            (Op::Select, Some(x), _) => return Some(if x != 0 { b } else { args[2] }),
            (Op::Select, ..) if b == args[2] => b,
            _ => return None,
        })
    }

    /// Notes the bounds of a new number.
    fn learn(&mut self, op: Op, args: &[Word], v: Word) {
        let m = |k: usize| self.most(args[k]);
        let k = |k: usize| args.get(k).and_then(|&a| self.known(a));
        let most = match op {
            Op::BitwiseAnd => m(0).min(m(1)),
            Op::BitwiseOr | Op::BitwiseXor => u32::MAX.checked_shr((m(0) | m(1)).leading_zeros()).unwrap_or(0),
            Op::IAdd => m(0).saturating_add(m(1)),
            Op::IMul => m(0).saturating_mul(m(1)),
            Op::ShiftRightLogical => k(1).map_or(m(0), |s| m(0) >> (s & 31)),
            Op::ShiftLeftLogical => k(1).filter(|&s| s < 32 && m(0).leading_zeros() >= s).map_or(u32::MAX, |s| m(0) << s),
            Op::BitFieldUExtract => k(2).filter(|&w| w < 32).map_or(u32::MAX, |w| (1 << w) - 1),
            Op::Select => m(1).max(m(2)),
            _ => return,
        };
        let z = |k: usize| self.zeros(args[k]);
        let zeros = match op {
            Op::BitwiseAnd => z(0).max(z(1)),
            Op::BitwiseOr | Op::BitwiseXor | Op::IAdd => z(0).min(z(1)),
            Op::IMul => (z(0) + z(1)).min(32),
            Op::ShiftLeftLogical => k(1).map_or(z(0), |s| (z(0) + s).min(32)),
            Op::Select => z(1).min(z(2)),
            _ => 0,
        };
        if most != u32::MAX {
            self.most.insert(v, most);
        }
        if zeros != 0 {
            self.zeros.insert(v, zeros);
        }
    }

    // Types: the same bits seen as another.

    /// A constant seen as another type.
    fn constant_as(&mut self, v: Word, ty: Word) -> Option<Word> {
        let bits = self.known(v)?;
        let from = self.type_of(v);
        Some(match (from == self.t.b, ty == self.t.b) {
            (false, false) | (true, true) => self.constant(ty, bits),
            // (A mask as bits: all of them, or none.)
            (true, false) => self.constant(ty, if bits != 0 { u32::MAX } else { 0 }),
            (false, true) => self.constant(ty, bits & 1),
        })
    }
    pub fn seen_as(&mut self, v: Word, ty: Word) -> Word {
        let from = self.type_of(v);
        if from == ty {
            return v;
        }
        if let Some(k) = self.constant_as(v, ty) {
            return k;
        }
        if from == self.t.b {
            let (all, none) = (self.u(u32::MAX), self.u(0));
            let n = self.make(self.t.u, Op::Select, &[v, all, none]);
            return self.seen_as(n, ty);
        }
        if ty == self.t.b {
            let (n, one, zero) = (self.seen_as(v, self.t.u), self.u(1), self.u(0));
            let bit = self.make(self.t.u, Op::BitwiseAnd, &[n, one]);
            return self.make(ty, Op::INotEqual, &[bit, zero]);
        }
        match self.source.get(&v) {
            Some(&(Op::Bitcast, w, _)) if self.type_of(w) == ty => w,
            _ => self.make(ty, Op::Bitcast, &[v]),
        }
    }
    pub fn as_u(&mut self, v: Word) -> Word {
        self.seen_as(v, self.t.u)
    }
    pub fn as_i(&mut self, v: Word) -> Word {
        self.seen_as(v, self.t.i)
    }
    pub fn as_f(&mut self, v: Word) -> Word {
        self.seen_as(v, self.t.f)
    }
    pub fn as_bool(&mut self, v: Word) -> Word {
        // (What a mask is mixed with may be anything the first time: no lane reads that part.)
        if self.stage.is_absent(v) { self.bool(false) } else { self.seen_as(v, self.t.b) }
    }

    // Shorthands.

    pub fn op2(&mut self, op: Op, a: Word, b: Word) -> Word {
        self.make(self.t.u, op, &[a, b])
    }
    pub fn add(&mut self, a: Word, b: Word) -> Word {
        self.op2(Op::IAdd, a, b)
    }
    pub fn and(&mut self, a: Word, b: Word) -> Word {
        self.op2(Op::BitwiseAnd, a, b)
    }
    pub fn add_k(&mut self, a: Word, k: u32) -> Word {
        let k = self.u(k);
        self.add(a, k)
    }
    pub fn and_k(&mut self, a: Word, k: u32) -> Word {
        let k = self.u(k);
        self.and(a, k)
    }
    pub fn mul_k(&mut self, a: Word, k: u32) -> Word {
        if k.is_power_of_two() {
            let s = self.u(k.trailing_zeros());
            return self.op2(Op::ShiftLeftLogical, a, s);
        }
        let k = self.u(k);
        self.op2(Op::IMul, a, k)
    }
    pub fn shr_k(&mut self, a: Word, k: u32) -> Word {
        let k = self.u(k);
        self.op2(Op::ShiftRightLogical, a, k)
    }
    pub fn float2(&mut self, op: Op, a: Word, b: Word) -> Word {
        self.make(self.t.f, op, &[a, b])
    }
    pub fn both(&mut self, a: Word, b: Word) -> Word {
        self.make(self.t.b, Op::LogicalAnd, &[a, b])
    }
    pub fn either(&mut self, a: Word, b: Word) -> Word {
        self.make(self.t.b, Op::LogicalOr, &[a, b])
    }
    pub fn not(&mut self, a: Word) -> Word {
        self.make(self.t.b, Op::LogicalNot, &[a])
    }
    pub fn is(&mut self, op: Op, a: Word, b: Word) -> Word {
        self.make(self.t.b, op, &[a, b])
    }
    /// `a` if `c`, else `b`; as floats if both are.
    pub fn pick(&mut self, c: Word, a: Word, b: Word) -> Word {
        let ty = self.common(&[a, b]);
        let (a, b) = (self.seen_as(a, ty), self.seen_as(b, ty));
        self.make(ty, Op::Select, &[c, a, b])
    }
    pub fn vector(&mut self, ty: Word, parts: &[Word]) -> Word {
        self.make(ty, Op::CompositeConstruct, parts)
    }

    /// The type to keep several values in, one of which it will be: their own if they share it, yes or no if all are (constants
    /// can be), a float if none has to be a number.
    fn common(&self, values: &[Word]) -> Word {
        let first = self.type_of(values[0]);
        if values.iter().all(|&v| self.type_of(v) == first) {
            return first;
        }
        let is = |v: Word, ty: Word| self.type_of(v) == ty;
        let both_ways = |v: Word| matches!(self.known(v), Some(0 | u32::MAX));
        if values.iter().any(|&v| is(v, self.t.b)) && values.iter().all(|&v| is(v, self.t.b) || both_ways(v)) {
            return self.t.b;
        }
        if values.iter().any(|&v| is(v, self.t.f)) && values.iter().all(|&v| is(v, self.t.f) || self.known(v).is_some()) {
            return self.t.f;
        }
        self.t.u
    }
}

// ---------------------------------------------------------------------------
// Registers

impl T<'_> {
    pub fn read(&mut self, r: Register) -> Word {
        match self.r.get(r) {
            0 => self.u(0),
            v => v,
        }
    }
    pub fn s(&mut self, r: u32) -> Word {
        self.read(Register::S(r & 127))
    }
    pub fn v(&mut self, r: u32) -> Word {
        self.read(Register::V(r & 255))
    }
    pub fn v_u(&mut self, r: u32) -> Word {
        let v = self.v(r);
        self.as_u(v)
    }
    pub fn v_f(&mut self, r: u32) -> Word {
        let v = self.v(r);
        self.as_f(v)
    }
    pub fn set_s(&mut self, r: u32, v: Word) {
        // (Constants and the null register take no writes.)
        if r < 128 {
            self.r.s[r as usize] = v;
        }
    }
    /// A lane mask in a pair of registers: both halves hold the lane's own answer.
    pub fn mask(&mut self, r: u32) -> Word {
        let v = self.s(r);
        self.as_bool(v)
    }
    pub fn set_mask(&mut self, r: u32, v: Word) {
        self.set_s(r, v);
        self.set_s(r + 1, v);
    }
    /// Whether this lane is at work.
    pub fn active(&mut self) -> Word {
        self.mask(OP_EXEC_LO as u32)
    }
    pub fn scc(&mut self) -> Word {
        let v = self.read(Register::Scc);
        self.as_bool(v)
    }
    pub fn set_scc(&mut self, v: Word) {
        self.r.scc = v;
    }

    /// Writes a vector register where the lane is at work. (Where nothing misses the old value, at rest as well.)
    pub fn set_v(&mut self, r: u32, v: Word) {
        let r = r as usize & 255;
        let old = self.r.v[r];
        let new = if old == 0 || self.stage.is_absent(old) || self.facts.free(self.pc) {
            v
        } else {
            let act = self.active();
            self.pick(act, v, old)
        };
        self.r.v[r] = new;
    }
    pub fn set_v_anyway(&mut self, r: u32, v: Word) {
        self.r.v[r as usize & 255] = v;
    }

    /// What stands for a number in the program's instructions, if it is one that is read from the port's block (`Options::numbers`).
    pub fn number(&self, i: &Inst, bits: u32) -> Option<Word> {
        let k = self.o.numbers.iter().position(|n| n.bits == bits && (n.only.is_empty() || n.only == i.name()))?;
        self.memory.numbers.get(k).copied()
    }
    /// The value of a source operand.
    pub fn operand(&mut self, i: &Inst, op: u16) -> R<Word> {
        Ok(match op {
            0..=127 => self.s(op as u32),
            128..=192 => self.u(op as u32 - 128),
            193..=208 => self.u((192 - op as i32) as u32),
            240..=247 => {
                let k = [0.5f32, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0][op as usize - 240];
                self.number(i, k.to_bits()).unwrap_or_else(|| self.f(k))
            }
            OP_SCC => {
                let (s, one, zero) = (self.scc(), self.u(1), self.u(0));
                self.make(self.t.u, Op::Select, &[s, one, zero])
            }
            OP_LITERAL => {
                let k = i.lit.unwrap_or(0);
                self.number(i, k).unwrap_or_else(|| self.u(k))
            }
            OP_VGPR0..=511 => self.v((op - OP_VGPR0) as u32),
            _ => return Err(format!("{:#x}: {} reads {}", i.pc, i.name(), gcn::operand_name(op, i.lit))),
        })
    }
    pub fn operand_u(&mut self, i: &Inst, op: u16) -> R<Word> {
        let v = self.operand(i, op)?;
        Ok(self.as_u(v))
    }
    /// A mask operand: a pair of registers, or all ones or zeros.
    pub fn operand_mask(&mut self, i: &Inst, op: u16) -> R<Word> {
        let v = self.operand(i, op)?;
        Ok(self.as_bool(v))
    }
}

// ---------------------------------------------------------------------------
// Blocks, and registers where ways meet

impl T<'_> {
    pub fn label(&mut self) -> Word {
        self.b.id()
    }
    pub fn begin(&mut self, label: Word) {
        must(self.b.begin_block(Some(label)));
        self.places.insert(label, self.b.selected_block().expect("just begun"));
        self.block = label;
    }
    pub fn branch(&mut self, to: Word) {
        must(self.b.branch(to));
    }
    /// Branches on `c`; both ways meet again at `merge` or leave for good.
    pub fn split(&mut self, c: Word, yes: Word, no: Word, merge: Word) {
        must(self.b.selection_merge(merge, spirv::SelectionControl::NONE));
        must(self.b.branch_conditional(c, yes, no, []));
    }
    pub fn unreachable(&mut self) {
        must(self.b.unreachable());
    }

    pub fn join(&mut self) -> Join {
        Join { label: self.label(), ways: Vec::new() }
    }
    /// Leaves for a join from here.
    pub fn go(&mut self, j: &mut Join) {
        j.ways.push((self.block, self.r.clone()));
        self.branch(j.label);
    }

    /// Begins a join's block; whether any way leads to it.
    pub fn arrive(&mut self, j: Join) -> bool {
        self.begin(j.label);
        let Some((first, rest)) = j.ways.split_first() else { return false };
        self.r = first.1.clone();
        if rest.is_empty() {
            return true;
        }
        let mut kept: Vec<Place> = j.ways.iter().flat_map(|w| w.1.kept.keys().copied()).collect();
        kept.sort();
        kept.dedup();
        let all = (0..128).map(Register::S).chain((0..256).map(Register::V)).chain([Register::Scc, Register::Turn]).chain(kept.into_iter().map(Register::Kept));
        let mut phis: HashMap<Vec<Word>, Word> = HashMap::new();
        for r in all {
            let values: Vec<Word> = j.ways.iter().map(|w| w.1.get(r)).collect();
            if values.iter().all(|&v| v == values[0]) {
                continue;
            }
            let v = match phis.get(&values) {
                Some(&v) => v,
                None => {
                    let from: Vec<Word> = j.ways.iter().map(|w| w.0).collect();
                    let v = self.phi(&values, &from);
                    phis.insert(values, v);
                    v
                }
            };
            self.r.put(r, v);
        }
        self.r.open = j.ways.iter().fold(Access::default(), |a, w| a.or(w.1.open));
        true
    }

    /// One of `values`, by the block control comes `from`.
    fn phi(&mut self, values: &[Word], from: &[Word]) -> Word {
        let zero = self.u(0);
        // (Nothing was written there on some way: then nothing reads it behind, or any value is as good.)
        let values: Vec<Word> = values.iter().map(|&v| if v == 0 || self.stage.is_absent(v) { zero } else { v }).collect();
        if values.iter().all(|&v| v == values[0]) {
            return values[0];
        }
        let ty = self.common(&values);
        let seen: Vec<Word> = values.iter().zip(from).map(|(&v, &b)| self.seen_at_end(v, ty, b)).collect();
        let operands = seen.iter().zip(from).flat_map(|(&v, &b)| [Operand::IdRef(v), Operand::IdRef(b)]).collect();
        let phi = self.push(Op::Phi, Some(ty), operands);
        if ty == self.t.u {
            let (most, zeros) = (values.iter().map(|&v| self.most(v)).max().unwrap_or(u32::MAX), values.iter().map(|&v| self.zeros(v)).min().unwrap_or(0));
            self.most.insert(phi, most);
            self.zeros.insert(phi, zeros);
        }
        if values.iter().all(|&v| self.fits_half(v)) {
            self.small.insert(phi);
        }
        phi
    }

    /// Whether a float surely fits a half without being too large for one.
    pub fn fits_half(&self, v: Word) -> bool {
        self.small.contains(&v) || self.known(v).is_some_and(|k| k & 0x7FFF_FFFF <= 65504f32.to_bits())
    }

    /// A value seen as another type, worked out at the end of a block that is already closed.
    fn seen_at_end(&mut self, v: Word, ty: Word, block: Word) -> Word {
        let from = self.type_of(v);
        if from == ty {
            return v;
        }
        if let Some(k) = self.constant_as(v, ty) {
            return k;
        }
        match self.source.get(&v) {
            Some(&(Op::Bitcast, w, _)) if self.type_of(w) == ty => return w,
            _ => {}
        }
        if ty == self.t.b {
            // (Only a loop asks for this: of a number its lowest bit, as `seen_as` does.)
            let (n, one, zero) = (self.seen_at_end(v, self.t.u, block), self.u(1), self.u(0));
            let (bit, set) = (self.b.id(), self.b.id());
            self.put_at_end(block, Instruction::new(Op::BitwiseAnd, Some(self.t.u), Some(bit), vec![Operand::IdRef(n), Operand::IdRef(one)]));
            self.put_at_end(block, Instruction::new(Op::INotEqual, Some(ty), Some(set), vec![Operand::IdRef(bit), Operand::IdRef(zero)]));
            self.typed(bit, self.t.u);
            return self.typed(set, ty);
        }
        let (op, operands) = if from == self.t.b {
            let (all, none) = (self.constant(ty, u32::MAX), self.constant(ty, 0));
            (Op::Select, vec![Operand::IdRef(v), Operand::IdRef(all), Operand::IdRef(none)])
        } else {
            (Op::Bitcast, vec![Operand::IdRef(v)])
        };
        let id = self.b.id();
        self.put_at_end(block, Instruction::new(op, Some(ty), Some(id), operands));
        self.typed(id, ty)
    }
    /// Puts an instruction before the branch that closes a block.
    fn put_at_end(&mut self, block: Word, i: Instruction) {
        let f = self.b.selected_function().expect("the program's function");
        let list = &mut self.b.module_mut().functions[f].blocks[self.places[&block]].instructions;
        let merges = list.len() >= 2 && matches!(list[list.len() - 2].class.opcode, Op::SelectionMerge | Op::LoopMerge);
        list.insert(list.len() - 1 - merges as usize, i);
    }

    /// Goes to a loop's first block. The registers the loop writes get phis there, filled in by `close`; `masks`: the scalar
    /// registers that hold lane masks at that place.
    fn head(&mut self, written: &[Register], masks: u128) -> Head {
        let (label, from) = (self.label(), self.block);
        self.branch(label);
        self.begin(label);
        let mut phis = Vec::new();
        for &r in written {
            let old = self.read(r);
            let old = if self.stage.is_absent(old) { self.u(0) } else { old };
            let mask = match r {
                Register::S(k) => masks >> k & 1 != 0,
                Register::Scc => true,
                _ => false,
            };
            let ty = if mask || self.type_of(old) == self.t.b {
                self.t.b
            } else if self.type_of(old) == self.t.f && self.known(old).is_none() {
                self.t.f
            } else {
                self.t.u
            };
            let phi = self.b.id();
            self.typed(phi, ty);
            self.r.put(r, phi);
            phis.push((r, phi, old));
        }
        Head { label, from, phis }
    }

    /// Goes round a loop again from here, or, where no way does, only completes its phis.
    fn close(&mut self, head: Head, again: bool) {
        let mut list = Vec::new();
        for &(r, phi, old) in &head.phis {
            let ty = self.type_of(phi);
            let first = self.seen_at_end(old, ty, head.from);
            let next = if again {
                let v = self.read(r);
                let v = if self.stage.is_absent(v) { self.u(0) } else { v };
                self.seen_as(v, ty)
            } else {
                phi
            };
            let operands = [first, head.from, next, self.block].map(Operand::IdRef).to_vec();
            list.push(Instruction::new(Op::Phi, Some(ty), Some(phi), operands));
        }
        self.branch(head.label);
        let f = self.b.selected_function().expect("the program's function");
        self.b.module_mut().functions[f].blocks[self.places[&head.label]].instructions.splice(0..0, list);
    }

    /// Does `f` where `c` holds; what it gives there, `other` elsewhere.
    pub fn where_(&mut self, c: Word, other: Option<Word>, f: impl FnOnce(&mut Self) -> Word) -> Word {
        match self.known(c) {
            Some(0) => return other.unwrap_or(0),
            Some(_) => return f(self),
            None => {}
        }
        let (body, merge, from) = (self.label(), self.label(), self.block);
        self.split(c, body, merge, merge);
        self.begin(body);
        let mark = self.mark();
        let v = f(self);
        let end = self.block;
        self.branch(merge);
        self.forget_after(mark);
        self.begin(merge);
        match other {
            Some(o) => self.phi(&[v, o], &[end, from]),
            None => 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Declarations

impl T<'_> {
    /// Names something the device must be able to do.
    pub fn need(&mut self, c: Capability) {
        let have = |i: &Instruction| i.operands.first() == Some(&Operand::Capability(c));
        if !self.b.module_ref().capabilities.iter().any(have) {
            self.b.capability(c);
        }
    }
    pub fn global(&mut self, ty: Word, class: StorageClass, first: Option<Word>) -> Word {
        let pointer = self.b.type_pointer(None, class, ty);
        let id = self.b.id();
        let mut operands = vec![Operand::StorageClass(class)];
        operands.extend(first.map(Operand::IdRef));
        self.b.module_mut().types_global_values.push(Instruction::new(Op::Variable, Some(pointer), Some(id), operands));
        id
    }
    pub fn at(&mut self, ty: Word, class: StorageClass, base: Word, path: &[Word]) -> Word {
        let pointer = self.b.type_pointer(None, class, ty);
        let mut args = vec![base];
        args.extend(path);
        self.make(pointer, Op::AccessChain, &args)
    }
}

fn translate_inst(tr: &mut T, i: &Inst) -> R<()> {
    tr.pc = i.pc;
    match i.enc {
        // The call of the fetch program: the vertex inputs are in their registers from the start.
        Enc::Sop1 if i.op == 33 => Ok(()),
        Enc::Sopp if i.op == 10 => {
            lanes::barrier(tr);
            Ok(())
        }
        Enc::Sop2 | Enc::Sop1 | Enc::Sopc | Enc::Sopk | Enc::Sopp => alu::scalar(tr, i),
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 => alu::vector(tr, i),
        Enc::Smrd => memory::scalar(tr, i),
        Enc::Mubuf | Enc::Mtbuf => memory::buffer(tr, i),
        Enc::Mimg => images::image(tr, i),
        Enc::Ds => lanes::shared(tr, i),
        Enc::Vintrp => stage::interpolate(tr, i),
        Enc::Exp => stage::export(tr, i),
        Enc::Flat => Err(unknown(i)),
    }
}

pub(crate) fn unknown(i: &Inst) -> String {
    format!("{:#x}: {} isn't known", i.pc, i.name())
}

/// Translates a program.
pub fn translate(p: &Program, o: &Options) -> Result<Shader, String> {
    let code = gcn::decode_program(&p.code).map_err(|x| x.0)?;
    let plan = analyze(&code, 16, 0);
    let map = slots::map(p, &code, &plan, o)?;
    let ranges = cfg::blocks(&code);
    let user = p.register(register::RSRC2) >> 1 & 31;
    let facts = facts::find(&code, &ranges, user as u16, &stage::numbers(p));
    if let Some(e) = facts.errors.first() {
        return Err(e.clone());
    }
    let layout = cfg::plan(&code, &ranges, p.stage)?;
    let source = cfg::Source { code: &code, ranges: &ranges };
    let ways = lanes::ways(p.stage, source, &layout, &facts)?;

    let mut b = Builder::new();
    b.set_version(1, 5);
    b.capability(Capability::Shader);
    let glsl = b.ext_inst_import("GLSL.std.450");
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let (bt, u, i, f) = (b.type_bool(), b.type_int(32, 0), b.type_int(32, 1), b.type_float(32, None));
    let t = Types {
        b: bt,
        u,
        i,
        f,
        v2f: b.type_vector(f, 2),
        v3f: b.type_vector(f, 3),
        v4f: b.type_vector(f, 4),
        v3u: b.type_vector(u, 3),
        v4u: b.type_vector(u, 4),
        v2i: b.type_vector(i, 2),
        v3i: b.type_vector(i, 3),
        v4i: b.type_vector(i, 4),
    };
    let r = Registers { s: [0; 128], v: [0; 256], scc: 0, kept: BTreeMap::new(), turn: 0, open: Access::default() };
    let mut tr = T {
        b,
        t,
        glsl,
        p,
        o,
        plan: &plan,
        map: &map,
        facts: &facts,
        ways: &ways.of,
        r,
        block: 0,
        places: HashMap::new(),
        pc: 0,
        types: Vec::new(),
        constants: HashMap::new(),
        known: HashMap::new(),
        most: HashMap::new(),
        zeros: HashMap::new(),
        small: HashSet::new(),
        halves: HashMap::new(),
        made: HashMap::new(),
        order: Vec::new(),
        source: HashMap::new(),
        memory: Default::default(),
        images: Default::default(),
        stage: Default::default(),
        lanes: lanes::Lanes::new(&ways),
        warnings: Vec::new(),
    };
    let function = tr.b.type_function(void, []);
    let main = must(tr.b.begin_function(void, None, spirv::FunctionControl::NONE, function));
    let first = tr.label();
    tr.begin(first);
    // Every lane begins at work.
    let yes = tr.bool(true);
    tr.set_mask(OP_EXEC_LO as u32, yes);
    tr.stage.reads_base = p.stage == Stage::Vertex && p.bases.iter().any(|&r| facts::reads_first(&code, &ranges, r as u32));
    memory::begin(&mut tr, &code);
    stage::begin(&mut tr, &code);
    lanes::begin(&mut tr);
    if cfg::emit(&mut tr, source, &layout.nodes, None)? {
        must(tr.b.ret());
    }
    must(tr.b.end_function());

    let model = match p.stage {
        Stage::Vertex => ExecutionModel::Vertex,
        Stage::Pixel => ExecutionModel::Fragment,
        Stage::Compute => ExecutionModel::GLCompute,
    };
    let depth = tr.stage.depth.is_some();
    let tests = match p.stage {
        // (DEPTH_BEFORE_SHADER)
        Stage::Pixel if p.register(register::DB_CONTROL) >> 10 & 1 != 0 => Tests::Must,
        Stage::Pixel if depth => Tests::After,
        _ => Tests::May,
    };
    let group = if tr.compute() { stage::threads(p) } else { [0; 3] };
    match p.stage {
        Stage::Vertex => {}
        Stage::Pixel => {
            tr.b.execution_mode(main, ExecutionMode::OriginUpperLeft, []);
            if tests == Tests::Must {
                tr.b.execution_mode(main, ExecutionMode::EarlyFragmentTests, []);
            }
            if depth {
                tr.b.execution_mode(main, ExecutionMode::DepthReplacing, []);
            }
        }
        Stage::Compute => tr.b.execution_mode(main, ExecutionMode::LocalSize, group),
    }
    // (FLOAT_MODE: whether 32-bit denormals are flushed.)
    if o.flush_denormals && p.register(register::RSRC1) >> 16 & 3 != 3 {
        tr.b.capability(Capability::DenormFlushToZero);
        tr.b.execution_mode(main, ExecutionMode::DenormFlushToZero, [32]);
    }
    if o.keep_nan {
        tr.b.capability(Capability::SignedZeroInfNanPreserve);
        tr.b.execution_mode(main, ExecutionMode::SignedZeroInfNanPreserve, [32]);
    }
    let variables = prune::prune(tr.b.module_mut(), tr.stage.position, &tr.stage.absent)?;
    let discards = tr.b.module_ref().functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.instructions).any(|i| i.class.opcode == Op::DemoteToHelperInvocation);
    if discards {
        tr.b.extension("SPV_EXT_demote_to_helper_invocation");
        tr.b.capability(Capability::DemoteToHelperInvocation);
    }
    if tr.stage.given(&variables).iter().any(|b| matches!(b, BuiltIn::BaseVertex | BuiltIn::BaseInstance)) {
        tr.b.capability(Capability::DrawParameters);
    }
    // (SPIR-V 1.4 and later list every variable the program uses.)
    tr.b.entry_point(model, main, "main", variables);
    let module = std::mem::take(&mut tr.b).module();
    let uses = |op: Op| module.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.instructions).any(|i| i.class.opcode == op);
    let vertex_inputs = if p.stage == Stage::Vertex { stage::vertex_inputs(p) } else { Vec::new() };
    Ok(Shader {
        stage: p.stage,
        table: map.table.clone(),
        constants: map.constants.clone(),
        samplers: map.samplers.clone(),
        input_names: vertex_inputs.iter().filter_map(|v| p.inputs.iter().find(|i| i.register == v.0 && i.semantic != "(no_name)").map(|i| (v.0, i.semantic.clone(), i.index))).collect(),
        vertex_inputs,
        reads_base: tr.stage.reads_base,
        locations: tr.stage.locations,
        targets: tr.stage.targets.keys().fold(0, |m, t| m | 1 << t),
        target_numbers: std::array::from_fn(|t| tr.stage.targets.get(&(t as u32)).map_or(Num::Float, |t| t.1)),
        writes_depth: depth,
        discards,
        tests,
        clip_distances: 0,
        writes: uses(Op::ImageWrite) || tr.memory.writes,
        reads_storage: uses(Op::ImageRead),
        quads: uses(Op::GroupNonUniformQuadBroadcast),
        group,
        group_memory: tr.lanes.bytes,
        lanes: 0,
        warnings: std::mem::take(&mut tr.warnings),
        spirv: module.assemble(),
    })
}

/// Whether an access is to a resource slot's table entry: which.
pub(crate) fn entry_of(tr: &T, i: &Inst, r: usize) -> R<usize> {
    match tr.map.of[r] {
        Slot::Entry(k) => Ok(k),
        o => Err(format!("{:#x}: {} of {o:?}", i.pc, i.name())),
    }
}
