//! What scalar and vector instructions work out.

use super::{Place, R, Register, T, unknown};
use gcn::{Enc, Inst, OP_EXEC_LO, OP_M0, OP_VCC_LO, OP_VGPR0, Sdwa, sop_is_64};
use rspirv::spirv::{GlslStd450Op as GL, Op, Word};

// ---------------------------------------------------------------------------
// Scalar

/// The comparisons in the order of `s_cmp`: equal, not equal, greater, greater or equal, less, less or equal.
fn compare(tr: &mut T, a: Word, b: Word, which: u16, signed: bool) -> Word {
    let op = match (which, signed) {
        (0, _) => Op::IEqual,
        (1, _) => Op::INotEqual,
        (2, true) => Op::SGreaterThan,
        (3, true) => Op::SGreaterThanEqual,
        (4, true) => Op::SLessThan,
        (5, true) => Op::SLessThanEqual,
        (2, false) => Op::UGreaterThan,
        (3, false) => Op::UGreaterThanEqual,
        (4, false) => Op::ULessThan,
        _ => Op::ULessThanEqual,
    };
    tr.is(op, a, b)
}

fn nonzero(tr: &mut T, v: Word) -> Word {
    let zero = tr.u(0);
    tr.is(Op::INotEqual, v, zero)
}

/// Whether the signed sum `r` of `a` and `b` left the range.
fn overflows(tr: &mut T, a: Word, b: Word, r: Word) -> Word {
    let (x, y) = (tr.op2(Op::BitwiseXor, a, r), tr.op2(Op::BitwiseXor, b, r));
    let both = tr.and(x, y);
    let zero = tr.u(0);
    tr.is(Op::SLessThan, both, zero)
}

/// The logic operations in the order of the 64-bit opcodes 15 to 29: and, or, xor, and not, or not, nand, nor, xnor.
fn logic(tr: &mut T, which: u16, a: Word, b: Word, masks: bool) -> Word {
    let (ty, and, or, xor, not) = if masks { (tr.t.b, Op::LogicalAnd, Op::LogicalOr, Op::LogicalNotEqual, Op::LogicalNot) } else { (tr.t.u, Op::BitwiseAnd, Op::BitwiseOr, Op::BitwiseXor, Op::Not) };
    let b = if matches!(which, 3 | 4) { tr.make(ty, not, &[b]) } else { b };
    let r = match which {
        0 | 3 | 5 => tr.make(ty, and, &[a, b]),
        1 | 4 | 6 => tr.make(ty, or, &[a, b]),
        _ => tr.make(ty, xor, &[a, b]),
    };
    if which >= 5 { tr.make(ty, not, &[r]) } else { r }
}

pub fn scalar(tr: &mut T, i: &Inst) -> R<()> {
    let d = i.sdst() as u32;
    match i.enc {
        // (Waits, hints and marks.)
        Enc::Sopp => match i.op {
            0 | 12 | 14 | 15 | 19..=22 => Ok(()),
            _ => Err(unknown(i)),
        },
        Enc::Sopk => {
            let signed = tr.u(i.simm16() as i16 as i32 as u32);
            let old = tr.s(d);
            let old = if i.op == 0 { old } else { tr.as_u(old) };
            match i.op {
                0 => tr.set_s(d, signed),
                2 => {
                    let c = tr.scc();
                    let v = tr.pick(c, signed, old);
                    tr.set_s(d, v);
                }
                3..=14 => {
                    let whole = tr.u(i.simm16() as u32);
                    let c = if i.op <= 8 { compare(tr, old, signed, i.op - 3, true) } else { compare(tr, old, whole, i.op - 9, false) };
                    tr.set_scc(c);
                }
                15 => {
                    let r = tr.add(old, signed);
                    let c = overflows(tr, old, signed, r);
                    tr.set_scc(c);
                    tr.set_s(d, r);
                }
                16 => {
                    let r = tr.op2(Op::IMul, old, signed);
                    tr.set_s(d, r);
                }
                _ => return Err(unknown(i)),
            }
            Ok(())
        }
        Enc::Sopc => {
            let (a, b) = (tr.operand_u(i, i.ssrc0())?, tr.operand_u(i, i.ssrc1())?);
            let c = match i.op {
                0..=5 => compare(tr, a, b, i.op, true),
                6..=11 => compare(tr, a, b, i.op - 6, false),
                12 | 13 => {
                    let (one, k) = (tr.u(1), tr.and_k(b, 31));
                    let bit = tr.op2(Op::ShiftLeftLogical, one, k);
                    let bit = tr.and(a, bit);
                    let set = nonzero(tr, bit);
                    if i.op == 13 { set } else { tr.not(set) }
                }
                _ => return Err(unknown(i)),
            };
            tr.set_scc(c);
            Ok(())
        }
        Enc::Sop1 => one_source(tr, i, d),
        _ => two_sources(tr, i, d),
    }
}

fn one_source(tr: &mut T, i: &Inst, d: u32) -> R<()> {
    let s = i.ssrc0();
    match i.op {
        // (Copies: whatever it is, a number, half a mask or half a pointer.)
        3 => {
            let v = tr.operand(i, s)?;
            tr.set_s(d, v);
        }
        4 => {
            let lo = tr.operand(i, s)?;
            let hi = if s < 127 {
                tr.s(s as u32 + 1)
            } else if (193..=208).contains(&s) {
                tr.u(u32::MAX)
            } else {
                tr.u(0)
            };
            tr.set_s(d, lo);
            tr.set_s(d + 1, hi);
        }
        5 => {
            let (c, v, old) = (tr.scc(), tr.operand(i, s)?, tr.s(d));
            let v = tr.pick(c, v, old);
            tr.set_s(d, v);
        }
        7 => {
            let v = tr.operand_u(i, s)?;
            let r = tr.make(tr.t.u, Op::Not, &[v]);
            let c = nonzero(tr, r);
            tr.set_scc(c);
            tr.set_s(d, r);
        }
        // s_not_b64, s_wqm_b64 of a mask.
        8 | 10 if tr.facts.on_masks(i.pc) => {
            let v = tr.operand_mask(i, s)?;
            let r = if i.op == 8 { tr.not(v) } else { tr.any(v) };
            tr.set_scc(r);
            tr.set_mask(d, r);
        }
        11 => {
            let v = tr.operand_u(i, s)?;
            let r = tr.make(tr.t.u, Op::BitReverse, &[v]);
            tr.set_s(d, r);
        }
        13 | 15 => {
            let v = tr.operand_u(i, s)?;
            let v = if i.op == 13 { tr.make(tr.t.u, Op::Not, &[v]) } else { v };
            let r = tr.make(tr.t.u, Op::BitCount, &[v]);
            let c = nonzero(tr, r);
            tr.set_scc(c);
            tr.set_s(d, r);
        }
        17 | 19 => {
            let v = tr.operand_u(i, s)?;
            let v = if i.op == 17 { tr.make(tr.t.u, Op::Not, &[v]) } else { v };
            let r = tr.glsl(tr.t.u, GL::FindILsb, &[v]);
            tr.set_s(d, r);
        }
        21 => {
            let v = tr.operand_u(i, s)?;
            let r = from_the_top(tr, GL::FindUMsb, v);
            tr.set_s(d, r);
        }
        25 | 26 => {
            let v = tr.operand_u(i, s)?;
            let (zero, w) = (tr.u(0), tr.u(if i.op == 25 { 8 } else { 16 }));
            let r = tr.make(tr.t.u, Op::BitFieldSExtract, &[v, zero, w]);
            tr.set_s(d, r);
        }
        // s_getpc_b64: only the way to the program's own constants, which the plan has followed already.
        31 => {
            let (lo, hi) = (tr.u(i.pc + 4), tr.u(0));
            tr.set_s(d, lo);
            tr.set_s(d + 1, hi);
        }
        // s_*_saveexec_b64: the old EXEC is kept, the new one is worked out of the source and it.
        36..=43 => {
            let (v, old) = (tr.operand_mask(i, s)?, tr.active());
            let new = logic(tr, i.op - 36, v, old, true);
            tr.set_mask(d, old);
            tr.set_mask(OP_EXEC_LO as u32, new);
            tr.set_scc(new);
        }
        52 => {
            let v = tr.operand_u(i, s)?;
            let r = tr.glsl(tr.t.u, GL::SAbs, &[v]);
            let c = nonzero(tr, r);
            tr.set_scc(c);
            tr.set_s(d, r);
        }
        _ => return Err(unknown(i)),
    }
    Ok(())
}

fn two_sources(tr: &mut T, i: &Inst, d: u32) -> R<()> {
    let u = tr.t.u;
    if sop_is_64(Enc::Sop2, i.op) {
        if !tr.facts.on_masks(i.pc) {
            return Err(format!("{:#x}: {} of numbers", i.pc, i.name()));
        }
        let (a, b) = (tr.operand_mask(i, i.ssrc0())?, tr.operand_mask(i, i.ssrc1())?);
        let r = match i.op {
            11 => {
                let c = tr.scc();
                tr.pick(c, a, b)
            }
            15 | 17 | 19 | 21 | 23 | 25 | 27 | 29 => {
                let r = logic(tr, (i.op - 15) / 2, a, b, true);
                tr.set_scc(r);
                r
            }
            _ => return Err(unknown(i)),
        };
        tr.set_mask(d, r);
        return Ok(());
    }
    if i.op == 10 {
        let (c, a, b) = (tr.scc(), tr.operand(i, i.ssrc0())?, tr.operand(i, i.ssrc1())?);
        let r = tr.pick(c, a, b);
        tr.set_s(d, r);
        return Ok(());
    }
    let (a, b) = (tr.operand_u(i, i.ssrc0())?, tr.operand_u(i, i.ssrc1())?);
    // Each with what it says in SCC, where it says anything.
    let (r, c) = match i.op {
        0 => {
            let r = tr.add(a, b);
            (r, Some(tr.is(Op::ULessThan, r, a)))
        }
        1 => (tr.op2(Op::ISub, a, b), Some(tr.is(Op::ULessThan, a, b))),
        2 => {
            let r = tr.add(a, b);
            (r, Some(overflows(tr, a, b, r)))
        }
        3 => {
            let r = tr.op2(Op::ISub, a, b);
            // (a - b leaves the range if the signs of a and b differ, and those of a and the result.)
            let (x, y) = (tr.op2(Op::BitwiseXor, a, b), tr.op2(Op::BitwiseXor, a, r));
            let both = tr.and(x, y);
            let zero = tr.u(0);
            (r, Some(tr.is(Op::SLessThan, both, zero)))
        }
        4 | 5 => {
            let c = tr.scc();
            let (r, c) = with_carry(tr, a, b, Some(c), i.op == 5);
            (r, Some(c))
        }
        6..=9 => {
            let c = compare(tr, a, b, if i.op <= 7 { 4 } else { 2 }, i.op & 1 == 0);
            (tr.pick(c, a, b), Some(c))
        }
        14 | 16 | 18 | 20 | 22 | 24 | 26 | 28 => {
            let r = logic(tr, (i.op - 14) / 2, a, b, false);
            (r, Some(nonzero(tr, r)))
        }
        30 | 32 | 34 => {
            let k = tr.and_k(b, 31);
            let r = tr.op2([Op::ShiftLeftLogical, Op::ShiftRightLogical, Op::ShiftRightArithmetic][(i.op as usize - 30) / 2], a, k);
            (r, Some(nonzero(tr, r)))
        }
        36 => (ones(tr, a, b), None),
        38 => (tr.op2(Op::IMul, a, b), None),
        39 | 40 => {
            let (at, w) = (tr.and_k(b, 31), tr.shr_k(b, 16));
            let w = tr.and_k(w, 0x7F);
            let r = field(tr, a, at, w, i.op == 40);
            (r, Some(nonzero(tr, r)))
        }
        44 => {
            let r = tr.op2(Op::ISub, a, b);
            let r = tr.glsl(u, GL::SAbs, &[r]);
            (r, Some(nonzero(tr, r)))
        }
        _ => return Err(unknown(i)),
    };
    if let Some(c) = c {
        tr.set_scc(c);
    }
    tr.set_s(d, r);
    Ok(())
}

/// `a` + `b` + carry, or `a` - `b` - borrow, with the carry out.
fn with_carry(tr: &mut T, a: Word, b: Word, carry: Option<Word>, minus: bool) -> (Word, Word) {
    let r = tr.op2(if minus { Op::ISub } else { Op::IAdd }, a, b);
    let c = if minus { tr.is(Op::ULessThan, a, b) } else { tr.is(Op::ULessThan, r, a) };
    let Some(carry) = carry else { return (r, c) };
    let (one, zero) = (tr.u(1), tr.u(0));
    let k = tr.make(tr.t.u, Op::Select, &[carry, one, zero]);
    let s = tr.op2(if minus { Op::ISub } else { Op::IAdd }, r, k);
    let d = if minus { tr.is(Op::ULessThan, r, k) } else { tr.is(Op::ULessThan, s, r) };
    (s, tr.either(c, d))
}

/// `a` ones from bit `b` on.
fn ones(tr: &mut T, a: Word, b: Word) -> Word {
    let (one, w, at) = (tr.u(1), tr.and_k(a, 31), tr.and_k(b, 31));
    let m = tr.op2(Op::ShiftLeftLogical, one, w);
    let m = tr.op2(Op::ISub, m, one);
    tr.op2(Op::ShiftLeftLogical, m, at)
}

/// `w` bits of `v` from bit `at` (below 32) on. A field that reaches past bit 31 ends there.
fn field(tr: &mut T, v: Word, at: Word, w: Word, signed: bool) -> Word {
    let all = tr.u(32);
    let room = tr.op2(Op::ISub, all, at);
    let w = tr.glsl(tr.t.u, GL::UMin, &[w, room]);
    tr.make(tr.t.u, if signed { Op::BitFieldSExtract } else { Op::BitFieldUExtract }, &[v, at, w])
}

/// How many bits from the top the first one that counts is; all ones if there is none.
fn from_the_top(tr: &mut T, find: GL, v: Word) -> Word {
    let k = tr.glsl(tr.t.u, find, &[v]);
    let (top, none) = (tr.u(31), tr.u(u32::MAX));
    let r = tr.op2(Op::ISub, top, k);
    let nothing = tr.is(Op::IEqual, k, none);
    tr.pick(nothing, none, r)
}

// ---------------------------------------------------------------------------
// Vector

/// A vector instruction with the modifiers its form carries.
struct V<'a> {
    i: &'a Inst,
    op: u16,
    abs: u32,
    neg: u32,
    clamp: bool,
    /// The result times 2, 4 or a half.
    scale: u32,
    parts: Option<Sdwa>,
}

impl<'a> V<'a> {
    fn of(i: &'a Inst) -> V<'a> {
        let op = i.vop3_equiv().expect("a vector instruction");
        let mut v = V { i, op, abs: 0, neg: 0, clamp: false, scale: 0, parts: i.sdwa() };
        if i.enc == Enc::Vop3 {
            (v.neg, v.scale) = (i.vop3_neg(), i.vop3_omod());
            if !i.is_vop3b() {
                (v.abs, v.clamp) = (i.vop3_abs(), i.vop3_clamp());
            }
        } else if let Some(s) = v.parts {
            for k in 0..2 {
                let (_, _, neg, abs) = s.source(k);
                v.neg |= (neg as u32) << k;
                v.abs |= (abs as u32) << k;
            }
            if i.enc != Enc::Vopc {
                (v.clamp, v.scale) = (s.clamp(), s.omod());
            }
        }
        v
    }

    /// Source `k` as it stands in its register.
    fn raw(&self, tr: &mut T, k: usize) -> R<Word> {
        let v = tr.operand(self.i, self.i.src(k))?;
        let Some((part, signed, ..)) = self.parts.filter(|_| k < 2).map(|s| s.source(k)) else { return Ok(v) };
        if part == 6 {
            return Ok(v);
        }
        let v = tr.as_u(v);
        let (at, w) = if part < 4 { (tr.u(part * 8), tr.u(8)) } else { (tr.u((part - 4) * 16), tr.u(16)) };
        Ok(field(tr, v, at, w, signed))
    }
    fn u(&self, tr: &mut T, k: usize) -> R<Word> {
        let v = self.raw(tr, k)?;
        Ok(tr.as_u(v))
    }
    fn f(&self, tr: &mut T, k: usize) -> R<Word> {
        let v = self.raw(tr, k)?;
        let mut v = tr.as_f(v);
        if self.abs >> k & 1 != 0 {
            v = absolute(tr, v);
        }
        if self.neg >> k & 1 != 0 {
            v = negative(tr, v);
        }
        Ok(v)
    }
    /// A source of the moves (`v_mov_b32`, `v_cndmask_b32`): they change nothing but the sign bit the modifiers name.
    /// Compilers write a float's sign changes and selects this way: without it a sort compared the wrong way round, and
    /// square blocks of shadow were missing.
    fn moved(&self, tr: &mut T, k: usize) -> R<Word> {
        let v = self.raw(tr, k)?;
        if (self.abs | self.neg) >> k & 1 == 0 {
            return Ok(v);
        }
        if tr.type_of(v) == tr.t.f && tr.known(v).is_none() {
            return self.f(tr, k);
        }
        let mut v = tr.as_u(v);
        if self.abs >> k & 1 != 0 {
            v = tr.and_k(v, 0x7FFF_FFFF);
        }
        if self.neg >> k & 1 != 0 {
            let sign = tr.u(0x8000_0000);
            v = tr.op2(Op::BitwiseXor, v, sign);
        }
        Ok(v)
    }
    /// The mask that steers a select or carries in: the third source, or VCC.
    fn steer(&self, tr: &mut T) -> R<Word> {
        if self.i.enc == Enc::Vop3 { tr.operand_mask(self.i, self.i.src(2)) } else { Ok(tr.mask(OP_VCC_LO as u32)) }
    }
    /// Where the carry goes.
    fn carry_to(&self) -> u32 {
        if self.i.enc == Enc::Vop3 { self.i.sdst() as u32 } else { OP_VCC_LO as u32 }
    }

    /// A number or bits to the destination.
    fn put(&self, tr: &mut T, v: Word) {
        let d = self.i.vdst() as u32;
        let Some((part, rest)) = self.parts.map(|s| s.destination()).filter(|d| d.0 != 6) else { return tr.set_v(d, v) };
        let v = tr.as_u(v);
        let (at, w) = if part < 4 { (part * 8, 8) } else { ((part - 4) * 16, 16) };
        let mask = ((1u32 << w) - 1) << at;
        let v = if rest == 1 {
            // (The sign goes on above, below there is nothing.)
            let (zero, w) = (tr.u(0), tr.u(w));
            tr.make(tr.t.u, Op::BitFieldSExtract, &[v, zero, w])
        } else {
            tr.and_k(v, mask >> at)
        };
        let mut v = tr.mul_k(v, 1 << at);
        if rest == 2 {
            let old = tr.v_u(d);
            let old = tr.and_k(old, !mask);
            v = tr.op2(Op::BitwiseOr, v, old);
        }
        tr.set_v(d, v);
    }
    /// A float to the destination, scaled and held between 0 and 1 as the form asks. (What is not a number becomes 0 there.)
    fn put_f(&self, tr: &mut T, v: Word) {
        let mut v = v;
        if self.scale != 0 {
            let k = tr.f([2.0, 4.0, 0.5][self.scale as usize - 1]);
            v = tr.float2(Op::FMul, v, k);
        }
        if self.clamp {
            let (zero, one) = (tr.f(0.0), tr.f(1.0));
            v = tr.glsl(tr.t.f, GL::NClamp, &[v, zero, one]);
            tr.small.insert(v);
        }
        self.put(tr, v);
    }
}

fn absolute(tr: &mut T, v: Word) -> Word {
    match tr.known(v) {
        Some(k) => tr.f(f32::from_bits(k & 0x7FFF_FFFF)),
        None => tr.glsl(tr.t.f, GL::FAbs, &[v]),
    }
}
fn negative(tr: &mut T, v: Word) -> Word {
    match tr.known(v) {
        Some(k) => tr.f(f32::from_bits(k ^ 0x8000_0000)),
        None => tr.make(tr.t.f, Op::FNegate, &[v]),
    }
}
fn least(tr: &mut T, a: Word, b: Word) -> Word {
    if a == b { a } else { tr.glsl(tr.t.f, GL::NMin, &[a, b]) }
}
fn greatest(tr: &mut T, a: Word, b: Word) -> Word {
    if a == b { a } else { tr.glsl(tr.t.f, GL::NMax, &[a, b]) }
}
fn times_plus(tr: &mut T, a: Word, b: Word, c: Word) -> Word {
    let m = tr.float2(Op::FMul, a, b);
    tr.float2(Op::FAdd, m, c)
}

/// Writes a comparison's or a carry's answer: lanes at rest say no.
fn put_mask(tr: &mut T, d: u32, c: Word) -> Word {
    let act = tr.active();
    let c = tr.both(c, act);
    tr.set_mask(d, c);
    c
}

/// The comparisons of floats, in the order of the opcodes: never, <, ==, <=, >, <> (neither a "not a number"), >=, both
/// numbers, then the opposite of each from 15 down.
fn compare_floats(tr: &mut T, a: Word, b: Word, which: u16) -> Word {
    const OPS: [Op; 14] = [
        Op::FOrdLessThan,
        Op::FOrdEqual,
        Op::FOrdLessThanEqual,
        Op::FOrdGreaterThan,
        Op::FOrdNotEqual,
        Op::FOrdGreaterThanEqual,
        Op::Ordered,
        Op::Unordered,
        Op::FUnordLessThan,
        Op::FUnordEqual,
        Op::FUnordLessThanEqual,
        Op::FUnordGreaterThan,
        Op::FUnordNotEqual,
        Op::FUnordGreaterThanEqual,
    ];
    match which {
        0 | 15 => tr.bool(which != 0),
        7 | 8 => {
            // (Through tests each driver knows, not OpOrdered, which wants another capability.)
            let (x, y) = (tr.is(Op::FOrdEqual, a, a), tr.is(Op::FOrdEqual, b, b));
            let numbers = tr.both(x, y);
            if which == 7 { numbers } else { tr.not(numbers) }
        }
        _ => tr.is(OPS[which as usize - 1], a, b),
    }
}

/// `v_cmp_class_f32`: which of ten kinds of float it is, by its bits; `kinds` has a bit for each that counts.
fn class(tr: &mut T, v: Word, kinds: Word) -> Word {
    let bits = tr.as_u(v);
    let size = tr.and_k(bits, 0x7FFF_FFFF);
    let zero = tr.u(0);
    let minus = tr.is(Op::SLessThan, bits, zero);
    // Sizes in order: zero, denormal, normal, infinite, signalling, quiet; each with its bit when positive and when negative.
    let steps = [(1, 7, 4), (0x0080_0000, 8, 3), (0x7F80_0000, 9, 2), (0x7F80_0001, 0, 0), (0x7FC0_0000, 1, 1)];
    let mut which = tr.pick_number(minus, 5, 6);
    for (from, plus, negative) in steps {
        let k = tr.pick_number(minus, negative, plus);
        let from = tr.u(from);
        let here = tr.is(Op::UGreaterThanEqual, size, from);
        which = tr.pick(here, k, which);
    }
    let one = tr.u(1);
    let bit = tr.op2(Op::ShiftLeftLogical, one, which);
    let m = tr.and(kinds, bit);
    nonzero(tr, m)
}

impl T<'_> {
    fn pick_number(&mut self, c: Word, a: u32, b: u32) -> Word {
        let (a, b) = (self.u(a), self.u(b));
        self.pick(c, a, b)
    }
}

/// A 64-bit source: a pair of registers or a constant.
fn pair(tr: &mut T, i: &Inst, op: u16) -> R<(Word, Word)> {
    let lo = tr.operand_u(i, op)?;
    let hi = match op {
        0..=126 => tr.s(op as u32 + 1),
        OP_VGPR0.. => tr.v((op - OP_VGPR0) as u32 + 1),
        193..=208 => tr.u(u32::MAX),
        _ => tr.u(0),
    };
    Ok((lo, tr.as_u(hi)))
}

fn compares(tr: &mut T, v: &V) -> R<()> {
    let i = v.i;
    let (kind, which) = (v.op >> 4, v.op & 15);
    let c = match kind {
        0 | 1 | 4 | 5 => {
            let (a, b) = (v.f(tr, 0)?, v.f(tr, 1)?);
            compare_floats(tr, a, b, which)
        }
        8 | 9 if which == 8 => {
            let (a, kinds) = (v.f(tr, 0)?, v.u(tr, 1)?);
            class(tr, a, kinds)
        }
        // Whether any lane's bit of a mask is set.
        0xA | 0xB | 0xE | 0xF if tr.facts.asks_all(i.pc) => {
            let m = tr.operand_mask(i, i.src(0))?;
            let any = tr.any(m);
            if which == 2 { tr.not(any) } else { any }
        }
        8 | 9 | 0xC | 0xD if which < 8 => {
            let (a, b) = (v.u(tr, 0)?, v.u(tr, 1)?);
            match which {
                0 | 7 => tr.bool(which != 0),
                // (<, ==, <=, >, <>, >=)
                w => compare(tr, a, b, [4, 0, 5, 2, 1, 3][w as usize - 1], kind <= 9),
            }
        }
        _ => return Err(unknown(i)),
    };
    let d = if i.enc == Enc::Vop3 { i.vdst() } else { i.vopc_sdst() };
    let c = put_mask(tr, d as u32, c);
    if kind & 1 != 0 {
        tr.set_mask(OP_EXEC_LO as u32, c);
    }
    Ok(())
}

pub fn vector(tr: &mut T, i: &Inst) -> R<()> {
    let v = V::of(i);
    let (f, u) = (tr.t.f, tr.t.u);
    if v.op < 0x100 {
        return compares(tr, &v);
    }
    match v.op {
        0x100 => {
            let (a, b, c) = (v.moved(tr, 0)?, v.moved(tr, 1)?, v.steer(tr)?);
            let r = tr.pick(c, b, a);
            if tr.fits_half(a) && tr.fits_half(b) {
                tr.small.insert(r);
            }
            v.put(tr, r);
        }
        // A scalar register kept in a lane, and fetched from there.
        0x101 | 0x102 => {
            let Some((_, g, lane)) = i.const_lane_op() else { return Err(format!("{:#x}: {} of a lane worked out", i.pc, i.name())) };
            let place = Register::Kept(Place::Lane(g as u32, lane));
            if v.op == 0x102 {
                let x = tr.operand(i, i.src(0))?;
                tr.r.put(place, x);
            } else {
                let x = tr.read(place);
                tr.set_s(i.vdst() as u32, x);
            }
        }
        0x103 | 0x104 | 0x105 | 0x108 | 0x10F | 0x110 => {
            let (a, b) = (v.f(tr, 0)?, v.f(tr, 1)?);
            let r = match v.op {
                0x103 => tr.float2(Op::FAdd, a, b),
                0x104 => tr.float2(Op::FSub, a, b),
                0x105 => tr.float2(Op::FSub, b, a),
                0x108 => tr.float2(Op::FMul, a, b),
                // (IEEE's rules: of a number and what is not one, the number.)
                0x10F => least(tr, a, b),
                _ => greatest(tr, a, b),
            };
            v.put_f(tr, r);
        }
        // v_mac_f32, v_madmk_f32, v_madak_f32, v_mad_f32, v_fma_f32
        0x11F..=0x121 | 0x141 | 0x14B => {
            let (a, b) = (v.f(tr, 0)?, v.f(tr, 1)?);
            let r = match v.op {
                0x11F => {
                    let c = tr.v_f(i.vdst() as u32);
                    times_plus(tr, a, b, c)
                }
                0x120 | 0x121 => {
                    let k = i.lit.unwrap_or(0);
                    let k = tr.number(i, k).unwrap_or_else(|| tr.f(f32::from_bits(k)));
                    if v.op == 0x120 { times_plus(tr, a, k, b) } else { times_plus(tr, a, b, k) }
                }
                0x141 => {
                    let c = v.f(tr, 2)?;
                    times_plus(tr, a, b, c)
                }
                _ => {
                    let c = v.f(tr, 2)?;
                    tr.glsl(f, GL::Fma, &[a, b, c])
                }
            };
            v.put_f(tr, r);
        }
        // Products of 24 bits, with something added.
        0x109 | 0x10B | 0x142 | 0x143 => {
            let signed = matches!(v.op, 0x109 | 0x142);
            let (a, b) = (v.u(tr, 0)?, v.u(tr, 1)?);
            let (a, b) = (low24(tr, a, signed), low24(tr, b, signed));
            let mut r = tr.op2(Op::IMul, a, b);
            if v.op >= 0x140 {
                let c = v.u(tr, 2)?;
                r = tr.add(r, c);
            }
            v.put(tr, r);
        }
        0x111..=0x11E => {
            let (a, b) = (v.u(tr, 0)?, v.u(tr, 1)?);
            let shift = |tr: &mut T, op: Op, x: Word, by: Word| {
                let k = tr.and_k(by, 31);
                tr.op2(op, x, k)
            };
            let r = match v.op {
                0x111 => tr.glsl(u, GL::SMin, &[a, b]),
                0x112 => tr.glsl(u, GL::SMax, &[a, b]),
                0x113 => tr.glsl(u, GL::UMin, &[a, b]),
                0x114 => tr.glsl(u, GL::UMax, &[a, b]),
                0x115 => shift(tr, Op::ShiftRightLogical, a, b),
                0x116 => shift(tr, Op::ShiftRightLogical, b, a),
                0x117 => shift(tr, Op::ShiftRightArithmetic, a, b),
                0x118 => shift(tr, Op::ShiftRightArithmetic, b, a),
                0x119 => shift(tr, Op::ShiftLeftLogical, a, b),
                0x11A => shift(tr, Op::ShiftLeftLogical, b, a),
                0x11B => tr.and(a, b),
                0x11C => tr.op2(Op::BitwiseOr, a, b),
                0x11D => tr.op2(Op::BitwiseXor, a, b),
                _ => ones(tr, a, b),
            };
            v.put(tr, r);
        }
        // v_mbcnt: how many lanes of a mask are below this one. Of a mask each lane has only its own bit, and its wave is itself:
        // none. Of all ones it is the lane's number, which only leads to parked registers (`facts`).
        0x123 | 0x124 => {
            let b = v.u(tr, 1)?;
            v.put(tr, b);
        }
        0x125..=0x12A => {
            let (a, b) = (v.u(tr, 0)?, v.u(tr, 1)?);
            let carry = if v.op >= 0x128 { Some(v.steer(tr)?) } else { None };
            let (r, c) = match v.op {
                0x125 | 0x128 => with_carry(tr, a, b, carry, false),
                0x126 | 0x129 => with_carry(tr, a, b, carry, true),
                _ => with_carry(tr, b, a, carry, true),
            };
            v.put(tr, r);
            put_mask(tr, v.carry_to(), c);
        }
        // v_cvt_pkrtz_f16_f32: two halves, rounded toward zero.
        0x12F => {
            let (a, b) = (v.f(tr, 0)?, v.f(tr, 1)?);
            let (a, b) = (cut_to_half(tr, a), cut_to_half(tr, b));
            let both = tr.vector(tr.t.v2f, &[a, b]);
            let r = tr.glsl(u, GL::PackHalf2x16, &[both]);
            tr.halves.insert(r, [a, b]);
            v.put(tr, r);
        }
        0x144..=0x147 => {
            let (x, y, z) = (v.f(tr, 0)?, v.f(tr, 1)?, v.f(tr, 2)?);
            let r = cube(tr, v.op, x, y, z);
            v.put_f(tr, r);
        }
        0x148 | 0x149 => {
            let (a, at, w) = (v.u(tr, 0)?, v.u(tr, 1)?, v.u(tr, 2)?);
            let (at, w) = (tr.and_k(at, 31), tr.and_k(w, 31));
            let r = field(tr, a, at, w, v.op == 0x149);
            v.put(tr, r);
        }
        // v_bfi_b32: the second where the first has ones, else the third.
        0x14A => {
            let (m, a, b) = (v.u(tr, 0)?, v.u(tr, 1)?, v.u(tr, 2)?);
            let n = tr.make(u, Op::Not, &[m]);
            let (x, y) = (tr.and(m, a), tr.and(n, b));
            let r = tr.op2(Op::BitwiseOr, x, y);
            v.put(tr, r);
        }
        // The least, greatest and middle of three: floats, signed, unsigned numbers.
        0x151 | 0x154 | 0x157 => {
            let (a, b, c) = (v.f(tr, 0)?, v.f(tr, 1)?, v.f(tr, 2)?);
            let r = match v.op {
                0x151 => {
                    let m = least(tr, a, b);
                    least(tr, m, c)
                }
                0x154 => {
                    let m = greatest(tr, a, b);
                    greatest(tr, m, c)
                }
                _ => middle(tr, a, b, c),
            };
            v.put_f(tr, r);
        }
        0x152 | 0x153 | 0x155 | 0x156 | 0x158 | 0x159 => {
            let (a, b, c) = (v.u(tr, 0)?, v.u(tr, 1)?, v.u(tr, 2)?);
            let (lo, hi) = if matches!(v.op, 0x152 | 0x155 | 0x158) { (GL::SMin, GL::SMax) } else { (GL::UMin, GL::UMax) };
            let r = match v.op {
                0x152 | 0x153 | 0x155 | 0x156 => {
                    let op = if v.op <= 0x153 { lo } else { hi };
                    let m = tr.glsl(u, op, &[a, b]);
                    tr.glsl(u, op, &[m, c])
                }
                _ => {
                    let (x, y) = (tr.glsl(u, lo, &[a, b]), tr.glsl(u, hi, &[a, b]));
                    let y = tr.glsl(u, lo, &[y, c]);
                    tr.glsl(u, hi, &[x, y])
                }
            };
            v.put(tr, r);
        }
        // v_sad_u32: how far two numbers are apart, with a third added. (With a 0, a plain sum of two.)
        0x15D => {
            let (a, b, c) = (v.u(tr, 0)?, v.u(tr, 1)?, v.u(tr, 2)?);
            let d = if tr.known(b) == Some(0) {
                a
            } else if tr.known(a) == Some(0) {
                b
            } else {
                let (hi, lo) = (tr.glsl(u, GL::UMax, &[a, b]), tr.glsl(u, GL::UMin, &[a, b]));
                tr.op2(Op::ISub, hi, lo)
            };
            let r = tr.add(d, c);
            v.put(tr, r);
        }
        0x169 | 0x16B => {
            let (a, b) = (v.u(tr, 0)?, v.u(tr, 1)?);
            let r = tr.op2(Op::IMul, a, b);
            v.put(tr, r);
        }
        0x16A | 0x16C => {
            let (a, b) = (v.u(tr, 0)?, v.u(tr, 1)?);
            let (_, r) = product(tr, a, b, v.op == 0x16C);
            v.put(tr, r);
        }
        // v_mad_u64_u32: a product of 64 bits, with 64 bits added.
        0x176 => {
            let (a, b) = (v.u(tr, 0)?, v.u(tr, 1)?);
            let (clo, chi) = pair(tr, i, i.src(2))?;
            let (lo, hi) = product(tr, a, b, false);
            let (lo, c) = with_carry(tr, lo, clo, None, false);
            let (hi, c) = with_carry(tr, hi, chi, Some(c), false);
            let d = i.vdst() as u32;
            tr.set_v(d, lo);
            tr.set_v(d + 1, hi);
            put_mask(tr, i.sdst() as u32, c);
        }
        0x180 => {}
        0x181 => {
            let a = v.moved(tr, 0)?;
            v.put(tr, a);
        }
        // v_readfirstlane_b32: programs go once round a loop for each value their lanes have; here a lane's own comes first.
        0x182 => {
            let a = tr.operand(i, i.src(0))?;
            tr.set_s(i.vdst() as u32, a);
        }
        0x185 | 0x186 => {
            let a = v.u(tr, 0)?;
            let r = tr.make(f, if v.op == 0x185 { Op::ConvertSToF } else { Op::ConvertUToF }, &[a]);
            v.put_f(tr, r);
        }
        0x187 | 0x188 | 0x18C | 0x18D => {
            let mut a = v.f(tr, 0)?;
            if v.op == 0x18C {
                let half = tr.f(0.5);
                a = tr.float2(Op::FAdd, a, half);
            }
            if v.op >= 0x18C {
                a = tr.glsl(f, GL::Floor, &[a]);
            }
            let r = whole(tr, a, v.op != 0x187);
            v.put(tr, r);
        }
        0x18A => {
            let a = v.f(tr, 0)?;
            let zero = tr.f(0.0);
            let both = tr.vector(tr.t.v2f, &[a, zero]);
            let r = tr.glsl(u, GL::PackHalf2x16, &[both]);
            v.put(tr, r);
        }
        0x18B => {
            let a = v.u(tr, 0)?;
            let both = tr.glsl(tr.t.v2f, GL::UnpackHalf2x16, &[a]);
            let r = tr.part(f, both, 0);
            v.put_f(tr, r);
        }
        // v_cvt_f32_ubyte0 to 3
        0x191..=0x194 => {
            let a = v.u(tr, 0)?;
            let (at, w) = (tr.u((v.op - 0x191) as u32 * 8), tr.u(8));
            let x = tr.make(u, Op::BitFieldUExtract, &[a, at, w]);
            let r = tr.make(f, Op::ConvertUToF, &[x]);
            v.put_f(tr, r);
        }
        0x1A0..=0x1B6 => {
            let a = v.f(tr, 0)?;
            let Some(r) = function(tr, v.op, a) else { return Err(unknown(i)) };
            v.put_f(tr, r);
        }
        0x1B7..=0x1BB => {
            let a = v.u(tr, 0)?;
            let r = match v.op {
                0x1B7 => tr.make(u, Op::Not, &[a]),
                0x1B8 => tr.make(u, Op::BitReverse, &[a]),
                0x1B9 => from_the_top(tr, GL::FindUMsb, a),
                0x1BA => tr.glsl(u, GL::FindILsb, &[a]),
                _ => from_the_top(tr, GL::FindSMsb, a),
            };
            v.put(tr, r);
        }
        // v_movrels_b32: the register as many places behind the source as M0 says (an array in registers).
        0x1C3 => {
            let m0 = tr.s(OP_M0 as u32);
            let m0 = tr.as_u(m0);
            // (The index says how far it can reach, or the registers do.)
            let first = i.src(0).checked_sub(OP_VGPR0).ok_or_else(|| unknown(i))? as u32;
            let last = match (tr.most(m0), tr.facts.table(i.pc)) {
                (m, _) if m < super::regs::MOVREL_SPAN => m,
                (_, n) if n > 1 => n - 1,
                _ => return Err(format!("{:#x}: an array in registers read at an unbounded place", i.pc)),
            };
            let mut r = tr.v(first + last);
            for k in (0..last).rev() {
                let (kk, x) = (tr.u(k), tr.v(first + k));
                let here = tr.is(Op::IEqual, m0, kk);
                r = tr.pick(here, x, r);
            }
            v.put(tr, r);
        }
        // What the PS4 Pro's chip adds: sums, shifts and logic of three.
        0x346 | 0x347 | 0x36D | 0x36F | 0x371 | 0x372 => {
            let (a, b, c) = (v.u(tr, 0)?, v.u(tr, 1)?, v.u(tr, 2)?);
            let (first, second) = match v.op {
                0x346 => (Op::ShiftLeftLogical, Op::IAdd),
                0x347 => (Op::IAdd, Op::ShiftLeftLogical),
                0x36D => (Op::IAdd, Op::IAdd),
                0x36F => (Op::ShiftLeftLogical, Op::BitwiseOr),
                0x371 => (Op::BitwiseAnd, Op::BitwiseOr),
                _ => (Op::BitwiseOr, Op::BitwiseOr),
            };
            let by = |tr: &mut T, op: Op, k: Word| if op == Op::ShiftLeftLogical { tr.and_k(k, 31) } else { k };
            let b = by(tr, first, b);
            let x = tr.op2(first, a, b);
            let c = by(tr, second, c);
            let r = tr.op2(second, x, c);
            v.put(tr, r);
        }
        _ => return Err(unknown(i)),
    }
    Ok(())
}

/// A number's low 24 bits, as a whole one.
fn low24(tr: &mut T, v: Word, signed: bool) -> Word {
    if tr.most(v) < if signed { 1 << 23 } else { 1 << 24 } {
        return v;
    }
    if let Some(k) = tr.known(v).filter(|_| signed) {
        return tr.u(((k << 8) as i32 >> 8) as u32);
    }
    let (zero, w) = (tr.u(0), tr.u(24));
    if signed { tr.make(tr.t.u, Op::BitFieldSExtract, &[v, zero, w]) } else { tr.and_k(v, 0xFF_FFFF) }
}

/// A product's lower and upper half.
fn product(tr: &mut T, a: Word, b: Word, signed: bool) -> (Word, Word) {
    let u = tr.t.u;
    let both = tr.b.type_struct([u, u]);
    let r = tr.make(both, if signed { Op::SMulExtended } else { Op::UMulExtended }, &[a, b]);
    (tr.part(u, r, 0), tr.part(u, r, 1))
}

/// A float's whole part as a number: held within what a number can be, 0 for what is not a number.
fn whole(tr: &mut T, v: Word, signed: bool) -> Word {
    let (f, u) = (tr.t.f, tr.t.u);
    if !signed {
        let (lo, hi) = (tr.f(0.0), tr.f(4294967040.0));
        let v = tr.glsl(f, GL::NClamp, &[v, lo, hi]);
        return tr.make(u, Op::ConvertFToU, &[v]);
    }
    let (lo, hi, zero) = (tr.f(-2147483648.0), tr.f(2147483520.0), tr.u(0));
    let held = tr.glsl(f, GL::NClamp, &[v, lo, hi]);
    let n = tr.make(u, Op::ConvertFToS, &[held]);
    let number = tr.is(Op::FOrdEqual, v, v);
    tr.pick(number, n, zero)
}

/// The middle of three floats; with one that is not a number, the least of the others.
fn middle(tr: &mut T, a: Word, b: Word, c: Word) -> Word {
    // Holding a value between two constants, the usual case: only the value can be something else than a number.
    let known = |tr: &T, v: Word| tr.known(v).map(f32::from_bits).filter(|k| !k.is_nan());
    for (v, p, q) in [(a, b, c), (b, a, c), (c, a, b)] {
        if let (Some(x), Some(y)) = (known(tr, p), known(tr, q)) {
            let (lo, hi) = if x <= y { (p, q) } else { (q, p) };
            let r = tr.glsl(tr.t.f, GL::NClamp, &[v, lo, hi]);
            if x.abs().max(y.abs()) <= 65504.0 {
                tr.small.insert(r);
            }
            return r;
        }
    }
    let (lo, hi) = (least(tr, a, b), greatest(tr, a, b));
    let m = least(tr, hi, c);
    let m = greatest(tr, lo, m);
    let smallest = least(tr, lo, c);
    let all = [a, b, c].map(|v| tr.is(Op::FOrdEqual, v, v));
    let numbers = tr.both(all[0], all[1]);
    let numbers = tr.both(numbers, all[2]);
    tr.pick(numbers, m, smallest)
}

/// A float as the half below it in size, still a float: the console's way of writing colours. A finite value too large for a
/// half becomes the largest one, infinity stays.
pub fn cut_to_half(tr: &mut T, v: Word) -> Word {
    if let Some(k) = tr.known(v) {
        let size = k & 0x7FFF_FFFF;
        let size = if size < 0x7F80_0000 { size.min(65504f32.to_bits()) } else { size };
        return tr.f(f32::from_bits(k & 0x8000_0000 | size & !0x1FFF));
    }
    let bits = tr.as_u(v);
    let r = if tr.small.contains(&v) {
        tr.and_k(bits, !0x1FFF)
    } else {
        let size = tr.and_k(bits, 0x7FFF_FFFF);
        let (inf, top) = (tr.u(0x7F80_0000), tr.u(65504f32.to_bits()));
        let finite = tr.is(Op::ULessThan, size, inf);
        let held = tr.glsl(tr.t.u, GL::UMin, &[size, top]);
        let size = tr.pick(finite, held, size);
        let (size, sign) = (tr.and_k(size, !0x1FFF), tr.and_k(bits, 0x8000_0000));
        tr.op2(Op::BitwiseOr, size, sign)
    };
    let r = tr.as_f(r);
    tr.small.insert(r);
    r
}

/// Functions of one float, by the opcode.
fn function(tr: &mut T, op: u16, a: Word) -> Option<Word> {
    let f = tr.t.f;
    Some(match op {
        0x1A0 => tr.glsl(f, GL::Fract, &[a]),
        0x1A1 => tr.glsl(f, GL::Trunc, &[a]),
        0x1A2 => tr.glsl(f, GL::Ceil, &[a]),
        0x1A3 => tr.glsl(f, GL::RoundEven, &[a]),
        0x1A4 => tr.glsl(f, GL::Floor, &[a]),
        0x1A5 => tr.glsl(f, GL::Exp2, &[a]),
        0x1A7 => tr.glsl(f, GL::Log2, &[a]),
        0x1AA | 0x1AB => {
            let one = tr.f(1.0);
            tr.float2(Op::FDiv, one, a)
        }
        0x1AE => tr.glsl(f, GL::InverseSqrt, &[a]),
        0x1B3 => tr.glsl(f, GL::Sqrt, &[a]),
        // Sine and cosine count in turns, and give 0 beyond 256 of them. (The fraction first: drivers are only exact near 0.)
        0x1B5 | 0x1B6 => {
            let (turn, far, zero) = (tr.f(std::f32::consts::TAU), tr.f(256.0), tr.f(0.0));
            let x = tr.glsl(f, GL::Fract, &[a]);
            let x = tr.float2(Op::FMul, x, turn);
            let r = tr.glsl(f, if op == 0x1B5 { GL::Sin } else { GL::Cos }, &[x]);
            let size = absolute(tr, a);
            let out = tr.is(Op::FOrdGreaterThan, size, far);
            tr.pick(out, zero, r)
        }
        _ => return None,
    })
}

/// `v_cubeid`, `v_cubesc`, `v_cubetc`, `v_cubema_f32`: the face of a cube a direction hits, where on it, and twice the length
/// along its axis.
fn cube(tr: &mut T, op: u16, x: Word, y: Word, z: Word) -> Word {
    let (ax, ay, az) = (absolute(tr, x), absolute(tr, y), absolute(tr, z));
    let zero = tr.f(0.0);
    let (a, b) = (tr.is(Op::FOrdGreaterThanEqual, az, ax), tr.is(Op::FOrdGreaterThanEqual, az, ay));
    let on_z = tr.both(a, b);
    // (Asked only where z isn't the one.)
    let on_y = tr.is(Op::FOrdGreaterThanEqual, ay, ax);
    let by_axis = |tr: &mut T, on: [Word; 3]| {
        let v = tr.pick(on_y, on[1], on[0]);
        tr.pick(on_z, on[2], v)
    };
    let minus = [x, y, z].map(|v| tr.is(Op::FOrdLessThan, v, zero));
    let (nx, ny, nz) = (negative(tr, x), negative(tr, y), negative(tr, z));
    match op {
        0x144 => {
            let mut on = [0; 3];
            for k in 0..3 {
                let (p, n) = (tr.f(k as f32 * 2.0), tr.f(k as f32 * 2.0 + 1.0));
                on[k] = tr.pick(minus[k], n, p);
            }
            by_axis(tr, on)
        }
        0x145 => {
            let (sx, sz) = (tr.pick(minus[0], z, nz), tr.pick(minus[2], nx, x));
            by_axis(tr, [sx, x, sz])
        }
        0x146 => {
            let ty = tr.pick(minus[1], nz, z);
            by_axis(tr, [ny, ty, ny])
        }
        _ => {
            let m = by_axis(tr, [ax, ay, az]);
            let two = tr.f(2.0);
            tr.float2(Op::FMul, m, two)
        }
    }
}
