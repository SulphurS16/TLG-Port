//! Buffers: constant buffers, the program's own constants, and everything read and written by element and byte.

use super::images::texel;
use super::{R, T, entry_of, must, unknown};
use crate::program::{class, usage};
use crate::slots::{self, EntryKind, Origin, Slot};
use crate::{BUFFERS, Num, PUSH_WORDS, SET_CONSTANTS, SET_TABLE, STORAGE_TEXELS, TEXELS, region};
use gcn::analysis::ScalarLoad;
use gcn::{Enc, Inst};
use rspirv::dr::{Instruction, Operand};
use rspirv::spirv::{self, Capability, Decoration, GlslStd450Op as GL, Op, Scope, StorageClass, Word};
use std::collections::HashMap;

#[derive(Default)]
pub struct Memory {
    /// The index of each entry of the stage's table.
    pub entries: Vec<Word>,
    constants: Vec<Word>,
    /// `Options::numbers`, as they were at the program's start.
    pub numbers: Vec<Word>,
    /// The program's own constants as an array, for places it works out.
    own: Word,
    /// The table of buffers as the program reads them, and as it writes them: the variable and the type of its elements.
    buffers: [Option<(Word, Word)>; 2],
    /// The same for buffers that are read in rows of four words.
    rows: Word,
    /// `Options::many`: the buffer each constant buffer lies in and the row it begins at, and the group's number within its dispatch.
    placed: Vec<(Word, Word)>,
    pub local: Option<Word>,
    texels: HashMap<EntryKind, (Word, Word)>,
    /// Whether it writes buffers.
    pub writes: bool,
    /// Compute programs: whether what they read may be what they write, and whether lanes may wait for each other's words.
    shared: bool,
    coherent: bool,
}

/// What an access reaches.
#[derive(Clone, Copy)]
enum Reached {
    Constants(usize),
    /// The program's own constants, from this byte on.
    Own(u32),
    Buffer(usize),
}

impl T<'_> {
    fn bound(&mut self, ty: Word, class: StorageClass, set: u32, binding: u32) -> Word {
        let v = self.global(ty, class, None);
        self.b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(set)]);
        self.b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(binding)]);
        v
    }
    /// The array of set 0 at `binding`, seen as elements of `ty`.
    pub fn table(&mut self, binding: u32, ty: Word, class: StorageClass) -> Word {
        self.need(Capability::RuntimeDescriptorArray);
        let array = self.b.type_runtime_array(ty);
        self.bound(array, class, SET_TABLE, binding)
    }
    /// A structure with one member at its beginning, laid out for the device. Each call makes a type of its own.
    fn block(&mut self, member: Word) -> Word {
        self.block_from(member, 0)
    }
    /// The same with the member at a later byte.
    fn block_from(&mut self, member: Word, at: u32) -> Word {
        let id = self.b.id();
        self.b.module_mut().types_global_values.push(Instruction::new(Op::TypeStruct, None, Some(id), vec![Operand::IdRef(member)]));
        self.b.decorate(id, Decoration::Block, []);
        self.b.member_decorate(id, 0, Decoration::Offset, [Operand::LiteralBit32(at)]);
        id
    }
    fn rows(&mut self, op: Op, element: Word, n: Option<u32>, stride: u32) -> Word {
        let n = n.map(|n| self.u(n));
        let id = self.b.id();
        let operands = [element].into_iter().chain(n).map(Operand::IdRef).collect();
        self.b.module_mut().types_global_values.push(Instruction::new(op, None, Some(id), operands));
        self.b.decorate(id, Decoration::ArrayStride, [Operand::LiteralBit32(stride)]);
        id
    }
}

/// Declares the program's constant buffers, reads its table's indices, and puts what there is of the descriptors in the user
/// registers.
pub fn begin(tr: &mut T, code: &[Inst]) {
    tr.stage.absent = std::array::from_fn(|_| tr.b.id());
    // Only compute programs write here, so only they can find their own writes in what they read.
    let writes = tr.map.table.iter().any(|e| matches!(e.kind, EntryKind::RwBuffer | EntryKind::RwTexels(_) | EntryKind::Counter));
    tr.memory.shared = tr.compute() && writes;
    tr.memory.coherent = code.iter().any(|i| i.enc == Enc::Sopp && i.op == 10 || i.enc == Enc::Mubuf && (48..=61).contains(&i.op));
    let u = tr.t.u;
    let (region, n) = (region(tr.p.stage), tr.map.table.len() as u32);
    if tr.o.many && tr.compute() {
        many(tr);
    } else if n > 0 {
        // (Its own part of them: a stage isn't given the others'.)
        let words = tr.rows(Op::TypeArray, u, Some(region.words), 4);
        let block = tr.block_from(words, region.word * 4);
        let push = tr.global(block, StorageClass::PushConstant, None);
        for k in 0..n {
            let (zero, at) = (tr.u(0), tr.u(k / 2));
            let p = tr.at(u, StorageClass::PushConstant, push, &[zero, at]);
            let w = tr.load_once(u, p);
            let v = if k % 2 == 0 { tr.and_k(w, 0xFFFF) } else { tr.shr_k(w, 16) };
            tr.memory.entries.push(v);
        }
    }
    let bound = tr.memory.local.is_none();
    for c in tr.map.constants.iter().filter(|_| bound) {
        let rows = tr.rows(Op::TypeArray, tr.t.v4u, Some(c.bytes.div_ceil(16).max(1)), 16);
        let block = tr.block(rows);
        let v = tr.bound(block, StorageClass::Uniform, SET_CONSTANTS, c.binding);
        tr.memory.constants.push(v);
    }
    if let Some(k) = tr.map.constants.iter().position(|c| c.slot == crate::NUMBERS) {
        for n in 0..tr.o.numbers.len() as u32 {
            let at = tr.u(n * 4);
            let v = load(tr, Reached::Constants(k), at);
            let v = tr.as_f(v);
            tr.memory.numbers.push(v);
        }
    }
    if tr.map.of.iter().any(|s| matches!(s, Slot::Embedded(_))) {
        let words: Vec<Word> = tr.p.embedded.iter().map(|&w| tr.u(w)).collect();
        let n = tr.u(words.len() as u32);
        let array = tr.b.type_array(u, n);
        let first = tr.b.constant_composite(array, words);
        tr.memory.own = tr.global(array, StorageClass::Private, Some(first));
    }
    for x in tr.p.usage.iter().filter(|x| x.register < 16 && matches!(x.kind, usage::RESOURCE | usage::RW_RESOURCE)) {
        descriptor(tr, x.register as u32, Some(Origin::Slot(x.kind, x.slot as u32)));
    }
}

/// One dispatch does many (`Options::many`): which of them this group belongs to, and what that is told.
fn many(tr: &mut T) {
    let (u, zero) = (tr.t.u, tr.u(0));
    let words = tr.rows(Op::TypeArray, u, Some(PUSH_WORDS), 4);
    let block = tr.block(words);
    let push = tr.global(block, StorageClass::PushConstant, None);
    let [table, pieces, groups]: [Word; 3] = std::array::from_fn(|k| {
        let at = tr.u(k as u32);
        let p = tr.at(u, StorageClass::PushConstant, push, &[zero, at]);
        tr.load_once(u, p)
    });
    let group = tr.built_in(spirv::BuiltIn::WorkgroupId);
    let group = tr.part(u, group, 0);
    let at = tr.add(groups, group);
    let (row, column) = (tr.shr_k(at, 2), tr.and_k(at, 3));
    let v = row_of(tr, table, row);
    let v = tr.make(u, Op::VectorExtractDynamic, &[v, column]);
    let (piece, local) = (tr.and_k(v, 0xFFFF), tr.shr_k(v, 16));
    tr.memory.local = Some(local);
    let (entries, constants) = (tr.map.table.len(), tr.map.constants.len());
    let first = tr.mul_k(piece, crate::piece_rows(entries, constants) as u32);
    let first = tr.add(pieces, first);
    let told = |tr: &mut T, k: usize| {
        let row = tr.add_k(first, k as u32 / 4);
        let v = row_of(tr, table, row);
        tr.part(u, v, k as u32 % 4)
    };
    for k in 0..entries {
        let w = told(tr, k / 2);
        let v = if k % 2 == 0 { tr.and_k(w, 0xFFFF) } else { tr.shr_k(w, 16) };
        tr.memory.entries.push(v);
    }
    let from = entries.div_ceil(2);
    for k in 0..constants {
        let placed = (told(tr, from + 2 * k), told(tr, from + 2 * k + 1));
        tr.memory.placed.push(placed);
    }
}
/// Row `row` of a storage buffer nobody writes.
fn row_of(tr: &mut T, buffer: Word, row: Word) -> Word {
    if tr.memory.rows == 0 {
        let rows = tr.rows(Op::TypeRuntimeArray, tr.t.v4u, None, 16);
        let block = tr.block(rows);
        tr.need(Capability::StorageBufferArrayDynamicIndexing);
        let v = tr.table(BUFFERS, block, StorageClass::StorageBuffer);
        tr.b.decorate(v, Decoration::NonWritable, []);
        if tr.memory.shared {
            tr.b.decorate(v, Decoration::Aliased, []);
        }
        tr.memory.rows = v;
    }
    let (var, zero) = (tr.memory.rows, tr.u(0));
    let p = tr.at(tr.t.v4u, StorageClass::StorageBuffer, var, &[buffer, zero, row]);
    tr.load_once(tr.t.v4u, p)
}

/// A descriptor in registers from `d` on. Its words are never numbers but one: how many elements a buffer has, which programs
/// hold against the index of what they write.
fn descriptor(tr: &mut T, d: u32, of: Option<Origin>) {
    for k in 0..4 {
        tr.set_s(d + k, tr.stage.absent[4]);
    }
    let Some(Origin::Slot(kind, slot)) = of else { return };
    if let Some(n) = elements_of(tr, kind, slot) {
        tr.set_s(d + 2, n);
    }
}

/// How many elements the buffer in a slot has, if one is there. (From the size that is bound.)
fn elements_of(tr: &mut T, kind: u8, slot: u32) -> Option<Word> {
    let here = |k: EntryKind| match kind {
        usage::RESOURCE => matches!(k, EntryKind::Buffer | EntryKind::Texels(_)),
        usage::RW_RESOURCE => matches!(k, EntryKind::RwBuffer | EntryKind::RwTexels(_)),
        _ => false,
    };
    let k = tr.map.table.iter().position(|e| e.slot as u32 == slot && here(e.kind))?;
    let e = tr.map.table[k];
    if matches!(e.kind, EntryKind::Texels(_) | EntryKind::RwTexels(_)) {
        let (image, _) = texels(tr, k);
        tr.need(Capability::ImageQuery);
        return Some(tr.make(tr.t.u, Op::ImageQuerySize, &[image]));
    }
    let words = length(tr, k);
    // (Without elements the count is of bytes.)
    Some(match e.stride {
        0 => tr.mul_k(words, 4),
        s if s.is_power_of_two() => tr.shr_k(words, (s / 4).trailing_zeros()),
        s => {
            let s = tr.u(s / 4);
            tr.op2(Op::UDiv, words, s)
        }
    })
}

// ---------------------------------------------------------------------------
// Words

/// A pointer to word `at` of the buffer of entry `k`.
pub fn word(tr: &mut T, k: usize, at: Word) -> Word {
    let written = matches!(tr.map.table[k].kind, EntryKind::RwBuffer | EntryKind::Counter);
    let (var, _) = buffers(tr, written);
    let (zero, index) = (tr.u(0), tr.memory.entries[k]);
    tr.at(tr.t.u, StorageClass::StorageBuffer, var, &[index, zero, at])
}

fn buffers(tr: &mut T, written: bool) -> (Word, Word) {
    if let Some(b) = tr.memory.buffers[written as usize] {
        return b;
    }
    let words = tr.rows(Op::TypeRuntimeArray, tr.t.u, None, 4);
    let block = tr.block(words);
    tr.need(Capability::StorageBufferArrayDynamicIndexing);
    let v = tr.table(BUFFERS, block, StorageClass::StorageBuffer);
    if !written {
        tr.b.decorate(v, Decoration::NonWritable, []);
    } else if tr.memory.coherent {
        tr.b.decorate(v, Decoration::Coherent, []);
    }
    if tr.memory.shared {
        tr.b.decorate(v, Decoration::Aliased, []);
    }
    *tr.memory.buffers[written as usize].insert((v, block))
}

/// The words the buffer of entry `k` has.
fn length(tr: &mut T, k: usize) -> Word {
    let written = matches!(tr.map.table[k].kind, EntryKind::RwBuffer | EntryKind::Counter);
    let (var, block) = buffers(tr, written);
    let index = tr.memory.entries[k];
    let p = tr.at(block, StorageClass::StorageBuffer, var, &[index]);
    tr.push(Op::ArrayLength, Some(tr.t.u), vec![Operand::IdRef(p), Operand::LiteralBit32(0)])
}

/// Word `at` (a byte address) of what an access reaches; zero past its end.
fn load(tr: &mut T, from: Reached, at: Word) -> Word {
    let (u, zero) = (tr.t.u, tr.u(0));
    match from {
        Reached::Constants(k) if tr.memory.local.is_some() => {
            let rows = tr.map.constants[k].bytes.div_ceil(16).max(1);
            let (buffer, first) = tr.memory.placed[k];
            let row = tr.shr_k(at, 4);
            if tr.known(row).is_some_and(|r| r >= rows) {
                return zero;
            }
            // (What lies behind it is something else's: the device doesn't stop there.)
            let (held, inside) = within(tr, row, rows);
            let row = tr.add(first, held);
            let v = row_of(tr, buffer, row);
            let v = match if tr.zeros(at) >= 4 { Some(0) } else { tr.known(at).map(|a| a >> 2 & 3) } {
                Some(c) => tr.part(u, v, c),
                None => {
                    let c = tr.shr_k(at, 2);
                    let c = tr.and_k(c, 3);
                    tr.make(u, Op::VectorExtractDynamic, &[v, c])
                }
            };
            tr.pick(inside, v, zero)
        }
        Reached::Constants(k) => {
            let rows = tr.map.constants[k].bytes.div_ceil(16).max(1);
            let var = tr.memory.constants[k];
            let row = tr.shr_k(at, 4);
            // (A place in the row that is known: the whole row is read once.)
            let column = if tr.zeros(at) >= 4 { Some(0) } else { tr.known(at).map(|a| a >> 2 & 3) };
            let (held, inside) = hold(tr, row, rows);
            let v = match column {
                Some(_) if tr.known(row).is_some_and(|r| r >= rows) => return zero,
                Some(c) => {
                    let p = tr.at(tr.t.v4u, StorageClass::Uniform, var, &[zero, held]);
                    let v = tr.load_once(tr.t.v4u, p);
                    tr.part(u, v, c)
                }
                None => {
                    let c = tr.shr_k(at, 2);
                    let c = tr.and_k(c, 3);
                    let p = tr.at(u, StorageClass::Uniform, var, &[zero, held, c]);
                    tr.load_once(u, p)
                }
            };
            tr.pick(inside, v, zero)
        }
        Reached::Own(first) => {
            let a = tr.add_k(at, first);
            let words = tr.p.embedded.len() as u32;
            if let Some(a) = tr.known(a) {
                return tr.u(tr.p.embedded.get(a as usize / 4).copied().unwrap_or(0));
            }
            let w = tr.shr_k(a, 2);
            let last = tr.u(words - 1);
            let (held, count) = (tr.glsl(u, GL::UMin, &[w, last]), tr.u(words));
            let p = tr.at(u, StorageClass::Private, tr.memory.own, &[held]);
            let v = tr.load_once(u, p);
            let inside = tr.is(Op::ULessThan, w, count);
            tr.pick(inside, v, zero)
        }
        Reached::Buffer(k) => {
            let w = tr.shr_k(at, 2);
            if tr.o.robust {
                let p = word(tr, k, w);
                return tr.push(Op::Load, Some(u), vec![Operand::IdRef(p)]);
            }
            let n = length(tr, k);
            let inside = tr.is(Op::ULessThan, w, n);
            tr.where_(inside, Some(zero), |tr| {
                let p = word(tr, k, w);
                tr.push(Op::Load, Some(u), vec![Operand::IdRef(p)])
            })
        }
    }
}

/// A row within a constant buffer, and whether it was: looked up where the device doesn't.
fn hold(tr: &mut T, row: Word, rows: u32) -> (Word, Word) {
    if tr.o.robust {
        return (row, tr.bool(true));
    }
    within(tr, row, rows)
}
fn within(tr: &mut T, row: Word, rows: u32) -> (Word, Word) {
    if tr.most(row) < rows {
        return (row, tr.bool(true));
    }
    let (last, n) = (tr.u(rows - 1), tr.u(rows));
    (tr.glsl(tr.t.u, GL::UMin, &[row, last]), tr.is(Op::ULessThan, row, n))
}

// ---------------------------------------------------------------------------
// Scalar loads

pub fn scalar(tr: &mut T, i: &Inst) -> R<()> {
    let d = i.sdst() as u32;
    if i.op >= 13 {
        return Err(unknown(i));
    }
    let n = 1 << (i.op & 7).min(4);
    if i.op < 8 {
        // Descriptors, and tables of them: slots take their place.
        let l = tr.plan.inst_load.get(&i.pc).map(|&k| &tr.plan.loads[k]);
        let what = |l: &ScalarLoad, word: u32| slots::behind(tr.p, &l.ptr, l.offset - word * 4).ok();
        if n >= 4 {
            let of = l.filter(|_| n == 4).and_then(|l| what(l, 0));
            for k in 0..n / 4 {
                descriptor(tr, d + k * 4, of);
            }
            return Ok(());
        }
        // One word of a descriptor: a buffer's third.
        let count = match l.filter(|l| n == 1 && l.offset % 16 == 8).and_then(|l| what(l, 2)) {
            Some(Origin::Slot(kind, slot)) => elements_of(tr, kind, slot),
            _ => None,
        };
        let count = count.ok_or_else(|| format!("{:#x}: {} of a descriptor's words", i.pc, i.name()))?;
        tr.set_s(d, count);
        return Ok(());
    }
    let from = reached(tr, i)?;
    let at = match i.smrd_const_offset() {
        Some(b) => tr.u(b),
        None => {
            let v = tr.s(i.smrd_offset());
            tr.as_u(v)
        }
    };
    for k in 0..n {
        let a = tr.add_k(at, k * 4);
        let v = load(tr, from, a);
        tr.set_s(d + k, v);
    }
    Ok(())
}

fn reached(tr: &T, i: &Inst) -> R<Reached> {
    let &(r, _) = tr.plan.inst_res.get(&i.pc).ok_or_else(|| format!("{:#x}: {} of an unknown buffer", i.pc, i.name()))?;
    Ok(match tr.map.of[r] {
        Slot::Constants(k) => Reached::Constants(k),
        Slot::Embedded(at) => Reached::Own(at),
        Slot::Entry(k) => Reached::Buffer(k),
    })
}

// ---------------------------------------------------------------------------
// Buffers by element and byte

pub fn buffer(tr: &mut T, i: &Inst) -> R<()> {
    if i.buf_lds() || i.buf_tfe() || i.buf_addr64() {
        return Err(format!("{:#x}: {} with lds, tfe or addr64", i.pc, i.name()));
    }
    let from = reached(tr, i)?;
    let kind = match from {
        Reached::Buffer(k) => Some(tr.map.table[k]),
        _ => None,
    };
    let mut r = i.mem_vaddr() as u32;
    let index = if i.buf_idxen() {
        r += 1;
        Some(tr.v_u(r - 1))
    } else {
        None
    };
    let mut at = tr.operand_u(i, i.buf_soffset())?;
    at = tr.add_k(at, i.buf_offset());
    if i.buf_offen() {
        let o = tr.v_u(r);
        at = tr.add(at, o);
    }
    if kind.is_some_and(|e| matches!(e.kind, EntryKind::Texels(_) | EntryKind::RwTexels(_))) {
        if tr.known(at) != Some(0) || i.enc != Enc::Mubuf || i.op > 7 {
            return Err(format!("{:#x}: {} of a converted buffer", i.pc, i.name()));
        }
        let index = index.unwrap_or_else(|| tr.u(0));
        let k = entry_of(tr, i, tr.plan.inst_res[&i.pc].0)?;
        return converted(tr, i, k, index);
    }
    // (Constant buffers have elements of 16 bytes.)
    let stride = kind.map_or(16, |e| e.stride);
    if let Some(x) = index {
        let x = tr.mul_k(x, stride);
        at = tr.add(at, x);
    }
    let data = i.mem_vdata() as u32;
    let typed = i.enc == Enc::Mtbuf;
    match i.op {
        0..=3 | 12..=15 if i.op < 4 || !typed => {
            let (n, has, one) = if i.op >= 12 {
                (super::regs::plain_words(i.op), 4, 0)
            } else {
                let (has, num) = elements(tr, i, from, typed)?;
                (i.op as u32 + 1, has, if num == Num::Float { 1.0f32.to_bits() } else { 1 })
            };
            for k in 0..n {
                // (Components an element lacks: 0, the fourth 1.)
                let v = if k < has {
                    let a = tr.add_k(at, k * 4);
                    load(tr, from, a)
                } else {
                    tr.u(if k == 3 { one } else { 0 })
                };
                tr.set_v(data + k, v);
            }
            Ok(())
        }
        4..=7 | 28..=31 if i.op < 8 || !typed => {
            let Reached::Buffer(k) = from else { return Err(unknown(i)) };
            let n = if i.op >= 28 { super::regs::plain_words(i.op) } else { (i.op as u32 - 3).min(elements(tr, i, from, typed)?.0) };
            let values: Vec<Word> = (0..n).map(|c| tr.v_u(data + c)).collect();
            let act = tr.active();
            tr.memory.writes = true;
            tr.where_(act, None, |tr| {
                let first = tr.shr_k(at, 2);
                // (Word by word, as the console drops only what lies past the end.)
                let end = if tr.o.robust { None } else { Some(length(tr, k)) };
                for (c, v) in values.into_iter().enumerate() {
                    let w = tr.add_k(first, c as u32);
                    let inside = match end {
                        Some(n) => tr.is(Op::ULessThan, w, n),
                        None => tr.bool(true),
                    };
                    tr.where_(inside, None, |tr| {
                        let p = word(tr, k, w);
                        must(tr.b.store(p, v, None, []));
                        0
                    });
                }
                0
            });
            Ok(())
        }
        50 | 51 | 53..=59 if !typed => {
            let Reached::Buffer(k) = from else { return Err(unknown(i)) };
            // (add, sub, smin, umin, smax, umax, and, or, xor, as the group memory counts them.)
            let op = [0, 1, 0, 5, 7, 6, 8, 9, 10, 11][i.op as usize - 50];
            let (v, act, old) = (tr.v_u(data), tr.active(), tr.v(data));
            tr.memory.writes = true;
            let w = tr.shr_k(at, 2);
            let go = if tr.o.robust {
                act
            } else {
                let n = length(tr, k);
                let inside = tr.is(Op::ULessThan, w, n);
                tr.both(act, inside)
            };
            let got = tr.where_(go, i.buf_glc().then_some(old), |tr| {
                let p = word(tr, k, w);
                super::lanes::atomic(tr, op, p, Scope::Device, v).expect("the list above holds known ones")
            });
            if i.buf_glc() {
                tr.set_v_anyway(data, got);
            }
            Ok(())
        }
        _ => Err(unknown(i)),
    }
}

/// How many components an element has, and the kind of number, for accesses that go by format: all of 32 bits here.
fn elements(tr: &T, i: &Inst, from: Reached, typed: bool) -> R<(u32, Num)> {
    if typed {
        let has = match i.mtbuf_dfmt() {
            4 => 1,
            11 => 2,
            13 => 3,
            14 => 4,
            f => return Err(format!("{:#x}: {} in format {f}", i.pc, i.name())),
        };
        return Ok((has, if matches!(i.mtbuf_nfmt(), 4 | 5) { Num::Uint } else { Num::Float }));
    }
    let Reached::Buffer(k) = from else { return Err(format!("{:#x}: {} of constants", i.pc, i.name())) };
    let e = tr.map.table[k];
    let usage = if e.kind == EntryKind::Buffer { usage::RESOURCE } else { usage::RW_RESOURCE };
    let x = slots::named(tr.p, usage, e.slot as u32).expect("the map found it");
    let (num, has) = class(x.element);
    Ok((has as u32, num))
}

/// The converted buffer of entry `k` as the device sees it, and its kind of numbers.
fn texels(tr: &mut T, k: usize) -> (Word, Num) {
    let kind = tr.map.table[k].kind;
    let (num, written) = match kind {
        EntryKind::Texels(n) => (n, false),
        EntryKind::RwTexels(n) => (n, true),
        _ => unreachable!("only asked for converted ones"),
    };
    let one = texel(tr, num).1;
    let (var, ty) = match tr.memory.texels.get(&kind) {
        Some(&t) => t,
        None => {
            tr.need(if written { Capability::ImageBuffer } else { Capability::SampledBuffer });
            tr.need(if written { Capability::StorageTexelBufferArrayDynamicIndexing } else { Capability::UniformTexelBufferArrayDynamicIndexing });
            let ty = tr.b.type_image(one, spirv::Dim::DimBuffer, 0, 0, 0, if written { 2 } else { 1 }, spirv::ImageFormat::Unknown, None);
            let v = tr.table(if written { STORAGE_TEXELS } else { TEXELS }, ty, StorageClass::UniformConstant);
            if written && tr.memory.coherent {
                tr.b.decorate(v, Decoration::Coherent, []);
            }
            tr.memory.texels.insert(kind, (v, ty));
            (v, ty)
        }
    };
    let entry = tr.memory.entries[k];
    let p = tr.at(ty, StorageClass::UniformConstant, var, &[entry]);
    (tr.load_once(ty, p), num)
}

/// An access to a typed buffer whose format isn't of 32 bits a component: the device converts.
fn converted(tr: &mut T, i: &Inst, k: usize, index: Word) -> R<()> {
    let written = matches!(tr.map.table[k].kind, EntryKind::RwTexels(_));
    let (image, num) = texels(tr, k);
    let (v4, one) = texel(tr, num);
    let inside = if tr.o.robust {
        tr.bool(true)
    } else {
        tr.need(Capability::ImageQuery);
        let n = tr.make(tr.t.u, Op::ImageQuerySize, &[image]);
        tr.is(Op::ULessThan, index, n)
    };
    let (n, data) = (i.op as u32 % 4 + 1, i.mem_vdata() as u32);
    if i.op < 4 {
        if written {
            tr.need(Capability::StorageImageReadWithoutFormat);
        }
        let none = tr.b.constant_null(v4);
        let none = tr.typed(none, v4);
        let op = if written { Op::ImageRead } else { Op::ImageFetch };
        let v = tr.where_(inside, Some(none), |tr| tr.push(op, Some(v4), vec![Operand::IdRef(image), Operand::IdRef(index)]));
        for c in 0..n {
            let x = tr.part(one, v, c);
            let x = if num == Num::Int { tr.as_u(x) } else { x };
            tr.set_v(data + c, x);
        }
        return Ok(());
    }
    tr.need(Capability::StorageImageWriteWithoutFormat);
    let parts: Vec<Word> = (0..4)
        .map(|c| {
            let v = if c < n { tr.v(data + c) } else { tr.u(0) };
            tr.seen_as(v, one)
        })
        .collect();
    let v = tr.vector(v4, &parts);
    let act = tr.active();
    let go = tr.both(act, inside);
    tr.where_(go, None, |tr| {
        must(tr.b.image_write(image, index, v, None, []));
        0
    });
    Ok(())
}
