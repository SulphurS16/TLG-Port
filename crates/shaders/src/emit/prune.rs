//! Drops what nothing uses from a finished module: values, constants, types and variables. The translation may then write down
//! every result an instruction has (carries, SCC, phis of registers nobody reads again) and leave it to this.

use super::R;
use rspirv::dr::{Instruction, Module, Operand};
use rspirv::spirv::{Decoration, Op, Word};

/// Whether an instruction is there for more than its result.
fn acts(i: &Instruction) -> bool {
    i.result_id.is_none()
        || matches!(
            i.class.opcode,
            Op::AtomicLoad
                | Op::AtomicExchange
                | Op::AtomicCompareExchange
                | Op::AtomicIAdd
                | Op::AtomicISub
                | Op::AtomicSMin
                | Op::AtomicUMin
                | Op::AtomicSMax
                | Op::AtomicUMax
                | Op::AtomicAnd
                | Op::AtomicOr
                | Op::AtomicXor
        )
}

fn ids(i: &Instruction) -> impl Iterator<Item = Word> + '_ {
    i.result_type.into_iter().chain(i.operands.iter().filter_map(|o| match o {
        Operand::IdRef(w) | Operand::IdScope(w) | Operand::IdMemorySemantics(w) => Some(*w),
        _ => None,
    }))
}

/// Prunes a module of one function. `position`: the value that becomes the vertex's position; `absent`: stand-ins for what a
/// program is never given as a number, so it must not have used them. Returns the variables left.
pub fn prune(m: &mut Module, position: Option<Word>, absent: &[Word]) -> R<Vec<Word>> {
    let bound = m.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.instructions).chain(&m.types_global_values).filter_map(|i| i.result_id).max().unwrap_or(0) as usize + 1;
    // Where each value is made: a block and place in it, or a global's place.
    const NOWHERE: (u32, u32) = (u32::MAX, u32::MAX);
    const GLOBAL: u32 = u32::MAX - 1;
    let mut made = vec![NOWHERE; bound];
    let f = &mut m.functions[0];
    for (k, i) in m.types_global_values.iter().enumerate() {
        if let Some(id) = i.result_id {
            made[id as usize] = (GLOBAL, k as u32);
        }
    }
    for (b, block) in f.blocks.iter().enumerate() {
        for (k, i) in block.instructions.iter().enumerate() {
            if let Some(id) = i.result_id {
                made[id as usize] = (b as u32, k as u32);
            }
        }
    }
    let find = |id: Word| -> Option<&Instruction> {
        match made.get(id as usize) {
            Some(&(GLOBAL, k)) => Some(&m.types_global_values[k as usize]),
            Some(&(b, k)) if b != u32::MAX => Some(&f.blocks[b as usize].instructions[k as usize]),
            _ => None,
        }
    };
    let mut used = vec![false; bound];
    let mut work: Vec<Word> = f.blocks.iter().flat_map(|b| &b.instructions).filter(|i| acts(i)).flat_map(|i| i.result_id.into_iter().chain(ids(i)).collect::<Vec<_>>()).collect();
    work.extend(f.def.iter().flat_map(ids));
    // (The function's own type.)
    work.extend(f.def.iter().flat_map(|d| &d.operands).filter_map(|o| if let Operand::IdRef(w) = o { Some(*w) } else { None }));
    while let Some(id) = work.pop() {
        if absent.contains(&id) {
            return Err("an interpolation weight or a descriptor's word is used as a number".into());
        }
        if id as usize >= bound || used[id as usize] {
            continue;
        }
        used[id as usize] = true;
        if let Some(i) = find(id) {
            work.extend(ids(i));
        }
    }
    // What the position comes from is worked out step by step, as written: passes drawn by different programs meet at equal
    // depth, so a driver must not melt a product into a sum in one of them only.
    let mut exact = Vec::new();
    if let Some(p) = position {
        let (mut seen, mut work) = (vec![false; bound], vec![p]);
        while let Some(id) = work.pop() {
            if id as usize >= bound || std::mem::replace(&mut seen[id as usize], true) || made[id as usize].0 == GLOBAL {
                continue;
            }
            let Some(i) = find(id) else { continue };
            if matches!(i.class.opcode, Op::FAdd | Op::FSub | Op::FMul) {
                exact.push(id);
            }
            work.extend(ids(i));
        }
    }
    let keep = |i: &Instruction| i.result_id.is_none_or(|id| used[id as usize]);
    for b in &mut f.blocks {
        b.instructions.retain(|i| keep(i));
    }
    m.types_global_values.retain(|i| keep(i));
    m.annotations.retain(|i| match i.operands.first() {
        Some(Operand::IdRef(w)) => used.get(*w as usize).copied().unwrap_or(false),
        _ => true,
    });
    m.annotations.extend(exact.into_iter().map(|id| Instruction::new(Op::Decorate, None, None, vec![Operand::IdRef(id), Operand::Decoration(Decoration::NoContraction)])));
    Ok(m.types_global_values.iter().filter(|i| i.class.opcode == Op::Variable).filter_map(|i| i.result_id).collect())
}
