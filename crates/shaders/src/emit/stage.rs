//! What a stage is given and what it gives: system values, vertex inputs, interpolated values, exports, discarded pixels.

use super::{R, T, must, unknown};
use crate::Num;
use crate::program::{Program, Stage, class, register, usage};
use gcn::{Enc, Inst};
use rspirv::dr::Operand;
use rspirv::spirv::{BuiltIn, Decoration, GlslStd450Op as GL, Op, StorageClass, Word};
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Default)]
pub struct Interface {
    built_ins: HashMap<BuiltIn, Word>,
    /// Stand-ins for what is in the registers but never a number: first a pixel's interpolation weights (perspective I and J,
    /// linear I and J; the device interpolates by itself, they only show which way a value is wanted), last a descriptor's words.
    pub absent: [Word; 5],
    /// Inputs by location and component (4: all in one).
    inputs: HashMap<(u32, u32), Word>,
    /// Locations whose components are interpolated in different ways: the compiler packs two values into one.
    mixed: u32,
    linear: HashSet<Word>,
    outputs: HashMap<u32, Word>,
    pub targets: BTreeMap<u32, (Word, Num)>,
    pub depth: Option<Word>,
    /// The vertex's position as exported.
    pub position: Option<Word>,
    /// The mask by which dead pixels were discarded last: those it leaves are the only ones that go on.
    alive: Word,
    pub locations: u32,
    pub reads_base: bool,
}

impl Interface {
    pub fn is_absent(&self, v: Word) -> bool {
        v != 0 && self.absent.contains(&v)
    }
    /// The built-in inputs among `left`.
    pub fn given(&self, left: &[Word]) -> Vec<BuiltIn> {
        self.built_ins.iter().filter(|(_, v)| left.contains(v)).map(|(b, _)| *b).collect()
    }
}

/// Threads per group of a compute program.
pub fn threads(p: &Program) -> [u32; 3] {
    std::array::from_fn(|k| (p.register(register::THREADS + k) & 0xFFFF).max(1))
}

/// The user registers that hold numbers from the start, and those after them the hardware fills.
pub fn numbers(p: &Program) -> Vec<u16> {
    let rsrc2 = p.register(register::RSRC2);
    let user = (rsrc2 >> 1 & 31) as u16;
    let mut n = match p.stage {
        Stage::Vertex => p.bases.iter().map(|&r| r as u16).collect(),
        Stage::Pixel => Vec::new(),
        Stage::Compute => (user..user + (rsrc2 >> 7 & 15).count_ones() as u16).collect::<Vec<_>>(),
    };
    // (And how many elements a buffer has, in its descriptor.)
    n.extend(p.usage.iter().filter(|u| u.register < 16 && matches!(u.kind, usage::RESOURCE | usage::RW_RESOURCE)).map(|u| u.register as u16 + 2));
    n
}

/// Location, kind of number and components of each vertex input.
pub fn vertex_inputs(p: &Program) -> Vec<(u8, Num, u8)> {
    let kind = |semantic: u8| p.inputs.iter().find(|i| i.register == semantic && i.semantic != "(no_name)").map_or(Num::Float, |i| class(i.ty).0);
    p.vertex_inputs.iter().map(|v| (v.semantic, kind(v.semantic), v.components)).collect()
}

impl T<'_> {
    /// A variable of the stage's inputs or outputs.
    fn wire(&mut self, ty: Word, class: StorageClass, location: Option<u32>) -> Word {
        let v = self.global(ty, class, None);
        if let Some(l) = location {
            self.b.decorate(v, Decoration::Location, [Operand::LiteralBit32(l)]);
        }
        v
    }
    /// A value the system gives.
    pub fn built_in(&mut self, what: BuiltIn) -> Word {
        let ty = match what {
            BuiltIn::FragCoord => self.t.v4f,
            BuiltIn::FrontFacing => self.t.b,
            BuiltIn::LocalInvocationId | BuiltIn::WorkgroupId => self.t.v3u,
            _ => self.t.u,
        };
        let var = match self.stage.built_ins.get(&what) {
            Some(&v) => v,
            None => {
                let v = self.wire(ty, StorageClass::Input, None);
                self.b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(what)]);
                if self.pixel() && ty == self.t.u {
                    self.b.decorate(v, Decoration::Flat, []);
                }
                self.stage.built_ins.insert(what, v);
                v
            }
        };
        self.load_once(ty, var)
    }
}

/// Fills the registers the hardware fills.
pub fn begin(tr: &mut T, code: &[Inst]) {
    match tr.p.stage {
        Stage::Vertex => vertex(tr),
        Stage::Pixel => pixel(tr, code),
        Stage::Compute => compute(tr),
    }
}

fn vertex(tr: &mut T) {
    // v0 the vertex and v3 the instance, both counted from 0: where a draw begins in its buffers goes into a user register
    // each, and nowhere else. Vulkan adds it to both, and the renderer gives it only to programs that need it.
    let (mut vertex, mut instance) = (tr.built_in(BuiltIn::VertexIndex), tr.built_in(BuiltIn::InstanceIndex));
    let reads = tr.stage.reads_base;
    if reads || !tr.p.vertex_inputs.is_empty() {
        let base = tr.built_in(BuiltIn::BaseVertex);
        vertex = tr.op2(Op::ISub, vertex, base);
        if reads {
            let first = tr.built_in(BuiltIn::BaseInstance);
            instance = tr.op2(Op::ISub, instance, first);
            let [v, i] = tr.p.bases.map(u32::from);
            tr.set_s(v, base);
            tr.set_s(i, first);
        }
    }
    tr.set_v_anyway(0, vertex);
    // (v1 and v2: the instance divided by step rates, which this game leaves at 1.)
    for r in 1..4 {
        tr.set_v_anyway(r, instance);
    }
    for (input, (location, kind, components)) in tr.p.vertex_inputs.iter().zip(vertex_inputs(tr.p)) {
        let (ty, one) = match kind {
            Num::Float => (tr.t.v4f, tr.t.f),
            Num::Int => (tr.t.v4i, tr.t.i),
            Num::Uint => (tr.t.v4u, tr.t.u),
        };
        let var = tr.wire(ty, StorageClass::Input, Some(location as u32));
        let v = tr.load_once(ty, var);
        for k in 0..components as u32 {
            let x = tr.part(one, v, k);
            let x = if kind == Num::Int { tr.as_u(x) } else { x };
            tr.set_v_anyway(input.vgpr as u32 + k, x);
        }
    }
}

fn pixel(tr: &mut T, code: &[Inst]) {
    // SPI_PS_INPUT_ADDR: which values fill the first vector registers, and how many each takes.
    const COUNT: [u32; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    let (given, control) = (tr.p.register(register::INPUT_ADDR), tr.p.register(register::BARYC_CONTROL));
    let mut r = 0;
    for bit in (0..16).filter(|b| given >> b & 1 != 0) {
        for k in 0..COUNT[bit] {
            let v = match bit {
                // I and J with perspective, then linear: at the sample, the centre or the centroid, one place here.
                0..=2 => tr.stage.absent[k as usize],
                4..=6 => tr.stage.absent[k as usize + 2],
                8..=11 => {
                    let at = tr.built_in(BuiltIn::FragCoord);
                    let v = tr.part(tr.t.f, at, bit as u32 - 8);
                    // (The console hands over w, Vulkan 1 / w.)
                    if bit == 11 {
                        let one = tr.f(1.0);
                        tr.float2(Op::FDiv, one, v)
                    } else {
                        v
                    }
                }
                // FRONT_FACE_ALL_BITS: 1 in front and 0 behind, or the same as the sign of a float.
                12 => {
                    let front = tr.built_in(BuiltIn::FrontFacing);
                    let (a, b) = if control >> 24 & 1 != 0 { (tr.u(1), tr.u(0)) } else { (tr.f(1.0), tr.f(-1.0)) };
                    tr.pick(front, a, b)
                }
                // (The sample's number and what else comes with it: there is one sample.)
                _ => tr.u(0),
            };
            tr.set_v_anyway(r + k, v);
        }
        r += COUNT[bit];
    }
    // (The weights are read where they came: nothing else would be followed.)
    let mut ways = [[0u32; 2]; 32];
    for i in code.iter().filter(|i| i.enc == Enc::Vintrp && i.op == 0) {
        let linear = tr.r.get(super::Register::V(i.interp_vsrc() as u32)) == tr.stage.absent[2];
        if let Some(p) = tr.p.pixel_inputs.get(i.interp_attr() as usize) {
            ways[p.semantic as usize & 31][linear as usize] += 1;
        }
    }
    tr.stage.mixed = (0..32).filter(|&l| ways[l].iter().all(|&n| n > 0)).fold(0, |m, l| m | 1 << l);
}

fn compute(tr: &mut T) {
    let (rsrc2, threads) = (tr.p.register(register::RSRC2), threads(tr.p));
    let at = tr.built_in(BuiltIn::LocalInvocationId);
    for k in 0..=(rsrc2 >> 11 & 3).min(2) {
        let v = tr.part(tr.t.u, at, k);
        tr.at_most(v, threads[k as usize] - 1);
        tr.set_v_anyway(k, v);
    }
    let mut s = rsrc2 >> 1 & 31;
    for k in (0..3).filter(|k| rsrc2 >> (7 + k) & 1 != 0) {
        let v = match tr.memory.local {
            Some(x) => if k == 0 { x } else { tr.u(0) },
            None => {
                let group = tr.built_in(BuiltIn::WorkgroupId);
                tr.part(tr.t.u, group, k)
            }
        };
        tr.set_s(s, v);
        s += 1;
    }
}

// ---------------------------------------------------------------------------
// Between vertex and pixel programs: a value's semantic is its location, so any program fits any other that names the same

pub fn interpolate(tr: &mut T, i: &Inst) -> R<()> {
    let attribute = i.interp_attr();
    let Some(&input) = tr.p.pixel_inputs.get(attribute as usize) else { return Err(format!("{:#x}: input {attribute} isn't declared", i.pc)) };
    let (f, at) = (tr.t.f, input.semantic as u32);
    let linear = if i.op == 2 {
        // (The first corner's value, as it is.)
        if i.interp_vsrc() != 2 || !input.flat {
            return Err(format!("{:#x}: input {attribute} read corner by corner", i.pc));
        }
        false
    } else {
        let weight = tr.r.get(super::Register::V(i.interp_vsrc() as u32));
        match tr.stage.absent[..4].iter().position(|&w| w == weight) {
            Some(k) if k & 1 == i.op as usize && !input.flat => k >= 2,
            _ => return Err(format!("{:#x}: input {attribute} interpolated by something worked out", i.pc)),
        }
    };
    if tr.o.unfed >> at & 1 != 0 {
        // Nothing feeds it: what the program's file names for that.
        let v = [[0.0; 4], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0], [1.0; 4]][input.default as usize & 3][i.interp_chan() as usize];
        let v = tr.f(v);
        tr.set_v(i.vdst() as u32, v);
        return Ok(());
    }
    let mixed = tr.stage.mixed >> at & 1 != 0;
    let component = if mixed { i.interp_chan() } else { 4 };
    let var = match tr.stage.inputs.get(&(at, component)) {
        Some(&v) => v,
        None => {
            let v = tr.wire(if mixed { f } else { tr.t.v4f }, StorageClass::Input, Some(at));
            if mixed {
                tr.b.decorate(v, Decoration::Component, [Operand::LiteralBit32(component)]);
            }
            if input.flat {
                tr.b.decorate(v, Decoration::Flat, []);
            } else if linear {
                tr.b.decorate(v, Decoration::NoPerspective, []);
                tr.stage.linear.insert(v);
            }
            tr.stage.inputs.insert((at, component), v);
            tr.stage.locations |= 1 << at;
            v
        }
    };
    if tr.stage.linear.contains(&var) != linear {
        return Err(format!("{:#x}: input {attribute} interpolated both with and without perspective", i.pc));
    }
    let k = tr.u(i.interp_chan());
    let p = if mixed { var } else { tr.at(f, StorageClass::Input, var, &[k]) };
    let v = tr.load_once(f, p);
    tr.set_v(i.vdst() as u32, v);
    Ok(())
}

// ---------------------------------------------------------------------------
// Exports

impl T<'_> {
    /// Pixels for which the branch `op` says `when` are out: they go on as helpers of their neighbours.
    pub fn discard(&mut self, op: u16, when: bool) -> R<()> {
        let taken = self.condition(op, false);
        let alive = if when { self.not(taken) } else { taken };
        self.let_live(alive);
        Ok(())
    }
    /// Discards this pixel unless `alive`.
    fn let_live(&mut self, alive: Word) {
        if self.known(alive) == Some(1) || alive == self.stage.alive {
            return;
        }
        let dead = self.not(alive);
        self.where_(dead, None, |tr| tr.push(Op::DemoteToHelperInvocation, None, vec![]));
        self.stage.alive = alive;
    }
}

pub fn export(tr: &mut T, i: &Inst) -> R<()> {
    let (target, en) = (i.exp_target(), i.exp_en());
    // The last export of a pixel program says by EXEC which pixels are still in.
    if tr.pixel() && i.exp_vm() {
        let act = tr.active();
        tr.let_live(act);
    }
    if en == 0 || target == 9 {
        return Ok(());
    }
    let (f, v4f) = (tr.t.f, tr.t.v4f);
    let all = |tr: &mut T| -> Word {
        let v: [Word; 4] = std::array::from_fn(|k| if en >> k & 1 != 0 { tr.v_f(i.exp_vsrc(k) as u32) } else { tr.f(0.0) });
        tr.vector(v4f, &v)
    };
    match target {
        0..=7 if tr.pixel() => colour(tr, i, target),
        8 if tr.pixel() => {
            if tr.p.register(register::Z_FORMAT) != 1 || en != 1 {
                return Err(format!("{:#x}: depth exported in format {} (mask {en:#x})", i.pc, tr.p.register(register::Z_FORMAT)));
            }
            let var = match tr.stage.depth {
                Some(v) => v,
                None => {
                    let v = tr.wire(f, StorageClass::Output, None);
                    tr.b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::FragDepth)]);
                    *tr.stage.depth.insert(v)
                }
            };
            let v = tr.v_f(i.exp_vsrc(0) as u32);
            must(tr.b.store(var, v, None, []));
            Ok(())
        }
        12 if !tr.pixel() => {
            if tr.stage.position.is_some() {
                return Err(format!("{:#x}: a second position", i.pc));
            }
            let var = tr.wire(v4f, StorageClass::Output, None);
            tr.b.decorate(var, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::Position)]);
            // (The same from every program that works it out the same way: passes test for equal depth.)
            tr.b.decorate(var, Decoration::Invariant, []);
            let v = all(tr);
            must(tr.b.store(var, v, None, []));
            tr.stage.position = Some(v);
            // (Points are one pixel large; without this their size is anybody's guess.)
            let size = tr.wire(f, StorageClass::Output, None);
            tr.b.decorate(size, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::PointSize)]);
            let one = tr.f(1.0);
            must(tr.b.store(size, one, None, []));
            Ok(())
        }
        32..=63 if !tr.pixel() => {
            let locations: Vec<u32> = tr.p.exports.iter().filter(|x| x.index as u32 == target - 32).map(|x| x.semantic as u32).collect();
            let v = all(tr);
            for l in locations {
                let var = match tr.stage.outputs.get(&l) {
                    Some(&v) => v,
                    None => {
                        let var = tr.wire(v4f, StorageClass::Output, Some(l));
                        tr.stage.outputs.insert(l, var);
                        tr.stage.locations |= 1 << l;
                        var
                    }
                };
                must(tr.b.store(var, v, None, []));
            }
            Ok(())
        }
        _ => Err(unknown(i)),
    }
}

/// A render target's colour, in the form SPI_SHADER_COL_FORMAT names for it.
fn colour(tr: &mut T, i: &Inst, target: u32) -> R<()> {
    let format = tr.p.register(register::COL_FORMAT) >> (4 * target) & 15;
    let (f, u, zero) = (tr.t.f, tr.t.u, tr.f(0.0));
    let kind = match format {
        7 => Num::Uint,
        8 => Num::Int,
        _ => Num::Float,
    };
    let mut parts = Vec::new();
    match (format, i.exp_compr()) {
        // Two values of 16 bits to a register: halves, parts of one, or whole numbers.
        (4..=8, true) => {
            for k in 0..2 {
                let w = tr.v_u(i.exp_vsrc(k) as u32);
                if let Some(&[a, b]) = tr.halves.get(&w).filter(|_| format == 4) {
                    parts.extend([a, b]);
                } else if kind == Num::Float {
                    let both = tr.glsl(tr.t.v2f, [GL::UnpackHalf2x16, GL::UnpackUnorm2x16, GL::UnpackSnorm2x16][format as usize - 4], &[w]);
                    parts.extend([tr.part(f, both, 0), tr.part(f, both, 1)]);
                } else {
                    let (none, sixteen) = (tr.u(0), tr.u(16));
                    let op = if kind == Num::Int { Op::BitFieldSExtract } else { Op::BitFieldUExtract };
                    parts.extend([tr.make(u, op, &[w, none, sixteen]), tr.make(u, op, &[w, sixteen, sixteen])]);
                }
            }
        }
        // 32 bits each: red; red and green; red and alpha; all.
        (1..=3 | 9, false) => {
            let from = match format {
                1 => [Some(0), None, None, None],
                2 => [Some(0), Some(1), None, None],
                3 => [Some(0), None, None, Some(1)],
                _ => [Some(0), Some(1), Some(2), Some(3)],
            };
            for k in from {
                parts.push(k.map_or(zero, |k| tr.v_f(i.exp_vsrc(k) as u32)));
            }
        }
        _ => return Err(format!("{:#x}: target {target} exported in format {format}", i.pc)),
    }
    let (ty, one) = match kind {
        Num::Float => (tr.t.v4f, f),
        Num::Int => (tr.t.v4i, tr.t.i),
        Num::Uint => (tr.t.v4u, u),
    };
    let parts: Vec<Word> = parts.into_iter().map(|v| tr.seen_as(v, one)).collect();
    let var = match tr.stage.targets.get(&target) {
        Some(&(v, _)) => v,
        None => {
            let v = tr.wire(ty, StorageClass::Output, Some(target));
            tr.stage.targets.insert(target, (v, kind));
            v
        }
    };
    let v = tr.vector(ty, &parts);
    must(tr.b.store(var, v, None, []));
    Ok(())
}
