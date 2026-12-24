//! Images and samplers, by their place in the table. The shape and the kind of numbers of each stand in the program's file.

use super::{R, T, entry_of, must, unknown};
use crate::slots::EntryKind;
use crate::{Dim, IMAGES, Num, SAMPLERS, STORAGE_IMAGES};
use gcn::Inst;
use rspirv::dr::Operand;
use rspirv::spirv::{self, Capability, GlslStd450Op as GL, ImageOperands, Op, StorageClass, Word};
use std::collections::HashMap;

#[derive(Default)]
pub struct Images {
    /// The tables' variables and the types in them.
    tables: HashMap<EntryKind, (Word, Word)>,
}

/// An image of the table.
#[derive(Clone, Copy)]
struct Image {
    v: Word,
    dim: Dim,
    num: Num,
    storage: bool,
}

/// The type of an image's texels and of one component.
pub fn texel(tr: &T, num: Num) -> (Word, Word) {
    match num {
        Num::Float => (tr.t.v4f, tr.t.f),
        Num::Int => (tr.t.v4i, tr.t.i),
        Num::Uint => (tr.t.v4u, tr.t.u),
    }
}

/// Coordinates a texel has: in the program's registers, and in Vulkan.
fn coordinates(d: Dim) -> (u32, u32) {
    match d {
        Dim::D1 => (1, 2),
        Dim::D2 | Dim::D2Ms => (2, 2),
        Dim::D3 | Dim::Cube | Dim::D2Array => (3, 3),
        // (The program's third holds both the cube and its face.)
        Dim::CubeArray => (3, 4),
    }
}

fn table(tr: &mut T, kind: EntryKind) -> (Word, Word) {
    if let Some(&t) = tr.images.tables.get(&kind) {
        return t;
    }
    let (binding, ty) = match kind {
        EntryKind::Texture(d, n) | EntryKind::RwTexture(d, n) => {
            let storage = matches!(kind, EntryKind::RwTexture(..));
            let (shape, layers, samples) = match d {
                Dim::D1 | Dim::D2 => (spirv::Dim::Dim2D, 0, 0),
                Dim::D3 => (spirv::Dim::Dim3D, 0, 0),
                Dim::Cube => (spirv::Dim::DimCube, 0, 0),
                Dim::D2Array => (spirv::Dim::Dim2D, 1, 0),
                Dim::CubeArray => (spirv::Dim::DimCube, 1, 0),
                Dim::D2Ms => (spirv::Dim::Dim2D, 0, 1),
            };
            if d == Dim::CubeArray {
                tr.need(if storage { Capability::ImageCubeArray } else { Capability::SampledCubeArray });
            }
            let one = texel(tr, n).1;
            (if storage { STORAGE_IMAGES } else { IMAGES }, tr.b.type_image(one, shape, 0, layers, samples, if storage { 2 } else { 1 }, spirv::ImageFormat::Unknown, None))
        }
        _ => (SAMPLERS, tr.b.type_sampler()),
    };
    tr.need(if binding == STORAGE_IMAGES { Capability::StorageImageArrayDynamicIndexing } else { Capability::SampledImageArrayDynamicIndexing });
    let v = tr.table(binding, ty, StorageClass::UniformConstant);
    tr.images.tables.insert(kind, (v, ty));
    (v, ty)
}

/// Entry `k` of the table, loaded.
fn loaded(tr: &mut T, k: usize) -> (Word, Word) {
    let (var, ty) = table(tr, tr.map.table[k].kind);
    let index = tr.memory.entries[k];
    let at = tr.at(ty, StorageClass::UniformConstant, var, &[index]);
    (tr.load_once(ty, at), ty)
}

/// The sampler of entry `k`; `picks`: the card picks the level, so it may be one that reads finer ones.
fn sampler(tr: &mut T, k: usize, picks: bool) -> Word {
    let (var, ty) = table(tr, tr.map.table[k].kind);
    let mut index = tr.memory.entries[k];
    if !picks {
        let own = tr.u(crate::SAMPLER_PLACES - 1);
        index = tr.make(tr.t.u, Op::BitwiseAnd, &[index, own]);
    }
    let at = tr.at(ty, StorageClass::UniformConstant, var, &[index]);
    tr.load_once(ty, at)
}

pub fn image(tr: &mut T, i: &Inst) -> R<()> {
    let &(r, s) = tr.plan.inst_res.get(&i.pc).ok_or_else(|| format!("{:#x}: {} of an unknown image", i.pc, i.name()))?;
    let k = entry_of(tr, i, r)?;
    let (dim, num, storage) = match tr.map.table[k].kind {
        EntryKind::Texture(d, n) => (d, n, false),
        EntryKind::RwTexture(d, n) => (d, n, true),
        o => return Err(format!("{:#x}: {} of {o:?}", i.pc, i.name())),
    };
    let (v, ty) = loaded(tr, k);
    let image = Image { v, dim, num, storage };
    let mask = i.mimg_dmask();
    match i.op {
        0 | 1 => {
            let v = load(tr, i, image);
            put(tr, i, v, num, mask);
        }
        8 => store(tr, i, image),
        14 => size(tr, i, image, mask),
        32..=96 => {
            let s = s.ok_or_else(|| format!("{:#x}: {} without a sampler", i.pc, i.name()))?;
            let s = entry_of(tr, i, s)?;
            // (Whether the card picks the level: from the neighbours' coordinates, or from steps the program gives.)
            let picks = tr.p.stage == crate::Stage::Pixel && i.op < 64 && matches!((i.op - 32) & 7, 0..=3 | 5 | 6);
            let sampler = sampler(tr, s, picks);
            // (Made anew each time: it may only be used in the block that makes it.)
            let both = tr.b.type_sampled_image(ty);
            let both = tr.push(Op::SampledImage, Some(both), vec![Operand::IdRef(v), Operand::IdRef(sampler)]);
            if i.op == 96 {
                return level(tr, i, image, both);
            }
            let v = sample(tr, i, image, both)?;
            // (A gather's mask names the component; its four texels always fill four registers.)
            put(tr, i, v, num, if i.op >= 64 { 15 } else { mask });
        }
        _ => return Err(unknown(i)),
    }
    Ok(())
}

/// The components `mask` names, to registers in a row.
fn put(tr: &mut T, i: &Inst, v: Word, num: Num, mask: u32) {
    let one = texel(tr, num).1;
    for (k, c) in (0..4).filter(|c| mask >> c & 1 != 0).enumerate() {
        let x = tr.part(one, v, c);
        let x = if num == Num::Int { tr.as_u(x) } else { x };
        tr.set_v(i.mem_vdata() as u32 + k as u32, x);
    }
}

/// A texel's whole coordinates, and the registers they take.
fn whole(tr: &mut T, i: &Inst, dim: Dim) -> (Word, u32) {
    let (n, _) = coordinates(dim);
    let mut c: Vec<Word> = (0..n)
        .map(|k| {
            let v = tr.v(i.mem_vaddr() as u32 + k);
            tr.as_i(v)
        })
        .collect();
    if dim == Dim::D1 {
        c.push(tr.i(0));
    }
    let ty = if c.len() == 2 { tr.t.v2i } else { tr.t.v3i };
    (tr.vector(ty, &c), n)
}

/// Whether a texel lies within an image (and its level and sample in what it has): looked up where the device doesn't.
fn within(tr: &mut T, image: Image, at: Word, level: Option<Word>) -> Word {
    if tr.o.robust {
        return tr.bool(true);
    }
    let n = coordinates(image.dim).1;
    let ty = if n == 2 { tr.t.v2i } else { tr.t.v3i };
    let mut inside = tr.bool(true);
    let size = match level {
        Some(l) => {
            let levels = levels(tr, image);
            let (l, levels) = (tr.as_u(l), tr.as_u(levels));
            inside = tr.is(Op::ULessThan, l, levels);
            extent(tr, image, ty, Some(l))
        }
        None => extent(tr, image, ty, None),
    };
    for k in 0..n {
        let (x, w) = (tr.part(tr.t.i, at, k), tr.part(tr.t.i, size, k));
        let (x, w) = (tr.as_u(x), tr.as_u(w));
        let c = tr.is(Op::ULessThan, x, w);
        inside = tr.both(inside, c);
    }
    inside
}

fn levels(tr: &mut T, image: Image) -> Word {
    tr.need(Capability::ImageQuery);
    tr.make(tr.t.i, Op::ImageQueryLevels, &[image.v])
}
fn extent(tr: &mut T, image: Image, ty: Word, level: Option<Word>) -> Word {
    tr.need(Capability::ImageQuery);
    match level {
        Some(l) => tr.make(ty, Op::ImageQuerySizeLod, &[image.v, l]),
        None => tr.make(ty, Op::ImageQuerySize, &[image.v]),
    }
}

fn load(tr: &mut T, i: &Inst, image: Image) -> Word {
    let ty = texel(tr, image.num).0;
    let (at, n) = whole(tr, i, image.dim);
    // (After the coordinates the level, or of an image with samples the sample.)
    let last = |tr: &mut T| {
        let v = tr.v(i.mem_vaddr() as u32 + n);
        tr.as_i(v)
    };
    let (level, sample) = match image.dim {
        _ if image.storage => (None, None),
        Dim::D2Ms => (None, Some(last(tr))),
        _ => (Some(if i.op == 1 { last(tr) } else { tr.i(0) }), None),
    };
    if image.storage {
        tr.need(Capability::StorageImageReadWithoutFormat);
    }
    let inside = within(tr, image, at, level);
    let none = tr.b.constant_null(ty);
    let none = tr.typed(none, ty);
    tr.where_(inside, Some(none), |tr| {
        let mut operands = vec![Operand::IdRef(image.v), Operand::IdRef(at)];
        if let Some(l) = level {
            operands.extend([Operand::ImageOperands(ImageOperands::LOD), Operand::IdRef(l)]);
        }
        if let Some(s) = sample {
            operands.extend([Operand::ImageOperands(ImageOperands::SAMPLE), Operand::IdRef(s)]);
        }
        tr.push(if image.storage { Op::ImageRead } else { Op::ImageFetch }, Some(ty), operands)
    })
}

fn store(tr: &mut T, i: &Inst, image: Image) {
    tr.need(Capability::StorageImageWriteWithoutFormat);
    let (ty, one) = texel(tr, image.num);
    let (at, _) = whole(tr, i, image.dim);
    let mask = i.mimg_dmask();
    let mut r = i.mem_vdata() as u32;
    let mut parts = Vec::new();
    for c in 0..4 {
        parts.push(if mask >> c & 1 != 0 {
            let v = tr.v(r);
            r += 1;
            tr.seen_as(v, one)
        } else {
            let zero = tr.u(0);
            tr.seen_as(zero, one)
        });
    }
    let v = tr.vector(ty, &parts);
    let (act, inside) = (tr.active(), within(tr, image, at, None));
    let go = tr.both(act, inside);
    tr.where_(go, None, |tr| {
        must(tr.b.image_write(image.v, at, v, None, []));
        0
    });
}

/// `image_get_resinfo`: width, height, depth or layers, levels.
fn size(tr: &mut T, i: &Inst, image: Image, mask: u32) {
    let n = match image.dim {
        Dim::D3 | Dim::D2Array | Dim::CubeArray => 3,
        _ => 2,
    };
    let ty = if n == 2 { tr.t.v2i } else { tr.t.v3i };
    let one_level = image.storage || image.dim == Dim::D2Ms;
    let level = tr.v(i.mem_vaddr() as u32);
    let level = tr.as_i(level);
    let size = extent(tr, image, ty, (!one_level).then_some(level));
    for (k, c) in (0..4).filter(|c| mask >> c & 1 != 0).enumerate() {
        let x = match c {
            3 if one_level => tr.i(1),
            3 => levels(tr, image),
            c if c < n => tr.part(tr.t.i, size, c),
            _ => tr.i(1),
        };
        let x = tr.as_u(x);
        tr.set_v(i.mem_vdata() as u32 + k as u32, x);
    }
}

/// `image_get_lod`: the level sampling here would read, held within what the image and sampler have, and as worked out.
fn level(tr: &mut T, i: &Inst, image: Image, both: Word) -> R<()> {
    if !tr.pixel() || image.dim != Dim::D2 {
        return Err(format!("{:#x}: {} of {:?}", i.pc, i.name(), image.dim));
    }
    tr.need(Capability::ImageQuery);
    let a = i.mem_vaddr() as u32;
    let c = [tr.v_f(a), tr.v_f(a + 1)];
    let at = tr.vector(tr.t.v2f, &c);
    let v = tr.push(Op::ImageQueryLod, Some(tr.t.v2f), vec![Operand::IdRef(both), Operand::IdRef(at)]);
    for (k, c) in (0..2).filter(|c| i.mimg_dmask() >> c & 1 != 0).enumerate() {
        let x = tr.part(tr.t.f, v, c);
        tr.set_v(i.mem_vdata() as u32 + k as u32, x);
    }
    Ok(())
}

/// A place on a cube as the console counts it (both coordinates 1 to 2, the face) as a direction.
fn direction(tr: &mut T, s: Word, t: Word, face: Word) -> [Word; 3] {
    let f = tr.t.f;
    let (middle, two, one, minus) = (tr.f(1.5), tr.f(2.0), tr.f(1.0), tr.f(-1.0));
    let from = |tr: &mut T, v: Word| {
        let d = tr.float2(Op::FSub, v, middle);
        tr.float2(Op::FMul, d, two)
    };
    let (s, t) = (from(tr, s), from(tr, t));
    let (ns, nt) = (tr.make(f, Op::FNegate, &[s]), tr.make(f, Op::FNegate, &[t]));
    let face = tr.glsl(f, GL::RoundEven, &[face]);
    // Right, left, up, down, front, back.
    let faces = [[one, nt, ns], [minus, nt, s], [s, one, t], [s, minus, nt], [s, nt, one], [ns, nt, minus]];
    let mut out = faces[5];
    for k in (0..5).rev() {
        let n = tr.f(k as f32);
        let here = tr.is(Op::FOrdEqual, face, n);
        for c in 0..3 {
            out[c] = tr.pick(here, faces[k][c], out[c]);
        }
    }
    out
}

fn sample(tr: &mut T, i: &Inst, image: Image, both: Word) -> R<Word> {
    let f = tr.t.f;
    let gather = i.op >= 64;
    let form = i.op - if gather { 64 } else { 32 };
    // The form's parts: an offset, a value to compare with, and by the lowest bits where the level comes from (0 from the
    // neighbours, 4 given, 5 from the neighbours with something added, 7 the first).
    let (moved, compared, from) = (form & 16 != 0, form & 8 != 0, form & 7);
    if !matches!(from, 0 | 4 | 5 | 7) || gather && from != 7 || compared && gather {
        return Err(unknown(i));
    }
    let flat = matches!(image.dim, Dim::D2 | Dim::D2Array);
    if moved && !flat {
        return Err(format!("{:#x}: {} of {:?}", i.pc, i.name(), image.dim));
    }
    let mut a = i.mem_vaddr() as u32;
    let mut next = |tr: &mut T| {
        a += 1;
        tr.v(a - 1)
    };
    let offset = if moved { Some(next(tr)) } else { None };
    let mut float = |tr: &mut T| {
        let v = next(tr);
        tr.as_f(v)
    };
    let bias = if from == 5 { Some(float(tr)) } else { None };
    let reference = if compared { Some(float(tr)) } else { None };
    let mut c: Vec<Word> = (0..coordinates(image.dim).0).map(|_| float(tr)).collect();
    let given = if from == 4 { Some(float(tr)) } else { None };
    // A level from the neighbours is for pixels; elsewhere it is the first.
    let neighbours = matches!(from, 0 | 5) && tr.pixel();
    let mut operands = Vec::new();
    let mut which = ImageOperands::NONE;
    if let Some(b) = bias.filter(|_| neighbours) {
        which |= ImageOperands::BIAS;
        operands.push(Operand::IdRef(b));
    } else if !neighbours && !gather {
        which |= ImageOperands::LOD;
        operands.push(Operand::IdRef(given.unwrap_or_else(|| tr.f(0.0))));
    }
    if let Some(o) = offset {
        // Texels, six bits with a sign for each axis.
        let o = tr.as_u(o);
        let six = |v: u32| (v << 26) as i32 >> 26;
        let constant = tr.known(o).map(|o| [six(o), six(o >> 8)]);
        let part = |tr: &mut T, at: u32| {
            let (at, w) = (tr.u(at), tr.u(6));
            let v = tr.make(tr.t.u, Op::BitFieldSExtract, &[o, at, w]);
            tr.as_i(v)
        };
        if let Some([x, y]) = constant {
            let xy = [tr.i(x), tr.i(y)];
            let v = tr.b.constant_composite(tr.t.v2i, xy);
            which |= ImageOperands::CONST_OFFSET;
            operands.push(Operand::IdRef(v));
        } else if gather {
            tr.need(Capability::ImageGatherExtended);
            let xy = [part(tr, 0), part(tr, 8)];
            let v = tr.vector(tr.t.v2i, &xy);
            which |= ImageOperands::OFFSET;
            operands.push(Operand::IdRef(v));
        } else if from != 7 {
            return Err(format!("{:#x}: {} by an offset worked out", i.pc, i.name()));
        } else {
            // (Only gathers may take one that isn't constant: the place moves by so many texels of the first level instead.)
            let zero = tr.i(0);
            let ty = if image.dim == Dim::D2 { tr.t.v2i } else { tr.t.v3i };
            let size = extent(tr, image, ty, Some(zero));
            for k in 0..2 {
                let (n, d) = (tr.part(tr.t.i, size, k), part(tr, k * 8));
                let (n, d) = (tr.make(f, Op::ConvertSToF, &[n]), tr.make(f, Op::ConvertSToF, &[d]));
                let d = tr.float2(Op::FDiv, d, n);
                c[k as usize] = tr.float2(Op::FAdd, c[k as usize], d);
            }
        }
    }
    match image.dim {
        Dim::D1 => c.push(tr.f(0.5)),
        Dim::Cube => c = direction(tr, c[0], c[1], c[2]).to_vec(),
        Dim::CubeArray => {
            // The third is the cube's number times eight, plus the face.
            let eight = tr.f(8.0);
            let q = tr.float2(Op::FDiv, c[2], eight);
            let cube = tr.glsl(f, GL::Floor, &[q]);
            let first = tr.float2(Op::FMul, cube, eight);
            let face = tr.float2(Op::FSub, c[2], first);
            c = direction(tr, c[0], c[1], face).to_vec();
            c.push(cube);
        }
        _ => {}
    }
    let at = tr.vector([tr.t.v2f, tr.t.v3f, tr.t.v4f][c.len() - 2], &c);
    let v4 = texel(tr, image.num).0;
    let mut args = vec![Operand::IdRef(both), Operand::IdRef(at)];
    let op = match (gather, reference, neighbours) {
        (true, ..) => {
            let k = tr.u(i.mimg_dmask().trailing_zeros().min(3));
            args.push(Operand::IdRef(k));
            Op::ImageGather
        }
        (_, Some(r), true) => {
            args.push(Operand::IdRef(r));
            Op::ImageSampleDrefImplicitLod
        }
        (_, Some(r), false) => {
            args.push(Operand::IdRef(r));
            Op::ImageSampleDrefExplicitLod
        }
        (_, None, true) => Op::ImageSampleImplicitLod,
        _ => Op::ImageSampleExplicitLod,
    };
    if which != ImageOperands::NONE {
        args.push(Operand::ImageOperands(which));
        args.extend(operands);
    }
    if reference.is_none() {
        return Ok(tr.push(op, Some(v4), args));
    }
    let r = tr.push(op, Some(f), args);
    let (zero, one) = (tr.f(0.0), tr.f(1.0));
    Ok(tr.vector(tr.t.v4f, &[r, zero, zero, one]))
}
