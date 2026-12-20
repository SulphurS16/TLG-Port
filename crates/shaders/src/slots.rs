//! From descriptors in registers to slots: what each resource access of a program's code refers to.

use crate::program::{Program, ResourceKind, STRUCTURE, usage};
use crate::{Dim, Num, Options, region};
use gcn::analysis::{Plan, Prov, Ptr, ResKind};
use gcn::{Enc, Inst};
use std::collections::HashMap;

/// What an index in the push constants points to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum EntryKind {
    /// Shader resource slot, bound as a sampled image of this shape, read as these numbers.
    Texture(Dim, Num),
    Sampler,
    /// Shader resource slot, bound as a storage buffer of plain words.
    Buffer,
    /// Shader resource slot, bound as a uniform texel buffer: its format converts (`Options::texels`).
    Texels(Num),
    /// Writable slot, bound as a storage image of this shape.
    RwTexture(Dim, Num),
    /// Writable slot, bound as a storage buffer of plain words.
    RwBuffer,
    /// Writable slot, bound as a storage texel buffer (`Options::rw_texels`).
    RwTexels(Num),
    /// Writable slot: the buffer whose first word is its append counter.
    Counter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Entry {
    pub kind: EntryKind,
    pub slot: u8,
    /// Buffers: the bytes the program takes an element to have (0: it counts bytes, there are no elements).
    pub stride: u32,
}

/// A constant buffer: its slot, its binding in set 1 and the bytes the program can read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Constants {
    pub slot: u8,
    pub binding: u32,
    pub bytes: u32,
}

/// A resource of the code's analysis, as a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Slot {
    /// Index into `Map::table`.
    Entry(usize),
    /// Index into `Map::constants`.
    Constants(usize),
    /// The constants compiled into the program, from this byte on (counted from the first of them).
    Embedded(u32),
}

pub(crate) struct Map {
    pub table: Vec<Entry>,
    pub constants: Vec<Constants>,
    /// By resource index of the plan.
    pub of: Vec<Slot>,
    /// Samplers the program makes itself, as the console's descriptors: table slots from `FIXED_SAMPLERS` on.
    pub samplers: Vec<[u32; 4]>,
    /// Table entries of the append counters, by the instructions that count.
    pub counters: HashMap<u32, usize>,
}

/// The first table slot of samplers that stand in the program itself and not in a slot of the engine's (`Shader::samplers`).
pub const FIXED_SAMPLERS: u8 = 128;

/// Where a descriptor comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Origin {
    /// The usage (`usage::RESOURCE`, ...) and the slot.
    Slot(u8, u32),
    /// The program's own bytes, from this one on (counted from the code's beginning).
    Own(u32),
    /// Made of constants: a sampler.
    Fixed([u32; 4]),
}

const IMMEDIATE: [u8; 4] = [usage::RESOURCE, usage::SAMPLER, usage::CONSTANTS, usage::RW_RESOURCE];

/// What the memory at `off` behind `ptr` holds, where it is a descriptor.
pub(crate) fn behind(p: &Program, ptr: &Ptr, off: u32) -> Result<Origin, String> {
    let at = |register: u32| p.usage.iter().find(|u| u.register as u32 == register);
    // The user registers hold pointers to tables, or to more user data, which holds such pointers again.
    let table = match ptr {
        Ptr::User(r) => at(*r as u32),
        Ptr::Mem(base, o) => match &**base {
            Ptr::User(r) if at(*r as u32).is_some_and(|u| u.kind == usage::EXTENDED) => at(16 + o / 4),
            _ => None,
        },
        _ => None,
    };
    let Some(u) = table else { return Err(format!("descriptor read through {ptr:?}, which no slot names")) };
    Ok(match u.kind {
        usage::EXTENDED => match at(16 + off / 4) {
            Some(u) if IMMEDIATE.contains(&u.kind) => Origin::Slot(u.kind, u.slot as u32),
            u => return Err(format!("descriptor at word {} of the extended user data, which the slots say is {u:?}", off / 4)),
        },
        usage::RESOURCE_TABLE => Origin::Slot(usage::RESOURCE, off / 32),
        usage::SAMPLER_TABLE => Origin::Slot(usage::SAMPLER, off / 16),
        usage::CONSTANT_TABLE => Origin::Slot(usage::CONSTANTS, off / 16),
        usage::RW_TABLE => Origin::Slot(usage::RW_RESOURCE, off / 32),
        k => return Err(format!("descriptor read through a pointer of kind {k:#x}")),
    })
}

/// Where a descriptor of these words comes from.
pub(crate) fn origin(p: &Program, words: &[Prov]) -> Result<Origin, String> {
    match &words[0] {
        Prov::User(r) => match p.usage.iter().find(|u| u.register as u16 == *r) {
            Some(u) if IMMEDIATE.contains(&u.kind) => Ok(Origin::Slot(u.kind, u.slot as u32)),
            u => Err(format!("descriptor in s{r}, which the slots say is {u:?}")),
        },
        Prov::Mem(ptr, off) => behind(p, ptr, *off),
        // (The analysis ran as if the code began at address 0.)
        Prov::PtrLo(Ptr::Abs(at), bias) => Ok(Origin::Own((*at as u32).wrapping_add(*bias))),
        Prov::Const(_) => {
            let mut w = [0; 4];
            for (k, p) in words.iter().take(4).enumerate() {
                let Prov::Const(c) = p else { return Err(format!("descriptor partly made of constants: {words:?}")) };
                w[k] = *c;
            }
            Ok(Origin::Fixed(w))
        }
        w => Err(format!("descriptor of unknown origin {w:?}")),
    }
}

fn readable(k: ResourceKind) -> bool {
    matches!(k, ResourceKind::Texture(_) | ResourceKind::Typed | ResourceKind::Structured | ResourceKind::Bytes)
}
fn writable(k: ResourceKind) -> bool {
    matches!(k, ResourceKind::RwTexture(_) | ResourceKind::RwTyped | ResourceKind::RwStructured | ResourceKind::RwBytes | ResourceKind::Append | ResourceKind::Consume)
}

/// The reflection's record of what a usage and slot name.
pub(crate) fn named(p: &Program, kind: u8, slot: u32) -> Option<&crate::program::Resource> {
    match kind {
        usage::RESOURCE => p.resource(slot, readable),
        usage::CONSTANTS => p.resource(slot, |k| k == ResourceKind::Constants),
        usage::RW_RESOURCE => p.resource(slot, writable),
        _ => None,
    }
}

/// The typed slots (read, written) the program also reads, writes or counts in as plain words: then their format can only be one
/// of whole words, and the device has nothing to convert.
fn plain(p: &Program, code: &[Inst], plan: &Plan) -> (u128, u16) {
    let (mut read, mut written) = (0, 0);
    for i in code.iter().filter(|i| i.enc == Enc::Mubuf && i.op >= 8) {
        let Some(&(r, _)) = plan.inst_res.get(&i.pc) else { continue };
        match origin(p, &plan.resources[r].dwords) {
            Ok(Origin::Slot(usage::RESOURCE, s)) => read |= 1u128 << (s & 127),
            Ok(Origin::Slot(usage::RW_RESOURCE, s)) => written |= 1u16 << (s & 15),
            _ => {}
        }
    }
    (read, written)
}

pub(crate) fn map(p: &Program, code: &[Inst], plan: &Plan, o: &Options) -> Result<Map, String> {
    let reg = region(p.stage);
    let (read, written) = plain(p, code, plan);
    let (read, written) = (o.texels & !read, o.rw_texels & !written);
    let mut m = Map { table: Vec::new(), constants: Vec::new(), of: Vec::new(), samplers: Vec::new(), counters: HashMap::new() };
    let entry = |m: &mut Map, kind: EntryKind, slot: u32, stride: u32| -> Slot {
        let e = Entry { kind, slot: slot as u8, stride };
        Slot::Entry(m.table.iter().position(|x| *x == e).unwrap_or_else(|| {
            m.table.push(e);
            m.table.len() - 1
        }))
    };
    for (i, r) in plan.resources.iter().enumerate() {
        let of = origin(p, &r.dwords).map_err(|e| format!("resource {i} ({:?}): {e}", r.kind))?;
        let (kind, slot) = match of {
            Origin::Slot(k, s) => (k, s),
            Origin::Own(at) if r.kind == ResKind::Buffer => {
                let end = p.embedded_at + p.embedded.len() as u32 * 4;
                if at < p.embedded_at || at >= end {
                    return Err(format!("resource {i}: the program's own bytes at {at:#x}, its constants lie from {:#x} to {end:#x}", p.embedded_at));
                }
                m.of.push(Slot::Embedded(at - p.embedded_at));
                continue;
            }
            Origin::Fixed(w) if r.kind == ResKind::Sampler => {
                let n = m.samplers.iter().position(|x| *x == w).unwrap_or_else(|| {
                    m.samplers.push(w);
                    m.samplers.len() - 1
                });
                let s = entry(&mut m, EntryKind::Sampler, FIXED_SAMPLERS as u32 + n as u32, 0);
                m.of.push(s);
                continue;
            }
            o => return Err(format!("resource {i} ({:?}): {o:?}", r.kind)),
        };
        let record = named(p, kind, slot);
        let s = match (kind, r.kind) {
            (usage::SAMPLER, ResKind::Sampler) => entry(&mut m, EntryKind::Sampler, slot, 0),
            (usage::CONSTANTS, ResKind::Buffer) => {
                let size = record.ok_or_else(|| format!("no constant buffer at slot {slot} in the reflection"))?.size;
                let k = m.constants.iter().position(|c| c.slot as u32 == slot).unwrap_or_else(|| {
                    m.constants.push(Constants { slot: slot as u8, binding: reg.constant + m.constants.len() as u32, bytes: size.next_multiple_of(16) });
                    m.constants.len() - 1
                });
                Slot::Constants(k)
            }
            (usage::RESOURCE | usage::RW_RESOURCE, _) => {
                let x = record.ok_or_else(|| format!("nothing at slot {slot} of usage {kind:#x} in the reflection"))?;
                let (num, components) = x.class();
                let stride = if x.element == STRUCTURE { x.size } else { components as u32 * 4 };
                let what = match (x.kind, r.kind) {
                    (ResourceKind::Texture(d), ResKind::Image) => EntryKind::Texture(d, num),
                    (ResourceKind::RwTexture(d), ResKind::Image) => EntryKind::RwTexture(d, num),
                    (ResourceKind::Typed, ResKind::Buffer) if read >> slot & 1 != 0 => EntryKind::Texels(num),
                    (ResourceKind::RwTyped, ResKind::Buffer) if written >> slot & 1 != 0 => EntryKind::RwTexels(num),
                    (ResourceKind::Typed | ResourceKind::Structured | ResourceKind::Bytes, ResKind::Buffer) => EntryKind::Buffer,
                    (ResourceKind::RwTyped | ResourceKind::RwStructured | ResourceKind::RwBytes | ResourceKind::Append | ResourceKind::Consume, ResKind::Buffer) => EntryKind::RwBuffer,
                    (k, a) => return Err(format!("slot {slot} is a {k:?}, used as a {a:?}")),
                };
                let stride = match (x.kind, what) {
                    (ResourceKind::Bytes | ResourceKind::RwBytes, _) | (_, EntryKind::Texture(..) | EntryKind::RwTexture(..)) => 0,
                    _ => stride,
                };
                entry(&mut m, what, slot, stride)
            }
            (k, r) => return Err(format!("a {r:?} access to slot {slot} of usage {k:#x}")),
        };
        m.of.push(s);
    }
    // Append buffers: the hardware finds a buffer's counter by its slot, four bytes each, in the instruction's offset.
    for i in code.iter().filter(|i| i.enc == Enc::Ds && i.ds_gds()) {
        let at = i.ds_offset0() | i.ds_offset1() << 8;
        let slot = at / 4;
        if p.resource(slot, |k| matches!(k, ResourceKind::Append | ResourceKind::Consume)).is_none() || at % 4 != 0 {
            return Err(format!("{:#x}: a counter at {at}, where no append buffer has one", i.pc));
        }
        let Slot::Entry(k) = entry(&mut m, EntryKind::Counter, slot, 0) else { unreachable!() };
        m.counters.insert(i.pc, k);
    }
    if m.table.len() as u32 > reg.words * 2 {
        return Err(format!("{} table entries, room for {}", m.table.len(), reg.words * 2));
    }
    if m.constants.len() as u32 > reg.constants {
        return Err(format!("{} constant buffers, room for {}", m.constants.len(), reg.constants));
    }
    Ok(m)
}
