//! A shader program file (`.sb`) taken apart: the machine code, the registers Sony's compiler set for its stage, the resource
//! slots and how their descriptors arrive, the values it takes and gives, and the names and types of all of it.
//!
//! The file: a 0x24-byte wrapper; `Shdr` (16 bytes: the stage's number at +8, the words of the stage's header at +9); that
//! header (two common words, the stage's registers, counts, then the slots and the semantics); the code; the slots again and
//! `OrbShdr` (28 bytes); the constants embedded in the program; the reflection (counts, then records of 24 bytes for
//! resources, 36 for fields, 16 for samplers, inputs and outputs, then the constants' initial values and the names).
//!
//! A vertex program that comes in several forms (plain, for other stages) lies in a container, `JSSB`: the number of forms at
//! +5, then for each its kind, size and place (8 bytes). The plain one, kind 0, is the program here.

use crate::{Dim, Num};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stage {
    Vertex,
    Pixel,
    Compute,
}

/// How a slot's descriptor, or a table of them, arrives in the user registers (Sony's numbering).
pub mod usage {
    pub const RESOURCE: u8 = 0x00;
    pub const SAMPLER: u8 = 0x01;
    pub const CONSTANTS: u8 = 0x02;
    pub const RW_RESOURCE: u8 = 0x04;
    pub const COUNTER_RANGE: u8 = 0x07;
    pub const FETCH_SHADER: u8 = 0x12;
    pub const RESOURCE_TABLE: u8 = 0x13;
    pub const SAMPLER_TABLE: u8 = 0x15;
    pub const CONSTANT_TABLE: u8 = 0x16;
    pub const VERTEX_TABLE: u8 = 0x17;
    pub const RW_TABLE: u8 = 0x19;
    pub const EXTENDED: u8 = 0x1B;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    pub kind: u8,
    pub slot: u8,
    /// User register, or 16 + the word of the extended user data.
    pub register: u8,
    /// As in the file: whether the descriptor has eight words, and what else Sony's tools note.
    pub flags: u8,
}

/// What a resource is, as the program's source declared it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceKind {
    Texture(Dim),
    /// Elements of plain numbers whose format stands in the view (`DataBuffer<uint3>`).
    Typed,
    /// Elements of a structure (`RegularBuffer<T>`).
    Structured,
    Bytes,
    RwTexture(Dim),
    RwTyped,
    RwStructured,
    RwBytes,
    Append,
    Consume,
    Constants,
}

impl ResourceKind {
    /// Whether it lies in a slot for reading (`t`).
    pub fn read(self) -> bool {
        matches!(self, ResourceKind::Texture(_) | ResourceKind::Typed | ResourceKind::Structured | ResourceKind::Bytes)
    }
    /// Whether it lies in a slot for writing (`u`).
    pub fn written(self) -> bool {
        !self.read() && self != ResourceKind::Constants
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Resource {
    pub kind: ResourceKind,
    pub slot: u32,
    /// A constant buffer's bytes, a structured buffer's element.
    pub size: u32,
    /// Sony's number of the element type (0-3 float1-4, 8-11 int1-4, 12-15 uint1-4).
    pub element: u8,
    pub name: String,
}

/// A constant buffer as the program's source declared it.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub slot: u32,
    pub size: u32,
    pub name: String,
    pub fields: Vec<Field>,
}

/// A field of a constant buffer; of a structure's, each member is one.
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub name: String,
    pub offset: u32,
    /// Sony's number of the type: 0-3 float1-4, 0x1F a matrix of 3 rows, 0x23 of 4, ...
    pub ty: u8,
    /// So many of them, each so many bytes after the last one.
    pub count: u32,
    pub step: u32,
}

/// A value's number class and components by Sony's type number.
pub fn class(ty: u8) -> (Num, u8) {
    match ty {
        0..=3 => (Num::Float, ty + 1),
        8..=11 => (Num::Int, ty - 7),
        12..=15 => (Num::Uint, ty - 11),
        _ => (Num::Float, 4),
    }
}

/// An input or output of the reflection.
#[derive(Clone, Debug, PartialEq)]
pub struct Value {
    pub ty: u8,
    /// Vertex inputs: the semantic of `Program::vertex_inputs` it is.
    pub register: u8,
    pub index: u8,
    pub name: String,
    pub semantic: String,
}

/// A vertex input: where the fetch leaves it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VertexInput {
    pub semantic: u8,
    pub vgpr: u8,
    pub components: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parameter {
    pub semantic: u8,
    /// Exports: the parameter's number in the code. Pixel inputs: the attribute's.
    pub index: u8,
    pub flat: bool,
    /// Pixel inputs nothing feeds: 0 (0,0,0,0), 1 (0,0,0,1), 2 (1,1,1,0), 3 (1,1,1,1).
    pub default: u8,
}

#[derive(Clone, Debug)]
pub struct Program {
    pub stage: Stage,
    pub code: Vec<u32>,
    /// The stage's registers as in the file's header, after the two common words (`register`).
    pub registers: Vec<u32>,
    pub usage: Vec<Usage>,
    /// Constants compiled into the program, and the byte they begin at, counted from the code's beginning: programs find them
    /// as slot 15 or from their own program counter.
    pub embedded: Vec<u32>,
    pub embedded_at: u32,
    pub resources: Vec<Resource>,
    pub vertex_inputs: Vec<VertexInput>,
    /// Vertex programs: the user registers that get the draw's base vertex and its base instance.
    pub bases: [u8; 2],
    pub exports: Vec<Parameter>,
    pub pixel_inputs: Vec<Parameter>,
    pub inputs: Vec<Value>,
    pub outputs: Vec<Value>,
    /// Slot and name.
    pub samplers: Vec<(u32, String)>,
}

/// Places in `Program::registers`: the stage's hardware registers, as the header holds them.
pub mod register {
    /// FLOAT_MODE, VGPR_COMP_CNT.
    pub const RSRC1: usize = 2;
    /// User registers; compute: which group and thread numbers are handed over, group memory.
    pub const RSRC2: usize = 3;
    /// Vertex: PA_CL_VS_OUT_CNTL.
    pub const VS_OUT: usize = 6;
    /// Pixel: SPI_SHADER_Z_FORMAT, SPI_SHADER_COL_FORMAT, SPI_PS_INPUT_ADDR, SPI_BARYC_CNTL, DB_SHADER_CONTROL.
    pub const Z_FORMAT: usize = 4;
    pub const COL_FORMAT: usize = 5;
    pub const INPUT_ADDR: usize = 7;
    pub const BARYC_CONTROL: usize = 9;
    pub const DB_CONTROL: usize = 10;
    /// Compute: threads per group in x; y and z follow.
    pub const THREADS: usize = 4;
}

fn u16_at(d: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(d.get(o..o + 2)?.try_into().ok()?))
}
fn u32_at(d: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(d.get(o..o + 4)?.try_into().ok()?))
}
fn find(d: &[u8], what: &[u8], from: usize) -> Option<usize> {
    d.get(from..)?.windows(what.len()).position(|w| w == what).map(|p| p + from)
}
fn words(d: &[u8]) -> Vec<u32> {
    d.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The plain form in a container, the file itself otherwise.
fn plain(d: &[u8]) -> Option<&[u8]> {
    if !d.starts_with(b"JSSB") {
        return Some(d);
    }
    (0..*d.get(5)? as usize).map(|i| 8 + i * 8).find(|&o| u16_at(d, o) == Some(0)).and_then(|o| {
        let (size, at) = (u16_at(d, o + 2)? as usize, u32_at(d, o + 4)? as usize);
        d.get(at..at + size)
    })
}

/// Where the parts of a file lie.
struct Layout {
    /// `Shdr`, the code's beginning and the first info block after it.
    head: usize,
    code: usize,
    info: usize,
    /// The reflection.
    names: usize,
}

impl Layout {
    fn of(d: &[u8]) -> Option<Layout> {
        let head = find(d.get(..0x80.min(d.len()))?, b"Shdr", 0)?;
        let code = head + 16 + *d.get(head + 9)? as usize * 4;
        let info = find(d, b"OrbShdr", code)?;
        Some(Layout { head, code, info, names: info + 28 + u16_at(d, head + 20)? as usize * 16 })
    }
}

impl Program {
    /// Reads a whole program file.
    pub fn parse(d: &[u8]) -> Result<Program, String> {
        plain(d).and_then(Self::read).ok_or_else(|| "not a program file, or cut short".to_string())?
    }

    /// The size of the file at `d` from its own headers, for a program in memory whose size isn't known.
    pub fn size(d: &[u8]) -> Option<usize> {
        if d.starts_with(b"JSSB") {
            // (The forms lie one after the other, each at a multiple of 8, and so does the end.)
            let ends = (0..*d.get(5)? as usize).map(|i| Some((u32_at(d, 12 + i * 8)? as usize + u16_at(d, 10 + i * 8)? as usize).next_multiple_of(8)));
            return ends.collect::<Option<Vec<_>>>()?.into_iter().max();
        }
        let r = Layout::of(d)?.names;
        let io = u32_at(d, r + 16)?;
        let values = (io & 255) + (io >> 8 & 255) + (io >> 16 & 255);
        let records = u32_at(d, r)? as usize * 24 + u32_at(d, r + 8)? as usize * 36 + u32_at(d, r + 12)? as usize * 16 + values as usize * 16;
        Some(r + 28 + records + u32_at(d, r + 20)? as usize + u32_at(d, r + 24)? as usize)
    }

    /// The constant buffers of a whole program file with their fields. (Fields come buffer after buffer, in the order of the
    /// buffers; a structure's is followed by its members.)
    pub fn blocks(d: &[u8]) -> Option<Vec<Block>> {
        let d = plain(d)?;
        let r = Layout::of(d)?.names;
        let (nr, nf) = (u32_at(d, r)? as usize, u32_at(d, r + 8)? as usize);
        let mut out = Vec::new();
        let mut o = r + 28;
        for _ in 0..nr {
            if *d.get(o + 8)? == 0x16 {
                out.push(Block { slot: u32_at(d, o)?, size: u32_at(d, o + 4)?, name: name(d, o + 20)?, fields: Vec::new() });
            }
            o += 24;
        }
        let (mut at, mut last, mut whole) = (usize::MAX, u32::MAX, None::<(u32, u32)>);
        for _ in 0..nf {
            let (ty, offset, size, count) = (u32_at(d, o)?, u32_at(d, o + 4)?, u32_at(d, o + 8)?, u32_at(d, o + 12)?);
            // (Those of the buffer itself are marked in the upper byte; members have no size of their own.)
            if ty >> 24 == 3 {
                if at == usize::MAX || offset <= last && offset == 0 {
                    at = at.wrapping_add(1);
                }
                last = offset;
                let n = count.max(1);
                if ty as u8 == STRUCTURE {
                    whole = Some((n, size / n));
                } else {
                    whole = None;
                    out.get_mut(at)?.fields.push(Field { name: name(d, o + 28)?, offset, ty: ty as u8, count: n, step: size / n });
                }
            } else if let Some((n, step)) = whole {
                // (Its offset is counted from the buffer's beginning as well.)
                out.get_mut(at)?.fields.push(Field { name: name(d, o + 28)?, offset, ty: ty as u8, count: n, step });
            }
            o += 36;
        }
        Some(out)
    }

    fn read(d: &[u8]) -> Option<Result<Program, String>> {
        let l = Layout::of(d)?;
        let header = l.head + 16;
        let code = words(d.get(l.code..l.info)?);
        let hb = d.get(header..l.code)?;
        let h = words(hb);
        let slots = (*h.first()? >> 24) as usize;
        // By stage: the byte of the header with the number of inputs (the number of outputs follows it).
        let (stage, counts) = match d[l.head + 8] {
            1 => (Stage::Vertex, 36),
            2 => (Stage::Pixel, 56),
            4 => (Stage::Compute, 0),
            t => return Some(Err(format!("a program of stage {t}, which this game doesn't use"))),
        };
        // The slots, repeated after the code; in the header the semantics follow them.
        let chunk = *d.get(l.info + 12)? as usize * 4;
        let table = l.info.checked_sub(chunk + slots * 4)?;
        let usage: Vec<Usage> = d.get(table..table + slots * 4)?.chunks_exact(4).map(|b| Usage { kind: b[0], slot: b[1], register: b[2], flags: b[3] }).collect();
        let mut o = if slots == 0 { counts + 4 } else { find(hb, &d[table..table + slots * 4], 8)? + slots * 4 };
        let (mut vertex_inputs, mut exports, mut pixel_inputs, mut bases) = (vec![], vec![], vec![], [0; 2]);
        match stage {
            Stage::Vertex => {
                // (The byte after the counts and the mode: a register in each half.)
                let b = *hb.get(counts + 3)?;
                bases = [b & 15, b >> 4];
                for _ in 0..*hb.get(counts)? {
                    let b = hb.get(o..o + 4)?;
                    vertex_inputs.push(VertexInput { semantic: b[0], vgpr: b[1], components: b[2] });
                    o += 4;
                }
                for _ in 0..*hb.get(counts + 1)? {
                    let v = u16_at(hb, o)?;
                    exports.push(Parameter { semantic: v as u8, index: (v >> 8) as u8 & 31, flat: false, default: 0 });
                    o += 2;
                }
            }
            Stage::Pixel => {
                for i in 0..*hb.get(counts)? {
                    let v = u16_at(hb, o)?;
                    pixel_inputs.push(Parameter { semantic: v as u8, index: i, flat: v & 0x400 != 0, default: (v >> 8) as u8 & 3 });
                    o += 2;
                }
            }
            Stage::Compute => {}
        }
        let embedded = words(d.get(l.info + 28..l.names)?);
        // Reflection.
        let r = l.names;
        let (nr, nf, ns, io) = (u32_at(d, r)? as usize, u32_at(d, r + 8)? as usize, u32_at(d, r + 12)? as usize, u32_at(d, r + 16)?);
        let mut o = r + 28;
        let mut resources = Vec::new();
        for _ in 0..nr {
            let t = d.get(o + 8..o + 12)?;
            let kind = match t[0] {
                0x00 => ResourceKind::Typed,
                0x01 => ResourceKind::Texture(Dim::D1),
                0x02 => ResourceKind::Texture(Dim::D2),
                0x03 => ResourceKind::Texture(Dim::D3),
                0x04 => ResourceKind::Texture(Dim::Cube),
                0x06 => ResourceKind::Texture(Dim::D2Array),
                0x07 => ResourceKind::Texture(Dim::CubeArray),
                0x08 => ResourceKind::Texture(Dim::D2Ms),
                0x0A => ResourceKind::Structured,
                0x0B => ResourceKind::Bytes,
                0x0C => ResourceKind::RwTyped,
                0x0D => ResourceKind::RwTexture(Dim::D1),
                0x0E => ResourceKind::RwTexture(Dim::D2),
                0x0F => ResourceKind::RwTexture(Dim::D3),
                0x11 => ResourceKind::RwTexture(Dim::D2Array),
                0x12 => ResourceKind::RwStructured,
                0x13 => ResourceKind::RwBytes,
                0x14 => ResourceKind::Append,
                0x15 => ResourceKind::Consume,
                0x16 => ResourceKind::Constants,
                k => return Some(Err(format!("unknown resource type {k:#x}"))),
            };
            resources.push(Resource { kind, slot: u32_at(d, o)?, size: u32_at(d, o + 4)?, element: t[2], name: name(d, o + 20)? });
            o += 24;
        }
        o += nf * 36;
        let mut samplers = Vec::new();
        for _ in 0..ns {
            samplers.push((u32_at(d, o + 8)?, name(d, o + 12)?));
            o += 16;
        }
        let mut inputs = Vec::new();
        for _ in 0..(io & 255) + (io >> 8 & 255) {
            let b = d.get(o..o + 4)?;
            inputs.push(Value { ty: b[0], register: b[3], index: b[2], name: name(d, o + 8)?, semantic: name(d, o + 12)? });
            o += 16;
        }
        let outputs = inputs.split_off((io & 255) as usize);
        let embedded_at = (l.info + 28 - l.code) as u32;
        Some(Ok(Program { stage, code, registers: h.get(2..)?.to_vec(), usage, embedded, embedded_at, resources, vertex_inputs, bases, exports, pixel_inputs, inputs, outputs, samplers }))
    }

    /// The reflection's record of a slot.
    pub fn resource(&self, slot: u32, what: impl Fn(ResourceKind) -> bool) -> Option<&Resource> {
        self.resources.iter().find(|r| r.slot == slot && what(r.kind))
    }

    /// One of the stage's registers (`register`).
    pub fn register(&self, which: usize) -> u32 {
        self.registers.get(which).copied().unwrap_or(0)
    }
}

/// The element type of structures.
pub const STRUCTURE: u8 = 0x6A;

impl Resource {
    /// The number class and components of its elements (of those that are plain numbers).
    pub fn class(&self) -> (Num, u8) {
        class(self.element)
    }
}

/// The name a record's field at `o` points to.
fn name(d: &[u8], o: usize) -> Option<String> {
    let p = o + u32_at(d, o)? as usize;
    let e = d.get(p..)?.iter().position(|&c| c == 0)? + p;
    Some(String::from_utf8_lossy(&d[p..e]).into_owned())
}
