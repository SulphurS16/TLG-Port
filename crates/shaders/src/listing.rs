//! A program's listing for people: the machine code with, beside each access, the slot it goes to and its name in the source.

use crate::program::{self, Block, Program, ResourceKind, STRUCTURE, Stage, register, usage};
use crate::slots::{Origin, behind, named, origin};
use gcn::analysis::{ResKind, analyze};
use gcn::{Enc, Inst};
use std::fmt::Write;

/// What a usage and slot are called: `t3 AlbedoMap`, `cb0 ConstantBufferNode`, `u0 DstBuf`, `s1`.
fn called(p: &Program, kind: u8, slot: u32) -> String {
    let (letter, name) = match kind {
        usage::RESOURCE => ("t", named(p, kind, slot).map(|r| r.name.as_str())),
        usage::RW_RESOURCE => ("u", named(p, kind, slot).map(|r| r.name.as_str())),
        usage::CONSTANTS => ("cb", named(p, kind, slot).map(|r| r.name.as_str())),
        usage::SAMPLER => ("s", p.samplers.iter().find(|s| s.0 == slot).map(|s| s.1.as_str())),
        _ => ("?", None),
    };
    format!("{letter}{slot} {}", name.unwrap_or("(not in the reflection)"))
}

/// The field of a constant buffer at a byte, with what is left beyond its beginning: `WorldToScreen+10`.
fn field(b: &Block, at: u32) -> String {
    let Some(f) = b.fields.iter().rev().filter(|f| f.offset <= at).max_by_key(|f| f.offset) else { return format!("+{at:x}") };
    let rest = at - f.offset;
    match (rest.checked_div(f.step), f.count) {
        (Some(n), c) if c > 1 && n < c => format!("{}[{n}]{}", f.name, if rest % f.step != 0 { format!("+{:x}", rest % f.step) } else { String::new() }),
        _ if rest == 0 => f.name.clone(),
        _ => format!("{}+{rest:x}", f.name),
    }
}

/// The listing of a whole program file.
pub fn listing(file: &[u8]) -> Result<String, String> {
    let p = Program::parse(file)?;
    let blocks = Program::blocks(file).unwrap_or_default();
    let code = gcn::decode_program(&p.code).map_err(|e| e.0)?;
    let user = (p.register(register::RSRC2) >> 1 & 31).min(16) as u16;
    let plan = analyze(&code, user, 0);
    let mut out = String::new();
    let o = &mut out;
    let _ = writeln!(o, "; {:?} program, {} instructions, {user} user registers", p.stage, code.len());
    match p.stage {
        Stage::Compute => {
            let r2 = p.register(register::RSRC2);
            let t: Vec<u32> = (0..3).map(|k| p.register(register::THREADS + k)).collect();
            let ids: Vec<&str> = (0..3).filter(|k| r2 >> (7 + k) & 1 != 0).map(|k| ["x", "y", "z"][k]).collect();
            let _ = writeln!(o, "; threads {t:?}, group memory {} bytes; v0.. the thread in its group ({} of x, y, z), s{user}.. the group's {}", (r2 >> 15 & 0x1FF) * 512, (r2 >> 11 & 3) + 1, ids.join(", "));
        }
        Stage::Pixel => {
            let _ = writeln!(o, "; SPI_PS_INPUT_ADDR {:#x}, SPI_SHADER_COL_FORMAT {:#x}, SPI_SHADER_Z_FORMAT {:#x}, DB_SHADER_CONTROL {:#x}", p.register(register::INPUT_ADDR), p.register(register::COL_FORMAT), p.register(register::Z_FORMAT), p.register(register::DB_CONTROL));
        }
        Stage::Vertex => {
            let _ = writeln!(o, "; PA_CL_VS_OUT_CNTL {:#x}, v0 the vertex{}", p.register(register::VS_OUT), if p.register(register::RSRC1) >> 24 & 3 == 3 { ", v3 the instance" } else { "" });
        }
    }
    for r in &p.resources {
        let what = match r.kind {
            ResourceKind::Constants => format!("cb{} {} ({} bytes)", r.slot, r.name, r.size),
            k => {
                let e = if r.element == STRUCTURE {
                    format!("structure of {} bytes", r.size)
                } else {
                    let (n, c) = r.class();
                    format!("{n:?} x{c}")
                };
                let letter = if matches!(k, ResourceKind::Texture(_) | ResourceKind::Typed | ResourceKind::Structured | ResourceKind::Bytes) { "t" } else { "u" };
                format!("{letter}{} {} ({k:?}, {e})", r.slot, r.name)
            }
        };
        let _ = writeln!(o, ";   {what}");
    }
    for s in &p.samplers {
        let _ = writeln!(o, ";   s{} {}", s.0, s.1);
    }
    for u in &p.usage {
        let place = if u.register < 16 { format!("s{}", u.register) } else { format!("word {} of the extended user data", u.register - 16) };
        let _ = writeln!(o, ";   {place}: {}", match u.kind {
            usage::RESOURCE | usage::RW_RESOURCE | usage::CONSTANTS | usage::SAMPLER => format!("the descriptor of {}", called(&p, u.kind, u.slot as u32)),
            usage::RESOURCE_TABLE => "the table of resources".into(),
            usage::SAMPLER_TABLE => "the table of samplers".into(),
            usage::CONSTANT_TABLE => "the table of constant buffers".into(),
            usage::RW_TABLE => "the table of writable resources".into(),
            usage::EXTENDED => "the extended user data".into(),
            usage::FETCH_SHADER => "the fetch program".into(),
            usage::VERTEX_TABLE => "the table of vertex buffers".into(),
            usage::COUNTER_RANGE => format!("the counter of u{}", u.slot),
            k => format!("kind {k:#x}, slot {}", u.slot),
        });
    }
    for v in &p.vertex_inputs {
        let n = p.inputs.iter().find(|i| i.register == v.semantic).map_or(String::new(), |i| format!(" {}{}", i.semantic, i.index));
        let _ = writeln!(o, ";   v{}: input {}{n}, {} components", v.vgpr, v.semantic, v.components);
    }
    let buffer = |i: &Inst, r: usize| -> String {
        let res = &plan.resources[r];
        let at = match i.enc {
            Enc::Smrd => i.smrd_const_offset(),
            _ => Some(i.buf_offset() + if (128..=192).contains(&i.buf_soffset()) { i.buf_soffset() as u32 - 128 } else { 0 }),
        };
        match origin(&p, &res.dwords) {
            Ok(Origin::Slot(usage::CONSTANTS, s)) => {
                let name = called(&p, usage::CONSTANTS, s);
                match (blocks.iter().find(|b| b.slot == s), at) {
                    (Some(b), Some(a)) => format!("{name}.{}", field(b, a)),
                    _ => name,
                }
            }
            Ok(Origin::Slot(k, s)) => called(&p, k, s),
            Ok(Origin::Own(a)) => {
                let k = (a.wrapping_sub(p.embedded_at) / 4) as usize;
                format!("own constants from word {k}: {}", p.embedded.iter().skip(k).take(8).map(|w| format!("{:?}", f32::from_bits(*w))).collect::<Vec<_>>().join(", "))
            }
            Ok(o) => format!("{o:?}"),
            Err(e) => e,
        }
    };
    let targets: std::collections::BTreeSet<u32> = code.iter().filter_map(|i| i.branch_target()).collect();
    for i in &code {
        let note = match i.enc {
            Enc::Smrd if i.op < 8 => match plan.inst_load.get(&i.pc) {
                Some(&k) => {
                    let l = &plan.loads[k];
                    let each = match l.dwords {
                        // (Two or four V#s at once.)
                        8 | 16 if matches!(behind(&p, &l.ptr, l.offset), Ok(Origin::Slot(usage::CONSTANTS | usage::SAMPLER, _))) => 4,
                        n => n,
                    };
                    let mut s = Vec::new();
                    for k in (0..l.dwords).step_by(each as usize) {
                        s.push(match behind(&p, &l.ptr, l.offset + k * 4) {
                            Ok(Origin::Slot(k, n)) => format!("descriptor of {}", called(&p, k, n)),
                            Ok(x) => format!("{x:?}"),
                            Err(e) => e,
                        });
                    }
                    s.join("; ")
                }
                None => "read through a computed pointer".into(),
            },
            Enc::Smrd | Enc::Mubuf | Enc::Mtbuf => plan.inst_res.get(&i.pc).map_or(String::new(), |&(r, _)| buffer(i, r)),
            Enc::Mimg => plan.inst_res.get(&i.pc).map_or(String::new(), |&(r, s)| {
                let one = |r: usize| match origin(&p, &plan.resources[r].dwords) {
                    Ok(Origin::Slot(k, n)) => {
                        let shape = named(&p, k, n).map_or(String::new(), |x| format!(" {:?} {:?}", x.kind, x.class().0));
                        format!("{}{}", called(&p, k, n), if plan.resources[r].kind == ResKind::Image { shape } else { String::new() })
                    }
                    Ok(x) => format!("{x:x?}"),
                    Err(e) => e,
                };
                match s {
                    Some(s) => format!("{} with {}", one(r), one(s)),
                    None => one(r),
                }
            }),
            Enc::Vintrp => p.pixel_inputs.get(i.interp_attr() as usize).map_or(String::new(), |a| {
                let name = p.inputs.iter().find(|x| x.register == a.semantic).map_or(String::new(), |x| format!(" {}", x.name));
                format!("semantic {}{name}{}", a.semantic, if a.flat { ", flat" } else { "" })
            }),
            Enc::Exp if (32..64).contains(&i.exp_target()) => {
                let s: Vec<String> = p.exports.iter().filter(|x| x.index as u32 == i.exp_target() - 32).map(|x| format!("semantic {}", x.semantic)).collect();
                if s.is_empty() { "read by nobody".into() } else { s.join(", ") }
            }
            _ => String::new(),
        };
        if targets.contains(&i.pc) {
            let _ = writeln!(o, "L{:x}:", i.pc);
        }
        let _ = writeln!(o, "  {:05x}: {}", i.pc, if note.is_empty() { gcn::disasm(i).trim_end().to_string() } else { format!("{:<72} ; {note}", gcn::disasm(i)) });
    }
    if !p.embedded.is_empty() {
        let _ = writeln!(o, "; own constants, from byte {:#x} on:", p.embedded_at);
        for (k, c) in p.embedded.chunks(4).enumerate() {
            let _ = writeln!(o, ";   {:4}: {}", k * 4, c.iter().map(|w| format!("{w:08x} {:?}", f32::from_bits(*w))).collect::<Vec<_>>().join("  "));
        }
    }
    for e in &plan.errors {
        let _ = writeln!(o, "; not followed: {e}");
    }
    let _ = program::STRUCTURE;
    Ok(out)
}
