//! Which registers an instruction reads and writes.

use gcn::{Enc, Inst, OP_EXEC_LO, OP_VCC_LO, OP_VGPR0, sop_is_64};

/// How many of a vector instruction's source fields mean something.
pub fn sources(i: &Inst) -> usize {
    match i.enc {
        Enc::Vop1 => (i.op != 0) as usize,
        Enc::Vop2 | Enc::Vopc => 2,
        Enc::Vop3 => match i.op {
            0..=0xFF => 2,
            // (The third is a lane mask.)
            0x100 | 0x128..=0x12A => 3,
            0x101..=0x13F | 0x161..=0x16C => 2,
            0x140..=0x17F | 0x200.. => 3,
            0x180 => 0,
            _ => 1,
        },
        _ => 0,
    }
}

/// Words a plain buffer load or store moves (12 to 15, 28 to 31: one, two, four, three).
pub fn plain_words(op: u16) -> u32 {
    [1, 2, 4, 3][op as usize & 3]
}

/// Words a group memory access moves with each of its addresses, and how many addresses it has.
pub fn group_words(op: u16) -> (u32, u32) {
    match op {
        14 | 15 | 55 | 56 => (1, 2),
        77 | 118 => (2, 1),
        78 | 79 | 119 | 120 => (2, 2),
        222 | 254 => (3, 1),
        223 | 255 => (4, 1),
        _ => (1, 1),
    }
}

/// Group memory: whether an access reads and whether it writes. (Atomics do both; a lane swizzle touches none.)
pub fn group_access(op: u16) -> (bool, bool) {
    match op {
        13 | 14 | 15 | 30 | 31 | 77 | 78 | 79 | 222 | 223 => (false, true),
        54..=60 | 118..=120 | 254 | 255 => (true, false),
        53 => (false, false),
        _ => (true, true),
    }
}

/// How far `v_movrels_b32` may reach from its first register.
pub const MOVREL_SPAN: u32 = 64;

/// The vector registers an instruction writes: the first and how many.
pub fn written(i: &Inst) -> Option<(u32, u32)> {
    let d = i.vdst() as u32;
    let n = match i.enc {
        Enc::Vop1 if !matches!(i.op, 0 | 2) => 1,
        // (v_readlane writes a scalar register.)
        Enc::Vop2 if i.op != 1 => 1,
        Enc::Vop3 => match i.op {
            0..=0xFF | 0x101 | 0x180 | 0x182 => return None,
            0x161..=0x163 | 0x176 | 0x177 => 2,
            _ => 1,
        },
        Enc::Vintrp => 1,
        Enc::Mubuf | Enc::Mtbuf => {
            let n = match i.op {
                0..=3 => i.op as u32 + 1,
                8..=11 if i.enc == Enc::Mubuf => 1,
                12..=15 if i.enc == Enc::Mubuf => plain_words(i.op),
                48..=61 if i.enc == Enc::Mubuf && i.buf_glc() => 1,
                _ => return None,
            };
            return Some((i.mem_vdata() as u32, n));
        }
        Enc::Mimg => {
            let n = match i.op {
                8..=11 => return None,
                64..=95 => 4,
                _ => i.mimg_dmask().count_ones(),
            };
            return Some((i.mem_vdata() as u32, n));
        }
        Enc::Ds => match i.op {
            53 | 61..=63 | 32..=52 => 1,
            54..=60 | 118..=120 | 254 | 255 => {
                let (w, n) = group_words(i.op);
                w * n
            }
            _ => return None,
        },
        _ => return None,
    };
    Some((d, n))
}

/// Calls `f` with each run of vector registers an instruction may read (rather one too many than one too few).
pub fn read(i: &Inst, f: &mut dyn FnMut(u32, u32)) {
    match i.enc {
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 => {
            let op = i.vop3_equiv().unwrap_or(0);
            for k in 0..sources(i) {
                let s = i.src(k);
                if s >= OP_VGPR0 {
                    let n = match op {
                        0x1C3 | 0x1C4 => MOVREL_SPAN,
                        0xA0..=0xBF | 0xE0..=0xFF => 2,
                        0x161..=0x163 if k == 0 => 2,
                        0x176 | 0x177 if k == 2 => 2,
                        _ => 1,
                    };
                    f((s - OP_VGPR0) as u32, n);
                }
            }
            // (Multiply and accumulate; a lane written into.)
            if matches!(op, 0x106 | 0x11F | 0x102) {
                f(i.vdst() as u32, 1);
            }
        }
        Enc::Mubuf | Enc::Mtbuf => {
            f(i.mem_vaddr() as u32, i.buf_idxen() as u32 + i.buf_offen() as u32);
            let n = match i.op {
                4..=7 => i.op as u32 - 3,
                24 | 26 => 1,
                28..=31 => plain_words(i.op),
                49 => 2,
                48..=61 => 1,
                _ => 0,
            };
            f(i.mem_vdata() as u32, n);
        }
        Enc::Mimg => {
            f(i.mem_vaddr() as u32, 13);
            if matches!(i.op, 8..=11) {
                f(i.mem_vdata() as u32, i.mimg_dmask().count_ones());
            }
        }
        Enc::Ds => {
            if !matches!(i.op, 61..=63) {
                f(i.ds_addr() as u32, 1);
            }
            let (w, n) = group_words(i.op);
            if group_access(i.op).1 {
                f(i.ds_data0() as u32, w);
                if n == 2 {
                    f(i.ds_data1() as u32, w);
                }
            }
        }
        Enc::Exp => {
            for k in 0..4 {
                let on = if i.exp_compr() { k < 2 && i.exp_en() >> (2 * k) & 3 != 0 } else { i.exp_en() >> k & 1 != 0 };
                if on {
                    f(i.exp_vsrc(k) as u32, 1);
                }
            }
        }
        _ => {}
    }
}

/// Calls `f` with each run of scalar registers an instruction reads.
pub fn scalar_read(i: &Inst, f: &mut dyn FnMut(u32, u32)) {
    let mut one = |s: u16, n: u32| {
        if s < 128 {
            f(s as u32, n);
        }
    };
    match i.enc {
        Enc::Sop2 => {
            let n = 1 + sop_is_64(i.enc, i.op) as u32;
            one(i.ssrc0(), n);
            one(i.ssrc1(), n);
        }
        Enc::Sop1 if i.op != 31 => one(i.ssrc0(), 1 + sop_is_64(i.enc, i.op) as u32),
        Enc::Sopc => {
            one(i.ssrc0(), 1);
            one(i.ssrc1(), 1);
        }
        Enc::Sopk if matches!(i.op, 2..=16) => one(i.sdst(), 1),
        Enc::Smrd => {
            one(i.smrd_sbase(), if i.op < 8 { 2 } else { 4 });
            if i.smrd_const_offset().is_none() {
                one(i.smrd_offset() as u16, 1);
            }
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 => {
            if let Some((true, ..)) | None = i.const_lane_op() {
                for k in 0..sources(i) {
                    one(i.src(k), 1);
                }
            }
        }
        Enc::Mubuf | Enc::Mtbuf => {
            one(i.mem_srsrc(), 4);
            one(i.buf_soffset(), 1);
        }
        Enc::Mimg => {
            one(i.mem_srsrc(), 8);
            if i.op >= 32 {
                one(i.mimg_ssamp(), 4);
            }
        }
        _ => {}
    }
}

/// The scalar registers an instruction writes, apart from EXEC beside another: the first and how many.
pub fn scalar_written(i: &Inst) -> Option<(u32, u32)> {
    let d = i.sdst() as u32;
    let n = match i.enc {
        Enc::Sop1 | Enc::Sop2 => 1 + sop_is_64(i.enc, i.op) as u32,
        Enc::Sopk if matches!(i.op, 0 | 2 | 15 | 16 | 18) => 1,
        Enc::Smrd if i.op < 13 => 1 << (i.op & 7).min(4),
        Enc::Smrd if i.op == 30 => 2,
        Enc::Vopc => return Some((i.vopc_sdst() as u32, 2)),
        // (Carries.)
        Enc::Vop2 if (37..=42).contains(&i.op) => return Some((OP_VCC_LO as u32, 2)),
        Enc::Vop3 if i.op < 0x100 => return Some((i.vdst() as u32, 2)),
        Enc::Vop3 if i.is_vop3b() => 2,
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 if matches!(i.vop3_equiv(), Some(0x101 | 0x182)) => return Some((i.vdst() as u32, 1)),
        _ => return None,
    };
    Some((d, n))
}

/// Whether an instruction may write EXEC.
pub fn writes_exec(i: &Inst) -> bool {
    let beside = match i.enc {
        Enc::Vopc => i.op >> 4 & 1 == 1,
        Enc::Vop3 => i.op < 0x100 && i.op >> 4 & 1 == 1,
        Enc::Sop1 => (36..=43).contains(&i.op),
        _ => false,
    };
    beside || scalar_written(i).is_some_and(|(d, n)| d < OP_EXEC_LO as u32 + 2 && d + n > OP_EXEC_LO as u32)
}
