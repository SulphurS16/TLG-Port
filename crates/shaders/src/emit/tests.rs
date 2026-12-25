//! Small programs written by hand, each with one thing that once went wrong in this port or its relatives, or that is new here.
//! What a whole program gives is compared with the console's machine code in `examples/check`; here it is the module that is
//! looked at.

use crate::program::{Parameter, Program, Resource, ResourceKind, STRUCTURE, Stage, Usage, register, usage};
use crate::{Dim, EntryKind, Num, Options, Shader, translate};
use rspirv::spirv::{GlslStd450Op as GL, Op};

/// A program of this stage without slots.
fn program(stage: Stage, code: &[u32]) -> Program {
    let mut registers = vec![0; 16];
    match stage {
        // Two user registers, v0 the thread in x; 64 threads.
        Stage::Compute => {
            registers[register::RSRC2] = 2 << 1;
            registers[register::THREADS..register::THREADS + 3].copy_from_slice(&[64, 1, 1]);
        }
        Stage::Pixel => {
            registers[register::INPUT_ADDR] = 2;
            registers[register::COL_FORMAT] = 9;
        }
        Stage::Vertex => {}
    }
    Program {
        stage,
        code: code.to_vec(),
        registers,
        usage: vec![],
        embedded: vec![],
        embedded_at: 0,
        resources: vec![],
        vertex_inputs: vec![],
        bases: [0; 2],
        exports: vec![],
        pixel_inputs: vec![],
        inputs: vec![],
        outputs: vec![],
        samplers: vec![],
    }
}

/// A compute program that reads `t0` and writes `u0`: both descriptors in user registers (s0, s4), elements of these types.
fn reads_and_writes(read: u8, written: u8, code: &[u32]) -> Program {
    let mut p = program(Stage::Compute, code);
    p.registers[register::RSRC2] = 8 << 1;
    p.usage = vec![slot(usage::RESOURCE, 0, 0), slot(usage::RW_RESOURCE, 0, 4)];
    p.resources = vec![resource(ResourceKind::Typed, 0, 0, read), resource(ResourceKind::RwTyped, 0, 0, written)];
    p
}
fn slot(kind: u8, slot: u8, register: u8) -> Usage {
    Usage { kind, slot, register, flags: 0 }
}
fn resource(kind: ResourceKind, slot: u32, size: u32, element: u8) -> Resource {
    Resource { kind, slot, size, element, name: "x".into() }
}
const FLOAT1: u8 = 0;
const FLOAT2: u8 = 1;
const UINT1: u8 = 12;

/// A module's instructions: the operation and its words (type and result first, where it has them).
struct Module(Vec<(Op, Vec<u32>)>);
impl Module {
    fn of(p: &Program, o: &Options) -> (Shader, Module) {
        let s = translate(p, o).unwrap_or_else(|e| panic!("{e}"));
        assert!(s.warnings.is_empty(), "{:?}", s.warnings);
        let (mut l, mut at) = (Vec::new(), 5);
        while at < s.spirv.len() {
            let n = (s.spirv[at] >> 16) as usize;
            l.push((Op::from_u32(s.spirv[at] & 0xFFFF).unwrap(), s.spirv[at + 1..at + n].to_vec()));
            at += n;
        }
        (s, Module(l))
    }
    fn all(&self, op: Op) -> Vec<&[u32]> {
        self.0.iter().filter(|i| i.0 == op).map(|i| &i.1[..]).collect()
    }
    fn count(&self, op: Op) -> usize {
        self.all(op).len()
    }
    /// How often a function of GLSL.std.450 is used.
    fn uses(&self, f: GL) -> usize {
        self.all(Op::ExtInst).iter().filter(|w| w[3] == f as u32).count()
    }
    /// The constant a value is.
    fn constant(&self, id: u32) -> Option<u32> {
        self.all(Op::Constant).iter().find(|w| w[1] == id).map(|w| w[2])
    }
    /// The instruction that makes a value.
    fn made(&self, id: u32) -> &(Op, Vec<u32>) {
        self.0.iter().find(|i| i.1.get(1) == Some(&id) && !matches!(i.0, Op::Store | Op::Decorate)).unwrap_or_else(|| panic!("%{id} isn't made"))
    }
    /// What the only store writes, past casts.
    fn stored(&self) -> u32 {
        let l = self.all(Op::Store);
        assert_eq!(l.len(), 1, "{l:?}");
        self.uncast(l[0][1])
    }
    fn uncast(&self, id: u32) -> u32 {
        if self.constant(id).is_some() {
            return id;
        }
        match self.made(id) {
            (Op::Bitcast, w) => self.uncast(w[2]),
            _ => id,
        }
    }
}

// Instructions by hand (GCN3 numbering of the PS4's chip).

const END: u32 = 0xBF81_0000;
fn vop1(op: u32, d: u32, src: u32) -> u32 {
    0x7E00_0000 | d << 17 | op << 9 | src
}
fn vop2(op: u32, d: u32, src: u32, v: u32) -> u32 {
    op << 25 | d << 17 | v << 9 | src
}
fn vop3(op: u32, d: u32, src: [u32; 3], abs: u32, neg: u32, clamp: bool) -> [u32; 2] {
    [0xD000_0000 | op << 17 | (clamp as u32) << 11 | abs << 8 | d, neg << 29 | src[2] << 18 | src[1] << 9 | src[0]]
}
/// `buffer_load_format_x` and the like: `n` components of the element `v`, descriptor from register `s` on.
fn mubuf(op: u32, data: u32, v: u32, s: u32) -> [u32; 2] {
    [0xE000_0000 | op << 18 | 1 << 13, 0x8000_0000 | s / 4 << 16 | data << 8 | v]
}
const V: u32 = 256;

/// Loads element v0 of t0 to v1 (and v2), runs `code`, stores v3 to element v0 of u0.
fn between(components: u32, code: &[u32]) -> Vec<u32> {
    let mut l = mubuf(components - 1, 1, 0, 0).to_vec();
    l.extend(code);
    l.extend(mubuf(4, 3, 0, 4));
    l.push(END);
    l
}

#[test]
fn least_and_greatest_drop_what_is_not_a_number() {
    // v_min_f32 v3, v1, v2; v_max_f32 v3, v3, v1; v_med3_f32 v3, v3, v1, v2; v_mul_f32 v3, v3, v3 clamp
    let mut code = vec![vop2(0xF, 3, V + 1, 2), vop2(0x10, 3, V + 3, 1)];
    code.extend(vop3(0x157, 3, [V + 3, V + 1, V + 2], 0, 0, false));
    code.extend(vop3(0x108, 3, [V + 3, V + 3, 0], 0, 0, true));
    let (_, m) = Module::of(&reads_and_writes(FLOAT2, FLOAT1, &between(2, &code)), &Options::default());
    // (GLSL's own least, greatest and clamp leave open what becomes of it.)
    assert_eq!(m.uses(GL::FMin) + m.uses(GL::FMax) + m.uses(GL::FClamp), 0);
    assert!(m.uses(GL::NMin) >= 2 && m.uses(GL::NMax) >= 2);
    assert_eq!(m.uses(GL::NClamp), 1);
    // (The middle of three is the least of the others if one isn't a number: that is asked, value by value.)
    assert!(m.all(Op::FOrdEqual).iter().any(|w| w[2] == w[3]));
}

#[test]
fn holding_between_constants_is_one_step() {
    // v_med3_f32 v3, v1, 0, 1.0
    let code = vop3(0x157, 3, [V + 1, 128, 242], 0, 0, false);
    let (_, m) = Module::of(&reads_and_writes(FLOAT1, FLOAT1, &between(1, &code)), &Options::default());
    assert_eq!((m.uses(GL::NClamp), m.uses(GL::NMin), m.uses(GL::NMax)), (1, 0, 0));
}

#[test]
fn moves_obey_sign_modifiers_and_nothing_else() {
    // v_mov_b32 v3, -v1 (VOP3)
    let (_, m) = Module::of(&reads_and_writes(FLOAT1, FLOAT1, &between(1, &vop3(0x181, 3, [V + 1, 0, 0], 0, 1, false))), &Options::default());
    let (op, w) = m.made(m.stored());
    assert_eq!(*op, Op::BitwiseXor);
    assert_eq!(m.constant(w[3]), Some(0x8000_0000));
    // v_cndmask_b32 v3, v1, -v1, vcc: the sign of one side only, after v_cmp_gt_f32 vcc, 0, v1
    let mut code = vec![0x7C00_0000 | 4 << 17 | 1 << 9 | 128];
    code.extend(vop3(0x100, 3, [V + 1, V + 1, 106], 0, 2, false));
    let (_, m) = Module::of(&reads_and_writes(FLOAT1, FLOAT1, &between(1, &code)), &Options::default());
    let (op, w) = m.made(m.stored());
    assert_eq!(*op, Op::Select);
    assert_eq!(*m.made(w[3]), (Op::BitwiseXor, m.made(w[3]).1.clone()));
    assert_eq!(m.made(w[4]).0, Op::Load);
}

#[test]
fn sines_count_in_turns() {
    // v_sin_f32 v3, v1
    let (_, m) = Module::of(&reads_and_writes(FLOAT1, FLOAT1, &between(1, &[vop1(0x35, 3, V + 1)])), &Options::default());
    let sine = m.all(Op::ExtInst).into_iter().find(|w| w[3] == GL::Sin as u32).unwrap().to_vec();
    let (op, w) = m.made(sine[4]);
    assert_eq!(*op, Op::FMul);
    assert_eq!(m.constant(w[3]), Some(std::f32::consts::TAU.to_bits()));
    let (op, w) = m.made(w[2]);
    assert_eq!((*op, w[3]), (Op::ExtInst, GL::Fract as u32));
}

#[test]
fn a_denormal_comes_through_a_typed_read_untouched() {
    // A packed normal in a stream of floats: read, moved, written. No float is ever made of it.
    let (s, m) = Module::of(&reads_and_writes(FLOAT1, FLOAT1, &between(1, &[vop1(1, 3, V + 1)])), &Options::default());
    assert_eq!(s.table.iter().map(|e| (e.kind, e.slot, e.stride)).collect::<Vec<_>>(), [(EntryKind::Buffer, 0, 4), (EntryKind::RwBuffer, 0, 4)]);
    assert_eq!(m.made(m.stored()).0, Op::Load);
    assert_eq!(m.count(Op::Bitcast), 0);
}

#[test]
fn numbers_of_the_ports_own() {
    // v_madmk_f32 v3, v1, 0.6, v1; v_mul_f32 v3, 0.6, v3; v_add_f32 v3, 0.5, v3
    let point6 = 0.6f32.to_bits();
    let code = [vop2(0x20, 3, V + 1, 1), point6, vop2(8, 3, 255, 3), point6, vop2(3, 3, 240, 3)];
    let p = reads_and_writes(FLOAT1, FLOAT1, &between(1, &code));
    let holds = |m: &Module, v: f32| m.all(Op::Constant).iter().any(|w| w[2] == v.to_bits());
    let (s, m) = Module::of(&p, &Options::default());
    assert!(s.constants.is_empty() && holds(&m, 0.6) && holds(&m, 0.5));
    // Only the product's: the sum of products keeps its own.
    static ONE: [crate::Number; 2] = [crate::Number { bits: 0x3F00_0000, only: "" }, crate::Number { bits: 0x3F19_999A, only: "v_mul_f32" }];
    let (s, m) = Module::of(&p, &Options { numbers: &ONE, ..Options::default() });
    assert_eq!(s.constants.iter().map(|c| (c.slot, c.binding, c.bytes)).collect::<Vec<_>>(), [(crate::NUMBERS, 0, 16)]);
    assert!(holds(&m, 0.6) && !holds(&m, 0.5));
    static BOTH: [crate::Number; 1] = [crate::Number { bits: 0x3F19_999A, only: "" }];
    let (_, m) = Module::of(&p, &Options { numbers: &BOTH, ..Options::default() });
    assert!(!holds(&m, 0.6) && holds(&m, 0.5));
}

#[test]
fn converted_slots_go_through_their_format() {
    let p = reads_and_writes(FLOAT2, FLOAT1, &between(2, &[vop2(3, 3, V + 1, 2)]));
    let o = Options { texels: 1, rw_texels: 1, ..Options::default() };
    let (s, m) = Module::of(&p, &o);
    assert_eq!(s.table.iter().map(|e| e.kind).collect::<Vec<_>>(), [EntryKind::Texels(Num::Float), EntryKind::RwTexels(Num::Float)]);
    assert_eq!((m.count(Op::ImageFetch), m.count(Op::ImageWrite), m.count(Op::Store)), (1, 1, 0));
    // Read as plain words as well (buffer_load_dword), its format can only be of whole words: nothing to convert.
    let mut code = mubuf(12, 2, 0, 0).to_vec();
    code.extend(&p.code);
    let (s, m) = Module::of(&reads_and_writes(FLOAT2, FLOAT1, &code), &Options { texels: 1, ..Options::default() });
    assert_eq!(s.table[0].kind, EntryKind::Buffer);
    assert_eq!(m.count(Op::ImageFetch), 0);
}

#[test]
fn components_a_format_lacks() {
    // buffer_load_format_xyzw v1..v4 of one whole number: x, 0, 0, 1; their sum
    let mut code = mubuf(3, 1, 0, 0).to_vec();
    code.extend([vop2(0x1C, 3, V + 3, 2), vop2(0x1C, 3, V + 3, 4)]);
    code.extend(mubuf(4, 3, 0, 4));
    code.push(END);
    let (_, m) = Module::of(&reads_and_writes(UINT1, UINT1, &code), &Options::default());
    assert_eq!(m.constant(m.stored()), Some(1));
    // Of a float the fourth is 1.0.
    let (_, m) = Module::of(&reads_and_writes(FLOAT1, UINT1, &code), &Options::default());
    assert_eq!(m.constant(m.stored()), Some(1f32.to_bits()));
}

#[test]
fn without_robustness_the_program_looks_first() {
    let p = reads_and_writes(FLOAT1, FLOAT1, &between(1, &[vop1(1, 3, V + 1)]));
    let (_, m) = Module::of(&p, &Options::default());
    assert_eq!((m.count(Op::ArrayLength), m.count(Op::BranchConditional)), (0, 0));
    let (_, m) = Module::of(&p, &Options { robust: false, ..Options::default() });
    assert!(m.count(Op::ArrayLength) >= 1);
    assert_eq!(m.count(Op::BranchConditional), 2);
}

#[test]
fn slots_through_more_user_data_and_tables() {
    // s_load_dwordx8 s8, s[0:1], 0x20 (the table of resources: slot 1); s_load_dwordx4 s4, s[2:3], 8 (more user data: the
    // sampler there); s_load_dwordx2 is no descriptor. image_sample_lz v1, v1, s8, s4; buffer_store_format_x to u0, whose
    // descriptor lies in more user data as well.
    let smrd = |op: u32, d: u32, base: u32, at: u32| 0xC000_0000 | op << 22 | d << 15 | base / 2 << 9 | 1 << 8 | at;
    let mut code = vec![smrd(3, 8, 0, 8), smrd(2, 4, 2, 0), smrd(2, 16, 2, 4), vop1(6, 1, V), vop1(6, 2, V)];
    code.extend([0xF000_0000 | 39 << 18 | 1 << 8, 4 / 4 << 21 | 8 / 4 << 16 | 3 << 8 | 1]);
    code.extend(mubuf(4, 3, 0, 16));
    code.push(END);
    let mut p = program(Stage::Compute, &code);
    p.registers[register::RSRC2] = 4 << 1;
    p.usage = vec![slot(usage::RESOURCE_TABLE, 0, 0), slot(usage::EXTENDED, 0, 2), slot(usage::SAMPLER, 5, 16), slot(usage::RW_RESOURCE, 7, 20)];
    p.resources = vec![resource(ResourceKind::Texture(Dim::D2), 1, 0, 3), resource(ResourceKind::RwTyped, 7, 0, FLOAT1)];
    let (s, _) = Module::of(&p, &Options::default());
    let found: Vec<_> = s.table.iter().map(|e| (e.kind, e.slot)).collect();
    assert_eq!(found, [(EntryKind::Texture(Dim::D2, Num::Float), 1), (EntryKind::Sampler, 5), (EntryKind::RwBuffer, 7)]);
}

#[test]
fn a_swizzle_moves_the_address_register() {
    // v_mov_b32 v5, 7; v_mov_b32 v0, 9; ds_swizzle_b32 v6, v5, v0, v0 (the quad's first pixel); exp mrt0 v6, v6, v6, v6
    let p = program(Stage::Pixel, &[vop1(1, 5, 135), vop1(1, 0, 137), 0xD8D4_8000, 0x0600_0005, 0xF800_180F, 0x0606_0606, END]);
    let (s, m) = Module::of(&p, &Options::default());
    let l = m.all(Op::GroupNonUniformQuadBroadcast);
    assert_eq!(l.len(), 1);
    assert_eq!(m.constant(m.uncast(l[0][3])), Some(7));
    assert!(s.quads);
}

#[test]
fn colours_are_cut_not_rounded() {
    // v_cvt_pkrtz_f16_f32 v1, 1.0, v0...: with a constant the result is known. 0x3FFFFFFF (1.9999999) cuts to 0x3FFF, 1.9990234
    let pack = |x: u32| {
        let code = [vop1(1, 1, 255), x, vop2(0x2F, 1, 128, 1), 0xF800_1C0F, 0x0000_0101, END];
        let mut p = program(Stage::Pixel, &code);
        p.registers[register::COL_FORMAT] = 4;
        let (_, m) = Module::of(&p, &Options::default());
        let v = m.all(Op::Store)[0][1];
        let v = m.all(Op::ConstantComposite).iter().chain(&m.all(Op::CompositeConstruct)).find(|w| w[1] == v).unwrap().to_vec();
        f32::from_bits(m.constant(v[3]).unwrap())
    };
    assert_eq!(pack(0x3FFF_FFFF), 1.999_023_4);
    // Too large for a half, but finite: the largest half. Infinity stays.
    assert_eq!(pack(70000f32.to_bits()), 65504.0);
    assert_eq!(pack(f32::INFINITY.to_bits()), f32::INFINITY);
    assert_eq!(pack((-70000f32).to_bits()), -65504.0);
}

#[test]
fn a_front_face_is_one_or_nothing() {
    // SPI_PS_INPUT_ADDR: weights and the front face (v2). exp mrt0 v2, v2, v2, v2
    let given = |control: u32| {
        let mut p = program(Stage::Pixel, &[0xF800_180F, 0x0202_0202, END]);
        p.registers[register::INPUT_ADDR] = 0x1002;
        p.registers[register::BARYC_CONTROL] = control;
        let (_, m) = Module::of(&p, &Options::default());
        let w = m.all(Op::Select)[0].to_vec();
        (m.constant(w[3]), m.constant(w[4]))
    };
    assert_eq!(given(1 << 24), (Some(1), Some(0)));
    assert_eq!(given(0), (Some(1f32.to_bits()), Some((-1f32).to_bits())));
}

#[test]
fn values_packed_into_one_keep_their_own_way_of_interpolation() {
    // v_interp_p1/p2 v4, attr0.x with perspective (v0, v1), v5, attr0.z without (v2, v3); exp mrt0 v4, v5, v4, v5
    let interp = |op: u32, d: u32, v: u32, channel: u32| 0xC800_0000 | d << 18 | op << 16 | channel << 8 | v;
    let code = [interp(0, 4, 0, 0), interp(1, 4, 1, 0), interp(0, 5, 2, 2), interp(1, 5, 3, 2), 0xF800_180F, 0x0504_0504, END];
    let mut p = program(Stage::Pixel, &code);
    p.registers[register::INPUT_ADDR] = 0x22;
    p.pixel_inputs = vec![Parameter { semantic: 5, index: 0, flat: false, default: 1 }];
    let (s, m) = Module::of(&p, &Options::default());
    assert_eq!(s.locations, 1 << 5);
    let decorated = |d: u32| m.all(Op::Decorate).iter().filter(|w| w[1] == d).map(|w| w[2..].to_vec()).collect::<Vec<_>>();
    assert_eq!(decorated(31), [[0], [2]]); // components
    assert_eq!(decorated(13).len(), 1); // without perspective
    // Nothing feeds it: the file's (0, 0, 0, 1).
    let (s, m) = Module::of(&p, &Options { unfed: 1 << 5, ..Options::default() });
    assert_eq!((s.locations, m.count(Op::Variable)), (0, 1));
}

#[test]
fn the_first_vertex_is_taken_off_where_vulkan_adds_it() {
    // v_cvt_f32_u32 v1, v0; exp pos0 v1, v1, v1, v1
    let code = [vop1(6, 1, V), 0xF800_08CF, 0x0101_0101, END];
    let mut p = program(Stage::Vertex, &code);
    p.bases = [0xE, 0xF];
    let (s, m) = Module::of(&p, &Options::default());
    assert_eq!((s.reads_base, m.count(Op::ISub)), (false, 0));
    // With inputs from vertex buffers the draw begins somewhere in them.
    p.vertex_inputs = vec![crate::program::VertexInput { semantic: 0, vgpr: 4, components: 4 }];
    let (s, m) = Module::of(&p, &Options::default());
    assert_eq!((s.reads_base, m.count(Op::ISub)), (false, 1));
    assert_eq!(s.vertex_inputs, [(0, Num::Float, 4)]);
    // v_add_i32 v0, s14, v0: the program adds it itself.
    let code = [vop2(0x25, 0, 14, 0), vop1(6, 1, V), 0xF800_08CF, 0x0101_0101, END];
    let mut p = program(Stage::Vertex, &code);
    p.bases = [0xE, 0xF];
    let (s, m) = Module::of(&p, &Options::default());
    assert_eq!((s.reads_base, m.count(Op::ISub), m.count(Op::IAdd)), (true, 1, 1));
}

#[test]
fn group_memory_waits_where_lanes_read_what_others_wrote() {
    // ds_write_b32 [v0 * 4] = v0; ds_read_b32 v3 = [v1], v1 = 252 - v0 * 4: another lane's word.
    let ds = |op: u32, d: u32, data: u32, at: u32| [0xD800_0000 | op << 18, d << 24 | data << 8 | at];
    let mut code = vec![vop2(0x1A, 2, 130, 0), vop2(0x26, 1, 255, 2), 252];
    code.extend(ds(13, 0, 0, 2));
    code.extend(ds(54, 3, 0, 1));
    code.extend(mubuf(4, 3, 0, 4));
    code.push(END);
    let mut p = reads_and_writes(UINT1, UINT1, &code);
    p.registers[register::RSRC2] |= 2 << 15;
    let (s, m) = Module::of(&p, &Options::default());
    assert_eq!(m.count(Op::ControlBarrier), 1);
    assert_eq!((s.lanes, s.group_memory), (0, 1024));
    let place = |op: Op| m.0.iter().position(|i| i.0 == op).unwrap();
    assert!(place(Op::Store) < place(Op::ControlBarrier));
}

#[test]
fn a_parked_register_stays_a_register() {
    // v_mbcnt_lo v2, -1, 0 ... v_lshlrev_b32 v2, 2, v2; ds_write_b32 [v2 + 256] = v1; v_mov_b32 v1, 0; ds_read_b32 v3 = [v2 + 256]
    let ds = |op: u32, d: u32, data: u32, at: u32| [0xD800_0000 | op << 18 | 256, d << 24 | data << 8 | at];
    let mut code = vec![vop2(0x24, 2, 193, 0)];
    code[0] = vop3(0x124, 2, [193, 128, 0], 0, 0, false)[0];
    code.push(vop3(0x124, 2, [193, 128, 0], 0, 0, false)[1]);
    code.extend(vop3(0x123, 2, [193, V + 2, 0], 0, 0, false));
    code.push(vop2(0x1A, 2, 130, 2));
    code.extend(ds(13, 0, 1, 2));
    code.push(vop1(1, 1, 128));
    code.extend(ds(54, 3, 0, 2));
    let mut p = reads_and_writes(UINT1, UINT1, &between(1, &code));
    p.registers[register::RSRC2] |= 2 << 15;
    let (s, m) = Module::of(&p, &Options::default());
    assert_eq!((s.group_memory, m.count(Op::ControlBarrier)), (0, 0));
    assert_eq!(m.made(m.stored()).0, Op::Load);
}

#[test]
fn what_is_unknown_is_an_error() {
    // v_div_fixup_f32
    let p = reads_and_writes(FLOAT1, FLOAT1, &between(1, &vop3(0x15F, 3, [V + 1, V + 1, V + 1], 0, 0, false)));
    let e = translate(&p, &Options::default()).unwrap_err();
    assert!(e.contains("v_div_fixup"), "{e}");
    // A mask read as a number: v_cmp_gt_f32 vcc, 0, v1; v_mov_b32 v3, vcc_lo
    let code = [0x7C00_0000 | 4 << 17 | 1 << 9 | 128, vop1(1, 3, 106)];
    let e = translate(&reads_and_writes(FLOAT1, FLOAT1, &between(1, &code)), &Options::default()).unwrap_err();
    assert!(e.contains("as a number"), "{e}");
}

#[test]
fn structures_are_addressed_by_their_size() {
    // buffer_load_dword v1, v0 of a structure of 48 bytes at offset 8: word v0 * 12 + 2
    let mut code = mubuf(12, 1, 0, 0);
    code[0] |= 8;
    let mut code = code.to_vec();
    code.push(vop1(1, 3, V + 1));
    code.extend(mubuf(4, 3, 0, 4));
    code.push(END);
    let mut p = reads_and_writes(FLOAT1, FLOAT1, &code);
    p.resources[0] = resource(ResourceKind::Structured, 0, 48, STRUCTURE);
    let (s, m) = Module::of(&p, &Options::default());
    assert_eq!(s.table[0].stride, 48);
    let factors: Vec<_> = m.all(Op::IMul).iter().filter_map(|w| m.constant(w[3])).collect();
    assert_eq!(factors, [48]);
}
