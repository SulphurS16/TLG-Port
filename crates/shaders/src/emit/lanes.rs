//! Where lanes look at each other.
//!
//! The console runs the 64 lanes of a wave in step: an instruction is done by all of them before the next one begins. Here each
//! lane runs by itself, in groups of whatever size the device likes, so where that order counts it has to be made:
//! * **Group memory.** Programs write it in one instruction and read other lanes' words in a later one without waiting.
//!   `T::sync` puts a barrier between accesses that clash (what one lane reads another may have written). A barrier only works
//!   where all lanes of the group come by, so constructs with such accesses inside are gone through together (`Way`): a skip of
//!   what has nothing to do is not taken, or the group votes.
//! * **Parked registers.** A lane out of registers writes one to group memory at its own number and fetches it later. Nobody else
//!   looks at it, so it simply stays a register.
//! * **Quads.** Texture coordinates of four neighbouring pixels give the level of detail, so all four have to go where one of
//!   them samples: they vote too.
//! * **Counters** of append buffers: a wave takes as many places at once as it has lanes at work, here each takes one.

use super::cfg::{Layout, Node, Source, instructions};
use super::facts::{Facts, Spread};
use super::regs::{group_access, group_words};
use super::{Place, R, Register, T, must, unknown};
use crate::program::{Stage, register};
use gcn::{Enc, Inst, OP_EXEC_LO, OP_VCC_LO};
use rspirv::spirv::{BuiltIn, Capability, GlslStd450Op as GL, MemorySemantics, Op, Scope, StorageClass, Word};

/// What lanes do with group memory: read it, write it, or both at once (atomics).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Access(u8);
impl Access {
    const READ: Access = Access(1);
    const WRITE: Access = Access(2);
    const ATOMIC: Access = Access(4);

    fn of(op: u16) -> Access {
        match group_access(op) {
            (true, true) => Access::ATOMIC,
            (true, false) => Access::READ,
            (false, true) => Access::WRITE,
            _ => Access::default(),
        }
    }
    pub fn or(self, o: Access) -> Access {
        Access(self.0 | o.0)
    }
    /// Whether the order of two accesses by different lanes matters. (Lanes that write in one step never write the same place,
    /// or the same value; atomics need no order among themselves.)
    fn clashes(self, o: Access) -> bool {
        let one = |a: Access, b: Access| a.0 & Access::READ.0 != 0 && b.0 & !Access::READ.0 != 0 || a.0 & Access::WRITE.0 != 0 && b.0 & Access::ATOMIC.0 != 0;
        one(self, o) || one(o, self)
    }
}

/// How a construct of the program is gone through.
#[derive(Clone, Copy, Debug, Default)]
pub struct Way {
    /// A skip of what has nothing to do isn't taken: every lane runs it, those at rest without effect.
    pub flat: bool,
    /// The group's lanes, or the quad's, all go where one of them has to.
    pub vote: bool,
    /// A loop lanes at rest must not enter: only lanes at work find its way out.
    pub guard: bool,
    /// The group's lanes part here; what they do with group memory until they meet again.
    pub apart: Option<Access>,
    /// A loop the group goes through together: what it does with its memory each time round.
    pub round: Access,
}

pub struct Ways {
    pub of: Vec<Way>,
    /// Whether the group shares memory, and whether it votes.
    shares: bool,
    votes: bool,
}

/// A program's lanes as the translation goes along.
pub struct Lanes {
    /// The group's memory in words, and the places for its votes.
    memory: Option<(Word, u32)>,
    votes: Option<Word>,
    shares: bool,
    will_vote: bool,
    /// The lanes have parted: no barrier works here.
    pub apart: bool,
    pub bytes: u32,
}
impl Lanes {
    pub fn new(w: &Ways) -> Lanes {
        Lanes { memory: None, votes: None, shares: w.shares, will_vote: w.votes, apart: false, bytes: 0 }
    }
}

/// Whether an instruction takes differences between the pixels of a quad.
fn differs(i: &Inst) -> bool {
    match i.enc {
        Enc::Mimg => matches!(i.op, 96) || (32..64).contains(&i.op) && matches!(i.op & 7, 0 | 1 | 5 | 6),
        Enc::Ds => i.op == 53,
        _ => false,
    }
}

struct Planner<'a> {
    src: Source<'a>,
    facts: &'a Facts,
    of: Vec<Way>,
    votes: bool,
}

/// Decides how each construct is gone through.
pub fn ways(stage: Stage, src: Source, layout: &Layout, facts: &Facts) -> R<Ways> {
    let mut p = Planner { src, facts, of: vec![Way::default(); layout.constructs], votes: false };
    let mut shares = false;
    match stage {
        Stage::Vertex => p.guard(&layout.nodes),
        Stage::Pixel => {
            p.guard(&layout.nodes);
            let here = p.any(&layout.nodes, differs);
            p.quads(&layout.nodes, here, here);
        }
        Stage::Compute => {
            p.guard(&layout.nodes);
            let all = p.accesses(&layout.nodes);
            let waits = p.any(&layout.nodes, |i| i.enc == Enc::Sopp && i.op == 10 || facts.asks_all(i.pc));
            shares = all != Access::default() || waits;
            if shares {
                // Lanes may only stay away from what comes if the group doesn't wait for them there.
                let together = waits || all.clashes(all);
                p.group(&layout.nodes, together)?;
            }
            p.votes |= p.any(&layout.nodes, |i| facts.asks_all(i.pc));
        }
    }
    Ok(Ways { of: p.of, shares, votes: p.votes })
}

impl Planner<'_> {
    fn any(&self, nodes: &[Node], f: impl Fn(&Inst) -> bool) -> bool {
        let mut any = false;
        instructions(self.src, nodes, &mut |i| any |= f(i));
        any
    }
    /// What the lanes do with group memory in a sequence. (Parked registers aside.)
    fn accesses(&self, nodes: &[Node]) -> Access {
        let mut a = Access::default();
        instructions(self.src, nodes, &mut |i| {
            if i.enc == Enc::Ds && !i.ds_gds() && !self.facts.parked(i.pc) {
                a = a.or(Access::of(i.op));
            }
        });
        a
    }

    fn guard(&mut self, nodes: &[Node]) {
        for n in nodes {
            match n {
                Node::If { then_, else_, .. } => {
                    self.guard(then_);
                    self.guard(else_);
                }
                Node::Loop { id, body, .. } => {
                    self.of[*id].guard = true;
                    self.guard(body);
                }
                _ => {}
            }
        }
    }

    /// Pixels: `all`, `here`: whether anything takes differences in the program, in the innermost loop around.
    fn quads(&mut self, nodes: &[Node], all: bool, here: bool) {
        for n in nodes {
            match n {
                Node::If { id, pc, then_, else_, .. } => {
                    // (A way out leaves the others of the quad to go on alone.)
                    let (leaves, ends) = (jumps(then_, true) || jumps(else_, true), returns(then_) || returns(else_));
                    let needs = self.any(then_, differs) || self.any(else_, differs) || leaves && here || ends && all;
                    self.of[*id].vote = needs && self.facts.branch(*pc) == Spread::Lane;
                    self.quads(then_, all, here);
                    self.quads(else_, all, here);
                }
                Node::Loop { id, body, .. } => {
                    let inside = self.any(body, differs);
                    self.of[*id].vote = inside;
                    self.quads(body, all, inside);
                }
                _ => {}
            }
        }
    }

    /// Whether the group has to go through a sequence together.
    fn together(&self, nodes: &[Node]) -> bool {
        let a = self.accesses(nodes);
        a.clashes(a) || self.any(nodes, |i| i.enc == Enc::Sopp && i.op == 10 || self.facts.asks_all(i.pc))
    }

    /// Compute programs, where the whole group comes by. `waits`: the group waits for all its lanes somewhere.
    fn group(&mut self, nodes: &[Node], waits: bool) -> R<()> {
        for n in nodes {
            match n {
                Node::If { id, op, pc, then_, else_, .. } => {
                    let same = self.facts.branch(*pc) == Spread::None;
                    let ends = waits && (returns(then_) || returns(else_));
                    if same {
                        self.group(then_, waits)?;
                        self.group(else_, waits)?;
                    } else if self.together(then_) || self.together(else_) || ends {
                        // A skip of one piece without ways out can be gone through by all, anything else is put to the vote.
                        let only = if then_.is_empty() { else_ } else { then_ };
                        let skip = matches!(op, 8 | 9) && (then_.is_empty() || else_.is_empty()) && plain(only);
                        self.of[*id].flat = skip;
                        self.of[*id].vote = !skip;
                        self.votes |= !skip;
                        self.group(then_, waits)?;
                        self.group(else_, waits)?;
                    } else {
                        self.of[*id].apart = Some(self.accesses(then_).or(self.accesses(else_)));
                    }
                }
                Node::Loop { id, body, .. } => {
                    if self.together(body) || waits && returns(body) {
                        // (Its way out is the group's, so lanes at rest find it too, and the others wait for them inside.)
                        self.of[*id].guard = false;
                        self.of[*id].round = self.accesses(body);
                        self.loops(body, waits)?;
                    } else {
                        self.of[*id].apart = Some(self.accesses(body));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The body of a loop the group goes through together: the branches that leave it are the group's too.
    fn loops(&mut self, body: &[Node], waits: bool) -> R<()> {
        self.group(body, waits)?;
        for n in body {
            let Node::If { id, pc, then_, else_, .. } = n else { continue };
            if (jumps(then_, true) || jumps(else_, true)) && self.facts.branch(*pc) != Spread::None {
                let w = &mut self.of[*id];
                if w.flat {
                    return Err(format!("{:#x}: a way out of a loop inside a skip the whole group goes through", pc));
                }
                w.vote = true;
                w.apart = None;
                self.votes = true;
                self.loops(then_, waits)?;
                self.loops(else_, waits)?;
            }
        }
        Ok(())
    }
}

/// Whether a sequence has jumps out of the loop around it; `own`: it stands directly in that loop.
fn jumps(nodes: &[Node], own: bool) -> bool {
    nodes.iter().any(|n| match n {
        Node::Break | Node::Continue => own,
        Node::If { then_, else_, .. } => jumps(then_, own) || jumps(else_, own),
        _ => false,
    })
}
fn returns(nodes: &[Node]) -> bool {
    nodes.iter().any(|n| match n {
        Node::Return => true,
        Node::If { then_, else_, .. } => returns(then_) || returns(else_),
        Node::Loop { body, .. } => returns(body),
        _ => false,
    })
}
/// Whether a sequence holds no loops and no ways out.
fn plain(nodes: &[Node]) -> bool {
    nodes.iter().all(|n| match n {
        Node::Block(_) => true,
        Node::If { then_, else_, .. } => plain(then_) && plain(else_),
        _ => false,
    })
}

/// Declares what the group shares, and readies its votes.
pub fn begin(tr: &mut T) {
    let words = (tr.p.register(register::RSRC2) >> 15 & 0x1FF) * 128;
    if !tr.compute() || !tr.lanes.shares {
        return;
    }
    if words > 0 {
        let n = tr.u(words);
        let array = tr.b.type_array(tr.t.u, n);
        tr.lanes.memory = Some((tr.global(array, StorageClass::Workgroup, None), words));
        tr.lanes.bytes = words * 4;
    }
    if tr.lanes.will_vote {
        let three = tr.u(3);
        let array = tr.b.type_array(tr.t.u, three);
        let votes = tr.global(array, StorageClass::Workgroup, None);
        tr.lanes.votes = Some(votes);
        tr.lanes.bytes += 12;
        let zero = tr.u(0);
        for k in 0..3 {
            let k = tr.u(k);
            let at = tr.at(tr.t.u, StorageClass::Workgroup, votes, &[k]);
            store_shared(tr, at, zero);
        }
        wait(tr, MemorySemantics::WORKGROUP_MEMORY);
        tr.r.put(Register::Turn, zero);
    }
}

fn store_shared(tr: &mut T, at: Word, v: Word) {
    let (scope, none) = (tr.u(Scope::Workgroup as u32), tr.u(0));
    must(tr.b.atomic_store(at, scope, none, v));
}

/// Waits for the whole group, and for what its lanes wrote to these kinds of memory.
fn wait(tr: &mut T, memory: MemorySemantics) {
    let group = tr.u(Scope::Workgroup as u32);
    let order = tr.u((MemorySemantics::ACQUIRE_RELEASE | memory).bits());
    must(tr.b.control_barrier(group, group, order));
    tr.r.open = Access::default();
}

/// `s_barrier`. (What the lanes wrote to buffers and images before it is seen behind it as well.)
pub fn barrier(tr: &mut T) {
    if tr.compute() {
        wait(tr, MemorySemantics::WORKGROUP_MEMORY | MemorySemantics::UNIFORM_MEMORY | MemorySemantics::IMAGE_MEMORY);
    }
}

impl T<'_> {
    /// Before an access to group memory: waits if it clashes with what the lanes did since they last waited.
    pub fn sync(&mut self, a: Access) {
        if self.lanes.apart {
            return;
        }
        if self.r.open.clashes(a) {
            wait(self, MemorySemantics::WORKGROUP_MEMORY);
        }
        self.r.open = self.r.open.or(a);
    }
    /// Into a construct; what `leave` wants back.
    pub fn enter(&mut self, way: Way) -> bool {
        let was = self.lanes.apart;
        if let Some(a) = way.apart.filter(|_| !was) {
            self.sync(a);
            self.lanes.apart = true;
        }
        self.r.open = self.r.open.or(way.round);
        was
    }
    pub fn leave(&mut self, was: bool) {
        self.lanes.apart = was;
    }

    /// Whether a branch is taken (`s_cbranch_` scc0, scc1, vccz, vccnz, execz, execnz).
    pub fn condition(&mut self, op: u16, vote: bool) -> Word {
        let bit = match op {
            4 | 5 => self.scc(),
            6 | 7 => self.mask(OP_VCC_LO as u32),
            _ => self.active(),
        };
        let any = if vote { self.any(bit) } else { bit };
        if op & 1 == 0 { self.not(any) } else { any }
    }
    /// On one way of a branch the lane decided by itself it knows what it decided by.
    pub fn assume(&mut self, op: u16, taken: bool) {
        let v = self.bool(taken == (op & 1 != 0));
        match op {
            4 | 5 => self.set_scc(v),
            6 | 7 => self.set_mask(OP_VCC_LO as u32, v),
            _ => self.set_mask(OP_EXEC_LO as u32, v),
        }
    }

    /// Whether `bit` holds in any lane of the group, or of the quad.
    pub fn any(&mut self, bit: Word) -> Word {
        // (What is known here is known to all that come by.)
        if self.known(bit).is_some() {
            return bit;
        }
        match self.p.stage {
            Stage::Vertex => bit,
            Stage::Pixel => self.any_of_quad(bit),
            Stage::Compute => self.any_of_group(bit),
        }
    }

    /// By differences between neighbours: beside, then above or below.
    fn any_of_quad(&mut self, bit: Word) -> Word {
        self.need(Capability::DerivativeControl);
        let (one, zero) = (self.f(1.0), self.f(0.0));
        let mut any = bit;
        for difference in [Op::DPdxFine, Op::DPdyFine] {
            let x = self.make(self.t.f, Op::Select, &[any, one, zero]);
            let d = self.make(self.t.f, difference, &[x]);
            let other = self.is(Op::FUnordNotEqual, d, zero);
            any = self.either(any, other);
        }
        any
    }

    /// Three places take turns: vote k adds to place k % 3, reads it after the barrier and clears place (k + 2) % 3, whose last
    /// readers (of vote k - 1) came before this barrier and whose next writers (of vote k + 2) come after the next one.
    fn any_of_group(&mut self, bit: Word) -> Word {
        let votes = self.lanes.votes.expect("the plan knew of every vote");
        let u = self.t.u;
        let (zero, one, two) = (self.u(0), self.u(1), self.u(2));
        let turn = self.read(Register::Turn);
        let (first, last) = (self.is(Op::IEqual, turn, zero), self.is(Op::IEqual, turn, two));
        let (up, down) = (self.add_k(turn, 1), self.add_k(turn, u32::MAX));
        let (next, old) = (self.pick(last, zero, up), self.pick(first, two, down));
        let (scope, none) = (self.u(Scope::Workgroup as u32), self.u(0));
        let at = self.at(u, StorageClass::Workgroup, votes, &[turn]);
        let v = self.make(u, Op::Select, &[bit, one, zero]);
        must(self.b.atomic_or(u, None, at, scope, none, v));
        wait(self, MemorySemantics::WORKGROUP_MEMORY);
        let sum = must(self.b.atomic_load(u, None, at, scope, none));
        self.typed(sum, u);
        let at = self.at(u, StorageClass::Workgroup, votes, &[old]);
        store_shared(self, at, zero);
        self.r.put(Register::Turn, next);
        self.is(Op::INotEqual, sum, zero)
    }
}

// ---------------------------------------------------------------------------
// Group memory, quads, counters

/// An atomic operation by its number (0 add, 1 subtract, 5 to 11 least, greatest, and, or, exclusive or).
pub fn atomic(tr: &mut T, op: u16, at: Word, scope: Scope, v: Word) -> Option<Word> {
    let (u, none, scope) = (tr.t.u, tr.u(0), tr.u(scope as u32));
    let b = &mut tr.b;
    let old = must(match op {
        0 => b.atomic_i_add(u, None, at, scope, none, v),
        1 => b.atomic_i_sub(u, None, at, scope, none, v),
        5 => b.atomic_s_min(u, None, at, scope, none, v),
        6 => b.atomic_s_max(u, None, at, scope, none, v),
        7 => b.atomic_u_min(u, None, at, scope, none, v),
        8 => b.atomic_u_max(u, None, at, scope, none, v),
        9 => b.atomic_and(u, None, at, scope, none, v),
        10 => b.atomic_or(u, None, at, scope, none, v),
        11 => b.atomic_xor(u, None, at, scope, none, v),
        _ => return None,
    });
    Some(tr.typed(old, u))
}

pub fn shared(tr: &mut T, i: &Inst) -> R<()> {
    if i.ds_gds() {
        return counter(tr, i);
    }
    if i.op == 53 {
        return swizzle(tr, i);
    }
    let offset = i.ds_offset0() | i.ds_offset1() << 8;
    if tr.facts.parked(i.pc) {
        let place = Register::Kept(Place::Parked(offset));
        match i.op {
            13 => {
                let (v, old) = (tr.v(i.ds_data0() as u32), tr.r.get(place));
                let act = tr.active();
                let v = if old == 0 { v } else { tr.pick(act, v, old) };
                tr.r.put(place, v);
            }
            54 => {
                let v = tr.read(place);
                tr.set_v(i.vdst() as u32, v);
            }
            _ => return Err(unknown(i)),
        }
        return Ok(());
    }
    let Some((memory, words)) = tr.lanes.memory else { return Err(format!("{:#x}: {} without group memory", i.pc, i.name())) };
    tr.sync(Access::of(i.op));
    let base = tr.v_u(i.ds_addr() as u32);
    let place = |tr: &mut T, byte: u32| -> Word {
        let a = tr.add_k(base, byte);
        let w = tr.shr_k(a, 2);
        // (No address leaves the memory; where that doesn't show, hold it there.)
        let last = tr.u(words - 1);
        let w = tr.glsl(tr.t.u, GL::UMin, &[w, last]);
        tr.at(tr.t.u, StorageClass::Workgroup, memory, &[w])
    };
    // Each address with its words: one, or two with an offset of their own in units of their size (the `st64` forms: of 64).
    let (n, addresses) = group_words(i.op);
    let offsets = if addresses == 1 {
        vec![offset]
    } else {
        let unit = n * 4 * if matches!(i.op, 15 | 56 | 79 | 120) { 64 } else { 1 };
        vec![i.ds_offset0() * unit, i.ds_offset1() * unit]
    };
    let (read, write) = group_access(i.op);
    if read && !write {
        let mut d = i.vdst() as u32;
        for o in offsets {
            for k in 0..n {
                let at = place(tr, o + k * 4);
                let v = tr.push(Op::Load, Some(tr.t.u), vec![rspirv::dr::Operand::IdRef(at)]);
                tr.set_v(d, v);
                d += 1;
            }
        }
        return Ok(());
    }
    let act = tr.active();
    if write && !read {
        let mut values = Vec::new();
        for (o, data) in offsets.into_iter().zip([i.ds_data0(), i.ds_data1()]) {
            for k in 0..n {
                values.push((o + k * 4, tr.v_u(data as u32 + k)));
            }
        }
        tr.where_(act, None, |tr| {
            for (o, v) in values {
                let at = place(tr, o);
                must(tr.b.store(at, v, None, []));
            }
            0
        });
        return Ok(());
    }
    let (returns, op) = (i.op >= 32, i.op & 31);
    if !matches!(op, 0 | 1 | 5..=11) {
        return Err(unknown(i));
    }
    let v = tr.v_u(i.ds_data0() as u32);
    let old = returns.then(|| tr.v(i.vdst() as u32));
    let got = tr.where_(act, old, |tr| {
        let at = place(tr, offset);
        atomic(tr, op, at, Scope::Workgroup, v).expect("checked above")
    });
    if returns {
        tr.set_v_anyway(i.vdst() as u32, got);
    }
    Ok(())
}

/// `ds_swizzle_b32`: a value from another pixel of the quad. It is the one in the address field's register; the data field is
/// unused (the compiler leaves it v0).
fn swizzle(tr: &mut T, i: &Inst) -> R<()> {
    let how = i.ds_offset0() | i.ds_offset1() << 8;
    if how & 0xFF00 != 0x8000 || !tr.pixel() {
        return Err(format!("{:#x}: lanes exchange values by {how:#x}", i.pc));
    }
    let from: [u32; 4] = std::array::from_fn(|lane| how >> (2 * lane) & 3);
    tr.need(Capability::GroupNonUniform);
    tr.need(Capability::GroupNonUniformQuad);
    let v = tr.v_u(i.ds_addr() as u32);
    let (u, scope) = (tr.t.u, tr.u(Scope::Subgroup as u32));
    let value = |tr: &mut T, lane: u32| {
        let k = tr.u(lane);
        tr.make(u, Op::GroupNonUniformQuadBroadcast, &[scope, v, k])
    };
    let mut r = value(tr, from[3]);
    if from.iter().any(|&f| f != from[3]) {
        let id = tr.built_in(BuiltIn::SubgroupLocalInvocationId);
        let lane = tr.and_k(id, 3);
        for k in (0..3).rev() {
            let (kk, x) = (tr.u(k as u32), value(tr, from[k]));
            let here = tr.is(Op::IEqual, lane, kk);
            r = tr.pick(here, x, r);
        }
    }
    tr.set_v(i.vdst() as u32, r);
    Ok(())
}

/// The counter of an append buffer: the hardware finds it by the buffer's slot, which the instruction's offset gives.
fn counter(tr: &mut T, i: &Inst) -> R<()> {
    let (Some(&k), 61 | 62) = (tr.map.counters.get(&i.pc), i.op) else { return Err(unknown(i)) };
    let (act, old) = (tr.active(), tr.v(i.vdst() as u32));
    let got = tr.where_(act, Some(old), |tr| {
        let (zero, one) = (tr.u(0), tr.u(1));
        let at = super::memory::word(tr, k, zero);
        atomic(tr, if i.op == 62 { 0 } else { 1 }, at, Scope::Device, one).expect("add and subtract are known")
    });
    tr.memory.writes = true;
    tr.set_v_anyway(i.vdst() as u32, got);
    Ok(())
}
