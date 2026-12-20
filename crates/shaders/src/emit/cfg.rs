//! Structured control flow.
//!
//! The console's compiler keeps the structure of the source (regions with one entry and one exit, natural loops), so programs map
//! onto SPIR-V's selections and loops directly. `plan` builds the graph of blocks, checks that it is reducible, finds the loops
//! (one exit block each) and lays the program out as a tree: blocks, `If` regions that merge at their immediate post-dominator
//! (worked out within each loop, inner loops taken as one), loops, break, continue, return. A block reached from a second region
//! (a shared end after an early way out) is placed again there, up to a limit.
//!
//! A pixel program's way out for discarded pixels (EXEC cleared, an export of nothing, the end) is no branch here: the pixel
//! becomes a helper and goes on (`Node::Kill`). Its neighbours still take differences with it, and where a whole quad is gone
//! the device stops by itself.

use super::facts::successors;
use super::{Join, Place, R, Register, T, must, regs, translate_inst};
use crate::program::Stage;
use gcn::{Enc, Inst, OP_EXEC_LO};
use rspirv::spirv;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::Range;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Term {
    /// Falls through (or jumps unconditionally) to a block.
    Goto(usize),
    /// A conditional branch (SOPP 4 to 9): to `taken` when the condition holds.
    Cond { op: u16, pc: u32, taken: usize, fall: usize },
    /// A conditional branch to the way out for discarded pixels: those for which the condition is `when`. The rest goes on.
    Kill { op: u16, when: bool, next: usize },
    End,
}

#[derive(Debug)]
pub enum Node {
    /// A block's instructions up to its branch.
    Block(usize),
    /// The branch `op` at `pc`, after the preceding block: `then_` runs when it is taken.
    If { id: usize, op: u16, pc: u32, then_: Vec<Node>, else_: Vec<Node> },
    /// `header`: the block it begins with.
    Loop { id: usize, header: usize, body: Vec<Node> },
    /// Pixels for which the condition of `op` is `when` are discarded.
    Kill { op: u16, when: bool },
    Break,
    Continue,
    Return,
}

struct Loop {
    header: usize,
    body: Vec<bool>,
    exit: Option<usize>,
    parent: Option<usize>,
}

/// What an edge leads to, seen from within a loop (or the top level): a block (an inner loop by its header), or a way out.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum V {
    B(usize),
    Cont,
    Brk,
    End,
    Exit,
}

struct Planner<'a> {
    term: &'a [Term],
    loops: Vec<Loop>,
    loop_of_header: Vec<Option<usize>>,
    innermost: Vec<Option<usize>>,
    /// How many blocks lead to each.
    entries: Vec<usize>,
    placed: Vec<bool>,
    ids: usize,
    size: Vec<usize>,
    /// Instructions placed a second time so far, and the most allowed.
    again: usize,
    again_max: usize,
}

/// The tree, and how many constructs it numbers.
pub struct Layout {
    pub nodes: Vec<Node>,
    pub constructs: usize,
}

fn succs(t: Term) -> Vec<usize> {
    match t {
        Term::Goto(n) | Term::Kill { next: n, .. } => vec![n],
        Term::Cond { taken, fall, .. } => vec![taken, fall],
        Term::End => vec![],
    }
}

/// The instructions of each basic block.
pub fn blocks(code: &[Inst]) -> Vec<Range<usize>> {
    let mut starts = BTreeSet::from([0]);
    let index: HashMap<u32, usize> = code.iter().enumerate().map(|(k, i)| (i.pc, k)).collect();
    for (k, i) in code.iter().enumerate() {
        let target = i.branch_target();
        starts.extend(target.and_then(|t| index.get(&t)));
        if (target.is_some() || i.is_endpgm()) && k + 1 < code.len() {
            starts.insert(k + 1);
        }
    }
    let starts: Vec<usize> = starts.into_iter().collect();
    starts.iter().enumerate().map(|(k, &a)| a..starts.get(k + 1).copied().unwrap_or(code.len())).collect()
}

/// Whether a block does nothing but end discarded pixels: an export of nothing with the mask of live ones, the end.
fn discards(code: &[Inst], r: &Range<usize>) -> bool {
    let mut exports = false;
    for k in r.clone() {
        let i = &code[k];
        match i.enc {
            Enc::Sopp if i.op == 1 => return exports,
            Enc::Sopp if matches!(i.op, 0 | 12) => {}
            Enc::Sop1 if i.op == 4 && i.sdst() == OP_EXEC_LO && i.ssrc0() == 128 => {}
            Enc::Exp if i.exp_en() == 0 && i.exp_vm() => exports = true,
            _ => return false,
        }
    }
    false
}

fn terms(code: &[Inst], ranges: &[Range<usize>], stage: Stage) -> R<Vec<Term>> {
    let next = successors(code, ranges);
    let out = |b: usize| stage == Stage::Pixel && discards(code, &ranges[b]);
    let nowhere = |i: &Inst| format!("{:#x}: a branch to no instruction", i.pc);
    ranges
        .iter()
        .enumerate()
        .map(|(b, r)| {
            let Some(i) = r.clone().map(|k| &code[k]).find(|i| i.is_endpgm() || i.branch_target().is_some()) else {
                return Ok(next[b].first().map_or(Term::End, |&n| Term::Goto(n)));
            };
            if i.is_endpgm() {
                return Ok(Term::End);
            }
            if i.op == 2 {
                return next[b].first().map(|&n| Term::Goto(n)).ok_or_else(|| nowhere(i));
            }
            let &[taken, fall] = &next[b][..] else { return Err(nowhere(i)) };
            let (op, pc) = (i.op, i.pc);
            Ok(if out(taken) {
                Term::Kill { op, when: true, next: fall }
            } else if out(fall) {
                Term::Kill { op, when: false, next: taken }
            } else {
                Term::Cond { op, pc, taken, fall }
            })
        })
        .collect()
}

/// Reverse postorder of the blocks reachable from the first.
fn order(term: &[Term]) -> Vec<usize> {
    let mut seen = vec![false; term.len()];
    let mut post = Vec::with_capacity(term.len());
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    seen[0] = true;
    while let Some(&(b, i)) = stack.last() {
        if let Some(&n) = succs(term[b]).get(i) {
            stack.last_mut().expect("it isn't empty").1 = i + 1;
            if !seen[n] {
                seen[n] = true;
                stack.push((n, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    post.reverse();
    post
}

/// Immediate dominators (Cooper, Harvey, Kennedy).
fn dominators(order: &[usize], preds: &[Vec<usize>]) -> Vec<Option<usize>> {
    let mut rank = vec![usize::MAX; preds.len()];
    for (i, &b) in order.iter().enumerate() {
        rank[b] = i;
    }
    let mut idom: Vec<Option<usize>> = vec![None; preds.len()];
    idom[order[0]] = Some(order[0]);
    let meet = |idom: &[Option<usize>], mut a: usize, mut b: usize| {
        while a != b {
            while rank[a] > rank[b] {
                a = idom[a].expect("ranked blocks have one");
            }
            while rank[b] > rank[a] {
                b = idom[b].expect("ranked blocks have one");
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let mut new: Option<usize> = None;
            for &p in preds[b].iter().filter(|&&p| idom[p].is_some()) {
                new = Some(new.map_or(p, |x| meet(&idom, p, x)));
            }
            if new.is_some() && idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

fn dominates(idom: &[Option<usize>], a: usize, mut b: usize) -> bool {
    loop {
        if a == b {
            return true;
        }
        match idom[b] {
            Some(p) if p != b => b = p,
            _ => return false,
        }
    }
}

pub fn plan(code: &[Inst], ranges: &[Range<usize>], stage: Stage) -> R<Layout> {
    let term = terms(code, ranges, stage)?;
    let n = term.len();
    let order = order(&term);
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &b in &order {
        for s in succs(term[b]) {
            preds[s].push(b);
        }
    }
    let idom = dominators(&order, &preds);
    // Edges back to a dominator make natural loops; any other edge backwards means control flow without structure.
    let mut rank = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        rank[b] = i;
    }
    let mut back: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &b in &order {
        for s in succs(term[b]).into_iter().filter(|&s| rank[s] <= rank[b]) {
            if !dominates(&idom, s, b) {
                return Err(format!("control flow without structure (block {b} to {s})"));
            }
            back[s].push(b);
        }
    }
    let mut loops: Vec<Loop> = Vec::new();
    let mut loop_of_header = vec![None; n];
    for &h in order.iter().filter(|&&h| !back[h].is_empty()) {
        let mut body = vec![false; n];
        body[h] = true;
        let mut work = back[h].clone();
        while let Some(x) = work.pop() {
            if !body[x] {
                body[x] = true;
                work.extend(&preds[x]);
            }
        }
        let exits: BTreeSet<usize> = (0..n).filter(|&b| body[b]).flat_map(|b| succs(term[b])).filter(|&s| !body[s]).collect();
        if exits.len() > 1 {
            return Err(format!("the loop at block {h} has {} ways out", exits.len()));
        }
        loop_of_header[h] = Some(loops.len());
        loops.push(Loop { header: h, body, exit: exits.first().copied(), parent: None });
    }
    // The smallest loop around each block, and around each loop.
    let size = |l: &Loop| l.body.iter().filter(|&&x| x).count();
    let around = |b: usize, but: Option<usize>| (0..loops.len()).filter(|&j| Some(j) != but && loops[j].body[b]).min_by_key(|&j| size(&loops[j]));
    let parents: Vec<_> = (0..loops.len()).map(|i| around(loops[i].header, Some(i))).collect();
    let innermost: Vec<_> = (0..n).map(|b| around(b, None)).collect();
    for (l, p) in loops.iter_mut().zip(parents) {
        l.parent = p;
    }
    let size: Vec<usize> = ranges.iter().map(|r| r.len()).collect();
    let again_max = 256 + size.iter().sum::<usize>() / 2;
    let entries = preds.iter().map(|p| p.len()).collect();
    let mut p = Planner { term: &term, loops, loop_of_header, innermost, entries, placed: vec![false; n], ids: 0, size, again: 0, again_max };
    let mut nodes = Vec::new();
    p.block(0, None, None, &mut nodes)?;
    Ok(Layout { nodes, constructs: p.ids })
}

impl Planner<'_> {
    fn id(&mut self) -> usize {
        self.ids += 1;
        self.ids - 1
    }

    /// Where an edge to block `t` goes from inside `ctx` (a loop, or the top level).
    fn map(&self, t: usize, ctx: Option<usize>) -> R<V> {
        if let Some(l) = ctx {
            if t == self.loops[l].header {
                return Ok(V::Cont);
            }
            if Some(t) == self.loops[l].exit {
                return Ok(V::Brk);
            }
        }
        if self.innermost[t] == ctx || self.loop_of_header[t].is_some_and(|l| self.loops[l].parent == ctx) {
            return Ok(V::B(t));
        }
        Err(format!("a way to block {t} leaves more than one loop, or enters one in its middle"))
    }

    /// Where `b` leads within `ctx`, inner loops taken as one.
    fn leads_to(&self, b: usize, ctx: Option<usize>) -> R<Vec<V>> {
        if let Some(l) = self.loop_of_header[b].filter(|&l| Some(l) != ctx) {
            return Ok(match self.loops[l].exit {
                Some(x) => vec![self.map(x, ctx)?],
                None => vec![V::End],
            });
        }
        match self.term[b] {
            Term::End => Ok(vec![V::End]),
            t => succs(t).into_iter().map(|s| self.map(s, ctx)).collect(),
        }
    }

    /// Where both ways of `b`'s branch meet again within `ctx`, None where they only meet at a way out.
    fn merge_of(&self, b: usize, ctx: Option<usize>) -> R<Option<usize>> {
        // What is reachable from b, without cycles (loops are taken as one), in postorder.
        let mut post: Vec<V> = Vec::new();
        let mut seen: HashSet<V> = HashSet::from([V::B(b)]);
        let mut next: HashMap<V, Vec<V>> = HashMap::new();
        let mut stack: Vec<(V, usize)> = vec![(V::B(b), 0)];
        while let Some(&(v, i)) = stack.last() {
            if !next.contains_key(&v) {
                let s = match v {
                    V::B(x) => self.leads_to(x, ctx)?,
                    V::Cont | V::Brk | V::End => vec![V::Exit],
                    V::Exit => vec![],
                };
                next.insert(v, s);
            }
            if let Some(&w) = next[&v].get(i) {
                stack.last_mut().expect("it isn't empty").1 += 1;
                if seen.insert(w) {
                    stack.push((w, 0));
                } else if stack.iter().any(|&(x, _)| x == w) {
                    return Err(format!("a cycle in the region of block {b}"));
                }
            } else {
                post.push(v);
                stack.pop();
            }
        }
        // Early ways out: chains of blocks only one way leads to, that end the program. A branch to one is no meeting point: its
        // other ways meet elsewhere, and the way out stays in its arm.
        let mut outs: HashSet<V> = HashSet::from([V::End]);
        for &v in &post {
            if let V::B(x) = v {
                if self.entries[x] == 1 && next[&v].iter().all(|s| outs.contains(s)) {
                    outs.insert(v);
                }
            }
        }
        // Post-dominators, children before parents.
        let mut up: HashMap<V, V> = HashMap::from([(V::Exit, V::Exit)]);
        let mut depth: HashMap<V, usize> = HashMap::from([(V::Exit, 0)]);
        for &v in post.iter().filter(|&&v| v != V::Exit) {
            let all = &next[&v];
            let some_go_on = all.iter().any(|x| !outs.contains(x));
            let mut ways = all.iter().copied().filter(|x| !some_go_on || !outs.contains(x));
            let mut at = ways.next().expect("every block leads somewhere");
            for mut c in ways {
                while at != c {
                    if depth[&at] >= depth[&c] {
                        at = up[&at];
                    } else {
                        c = up[&c];
                    }
                }
            }
            up.insert(v, at);
            depth.insert(v, depth[&at] + 1);
        }
        Ok(match up[&V::B(b)] {
            V::B(m) => Some(m),
            _ => None,
        })
    }

    /// Follows an edge to `t` within `ctx`; `stop` ends the sequence (the merge of the construct around it).
    fn edge(&mut self, t: usize, stop: Option<usize>, ctx: Option<usize>, out: &mut Vec<Node>) -> R<()> {
        if Some(t) == stop {
            return Ok(());
        }
        match self.map(t, ctx)? {
            V::Cont => out.push(Node::Continue),
            V::Brk => out.push(Node::Break),
            _ => self.block(t, stop, ctx, out)?,
        }
        Ok(())
    }

    fn block(&mut self, b: usize, stop: Option<usize>, ctx: Option<usize>, out: &mut Vec<Node>) -> R<()> {
        let Some(l) = self.loop_of_header[b].filter(|&l| Some(l) != ctx) else { return self.block_in(b, stop, ctx, out) };
        let id = self.id();
        let mut body = Vec::new();
        self.block_in(b, None, Some(l), &mut body)?;
        let exit = self.loops[l].exit;
        out.push(Node::Loop { id, header: b, body });
        match exit {
            Some(x) => self.edge(x, stop, ctx, out),
            None => Ok(()),
        }
    }

    fn block_in(&mut self, b: usize, stop: Option<usize>, ctx: Option<usize>, out: &mut Vec<Node>) -> R<()> {
        if self.placed[b] {
            self.again += self.size[b];
            if self.again > self.again_max {
                return Err(format!("block {b} belongs to several regions (more than {} instructions placed again)", self.again_max));
            }
        }
        self.placed[b] = true;
        out.push(Node::Block(b));
        match self.term[b] {
            Term::End => {
                out.push(Node::Return);
                Ok(())
            }
            Term::Goto(n) => self.edge(n, stop, ctx, out),
            Term::Kill { op, when, next } => {
                out.push(Node::Kill { op, when });
                self.edge(next, stop, ctx, out)
            }
            Term::Cond { op, pc, taken, fall } => {
                let id = self.id();
                let m = self.merge_of(b, ctx)?;
                let arm_stop = m.or(stop);
                let (mut then_, mut else_) = (Vec::new(), Vec::new());
                self.edge(taken, arm_stop, ctx, &mut then_)?;
                self.edge(fall, arm_stop, ctx, &mut else_)?;
                out.push(Node::If { id, op, pc, then_, else_ });
                match m {
                    Some(m) => self.edge(m, stop, ctx, out),
                    None => Ok(()),
                }
            }
        }
    }
}

/// The program being emitted, as the tree names its parts.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub code: &'a [Inst],
    pub ranges: &'a [Range<usize>],
}

/// Calls `f` with every instruction of a sequence that runs.
pub fn instructions<'a>(src: Source<'a>, nodes: &[Node], f: &mut dyn FnMut(&'a Inst)) {
    for n in nodes {
        match n {
            Node::Block(b) => running(src, *b).for_each(&mut *f),
            Node::If { then_, else_, .. } => {
                instructions(src, then_, f);
                instructions(src, else_, f);
            }
            Node::Loop { body, .. } => instructions(src, body, f),
            _ => {}
        }
    }
}

/// A block's instructions before the one that leaves it.
fn running<'a>(src: Source<'a>, b: usize) -> impl Iterator<Item = &'a Inst> {
    src.code[src.ranges[b].clone()].iter().take_while(|i| !i.is_endpgm() && i.branch_target().is_none())
}

/// The registers a loop writes.
fn written(tr: &T, src: Source, body: &[Node]) -> Vec<Register> {
    let (mut s, mut v, mut kept) = (0u128, [0u128; 2], BTreeSet::new());
    instructions(src, body, &mut |i| {
        if let Some((d, n)) = regs::written(i) {
            (d..(d + n).min(256)).for_each(|r| v[r as usize >> 7] |= 1 << (r & 127));
        }
        if let Some((d, n)) = regs::scalar_written(i) {
            (d..(d + n).min(128)).for_each(|r| s |= 1 << r);
        }
        if regs::writes_exec(i) {
            s |= 3 << OP_EXEC_LO;
        }
        if let Some((true, g, lane)) = i.const_lane_op() {
            kept.insert(Place::Lane(g as u32, lane));
        }
        if i.enc == Enc::Ds && tr.facts.parked(i.pc) && regs::group_access(i.op).1 {
            kept.insert(Place::Parked(i.ds_offset0() | i.ds_offset1() << 8));
        }
    });
    let scalar = (0..128).filter(|r| s >> r & 1 != 0).map(Register::S);
    let vector = (0..256).filter(|&r| v[r as usize >> 7] >> (r & 127) & 1 != 0).map(Register::V);
    scalar.chain(vector).chain([Register::Scc, Register::Turn]).chain(kept.into_iter().map(Register::Kept)).collect()
}

/// Where the innermost loop goes round again, and where it is left.
type Around = (Join, Join);

/// Emits a sequence; whether any way reaches its end. Then the block it ends in is still open.
pub fn emit(tr: &mut T, src: Source, nodes: &[Node], mut around: Option<&mut Around>) -> R<bool> {
    for node in nodes {
        match node {
            Node::Block(b) => {
                for i in running(src, *b) {
                    translate_inst(tr, i)?;
                }
            }
            Node::Kill { op, when } => tr.discard(*op, *when)?,
            Node::If { id, op, then_, else_, .. } => {
                if then_.is_empty() && else_.is_empty() {
                    continue; // (both ways lead straight to where they meet)
                }
                let way = tr.ways[*id];
                if way.flat {
                    if !emit(tr, src, if then_.is_empty() { else_ } else { then_ }, around.as_deref_mut())? {
                        return Ok(false);
                    }
                    continue;
                }
                let was = tr.enter(way);
                let c = tr.condition(*op, way.vote);
                if let Some(c) = tr.known(c) {
                    // (Decided already: the other way is never gone.)
                    let on = emit(tr, src, if c != 0 { then_ } else { else_ }, around.as_deref_mut())?;
                    tr.leave(was);
                    if !on {
                        return Ok(false);
                    }
                    continue;
                }
                let mut meet = tr.join();
                let [yes, no] = [then_, else_].map(|arm| if arm.is_empty() { meet.label } else { tr.label() });
                tr.split(c, yes, no, meet.label);
                let (before, from, mark) = (tr.r.clone(), tr.block, tr.mark());
                for (arm, label, taken) in [(then_, yes, true), (else_, no, false)] {
                    tr.r = before.clone();
                    if !way.vote {
                        tr.assume(*op, taken);
                    }
                    if arm.is_empty() {
                        meet.ways.push((from, tr.r.clone()));
                        continue;
                    }
                    tr.begin(label);
                    if emit(tr, src, arm, around.as_deref_mut())? {
                        tr.go(&mut meet);
                    }
                    tr.forget_after(mark);
                }
                tr.leave(was);
                if !tr.arrive(meet) {
                    tr.unreachable();
                    return Ok(false);
                }
            }
            Node::Loop { id, header, body } => {
                let way = tr.ways[*id];
                let was = tr.enter(way);
                // A lane at rest must not enter a loop that only lanes at work leave.
                let act = tr.active();
                let act = if way.vote { tr.any(act) } else { act };
                let aside = if way.guard && tr.known(act) != Some(1) {
                    let mut meet = tr.join();
                    let go = tr.label();
                    tr.split(act, go, meet.label, meet.label);
                    meet.ways.push((tr.block, tr.r.clone()));
                    let mark = tr.mark();
                    tr.begin(go);
                    if !way.vote {
                        tr.assume(8, false);
                    }
                    Some((meet, mark))
                } else {
                    None
                };
                let list = written(tr, src, body);
                let head = tr.head(&list, tr.facts.masks_at(*header));
                let mut ways = (tr.join(), tr.join());
                let start = tr.label();
                must(tr.b.loop_merge(ways.1.label, ways.0.label, spirv::LoopControl::NONE, []));
                tr.branch(start);
                let mark = tr.mark();
                tr.begin(start);
                if emit(tr, src, body, Some(&mut ways))? {
                    tr.go(&mut ways.0);
                }
                tr.forget_after(mark);
                let again = tr.arrive(ways.0);
                tr.close(head, again);
                tr.forget_after(mark);
                let mut on = tr.arrive(ways.1);
                tr.leave(was);
                match aside {
                    Some((mut meet, mark)) => {
                        if on {
                            tr.go(&mut meet);
                        } else {
                            tr.unreachable();
                        }
                        tr.forget_after(mark);
                        on = tr.arrive(meet);
                    }
                    None if !on => tr.unreachable(),
                    None => {}
                }
                if !on {
                    return Ok(false);
                }
            }
            Node::Break | Node::Continue => {
                let (again, out) = around.as_deref_mut().ok_or("a jump out of no loop")?;
                tr.go(if matches!(node, Node::Break) { out } else { again });
                return Ok(false);
            }
            Node::Return => {
                must(tr.b.ret());
                return Ok(false);
            }
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One-dword SOPP programs: `NOP`, `END`, `(2, t)` s_branch to instruction t, `(op, t)` a conditional one.
    fn program(ops: &[(u16, usize)]) -> Vec<Inst> {
        let words: Vec<u32> = ops.iter().enumerate().map(|(i, &(op, t))| 0xBF80_0000 | (op as u32) << 16 | if op >= 2 { (t as i32 - i as i32 - 1) as i16 as u16 as u32 } else { 0 }).collect();
        gcn::decode_program(&words).unwrap()
    }
    const NOP: (u16, usize) = (0, 0);
    const END: (u16, usize) = (1, 0);

    fn plan_of(ops: &[(u16, usize)]) -> R<Layout> {
        let code = program(ops);
        plan(&code, &blocks(&code), Stage::Compute)
    }

    fn show(nodes: &[Node]) -> String {
        let one = |n: &Node| match n {
            Node::Block(b) => format!("B{b}"),
            Node::If { op, then_, else_, .. } => format!("If{op}[{}|{}]", show(then_), show(else_)),
            Node::Loop { body, .. } => format!("Loop[{}]", show(body)),
            Node::Kill { op, when } => format!("Kill{op}{}", if *when { "" } else { " unless" }),
            Node::Break => "brk".into(),
            Node::Continue => "cont".into(),
            Node::Return => "ret".into(),
        };
        nodes.iter().map(one).collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn if_then() {
        // 0: execz -> 3; 1, 2: body; 3: merge; 4: end
        assert_eq!(show(&plan_of(&[(8, 3), NOP, NOP, NOP, END]).unwrap().nodes), "B0 If8[|B1] B2 ret");
    }

    #[test]
    fn if_then_else() {
        // 0: scc1 -> 3; 1: else; 2: branch -> 4; 3: then; 4: merge; 5: end
        assert_eq!(show(&plan_of(&[(5, 3), NOP, (2, 4), NOP, NOP, END]).unwrap().nodes), "B0 If5[B2|B1] B3 ret");
    }

    #[test]
    fn nested_ifs_share_a_merge() {
        // 0: execz -> 4; 1: vccz -> 3; 2: inner body; 3: inner merge; 4: outer merge
        assert_eq!(show(&plan_of(&[(8, 4), (6, 3), NOP, NOP, NOP, END]).unwrap().nodes), "B0 If8[|B1 If6[|B2] B3] B4 ret");
    }

    #[test]
    fn do_while_loop() {
        // 0: before; 1, 2: body, 2: scc0 -> 1; 3: end
        let p = plan_of(&[NOP, NOP, (4, 1), END]).unwrap();
        assert_eq!(show(&p.nodes), "B0 Loop[B1 If4[cont|brk]] B2 ret");
        assert_eq!(p.constructs, 2);
    }

    #[test]
    fn while_loop_with_break_and_continue() {
        // 1: header, execz -> 6; 2: vccz -> 5; 3, 4: body; 5: branch -> 1; 6: end
        assert_eq!(show(&plan_of(&[NOP, (8, 6), (6, 5), NOP, NOP, (2, 1), END]).unwrap().nodes), "B0 Loop[B1 If8[brk|B2 If6[|B3] B4 cont]] B5 ret");
    }

    #[test]
    fn early_return_stays_in_its_arm() {
        // 0: scc1 -> 3; 1: body; 2: end; 3: other way; 4: end
        assert_eq!(show(&plan_of(&[(5, 3), NOP, END, NOP, END]).unwrap().nodes), "B0 If5[B2 ret|B1 ret]");
        // 0: execz -> 2; 2: execz -> 4; 3: scc0 -> 6 (an early end); 4, 5: the rest; 6, 7: the early end. The merge of the
        // second skip is block 4, though a way from 3 never gets there.
        assert_eq!(show(&plan_of(&[(8, 2), NOP, (8, 4), (4, 6), NOP, END, NOP, END]).unwrap().nodes), "B0 If8[|B1] B2 If8[|B3 If4[B5 ret|]] B4 ret");
    }

    #[test]
    fn a_shared_block_is_placed_again() {
        // 0: scc1 -> 3 (T); 1 (F): vccz -> 4 (M), else 2 (X); 2: branch -> 4; 3: branch -> 2
        assert_eq!(show(&plan_of(&[(5, 3), (6, 4), (2, 4), (2, 2), END]).unwrap().nodes), "B0 If5[B3 B2|B1 If6[|B2]] B4 ret");
    }

    #[test]
    fn a_loop_with_two_ways_out_is_refused() {
        assert!(plan_of(&[NOP, (5, 4), (6, 5), (2, 1), END, END]).is_err());
    }

    #[test]
    fn the_way_out_of_discarded_pixels_is_no_branch() {
        // s_cbranch_scc0 +3; exp mrt0 ... done vm; s_endpgm; s_mov_b64 exec, 0; exp mrt0 en:0 done vm; s_endpgm
        let words = [0xBF84_0003, 0xF800_1C0F, 0, 0xBF81_0000, 0xBEFE_0480, 0xF800_1C00, 0, 0xBF81_0000];
        let code = gcn::decode_program(&words).unwrap();
        let ranges = blocks(&code);
        assert_eq!(show(&plan(&code, &ranges, Stage::Pixel).unwrap().nodes), "B0 Kill4 B1 ret");
        assert_eq!(show(&plan(&code, &ranges, Stage::Compute).unwrap().nodes), "B0 If4[B2 ret|B1 ret]");
    }
}
