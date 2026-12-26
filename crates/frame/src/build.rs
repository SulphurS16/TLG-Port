//! A tape becomes the card's commands: cut into shares of about as much work, each made by whoever is free, handed over in order.

use crate::device::Device;
use crate::order::Step;
use crate::profile::Marks;
use crate::tape::{Amount, Bound, CONSTANTS, Dispatched, Drawn, Each, Event, Many, PassDone, Start, Tape, Work};
use gpu::{Barriers, Buffer, Commands, Load, Pass, Pipeline, Submission};
use parking_lot::Mutex;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::*};

// Each stage has its own part of the words and of the uniform buffers, and the device is told so.
const _: () = {
    let r = shaders::region(shaders::Stage::Pixel);
    assert!(r.word == gpu::VERTEX_WORDS && r.constant == gpu::VERTEX_CONSTANTS);
};

/// Draws a share has about; a piece of other work counts as `WORK` of them.
const SHARE: u32 = 400;
const WORK: u32 = 2;

/// So many dispatches of one program are worth to be joined, and a dispatch of more groups than this isn't.
const FEW: usize = 3;
const SMALL: u32 = 512;

/// Part of a share.
enum Part {
    /// A run of work, whole.
    Run(usize),
    /// Draws of a pass: its step, its number, from which to which; whether the pass begins and ends here.
    Draws(usize, u32, std::ops::Range<u32>, bool, bool),
}

/// A piece of a tape's commands, in order.
pub(crate) enum Piece {
    Made(Submission),
    /// Recorded for each run, after these barriers.
    Each(Barriers, Each),
}

/// What is bound and set in a recording so far.
#[derive(Default)]
struct Set<'a> {
    pipeline: Option<*const Pipeline>,
    draw: Option<&'a Drawn>,
    words: Option<[u32; 32]>,
    /// By binding.
    constants: Option<[Bound; 32]>,
    raster: Option<u16>,
    view: Option<u16>,
    blend: Option<u16>,
    topology: Option<gpu::Topology>,
}

impl Device {
    /// An engine starts many small dispatches of a few programs, each of which costs the device half a microsecond to begin and end, whatever it does, and its commands as much as a large one.
    /// Those on one level of a run need no order among themselves: the ones of a program go as one, and the program looks up which of them each group belongs to (`shaders::Options::many`; the
    /// way is another port's, `gnm::tape`).
    fn together(&'static self, t: &mut Tape) {
        if !self.joins.load(Relaxed) {
            return;
        }
        let Tape { order, work, dispatches, many, bounds, chunks, spare, .. } = t;
        // Its groups are few and in a row, and its constants lie where programs can read them, all of them.
        let fits = |d: &Dispatched| {
            let of = &bounds[d.bounds as usize..][..d.constants as usize];
            d.indirect.buffer.is_null() && d.groups[1] == 1 && d.groups[2] == 1 && d.groups[0] <= SMALL && d.program.shader().constants.iter().zip(of).all(|(k, b)| b.size >= k.bytes && b.offset % 16 == 0 && b.get().is_some_and(|x| x.index != u32::MAX))
        };
        // (The program, the number of the work, that of the dispatch.)
        let mut list: Vec<(u32, u32, u32)> = Vec::new();
        for l in order.steps.iter().filter_map(|s| if let Step::Run(l) = s { Some(l) } else { None }).flatten().filter(|l| l.work.len() >= FEW) {
            list.clear();
            list.extend(l.work.iter().filter_map(|&n| match &work[n as usize] {
                Some(Work::Dispatch(d)) if fits(&dispatches[*d as usize]) => Some((dispatches[*d as usize].program.serial, n, *d)),
                _ => None,
            }));
            list.sort_unstable();
            for same in list.chunk_by(|a, b| a.0 == b.0).filter(|s| s.len() >= FEW) {
                let of = |x: &(u32, u32, u32)| &dispatches[x.2 as usize];
                let Some(program) = self.many(of(&same[0]).program) else { continue };
                // (As many groups as any device takes, and as many pieces as their numbers can say.)
                let mut from = 0;
                while same.len() - from >= FEW {
                    let (mut n, mut groups) = (0, 0);
                    while from + n < same.len() && groups + of(&same[from + n]).groups[0] <= 0xFFFF {
                        groups += of(&same[from + n]).groups[0];
                        n += 1;
                    }
                    let some = &same[from..from + n];
                    from += n;
                    let rows = program.shader().piece_rows();
                    let words = n * rows * 4 + groups as usize;
                    let (id, at) = {
                        let at = spare.1.next_multiple_of(16);
                        if at as usize + words * 4 <= spare.2 as usize {
                            spare.1 = at + words as u32 * 4;
                            (spare.0, at)
                        } else {
                            let Ok(c) = self.take_chunk(words as u64 * 4) else { return };
                            chunks.push(c);
                            *spare = (c, words as u32 * 4, self.chunk(c).buffer.size as u32);
                            (c, 0)
                        }
                    };
                    let b = &self.chunk(id).buffer;
                    // SAFETY: this part of the piece is nobody else's.
                    let out = unsafe { std::slice::from_raw_parts_mut(b.ptr().add(at as usize) as *mut u32, words) };
                    let (pieces, of_groups) = out.split_at_mut(n * rows * 4);
                    let mut k = 0;
                    for (i, (p, x)) in pieces.chunks_exact_mut(rows * 4).zip(some).enumerate() {
                        let d = of(x);
                        let told = d.program.shader().table.len().div_ceil(2);
                        p[..told].copy_from_slice(&d.words[..told]);
                        for (o, c) in p[told..].chunks_exact_mut(2).zip(&bounds[d.bounds as usize..][..d.constants as usize]) {
                            (o[0], o[1]) = (c.get().map_or(0, |b| b.index), c.offset / 16);
                        }
                        for g in 0..d.groups[0] {
                            of_groups[k] = i as u32 | g << 16;
                            k += 1;
                        }
                    }
                    self.stats.joined[0].fetch_add(n as u64, Relaxed);
                    self.stats.joined[1].fetch_add(1, Relaxed);
                    some.iter().for_each(|x| work[x.1 as usize] = None);
                    work[some[0].1 as usize] = Some(Work::Many(many.len() as u32));
                    many.push(Many { program, table: [b.index, at / 16, (at + (n * rows * 16) as u32) / 4], groups });
                }
            }
        }
    }

    /// Makes the commands of a tape, after what `subs` holds; `again`: to be run more than once. Returns how many stops there are in them.
    pub(crate) fn build(&'static self, t: &mut Tape, out: &mut Vec<Piece>, again: bool, marks: Option<&Marks>) -> Result<usize, String> {
        self.together(t);
        let mut shares: Vec<Vec<Part>> = vec![Vec::new()];
        let (mut held, mut stops) = (0u32, 0usize);
        // What is recorded for each run stands in a run of its own (`Recorder::each`): before the share of this number.
        let mut each: Vec<(usize, Barriers, Each)> = Vec::new();
        for (i, s) in t.order.steps.iter().enumerate() {
            match s {
                Step::Run(l) if l.is_empty() => {}
                Step::Run(l) if l.iter().flat_map(|l| &l.work).any(|n| matches!(t.work[*n as usize], Some(Work::Each(_)))) => {
                    let mut before = Barriers::default();
                    for l in l {
                        before.add(&l.before);
                        for n in &l.work {
                            if let Some(Work::Each(f)) = t.work[*n as usize].take() {
                                shares.push(Vec::new());
                                each.push((shares.len() - 1, std::mem::take(&mut before), f));
                            }
                        }
                    }
                    if !before.is_empty() {
                        shares.push(Vec::new());
                        each.push((shares.len() - 1, before, Arc::new(|_, _| {})));
                    }
                    held = 0;
                    continue;
                }
                Step::Run(l) => {
                    stops += l.iter().filter(|l| !l.before.is_empty()).count();
                    shares.last_mut().unwrap().push(Part::Run(i));
                    held += l.iter().flat_map(|l| &l.work).filter(|n| t.work[**n as usize].is_some()).count() as u32 * WORK;
                }
                Step::Pass(b, n) => {
                    stops += !b.is_empty() as usize;
                    let p = &t.passes[*n as usize];
                    let mut at = p.draws.start;
                    loop {
                        let room = if p.whole { u32::MAX } else { SHARE.saturating_sub(held).max(64) };
                        let to = p.draws.end.min(at.saturating_add(room));
                        shares.last_mut().unwrap().push(Part::Draws(i, *n, at..to, at == p.draws.start, to == p.draws.end));
                        held += to - at;
                        at = to;
                        if at == p.draws.end {
                            break;
                        }
                        shares.push(Vec::new());
                        held = 0;
                    }
                }
            }
            if held >= SHARE {
                shares.push(Vec::new());
                held = 0;
            }
        }
        let done: Vec<Mutex<Option<Submission>>> = shares.iter().map(|_| Mutex::new(None)).collect();
        let first = shares.iter().position(|s| !s.is_empty());
        let t = &*t;
        let refused = AtomicU64::new(0);
        self.crew.run(shares.len(), &|i| {
            if shares[i].is_empty() {
                return;
            }
            // (Again where the driver had no memory for it: nothing of the tape is used up by being recorded.)
            let r = self.gpu.patiently(|| {
                let mut c = if again { self.gpu.commands_again() } else { self.gpu.commands_large() }?;
                let mut set = Set::default();
                if let Some(m) = marks.filter(|_| Some(i) == first) {
                    m.begin(&mut c);
                }
                for p in &shares[i] {
                    let over = match p {
                        Part::Run(s) => {
                            self.run_work(t, *s, &mut c, &mut set, marks);
                            None
                        }
                        Part::Draws(s, n, r, first, last) => {
                            self.draws(t, *s, *n, r.clone(), *first, *last, &mut c, &mut set, &refused);
                            last.then_some(*s)
                        }
                    };
                    if let (Some(m), Some(s)) = (marks, over) {
                        m.end(s, 0, &mut c);
                    }
                }
                Ok(c.finish())
            });
            *done[i].lock() = Some(r);
        });
        let mut each = each.into_iter().peekable();
        for (i, d) in done.into_iter().enumerate() {
            while let Some((_, b, f)) = each.next_if(|e| e.0 == i) {
                out.push(Piece::Each(b, f));
            }
            if !shares[i].is_empty() {
                out.push(Piece::Made(d.into_inner().unwrap_or_else(|| Submission::missing(self.gpu))));
            }
        }
        self.stats.refused.fetch_add(refused.load(Relaxed), Relaxed);
        Ok(stops)
    }

    /// The recordings of run `run` of a tape's pieces, behind what `subs` holds. False: one of them couldn't be made, and none of them will be sent.
    pub(crate) fn pieces(&'static self, l: &[Piece], run: u32, subs: &mut Vec<Submission>) -> bool {
        let mut whole = true;
        for p in l {
            let s = match p {
                Piece::Made(s) => s.clone(),
                Piece::Each(b, f) => self.gpu.patiently(|| {
                    let mut c = self.gpu.commands()?;
                    if !b.is_empty() {
                        c.all(b);
                    }
                    f(run, &mut c);
                    Ok(c.finish())
                }),
            };
            whole &= !s.broken();
            subs.push(s);
        }
        if !whole {
            self.lost.fetch_add(1, Relaxed);
        }
        whole
    }

    /// Nothing of a tape that can't be sent but what brings all it touches to where its end leaves it: the next one goes on from there.
    pub(crate) fn only_order(&'static self, t: &Tape) -> Submission {
        self.gpu
            .patiently(|| {
                let mut c = self.gpu.commands()?;
                for s in &t.order.steps {
                    match s {
                        Step::Run(l) => l.iter().filter(|l| !l.before.is_empty()).for_each(|l| c.all(&l.before)),
                        Step::Pass(b, _) if !b.is_empty() => c.all(b),
                        Step::Pass(..) => {}
                    }
                }
                Ok(c.finish())
            })
            .apart()
    }

    /// Makes the commands of a tape that draws nothing: before and after everything of it a stop, where `whole`. (It is never left out: the engine's processor side goes by what it finds, and ended the game
    /// with a node that wasn't there when some was missing. So this waits long for memory, and gives up with an error.)
    pub(crate) fn build_beside(&'static self, t: &mut Tape, whole: bool) -> Result<Submission, String> {
        self.together(t);
        let t = &*t;
        let s = self.gpu.patiently_for(std::time::Duration::from_secs(30), || {
            let mut c = self.gpu.commands_beside()?;
            if whole {
                c.everything();
            }
            let mut set = Set::default();
            for i in 0..t.order.steps.len() {
                self.run_work(t, i, &mut c, &mut set, None);
            }
            if whole {
                c.everything();
            }
            Ok(c.finish())
        });
        if s.broken() { Err("the driver has had no memory for half a minute".into()) } else { Ok(s) }
    }

    fn run_work(&'static self, t: &Tape, step: usize, c: &mut Commands, set: &mut Set, marks: Option<&Marks>) {
        let Step::Run(levels) = &t.order.steps[step] else { return };
        let mut at = 0;
        for (i, l) in levels.iter().enumerate() {
            if !l.before.is_empty() {
                c.all(&l.before);
            }
            for &n in &l.work {
                if let Some(w) = &t.work[n as usize] {
                    self.one(t, w, c, set);
                }
                if let Some(m) = marks.filter(|m| m.fine()) {
                    m.end(step, at, c);
                    at += 1;
                }
            }
            if let Some(m) = marks.filter(|m| !m.fine()) {
                m.end(step, i, c);
            }
        }
    }

    fn one(&'static self, t: &Tape, w: &Work, c: &mut Commands, set: &mut Set) {
        match *w {
            Work::Dispatch(d) => {
                let d = &t.dispatches[d as usize];
                let Some(p) = self.compute_now(d.program) else { return };
                let s = d.program.shader();
                if c.labels() {
                    c.label(&d.program.name);
                }
                c.pipeline(p);
                // (Both kinds of work share the words.)
                let n = s.table.len().div_ceil(2);
                if n != 0 {
                    c.words(true, 0, &d.words[..n]);
                }
                set.words = None;
                if !s.constants.is_empty() {
                    let l: smallvec::SmallVec<[(u32, &Buffer, u64, u64); CONSTANTS]> = s.constants.iter().zip(&t.bounds[d.bounds as usize..][..d.constants as usize]).map(|(k, b)| self.uniform(k.binding, k.bytes, b)).collect();
                    c.constants(true, &l);
                }
                match d.indirect.get() {
                    Some(b) => c.dispatch_indirect(b, d.indirect.offset as u64),
                    None => c.dispatch(d.groups[0], d.groups[1], d.groups[2]),
                }
                if c.labels() {
                    c.label_end();
                }
            }
            Work::Many(k) => {
                let m = &t.many[k as usize];
                let Some(p) = self.compute_now(m.program) else { return };
                if c.labels() {
                    c.label(&format!("{}, many", m.program.name));
                }
                c.pipeline(p);
                c.words(true, 0, &m.table);
                set.words = None;
                c.dispatch(m.groups, 1, 1);
                if c.labels() {
                    c.label_end();
                }
            }
            Work::CopyBuffer { ref from, ref to } => {
                if let (Some(a), Some(b)) = (from.get(), to.get()) {
                    c.copy_buffer(a, from.offset as u64, b, to.offset as u64, from.size.min(to.size) as u64);
                }
            }
            Work::CopyParts { ref from, to, ref parts } => {
                if let (Some(a), Some(b)) = (from.get(), to.raw_buffer()) {
                    let l: Vec<(u64, u64, u64)> = parts.iter().map(|p| (from.offset as u64 + p.0 as u64, p.1 as u64, p.2 as u64)).collect();
                    c.copy_parts(a, b, &l);
                }
            }
            Work::ToImage { ref from, row, rows, to, ref region, stencil } => {
                if let (Some(a), Some(i)) = (from.get(), to.image()) {
                    c.copy_to_image(a, from.offset as u64, row, rows, i, region, stencil);
                }
            }
            Work::FromImage { from, ref region, ref to, stencil } => {
                if let (Some(b), Some(i)) = (to.get(), from.image()) {
                    c.copy_from_image(i, region, b, to.offset as u64, stencil);
                }
            }
            Work::CopyImage { from, ref a, to, ref b } => {
                if let (Some(x), Some(y)) = (from.image(), to.image()) {
                    let alike = from.texture.zip(to.texture).is_some_and(|(p, q)| p.format.bytes() == q.format.bytes());
                    if alike && a.size == b.size { c.copy_image(x, a, y, b) } else { c.blit(x, a, y, b, !from.is_depth()) }
                }
            }
            Work::ClearColor { to, mip, layer, layers, color } => {
                if let Some(i) = to.image() {
                    c.clear_image(i, mip, layer, layers, color);
                }
            }
            Work::ClearDepth { to, mip, layer, layers, depth, stencil } => {
                if let Some(i) = to.image() {
                    c.clear_depth(i, mip, layer, layers, depth, stencil);
                }
            }
            Work::Fill { ref to, word } => {
                if let Some(b) = to.get() {
                    c.fill_buffer(b, to.offset as u64, to.size as u64, word);
                }
            }
            Work::Other(ref f) => {
                f(c);
                *set = Set::default();
            }
            Work::Each(ref f) => {
                f(1, c);
                *set = Set::default();
            }
        }
    }

    /// A uniform buffer's binding; zeros where nothing is bound.
    fn uniform<'a>(&'a self, binding: u32, bytes: u32, b: &'a Bound) -> (u32, &'a Buffer, u64, u64) {
        match b.get() {
            // (As much as the program asks for where there is that much: what is past the engine's buffer is past the binding too.)
            Some(x) => (binding, x, b.offset as u64, (b.size.min(bytes.max(16)) as u64).clamp(16, 65536)),
            None => (binding, &self.zeros, 0, 65536),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draws<'a>(&'static self, t: &'a Tape, step: usize, pass: u32, r: std::ops::Range<u32>, first: bool, last: bool, c: &mut Commands, set: &mut Set<'a>, refused: &AtomicU64) {
        let Step::Pass(before, _) = &t.order.steps[step] else { return };
        let p = &t.passes[pass as usize];
        if first && !before.is_empty() {
            c.all(before);
        }
        self.begin(p, first, last, c);
        // (What was set holds on in the next pass of a recording, all of it.)
        let events = &t.events[p.events.start as usize..p.events.end as usize];
        let mut e = events.partition_point(|x| x.0 < r.start);
        for i in r.clone() {
            while e < events.len() && events[e].0 <= i {
                event(&events[e].1, p, c);
                e += 1;
            }
            self.draw(t, &t.draws[i as usize], c, set, refused);
        }
        if last {
            events[e.min(events.len())..].iter().for_each(|x| event(&x.1, p, c));
        }
        c.end();
        if c.labels() {
            c.label_end();
        }
    }

    fn begin(&self, p: &PassDone, first: bool, last: bool, c: &mut Commands) {
        if c.labels() {
            let l: Vec<String> = p.colors.iter().flatten().map(|x| format!("{:?}", x.0.desc.format)).chain(p.depth.iter().map(|d| format!("{:?}", d.0.desc.format))).collect();
            c.label(&format!("{}x{} {}", p.width, p.height, l.join(" ")));
        }
        let load = |s: Start| match s {
            Start::Keep => Load::Keep,
            Start::Clear(v) => Load::Clear(v),
        };
        let mut q = Pass { colors: [None; 8], depth: None, width: p.width, height: p.height, layers: p.layers, resumes: !first, suspends: !last };
        for (i, x) in p.colors.iter().enumerate() {
            q.colors[i] = x.map(|(v, s)| (v, load(s)));
        }
        q.depth = p.depth.map(|(v, d, s, how)| (v, load(d), load(s), how));
        c.begin(&q);
    }

    fn draw<'a>(&'static self, t: &'a Tape, d: &'a Drawn, c: &mut Commands, set: &mut Set<'a>, refused: &AtomicU64) {
        let Some(p) = self.ready(d.pipeline) else {
            refused.fetch_add(1, Relaxed);
            return;
        };
        if set.pipeline != Some(p as *const _) {
            set.pipeline = Some(p);
            c.pipeline(p);
        }
        let (v, x) = (d.pipeline.vertex.shader(), d.pipeline.pixel.map(|p| p.shader()));
        // The table's numbers: those that changed, and what lies between them.
        let mut used = 0u32;
        for s in [Some(v), x].into_iter().flatten() {
            let n = s.table.len().div_ceil(2) as u32;
            used |= (((1u64 << n) - 1) as u32) << shaders::region(s.stage).word;
        }
        let mut now = set.words.unwrap_or([0; 32]);
        let (mut a, mut b) = (32usize, 0usize);
        for i in 0..32 {
            if used & 1 << i != 0 && (set.words.is_none() || now[i] != d.words[i]) {
                now[i] = d.words[i];
                a = a.min(i);
                b = i + 1;
            }
        }
        if a < b {
            c.words(false, a as u32, &now[a..b]);
            set.words = Some(now);
        }
        // Constants.
        let (vertex, constants) = t.bound(d);
        let kept = set.constants.get_or_insert([Bound::NONE; 32]);
        let mut l: [std::mem::MaybeUninit<(u32, &Buffer, u64, u64)>; CONSTANTS] = [const { std::mem::MaybeUninit::uninit() }; CONSTANTS];
        let mut n = 0;
        for (k, at) in v.constants.iter().chain(x.iter().flat_map(|x| &x.constants)).zip(constants) {
            let i = k.binding as usize & 31;
            // (Another program may read more of the same buffer.)
            let want = Bound { size: at.size.min(k.bytes.max(16)), ..*at };
            if kept[i] != want || at.buffer.is_null() {
                kept[i] = want;
                l[n].write(self.uniform(k.binding, k.bytes, at));
                n += 1;
            }
        }
        if n != 0 {
            // SAFETY: the first `n` were just written.
            c.constants(false, unsafe { std::slice::from_raw_parts(l.as_ptr() as *const (u32, &Buffer, u64, u64), n) });
        }
        // State.
        if set.raster != Some(d.raster) {
            let s = &t.rasters[d.raster as usize];
            c.raster(s, set.raster.map(|o| &t.rasters[o as usize]));
            set.raster = Some(d.raster);
        }
        if set.view != Some(d.view) {
            let (v, s) = t.views[d.view as usize];
            c.viewports(&[v], &[s]);
            set.view = Some(d.view);
        }
        if set.blend != Some(d.blend) {
            c.blend_constants(t.blends[d.blend as usize]);
            set.blend = Some(d.blend);
        }
        if set.topology != Some(d.topology) {
            c.topology(d.topology);
            set.topology = Some(d.topology);
        }
        if self.gpu.caps.dynamic_clamp && set.draw.is_none_or(|o| o.clamp != d.clamp) {
            c.clamp_depth(d.clamp);
        }
        let before = set.draw.map_or(&[][..], |o| t.bound(o).0);
        for (i, at) in vertex.iter().enumerate() {
            if before.get(i) != Some(at) {
                c.vertex_buffer(i as u32, at.get().unwrap_or(&self.zeros), at.offset as u64);
            }
        }
        if let Some(b) = d.index.get() {
            if set.draw.is_none_or(|o| (o.index, o.wide) != (d.index, d.wide)) {
                c.index_buffer(b, d.index.offset as u64, d.wide);
            }
        }
        match d.amount {
            Amount::Plain { count, instances, first, first_instance } => c.draw(count, instances, first, first_instance),
            Amount::Indexed { count, instances, first, base, first_instance } => c.draw_indexed(count, instances, first, base, first_instance),
            Amount::Indirect(b, indexed) => {
                if let Some(x) = b.get() {
                    c.draw_indirect(x, b.offset as u64, indexed);
                }
            }
        }
        // (A draw without indices leaves those bound before as they are, but isn't asked about them.)
        set.draw = Some(d);
    }
}

fn event(e: &Event, p: &PassDone, c: &mut Commands) {
    match e {
        Event::Clear { colors, depth, stencil, layers } => c.clear_targets(colors, *depth, *stencil, gpu::Rect { x: 0, y: 0, width: p.width, height: p.height }, *layers),
        Event::Count(q, on) => c.count_samples(*q, *on),
        Event::Condition(b, not) => {
            if let Some(x) = b.get() {
                c.condition(x, b.offset as u64, *not);
            }
        }
        Event::Always => c.condition_end(),
        Event::Name(n) => {
            if c.labels() {
                c.label(n);
                c.label_end();
            }
        }
    }
}
