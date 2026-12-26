//! How long each step of a tape takes the device: asked for so many runs of a kind of tape, then the least and the middle of them, step by step. The least is what a step takes where
//! no other program has the device meanwhile.

use crate::device::Device;
use crate::order::{Level, Step};
use crate::tape::{KINDS, Tape, Work};
use gpu::{Commands, Query};
use std::collections::BTreeMap;

/// What is asked and answered so far.
#[derive(Default)]
pub(crate) struct Profile {
    /// Runs still wanted, for each kind of tape.
    left: [u32; KINDS],
    /// Each piece of work is asked for, not each level. (They run side by side: what one adds to those before it.)
    fine: bool,
    /// Questions under way: the submission that answers them, the kind, each step's name and its question; the first is the beginning.
    open: Vec<(u64, u8, Vec<(String, u32, usize)>)>,
    /// Milliseconds and draws, by kind, name and which of that name in its tape.
    rows: BTreeMap<(u8, String, usize), Vec<(f32, usize)>>,
}

/// The questions of one tape: asked as each step ends, and within a run of work as each of its levels does; the first of them for each step.
pub(crate) struct Marks(Vec<(String, u32, usize)>, Vec<usize>, bool);

impl Marks {
    /// At the beginning of a tape's first commands: none is answered yet, however often the tape runs.
    pub fn begin(&self, c: &mut Commands) {
        self.0.iter().for_each(|m| c.reset_time(m.1));
        c.note_time_again(self.0[0].1);
    }
    /// (`n`: the level of a run, or with `fine` the piece of work, counted through its levels; 0 for a pass.)
    pub fn end(&self, step: usize, n: usize, c: &mut Commands) {
        c.note_time_again(self.0[self.1[step] + n].1);
    }
    pub fn fine(&self) -> bool {
        self.2
    }
}

impl Device {
    /// Asks how long the steps of the next `runs` tapes of each kind take.
    pub fn profile(&self, runs: u32, fine: bool) {
        *self.profile.lock() = Profile { left: [runs; KINDS], fine, ..Default::default() };
    }

    /// The questions for a tape that is about to become commands, if such are wanted.
    pub(crate) fn marks(&self, t: &Tape) -> Option<Marks> {
        let fine = {
            let mut p = self.profile.lock();
            let left = &mut p.left[t.kind as usize % KINDS];
            if *left == 0 || t.beside {
                return None;
            }
            *left -= 1;
            p.fine
        };
        let mut l = vec![("beginning".to_string(), self.gpu.query(Query::Time)?, 0)];
        let mut first = Vec::new();
        for s in &t.order.steps {
            first.push(l.len());
            match s {
                Step::Run(levels) => {
                    for x in levels {
                        if !fine {
                            l.push((name_of(t, x), self.gpu.query(Query::Time)?, x.work.len()));
                            continue;
                        }
                        for n in &x.work {
                            l.push((one(t, *n), self.gpu.query(Query::Time)?, 1));
                        }
                    }
                }
                Step::Pass(..) => {
                    let (name, draws) = name(t, s);
                    l.push((name, self.gpu.query(Query::Time)?, draws));
                }
            }
        }
        Some(Marks(l, first, fine))
    }
    /// They are answered by submission `n`.
    pub(crate) fn asked(&self, m: Marks, kind: u8, n: u64) {
        self.profile.lock().open.push((n, kind, m.0));
    }

    /// Looks for answers. Some: all that was asked is answered, in lines.
    pub fn profiled(&self) -> Option<Vec<String>> {
        let mut g = self.profile.lock();
        let p = &mut *g;
        let mut i = 0;
        while i < p.open.len() {
            if !self.gpu.over(p.open[i].0) {
                i += 1;
                continue;
            }
            let (_, kind, l) = p.open.swap_remove(i);
            // (Runs with nothing in them never ask.)
            let times: Vec<(usize, u64)> = l
                .iter()
                .enumerate()
                .filter_map(|(i, x)| {
                    let t = self.gpu.answer(Query::Time, x.1);
                    if t.is_none() {
                        self.gpu.forget(Query::Time, x.1);
                    }
                    Some((i, t?))
                })
                .collect();
            let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
            for w in times.windows(2) {
                let (name, _, draws) = &l[w[1].0];
                let which = seen.entry(name).or_default();
                *which += 1;
                let ms = (w[1].1.saturating_sub(w[0].1) as f64 * self.gpu.caps.timestamps_ns / 1e6) as f32;
                p.rows.entry((kind, name.clone(), *which)).or_default().push((ms, *draws));
            }
        }
        if p.rows.is_empty() || !p.open.is_empty() || (0..KINDS).any(|k| p.left[k] != 0 && p.rows.keys().any(|r| r.0 as usize == k)) {
            return None;
        }
        let rows = std::mem::take(&mut p.rows);
        let most = if p.fine { 4000 } else { 60 };
        *p = Profile::default();
        drop(g);
        let mut out = Vec::new();
        for kind in 0..KINDS as u8 {
            let mut l: Vec<_> = rows
                .iter()
                .filter(|r| r.0.0 == kind)
                .map(|((_, name, which), v)| {
                    let mut ms: Vec<f32> = v.iter().map(|x| x.0).collect();
                    ms.sort_by(f32::total_cmp);
                    (*which, name, ms[0], ms[ms.len() / 2], ms.len(), v.iter().map(|x| x.1).sum::<usize>() / v.len())
                })
                .collect();
            if l.is_empty() {
                continue;
            }
            let runs = l.iter().map(|x| x.4).max().unwrap_or(1);
            // (Steps that come in every run: others are another scene's.)
            let rare: Vec<_> = l.extract_if(.., |x| x.4 * 2 < runs).collect();
            out.push(format!("kind {kind}, {runs} runs: {:.3} ms at least, {:.3} in the middle", l.iter().map(|x| x.2).sum::<f32>(), l.iter().map(|x| x.3).sum::<f32>()));
            l.sort_by(|a, b| b.2.total_cmp(&a.2));
            if !rare.is_empty() {
                let mut names: Vec<String> = rare.iter().map(|x| format!("{} in {} runs, {:.3} ({:.3}), {} draws", x.1, x.4, x.2, x.3, x.5)).collect();
                names.sort();
                out.push(format!("  not in most runs: {}", names.iter().take(12).cloned().collect::<Vec<_>>().join("; ")));
            }
            out.extend(l.iter().take(most).map(|x| format!("  {:.3} ({:.3}) {} draws: {}{}", x.2, x.3, x.5, x.1, if x.0 > 1 { format!(" #{}", x.0) } else { String::new() })));
        }
        Some(out)
    }
}

/// What a pass is, in short, and how many draws it has.
fn name(t: &Tape, s: &Step) -> (String, usize) {
    let Step::Pass(_, n) = s else { return Default::default() };
    let p = &t.passes[*n as usize];
    let l = &t.draws[p.draws.start as usize..p.draws.end as usize];
    let by = most(l.iter().map(|d| d.pipeline.pixel.map_or(d.pipeline.vertex.name.as_str(), |p| p.name.as_str())));
    (format!("{}x{}, {} colours{}, most by {}", p.width, p.height, p.colors.iter().flatten().count(), if p.depth.is_some() { " and depth" } else { "" }, by.first().map_or("-", |x| x)), l.len())
}
/// What a piece of work is.
fn one(t: &Tape, n: u32) -> String {
    match t.work.get(n as usize).and_then(|w| w.as_ref()) {
        Some(Work::Dispatch(d)) => { let d = &t.dispatches[*d as usize]; format!("work: {} {:?}", d.program.name, d.groups) }
        Some(Work::Other(_) | Work::Each(_)) => "work: ours".into(),
        Some(Work::CopyImage { a, .. }) => format!("work: copy of an image {:?}", a.size),
        Some(Work::ToImage { region, .. }) => format!("work: copy to an image {:?}", region.size),
        Some(Work::FromImage { region, .. }) => format!("work: copy from an image {:?}", region.size),
        Some(Work::CopyBuffer { from, .. }) => format!("work: copy of {} bytes", from.size),
        Some(Work::CopyParts { from, .. }) => format!("work: copy of parts, {} bytes", from.size),
        Some(_) => "work: clear".into(),
        None => "work: nothing".into(),
    }
}
/// What a level of a run is: the programs it has most of.
fn name_of(t: &Tape, l: &Level) -> String {
    let by = most(l.work.iter().filter_map(|&n| {
        Some(match t.work.get(n as usize)?.as_ref()? {
            Work::Dispatch(d) => t.dispatches[*d as usize].program.name.as_str(),
            Work::Other(_) | Work::Each(_) => "ours",
            Work::CopyImage { .. } | Work::FromImage { .. } | Work::ToImage { .. } | Work::CopyBuffer { .. } | Work::CopyParts { .. } => "copy",
            _ => "clear",
        })
    }));
    format!("work: {}", by.iter().take(5).copied().collect::<Vec<_>>().join(", "))
}
/// Each name once, the one there is most of first.
fn most<'a>(l: impl Iterator<Item = &'a str>) -> Vec<&'a str> {
    let mut by: BTreeMap<&str, usize> = BTreeMap::new();
    l.for_each(|n| *by.entry(n).or_default() += 1);
    let mut by: Vec<_> = by.into_iter().collect();
    by.sort_by_key(|x| std::cmp::Reverse(x.1));
    by.into_iter().map(|x| x.0).collect()
}
