//! How long each step of a tape takes the device: asked for so many runs of a kind of tape, then the least and the middle of them, step by step. The least is what a step takes where
//! no other program has the device meanwhile.

use crate::device::Device;
use crate::order::Step;
use crate::tape::{KINDS, Tape, Work};
use gpu::{Commands, Query};
use std::collections::BTreeMap;

/// What is asked and answered so far.
#[derive(Default)]
pub(crate) struct Profile {
    /// Runs still wanted, for each kind of tape.
    left: [u32; KINDS],
    /// Questions under way: the submission that answers them, the kind, each step's name and its question; the first is the beginning.
    open: Vec<(u64, u8, Vec<(String, u32, usize)>)>,
    /// Milliseconds and draws, by kind, name and which of that name in its tape.
    rows: BTreeMap<(u8, String, usize), Vec<(f32, usize)>>,
}

/// The questions of one tape: asked as each step ends.
pub(crate) struct Marks(Vec<(String, u32, usize)>);

impl Marks {
    /// At the beginning of a tape's first commands: none is answered yet, however often the tape runs.
    pub fn begin(&self, c: &mut Commands) {
        self.0.iter().for_each(|m| c.reset_time(m.1));
        c.note_time_again(self.0[0].1);
    }
    pub fn end(&self, step: usize, c: &mut Commands) {
        c.note_time_again(self.0[step + 1].1);
    }
}

impl Device {
    /// Asks how long the steps of the next `runs` tapes of each kind take.
    pub fn profile(&self, runs: u32) {
        *self.profile.lock() = Profile { left: [runs; KINDS], ..Default::default() };
    }

    /// The questions for a tape that is about to become commands, if such are wanted.
    pub(crate) fn marks(&self, t: &Tape) -> Option<Marks> {
        {
            let mut p = self.profile.lock();
            let left = &mut p.left[t.kind as usize % KINDS];
            if *left == 0 || t.beside {
                return None;
            }
            *left -= 1;
        }
        let mut l = vec![("beginning".to_string(), self.gpu.query(Query::Time)?, 0)];
        for s in &t.order.steps {
            let (name, draws) = name(t, s);
            l.push((name, self.gpu.query(Query::Time)?, draws));
        }
        Some(Marks(l))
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
            out.extend(l.iter().take(40).map(|x| format!("  {:.3} ({:.3}) {} draws: {}{}", x.2, x.3, x.5, x.1, if x.0 > 1 { format!(" #{}", x.0) } else { String::new() })));
        }
        Some(out)
    }
}

/// What a step is, in short, and how many draws it has.
fn name(t: &Tape, s: &Step) -> (String, usize) {
    match s {
        Step::Pass(_, n) => {
            let p = &t.passes[*n as usize];
            let l = &t.draws[p.draws.start as usize..p.draws.end as usize];
            let mut by: BTreeMap<&str, usize> = BTreeMap::new();
            for d in l {
                *by.entry(d.pipeline.pixel.map_or(d.pipeline.vertex.name.as_str(), |p| p.name.as_str())).or_default() += 1;
            }
            let mut by: Vec<_> = by.into_iter().collect();
            by.sort_by_key(|x| std::cmp::Reverse(x.1));
            (format!("{}x{}, {} colours{}, most by {}", p.width, p.height, p.colors.iter().flatten().count(), if p.depth.is_some() { " and depth" } else { "" }, by.first().map_or("-", |x| x.0)), l.len())
        }
        Step::Run(l) => {
            let mut who: Vec<String> = Vec::new();
            for &n in l.iter().flat_map(|l| &l.work) {
                let w = match t.work.get(n as usize).and_then(|w| w.as_ref()) {
                    Some(Work::Dispatch(d)) => d.program.name.clone(),
                    Some(Work::Other(_) | Work::Each(_)) => "ours".into(),
                    Some(Work::CopyImage { .. } | Work::FromImage { .. } | Work::ToImage { .. } | Work::CopyBuffer { .. }) => "copy".into(),
                    Some(_) => "clear".into(),
                    None => continue,
                };
                if who.last() != Some(&w) && who.len() < 16 {
                    who.push(w);
                }
            }
            (format!("work: {}", who.join(", ")), 0)
        }
    }
}
