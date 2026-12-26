//! The order of a frame's steps, worked out from what each touches, while they are recorded.
//!
//! A frame is runs of work (compute, copies) and passes of drawing, a run in front of every pass. A place in it is a step and,
//! within a run, a level: what stands on one level runs together, between two levels everything asked for comes to a stop once.
//! Every level of mip of every followed resource knows how it is used now, since which place, and where it was last touched.
//! Reading goes on being possible anywhere from where it began; anything else comes after the last touch. So work goes as far
//! forward as it may: usually in front of the pass under way, which needn't be cut for it.
//!
//! Places count on from frame to frame: the device runs frames one after another, and an access in this one is put in order with
//! the last one of the frame before as well.
//!
//! Work beside the drawing has an order of its own, in which resources stand by themselves: between the two there is nothing but
//! what `Device::run` makes one wait for of the other.

use crate::resource::{MIPS, Resource};
use gpu::{Access, Barriers, Use};

/// A place: the step, then 16 bits of level.
pub(crate) type Place = u64;
pub(crate) fn step_of(p: Place) -> u64 {
    p >> 16
}
fn place(step: u64, level: usize) -> Place {
    step << 16 | level as u64
}

/// How one level of mip stands.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Stand {
    pub now: Use,
    pub since: Place,
    pub last: Place,
    /// Of what writes it now: who that needs no order with (`Touch::batch`).
    pub batch: u32,
}

/// One use of some levels of mip of a resource.
#[derive(Clone, Copy)]
pub(crate) struct Touch {
    pub resource: &'static Resource,
    pub mip: u16,
    pub mips: u16,
    pub to: Use,
    /// Programs of one number write without an order among themselves, as whoever recorded them says (`Recorder::beside_each_other`). 0: each comes after the one before.
    pub batch: u32,
}

#[derive(Default)]
pub(crate) struct Level {
    pub before: Barriers,
    /// Numbers of pieces of work (`Tape::work`).
    pub work: Vec<u32>,
}

pub(crate) enum Step {
    Run(Vec<Level>),
    /// The pass's number (`Tape::passes`).
    Pass(Barriers, u32),
}

#[derive(Default)]
pub(crate) struct Order {
    /// The number of `steps[0]` among all steps ever.
    pub base: u64,
    pub steps: Vec<Step>,
    /// Which of the two orders: 0 drawing and all that goes with it, 1 work beside it.
    pub lane: usize,
    /// How what this frame changed stood before it: level by level (`close`).
    began: Began,
}
type Began = Vec<(&'static Resource, u16, Use)>;

/// Whether a use goes on from another without anything having to happen between them.
fn goes_on(from: Use, to: Use) -> bool {
    !to.writes() && (from == to || from.access == Access::Arguments && matches!(to.access, Access::Input | Access::Indirect) && from.stages == to.stages)
}
/// The same for how a level stands. Programs that write places of their own go on from each other, but not from those of an earlier frame (`base`: this one's first step): they
/// read what those wrote.
fn joins(s: &Stand, t: &Touch, base: u64) -> bool {
    goes_on(s.now, t.to) || s.now == t.to && (t.to.access == Access::Apart && step_of(s.since) >= base || t.batch != 0 && s.batch == t.batch)
}

/// How a level stands once it has been brought from one use to another: what could be read before can still be.
fn stands(from: Use, to: Use) -> Use {
    match (from.access, to.access) {
        (Access::Input, Access::Indirect) | (Access::Indirect, Access::Input) if from.stages == to.stages => Use { access: Access::Arguments, ..to },
        _ => to,
    }
}

fn stand(t: &Touch, lane: usize) -> &'static mut [Stand] {
    let n = t.resource.mips().min(MIPS as u32) as usize;
    let a = (t.mip as usize).min(n - 1);
    // SAFETY: only who records in this order asks, and lets go before he asks again.
    let s = unsafe { &mut *t.resource.stand[lane].get() };
    &mut s[a..(a + t.mips.max(1) as usize).min(n)]
}

/// Brings the levels of a touch to their new use, the stop for it asked of `before`, at place `at`. `began`: where it is noted how those stood that stand as they did before
/// step `base`.
fn change(t: &Touch, lane: usize, at: Place, before: &mut Barriers, began: &mut Began, base: u64) {
    let first = t.mip as u32;
    let s = stand(t, lane);
    let mut i = 0;
    while i < s.len() {
        let from = s[i].now;
        if joins(&s[i], t, base) {
            s[i].last = s[i].last.max(at);
            i += 1;
            continue;
        }
        // (Neighbours that go the same way go together.)
        let mut n = i + 1;
        while n < s.len() && s[n].now == from && !joins(&s[n], t, base) {
            n += 1;
        }
        match t.resource.image() {
            Some(im) => before.image(im, first + i as u32, (n - i) as u32, from, t.to),
            None => before.buffers(from, t.to),
        }
        for (k, x) in s[i..n].iter_mut().enumerate() {
            if step_of(x.since) < base {
                began.push((t.resource, (first as usize + i + k) as u16, x.now));
            }
            *x = Stand { now: stands(from, t.to), since: at, last: at, batch: t.batch };
        }
        i = n;
    }
}

impl Order {
    /// Begins a frame's order after the last one's: `base` is the number of its first step.
    pub fn begin(&mut self, base: u64) {
        self.base = base;
        self.steps.clear();
        self.steps.push(Step::Run(Vec::new()));
        self.began.clear();
    }
    /// Has everything stand at the end as it did before the first step: these can run again after themselves.
    pub fn close(&mut self) {
        self.steps.push(Step::Run(vec![Level::default()]));
        let at = place(self.base + self.steps.len() as u64 - 1, 0);
        let (lane, base, began) = (self.lane, self.base, std::mem::take(&mut self.began));
        let Some(Step::Run(l)) = self.steps.last_mut() else { unreachable!("a run") };
        for (resource, mip, to) in began {
            change(&Touch { resource, mip, mips: 1, to, batch: 0 }, lane, at, &mut l[0].before, &mut Vec::new(), base);
        }
    }
    /// The number the next frame's first step gets.
    pub fn end(&self) -> u64 {
        self.base + self.steps.len() as u64
    }

    fn last_run(&self) -> usize {
        let n = self.steps.len() - 1;
        if matches!(self.steps[n], Step::Run(_)) { n } else { n - 1 }
    }

    /// From here on a resource's uses are followed. Who has read it so far in this frame nobody knows: what comes now comes after all
    /// of that.
    pub fn follow(&mut self, r: &'static Resource) {
        r.follow();
        let id = self.base + self.steps.len() as u64 - 1;
        let level = if let Some(Step::Run(l)) = self.steps.last() { l.len().saturating_sub(1) } else { 0 };
        for s in stand(&Touch { resource: r, mip: 0, mips: MIPS as u16, to: Use::NOTHING, batch: 0 }, self.lane) {
            s.last = s.last.max(place(id, level));
        }
    }

    /// Puts a piece of work as far forward as what it touches allows. True: it had to go after the pass under way, which is over
    /// with that.
    pub fn work(&mut self, number: u32, touches: &[Touch]) -> bool {
        let mut need: Place = 0;
        let (lane, base) = (self.lane, self.base);
        for t in touches {
            for s in stand(t, lane) {
                need = need.max(if joins(s, t, base) { s.since } else { s.last + 1 });
            }
        }
        let mut run = self.last_run();
        let cut = step_of(need) > self.base + run as u64;
        if cut {
            self.steps.push(Step::Run(Vec::new()));
            run = self.steps.len() - 1;
        }
        let id = self.base + run as u64;
        let level = if step_of(need) == id { (need & 0xFFFF) as usize } else { 0 };
        let Step::Run(levels) = &mut self.steps[run] else { unreachable!("a run") };
        while levels.len() <= level {
            levels.push(Level::default());
        }
        for t in touches {
            if t.to.writes() {
                change(t, lane, place(id, level), &mut levels[level].before, &mut self.began, base);
                continue;
            }
            // What is only read is made readable as early as it can be, for whatever else reads it.
            let at = stand(t, lane).iter().filter(|s| !goes_on(s.now, t.to)).map(|s| if step_of(s.last) == id { (s.last & 0xFFFF) as usize + 1 } else { 0 }).max();
            if let Some(l) = at {
                change(t, lane, place(id, l), &mut levels[l].before, &mut self.began, base);
            }
            for s in stand(t, lane) {
                s.last = s.last.max(place(id, level));
            }
        }
        levels[level].work.push(number);
        cut
    }

    /// Begins a pass.
    pub fn pass(&mut self, number: u32) {
        if matches!(self.steps.last(), Some(Step::Pass(..))) {
            self.steps.push(Step::Run(Vec::new()));
        }
        self.steps.push(Step::Pass(Barriers::default(), number));
    }

    /// Whether a use can be had within the pass under way, which is only so if nothing in it has used it otherwise.
    pub fn fits(&self, t: &Touch) -> bool {
        let id = self.base + self.steps.len() as u64 - 1;
        stand(t, self.lane).iter().all(|s| goes_on(s.now, t.to) || step_of(s.last) < id)
    }

    /// Has a use the pass under way makes (and for which it `fits`) come in order before it.
    pub fn in_pass(&mut self, t: &Touch) {
        let id = self.base + self.steps.len() as u64 - 1;
        let lane = self.lane;
        let Some(Step::Pass(before, _)) = self.steps.last_mut() else { unreachable!("a pass") };
        change(t, lane, place(id, 0), before, &mut self.began, self.base);
    }
}

/// How an image is left for whoever comes after this frame without being known here (a picture taken of it, the window).
pub(crate) fn now(r: &'static Resource) -> Access {
    // SAFETY: as in `stand`.
    let s = unsafe { &*r.stand[0].get() };
    s[0].now.access
}
