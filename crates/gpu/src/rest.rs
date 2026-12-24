//! What was let go, until nothing names it any more.
//!
//! A recording names buffers and images by bare handles and addresses, and it may be handed over long after it was made: it waits for others before it, and those for
//! programs that are made for the first time. So what is dropped rests until every recording begun before that was handed over, or thrown away, and the device is done
//! with what had been submitted by then, on both of its queues. One that may be submitted more than once counts until it is given back.
//!
//! From another port (`crates/gpu/src/vk/rest.rs`, its commit 8ff9571, which has it from another port), here for two queues that count by
//! themselves, and for what isn't the device's own as well (`frame`, whose tapes name things before they are commands). Until 2026-12-24 things rested for eight
//! submissions: with that another port lost the card while an area loaded.

use parking_lot::Mutex;
use std::collections::{BTreeSet, VecDeque};
use std::time::{Duration, Instant};

/// A recording that isn't handed over for this long holds nothing back any more.
const LOST: Duration = Duration::from_secs(30);

/// Submissions of the queue that draws and of the one beside it.
pub type Counts = [u64; 2];

pub struct Rest<G>(Mutex<Inner<G>>);

struct Inner<G> {
    /// Recordings begun, counted; those neither handed over nor thrown away; the oldest of them, and since when it is.
    begun: u64,
    open: BTreeSet<u64>,
    oldest: Option<(u64, Instant)>,
    /// Dropped while some of the first so many recordings were open.
    waits: VecDeque<(u64, G)>,
    /// All of those are handed over: it goes once the device is done with these submissions.
    goes: VecDeque<(Counts, G)>,
}

/// What `due` found.
pub struct Due<G> {
    pub over: Vec<G>,
    /// A recording that is waited for no longer.
    pub lost: Option<u64>,
}

impl<G> Default for Rest<G> {
    fn default() -> Rest<G> {
        Rest(Mutex::new(Inner { begun: 0, open: BTreeSet::new(), oldest: None, waits: VecDeque::new(), goes: VecDeque::new() }))
    }
}

impl<G> Rest<G> {
    /// A recording is begun: its number, from 1 on.
    pub fn begin(&self) -> u64 {
        let mut i = self.0.lock();
        i.begun += 1;
        let n = i.begun;
        i.open.insert(n);
        n
    }

    /// It was handed over (its submission is counted by now), or thrown away.
    pub fn end(&self, n: u64) {
        self.0.lock().open.remove(&n);
    }

    /// `g` is let go.
    pub fn put(&self, g: G) {
        let mut i = self.0.lock();
        let begun = i.begun;
        i.waits.push_back((begun, g));
    }

    /// How many things rest.
    pub fn len(&self) -> usize {
        let i = self.0.lock();
        i.waits.len() + i.goes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// What nothing names any more, the device being done with `finished` of the `submitted` submissions (asked for when it is needed).
    pub fn due(&self, submitted: impl Fn() -> Counts, finished: Counts, now: Instant) -> Due<G> {
        let mut guard = self.0.lock();
        let i = &mut *guard;
        let mut lost = None;
        let mut first = i.open.first().copied();
        match (first, i.oldest) {
            (Some(n), Some((o, since))) if n == o => {
                if !i.waits.is_empty() && now.duration_since(since) > LOST {
                    i.open.remove(&n);
                    lost = Some(n);
                    first = i.open.first().copied();
                    i.oldest = first.map(|n| (n, now));
                }
            }
            (n, _) => i.oldest = n.map(|n| (n, now)),
        }
        // (Read behind `open`: what isn't there any more has its number by now.)
        let sent = submitted();
        while i.waits.front().is_some_and(|w| first.is_none_or(|n| w.0 < n)) {
            let (_, g) = i.waits.pop_front().expect("one that waits");
            i.goes.push_back((sent, g));
        }
        let mut over = Vec::new();
        while i.goes.front().is_some_and(|x| x.0[0] <= finished[0] && x.0[1] <= finished[1]) {
            over.push(i.goes.pop_front().expect("one that goes").1);
        }
        Due { over, lost }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rests_until_nobody_names_it() {
        let r: Rest<&str> = Rest::default();
        let now = Instant::now();
        let (a, b) = (r.begin(), r.begin());
        r.put("used by a");
        r.end(b);
        // (The first is still open, whatever the device has finished.)
        assert!(r.due(|| [9, 9], [9, 9], now).over.is_empty());
        r.end(a);
        // Handed over as submissions up to 10 and 4: done with only when both queues are.
        assert!(r.due(|| [10, 4], [9, 4], now).over.is_empty());
        assert!(r.due(|| [12, 7], [12, 3], now).over.is_empty());
        assert_eq!(r.due(|| [12, 7], [10, 4], now).over, ["used by a"]);
        assert!(r.is_empty());
    }

    #[test]
    fn later_recordings_hold_nothing_back() {
        let r: Rest<u32> = Rest::default();
        let now = Instant::now();
        r.put(1);
        let _late = r.begin();
        r.put(2);
        assert_eq!(r.due(|| [0, 0], [0, 0], now).over, [1]);
    }

    #[test]
    fn a_forgotten_recording_is_given_up() {
        let r: Rest<u32> = Rest::default();
        let now = Instant::now();
        let n = r.begin();
        r.put(1);
        assert!(r.due(|| [0, 0], [0, 0], now).over.is_empty());
        let d = r.due(|| [0, 0], [0, 0], now + LOST + Duration::from_secs(1));
        assert_eq!((d.over, d.lost), (vec![1], Some(n)));
    }
}
