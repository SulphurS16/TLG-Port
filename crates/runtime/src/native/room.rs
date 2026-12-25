//! How many pictures there is room for behind each of the engine's frames (`between`), and how far apart those frames are to be then.
//!
//! What a frame needs is measured where it is spent: the engine by itself, the card for the engine's part and for a picture, the recording and the making of commands for both. (The idea
//! is another port's, `native::room`; there the engine's frames and the card's are all there is.)

use std::time::{Duration, Instant};

/// Milliseconds one frame takes of something: once, and for each of its pictures.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Work {
    pub once: f64,
    pub each: f64,
}
impl Work {
    fn of(&self, n: u32) -> f64 {
        self.once + self.each * n as f64
    }
}

/// How often the engine's own frames come, in milliseconds: sixty a second at least, twice what the console has; or half again what that has, where a good part more is seen for it.
const STEADY: f64 = 16.7;
const SLOWEST: f64 = 22.2;
/// So much of the most that could be shown is enough: each picture more holds the engine's own frames back, and with them what the player does.
const NEARLY: f64 = 0.88;
/// What the card and the threads may be asked for of the time there is.
const FULL: f64 = 0.94;

/// How many pictures a frame gets (1: its own alone), and the milliseconds from one of the engine's frames to the next. The engine takes `own` for a frame by itself, `works` are the
/// card and the threads that record and make commands; no more than `limit` pictures a second are shown. `now`: how many there are.
///
/// Under a limit the engine makes as many of the pictures itself as it can: what a player does is seen soonest that way. Without one, or where the limit is out of reach, nearly as many
/// (`NEARLY`) as there is room for while the engine's own frames still come often enough (`STEADY`, `SLOWEST`), or as often as they would alone.
pub fn room(now: u32, own: f64, works: &[Work], limit: Option<f64>, most: u32) -> (u32, f64) {
    // (What there is stays where it wouldn't come.)
    let ease = |n: u32| if n == now { 1.06 } else { 1.0 };
    let needs = |n: u32| works.iter().map(|w| w.of(n)).fold(own * 1.04, f64::max) / FULL;
    if let Some(l) = limit {
        let step = |n: u32| n as f64 * 1e3 / l;
        if let Some(n) = (1..=most).find(|&n| needs(n) <= step(n) * ease(n)) {
            return (n, step(n));
        }
    }
    let shown = |n: u32| n as f64 / needs(n);
    let most_in = |longest: f64| (1..=most).rev().find(|&n| needs(n) <= longest.max(own * 1.12) * ease(n)).unwrap_or(1);
    let (few, many) = (most_in(STEADY), most_in(SLOWEST));
    let most = if shown(many) >= shown(few) * if now == many { 1.3 } else { 1.5 } { many } else { few };
    let n = (1..=most).find(|&n| shown(n) >= shown(most) * if n == now { NEARLY - 0.04 } else { NEARLY }).unwrap_or(most);
    // Worth it where a good part more is seen with them than the engine shows alone.
    if n > 1 && shown(n) >= shown(1) * if now > 1 { 1.1 } else { 1.25 } {
        (n, limit.map_or(needs(n), |l| needs(n).max(n as f64 * 1e3 / l)))
    } else {
        (1, limit.map_or(0.0, |l| 1e3 / l))
    }
}

/// The number as it is kept: soon fewer, more only after a while, so that it stays the same while the player looks about.
#[derive(Default)]
pub struct Room {
    number: u32,
    other: Option<Instant>,
    /// Milliseconds the engine takes for a frame by itself, and from one to the next.
    own: f64,
    frames: u32,
}

/// Frames looked at before a number is given.
const FIRST: u32 = 20;

impl Room {
    /// A frame is over: `gap` milliseconds after the one before, of which the engine was held back for `held`. Returns how many pictures the next one gets, and the least time to
    /// the one after.
    pub fn frame(&mut self, gap: f64, held: f64, works: &[Work], limit: Option<f64>, most: u32) -> (u32, Duration) {
        // (Something was loaded, or it stood still: counted anew.)
        if gap <= 0.0 || gap > 120.0 {
            (self.frames, self.own) = (0, 0.0);
            return (self.number.max(1), Duration::ZERO);
        }
        self.frames += 1;
        let now = (gap - held.min(gap)).max(0.5);
        self.own = if self.own == 0.0 { now } else { self.own * 0.94 + now * 0.06 };
        let at = self.number.max(1);
        let (right, step) = room(at, self.own, works, limit, most);
        if self.frames < FIRST {
            return (at, Duration::ZERO);
        }
        let t = Instant::now();
        if right == at {
            self.other = None;
        } else if self.other.get_or_insert(t).elapsed().as_millis() >= if right > at { 400 } else { 120 } {
            (self.number, self.other) = (right, None);
        }
        // (Until the number changes, the step for the one there is.)
        let n = self.number.max(1);
        let step = if right == n { step } else { limit.map_or(0.0, |l| n as f64 * 1e3 / l) };
        (n, Duration::from_secs_f64(step.clamp(0.0, 100.0) / 1e3))
    }
    pub fn own(&self) -> f64 {
        self.own
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CARD: Work = Work { once: 1.5, each: 3.5 };
    const RECORDED: Work = Work { once: 2.5, each: 1.2 };

    #[test]
    fn under_a_limit_the_engine_does_what_it_can() {
        // An engine that takes 9 ms: 60 and 100 a second are its own, 120, 144 and 165 two for each of its frames, 240 four (three don't fit into 12.5 ms).
        let of = |l: f64| room(1, 9.0, &[CARD, RECORDED], Some(l), 8).0;
        assert_eq!([60.0, 100.0, 120.0, 144.0, 165.0, 240.0].map(of), [1, 1, 2, 2, 2, 4]);
        assert!((room(1, 9.0, &[CARD, RECORDED], Some(120.0), 8).1 - 2e3 / 120.0).abs() < 1e-9);
        // A quick one needs none.
        assert_eq!(room(1, 3.0, &[Work { once: 0.5, each: 2.0 }], Some(240.0), 8).0, 1);
    }

    #[test]
    fn without_a_limit_as_many_as_there_is_room_for() {
        // (Four would take 16.5 ms and show 242 a second, three show 235 and take 12.8.)
        let (n, step) = room(1, 9.0, &[CARD, RECORDED], None, 8);
        assert_eq!(n, 3);
        assert!(step < 12.9 && step > 12.6, "{step}");
        // A quick engine keeps most of its frames.
        assert_eq!(room(1, 4.7, &[Work { once: 1.3, each: 2.0 }], None, 16).0, 3);
        // A card that is busy with the engine's own frame: none.
        assert_eq!(room(1, 9.0, &[Work { once: 4.0, each: 14.0 }], None, 8).0, 1);
        // A slower one: three take 21.3 ms, for which nearly twice as much is seen. Two in 21.7 ms wouldn't be worth it.
        assert_eq!(room(1, 9.0, &[Work { once: 8.0, each: 4.0 }], None, 8).0, 3);
        assert_eq!(room(1, 9.0, &[Work { once: 8.0, each: 6.2 }], None, 8).0, 1);
        // An engine that takes 40 ms gets nearly what fits into that.
        assert_eq!(room(1, 40.0, &[CARD, RECORDED], None, 15).0, 10);
        // A limit out of reach: what there is room for, no more than the limit.
        let (n, step) = room(1, 9.0, &[CARD, RECORDED], Some(1000.0), 8);
        assert!(n == 3 && step > 12.6, "{n} {step}");
    }

    #[test]
    fn the_number_stays() {
        // At the edge between two numbers: whichever there is.
        let work = [Work { once: 1.5, each: 3.97 }];
        assert_eq!((room(2, 10.0, &work, None, 8).0, room(3, 10.0, &work, None, 8).0), (2, 3));
    }
}
