//! Which controller counts. Several can be connected at once, and some of them are
//! nobody's: a virtual pad another program left behind, a wheel, a wireless adapter
//! without its pad, a second pad on the desk. Nothing here calls the system:
//! `Pads::read` gets every controller's state and answers what the game sees
//! (`controllers` does the reading).
//!
//! - A controller counts from the first button pressed or stick or trigger
//!   moved on it. One that is only there never counts, whatever state it
//!   reports, so it cannot hide the pad in hand.
//! - All that count add up: buttons together, for each stick and trigger the
//!   one pushed furthest. Idle ones add nothing.
//! - The one used last is the pad in use: its kind picks the button prompts,
//!   and vibration goes to it.
//! - One that goes away lets go of everything at once. Back in another place
//!   it counts again from its first button.
//! - A pad another program also presents as an Xbox one (DS4Windows, Steam) is
//!   seen twice. That copy does not change the prompts, and is where
//!   its vibration goes: that program passes it on.

use crate::input::{BTN_L2, BTN_R2, BTN_TOUCHPAD, PadState};

/// So many can be connected.
pub const PADS: usize = 8;

/// A stick (128 each way) or trigger (255) moved this far since it was last
/// noted is in someone's hand. Less is noise or drift.
const MOVED: i32 = 0x20;
/// Another pad was used, and this one reported no change at all for this
/// long (ms): it was put down, or is stuck.
const ASIDE_MS: f64 = 10_000.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    Came(usize),
    Went(usize),
    /// It is the pad in use from now on.
    InUse(usize),
}

/// What one read of all controllers gives.
#[derive(Debug, PartialEq)]
pub struct Read {
    pub state: PadState,
    /// The controller used just now: the prompts follow it.
    pub used: Option<usize>,
    /// The one vibration goes to.
    pub vibrate: Option<usize>,
    pub changes: Vec<Change>,
}

#[derive(Clone, Copy)]
struct Pad {
    /// Its last state (None: not connected).
    state: Option<PadState>,
    /// The sticks, triggers and buttons as last noted.
    noted: PadState,
    /// It was used since it came: it counts.
    counts: bool,
    /// When it was last used, and last reported any change (ms).
    used: f64,
    changed: f64,
    /// (Of one that looks like an Xbox pad:) the pad this is a copy of.
    copy_of: Option<usize>,
}

const GONE: Pad = Pad { state: None, noted: PadState { buttons: 0, lx: 0x80, ly: 0x80, rx: 0x80, ry: 0x80, l2: 0, r2: 0 }, counts: false, used: 0.0, changed: 0.0, copy_of: None };

/// An axis moved well away from where it was noted, and is away from rest
/// (a stick let go is noted, but is not use).
fn moved(noted: &mut u8, v: u8, rest: u8) -> bool {
    let far = |a: u8, b: u8| (a as i32 - b as i32).abs() > MOVED;
    if !far(*noted, v) {
        return false;
    }
    *noted = v;
    far(v, rest)
}

/// How far a stick is pushed (squared).
fn push(x: u8, y: u8) -> i32 {
    let d = |v: u8| v as i32 - 0x80;
    d(x) * d(x) + d(y) * d(y)
}

impl Pad {
    /// A button went down, or a stick or trigger moved, since the last read.
    fn in_hand(&mut self, s: &PadState) -> bool {
        let pressed = s.buttons & !self.noted.buttons != 0;
        self.noted.buttons = s.buttons;
        let n = &mut self.noted;
        // (Every axis is noted: no short cut.)
        let axes = [moved(&mut n.lx, s.lx, 0x80), moved(&mut n.ly, s.ly, 0x80), moved(&mut n.rx, s.rx, 0x80), moved(&mut n.ry, s.ry, 0x80), moved(&mut n.l2, s.l2, 0), moved(&mut n.r2, s.r2, 0)];
        pressed || axes.contains(&true)
    }
}

/// Two states one hand could give: the same buttons held and the sticks
/// about alike (wrapper programs shape them), and not just both at rest.
fn same_hand(a: &PadState, b: &PadState) -> bool {
    // (The triggers' buttons and the touch pad differ between the two ways.)
    let held = |s: &PadState| s.buttons & !(BTN_L2 | BTN_R2 | BTN_TOUCHPAD);
    let near = |x: u8, y: u8| (x as i32 - y as i32).abs() <= 0x50;
    let off = |s: &PadState| held(s) != 0 || push(s.lx, s.ly).max(push(s.rx, s.ry)) > MOVED * MOVED || s.l2.max(s.r2) as i32 > MOVED;
    held(a) == held(b) && near(a.lx, b.lx) && near(a.ly, b.ly) && near(a.rx, b.rx) && near(a.ry, b.ry) && near(a.l2, b.l2) && near(a.r2, b.r2) && off(a) && off(b)
}

pub struct Pads {
    pads: [Pad; PADS],
    in_use: Option<usize>,
}

impl Pads {
    pub const fn new() -> Pads {
        Pads { pads: [GONE; PADS], in_use: None }
    }

    /// Every controller's state now (None: not connected) at `now` (ms), and whether it looks like an Xbox pad: what
    /// the game sees.
    pub fn read(&mut self, now: f64, given: &[Option<(PadState, bool)>; PADS]) -> Read {
        let states = given.map(|s| s.map(|s| s.0));
        let xbox = |i: usize| given[i].is_some_and(|s| s.1);
        let mut changes = Vec::new();
        let mut hand = [false; PADS];
        for i in 0..PADS {
            let p = &mut self.pads[i];
            match (p.state, states[i]) {
                (None, None) => {}
                (None, Some(s)) => {
                    *p = Pad { state: Some(s), noted: s, changed: now, ..GONE };
                    changes.push(Change::Came(i));
                }
                (Some(_), None) => {
                    *p = GONE;
                    changes.push(Change::Went(i));
                }
                (Some(old), Some(s)) => {
                    if s != old {
                        (p.state, p.changed) = (Some(s), now);
                    }
                    if p.in_hand(&s) {
                        (p.counts, p.used, hand[i]) = (true, now, true);
                    }
                }
            }
        }
        // The pad in use: those that aren't Xbox pads first, so that a pad seen both ways is
        // itself and not its copy.
        let mut used = (0..PADS).find(|&i| hand[i] && !xbox(i));
        for i in (0..PADS).filter(|&i| hand[i] && xbox(i)) {
            let s = self.pads[i].state.unwrap_or_default();
            let of = (0..PADS).filter(|&h| !xbox(h)).find(|&h| self.pads[h].counts && self.pads[h].state.is_some_and(|o| same_hand(&s, &o)));
            self.pads[i].copy_of = of;
            if of.is_none() && used.is_none() {
                used = Some(i);
            }
        }
        let before = self.in_use.filter(|&i| self.pads[i].counts);
        let latest = || (0..PADS).filter(|&i| self.pads[i].counts).max_by(|&a, &b| self.pads[a].used.total_cmp(&self.pads[b].used));
        let in_use = used.or(before).or_else(latest);
        if in_use != self.in_use {
            changes.extend(in_use.map(Change::InUse));
            self.in_use = in_use;
        }
        // One put aside while another is used must be used again to count.
        if let Some(u) = self.in_use {
            let last = self.pads[u].used;
            for (i, p) in self.pads.iter_mut().enumerate() {
                if i != u && p.counts && last > p.used && now - p.changed > ASIDE_MS {
                    p.counts = false;
                    p.noted = p.state.unwrap_or_default();
                }
            }
        }
        let mut state = PadState::default();
        for s in self.in_use.into_iter().chain((0..PADS).filter(|&i| Some(i) != self.in_use)).filter(|&i| self.pads[i].counts).filter_map(|i| self.pads[i].state) {
            state.buttons |= s.buttons;
            (state.l2, state.r2) = (state.l2.max(s.l2), state.r2.max(s.r2));
            if push(s.lx, s.ly) > push(state.lx, state.ly) {
                (state.lx, state.ly) = (s.lx, s.ly);
            }
            if push(s.rx, s.ry) > push(state.rx, state.ry) {
                (state.rx, state.ry) = (s.rx, s.ry);
            }
        }
        let vibrate = self.in_use.map(|h| (0..PADS).find(|&i| self.pads[i].state.is_some() && self.pads[i].copy_of == Some(h)).unwrap_or(h));
        Read { state, used, vibrate, changes }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{BTN_CIRCLE, BTN_CROSS, BTN_OPTIONS, BTN_SQUARE, BTN_TRIANGLE};

    const REST: PadState = GONE.noted;
    /// Places before this one hold Xbox pads here, the others pads of another kind.
    const H: usize = 4;

    fn held(buttons: u32) -> PadState {
        PadState { buttons, ..REST }
    }

    fn left(lx: u8, ly: u8) -> PadState {
        PadState { lx, ly, ..REST }
    }

    /// The controllers connected, by place.
    fn now(list: &[(usize, PadState)]) -> [Option<(PadState, bool)>; PADS] {
        let mut v = [None; PADS];
        for &(i, s) in list {
            v[i] = Some((s, i < H));
        }
        v
    }

    /// What 0.8.3 did: the first XInput slot that answers, whatever it is.
    fn old_rule(states: &[Option<(PadState, bool)>; PADS]) -> PadState {
        states[..H].iter().flatten().next().map(|s| s.0).unwrap_or_default()
    }

    /// GitHub issue #32's likeliest case: something else answers in the
    /// first slot, the pad in hand has a later one.
    #[test]
    fn the_pad_in_hand_counts_in_any_slot() {
        for slot in 1..H {
            let mut p = Pads::new();
            let r = p.read(0.0, &now(&[(0, REST), (slot, REST)]));
            assert_eq!((r.state, r.used, r.vibrate), (REST, None, None));
            assert_eq!(r.changes, vec![Change::Came(0), Change::Came(slot)]);
            let pressed = now(&[(0, REST), (slot, held(BTN_CROSS))]);
            assert_eq!(old_rule(&pressed), REST, "0.8.3 saw nothing");
            let r = p.read(16.0, &pressed);
            assert_eq!((r.state, r.used, r.vibrate), (held(BTN_CROSS), Some(slot), Some(slot)));
            assert_eq!(r.changes, vec![Change::InUse(slot)]);
            let r = p.read(32.0, &now(&[(0, REST), (slot, left(0x80, 0x10))]));
            assert_eq!((r.state, r.changes.len()), (left(0x80, 0x10), 0));
        }
    }

    /// A slot's holder that reports a stuck state (sticks in a corner, a
    /// button down) since it came never counts, alone or beside a pad.
    #[test]
    fn a_stuck_device_never_counts() {
        let stuck = PadState { buttons: BTN_OPTIONS, lx: 0, ly: 0, rx: 0, ry: 0, l2: 255, r2: 255 };
        let mut p = Pads::new();
        for t in 0..100 {
            let r = p.read(t as f64 * 16.0, &now(&[(0, stuck)]));
            assert_eq!((r.state, r.used), (REST, None));
        }
        p.read(1700.0, &now(&[(0, stuck), (1, REST)]));
        let r = p.read(1716.0, &now(&[(0, stuck), (1, held(BTN_CIRCLE))]));
        assert_eq!((r.state, r.vibrate), (held(BTN_CIRCLE), Some(1)));
    }

    /// Noise and drift are not use, a button or a real push is.
    #[test]
    fn noise_is_not_use() {
        let mut p = Pads::new();
        p.read(0.0, &now(&[(0, left(0x88, 0x7A))]));
        for (k, v) in [0x80u8, 0x90, 0x86, 0x9A, 0x84].iter().enumerate() {
            let r = p.read(16.0 * (k + 1) as f64, &now(&[(0, left(*v, 0x78))]));
            assert_eq!((r.used, r.state), (None, REST));
        }
        let r = p.read(200.0, &now(&[(0, left(0xC0, 0x80))]));
        assert_eq!((r.used, r.state), (Some(0), left(0xC0, 0x80)));
        // Once it counts, every value passes as it is, small ones too.
        let r = p.read(216.0, &now(&[(0, left(0x88, 0x7A))]));
        assert_eq!((r.used, r.state), (None, left(0x88, 0x7A)));
        // A trigger alone is use too.
        let mut p = Pads::new();
        p.read(0.0, &now(&[(2, REST)]));
        assert_eq!(p.read(16.0, &now(&[(2, PadState { r2: 90, ..REST })])).used, Some(2));
    }

    /// Pulled out with buttons held: all released at once. Back in another
    /// slot it works from its first button.
    #[test]
    fn a_pad_that_goes_lets_go() {
        let mut p = Pads::new();
        p.read(0.0, &now(&[(0, REST)]));
        let hold = PadState { buttons: BTN_CIRCLE, ly: 0, ..REST };
        assert_eq!(p.read(16.0, &now(&[(0, hold)])).state, hold);
        let r = p.read(32.0, &now(&[]));
        assert_eq!((r.state, r.used, r.vibrate), (REST, None, None));
        assert_eq!(r.changes, vec![Change::Went(0)]);
        let r = p.read(5000.0, &now(&[(2, REST)]));
        assert_eq!((r.state, &r.changes[..]), (REST, &[Change::Came(2)][..]));
        let r = p.read(5016.0, &now(&[(2, held(BTN_TRIANGLE))]));
        assert_eq!((r.state, r.vibrate), (held(BTN_TRIANGLE), Some(2)));
        assert_eq!(r.changes, vec![Change::InUse(2)]);
    }

    /// A DualSense charging on the cable held the sticks of the Xbox pad in
    /// hand (its own stood in their place). Now it adds nothing.
    #[test]
    fn an_idle_playstation_pad_leaves_the_sticks_alone() {
        let mut p = Pads::new();
        p.read(0.0, &now(&[(0, REST), (H, PadState { lx: 0x82, ..REST })]));
        let run = PadState { buttons: BTN_CROSS, ly: 0, rx: 0xFF, ..REST };
        let r = p.read(16.0, &now(&[(0, run), (H, PadState { lx: 0x7F, ..REST })]));
        assert_eq!((r.state, r.used, r.vibrate), (run, Some(0), Some(0)));
    }

    /// One pad seen twice (itself, and as an Xbox pad through another program):
    /// it stays a PlayStation pad, and vibration goes to its copy.
    #[test]
    fn a_wrapped_pad_is_itself() {
        let mut p = Pads::new();
        p.read(0.0, &now(&[(0, REST), (1, REST), (H, REST)]));
        let s = held(BTN_CROSS);
        let r = p.read(16.0, &now(&[(0, REST), (1, REST), (H, s)]));
        assert_eq!((r.used, r.vibrate), (Some(H), Some(H)));
        // The copy follows a read later: it has the vibration.
        let r = p.read(32.0, &now(&[(0, REST), (1, s), (H, s)]));
        assert_eq!((r.state, r.used, r.vibrate), (s, None, Some(1)));
        assert_eq!(r.changes, vec![]);
        // Both in one read, the sticks shaped a little differently.
        let r = p.read(500.0, &now(&[(0, REST), (1, left(0xF0, 0x80)), (H, left(0xD0, 0x82))]));
        assert_eq!((r.used, r.vibrate), (Some(H), Some(1)));
        assert_eq!(r.state, left(0xF0, 0x80));
        // Another pad taken in hand is that pad.
        let r = p.read(1000.0, &now(&[(0, held(BTN_SQUARE)), (1, REST), (H, REST)]));
        assert_eq!((r.used, r.vibrate, r.state), (Some(0), Some(0), held(BTN_SQUARE)));
    }

    /// Two pads used: the last one has the prompts and the vibration, and
    /// neither cuts off what is held on the other.
    #[test]
    fn two_pads_do_not_cut_each_other_off() {
        let mut p = Pads::new();
        p.read(0.0, &now(&[(0, REST), (3, REST)]));
        let grip = PadState { buttons: BTN_CIRCLE, ly: 0x20, ..REST };
        p.read(16.0, &now(&[(0, grip), (3, REST)]));
        // The other one is knocked: its button joins, the grip stays.
        let r = p.read(32.0, &now(&[(0, grip), (3, held(BTN_SQUARE))]));
        assert_eq!(r.state, PadState { buttons: BTN_CIRCLE | BTN_SQUARE, ..grip });
        assert_eq!((r.used, r.vibrate), (Some(3), Some(3)));
        let r = p.read(48.0, &now(&[(0, grip), (3, REST)]));
        assert_eq!((r.state, r.used), (grip, None));
        // The first goes away: the other is in use, nothing is held.
        let r = p.read(64.0, &now(&[(3, REST)]));
        assert_eq!((r.state, r.vibrate), (REST, Some(3)));
        // Used again later, and then gone: the last one used before it.
        p.read(80.0, &now(&[(0, REST), (3, REST)]));
        p.read(96.0, &now(&[(0, held(BTN_CROSS)), (3, REST)]));
        let r = p.read(112.0, &now(&[(3, REST)]));
        assert_eq!(r.changes, vec![Change::Went(0), Change::InUse(3)]);
    }

    /// A pad used once and then stuck (its program closed) stops counting
    /// while another is used. The pad in use may hold a stick for ever.
    #[test]
    fn a_pad_put_aside_stops_counting() {
        let stuck = left(0, 0);
        let mut p = Pads::new();
        p.read(0.0, &now(&[(0, REST), (1, REST)]));
        p.read(16.0, &now(&[(0, stuck), (1, REST)]));
        assert_eq!(p.read(60_000.0, &now(&[(0, stuck), (1, REST)])).state, stuck, "alone it is the pad in use");
        let r = p.read(60_016.0, &now(&[(0, stuck), (1, held(BTN_CROSS))]));
        assert_eq!((r.state, r.vibrate), (held(BTN_CROSS), Some(1)));
        assert_eq!(p.read(60_032.0, &now(&[(0, stuck), (1, REST)])).state, REST);
        // Taken up again it counts again.
        assert_eq!(p.read(70_000.0, &now(&[(0, left(0x80, 0xFF)), (1, REST)])).state, left(0x80, 0xFF));
    }
}
