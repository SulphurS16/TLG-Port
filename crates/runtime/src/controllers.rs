//! Controllers of every make, for the game: SDL reads them (`sdl::pads`: Xbox, DualShock 4, DualSense, Nintendo's, the Steam Deck's own, whatever else it or `gamecontrollerdb.txt` beside the program
//! knows), by cable or Bluetooth, plugged in at any time. A thread of their own asks a thousand times a second, so the game finds them as they are now and what was tapped between two of its frames isn't
//! lost. `pads` decides which of them count, the player's bindings what each button does. (The thread and the controllers that aren't there: after another port, `crates/runtime/src/controllers.rs`.)
//!
//! An Xbox controller that SDL doesn't show is read by Windows' own way (`xinput`), as until 0.8.3.
//!
//! In menus every button does what it does at first, whatever the player gave it: nobody can lock themselves out.
//!
//! A test run reads none of the PC's, only those that aren't there: `pad plug xbox|playstation|nintendo`, `pad use <n>` (which of those plugged in the next commands mean, from 1 on), `pad hold <inputs>`,
//! `pad press <inputs> [<ms>]`, `pad rest`, `pad unplug`. Inputs by their names in input.txt, joined by +, also `LS=<x>,<y>` and `RS=<x>,<y>` (-1 to 1), `LT=<0..1>`, `RT=<0..1>`.

use crate::input::PadState;
use crate::pads::{Change, PADS, Pads as Choice};
use crate::pc_prompts::Style;
use crate::xinput;
use parking_lot::Mutex;
use sdl::pads::{Info, Kind, Pads, State, Virtual, button};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};
use tlg_config::bindings::{Bindings, CONTROLS, Control, PAD_NAMES, PADS as BUTTONS};

/// No controller of this PC is read (test runs).
pub static NONE_READ: AtomicBool = AtomicBool::new(false);

/// SDL's bits in the order of `PAD_NAMES`; behind them come the two triggers.
const BITS: [u32; 20] = [
    button::A, button::B, button::X, button::Y, button::LB, button::RB, button::LS, button::RS, button::START, button::BACK, button::UP, button::DOWN, button::LEFT, button::RIGHT, button::TOUCHPAD, button::MISC,
    button::PADDLE1, button::PADDLE2, button::PADDLE3, button::PADDLE4,
];
const LT: usize = 20;
const _: () = assert!(PAD_NAMES.len() == LT + 2);
/// How far a trigger is pulled to count as pressed, of 32767. (The game's own is 30 of 255.)
const PULLED: i16 = 3900;

/// The inputs of a controller that are down, a bit each in the order of `PAD_NAMES`.
fn inputs(s: &State) -> u32 {
    let mut m = 0;
    for (i, b) in BITS.iter().enumerate() {
        m |= ((s.buttons & b != 0) as u32) << i;
    }
    m | ((s.triggers[0] > PULLED) as u32) << LT | ((s.triggers[1] > PULLED) as u32) << (LT + 1)
}

/// A controller that is there.
struct Seen {
    /// SDL's number, or `WINDOWS` and the slot.
    id: u32,
    name: String,
    kind: Kind,
    state: State,
    /// Its inputs that are down, and those pressed since the game last looked.
    down: u32,
    tapped: u32,
    /// Those pressed in a menu and still held: they do what they do at first.
    fixed: u32,
    before: u32,
    /// Those that were down as the game's window came back to the front: they were pressed for somebody else, and count once they were let go.
    stale: u32,
}
impl Seen {
    /// Its inputs that count for the game: down now, or pressed since it last looked.
    fn counts(&mut self, away: bool) -> u32 {
        let tapped = std::mem::take(&mut self.tapped);
        if away {
            self.stale = self.down;
            return 0;
        }
        self.stale &= self.down;
        (self.down | tapped) & !self.stale
    }
}
/// Marks the numbers of controllers read by Windows' own way.
const WINDOWS: u32 = 1 << 31;
static SEEN: Mutex<[Option<Seen>; PADS]> = Mutex::new([const { None }; PADS]);

/// The vibration wanted: which controller's number above, the strong and the weak motor below. And what was last carried out.
static SHAKE: AtomicU64 = AtomicU64::new(0);
static SHAKEN: AtomicU64 = AtomicU64::new(0);
static RUNS: AtomicBool = AtomicBool::new(false);

/// Starts the thread that reads them, once. (A test run starts it only for controllers that aren't there.)
pub fn start() {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !NONE_READ.load(Relaxed) {
        run();
    } else if !SAID.swap(true, Relaxed) {
        crate::info!("controllers: none of this PC's is read (a test run)");
    }
}
fn run() {
    if RUNS.swap(true, Relaxed) {
        return;
    }
    let read = || {
        crate::log::set_thread_name("controllers");
        if let Err(e) = read() {
            crate::warn!("controllers: {e}");
        }
    };
    if let Err(e) = std::thread::Builder::new().name("controllers".into()).spawn(read) {
        crate::warn!("controllers: {e}");
    }
}

/// SDL's library: beside the program, or where `tools/sdl/build.sh` puts it.
fn library() -> Result<&'static sdl::Sdl, String> {
    let beside = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())).unwrap_or_default();
    let mut folders = vec![beside.clone()];
    folders.extend(beside.ancestors().flat_map(|d| [d.join("sdl3").join("out"), d.join("local").join("native").join("sdl3").join("out")]));
    sdl::load(&folders)
}

fn read() -> Result<(), String> {
    let real = !NONE_READ.load(Relaxed);
    let mappings = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("gamecontrollerdb.txt")));
    let mut pads = match library().and_then(|s| Ok((s, Pads::start(s, real, mappings.as_deref())?))) {
        Ok((s, p)) => {
            crate::info!("controllers: SDL {}.{}.{}", s.version.0, s.version.1, s.version.2);
            Some((s, p))
        }
        Err(e) => {
            crate::warn!("controllers: only Xbox controllers work now, by {} ({e})", xinput::library().unwrap_or("nothing"));
            None
        }
    };
    let mut slots = xinput::Slots::default();
    let mut unreal: Vec<Unreal> = Vec::new();
    let mut chosen = 0;
    loop {
        if let Some((s, _)) = &pads {
            for o in ORDERS.lock().drain(..) {
                obey(s, o, &mut unreal, &mut chosen);
            }
            for (i, u) in unreal.iter_mut().enumerate() {
                if u.until.is_some_and(|t| Instant::now() >= t) {
                    u.pad.set(&State::default());
                    u.until = None;
                }
                u.pad.told().iter().for_each(|t| crate::info!("controllers: the test controller {} is told: {t}", i + 1));
            }
        }
        let mut now: Vec<(u32, Info, State)> = Vec::new();
        if let Some((_, p)) = pads.as_mut() {
            p.poll();
            now.extend(p.each().map(|(i, s)| (i.id, i.clone(), *s)));
        }
        if real && !now.iter().any(|n| matches!(n.1.kind, Kind::Xbox | Kind::Other)) {
            let info = |i: u32| Info { id: WINDOWS | i, name: format!("XInput slot {}", i + 1), kind: Kind::Xbox, vendor: 0, product: 0, touch: false, motion: false };
            now.extend(slots.read().map(|(i, s)| (WINDOWS | i, info(i), s)));
        }
        see(&now);
        let want = SHAKE.load(Relaxed);
        let had = SHAKEN.load(Relaxed);
        if want != had {
            let shake = |id: u32, strong: u16, weak: u16, pads: &mut Option<(&'static sdl::Sdl, Pads)>| match pads {
                _ if id & WINDOWS != 0 => xinput::vibrate(id & !WINDOWS, strong, weak),
                Some((_, p)) => p.vibrate_to(id, strong, weak),
                None => {}
            };
            if had >> 32 != want >> 32 && had as u32 != 0 {
                shake((had >> 32) as u32, 0, 0, &mut pads);
            }
            shake((want >> 32) as u32, (want >> 16) as u16, want as u16, &mut pads);
            SHAKEN.store(want, Relaxed);
        }
        std::thread::sleep(Duration::from_millis(if now.is_empty() { 40 } else { 1 }));
    }
}

/// Puts down what was read. (A controller keeps its place as long as it is there.)
fn see(now: &[(u32, Info, State)]) {
    let mut l = SEEN.lock();
    for s in l.iter_mut() {
        if s.as_ref().is_some_and(|s| !now.iter().any(|n| n.0 == s.id)) {
            *s = None;
        }
    }
    for (id, info, state) in now {
        let place = l.iter().position(|s| s.as_ref().is_some_and(|s| s.id == *id)).or_else(|| l.iter().position(|s| s.is_none()));
        let Some(i) = place else { continue };
        let s = l[i].get_or_insert_with(|| Seen {
            id: *id,
            name: if info.vendor == 0 { info.name.clone() } else { format!("{} ({:04x}:{:04x})", info.name, info.vendor, info.product) },
            kind: info.kind,
            state: *state,
            down: 0,
            tapped: 0,
            fixed: 0,
            before: 0,
            stale: 0,
        });
        let down = inputs(state);
        s.tapped |= down & !s.down;
        (s.state, s.down) = (*state, down);
    }
}

/// A controller's state as the game's pad has it: `down` are its inputs, of which `fixed` do what they do at first.
fn as_pad(s: &State, down: u32, fixed: u32, b: &Bindings) -> PadState {
    let stick = |v: i16| ((v as i32 + 32768) >> 8) as u8;
    let mut st = PadState { buttons: 0, lx: stick(s.sticks[0]), ly: stick(s.sticks[1]), rx: stick(s.sticks[2]), ry: stick(s.sticks[3]), l2: 0, r2: 0 };
    for (name, first) in BUTTONS {
        let Some(Control::Button(bit)) = CONTROLS.iter().find(|c| c.name == *name).map(|c| c.control) else { continue };
        let of = |l: &[u8]| l.iter().fold(0u32, |m, i| m | 1 << i);
        let (own, first) = (of(b.pad(name)), of(&tlg_config::bindings::pad_inputs(first).unwrap_or_default()));
        let on = down & !fixed & own | down & fixed & first;
        if on != 0 {
            st.buttons |= bit;
        }
        // How far it is pulled, for the two that have a way to go.
        let way = match *name {
            "l2" => &mut st.l2,
            "r2" => &mut st.r2,
            _ => continue,
        };
        let pulled = |i: usize| if (own & !fixed | first & fixed) >> (LT + i) & 1 != 0 { (s.triggers[i] as i32 * 255 / 32767) as u8 } else { 0 };
        *way = pulled(0).max(pulled(1)).max(if on & !(3 << LT) != 0 { 255 } else { 0 });
    }
    st
}

static CHOICE: Mutex<Choice> = Mutex::new(Choice::new());

fn style_of(k: Kind) -> Style {
    match k {
        Kind::PlayStation => Style::PlayStation,
        Kind::Nintendo => Style::Nintendo,
        _ => Style::Xbox,
    }
}

/// What the controllers give now: read at the game's pad reads.
pub fn read_all() -> PadState {
    start();
    let now = crate::log::elapsed_ms();
    let menu = crate::title_patches::in_menu() == Some(true) || crate::pc_menu::is_open();
    // (While another program's window is in front its controller is that one's: nothing of it reaches the game, not even afterwards.)
    let away = crate::window::is_away();
    let bindings = crate::input::bindings();
    let mut states = [None; PADS];
    let mut kinds = [None; PADS];
    let mut said: Vec<(usize, String)> = Vec::new();
    for (i, s) in SEEN.lock().iter_mut().enumerate() {
        let Some(s) = s else { continue };
        let down = s.counts(away);
        s.fixed = s.fixed & s.down | if menu { down & !s.before } else { 0 };
        s.before = s.down;
        let rest = State::default();
        states[i] = Some((as_pad(if away { &rest } else { &s.state }, down, s.fixed, bindings), matches!(s.kind, Kind::Xbox | Kind::Other)));
        kinds[i] = Some((s.kind, s.id));
        said.push((i, s.name.clone()));
    }
    let r = CHOICE.lock().read(now, &states);
    for c in &r.changes {
        // (Two pads used in turn would fill the log.)
        static SAID: AtomicU32 = AtomicU32::new(0);
        let name = |i: usize| said.iter().find(|s| s.0 == i).map_or("one".to_string(), |s| s.1.clone());
        match *c {
            Change::Came(i) => crate::info!("controllers: {} connected ({:?})", name(i), kinds[i].map_or(Kind::Other, |k| k.0)),
            Change::Went(i) => crate::info!("controllers: number {} disconnected", i + 1),
            Change::InUse(i) if SAID.fetch_add(1, Relaxed) < 40 => crate::info!("controllers: {} is in use", name(i)),
            Change::InUse(_) => {}
        }
    }
    static USED: Mutex<f64> = Mutex::new(f64::NEG_INFINITY);
    if let Some(k) = r.used.and_then(|i| kinds[i]) {
        *USED.lock() = now;
        crate::pc_prompts::used(style_of(k.0));
    }
    // (A pad on the desk stays still while keys and mouse are used.)
    let in_hand = crate::pc_prompts::last_used() != Style::Keyboard || now - *USED.lock() < 10_000.0;
    let to = r.vibrate.filter(|_| in_hand).and_then(|i| kinds[i]).map(|k| k.1);
    TO.store(to.map_or(0, |id| id as u64 + 1), Relaxed);
    shake();
    r.state
}

/// Who has the vibration (its number and one, 0: nobody), and what the game wants of it: its large and small motor.
static TO: AtomicU64 = AtomicU64::new(0);
static WANTED: AtomicU32 = AtomicU32::new(0);

pub fn vibrate(large: u8, small: u8) {
    WANTED.store((large as u32) << 8 | small as u32, Relaxed);
    shake();
}
fn shake() {
    let (to, want) = (TO.load(Relaxed), WANTED.load(Relaxed));
    let s = strength();
    let motor = |v: u32| (v * 257 * s / 100) as u64;
    SHAKE.store(if to == 0 { SHAKE.load(Relaxed) & !0xFFFF_FFFF } else { (to - 1) << 32 | motor(want >> 8) << 16 | motor(want & 0xFF) }, Relaxed);
}

/// How strongly it is to vibrate, in hundredths of what the game asks for (u32::MAX: not asked yet).
static STRENGTH: AtomicU32 = AtomicU32::new(u32::MAX);
pub fn set_strength(v: &str) {
    STRENGTH.store(v.parse().unwrap_or(100).min(100), Relaxed);
}
fn strength() -> u32 {
    if STRENGTH.load(Relaxed) == u32::MAX {
        set_strength(&crate::pc_settings::get("vibration"));
    }
    STRENGTH.load(Relaxed)
}

/// No controller keeps vibrating when the port ends or rests.
pub fn quiet() {
    let want = SHAKE.load(Relaxed) & !0xFFFF_FFFF;
    SHAKE.store(want, Relaxed);
    let until = Instant::now() + Duration::from_millis(30);
    while RUNS.load(Relaxed) && SHAKEN.load(Relaxed) != want && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(1));
    }
}

// ---- A button being chosen (the pages of the game's own menu) ------------------------------------------------------------------------------------------

/// The inputs of all controllers that were down when the choice began or since then: only what is pressed anew counts.
static HELD: Mutex<Option<u32>> = Mutex::new(None);
pub fn catch(on: bool) {
    *HELD.lock() = on.then(|| SEEN.lock().iter().flatten().fold(0, |m, s| m | s.down));
}
/// The input pressed since, by its place in `PAD_NAMES`.
pub fn caught() -> Option<u8> {
    let mut held = HELD.lock();
    let h = held.as_mut()?;
    let mut hit = None;
    let mut down = 0;
    for s in SEEN.lock().iter_mut().flatten() {
        let now = s.down | std::mem::take(&mut s.tapped);
        down |= s.down;
        hit = hit.or((now & !*h != 0).then(|| (now & !*h).trailing_zeros() as u8));
    }
    *h &= down;
    hit
}
/// Whose buttons the one used last has, for their names.
pub fn is_sony() -> bool {
    matches!(crate::pc_prompts::pads_style(), Style::PlayStation)
}

// ---- Controllers that aren't there, for tests ------------------------------------------------------------------------------------------------------------

struct Unreal {
    pad: Virtual,
    until: Option<Instant>,
}
enum Order {
    Plug(Kind),
    Use(usize),
    Press(State, Option<Duration>),
    Unplug,
}
static ORDERS: Mutex<Vec<Order>> = Mutex::new(Vec::new());

fn obey(s: &'static sdl::Sdl, o: Order, l: &mut Vec<Unreal>, chosen: &mut usize) {
    match o {
        Order::Plug(k) => match Virtual::new(s, k) {
            Ok(pad) => {
                l.push(Unreal { pad, until: None });
                *chosen = l.len() - 1;
            }
            Err(e) => crate::warn!("controllers: no test controller: {e}"),
        },
        Order::Use(n) => *chosen = n.min(l.len().saturating_sub(1)),
        Order::Press(state, time) => {
            if let Some(u) = l.get_mut(*chosen) {
                u.pad.set(&state);
                u.until = time.map(|t| Instant::now() + t);
            }
        }
        Order::Unplug => {
            if *chosen < l.len() {
                l.remove(*chosen);
            }
            *chosen = l.len().saturating_sub(1);
        }
    }
}

fn parse(text: &str) -> Result<State, String> {
    let mut s = State::default();
    for p in text.split('+') {
        let (name, value) = p.split_once('=').unwrap_or((p, ""));
        let numbers: Vec<f32> = value.split(',').filter_map(|v| v.parse().ok()).collect();
        let full = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0) as i16;
        match (name.to_ascii_lowercase().as_str(), &numbers[..]) {
            ("ls", &[x, y]) => (s.sticks[0], s.sticks[1]) = (full(x), full(y)),
            ("rs", &[x, y]) => (s.sticks[2], s.sticks[3]) = (full(x), full(y)),
            ("lt", v) => s.triggers[0] = full(v.first().copied().unwrap_or(1.0)),
            ("rt", v) => s.triggers[1] = full(v.first().copied().unwrap_or(1.0)),
            (n, &[]) => s.buttons |= PAD_NAMES.iter().position(|k| k.eq_ignore_ascii_case(n)).and_then(|i| BITS.get(i)).ok_or_else(|| format!("unknown input '{p}'"))?,
            _ => return Err(format!("'{p}'?")),
        }
    }
    Ok(s)
}

/// Control `pad ...`.
pub fn command(args: &[&str]) -> Result<(), String> {
    let o = match args {
        ["plug", kind] => Order::Plug(match *kind {
            "xbox" => Kind::Xbox,
            "playstation" => Kind::PlayStation,
            "nintendo" => Kind::Nintendo,
            _ => return Err("pad plug xbox|playstation|nintendo".into()),
        }),
        ["use", n] => Order::Use(n.parse::<usize>().map_err(|_| "pad use <number>")?.max(1) - 1),
        ["hold", what] => Order::Press(parse(what)?, None),
        ["press", what] => Order::Press(parse(what)?, Some(Duration::from_millis(150))),
        ["press", what, ms] => Order::Press(parse(what)?, Some(Duration::from_millis(ms.parse().map_err(|_| "pad press <inputs> <ms>")?))),
        ["rest"] => Order::Press(State::default(), None),
        ["unplug"] => Order::Unplug,
        _ => return Err("pad plug <kind> | use <number> | hold <inputs> | press <inputs> [<ms>] | rest | unplug".into()),
    };
    if !NONE_READ.load(Relaxed) {
        return Err("only in a test run".into());
    }
    run();
    ORDERS.lock().push(o);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::*;

    #[test]
    fn a_controllers_buttons_do_what_they_are_given() {
        let mut b = Bindings::default();
        let s = parse("A+Back+DpadUp+LS=0,-1+RS=1,1+RT=0.5+LB").unwrap();
        let all = inputs(&s);
        let p = as_pad(&s, all, 0, &b);
        assert_eq!(p.buttons, BTN_CROSS | BTN_TOUCHPAD | BTN_UP | BTN_L1 | BTN_R2);
        assert_eq!((p.lx, p.ly, p.rx, p.ry, p.l2, p.r2), (0x80, 0, 255, 255, 0, 127));
        assert_eq!(as_pad(&State::default(), 0, 0, &b), PadState::default(), "at rest");
        // Jump on A, throw on the right trigger, which pulls nothing then.
        b.set_pad("triangle", Some(0));
        b.set_pad("square", Some(21));
        let p = as_pad(&s, all, 0, &b);
        assert_eq!((p.buttons, p.r2), (BTN_TRIANGLE | BTN_SQUARE | BTN_TOUCHPAD | BTN_UP | BTN_L1, 0));
        // What was pressed in a menu does what it does at first until it is let go.
        assert_eq!(as_pad(&s, all, 1, &b).buttons, BTN_CROSS | BTN_SQUARE | BTN_TOUCHPAD | BTN_UP | BTN_L1);
        // A button for a trigger pulls it whole.
        b.set_pad("r2", Some(4));
        assert_eq!(as_pad(&s, all, 0, &b).r2, 255);
    }

    #[test]
    fn what_is_pressed_for_another_window_never_counts() {
        let mut s = Seen { id: 1, name: String::new(), kind: Kind::Xbox, state: State::default(), down: 1, tapped: 1, fixed: 0, before: 0, stale: 0 };
        assert_eq!(s.counts(false), 1);
        // Away: nothing, and what is still held on the way back waits until it was let go.
        (s.down, s.tapped) = (3, 2);
        assert_eq!((s.counts(true), s.counts(false)), (0, 0));
        (s.down, s.tapped) = (1, 0);
        assert_eq!(s.counts(false), 0);
        s.down = 0;
        assert_eq!(s.counts(false), 0);
        (s.down, s.tapped) = (1, 1);
        assert_eq!(s.counts(false), 1);
    }

    #[test]
    fn inputs_by_name() {
        assert!(parse("Jump").is_err() && parse("LS=1").is_err());
        let s = parse("Touchpad+Paddle4+LT").unwrap();
        assert_eq!(inputs(&s), 1 << 14 | 1 << 19 | 1 << 20);
    }
}
