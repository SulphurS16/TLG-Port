//! Reading the controllers for `pads`, which decides what counts: XInput's
//! four slots, the DualShock 4 and DualSense pads of `padhid`, vibration,
//! and the log's lines about what is connected.
//!
//! XInput is loaded while the port runs (the newest version there is, beside
//! the program or Windows' own), so the port starts without it too. The game
//! thread reads only the slots that hold a pad. A thread of its own asks the
//! empty ones once a second - that can take milliseconds - and looks for
//! PlayStation pads. Headless runs read no controller at all, a test sets
//! their states (`fake`, the control command `fakepad`).

use crate::input::PadState;
use crate::pads::{Change, HID, PADS, Pads, XINPUT};
use crate::pc_prompts::Style;
use parking_lot::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Duration;
use windows_sys::Win32::Foundation::ERROR_DEVICE_NOT_CONNECTED;
use windows_sys::Win32::UI::Input::XboxController::{XINPUT_CAPABILITIES, XINPUT_STATE, XINPUT_VIBRATION};

/// No controller of this PC is read (headless runs).
pub static NONE_READ: AtomicBool = AtomicBool::new(false);

struct XInput {
    dll: &'static str,
    get: unsafe extern "system" fn(u32, *mut XINPUT_STATE) -> u32,
    set: unsafe extern "system" fn(u32, *const XINPUT_VIBRATION) -> u32,
    caps: Option<unsafe extern "system" fn(u32, u32, *mut XINPUT_CAPABILITIES) -> u32>,
}

fn xinput() -> Option<&'static XInput> {
    static X: OnceLock<Option<XInput>> = OnceLock::new();
    X.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        for dll in ["xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"] {
            let name: Vec<u16> = dll.encode_utf16().chain([0]).collect();
            // SAFETY: a library name, and functions by their documented
            // names and types.
            unsafe {
                let m = LoadLibraryW(name.as_ptr());
                if m.is_null() {
                    continue;
                }
                let (Some(get), Some(set)) = (GetProcAddress(m, c"XInputGetState".as_ptr().cast()), GetProcAddress(m, c"XInputSetState".as_ptr().cast())) else { continue };
                let caps = GetProcAddress(m, c"XInputGetCapabilities".as_ptr().cast());
                return Some(XInput { dll, get: std::mem::transmute(get), set: std::mem::transmute(set), caps: caps.map(|c| std::mem::transmute(c)) });
            }
        }
        None
    })
    .as_ref()
}

/// The XInput slots that hold a controller: its last state, and when it was
/// read (ms).
static HELD: Mutex<[Option<(PadState, f64)>; XINPUT]> = Mutex::new([None; XINPUT]);

/// What a slot's holder gives after a read: None once Windows says it is
/// gone. Any other error is no news, for a second the last state stands.
fn after_read(held: (PadState, f64), read: Result<PadState, u32>, now: f64) -> Option<(PadState, f64)> {
    match read {
        Ok(s) => Some((s, now)),
        Err(e) => (e != ERROR_DEVICE_NOT_CONNECTED && now - held.1 < 1000.0).then_some(held),
    }
}

fn axis(v: i16, invert: bool) -> u8 {
    let f = (v as f32 + 32768.0) / 65535.0;
    let f = if invert { 1.0 - f } else { f };
    (f * 255.0).round().clamp(0.0, 255.0) as u8
}

/// An XInput state in the DualShock 4's terms.
fn from_xinput(s: &XINPUT_STATE) -> PadState {
    use crate::input::*;
    let g = &s.Gamepad;
    let map = [
        (0x0001, BTN_UP),
        (0x0002, BTN_DOWN),
        (0x0004, BTN_LEFT),
        (0x0008, BTN_RIGHT),
        (0x0010, BTN_OPTIONS),  // Start
        (0x0020, BTN_TOUCHPAD), // Back
        (0x0040, BTN_L3),
        (0x0080, BTN_R3),
        (0x0100, BTN_L1),
        (0x0200, BTN_R1),
        (0x1000, BTN_CROSS),
        (0x2000, BTN_CIRCLE),
        (0x4000, BTN_SQUARE),
        (0x8000, BTN_TRIANGLE),
    ];
    PadState {
        buttons: map.iter().filter(|(x, _)| g.wButtons & x != 0).fold(0, |b, (_, p)| b | p),
        lx: axis(g.sThumbLX, false),
        ly: axis(g.sThumbLY, true),
        rx: axis(g.sThumbRX, false),
        ry: axis(g.sThumbRY, true),
        l2: g.bLeftTrigger,
        r2: g.bRightTrigger,
    }
}

/// A slot's state, or Windows' error.
fn slot(x: &XInput, i: usize) -> Result<PadState, u32> {
    // SAFETY: XInput's own function and structure.
    unsafe {
        let mut s: XINPUT_STATE = std::mem::zeroed();
        match (x.get)(i as u32, &mut s) {
            0 => Ok(from_xinput(&s)),
            e => Err(e),
        }
    }
}

/// What kind of XInput device is in a slot, for the log.
fn kind(i: usize) -> &'static str {
    let Some(caps) = xinput().and_then(|x| x.caps) else { return "controller" };
    // SAFETY: as `slot`.
    let sub = unsafe {
        let mut c: XINPUT_CAPABILITIES = std::mem::zeroed();
        if caps(i as u32, 0, &mut c) != 0 {
            return "controller";
        }
        c.SubType
    };
    match sub {
        1 => "gamepad",
        2 => "wheel",
        3 => "arcade stick",
        4 => "flight stick",
        5 => "dance pad",
        6 | 7 | 11 => "guitar",
        8 => "drum kit",
        0x13 => "arcade pad",
        _ => "controller",
    }
}

/// Starts the thread that finds controllers (once).
pub fn start() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::Relaxed) {
        return;
    }
    if NONE_READ.load(Ordering::Relaxed) {
        crate::info!("controllers: none read (a headless run)");
        return;
    }
    let find = || {
        crate::log::set_thread_name("controllers");
        match xinput() {
            Some(x) => crate::info!("controllers: XInput from {}", x.dll),
            None => crate::warn!("controllers: this PC has no XInput, only DUALSHOCK 4 and DualSense controllers work"),
        }
        loop {
            if let Some(x) = xinput() {
                for i in 0..XINPUT {
                    // (Asked without the lock: an empty slot can take a while.)
                    if HELD.lock()[i].is_none() {
                        if let Ok(s) = slot(x, i) {
                            HELD.lock()[i] = Some((s, crate::log::elapsed_ms()));
                        }
                    }
                }
            }
            crate::padhid::look();
            std::thread::sleep(Duration::from_secs(1));
        }
    };
    if let Err(e) = std::thread::Builder::new().name("controllers".into()).spawn(find) {
        crate::warn!("controllers: {e}");
    }
}

/// Tests: states set in place of the PC's controllers, by place as in
/// `pads` (the outer None: nothing set there).
static FAKE: Mutex<[Option<Option<PadState>>; PADS]> = Mutex::new([None; PADS]);

/// `fakepad <1-8> off | rest | <buttons and axes as for press>`: 1 to 4 are
/// XInput's slots, 5 to 8 PlayStation pads. The state stays until changed.
pub fn fake(place: &str, what: &str) -> Result<(), String> {
    let i = place.parse::<usize>().ok().filter(|n| (1..=PADS).contains(n)).ok_or("fakepad: expected 1 to 8")? - 1;
    let s = match what {
        "off" => None,
        "rest" | "" => Some(PadState::default()),
        names => Some(crate::input::named_state(names)?),
    };
    FAKE.lock()[i] = Some(s);
    Ok(())
}

fn states(now: f64) -> [Option<PadState>; PADS] {
    let mut v = [None; PADS];
    if !NONE_READ.load(Ordering::Relaxed) {
        if let Some(x) = xinput() {
            for (i, held) in HELD.lock().iter_mut().enumerate() {
                *held = held.and_then(|h| after_read(h, slot(x, i), now));
                v[i] = held.map(|h| h.0);
            }
        }
        v[XINPUT..].copy_from_slice(&crate::padhid::states());
    }
    for (s, f) in v.iter_mut().zip(FAKE.lock().iter()) {
        if let Some(f) = f {
            *s = *f;
        }
    }
    v
}

fn name(i: usize) -> String {
    let fake = FAKE.lock()[i].is_some();
    match i {
        _ if fake => format!("test controller {}", i + 1),
        i if i < XINPUT => format!("XInput {} in slot {}", kind(i), i + 1),
        i => crate::padhid::name(i - XINPUT),
    }
}

static PADS_NOW: Mutex<Pads> = Mutex::new(Pads::new());

/// What the controllers give now: read at the game's pad reads.
pub fn read() -> PadState {
    start();
    let now = crate::log::elapsed_ms();
    let r = PADS_NOW.lock().read(now, &states(now));
    for c in &r.changes {
        // (Two pads used in turn would fill the log.)
        static SAID: AtomicU32 = AtomicU32::new(0);
        match *c {
            Change::Came(i) => crate::info!("controllers: {} connected", name(i)),
            Change::Went(i) => crate::info!("controllers: {} disconnected", if i < XINPUT { format!("XInput slot {}", i + 1) } else { format!("PlayStation controller {}", i - XINPUT + 1) }),
            Change::InUse(i) if SAID.fetch_add(1, Ordering::Relaxed) < 40 => crate::info!("controllers: {} is in use", name(i)),
            Change::InUse(_) => {}
        }
    }
    static USED: Mutex<f64> = Mutex::new(f64::NEG_INFINITY);
    if let Some(i) = r.used {
        *USED.lock() = now;
        crate::pc_prompts::used(if i < XINPUT { Style::Xbox } else { Style::PlayStation });
    }
    // (A pad on the desk stays still while keys and mouse are used.)
    let in_hand = crate::pc_prompts::last_used() != Style::Keyboard || now - *USED.lock() < 10_000.0;
    vibrate_at(r.vibrate.filter(|_| in_hand), as_set(WANTED.load(Ordering::Relaxed)));
    r.state
}

/// The vibration the game wants now: its large and small motor.
static WANTED: AtomicU32 = AtomicU32::new(0);

pub fn vibrate(large: u8, small: u8) {
    let want = (large as u32) << 8 | small as u32;
    WANTED.store(want, Ordering::Relaxed);
    let to = SENT.lock().0;
    vibrate_at(to, as_set(want));
}

/// How strongly it is to vibrate, in hundredths of what the game asks for (u32::MAX: not asked yet).
static STRENGTH: AtomicU32 = AtomicU32::new(u32::MAX);
pub fn set_strength(v: &str) {
    STRENGTH.store(v.parse().unwrap_or(100).min(100), Ordering::Relaxed);
}
fn as_set(want: u32) -> u32 {
    if STRENGTH.load(Ordering::Relaxed) == u32::MAX {
        set_strength(&crate::pc_settings::get("vibration"));
    }
    let s = STRENGTH.load(Ordering::Relaxed);
    ((want >> 8) * s / 100) << 8 | (want & 0xFF) * s / 100
}

/// No controller keeps vibrating when the port ends.
pub fn quiet() {
    vibrate_at(None, 0);
}

/// The slot that has the vibration, and what it was sent.
static SENT: Mutex<(Option<usize>, u32)> = Mutex::new((None, 0));

/// Vibration to slot `to`, sent when it changes. The slot that had it stops.
fn vibrate_at(to: Option<usize>, want: u32) {
    let mut sent = SENT.lock();
    if *sent == (to, want) {
        return;
    }
    let send = |i: usize, v: u32| {
        if FAKE.lock()[i].is_some() {
            crate::info!("controllers: vibration {} {} to test controller {}", v >> 8, v & 0xFF, i + 1);
        } else if let Some(x) = xinput() {
            let v = XINPUT_VIBRATION { wLeftMotorSpeed: (v >> 8) as u16 * 257, wRightMotorSpeed: (v & 0xFF) as u16 * 257 };
            // SAFETY: as `slot`.
            unsafe { (x.set)(i as u32, &v) };
        }
    };
    let (had, was) = *sent;
    if let Some(old) = had.filter(|_| was != 0 && had != to) {
        send(old, 0);
    }
    // (A slot new to it needs no zero.)
    if let Some(i) = to.filter(|_| want != 0 || had == to) {
        send(i, want);
    }
    *sent = (to, want);
}

const _: () = assert!(HID == crate::padhid::MAX);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::*;

    #[test]
    fn xinput_states() {
        let mut s: XINPUT_STATE = unsafe { std::mem::zeroed() };
        // (Up is 0 on the PS4: turned round, the middle rounds to 127.)
        assert_eq!(from_xinput(&s), PadState { ly: 127, ry: 127, ..PadState::default() }, "at rest");
        s.Gamepad.wButtons = 0x1000 | 0x0010 | 0x0001;
        (s.Gamepad.sThumbLX, s.Gamepad.sThumbLY, s.Gamepad.sThumbRX, s.Gamepad.sThumbRY) = (32767, 32767, -32768, -32768);
        s.Gamepad.bRightTrigger = 200;
        let p = from_xinput(&s);
        assert_eq!(p.buttons, BTN_CROSS | BTN_OPTIONS | BTN_UP);
        assert_eq!((p.lx, p.ly, p.rx, p.ry, p.l2, p.r2), (255, 0, 0, 255, 0, 200));
    }

    /// Only "not connected" means gone at once, so that a read that fails
    /// does not drop what is held.
    #[test]
    fn a_failed_read_is_not_gone() {
        let run = (PadState { ly: 0, ..PadState::default() }, 5000.0);
        let next = PadState { ly: 10, ..PadState::default() };
        assert_eq!(after_read(run, Ok(next), 5016.0), Some((next, 5016.0)));
        assert_eq!(after_read(run, Err(ERROR_DEVICE_NOT_CONNECTED), 5016.0), None);
        assert_eq!(after_read(run, Err(31), 5016.0), Some(run));
        assert_eq!(after_read(run, Err(31), 6001.0), None);
    }

    /// The whole way on this PC, by hand (`--ignored --nocapture`): it finds
    /// and reads the controllers there are, so never in an automatic run.
    #[test]
    #[ignore]
    fn this_pcs_controllers() {
        start();
        for _ in 0..4 {
            std::thread::sleep(Duration::from_millis(600));
            let v = states(crate::log::elapsed_ms());
            println!("connected: {:?}, read: {:?}", (0..PADS).filter(|&i| v[i].is_some()).map(name).collect::<Vec<_>>(), read());
        }
    }

    /// This Windows' XInput loads with the functions the port uses.
    #[test]
    fn xinput_loads() {
        let x = xinput().expect("XInput");
        assert_eq!(x.dll, "xinput1_4.dll");
        assert!(x.caps.is_some());
    }
}
