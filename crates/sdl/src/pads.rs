//! Controllers: Xbox, DualShock and DualSense, Nintendo's, the Steam Deck's own and whatever else SDL knows, by cable and Bluetooth, found while the game runs. Their
//! state is asked for (`Pads::poll`), on one thread of the caller's choice.

use super::{P, Sdl, text};
use std::ffi::{c_char, c_int, c_void};
use std::time::{Duration, Instant};

const JOYSTICKS: u32 = 0x200;
const GAMEPADS: u32 = 0x2000;

/// Buttons as bits, by where they sit and what an Xbox controller calls them.
pub mod button {
    pub const A: u32 = 1 << 0;
    pub const B: u32 = 1 << 1;
    pub const X: u32 = 1 << 2;
    pub const Y: u32 = 1 << 3;
    /// View; Share or Create on a PlayStation controller.
    pub const BACK: u32 = 1 << 4;
    /// The maker's button.
    pub const GUIDE: u32 = 1 << 5;
    /// Menu; Options.
    pub const START: u32 = 1 << 6;
    pub const LS: u32 = 1 << 7;
    pub const RS: u32 = 1 << 8;
    pub const LB: u32 = 1 << 9;
    pub const RB: u32 = 1 << 10;
    pub const UP: u32 = 1 << 11;
    pub const DOWN: u32 = 1 << 12;
    pub const LEFT: u32 = 1 << 13;
    pub const RIGHT: u32 = 1 << 14;
    /// One more: the Xbox Series' Share, the DualSense's microphone, the Switch's Capture.
    pub const MISC: u32 = 1 << 15;
    /// Paddles on the back: the right and left upper ones, the right and left lower ones.
    pub const PADDLE1: u32 = 1 << 16;
    pub const PADDLE2: u32 = 1 << 17;
    pub const PADDLE3: u32 = 1 << 18;
    pub const PADDLE4: u32 = 1 << 19;
    /// The touch surface pressed down.
    pub const TOUCHPAD: u32 = 1 << 20;
}
const BUTTONS: c_int = 21;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct State {
    /// `button::*`
    pub buttons: u32,
    /// Left and right stick, each to the right and down: -32768 to 32767.
    pub sticks: [i16; 4],
    /// Left and right trigger: 0 to 32767.
    pub triggers: [i16; 2],
    /// Up to two fingers on the touch surface, from its left upper corner (0, 0) to its right lower one (1, 1).
    pub touch: [Option<(f32, f32)>; 2],
    /// How it is held and turned, if it can tell: acceleration with gravity in m/s² and turning in rad/s, about the axes to the right, up and towards the player.
    pub motion: Option<([f32; 3], [f32; 3])>,
}

impl State {
    /// Whether somebody is using it: a button, a trigger, or a stick far from the middle.
    pub fn used(&self) -> bool {
        self.buttons != 0 || self.triggers.iter().any(|t| *t > 3800) || self.sticks.iter().any(|s| s.unsigned_abs() > 12000)
    }
}

/// Whose buttons it has (for the pictures a game shows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Xbox,
    PlayStation,
    Nintendo,
    Other,
}

#[derive(Clone, Debug)]
pub struct Info {
    /// SDL's number for it, as long as it is there.
    pub id: u32,
    pub name: String,
    pub kind: Kind,
    pub vendor: u16,
    pub product: u16,
    pub touch: bool,
    pub motion: bool,
}

struct Open {
    id: u32,
    raw: P,
    info: Info,
    state: State,
    /// The vibration it was last told: strong and weak motor.
    shakes: (u16, u16),
}

/// The controllers in use. (Its functions on one thread.)
pub struct Pads {
    sdl: &'static Sdl,
    open: Vec<Open>,
    looked: Option<Instant>,
    want: (u16, u16),
    /// The one used last: it vibrates.
    last: u32,
    /// Who vibrates is said by the caller (`vibrate_to`).
    said: bool,
}
unsafe impl Send for Pads {}

/// How often new ones are looked for.
const LOOK: Duration = Duration::from_millis(250);

impl Pads {
    /// `real`: reads those connected; without it none of them is touched and only virtual ones exist (tests on a PC somebody is using). `mappings`: a file with
    /// more controllers in SDL's own format (the community's list), if it is there.
    pub fn start(sdl: &'static Sdl, real: bool, mappings: Option<&std::path::Path>) -> Result<Pads, String> {
        sdl.hint("SDL_AUTO_UPDATE_JOYSTICKS", "0"); // (asked by `poll` alone, not by whoever waits for the window's events)
        if !real {
            for h in ["SDL_JOYSTICK_HIDAPI", "SDL_XINPUT_ENABLED", "SDL_JOYSTICK_RAWINPUT", "SDL_JOYSTICK_DIRECTINPUT", "SDL_JOYSTICK_WGI", "SDL_JOYSTICK_GAMEINPUT"] {
                sdl.hint(h, "0");
            }
            sdl.hint("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1");
        }
        sdl.start(JOYSTICKS | GAMEPADS)?;
        // SAFETY: started; asked for, not told.
        unsafe {
            (sdl.api.SetGamepadEventsEnabled)(false);
            (sdl.api.SetJoystickEventsEnabled)(false);
        }
        if let Some(f) = mappings.filter(|f| f.is_file()).and_then(|f| f.to_str()) {
            let f = super::c(f);
            // SAFETY: a path ending in 0.
            unsafe { (sdl.api.AddGamepadMappingsFromFile)(f.as_ptr()) };
        }
        Ok(Pads { sdl, open: Vec::new(), looked: None, want: (0, 0), last: 0, said: false })
    }

    fn look(&mut self) -> bool {
        let a = &self.sdl.api;
        let mut changed = false;
        // SAFETY: the controllers opened here, closed once.
        unsafe {
            self.open.retain(|p| {
                let there = (a.GamepadConnected)(p.raw);
                if !there {
                    (a.CloseGamepad)(p.raw);
                    changed = true;
                }
                there
            });
            let mut n = 0;
            let l = (a.GetGamepads)(&mut n);
            for id in self.sdl.list(l, n) {
                if self.open.iter().any(|p| p.id == id) {
                    continue;
                }
                let raw = (a.OpenGamepad)(id);
                if raw.is_null() {
                    continue;
                }
                let kind = match (a.GetGamepadType)(raw) {
                    2 | 3 => Kind::Xbox,
                    4..=6 => Kind::PlayStation,
                    7..=11 => Kind::Nintendo,
                    _ => Kind::Other,
                };
                let motion = (a.GamepadHasSensor)(raw, ACCELERATION) && (a.GamepadHasSensor)(raw, TURNING);
                let info = Info { id, name: text((a.GetGamepadName)(raw)), kind, vendor: (a.GetGamepadVendor)(raw), product: (a.GetGamepadProduct)(raw), touch: (a.GetNumGamepadTouchpads)(raw) > 0, motion };
                self.open.push(Open { id, raw, info, state: State::default(), shakes: (0, 0) });
                changed = true;
            }
        }
        changed
    }

    /// Reads them all, and looks for new ones now and then. True when one came or went.
    pub fn poll(&mut self) -> bool {
        let a = &self.sdl.api;
        // SAFETY: the controllers opened here.
        unsafe { (a.UpdateGamepads)() };
        let changed = if self.looked.is_none_or(|t| t.elapsed() >= LOOK) {
            self.looked = Some(Instant::now());
            self.look()
        } else {
            false
        };
        let a = &self.sdl.api;
        for p in &mut self.open {
            let mut s = State::default();
            // SAFETY: as above.
            unsafe {
                for b in 0..BUTTONS {
                    s.buttons |= ((a.GetGamepadButton)(p.raw, b) as u32) << b;
                }
                for (i, v) in s.sticks.iter_mut().enumerate() {
                    *v = (a.GetGamepadAxis)(p.raw, i as c_int);
                }
                for (i, v) in s.triggers.iter_mut().enumerate() {
                    *v = (a.GetGamepadAxis)(p.raw, 4 + i as c_int).max(0);
                }
                if p.info.touch {
                    for (i, v) in s.touch.iter_mut().enumerate() {
                        let (mut down, mut x, mut y, mut hard) = (false, 0.0, 0.0, 0.0);
                        if (a.GetGamepadTouchpadFinger)(p.raw, 0, i as c_int, &mut down, &mut x, &mut y, &mut hard) && down {
                            *v = Some((x, y));
                        }
                    }
                }
                if p.info.motion {
                    let (mut acceleration, mut turning) = ([0f32; 3], [0f32; 3]);
                    if (a.GetGamepadSensorData)(p.raw, ACCELERATION, acceleration.as_mut_ptr(), 3) && (a.GetGamepadSensorData)(p.raw, TURNING, turning.as_mut_ptr(), 3) && acceleration != [0.0; 3] {
                        s.motion = Some((acceleration, turning));
                    }
                }
            }
            if s.used() && s != p.state && !self.said {
                self.last = p.id;
            }
            p.state = s;
        }
        self.shake();
        changed
    }

    /// The controllers there are, with their state as last read.
    pub fn each(&self) -> impl Iterator<Item = (&Info, &State)> {
        self.open.iter().map(|p| (&p.info, &p.state))
    }

    /// The one used last.
    pub fn last(&self) -> Option<&Info> {
        self.open.iter().find(|p| p.id == self.last).map(|p| &p.info)
    }

    /// How a controller is held and turned is read from now on, or no longer. (It costs a wireless one power, so only for a game that asks.)
    pub fn motion(&mut self, on: bool) {
        for p in self.open.iter().filter(|p| p.info.motion) {
            for s in [ACCELERATION, TURNING] {
                // SAFETY: a controller opened here.
                unsafe { (self.sdl.api.SetGamepadSensorEnabled)(p.raw, s, on) };
            }
        }
    }

    /// The vibration from now until told otherwise: the strong (low) and the weak (high) motor. The controller used last gets it, the others rest.
    pub fn vibrate(&mut self, strong: u16, weak: u16) {
        self.want = (strong, weak);
        self.shake();
    }

    /// The same for one the caller names (`Info::id`), from then on whoever is used.
    pub fn vibrate_to(&mut self, id: u32, strong: u16, weak: u16) {
        (self.last, self.said, self.want) = (id, true, (strong, weak));
        self.shake();
    }

    fn shake(&mut self) {
        let one = self.said || self.open.iter().any(|p| p.id == self.last);
        for p in &mut self.open {
            let want = if p.id == self.last || !one { self.want } else { (0, 0) };
            if std::mem::replace(&mut p.shakes, want) != want {
                // SAFETY: a controller opened here. (0: until told otherwise; SDL says it again in time for those that stop by themselves.)
                unsafe { (self.sdl.api.RumbleGamepad)(p.raw, want.0, want.1, 0) };
            }
        }
    }

    /// The colour of its light, for those that have one.
    pub fn light(&self, red: u8, green: u8, blue: u8) {
        for p in &self.open {
            // SAFETY: a controller opened here.
            unsafe { (self.sdl.api.SetGamepadLED)(p.raw, red, green, blue) };
        }
    }
}

impl Drop for Pads {
    fn drop(&mut self) {
        for p in &self.open {
            // SAFETY: opened here, closed once; a motor still running is stopped first.
            unsafe {
                (self.sdl.api.RumbleGamepad)(p.raw, 0, 0, 0);
                (self.sdl.api.CloseGamepad)(p.raw);
            }
        }
    }
}

const ACCELERATION: c_int = 1;
const TURNING: c_int = 2;

/// SDL_VirtualJoystickDesc.
#[repr(C)]
pub(crate) struct RawVirtual {
    version: u32,
    kind: u16,
    _padding: u16,
    vendor: u16,
    product: u16,
    axes: u16,
    buttons: u16,
    balls: u16,
    hats: u16,
    touchpads: u16,
    sensors: u16,
    _padding2: [u16; 2],
    button_mask: u32,
    axis_mask: u32,
    name: *const c_char,
    touchpad_list: *const [u16; 4],
    sensor_list: *const (c_int, f32),
    user: *mut c_void,
    update: usize,
    set_player: usize,
    rumble: Option<unsafe extern "C" fn(*mut c_void, u16, u16) -> bool>,
    rumble_triggers: usize,
    set_light: Option<unsafe extern "C" fn(*mut c_void, u8, u8, u8) -> bool>,
    send_effect: usize,
    enable_sensors: Option<unsafe extern "C" fn(*mut c_void, bool) -> bool>,
    cleanup: usize,
}

/// A controller that isn't there, for tests: it comes, is used and goes as a real one, through all of SDL's way but the hardware's.
pub struct Virtual {
    sdl: &'static Sdl,
    id: u32,
    raw: P,
    _told: Box<std::sync::Mutex<Vec<String>>>,
}
unsafe impl Send for Virtual {}

unsafe extern "C" fn shaken(user: *mut c_void, strong: u16, weak: u16) -> bool {
    unsafe { tell(user, format!("vibration {strong} {weak}")) }
}
unsafe extern "C" fn lit(user: *mut c_void, r: u8, g: u8, b: u8) -> bool {
    unsafe { tell(user, format!("light {r} {g} {b}")) }
}
unsafe extern "C" fn sensed(user: *mut c_void, on: bool) -> bool {
    unsafe { tell(user, format!("motion {}", if on { "on" } else { "off" })) }
}
unsafe fn tell(user: *mut c_void, what: String) -> bool {
    // SAFETY: the list of the controller this was given with, which lives as long as it.
    let l = unsafe { &*(user as *const std::sync::Mutex<Vec<String>>) };
    l.lock().unwrap_or_else(|e| e.into_inner()).push(what);
    true
}

impl Virtual {
    /// An Xbox Series controller, a DualSense or a Switch Pro Controller. (After `Pads::start`.)
    pub fn new(sdl: &'static Sdl, kind: Kind) -> Result<Virtual, String> {
        let (vendor, product, name) = match kind {
            Kind::PlayStation => (0x054C, 0x0CE6, "DualSense Wireless Controller"),
            Kind::Nintendo => (0x057E, 0x2009, "Nintendo Switch Pro Controller"),
            _ => (0x045E, 0x0B12, "Xbox Series X Controller"),
        };
        let (name, told) = (super::c(name), Box::new(std::sync::Mutex::new(Vec::new())));
        let sony = kind == Kind::PlayStation;
        let (touch, sensors) = ([2u16, 0, 0, 0], [(ACCELERATION, 0f32), (TURNING, 0f32)]);
        let buttons = if sony { BUTTONS } else { BUTTONS - 1 };
        let d = RawVirtual {
            version: std::mem::size_of::<RawVirtual>() as u32,
            kind: 1,
            _padding: 0,
            vendor,
            product,
            axes: 6,
            buttons: buttons as u16,
            balls: 0,
            hats: 0,
            touchpads: sony as u16,
            sensors: if sony { 2 } else { 0 },
            _padding2: [0; 2],
            button_mask: (1 << buttons) - 1,
            axis_mask: 0x3F,
            name: name.as_ptr(),
            touchpad_list: &touch,
            sensor_list: sensors.as_ptr(),
            user: &*told as *const _ as *mut c_void,
            update: 0,
            set_player: 0,
            rumble: Some(shaken),
            rumble_triggers: 0,
            set_light: Some(lit),
            send_effect: 0,
            enable_sensors: Some(sensed),
            cleanup: 0,
        };
        // SAFETY: the description with everything it points to, which SDL copies; the list of what it is told lives on in `told`.
        unsafe {
            let id = (sdl.api.AttachVirtualJoystick)(&d);
            if id == 0 {
                return Err(sdl.error());
            }
            let raw = (sdl.api.OpenJoystick)(id);
            if raw.is_null() {
                return Err(sdl.error());
            }
            Ok(Virtual { sdl, id, raw, _told: told })
        }
    }
    /// What is pressed and pushed from now on.
    pub fn set(&self, s: &State) {
        let a = &self.sdl.api;
        // SAFETY: the controller made here.
        unsafe {
            for b in 0..BUTTONS {
                (a.SetJoystickVirtualButton)(self.raw, b, s.buttons & (1 << b) != 0);
            }
            for (i, v) in s.sticks.iter().enumerate() {
                (a.SetJoystickVirtualAxis)(self.raw, i as c_int, *v);
            }
            // (A trigger's axis goes all the way: let go it is at its lowest.)
            for (i, v) in s.triggers.iter().enumerate() {
                (a.SetJoystickVirtualAxis)(self.raw, 4 + i as c_int, (*v as i32 * 2 - 32768).clamp(-32768, 32767) as i16);
            }
            for (i, t) in s.touch.iter().enumerate() {
                let (x, y) = t.unwrap_or((0.0, 0.0));
                (a.SetJoystickVirtualTouchpad)(self.raw, 0, i as c_int, t.is_some(), x, y, t.is_some() as u8 as f32);
            }
            if let Some((acceleration, turning)) = s.motion {
                (a.SendJoystickVirtualSensorData)(self.raw, ACCELERATION, 0, acceleration.as_ptr(), 3);
                (a.SendJoystickVirtualSensorData)(self.raw, TURNING, 0, turning.as_ptr(), 3);
            }
        }
    }
    /// What it has been told since the last time: vibration, light, motion.
    pub fn told(&self) -> Vec<String> {
        std::mem::take(&mut *self._told.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

impl Drop for Virtual {
    fn drop(&mut self) {
        // SAFETY: made here, gone once.
        unsafe {
            (self.sdl.api.CloseJoystick)(self.raw);
            (self.sdl.api.DetachVirtualJoystick)(self.id);
        }
    }
}
