//! Xbox controllers by Windows' own way (XInput), for when SDL shows none: its library is missing, or a driver keeps the controller from it. Until 0.8.3 this was the only way for them.
//!
//! XInput is loaded while the port runs (the newest version there is, beside the program or Windows' own), so the port starts without it too. The empty ones of its four slots are asked once a second:
//! that can take milliseconds.

use sdl::pads::{State, button};
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::ERROR_DEVICE_NOT_CONNECTED;
use windows_sys::Win32::UI::Input::XboxController::{XINPUT_STATE, XINPUT_VIBRATION};

struct XInput {
    dll: &'static str,
    get: unsafe extern "system" fn(u32, *mut XINPUT_STATE) -> u32,
    set: unsafe extern "system" fn(u32, *const XINPUT_VIBRATION) -> u32,
}

fn xinput() -> Option<&'static XInput> {
    static X: OnceLock<Option<XInput>> = OnceLock::new();
    X.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        for dll in ["xinput1_4.dll", "xinput1_3.dll", "xinput9_1_0.dll"] {
            let name: Vec<u16> = dll.encode_utf16().chain([0]).collect();
            // SAFETY: a library name, and functions by their documented names and types.
            unsafe {
                let m = LoadLibraryW(name.as_ptr());
                if m.is_null() {
                    continue;
                }
                let (Some(get), Some(set)) = (GetProcAddress(m, c"XInputGetState".as_ptr().cast()), GetProcAddress(m, c"XInputSetState".as_ptr().cast())) else { continue };
                return Some(XInput { dll, get: std::mem::transmute(get), set: std::mem::transmute(set) });
            }
        }
        None
    })
    .as_ref()
}
/// Which library that is.
pub fn library() -> Option<&'static str> {
    xinput().map(|x| x.dll)
}

/// An XInput state in SDL's terms.
fn of(s: &XINPUT_STATE) -> State {
    let g = &s.Gamepad;
    let map = [
        (0x0001, button::UP),
        (0x0002, button::DOWN),
        (0x0004, button::LEFT),
        (0x0008, button::RIGHT),
        (0x0010, button::START),
        (0x0020, button::BACK),
        (0x0040, button::LS),
        (0x0080, button::RS),
        (0x0100, button::LB),
        (0x0200, button::RB),
        (0x1000, button::A),
        (0x2000, button::B),
        (0x4000, button::X),
        (0x8000, button::Y),
    ];
    // (Up is up there, down is more here.)
    let down = |v: i16| (-(v as i32) - 1).clamp(-32768, 32767) as i16;
    State {
        buttons: map.iter().filter(|(x, _)| g.wButtons & x != 0).fold(0, |b, (_, p)| b | p),
        sticks: [g.sThumbLX, down(g.sThumbLY), g.sThumbRX, down(g.sThumbRY)],
        triggers: [g.bLeftTrigger, g.bRightTrigger].map(|t| (t as i32 * 32767 / 255) as i16),
        ..Default::default()
    }
}

/// The four slots: the last state of those that hold a controller, and when it was read.
#[derive(Default)]
pub struct Slots {
    held: [Option<(State, Instant)>; 4],
    asked: Option<Instant>,
}

/// What a slot's holder gives after a read: None once Windows says it is gone. Any other error is no news, for a second the last state stands.
fn after(held: (State, Instant), read: Result<State, u32>, now: Instant) -> Option<(State, Instant)> {
    match read {
        Ok(s) => Some((s, now)),
        Err(e) => (e != ERROR_DEVICE_NOT_CONNECTED && now - held.1 < Duration::from_secs(1)).then_some(held),
    }
}

impl Slots {
    /// Those that are there now, by their slot.
    pub fn read(&mut self) -> impl Iterator<Item = (u32, State)> + '_ {
        let now = Instant::now();
        let ask = self.asked.is_none_or(|t| now - t >= Duration::from_secs(1));
        if ask {
            self.asked = Some(now);
        }
        let x = xinput();
        for (i, h) in self.held.iter_mut().enumerate() {
            let Some(x) = x.filter(|_| h.is_some() || ask) else { continue };
            // SAFETY: XInput's own function and structure.
            let read = unsafe {
                let mut s: XINPUT_STATE = std::mem::zeroed();
                match (x.get)(i as u32, &mut s) {
                    0 => Ok(of(&s)),
                    e => Err(e),
                }
            };
            *h = match *h {
                Some(h) => after(h, read, now),
                None => read.ok().map(|s| (s, now)),
            };
        }
        self.held.iter().enumerate().filter_map(|(i, h)| Some((i as u32, h.as_ref()?.0)))
    }
}

/// The vibration of a slot's controller, each motor 0 to 65535.
pub fn vibrate(slot: u32, strong: u16, weak: u16) {
    if let Some(x) = xinput() {
        let v = XINPUT_VIBRATION { wLeftMotorSpeed: strong, wRightMotorSpeed: weak };
        // SAFETY: as above.
        unsafe { (x.set)(slot, &v) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_state_reads_like_sdls() {
        // SAFETY: plain numbers.
        let mut s: XINPUT_STATE = unsafe { std::mem::zeroed() };
        assert_eq!(of(&s).sticks.map(|v| v / 2), [0; 4], "at rest");
        s.Gamepad.wButtons = 0x1000 | 0x0010 | 0x0001;
        (s.Gamepad.sThumbLX, s.Gamepad.sThumbLY, s.Gamepad.sThumbRX, s.Gamepad.sThumbRY) = (32767, 32767, -32768, -32768);
        s.Gamepad.bRightTrigger = 255;
        let p = of(&s);
        assert_eq!((p.buttons, p.sticks, p.triggers), (button::A | button::START | button::UP, [32767, -32768, -32768, 32767], [0, 32767]));
    }

    /// Only "not connected" means gone at once, so that a read that fails does not drop what is held.
    #[test]
    fn a_failed_read_is_not_gone() {
        let t = Instant::now();
        let run = (State { buttons: 1, ..Default::default() }, t);
        let next = State { buttons: 3, ..Default::default() };
        let later = |ms| t + Duration::from_millis(ms);
        assert_eq!(after(run, Ok(next), later(16)), Some((next, later(16))));
        assert_eq!(after(run, Err(ERROR_DEVICE_NOT_CONNECTED), later(16)), None);
        assert_eq!(after(run, Err(31), later(16)), Some(run));
        assert_eq!(after(run, Err(31), later(1001)), None);
    }

    /// This Windows' XInput loads with the functions the port uses.
    #[test]
    fn it_loads() {
        assert_eq!(library(), Some("xinput1_4.dll"));
    }
}
