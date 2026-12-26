//! What every key, mouse button and controller button does (`input.txt` in the user folder): every DualShock 4 button and stick
//! direction can be driven by keys and mouse inputs (the launcher edits two per control, the file takes any number). The mouse's own
//! settings stand in the same file and in the table (`table`, `values`); here they are only read. Unknown names and bad values are
//! reported and leave that line's control at its default.

use crate::Values;
use crate::kv::{KvFile, split_line, strip_comment};
use crate::table;
use std::path::Path;
use std::sync::OnceLock;

pub const BTN_L3: u32 = 0x2;
pub const BTN_R3: u32 = 0x4;
pub const BTN_OPTIONS: u32 = 0x8;
pub const BTN_UP: u32 = 0x10;
pub const BTN_RIGHT: u32 = 0x20;
pub const BTN_DOWN: u32 = 0x40;
pub const BTN_LEFT: u32 = 0x80;
pub const BTN_L2: u32 = 0x100;
pub const BTN_R2: u32 = 0x200;
pub const BTN_L1: u32 = 0x400;
pub const BTN_R1: u32 = 0x800;
pub const BTN_TRIANGLE: u32 = 0x1000;
pub const BTN_CIRCLE: u32 = 0x2000;
pub const BTN_CROSS: u32 = 0x4000;
pub const BTN_SQUARE: u32 = 0x8000;
pub const BTN_TOUCHPAD: u32 = 0x100000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stick {
    LUp,
    LDown,
    LLeft,
    LRight,
    RUp,
    RDown,
    RLeft,
    RRight,
}

/// A bindable host input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Input {
    /// A Windows virtual-key code (left/right modifiers apart: 0xA0-0xA5).
    Key(u8),
    /// Mouse button bit (0 left, 1 right, 2 middle, 3/4 side buttons).
    Mouse(u8),
    WheelUp,
    WheelDown,
}

/// What a binding drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Control {
    Button(u32),
    Stick(Stick),
    /// Left stick at half deflection while held.
    Walk,
    /// Options while playing, Circle (back) in menus.
    PauseBack,
}

pub struct ControlInfo {
    /// The name in input.txt.
    pub name: &'static str,
    pub control: Control,
    /// As the launcher and the game's page call it.
    pub label: &'static str,
}

const fn ci(name: &'static str, control: Control, label: &'static str) -> ControlInfo {
    ControlInfo { name, control, label }
}

/// Every bindable control, in the order it is shown. (What it does in the game, by the game's Controls page; the others by their
/// DualShock 4 names.)
pub const CONTROLS: &[ControlInfo] = &[
    ci("ls_up", Control::Stick(Stick::LUp), "Move Forward"),
    ci("ls_down", Control::Stick(Stick::LDown), "Move Back"),
    ci("ls_left", Control::Stick(Stick::LLeft), "Move Left"),
    ci("ls_right", Control::Stick(Stick::LRight), "Move Right"),
    ci("walk", Control::Walk, "Walk (Hold)"),
    ci("triangle", Control::Button(BTN_TRIANGLE), "Jump (Triangle)"),
    ci("circle", Control::Button(BTN_CIRCLE), "Grab (Circle)"),
    ci("cross", Control::Button(BTN_CROSS), "Crouch (Cross)"),
    ci("square", Control::Button(BTN_SQUARE), "Throw (Square)"),
    ci("r1", Control::Button(BTN_R1), "R1"),
    ci("l1", Control::Button(BTN_L1), "L1"),
    ci("r2", Control::Button(BTN_R2), "R2"),
    ci("l2", Control::Button(BTN_L2), "L2"),
    ci("r3", Control::Button(BTN_R3), "R3"),
    ci("l3", Control::Button(BTN_L3), "L3"),
    ci("up", Control::Button(BTN_UP), "D-pad Up"),
    ci("down", Control::Button(BTN_DOWN), "D-pad Down"),
    ci("left", Control::Button(BTN_LEFT), "D-pad Left"),
    ci("right", Control::Button(BTN_RIGHT), "D-pad Right"),
    ci("rs_up", Control::Stick(Stick::RUp), "Camera Up"),
    ci("rs_down", Control::Stick(Stick::RDown), "Camera Down"),
    ci("rs_left", Control::Stick(Stick::RLeft), "Camera Left"),
    ci("rs_right", Control::Stick(Stick::RRight), "Camera Right"),
    ci("pause_back", Control::PauseBack, "Pause / Back"),
    ci("options", Control::Button(BTN_OPTIONS), "Options"),
    ci("touchpad", Control::Button(BTN_TOUCHPAD), "Touchpad"),
];

/// The controller's buttons: the game's, and what of a controller gives it at first, by the places of an Xbox controller.
/// (The names are another port's, `config/bindings.rs`.) In menus each does what it does at first (`controllers`).
pub const PADS: &[(&str, &str)] = &[
    ("cross", "A"),
    ("circle", "B"),
    ("square", "X"),
    ("triangle", "Y"),
    ("l1", "LB"),
    ("r1", "RB"),
    ("l2", "LT"),
    ("r2", "RT"),
    ("l3", "LS"),
    ("r3", "RS"),
    ("options", "Start"),
    ("touchpad", "Touchpad, Back"),
    ("up", "DpadUp"),
    ("down", "DpadDown"),
    ("left", "DpadLeft"),
    ("right", "DpadRight"),
];
/// The controllers' layouts, and the buttons in which each differs from `PADS`, which is the game's own. The first is what a new player gets: jump on the lowest button, let go on the one beside it, grab on
/// the highest, as the best-known games of the kind have them. Who has played before keeps the game's own: a file that says nothing of the buttons means it.
pub const LAYOUT: &str = "pad_layout";
pub const LAYOUTS: &[(&str, &[(&str, &str)])] = &[("modern", &[("triangle", "A"), ("cross", "B"), ("circle", "Y")]), ("ps4", &[])];
fn laid_out(l: &[(&str, &str)]) -> Vec<(&'static str, Vec<u8>)> {
    PADS.iter().map(|(b, first)| (*b, pad_inputs(l.iter().find(|x| x.0 == *b).map_or(*first, |x| x.1)).unwrap_or_default())).collect()
}
/// The layout the lines of a file mean (`Bindings::layout`).
pub fn layout_of(text: &str) -> &'static str {
    let mut b = Bindings::default();
    b.lines(text);
    b.layout()
}

/// The inputs of a controller, by the names the file uses (LT and RT are its triggers), in SDL's order of buttons as the launcher
/// catches them.
pub const PAD_NAMES: [&str; 22] = [
    "A", "B", "X", "Y", "LB", "RB", "LS", "RS", "Start", "Back", "DpadUp", "DpadDown", "DpadLeft", "DpadRight", "Touchpad", "Share", "Paddle1", "Paddle2", "Paddle3", "Paddle4", "LT", "RT",
];

/// How an input of a controller reads: as a PlayStation one has it, or an Xbox one. (`words` has those with words in them in every language.)
pub fn pad_label(i: u8, sony: bool) -> &'static str {
    const XBOX: [&str; 22] =
        ["A", "B", "X", "Y", "LB", "RB", "LS", "RS", "Menu", "View", "D-pad Up", "D-pad Down", "D-pad Left", "D-pad Right", "Touchpad", "Share", "Paddle 1", "Paddle 2", "Paddle 3", "Paddle 4", "LT", "RT"];
    const SONY: [&str; 22] = [
        "Cross", "Circle", "Square", "Triangle", "L1", "R1", "L3", "R3", "Options", "Share", "D-pad Up", "D-pad Down", "D-pad Left", "D-pad Right", "Touchpad", "Mute", "Paddle 1", "Paddle 2", "Paddle 3", "Paddle 4", "L2",
        "R2",
    ];
    if sony { &SONY } else { &XBOX }.get(i as usize).copied().unwrap_or("-")
}

/// The keys at first, as the file made at first has them.
const KEYS: &str = "\
# The Last Guardian, keys and mouse. The launcher and the game's menu change these too.
# Changes made here count from the next start. Delete the file for defaults.
#
# <control> = <input>, <input>, ... or none. Controls are the DualShock 4's, cross circle square triangle up down left right (d-pad)
# l1 r1 l2 r2 l3 r3 options touchpad, the sticks' directions ls_up ls_down ls_left ls_right rs_up rs_down rs_left rs_right,
# walk (half speed while held) and pause_back (Options while playing, Circle in menus).
# Inputs are A-Z, 0-9, F1-F24, Space, Enter, Escape, Tab, Backspace, Shift, LShift, RShift, Ctrl, LCtrl, RCtrl, Alt, LAlt, RAlt,
# Up, Down, Left, Right, Insert, Delete, Home, End, PageUp, PageDown, Numpad0-Numpad9, Minus, Equals, LBracket, RBracket, Semicolon,
# Quote, Comma, Period, Slash, Backslash, Grave, CapsLock, vkXX (a key's number in hex), MouseLeft, MouseRight, MouseMiddle, Mouse4,
# Mouse5, WheelUp and WheelDown.

ls_up = W
ls_down = S
ls_left = A
ls_right = D
walk = LShift
triangle = Space
circle = E, MouseLeft
cross = C, Enter
square = F, MouseRight
r1 = Q, Mouse5
l1 = R, Mouse4
r2 = X
l2 = Z
r3 = V, MouseMiddle
l3 = B
up = Up
down = Down
left = Left
right = Right
rs_up = I
rs_down = K
rs_left = J
rs_right = L
pause_back = Escape
options = Tab
touchpad = T

# Controller buttons, by their places on an Xbox controller: A, B, X, Y, LB, RB, LT, RT, LS, RS, Start, Back, DpadUp, DpadDown, DpadLeft,
# DpadRight, Touchpad, Share and Paddle1 to Paddle4. In menus A confirms and B goes back, whatever stands here.

pad_cross = B
pad_circle = Y
pad_square = X
pad_triangle = A
pad_l1 = LB
pad_r1 = RB
pad_l2 = LT
pad_r2 = RT
pad_l3 = LS
pad_r3 = RS
pad_options = Start
pad_touchpad = Touchpad, Back
pad_up = DpadUp
pad_down = DpadDown
pad_left = DpadLeft
pad_right = DpadRight
";

/// The file as it is made at first: the keys, and the mouse's settings out of the table.
pub fn first_file() -> String {
    format!("{}\n{}", keys(), crate::values::commented(true))
}

// (The player's own keyboard: from another port, its commit e9e94d3.)

/// Which key the player's keyboard has where a US one has a letter (both by their codes, A is 0x41), and what stands on one of the keys that carry other signs on other keyboards. Set once, before anything
/// asks for the keys at first (`know_keyboard`); unset it is a US keyboard.
static PLACE: OnceLock<fn(u8) -> Option<u8>> = OnceLock::new();
static SIGN: OnceLock<fn(u8) -> Option<char>> = OnceLock::new();

/// The scan codes of a US keyboard's letters, A to Z.
#[cfg(windows)]
const LETTER_PLACES: [u8; 26] =
    [0x1E, 0x30, 0x2E, 0x20, 0x12, 0x21, 0x22, 0x23, 0x17, 0x24, 0x25, 0x26, 0x32, 0x31, 0x18, 0x19, 0x10, 0x13, 0x1F, 0x14, 0x16, 0x2F, 0x11, 0x2D, 0x15, 0x2C];

/// The system is asked what the player's keyboard has. (Elsewhere than on Windows nobody is asked yet.)
pub fn know_keyboard() {
    #[cfg(windows)]
    {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn MapVirtualKeyW(code: u32, how: u32) -> u32;
        }
        // (From a scan code to a key's code, from there to its sign.)
        const TO_KEY: u32 = 3;
        const TO_SIGN: u32 = 2;
        fn there(letter: u8) -> Option<u8> {
            let place = *LETTER_PLACES.get(letter.wrapping_sub(b'A') as usize)?;
            // SAFETY: a plain question.
            Some(unsafe { MapVirtualKeyW(place as u32, TO_KEY) } as u8).filter(|k| *k != 0)
        }
        fn sign(key: u8) -> Option<char> {
            // SAFETY: a plain question. (The highest bit: it only puts an accent on the next letter.)
            char::from_u32(unsafe { MapVirtualKeyW(key as u32, TO_SIGN) } & 0xFFFF).filter(|c| !c.is_control() && !c.is_whitespace())
        }
        let _ = (PLACE.set(there), SIGN.set(sign));
    }
}

/// The keys at first on the player's own keyboard: they stay where they are, whatever is written on them. (W, A, S and D are Z, Q, S and D on a French one.)
fn keys() -> &'static str {
    static OURS: OnceLock<String> = OnceLock::new();
    OURS.get_or_init(|| by_place(KEYS, |k| PLACE.get().and_then(|f| f(k))))
}

/// The keys with each letter replaced by what `there` has in its place.
fn by_place(text: &str, there: impl Fn(u8) -> Option<u8>) -> String {
    let letter = |t: &str| t.trim().bytes().next().filter(|c| t.trim().len() == 1 && c.is_ascii_uppercase());
    let line = |l: &str| match l.split_once('=').filter(|(n, _)| CONTROLS.iter().any(|c| c.name == n.trim())) {
        Some((n, v)) => {
            let keys: Vec<String> = v.split(',').map(|t| letter(t).map_or(t.trim().to_string(), |k| key_name(there(k).unwrap_or(k)))).collect();
            format!("{n}= {}", keys.join(", "))
        }
        None => l.to_string(),
    };
    text.lines().map(|l| line(l) + "\n").collect()
}

/// Named keys: (name, virtual-key code). The first name of a code is the
/// one written back.
const NAMED_KEYS: &[(&str, u8)] = &[
    ("Space", 0x20),
    ("Enter", 0x0D),
    ("Return", 0x0D),
    ("Escape", 0x1B),
    ("Esc", 0x1B),
    ("Tab", 0x09),
    ("Backspace", 0x08),
    ("Shift", 0x10),
    ("LShift", 0xA0),
    ("RShift", 0xA1),
    ("Ctrl", 0x11),
    ("Control", 0x11),
    ("LCtrl", 0xA2),
    ("RCtrl", 0xA3),
    ("Alt", 0x12),
    ("LAlt", 0xA4),
    ("RAlt", 0xA5),
    ("Up", 0x26),
    ("Down", 0x28),
    ("Left", 0x25),
    ("Right", 0x27),
    ("Insert", 0x2D),
    ("Delete", 0x2E),
    ("Home", 0x24),
    ("End", 0x23),
    ("PageUp", 0x21),
    ("PageDown", 0x22),
    ("Minus", 0xBD),
    ("Equals", 0xBB),
    ("LBracket", 0xDB),
    ("RBracket", 0xDD),
    ("Semicolon", 0xBA),
    ("Quote", 0xDE),
    ("Comma", 0xBC),
    ("Period", 0xBE),
    ("Slash", 0xBF),
    ("Backslash", 0xDC),
    ("Grave", 0xC0),
    ("CapsLock", 0x14),
    ("NumpadMultiply", 0x6A),
    ("NumpadAdd", 0x6B),
    ("NumpadSubtract", 0x6D),
    ("NumpadDecimal", 0x6E),
    ("NumpadDivide", 0x6F),
    ("NumLock", 0x90),
    ("ScrollLock", 0x91),
    ("Pause", 0x13),
    ("PrintScreen", 0x2C),
    ("LWin", 0x5B),
    ("RWin", 0x5C),
    ("Menu", 0x5D),
    ("Oem102", 0xE2),
];

const MOUSE_NAMES: [&str; 5] = ["MouseLeft", "MouseRight", "MouseMiddle", "Mouse4", "Mouse5"];

/// The virtual-key code of a key name (case-insensitive).
pub fn key_code(name: &str) -> Option<u8> {
    let n = name.trim().to_ascii_lowercase();
    let b = n.as_bytes();
    if b.len() == 1 && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit()) {
        return Some(b[0].to_ascii_uppercase());
    }
    if let Some(f) = n.strip_prefix('f').and_then(|d| d.parse::<u8>().ok()).filter(|f| (1..=24).contains(f)) {
        return Some(0x6F + f);
    }
    if let Some(d) = n.strip_prefix("numpad").and_then(|d| d.parse::<u8>().ok()).filter(|d| *d <= 9) {
        return Some(0x60 + d);
    }
    if let Some(h) = n.strip_prefix("vk").and_then(|h| u8::from_str_radix(h, 16).ok()).filter(|&v| v != 0) {
        return Some(h);
    }
    NAMED_KEYS.iter().find(|(k, _)| k.eq_ignore_ascii_case(&n)).map(|&(_, v)| v)
}

/// The input.txt name of a key.
pub fn key_name(vk: u8) -> String {
    match vk {
        b'A'..=b'Z' | b'0'..=b'9' => (vk as char).to_string(),
        0x70..=0x87 => format!("F{}", vk - 0x6F),
        0x60..=0x69 => format!("Numpad{}", vk - 0x60),
        _ => match NAMED_KEYS.iter().find(|(_, v)| *v == vk) {
            Some((k, _)) => k.to_string(),
            None => format!("vk{vk:02X}"),
        },
    }
}

pub fn parse_input(name: &str) -> Option<Input> {
    let n = name.trim();
    if let Some(i) = MOUSE_NAMES.iter().position(|m| m.eq_ignore_ascii_case(n)) {
        return Some(Input::Mouse(i as u8));
    }
    if n.eq_ignore_ascii_case("wheelup") {
        return Some(Input::WheelUp);
    }
    if n.eq_ignore_ascii_case("wheeldown") {
        return Some(Input::WheelDown);
    }
    key_code(n).map(Input::Key)
}

/// The input.txt name of an input.
pub fn input_name(i: Input) -> String {
    match i {
        Input::Key(k) => key_name(k),
        Input::Mouse(b) => MOUSE_NAMES.get(b as usize).copied().unwrap_or("MouseLeft").to_string(),
        Input::WheelUp => "WheelUp".into(),
        Input::WheelDown => "WheelDown".into(),
    }
}

/// What is written on a key that has other signs on other keyboards, on the player's own (or else a US one).
pub fn key_sign(key: u8) -> Option<String> {
    const US: [(u8, char); 12] = [(0xBD, '-'), (0xBB, '='), (0xDB, '['), (0xDD, ']'), (0xBA, ';'), (0xDE, '\''), (0xBC, ','), (0xBE, '.'), (0xBF, '/'), (0xDC, '\\'), (0xC0, '`'), (0xE2, '\\')];
    let us = US.iter().find(|s| s.0 == key).map(|s| s.1).or(matches!(key, 0xDF).then_some('!'))?;
    Some(SIGN.get().and_then(|f| f(key)).unwrap_or(us).to_uppercase().to_string())
}

/// How an input reads on the launcher's and the game's page. (`words` has these in every language.)
pub fn input_label(i: Input) -> String {
    match i {
        Input::Mouse(0) => "Left Mouse".into(),
        Input::Mouse(1) => "Right Mouse".into(),
        Input::Mouse(2) => "Middle Mouse".into(),
        Input::Mouse(b) => format!("Mouse {}", b + 1),
        Input::WheelUp => "Wheel Up".into(),
        Input::WheelDown => "Wheel Down".into(),
        Input::Key(k) => {
            let n = key_name(k);
            if let Some(s) = key_sign(k) {
                return s;
            }
            let fixed = [
                ("LShift", "Left Shift"),
                ("RShift", "Right Shift"),
                ("LCtrl", "Left Ctrl"),
                ("RCtrl", "Right Ctrl"),
                ("LAlt", "Left Alt"),
                ("RAlt", "Right Alt"),
                ("PageUp", "Page Up"),
                ("PageDown", "Page Down"),
                ("CapsLock", "Caps Lock"),
                ("Up", "Up Arrow"),
                ("Down", "Down Arrow"),
                ("Left", "Left Arrow"),
                ("Right", "Right Arrow"),
            ];
            fixed.iter().find(|(k, _)| *k == n).map(|(_, v)| v.to_string()).unwrap_or(n)
        }
    }
}

pub fn control_info(c: Control) -> Option<&'static ControlInfo> {
    CONTROLS.iter().find(|i| i.control == c)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bindings {
    /// Every control of CONTROLS, in that order, with its inputs.
    pub map: Vec<(Control, Vec<Input>)>,
    /// Every button of PADS, in that order, with what of a controller gives it (places in PAD_NAMES).
    pub pads: Vec<(&'static str, Vec<u8>)>,
    // The mouse's settings, as the table has them.
    pub mouse_look: bool,
    pub sensitivity_x: f32,
    pub sensitivity_y: f32,
    pub invert_x: bool,
    pub invert_y: bool,
    pub release_key: u8,
}

impl Default for Bindings {
    fn default() -> Self {
        let mut b = Bindings { map: CONTROLS.iter().map(|c| (c.control, Vec::new())).collect(), pads: PADS.iter().map(|p| (p.0, pad_inputs(p.1).unwrap_or_default())).collect(), mouse_look: true, sensitivity_x: 1.0, sensitivity_y: 1.0, invert_x: false, invert_y: false, release_key: 0x70 };
        b.lines(keys());
        b.pads = laid_out(&[]);
        b.mouse(&Values::default());
        b
    }
}

/// A controller's inputs by their names, or the name that isn't one.
pub fn pad_inputs(v: &str) -> Result<Vec<u8>, String> {
    v.split(',').map(str::trim).filter(|n| !n.is_empty() && !n.eq_ignore_ascii_case("none")).map(|n| PAD_NAMES.iter().position(|p| p.eq_ignore_ascii_case(n)).map(|i| i as u8).ok_or_else(|| n.to_string())).collect()
}

impl Bindings {
    /// What a new player has.
    pub fn first() -> Bindings {
        Bindings::parse(&first_file()).0
    }
    /// The layout the controller's buttons are in, or `custom`.
    pub fn layout(&self) -> &'static str {
        LAYOUTS.iter().find(|l| self.pads == laid_out(l.1)).map_or("custom", |l| l.0)
    }
    /// The controller's buttons in a layout (`custom`: as they are).
    pub fn lay_out(&mut self, layout: &str) {
        if let Some(l) = LAYOUTS.iter().find(|l| l.0 == layout) {
            self.pads = laid_out(l.1);
        }
    }

    /// The bindings of a file's text over those at first (a line replaces that control's inputs), and a message per line that could
    /// not be used.
    pub fn parse(text: &str) -> (Bindings, Vec<String>) {
        let mut b = Bindings::default();
        let errs = b.lines(text);
        b.mouse(&Values::parse("", text).0);
        (b, errs)
    }

    /// The mouse's settings as these values have them.
    pub fn mouse(&mut self, v: &Values) {
        let speed = |k: &str| v.get(k).parse().unwrap_or(1.0);
        self.mouse_look = v.on("mouse_look");
        (self.sensitivity_x, self.sensitivity_y) = (speed("mouse_sensitivity_x"), speed("mouse_sensitivity_y"));
        (self.invert_x, self.invert_y) = (v.on("mouse_invert_x"), v.on("mouse_invert_y"));
        self.release_key = key_code(&v.get("release_mouse")).unwrap_or(0x70);
    }

    fn lines(&mut self, text: &str) -> Vec<String> {
        let mut errs = Vec::new();
        for raw in text.lines() {
            let Some((k, v)) = split_line(raw) else { continue };
            let (v, line) = (strip_comment(v), raw.trim());
            if let Some(d) = table::def(if k == "mouse_sensitivity" { "mouse_sensitivity_x" } else { &k }).filter(|d| d.input) {
                if let Err(e) = table::normalize(d, v) {
                    errs.push(format!("input.txt: {e}"));
                }
                continue;
            }
            if let Some(p) = k.strip_prefix("pad_").and_then(|n| self.pads.iter_mut().find(|p| p.0 == n)) {
                match pad_inputs(v) {
                    Ok(l) => p.1 = l,
                    Err(n) => errs.push(format!("input.txt: '{line}': unknown input '{n}'")),
                }
                continue;
            }
            // (What earlier versions had here and nobody needs any more.)
            if crate::table::GONE.contains(&k.as_str()) {
                continue;
            }
            let Some(info) = CONTROLS.iter().find(|c| c.name == k) else {
                errs.push(format!("input.txt: '{line}': unknown control '{k}'"));
                continue;
            };
            match inputs_of(v) {
                Ok(l) => self.map.iter_mut().filter(|(c, _)| *c == info.control).for_each(|e| e.1 = l.clone()),
                Err(n) => errs.push(format!("input.txt: '{line}': unknown input '{n}'")),
            }
        }
        errs
    }

    pub fn load(path: &Path) -> (Bindings, Vec<String>) {
        match files::read(path) {
            Ok(Some(t)) => Bindings::parse(&t),
            Ok(None) => (Bindings::first(), Vec::new()),
            Err(e) => (Bindings::default(), vec![format!("{}: {e}", path.display())]),
        }
    }

    pub fn inputs(&self, c: Control) -> &[Input] {
        self.map.iter().find(|(x, _)| *x == c).map(|(_, v)| v.as_slice()).unwrap_or(&[])
    }

    /// Sets input `slot` (0 or 1) of a control; None clears it. Slots past
    /// the end append.
    pub fn set_slot(&mut self, c: Control, slot: usize, input: Option<Input>) {
        let Some(e) = self.map.iter_mut().find(|(x, _)| *x == c) else { return };
        match input {
            Some(i) => {
                e.1.retain(|x| *x != i);
                if slot < e.1.len() {
                    e.1[slot] = i;
                } else {
                    e.1.push(i);
                }
            }
            None => {
                if slot < e.1.len() {
                    e.1.remove(slot);
                }
            }
        }
    }

    /// Removes an input from every control except `keep`.
    pub fn unbind_elsewhere(&mut self, i: Input, keep: Control) {
        for (c, v) in self.map.iter_mut() {
            if *c != keep {
                v.retain(|x| *x != i);
            }
        }
    }

    /// The controls an input is bound to.
    pub fn bound_to(&self, i: Input) -> Vec<Control> {
        self.map.iter().filter(|(_, v)| v.contains(&i)).map(|(c, _)| *c).collect()
    }

    /// Inputs bound to more than one control.
    pub fn conflicts(&self) -> Vec<(Input, Vec<Control>)> {
        let mut out: Vec<(Input, Vec<Control>)> = Vec::new();
        for (_, v) in &self.map {
            for &i in v {
                if out.iter().any(|(x, _)| *x == i) {
                    continue;
                }
                let cs = self.bound_to(i);
                if cs.len() > 1 {
                    out.push((i, cs));
                }
            }
        }
        out
    }

    /// Writes the bindings that are others than the file's into `f`; every other line stays as it is.
    pub fn store(&self, f: &mut KvFile) {
        let was = Bindings::parse(&f.text()).0;
        let line = |v: Vec<String>| if v.is_empty() { "none".to_string() } else { v.join(", ") };
        for info in CONTROLS.iter().filter(|i| was.inputs(i.control) != self.inputs(i.control)) {
            f.put(info.name, &line(self.inputs(info.control).iter().map(|&i| input_name(i)).collect()), true);
        }
        for (p, l) in self.pads.iter().filter(|p| !was.pads.contains(p)) {
            f.put(&format!("pad_{p}"), &line(l.iter().map(|&i| PAD_NAMES[i as usize].to_string()).collect()), true);
        }
    }

    /// Saves them into `path`, keeping the file's other lines (a new file gets its remarks). The mouse's settings are `Values`' to write.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut f = KvFile::load(path)?;
        if f.entries().next().is_none() {
            f = KvFile::parse(&first_file());
        }
        self.store(&mut f);
        f.save(path)
    }

    /// Every key and button as at first; the mouse's settings stay.
    pub fn reset(&mut self) {
        let b = Bindings::first();
        (self.map, self.pads) = (b.map, b.pads);
    }

    /// What of a controller gives a button of the game's (`cross`).
    pub fn pad(&self, button: &str) -> &[u8] {
        self.pads.iter().find(|p| p.0 == button).map_or(&[], |p| p.1.as_slice())
    }
    /// A button of the game's gets one of a controller's inputs, which leaves the buttons it was on.
    pub fn set_pad(&mut self, button: &str, input: Option<u8>) {
        for p in &mut self.pads {
            if p.0 == button { p.1 = input.into_iter().collect() } else { p.1.retain(|i| Some(*i) != input) }
        }
    }
}

/// The inputs of a line, or the name that isn't one.
fn inputs_of(v: &str) -> Result<Vec<Input>, String> {
    let mut l = Vec::new();
    for n in v.split(',').map(str::trim).filter(|n| !n.is_empty() && !v.eq_ignore_ascii_case("none")) {
        let i = parse_input(n).ok_or_else(|| n.to_string())?;
        if !l.contains(&i) {
            l.push(i);
        }
    }
    Ok(l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_keys_are_whole() {
        let (b, errs) = Bindings::parse(&first_file());
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!((b.map.len(), &b.map), (CONTROLS.len(), &Bindings::default().map));
        // (A new player's controller; one of versions before keeps the game's own buttons.)
        assert_eq!((b.layout(), layout_of(""), layout_of("pad_l1 = LT")), ("modern", "ps4", "custom"));
        assert_eq!((b.pad("triangle"), b.pad("cross"), b.pad("circle"), b.pad("square")), (&[0u8][..], &[1u8][..], &[3u8][..], &[2u8][..]));
        assert!(b.map.iter().all(|(_, v)| !v.is_empty() && v.len() <= 2), "every control has one or two inputs at first");
        assert!(b.pads.iter().all(|p| !p.1.is_empty() && CONTROLS.iter().any(|c| c.name == p.0)));
        assert_eq!(b.inputs(Control::Button(BTN_TRIANGLE)), &[Input::Key(0x20)]);
        assert_eq!(b.inputs(Control::Button(BTN_CIRCLE)), &[Input::Key(b'E'), Input::Mouse(0)]);
        assert!(b.mouse_look);
        assert_eq!(b.release_key, 0x70);
        assert!(b.conflicts().is_empty(), "{:?}", b.conflicts());
    }

    #[test]
    fn the_first_keys_stay_in_their_places() {
        let on = |pairs: &'static [(u8, u8)]| by_place(KEYS, move |k| pairs.iter().find(|p| p.0 == k).map(|p| p.1));
        assert_eq!(on(&[]), KEYS);
        let has = |t: &str, name: &str| t.lines().find_map(|l| l.strip_prefix(name)?.strip_prefix(" = ").map(str::to_string)).unwrap_or_default();
        let clean = |t: &str| {
            let (b, errs) = Bindings::parse(t);
            assert!(errs.is_empty() && b.conflicts().is_empty(), "{errs:?} {:?}", b.conflicts());
        };
        // A French keyboard: A and Q, Z and W changed places. (A controller's buttons have letters, too.)
        let french = on(&[(b'Q', b'A'), (b'W', b'Z'), (b'A', b'Q'), (b'Z', b'W')]);
        clean(&french);
        assert_eq!(["ls_up", "ls_left", "ls_down", "ls_right", "r1", "l2", "pad_triangle"].map(|n| has(&french, n)), ["Z", "Q", "S", "D", "A, Mouse5", "W", "A"]);
        let german = on(&[(b'Y', b'Z'), (b'Z', b'Y')]);
        clean(&german);
        assert_eq!((has(&german, "l2"), has(&german, "ls_up")), ("Y".into(), "W".into()));
        // Dvorak: a comma where W is, an apostrophe where Q is.
        let dvorak = on(&[(b'Q', 0xDE), (b'W', 0xBC), (b'E', 0xBE), (b'R', b'P'), (b'I', b'C'), (b'S', b'O'), (b'D', b'E'), (b'F', b'U'), (b'J', b'H'), (b'K', b'T'), (b'L', b'N'), (b'X', b'Q'), (b'C', b'J'), (b'V', b'K'), (b'B', b'X'), (b'T', b'Y'), (b'Z', 0xBA)]);
        clean(&dvorak);
        assert_eq!(["ls_up", "ls_left", "ls_down", "ls_right", "r1"].map(|n| has(&dvorak, n)), ["Comma", "A", "O", "E", "Quote, Mouse5"]);
    }

    #[test]
    fn a_players_lines_count_over_the_first_ones() {
        let d = Bindings::default();
        let (b, errs) = Bindings::parse("triangle = Space, MouseRight\ncircle = none\nmouse_sensitivity = 2.5 # faster\nmouse_sensitivity_y = 0.5\nmouse_invert_y = on\njump = Space\ncross = Hyper\npad_cross = B\npad_l1 = Z\nmouse_look = maybe\n");
        assert_eq!(errs.len(), 4, "{errs:?}");
        assert_eq!(b.inputs(Control::Button(BTN_TRIANGLE)), &[Input::Key(0x20), Input::Mouse(1)]);
        assert!(b.inputs(Control::Button(BTN_CIRCLE)).is_empty());
        // (A bad line keeps the control's inputs.)
        assert_eq!(b.inputs(Control::Button(BTN_CROSS)), d.inputs(Control::Button(BTN_CROSS)));
        assert_eq!((b.pad("cross"), b.pad("l1")), (&[1u8][..], d.pad("l1")));
        assert_eq!((b.sensitivity_x, b.sensitivity_y), (2.5, 0.5));
        assert!(b.invert_y && !b.invert_x && b.mouse_look);
        assert_eq!(b.conflicts(), vec![(Input::Mouse(1), vec![Control::Button(BTN_TRIANGLE), Control::Button(BTN_SQUARE)])]);
    }

    #[test]
    fn slots_change_and_only_their_lines() {
        let own = "# mine\r\nmouse_sensitivity = 3\r\ncircle=E,MouseLeft # both\r\ntriangle = Space # jump\r\n";
        let mut b = Bindings::parse(own).0;
        let jump = Control::Button(BTN_TRIANGLE);
        b.set_slot(jump, 1, Some(Input::WheelUp));
        assert_eq!(b.inputs(jump), &[Input::Key(0x20), Input::WheelUp]);
        b.set_slot(Control::Button(BTN_SQUARE), 0, Some(Input::WheelUp));
        assert_eq!(b.bound_to(Input::WheelUp).len(), 2);
        b.unbind_elsewhere(Input::WheelUp, jump);
        assert_eq!(b.bound_to(Input::WheelUp), vec![jump]);
        b.set_slot(jump, 0, None);
        b.set_pad("cross", Some(1));
        assert_eq!((b.pad("cross"), b.pad("circle")), (&[1u8][..], &[][..]));
        let mut f = KvFile::parse(own);
        b.store(&mut f);
        assert_eq!(f.text(), format!("{}square = MouseRight\r\npad_cross = B\r\npad_circle = none\r\n", own.replace("= Space #", "= WheelUp #")));
        assert_eq!(Bindings::parse(&f.text()).0, b);
        b.reset();
        assert_eq!((&b.map, b.sensitivity_x, b.layout()), (&Bindings::default().map, 3.0, "modern"));
        b.lay_out("ps4");
        assert_eq!((b.layout(), &b.pads), ("ps4", &Bindings::default().pads));
        b.lay_out("custom");
        assert_eq!(b.layout(), "ps4");
    }

    #[test]
    fn keys_have_names_both_ways() {
        assert_eq!(key_code("a"), Some(b'A'));
        assert_eq!(key_code("F12"), Some(0x7B));
        assert_eq!(key_code("numpad5"), Some(0x65));
        assert_eq!(key_code("LCtrl"), Some(0xA2));
        assert_eq!(key_code("esc"), Some(0x1B));
        assert_eq!(key_code("vk5b"), Some(0x5B));
        assert_eq!(key_code("nope"), None);
        for vk in 1..=255u8 {
            assert_eq!(key_code(&key_name(vk)), Some(vk), "vk {vk:#x} -> {}", key_name(vk));
        }
        for i in [Input::Mouse(0), Input::Mouse(4), Input::WheelUp, Input::WheelDown, Input::Key(0x20)] {
            assert_eq!(parse_input(&input_name(i)), Some(i));
        }
        assert_eq!((input_label(Input::Key(0xA0)), input_label(Input::Mouse(3))), ("Left Shift".into(), "Mouse 4".into()));
    }
}
