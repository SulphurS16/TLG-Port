//! DualShock 4 and DualSense controllers read directly over HID (USB and
//! Bluetooth), so they work without an XInput wrapper: buttons, sticks and
//! analog triggers in the DS4 layout the title expects. `look` (called once
//! a second by `controllers`) opens every Sony controller there is, up to
//! `MAX`, and a thread each reads its input reports: `states` has the latest
//! one while the controller is connected (Bluetooth ones may report changes
//! only, so a held button needs no new report). It also logs which game
//! controllers Windows lists, by their maker and product numbers, and those
//! another program keeps to itself. TLG_HID=0 disables it.
//!
//! Report layouts (public controller documentation):
//! - DS4 USB report 0x01 and Bluetooth "reduced" 0x01, data at byte 1;
//!   Bluetooth full report 0x11, data at byte 3: LX LY RX RY, buttons
//!   (hat in the low nibble, square cross circle triangle), L1 R1 L2 R2
//!   share options L3 R3, PS and touchpad click, L2 and R2 analog.
//! - DualSense USB report 0x01, data at byte 1, and Bluetooth 0x31, data at
//!   byte 2: LX LY RX RY, L2 R2 analog, counter, then the buttons as above.
//!   Its Bluetooth "simple" report 0x01 uses the DS4 order.

use crate::input::PadState;
use parking_lot::Mutex;
use std::time::{Duration, Instant};

/// Controllers read at once.
pub const MAX: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    Ds4,
    DualSense,
}

const SONY: u16 = 0x054C;

/// Sony controllers by product id.
pub fn model(vid: u16, pid: u16) -> Option<Model> {
    if vid != SONY {
        return None;
    }
    match pid {
        0x05C4 | 0x09CC | 0x0BA0 => Some(Model::Ds4),
        0x0CE6 | 0x0DF2 => Some(Model::DualSense),
        _ => None,
    }
}

/// The d-pad hat value (0 = up, clockwise, 8 = released) as DS4 buttons.
fn hat(v: u8) -> u32 {
    use crate::input::{BTN_DOWN, BTN_LEFT, BTN_RIGHT, BTN_UP};
    match v & 0xF {
        0 => BTN_UP,
        1 => BTN_UP | BTN_RIGHT,
        2 => BTN_RIGHT,
        3 => BTN_DOWN | BTN_RIGHT,
        4 => BTN_DOWN,
        5 => BTN_DOWN | BTN_LEFT,
        6 => BTN_LEFT,
        7 => BTN_UP | BTN_LEFT,
        _ => 0,
    }
}

/// The three button bytes shared by both controllers (face buttons and hat,
/// shoulder/stick/menu buttons, PS/touchpad).
fn buttons(b0: u8, b1: u8, b2: u8) -> u32 {
    use crate::input::*;
    let mut v = hat(b0);
    let bit = |byte: u8, n: u8, btn: u32| if byte & (1 << n) != 0 { btn } else { 0 };
    v |= bit(b0, 4, BTN_SQUARE) | bit(b0, 5, BTN_CROSS) | bit(b0, 6, BTN_CIRCLE) | bit(b0, 7, BTN_TRIANGLE);
    v |= bit(b1, 0, BTN_L1) | bit(b1, 1, BTN_R1) | bit(b1, 2, BTN_L2) | bit(b1, 3, BTN_R2);
    // (Share/Create and PS belong to the system on a PS4: not passed on.)
    v |= bit(b1, 5, BTN_OPTIONS) | bit(b1, 6, BTN_L3) | bit(b1, 7, BTN_R3);
    v |= bit(b2, 1, BTN_TOUCHPAD);
    v
}

/// DS4 order from `d` (LX LY RX RY B0 B1 B2 L2 R2).
fn ds4_layout(d: &[u8]) -> Option<PadState> {
    let d = d.get(..9)?;
    Some(PadState { lx: d[0], ly: d[1], rx: d[2], ry: d[3], buttons: buttons(d[4], d[5], d[6]), l2: d[7], r2: d[8] })
}

/// DualSense order from `d` (LX LY RX RY L2 R2 counter B0 B1 B2).
fn dualsense_layout(d: &[u8]) -> Option<PadState> {
    let d = d.get(..10)?;
    Some(PadState { lx: d[0], ly: d[1], rx: d[2], ry: d[3], l2: d[4], r2: d[5], buttons: buttons(d[7], d[8], d[9]) })
}

/// The DualShock 4's wireless adapter without its pad: sticks, d-pad and
/// buttons all zero, which no pad reports (its released d-pad is 8).
pub fn no_pad(model: Model, report: &[u8]) -> bool {
    model == Model::Ds4 && report.first() == Some(&0x01) && report.get(1..8).is_some_and(|d| d.iter().all(|&b| b == 0))
}

/// Parses one input report (`report[0]` = report id). `usb`: the device's
/// input reports are the 64-byte USB ones (Bluetooth: 78 bytes).
pub fn parse(model: Model, usb: bool, report: &[u8]) -> Option<PadState> {
    let id = *report.first()?;
    match (model, id) {
        (Model::Ds4, 0x01) => ds4_layout(report.get(1..)?),
        (Model::Ds4, 0x11) => ds4_layout(report.get(3..)?),
        (Model::DualSense, 0x01) if usb => dualsense_layout(report.get(1..)?),
        (Model::DualSense, 0x01) => ds4_layout(report.get(1..)?),
        (Model::DualSense, 0x31) => dualsense_layout(report.get(2..)?),
        _ => None,
    }
}

struct Open {
    /// Its device path (kept out of the log: it can hold a serial number).
    path: Vec<u16>,
    name: String,
    /// Its latest report (None: none yet, or an adapter without a pad).
    state: Option<PadState>,
}

static OPEN: Mutex<[Option<Open>; MAX]> = Mutex::new([const { None }; MAX]);

/// The connected controllers' latest states.
pub fn states() -> [Option<PadState>; MAX] {
    let open = OPEN.lock();
    std::array::from_fn(|i| open[i].as_ref().and_then(|o| o.state))
}

/// What a controller is, for the log.
pub fn name(i: usize) -> String {
    OPEN.lock()[i].as_ref().map_or("PlayStation controller".into(), |o| o.name.clone())
}

/// Opens the controllers that are not open yet: when Windows' list of
/// devices changed, and every ten seconds (another program may have let one
/// go).
pub fn look() {
    static LAST: Mutex<Option<(u64, Instant)>> = Mutex::new(None);
    let stamp = win::list_stamp();
    {
        let mut last = LAST.lock();
        if last.is_some_and(|(s, at)| s == stamp && at.elapsed() < Duration::from_secs(10)) {
            return;
        }
        *last = Some((stamp, Instant::now()));
    }
    let found = win::devices();
    note_list(&found);
    if std::env::var("TLG_HID").is_ok_and(|v| v == "0") {
        return;
    }
    for d in &found {
        let Some(model) = model(d.vid, d.pid) else { continue };
        let mut open = OPEN.lock();
        if open.iter().flatten().any(|o| o.path == d.path) {
            continue;
        }
        let Some(i) = open.iter().position(Option::is_none) else { return };
        let usb = d.report_len <= 64;
        let name = format!("{} over {} ({:04x}:{:04x})", if model == Model::Ds4 { "DUALSHOCK 4" } else { "DualSense" }, if usb { "USB" } else { "Bluetooth" }, d.vid, d.pid);
        let dev = match win::open(d) {
            Ok(h) => win::Device { handle: h, model, usb, report_len: d.report_len },
            Err(e) => {
                // (Once each: a program that hides the pad may hold it for hours.)
                static TOLD: Mutex<Vec<Vec<u16>>> = Mutex::new(Vec::new());
                let mut told = TOLD.lock();
                if !told.contains(&d.path) {
                    told.push(d.path.clone());
                    crate::warn!("controllers: {name} could not be opened (Windows error {e}): another program may keep it to itself");
                }
                continue;
            }
        };
        open[i] = Some(Open { path: d.path.clone(), name, state: None });
        drop(open);
        let read = move || {
            crate::log::set_thread_name("hid-pad");
            // SAFETY: the device just opened, read by this thread alone.
            unsafe { win::read_loop(&dev, |s| OPEN.lock()[i].iter_mut().for_each(|o| o.state = s)) };
            OPEN.lock()[i] = None;
        };
        if std::thread::Builder::new().name("hid-pad".into()).spawn(read).is_err() {
            OPEN.lock()[i] = None;
        }
    }
}

/// Logs the game controllers Windows lists, when that changes.
fn note_list(found: &[win::Found]) {
    static SAID: Mutex<Option<String>> = Mutex::new(None);
    let text = list_text(found);
    let mut said = SAID.lock();
    if said.as_ref() != Some(&text) {
        crate::info!("controllers: {text}");
        *said = Some(text);
    }
}

fn list_text(found: &[win::Found]) -> String {
    // (Generic desktop page: joystick and gamepad.)
    let pads: Vec<String> = found.iter().filter(|d| d.page == 1 && matches!(d.usage, 4 | 5)).map(|d| format!("{:04x}:{:04x}{}", d.vid, d.pid, if d.xinput { " (XInput)" } else { "" })).collect();
    match pads.len() {
        0 => "Windows lists no game controller".into(),
        1 => format!("Windows lists a game controller: {}", pads[0]),
        n => format!("Windows lists {n} game controllers: {}", pads.join(", ")),
    }
}

mod win {
    use super::{Model, PadState};
    use windows_sys::Win32::Devices::DeviceAndDriverInstallation::{
        DIGCF_DEVICEINTERFACE, DIGCF_PRESENT, SP_DEVICE_INTERFACE_DATA, SP_DEVICE_INTERFACE_DETAIL_DATA_W, SetupDiDestroyDeviceInfoList, SetupDiEnumDeviceInterfaces, SetupDiGetClassDevsW,
        SetupDiGetDeviceInterfaceDetailW,
    };
    use windows_sys::Win32::Devices::HumanInterfaceDevice::{HIDD_ATTRIBUTES, HIDP_CAPS, HidD_FreePreparsedData, HidD_GetAttributes, HidD_GetHidGuid, HidD_GetPreparsedData, HidP_GetCaps, PHIDP_PREPARSED_DATA};
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_IO_PENDING, GENERIC_READ, GetLastError, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{CreateFileW, FILE_FLAG_OVERLAPPED, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, ReadFile};
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
    use windows_sys::Win32::System::Threading::CreateEventW;
    use windows_sys::Win32::UI::Input::{GetRawInputDeviceList, RAWINPUTDEVICELIST};

    /// A HID device Windows lists.
    pub struct Found {
        pub path: Vec<u16>,
        pub vid: u16,
        pub pid: u16,
        pub page: u16,
        pub usage: u16,
        /// Also an XInput controller (Windows marks those by "IG_").
        pub xinput: bool,
        pub report_len: usize,
    }

    pub struct Device {
        pub handle: HANDLE,
        pub model: Model,
        pub usb: bool,
        pub report_len: usize,
    }

    // SAFETY: the handle is used by the thread the device is given to.
    unsafe impl Send for Device {}

    impl Drop for Device {
        fn drop(&mut self) {
            unsafe { CloseHandle(self.handle) };
        }
    }

    /// Changes when a device comes or goes (Windows' input device list,
    /// without opening any).
    pub fn list_stamp() -> u64 {
        let size = std::mem::size_of::<RAWINPUTDEVICELIST>() as u32;
        // SAFETY: Windows' own list, in a buffer of the size it asked for.
        unsafe {
            let mut n = 0u32;
            GetRawInputDeviceList(std::ptr::null_mut(), &mut n, size);
            let mut v: Vec<RAWINPUTDEVICELIST> = vec![std::mem::zeroed(); n as usize + 8];
            n = v.len() as u32;
            let got = GetRawInputDeviceList(v.as_mut_ptr(), &mut n, size);
            if got == u32::MAX {
                return 0;
            }
            v[..got as usize].iter().fold(got as u64, |h, d| (h ^ d.hDevice as usize as u64).wrapping_mul(0x100_0000_01b3))
        }
    }

    /// The HID devices present, with what tells controllers apart. (Opened
    /// for their description only, not for reading.)
    pub fn devices() -> Vec<Found> {
        let mut found = Vec::new();
        // SAFETY: the setup and HID functions as documented, their results
        // checked; every handle opened is closed here.
        unsafe {
            let mut guid = std::mem::zeroed();
            HidD_GetHidGuid(&mut guid);
            let set = SetupDiGetClassDevsW(&guid, std::ptr::null(), std::ptr::null_mut(), DIGCF_PRESENT | DIGCF_DEVICEINTERFACE);
            if set as isize == -1 {
                return found;
            }
            for i in 0..256 {
                let mut ifd: SP_DEVICE_INTERFACE_DATA = std::mem::zeroed();
                ifd.cbSize = std::mem::size_of::<SP_DEVICE_INTERFACE_DATA>() as u32;
                if SetupDiEnumDeviceInterfaces(set, std::ptr::null(), &guid, i, &mut ifd) == 0 {
                    break;
                }
                let mut need = 0u32;
                SetupDiGetDeviceInterfaceDetailW(set, &ifd, std::ptr::null_mut(), 0, &mut need, std::ptr::null_mut());
                if need == 0 {
                    continue;
                }
                let mut buf = vec![0u64; (need as usize).div_ceil(8)];
                let detail = buf.as_mut_ptr() as *mut SP_DEVICE_INTERFACE_DETAIL_DATA_W;
                (*detail).cbSize = std::mem::size_of::<SP_DEVICE_INTERFACE_DETAIL_DATA_W>() as u32;
                if SetupDiGetDeviceInterfaceDetailW(set, &ifd, detail, need, std::ptr::null_mut(), std::ptr::null_mut()) == 0 {
                    continue;
                }
                let p = std::ptr::addr_of!((*detail).DevicePath) as *const u16;
                let most = (need as usize - std::mem::offset_of!(SP_DEVICE_INTERFACE_DETAIL_DATA_W, DevicePath)) / 2;
                let path: Vec<u16> = (0..most).map(|k| p.add(k).read_unaligned()).take_while(|&c| c != 0).chain([0]).collect();
                let h = CreateFileW(path.as_ptr(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, std::ptr::null(), OPEN_EXISTING, 0, std::ptr::null_mut());
                if h == INVALID_HANDLE_VALUE {
                    continue;
                }
                let mut attr: HIDD_ATTRIBUTES = std::mem::zeroed();
                attr.Size = std::mem::size_of::<HIDD_ATTRIBUTES>() as u32;
                let ok = HidD_GetAttributes(h, &mut attr);
                let mut caps: HIDP_CAPS = std::mem::zeroed();
                let mut pp: PHIDP_PREPARSED_DATA = 0;
                if HidD_GetPreparsedData(h, &mut pp) {
                    HidP_GetCaps(pp, &mut caps);
                    HidD_FreePreparsedData(pp);
                }
                CloseHandle(h);
                if ok {
                    let xinput = String::from_utf16_lossy(&path).to_ascii_uppercase().contains("IG_");
                    let report_len = if caps.InputReportByteLength == 0 { 64 } else { (caps.InputReportByteLength as usize).max(16) };
                    found.push(Found { path, vid: attr.VendorID, pid: attr.ProductID, page: caps.UsagePage, usage: caps.Usage, xinput, report_len });
                }
            }
            SetupDiDestroyDeviceInfoList(set);
        }
        found
    }

    /// Opens a device for reading its reports (nothing is written to it), or
    /// Windows' error.
    pub fn open(d: &Found) -> Result<HANDLE, u32> {
        // SAFETY: a path of Windows' own, ending in 0.
        unsafe {
            let h = CreateFileW(d.path.as_ptr(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, std::ptr::null(), OPEN_EXISTING, FILE_FLAG_OVERLAPPED, std::ptr::null_mut());
            if h == INVALID_HANDLE_VALUE { Err(GetLastError()) } else { Ok(h) }
        }
    }

    /// Hands every report's state to `got` until the device goes away.
    pub unsafe fn read_loop(dev: &Device, got: impl Fn(Option<PadState>)) {
        unsafe {
            let event = CreateEventW(std::ptr::null(), 1, 0, std::ptr::null());
            let mut buf = vec![0u8; dev.report_len.max(80)];
            loop {
                let mut ov: OVERLAPPED = std::mem::zeroed();
                ov.hEvent = event;
                let mut n = 0u32;
                // (Waits for the next report as long as it takes. The read
                // fails when the controller is gone.)
                if ReadFile(dev.handle, buf.as_mut_ptr(), dev.report_len as u32, &mut n, &mut ov) == 0 && (GetLastError() != ERROR_IO_PENDING || GetOverlappedResult(dev.handle, &ov, &mut n, 1) == 0) {
                    break;
                }
                let report = &buf[..n as usize];
                if super::no_pad(dev.model, report) {
                    got(None);
                } else if let Some(s) = super::parse(dev.model, dev.usb, report) {
                    got(Some(s));
                }
            }
            CloseHandle(event);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::*;

    #[test]
    fn ds4_usb_report() {
        // Report 0x01: sticks, hat 2 (right) + cross, L1 + options, touchpad, L2/R2.
        let mut r = [0u8; 64];
        r[0] = 0x01;
        r[1..5].copy_from_slice(&[0x10, 0x80, 0xF0, 0x7F]);
        r[5] = 0x02 | 0x20;
        r[6] = 0x01 | 0x20;
        r[7] = 0x02;
        r[8] = 200;
        r[9] = 7;
        let s = parse(Model::Ds4, true, &r).unwrap();
        assert_eq!((s.lx, s.ly, s.rx, s.ry, s.l2, s.r2), (0x10, 0x80, 0xF0, 0x7F, 200, 7));
        assert_eq!(s.buttons, BTN_RIGHT | BTN_CROSS | BTN_L1 | BTN_OPTIONS | BTN_TOUCHPAD);
    }

    #[test]
    fn ds4_bluetooth_full_report() {
        let mut r = [0u8; 78];
        r[0] = 0x11;
        r[3..7].copy_from_slice(&[1, 2, 3, 4]);
        r[7] = 0x08 | 0x80; // released hat, triangle
        r[8] = 0x80; // R3
        r[10] = 9;
        r[11] = 10;
        let s = parse(Model::Ds4, false, &r).unwrap();
        assert_eq!((s.lx, s.ly, s.rx, s.ry, s.l2, s.r2), (1, 2, 3, 4, 9, 10));
        assert_eq!(s.buttons, BTN_TRIANGLE | BTN_R3);
    }

    #[test]
    fn dualsense_reports() {
        let mut usb = [0u8; 64];
        usb[0] = 0x01;
        usb[1..7].copy_from_slice(&[5, 6, 7, 8, 100, 101]);
        usb[8] = 0x07 | 0x10; // up-left, square
        usb[9] = 0x02 | 0x40; // R1, L3
        let s = parse(Model::DualSense, true, &usb).unwrap();
        assert_eq!((s.lx, s.ly, s.rx, s.ry, s.l2, s.r2), (5, 6, 7, 8, 100, 101));
        assert_eq!(s.buttons, BTN_UP | BTN_LEFT | BTN_SQUARE | BTN_R1 | BTN_L3);
        // Bluetooth 0x31: one byte further.
        let mut bt = [0u8; 78];
        bt[0] = 0x31;
        bt[2..11].copy_from_slice(&usb[1..10]);
        assert_eq!(parse(Model::DualSense, false, &bt), Some(s));
        // Bluetooth simple report 0x01: DS4 order.
        let mut simple = [0u8; 78];
        simple[0] = 0x01;
        simple[1..10].copy_from_slice(&[5, 6, 7, 8, 0x40, 0x00, 0x00, 1, 2]);
        let t = parse(Model::DualSense, false, &simple).unwrap();
        assert_eq!((t.l2, t.r2, t.buttons), (1, 2, BTN_CIRCLE | BTN_UP));
    }

    #[test]
    fn models_and_unknown_reports() {
        assert_eq!(model(0x054C, 0x09CC), Some(Model::Ds4));
        assert_eq!(model(0x054C, 0x0CE6), Some(Model::DualSense));
        assert_eq!(model(0x045E, 0x028E), None);
        assert_eq!(parse(Model::Ds4, true, &[0x05, 0, 0]), None);
        assert_eq!(parse(Model::Ds4, true, &[0x01, 0, 0]), None);
    }

    /// The wireless adapter with its pad switched off is no pad, and not one
    /// with both sticks in a corner.
    #[test]
    fn an_adapter_without_its_pad() {
        let mut r = [0u8; 64];
        r[0] = 0x01;
        assert!(no_pad(Model::Ds4, &r));
        r[5] = 0x08; // the released d-pad of a pad that is there
        assert!(!no_pad(Model::Ds4, &r));
        assert!(!no_pad(Model::DualSense, &[0x01; 64]));
        assert!(!no_pad(Model::Ds4, &[]));
    }

    #[test]
    fn the_list_names_game_controllers() {
        let dev = |vid, pid, usage, xinput| win::Found { path: vec![0], vid, pid, page: 1, usage, xinput, report_len: 64 };
        let mouse = dev(0x046d, 0xc08b, 2, false);
        assert_eq!(list_text(&[mouse]), "Windows lists no game controller");
        let v = [dev(0x045e, 0x028e, 5, true), dev(0x046d, 0xc08b, 2, false), dev(0x054c, 0x0ce6, 5, false)];
        assert_eq!(list_text(&v), "Windows lists 2 game controllers: 045e:028e (XInput), 054c:0ce6");
    }

    /// This PC's own list is found, and its stamp stands still.
    #[test]
    fn this_pcs_devices() {
        assert_eq!(win::list_stamp(), win::list_stamp());
        for d in win::devices() {
            assert_eq!(d.path.last(), Some(&0));
            assert!(d.report_len >= 16);
        }
    }
}
