//! The screens of this PC as the setting `monitor` names them (Windows' own device names, `\\.\DISPLAY2`), with what players call them, and the sizes and rates each can show. On other systems the launcher
//! asks SDL, and a screen is called by its name.

/// A screen.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Screen {
    /// What `monitor` keeps.
    pub key: String,
    /// What the player reads; the second of one name is `name (2)`.
    pub name: String,
    pub primary: bool,
    pub size: (u32, u32),
    pub hz: u32,
    /// Its room for windows, without the taskbar.
    pub work: (u32, u32),
    /// Width, height and rate it can show, the largest and fastest first.
    pub modes: Vec<(u32, u32, u32)>,
    /// Whether the system shows it in HDR now. (None: not known.)
    pub hdr: Option<bool>,
}

/// Screens of one name are told apart.
pub fn tell_apart(l: &mut [Screen]) {
    for i in 0..l.len() {
        let same = l[..i].iter().filter(|o| o.name == l[i].name || o.name.strip_suffix(')').and_then(|n| n.rsplit_once(" (")).is_some_and(|n| n.0 == l[i].name)).count();
        if same > 0 {
            l[i].name = format!("{} ({})", l[i].name, same + 1);
        }
    }
}

/// The screens, the main one first. (Elsewhere than on Windows none: whoever has a window there knows them.)
#[cfg(not(windows))]
pub fn list() -> Vec<Screen> {
    Vec::new()
}

#[cfg(windows)]
pub fn list() -> Vec<Screen> {
    use windows_sys::Win32::Foundation::{LPARAM, RECT};
    use windows_sys::Win32::Graphics::Gdi::*;

    unsafe extern "system" fn each(h: HMONITOR, _: HDC, _: *mut RECT, to: LPARAM) -> windows_sys::core::BOOL {
        // SAFETY: the list given below, for the time of the call.
        unsafe { (*(to as *mut Vec<HMONITOR>)).push(h) };
        1
    }
    let mut found: Vec<HMONITOR> = Vec::new();
    // SAFETY: the list outlives the call.
    unsafe { EnumDisplayMonitors(std::ptr::null_mut(), std::ptr::null(), Some(each), &mut found as *mut _ as LPARAM) };
    let names = names();
    let mut out = Vec::new();
    for h in found {
        // SAFETY: records of the sizes they say they have, and a name ending in 0.
        unsafe {
            let mut m: MONITORINFOEXW = std::mem::zeroed();
            m.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
            if GetMonitorInfoW(h, &mut m as *mut _ as *mut MONITORINFO) == 0 {
                continue;
            }
            let mode = |n: u32| {
                let mut d: DEVMODEW = std::mem::zeroed();
                d.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
                (EnumDisplaySettingsW(m.szDevice.as_ptr(), n, &mut d) != 0).then_some((d.dmPelsWidth, d.dmPelsHeight, d.dmDisplayFrequency, d.dmBitsPerPel))
            };
            let mut modes: Vec<(u32, u32, u32)> = (0..).map_while(mode).filter(|d| d.3 == 32 && d.0 >= 800 && d.1 >= 600).map(|d| (d.0, d.1, d.2)).collect();
            modes.sort_unstable_by_key(|m| std::cmp::Reverse((m.0 as u64 * m.1 as u64, m.0, m.2)));
            modes.dedup();
            let (key, work, all) = (text(&m.szDevice), m.monitorInfo.rcWork, m.monitorInfo.rcMonitor);
            let whole = |r: RECT| ((r.right - r.left).max(0) as u32, (r.bottom - r.top).max(0) as u32);
            let now = mode(ENUM_CURRENT_SETTINGS);
            let name = names.iter().find(|n| n.0 == key).map(|n| n.1.clone()).filter(|n| !n.trim().is_empty()).unwrap_or_else(|| key.trim_start_matches(r"\\.\").to_string());
            let hdr = names.iter().find(|n| n.0 == key).map(|n| n.2);
            out.push(Screen { name, primary: m.monitorInfo.dwFlags & 1 != 0, size: now.map_or(whole(all), |d| (d.0, d.1)), hz: now.map_or(0, |d| d.2), work: whole(work), modes, key, hdr });
        }
    }
    out.sort_by_key(|s| !s.primary);
    tell_apart(&mut out);
    out
}

/// How many pictures a second a screen shows, to the thousandth (59.94 is none of 60). None: nobody says.
#[cfg(not(windows))]
pub fn rate(_key: &str) -> Option<f64> {
    None
}
#[cfg(windows)]
pub fn rate(key: &str) -> Option<f64> {
    use windows_sys::Win32::Devices::Display::*;
    let (mut n, mut k) = (0u32, 0u32);
    // SAFETY: lists as long as Windows asks for, and records of the sizes they say they have.
    unsafe {
        if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut n, &mut k) != 0 {
            return None;
        }
        let (mut paths, mut modes) = (vec![DISPLAYCONFIG_PATH_INFO::default(); n as usize], vec![DISPLAYCONFIG_MODE_INFO::default(); k as usize]);
        if QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &mut n, paths.as_mut_ptr(), &mut k, modes.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return None;
        }
        // (Several screens can show the same picture: the slowest counts.)
        paths
            .iter()
            .take(n as usize)
            .filter(|p| {
                let mut from = DISPLAYCONFIG_SOURCE_DEVICE_NAME::default();
                from.header = DISPLAYCONFIG_DEVICE_INFO_HEADER { r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME, size: std::mem::size_of_val(&from) as u32, adapterId: p.sourceInfo.adapterId, id: p.sourceInfo.id };
                DisplayConfigGetDeviceInfo(&mut from.header) == 0 && text(&from.viewGdiDeviceName) == key
            })
            .map(|p| p.targetInfo.refreshRate)
            .filter(|r| r.Numerator != 0 && r.Denominator != 0)
            .map(|r| r.Numerator as f64 / r.Denominator as f64)
            .reduce(f64::min)
    }
}

#[cfg(windows)]
fn text(w: &[u16]) -> String {
    String::from_utf16_lossy(&w[..w.iter().position(|c| *c == 0).unwrap_or(w.len())])
}

/// Device names with the names the screens' makers gave them, and whether each is shown in HDR.
#[cfg(windows)]
fn names() -> Vec<(String, String, bool)> {
    use windows_sys::Win32::Devices::Display::*;
    let (mut n, mut k) = (0u32, 0u32);
    let mut out = Vec::new();
    // SAFETY: lists as long as Windows asks for, and records of the sizes they say they have.
    unsafe {
        if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut n, &mut k) != 0 {
            return out;
        }
        let (mut paths, mut modes) = (vec![DISPLAYCONFIG_PATH_INFO::default(); n as usize], vec![DISPLAYCONFIG_MODE_INFO::default(); k as usize]);
        if QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &mut n, paths.as_mut_ptr(), &mut k, modes.as_mut_ptr(), std::ptr::null_mut()) != 0 {
            return out;
        }
        for p in paths.iter().take(n as usize) {
            let mut from = DISPLAYCONFIG_SOURCE_DEVICE_NAME::default();
            from.header = DISPLAYCONFIG_DEVICE_INFO_HEADER { r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME, size: std::mem::size_of_val(&from) as u32, adapterId: p.sourceInfo.adapterId, id: p.sourceInfo.id };
            let mut to = DISPLAYCONFIG_TARGET_DEVICE_NAME::default();
            to.header = DISPLAYCONFIG_DEVICE_INFO_HEADER { r#type: DISPLAYCONFIG_DEVICE_INFO_GET_TARGET_NAME, size: std::mem::size_of_val(&to) as u32, adapterId: p.targetInfo.adapterId, id: p.targetInfo.id };
            if DisplayConfigGetDeviceInfo(&mut from.header) == 0 && DisplayConfigGetDeviceInfo(&mut to.header) == 0 {
                out.push((text(&from.viewGdiDeviceName), text(&to.monitorFriendlyDeviceName), hdr_of(p).1));
            }
        }
    }
    out
}

/// Whether a display can show HDR, and whether Windows shows it in HDR now. An ordinary display whose colours Windows manages by itself
/// (Windows 11's automatic colours) has "advanced colour" on as well and is none: the older question can't tell them apart but by its bit for
/// that, the newer one says it outright. (From another port, `crates/dsconfig/src/display.rs`.)
///
/// # Safety
/// `p` is one of the system's own, as it gave them (`QueryDisplayConfig`).
#[cfg(windows)]
pub unsafe fn hdr_of(p: &windows_sys::Win32::Devices::Display::DISPLAYCONFIG_PATH_INFO) -> (bool, bool) {
    use windows_sys::Win32::Devices::Display::*;
    /// Windows 11 24H2's answer (`DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2`, kind 15).
    #[repr(C)]
    struct Newer {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER,
        bits: u32,
        encoding: i32,
        per_channel: u32,
        /// 0 ordinary, 1 wide colours, 2 HDR.
        mode: i32,
    }
    unsafe {
        let mut n: Newer = std::mem::zeroed();
        (n.header.r#type, n.header.size) = (15, std::mem::size_of::<Newer>() as u32);
        (n.header.adapterId, n.header.id) = (p.targetInfo.adapterId, p.targetInfo.id);
        if DisplayConfigGetDeviceInfo(&mut n.header) == 0 {
            return (n.bits & 1 << 4 != 0, n.mode == 2);
        }
        let mut o: DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO = std::mem::zeroed();
        (o.header.r#type, o.header.size) = (DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO, std::mem::size_of::<DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO>() as u32);
        (o.header.adapterId, o.header.id) = (p.targetInfo.adapterId, p.targetInfo.id);
        if DisplayConfigGetDeviceInfo(&mut o.header) == 0 { hdr_by(o.Anonymous.value) } else { (false, false) }
    }
}

/// The older answer's bits: 0 the display takes it, 1 on, 2 wide colours only, 3 switched off by force.
#[cfg(windows)]
pub fn hdr_by(v: u32) -> (bool, bool) {
    (v & 1 != 0, v & 0b1110 == 0b0010)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screens_of_one_name_are_told_apart() {
        let mut l: Vec<Screen> = ["A", "B", "A", "A"].map(|n| Screen { name: n.into(), ..Screen::default() }).into();
        tell_apart(&mut l);
        assert_eq!(l.iter().map(|s| s.name.as_str()).collect::<Vec<_>>(), ["A", "B", "A (2)", "A (3)"]);
    }

    /// Whatever screens this PC has: each has a name and shows what it says it can.
    #[test]
    fn this_pcs_screens() {
        for s in list() {
            assert!(rate(&s.key).is_none_or(|r| (r - s.hz as f64).abs() < 1.1), "{s:?} {:?}", rate(&s.key));
            assert!(!s.key.is_empty() && !s.name.is_empty() && s.size.0 > 0 && s.modes.windows(2).all(|m| m[0] != m[1]), "{s:?}");
        }
    }
}
