//! First start: settings that suit the PC (settings.txt `auto_settings =
//! pending`, as a new file has it; an older file without the line, or with
//! `done`, is left as it is).
//!
//! Before the window opens: the graphics card (DXGI: its vendor and
//! dedicated memory), the processor's threads and the monitor's mode give a
//! tier, and the tier the display mode, the picture's size, the frame-rate
//! limit and the quality preset. Every choice is a setting the game's pages
//! and the launcher show and change.

struct Adapter {
    name: String,
    vendor: u32,
    vram: u64,
}

/// The adapter with the most dedicated memory (the discrete card where
/// there is one).
fn best_adapter() -> Option<Adapter> {
    use windows::Win32::Graphics::Dxgi::*;
    unsafe {
        let f: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let mut best: Option<Adapter> = None;
        let mut i = 0;
        while let Ok(a) = f.EnumAdapters1(i) {
            i += 1;
            let Ok(d) = a.GetDesc1() else { continue };
            // (Software adapters: not a card.)
            if d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
                continue;
            }
            let name = String::from_utf16_lossy(&d.Description[..d.Description.iter().position(|&c| c == 0).unwrap_or(d.Description.len())]);
            let ad = Adapter { name, vendor: d.VendorId, vram: d.DedicatedVideoMemory as u64 };
            if best.as_ref().is_none_or(|b| ad.vram > b.vram) {
                best = Some(ad);
            }
        }
        best
    }
}

/// The primary monitor's mode: width, height, refresh rate.
fn monitor_mode() -> (u32, u32, u32) {
    use windows_sys::Win32::Graphics::Gdi::{DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW};
    unsafe {
        let mut dm: DEVMODEW = std::mem::zeroed();
        dm.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
        if EnumDisplaySettingsW(std::ptr::null(), ENUM_CURRENT_SETTINGS, &mut dm) != 0 {
            return (dm.dmPelsWidth, dm.dmPelsHeight, dm.dmDisplayFrequency);
        }
    }
    (1920, 1080, 60)
}

/// How much the PC can do: 0, 1 or 2 (`tlg_config::table::PRESETS`' low, high and max); its screen's height; whether 60 frames a second suit
/// it; and all that in words, for the log.
fn tier() -> (usize, u32, bool, String) {
    let gpu = best_adapter();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let (mw, mh, hz) = monitor_mode();
    let (vram, vendor, name) = gpu.as_ref().map_or((0, 0, "unknown".to_string()), |g| (g.vram, g.vendor, g.name.clone()));
    let gib = vram as f64 / (1u64 << 30) as f64;
    // (Integrated graphics report little dedicated memory.)
    let tier = if gib >= 7.5 && threads >= 8 {
        2
    } else if gib >= 3.5 {
        1
    } else {
        0
    };
    let vendor = match vendor {
        0x10de => "NVIDIA",
        0x1002 | 0x1022 => "AMD",
        0x8086 => "Intel",
        _ => "other",
    };
    (tier, mh, tier == 2 && threads >= 12 && hz >= 59, format!("{name} ({vendor}, {gib:.1} GiB), {threads} threads, monitor {mw}x{mh} {hz} Hz: tier {tier}"))
}

/// What a first start sets on this PC. (The launcher shows it before that already: `this-pc.txt`.)
pub fn picks() -> Vec<(String, String)> {
    let (tier, height, sixty, _) = tier();
    picked(tier, height, sixty)
}
fn picked(tier: usize, height: u32, sixty: bool) -> Vec<(String, String)> {
    // (The fixed sizes name a height: the width follows the screen's shape.)
    let render = match tier {
        2 => "display",
        1 if height > 1440 => "2560x1440",
        1 => "display",
        _ if height > 900 => "1600x900",
        _ => "display",
    };
    let mut l = vec![("display_mode", "borderless"), ("render_resolution", render), ("frame_cap", if sixty { "60" } else { "game" })];
    let preset = ["low", "high", "max"][tier];
    l.extend(tlg_config::table::PRESETS.iter().filter(|p| p.0 == preset).flat_map(|p| p.1).copied());
    l.into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

/// Picks the settings when due (before the settings are read, and before there is a log). What the log is to say of it.
pub fn first_start(paths: &tlg_config::paths::Paths, safe_mode: bool) -> Option<String> {
    let (mut v, _) = tlg_config::Values::read(paths).ok()?;
    if safe_mode || v.there && v.get("auto_settings") != "pending" {
        return None;
    }
    let (tier, height, sixty, said) = tier();
    let l = picked(tier, height, sixty);
    let set = l.iter().map(|(k, v)| format!("{k} = {v}")).collect::<Vec<_>>().join(", ");
    // (Another value than at first is the player's own, set in the launcher or by hand before the game ever ran.)
    for (k, x) in l.iter().filter(|(k, _)| tlg_config::table::def(k).is_some_and(|d| v.get(k) == d.default)).cloned().collect::<Vec<_>>() {
        let _ = v.put(&k, &x);
    }
    let _ = v.put("auto_settings", "done");
    let r = v.write(paths).map_or_else(|e| format!(" (not written: {e})"), |()| String::new());
    Some(format!("first start: {said} - {set}{r}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whatever the PC: settings there are, at values they take.
    #[test]
    fn a_first_start_picks_what_there_is() {
        for t in 0..3 {
            for (height, sixty) in [(720, false), (1080, false), (1440, true), (2160, false)] {
                let l = picked(t, height, sixty);
                for (k, v) in &l {
                    let d = tlg_config::table::def(k).unwrap();
                    assert_eq!(tlg_config::table::normalize(d, v).as_ref(), Ok(v));
                }
                assert!(l.iter().any(|x| x.0 == "frame_cap" && x.1 == if sixty { "60" } else { "game" }));
            }
        }
        assert!(!picks().is_empty());
    }
}
