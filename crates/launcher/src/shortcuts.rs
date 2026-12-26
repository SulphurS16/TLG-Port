//! Shortcuts to the launcher, made at the player's word: on the desktop, and in the system's menu of programs. Each one made is listed in the profile's `shortcuts.txt` with the program it leads to, so that
//! all the port put there goes again with it, and nothing else, and so that they lead to the new version when that was unzipped into another folder (`follow`). `TLG_SHORTCUTS=<folder>`: the desktop and the
//! menu are that folder's `Desktop` and `Programs` (tests). (From another port; `follow` is new.)

use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Desktop,
    Menu,
}

const TITLE: &str = tlg_config::NAME;

/// Shortcuts can be made on this system.
pub fn offered() -> bool {
    cfg!(any(windows, target_os = "linux"))
}

/// The shortcuts made, each with the program it leads to.
fn listed(list: &Path) -> Vec<(PathBuf, PathBuf)> {
    let line = |l: &str| l.split_once('\t').map(|(f, p)| (PathBuf::from(f), PathBuf::from(p)));
    files::read(list).ok().flatten().map(|t| t.lines().filter_map(line).collect()).unwrap_or_default()
}
fn set_list(list: &Path, files: &[(PathBuf, PathBuf)]) {
    let text: String = files.iter().map(|(f, p)| format!("{}\t{}\n", f.display(), p.display())).collect();
    let _ = if text.is_empty() { std::fs::remove_file(list) } else { files::replace(list, text.as_bytes()) };
}

/// The folder of a place (the test folder's under `TLG_SHORTCUTS`).
fn folder(place: Place) -> Option<PathBuf> {
    match std::env::var_os("TLG_SHORTCUTS") {
        Some(t) => Some(PathBuf::from(t).join(if place == Place::Desktop { "Desktop" } else { "Programs" })),
        None => system_folder(place),
    }
}
fn file(place: Place) -> Option<PathBuf> {
    folder(place).map(|d| d.join(file_name(TITLE)))
}
pub fn has(place: Place) -> bool {
    file(place).is_some_and(|f| f.is_file())
}

#[cfg(windows)]
fn system_folder(place: Place) -> Option<PathBuf> {
    use windows_sys::Win32::System::Com::CoTaskMemFree;
    use windows_sys::Win32::UI::Shell::{FOLDERID_Desktop, FOLDERID_Programs, SHGetKnownFolderPath};
    let id = if place == Place::Desktop { FOLDERID_Desktop } else { FOLDERID_Programs };
    let mut p: *mut u16 = std::ptr::null_mut();
    // SAFETY: the system's own string, read and given back.
    unsafe {
        let ok = SHGetKnownFolderPath(&id, 0, std::ptr::null_mut(), &mut p) == 0 && !p.is_null();
        let path = ok.then(|| {
            let n = (0..).take_while(|&i| *p.add(i) != 0).count();
            PathBuf::from(String::from_utf16_lossy(std::slice::from_raw_parts(p, n)))
        });
        CoTaskMemFree(p as *const _);
        path
    }
}

#[cfg(not(windows))]
fn system_folder(place: Place) -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    Some(match place {
        // (The desktop's own name where the system's settings give one.)
        Place::Desktop => std::env::var_os("XDG_DESKTOP_DIR").map(PathBuf::from).unwrap_or_else(|| home.join("Desktop")),
        Place::Menu => std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|| home.join(".local").join("share")).join("applications"),
    })
}

/// Makes a place's shortcut to a program, or takes it away. `list`: where the port notes what it made.
pub fn set(place: Place, on: bool, program: &Path, list: &Path) -> Result<(), String> {
    let f = file(place).ok_or("There is no place for it here.")?;
    let mut l = listed(list);
    l.retain(|x| x.0 != f);
    if on {
        std::fs::create_dir_all(f.parent().unwrap()).map_err(|e| e.to_string())?;
        write_link(&f, program, "", TITLE)?;
        l.push((f, program.to_path_buf()));
    } else if let Err(e) = std::fs::remove_file(&f)
        && e.kind() != std::io::ErrorKind::NotFound
    {
        return Err(e.to_string());
    }
    set_list(list, &l);
    Ok(())
}

/// The shortcuts that are still there lead to this program from now on: a version unzipped into a folder of its own takes them over.
pub fn follow(program: &Path, list: &Path) {
    let mut l = listed(list);
    let mut changed = false;
    for (f, p) in l.iter_mut().filter(|(f, p)| p != program && f.is_file()) {
        if write_link(f, program, "", TITLE).is_ok() {
            *p = program.to_path_buf();
            changed = true;
        }
    }
    if changed {
        set_list(list, &l);
    }
}

/// Takes away every shortcut the port made.
pub fn remove_all(list: &Path) {
    for (f, _) in listed(list) {
        let _ = std::fs::remove_file(&f);
    }
    let _ = std::fs::remove_file(list);
}

fn file_name(title: &str) -> String {
    if cfg!(windows) { format!("{title}.lnk") } else { format!("{}.desktop", title.to_lowercase().replace(['(', ')'], "").replace(' ', "-")) }
}

/// A Windows shortcut (the system's own shell link, saved by it).
#[cfg(windows)]
fn write_link(file: &Path, exe: &Path, args: &str, title: &str) -> Result<(), String> {
    use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoUninitialize, IPersistFile};
    use windows::Win32::UI::Shell::{IShellLinkW, ShellLink};
    use windows::core::{HSTRING, Interface};
    let h = |p: &Path| HSTRING::from(p.as_os_str());
    // SAFETY: COM on this thread for the time of the call; the objects are the system's, released when dropped.
    unsafe {
        let init = CoInitializeEx(None, COINIT_APARTMENTTHREADED).is_ok();
        let r = (|| -> windows::core::Result<()> {
            let link: IShellLinkW = CoCreateInstance(&ShellLink, None, CLSCTX_INPROC_SERVER)?;
            link.SetPath(&h(exe))?;
            link.SetArguments(&HSTRING::from(args))?;
            link.SetWorkingDirectory(&h(exe.parent().unwrap_or(exe)))?;
            link.SetDescription(&HSTRING::from(title))?;
            link.SetIconLocation(&h(exe), 0)?;
            link.cast::<IPersistFile>()?.Save(&h(file), true)
        })();
        if init {
            CoUninitialize();
        }
        r.map_err(|e| e.message().to_string())
    }
}

/// A desktop entry (freedesktop.org), as Linux's desktops and menus read them.
#[cfg(not(windows))]
fn write_link(file: &Path, exe: &Path, args: &str, title: &str) -> Result<(), String> {
    let quoted = format!("\"{}\"", exe.display().to_string().replace('\\', "\\\\").replace('"', "\\\""));
    let text = format!(
        "[Desktop Entry]\nType=Application\nName={title}\nExec={quoted}{}\nPath={}\nTerminal=false\nCategories=Game;\n",
        if args.is_empty() { String::new() } else { format!(" {args}") },
        exe.parent().unwrap_or(exe).display()
    );
    std::fs::write(file, text).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(file, std::fs::Permissions::from_mode(0o755));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Made, led on to a new version's folder, and gone, and only what was made. (In a folder of the test's own; the objects that make them are the system's.)
    #[test]
    fn shortcuts_follow_the_newest_version() {
        let d = std::env::temp_dir().join(format!("tlg-launcher-shortcuts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        // (No other test of this crate asks for the desktop.)
        unsafe { std::env::set_var("TLG_SHORTCUTS", &d) };
        let (list, old, new) = (d.join("shortcuts.txt"), d.join("old").join("tlg-launcher.exe"), d.join("new").join("tlg-launcher.exe"));
        if !offered() {
            return;
        }
        assert!(!has(Place::Desktop));
        set(Place::Desktop, true, &old, &list).unwrap();
        set(Place::Menu, true, &old, &list).unwrap();
        assert!(has(Place::Desktop) && has(Place::Menu) && listed(&list).iter().all(|l| l.1 == old));
        let first = std::fs::read(file(Place::Desktop).unwrap()).unwrap();
        follow(&new, &list);
        assert!(listed(&list).iter().all(|l| l.1 == new) && std::fs::read(file(Place::Desktop).unwrap()).unwrap() != first);
        set(Place::Desktop, false, &new, &list).unwrap();
        assert!(!has(Place::Desktop) && listed(&list).len() == 1);
        // (One the player took away isn't made again.)
        std::fs::remove_file(file(Place::Menu).unwrap()).unwrap();
        follow(&old, &list);
        assert!(!has(Place::Menu));
        remove_all(&list);
        assert!(!list.exists());
        std::fs::remove_dir_all(&d).unwrap();
    }
}
