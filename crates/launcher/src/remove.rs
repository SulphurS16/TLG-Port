//! Takes the port off the PC: its programs (by the package's own list, and what earlier versions' packages left), its shortcuts, what it made for itself, and at the player's word the saves. The game's files
//! stay; so does whatever else lies in its folders. (After another port, `crates/launcher/src/remove.rs`.)

use std::path::{Path, PathBuf};
use tlg_config::Values;
use tlg_config::game::RELEASES;
use tlg_config::paths::{Layout, PORTABLE_MARKER, Paths};

/// What the port made for the player and for itself: the settings' folder, and the one for what can be made again.
const USER: &[&str] = &["settings.txt", "input.txt", "settings-backups", "trophy-key.txt", "settings.txt.bak", "input.txt.bak"];
const CACHE: &[&str] = &["logs", "runtime", "this-pc.txt", "last-run.txt", "last-run-behind.txt", "running.txt", "pipeline-cache.bin", "pipeline-manifest.bin", "pipeline-manifest.built", "native-pipelines.bin", "native-pipelines.tmp", "programs", "driver.now", "driver.crashed", "ngx", "dlss", "upscalers"];
const SAVES: &[&str] = &["saves", "save-backups"];

/// Removes it all. Ok: nothing is left but what isn't the port's; else what couldn't go.
pub fn remove(p: &Paths, saves: bool) -> Result<(), String> {
    let root = &p.exe_dir;
    let mut left = Vec::new();
    // (Saves in a folder of the player's own choice: known before the settings go.)
    let elsewhere = Values::read(p).ok().map(|v| v.0.get("save_folder")).filter(|f| f != "default").map(PathBuf::from);
    crate::shortcuts::remove_all(&p.shortcuts());
    let gone = |p: &Path, left: &mut Vec<String>| {
        let r = match std::fs::symlink_metadata(p) {
            Ok(m) if m.is_dir() => std::fs::remove_dir_all(p),
            Ok(_) => std::fs::remove_file(p),
            Err(_) => return,
        };
        // (A program that runs can't be deleted on Windows, only moved: out of the way, to the folder for things that go by themselves.)
        let aside = std::env::temp_dir().join(format!("{}-{}", std::process::id(), p.file_name().unwrap_or_default().to_string_lossy()));
        if r.is_err() && std::fs::rename(p, aside).is_err() {
            left.push(p.file_name().unwrap_or_default().to_string_lossy().into_owned());
        }
    };
    USER.iter().chain(if saves { SAVES } else { &[] }).for_each(|n| gone(&p.user.join(n), &mut left));
    CACHE.iter().for_each(|n| gone(&p.cache.join(n), &mut left));
    if let Some(d) = elsewhere.filter(|_| saves) {
        // (Only what is this game's there.)
        for (t, _) in RELEASES {
            gone(&d.join("1").join(t), &mut left);
            gone(&d.join(format!("trophies-{t}.txt")), &mut left);
        }
        let _ = std::fs::remove_dir(d.join("1"));
        let _ = std::fs::remove_dir(&d);
    }
    // NVIDIA's file, which the launcher fetched or the player put there for the port.
    gone(&root.join("upscalers").join(crate::dlss::FILE), &mut left);
    // (And the copy of it that NVIDIA's driver wants beside the program.)
    gone(&root.join(crate::dlss::FILE), &mut left);
    let mut names = crate::update::leftovers(root);
    names.extend(crate::update::installed(root));
    for n in &names {
        gone(&root.join(n), &mut left);
    }
    // Folders of the package's that are empty now, the deepest first; then the port's own, if nothing of the player's is in them.
    let mut folders: Vec<&Path> = names.iter().flat_map(|n| Path::new(n).ancestors().skip(1)).filter(|p| !p.as_os_str().is_empty()).chain([Path::new("upscalers")]).collect();
    folders.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
    for d in folders {
        let _ = std::fs::remove_dir(root.join(d));
    }
    gone(&root.join(".update"), &mut left);
    for d in [&p.user, &p.cache] {
        let _ = std::fs::remove_dir(d);
    }
    // (While something of the player's is left in a portable install's folder, it stays one.)
    if p.layout == Layout::Portable && !p.user.exists() {
        gone(&root.join(PORTABLE_MARKER), &mut left);
    }
    let _ = std::fs::remove_dir(root);
    if left.is_empty() { Ok(()) } else { Err(left.join(", ")) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paths(d: &Path, layout: Layout) -> Paths {
        let (user, cache) = if layout == Layout::Portable { (d.join("port/user"), d.join("port/user")) } else { (d.join("Roaming"), d.join("Local")) };
        Paths { layout, exe_dir: d.join("port"), user, game_root: cache.join("game"), cache }
    }

    #[test]
    fn what_is_the_players_stays() {
        for layout in [Layout::Portable, Layout::User] {
            let d = std::env::temp_dir().join(format!("tlg-launcher-remove-{layout:?}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&d);
            let p = paths(&d, layout);
            let put = |f: PathBuf, t: &str| {
                std::fs::create_dir_all(f.parent().unwrap()).unwrap();
                std::fs::write(f, t).unwrap();
            };
            put(p.exe_dir.join("files.txt"), "tlg.exe\nupscalers/a/x.dll\nfiles.txt\n../outside.txt\nuser/saves\n");
            for n in ["tlg.exe", "upscalers/a/x.dll", "upscalers/nvngx_dlss.dll", "upscalers/sl.dlss.dll", "portable.txt", "CUSA03627/eboot.bin", "my notes.txt"] {
                put(p.exe_dir.join(n), "x");
            }
            let own = d.join("My Saves");
            put(p.settings_file(), &format!("save_folder = {}\n", own.display()));
            for f in [p.logs().join("1/tlg.log"), p.saves().join("1/x"), p.save_backups().join("20261015-120000/sdmemory/memory.dat"), p.game_root.join("CUSA03627/eboot.bin"), own.join("1/CUSA03627/x"), own.join("1/CUSA00001/x")] {
                put(f, "x");
            }
            remove(&p, false).unwrap();
            let there = |f: PathBuf| f.exists();
            assert!(!["tlg.exe", "files.txt", "upscalers"].iter().any(|n| there(p.exe_dir.join(n))) && !there(p.settings_file()) && !there(p.logs()));
            assert!(there(p.saves().join("1/x")) && there(p.save_backups()) && there(p.game_root.join("CUSA03627/eboot.bin")) && there(own.join("1/CUSA03627/x")));
            assert!(["CUSA03627/eboot.bin", "my notes.txt", "portable.txt"].iter().all(|n| there(p.exe_dir.join(n))));
            // The saves too, at the player's word, wherever they are; another game's beside them stay.
            put(p.exe_dir.join("files.txt"), "files.txt\n");
            put(p.settings_file(), &format!("save_folder = {}\n", own.display()));
            remove(&p, true).unwrap();
            assert!(!there(p.saves()) && !there(p.save_backups()) && !there(own.join("1/CUSA03627")) && there(own.join("1/CUSA00001/x")) && there(p.game_root.join("CUSA03627/eboot.bin")));
            // Nothing of the player's left: no folder of the port's either.
            std::fs::remove_dir_all(&d).unwrap();
            put(p.exe_dir.join("files.txt"), "files.txt\n");
            put(p.exe_dir.join("portable.txt"), "");
            put(p.settings_file(), "");
            remove(&p, true).unwrap();
            assert!(!p.user.exists() && !p.cache.exists());
            assert_eq!(p.exe_dir.exists(), layout != Layout::Portable, "{layout:?}");
            let _ = std::fs::remove_dir_all(&d);
        }
    }
}
