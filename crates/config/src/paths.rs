//! Where a build keeps its files.
//!
//! - Development checkout (the executable under a directory holding the
//!   workspace's `Cargo.toml` and `crates\`; in a release build `local\`
//!   too): everything in `<root>\local` (git-ignored), runs in `local\runs`.
//! - Portable (`portable.txt` beside the executable, or `TLG_HOME=<dir>`):
//!   everything in `<exe dir>\user` (or `<dir>`).
//! - Installed release (no checkout around it, or `tlg-release.txt` beside
//!   the executable, as packages up to 0.5.0 had): settings, bindings and
//!   saves in `%APPDATA%\TLG`,
//!   caches and logs in `%LOCALAPPDATA%\TLG`; game folders not set in the
//!   settings are looked for in `%LOCALAPPDATA%\TLG\game`. (Linux:
//!   `~/.local/share/TLG` and `~/.cache/TLG`, or where the system's own
//!   variables put them; macOS: `~/Library/Application Support/TLG` and
//!   `~/Library/Caches/TLG`.)

use std::path::{Path, PathBuf};

pub const RELEASE_MARKER: &str = "tlg-release.txt";
pub const PORTABLE_MARKER: &str = "portable.txt";
/// A portable install's folder for everything it keeps.
pub const PORTABLE_DIR: &str = "user";
/// The programs' names.
pub const GAME: &str = "tlg";
pub const LAUNCHER: &str = "tlg-launcher";

/// A program of the port's in a folder, by its name on this system.
pub fn program(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
}

/// The base application's and the update's folder names under `game_root`.
pub const BASE_DIR: &str = "CUSA03627";
pub const UPDATE_DIR: &str = "CUSA03627-patch";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Dev,
    Portable,
    User,
}

#[derive(Clone, Debug)]
pub struct Paths {
    pub layout: Layout,
    /// The executable's directory.
    pub exe_dir: PathBuf,
    /// Settings, bindings, saves and their backups.
    pub user: PathBuf,
    /// Pipeline cache, the guest's runtime directories, logs.
    pub cache: PathBuf,
    /// Where game folders not set in the settings are looked for.
    pub game_root: PathBuf,
}

/// A release build (`TLG_RELEASE_BUILD` set while tools/release/package.py builds
/// it): a checkout around the executable counts only with its `local\`, so
/// that a player who builds things of their own is still a player. (Never by a
/// folder `local` alone: the owner's `AppData` has one.)
const RELEASE_BUILD: bool = option_env!("TLG_RELEASE_BUILD").is_some();

fn dev_root(dir: &Path, strict: bool) -> Option<PathBuf> {
    let mut p = Some(dir);
    while let Some(d) = p {
        if d.join("Cargo.toml").is_file() && d.join("crates").is_dir() && (!strict || d.join("local").is_dir()) {
            return Some(d.to_path_buf());
        }
        p = d.parent();
    }
    None
}

impl Paths {
    pub fn for_exe(exe: &Path) -> Paths {
        let exe_dir = exe.parent().map(Path::to_path_buf).unwrap_or_default();
        let portable = |dir: PathBuf| Paths { layout: Layout::Portable, exe_dir: exe_dir.clone(), user: dir.clone(), cache: dir.clone(), game_root: dir.join("game") };
        if let Some(home) = std::env::var_os("TLG_HOME").filter(|h| !h.is_empty()) {
            return portable(PathBuf::from(home));
        }
        if exe_dir.join(PORTABLE_MARKER).is_file() {
            return portable(exe_dir.join(PORTABLE_DIR));
        }
        if !exe_dir.join(RELEASE_MARKER).is_file() {
            if let Some(root) = dev_root(&exe_dir, RELEASE_BUILD) {
                let local = root.join("local");
                return Paths { layout: Layout::Dev, exe_dir, user: local.clone(), cache: local.clone(), game_root: local.join("game") };
            }
        }
        Paths::installed(&exe_dir)
    }

    /// The installed release's paths (`%APPDATA%\TLG`, `%LOCALAPPDATA%\TLG`)
    /// for a program in `exe_dir`, whatever its layout.
    pub fn installed(exe_dir: &Path) -> Paths {
        let set = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
        let home = |rest: &str| set("HOME").map(|h| h.join(rest));
        let (user, cache) = if cfg!(windows) {
            (set("APPDATA"), set("LOCALAPPDATA"))
        } else if cfg!(target_os = "macos") {
            (home("Library/Application Support"), home("Library/Caches"))
        } else {
            (set("XDG_DATA_HOME").or_else(|| home(".local/share")), set("XDG_CACHE_HOME").or_else(|| home(".cache")))
        };
        let place = |d: Option<PathBuf>| d.unwrap_or_else(|| exe_dir.to_path_buf()).join("TLG");
        let (user, cache) = (place(user), place(cache));
        Paths { layout: Layout::User, exe_dir: exe_dir.to_path_buf(), user, game_root: cache.join("game"), cache }
    }

    pub fn current() -> Paths {
        Paths::for_exe(&std::env::current_exe().unwrap_or_default())
    }

    pub fn settings_file(&self) -> PathBuf {
        self.user.join("settings.txt")
    }

    pub fn input_file(&self) -> PathBuf {
        self.user.join("input.txt")
    }

    pub fn saves(&self) -> PathBuf {
        self.user.join("saves")
    }

    /// Copies of earlier saves (`saves::backup`), newest last by name.
    pub fn save_backups(&self) -> PathBuf {
        self.user.join("save-backups")
    }

    /// One directory per run (log, crash report, screenshots).
    pub fn logs(&self) -> PathBuf {
        match self.layout {
            Layout::Dev => self.cache.join("runs"),
            _ => self.cache.join("logs"),
        }
    }

    /// How many run directories to keep.
    pub fn logs_kept(&self) -> usize {
        match self.layout {
            Layout::Dev => 30,
            _ => 10,
        }
    }

    pub fn runtime(&self) -> PathBuf {
        self.cache.join("runtime")
    }

    pub fn pipeline_cache(&self) -> PathBuf {
        self.cache.join("pipeline-cache.bin")
    }

    pub fn default_base(&self) -> PathBuf {
        self.game_root.join(BASE_DIR)
    }

    pub fn default_update(&self) -> PathBuf {
        self.game_root.join(UPDATE_DIR)
    }

    /// Copies of the settings from before a reset (`values::keep`).
    pub fn settings_backups(&self) -> PathBuf {
        self.user.join("settings-backups")
    }

    /// How the last run ended, and which process runs now: `running <process>`, `ended` or `fault`, then what the player is to know.
    /// (Runs nobody is to see, tests, keep a file of their own.)
    pub fn last_run(&self) -> PathBuf {
        self.cache.join(if std::env::var_os("TLG_BEHIND").is_some() { "last-run-behind.txt" } else { "last-run.txt" })
    }

    /// What the game found this PC to offer (`table::Here`).
    pub fn this_pc(&self) -> PathBuf {
        self.cache.join("this-pc.txt")
    }

    /// Upscalers' libraries that didn't come with the port: NVIDIA's for DLSS, which the launcher fetches. Among the player's things, so that every later version finds it.
    pub fn upscalers(&self) -> PathBuf {
        self.cache.join("upscalers")
    }

    /// What came of the last start with what DLSS asks of the graphics driver.
    pub fn dlss_trials(&self) -> crate::trials::Trials {
        crate::trials::Trials::at(self.cache.join("dlss"))
    }

    /// That the Reshelve Launcher is out, from when the launcher was told so. (Beside what else the port makes for itself: whoever removes the port removes that folder.)
    pub fn reshelve(&self) -> PathBuf {
        self.runtime().join("reshelve.txt")
    }

    /// The shortcuts the launcher made.
    pub fn shortcuts(&self) -> PathBuf {
        self.user.join("shortcuts.txt")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts() {
        let tmp = std::env::temp_dir().join(format!("tlg-config-paths-{}", std::process::id()));
        let dev = tmp.join("checkout");
        std::fs::create_dir_all(dev.join("local")).unwrap();
        std::fs::create_dir_all(dev.join("crates")).unwrap();
        std::fs::write(dev.join("Cargo.toml"), "").unwrap();
        std::fs::create_dir_all(dev.join("target").join("release")).unwrap();
        let exe = dev.join("target").join("release").join("tlg.exe");
        // (TLG_HOME would override every layout.)
        if std::env::var_os("TLG_HOME").is_none() {
            let p = Paths::for_exe(&exe);
            assert_eq!(p.layout, Layout::Dev);
            assert_eq!(p.user, dev.join("local"));
            assert_eq!(p.logs(), dev.join("local").join("runs"));
            assert_eq!(p.default_base(), dev.join("local").join("game").join(BASE_DIR));

            let rel = dev.join("dist").join("TLG");
            std::fs::create_dir_all(&rel).unwrap();
            std::fs::write(rel.join(RELEASE_MARKER), "").unwrap();
            let p = Paths::for_exe(&rel.join("tlg.exe"));
            assert_eq!(p.layout, Layout::User);
            assert!(p.user.ends_with("TLG") && p.cache.ends_with("TLG"));

            std::fs::write(rel.join(PORTABLE_MARKER), "").unwrap();
            let p = Paths::for_exe(&rel.join("tlg.exe"));
            assert_eq!(p.layout, Layout::Portable);
            assert_eq!(p.user, rel.join("user"));
            assert_eq!(p.logs(), rel.join("user").join("logs"));
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn strict_checkout() {
        let tmp = std::env::temp_dir().join(format!("tlg-config-strict-{}", std::process::id()));
        let game = tmp.join("Games").join("TLG-Port");
        std::fs::create_dir_all(&game).unwrap();
        // (A stray local folder above a player's folder.)
        std::fs::create_dir_all(tmp.join("local")).unwrap();
        assert!([true, false].iter().all(|s| dev_root(&game, *s).is_none()));
        std::fs::write(tmp.join("Cargo.toml"), "").unwrap();
        std::fs::create_dir_all(tmp.join("crates")).unwrap();
        assert!([true, false].iter().all(|s| dev_root(&game, *s) == Some(tmp.clone())));
        std::fs::remove_dir_all(tmp.join("local")).unwrap();
        assert_eq!((dev_root(&game, true), dev_root(&game, false)), (None, Some(tmp.clone())));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
