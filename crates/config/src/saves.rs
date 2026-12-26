//! The game's save folder and its backups.
//!
//! The title keeps its progress in save-data memory, stored by the runtime
//! as `saves\<user>\<title id>\sdmemory\memory.dat` (by the release's
//! number, such as CUSA03627 for America's; + `memory.dat.bak`, the
//! previous write, and `sce_sys\param.bin`). Before it replaces the file the
//! runtime copies the previous one into `save-backups\<UTC stamp>\` (at
//! most one copy per few minutes, as many kept as the setting `save_backups`
//! says); the launcher lists those copies, puts one back and takes in a
//! decrypted save from elsewhere, each time keeping the save as it was.

use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub const TITLE: &str = "CUSA03627";
/// Whether a folder's name is a release's number.
pub fn is_title(name: &str) -> bool {
    name.len() == 9 && name.starts_with("CUSA") && name[4..].bytes().all(|b| b.is_ascii_digit())
}
/// The size of the game's save-data memory, and how it begins: its own size, but for the eight bytes that say it.
const MEMORY: u64 = 1 << 20;
/// The files of a save (relative to its sdmemory folder).
const FILES: &[&str] = &["memory.dat", "memory.dat.bak", "sce_sys/param.bin", "sce_sys/icon0.png"];

#[derive(Clone, Debug)]
pub struct SaveInfo {
    /// The sdmemory folder (a save) or the backup folder.
    pub dir: PathBuf,
    pub modified: Option<SystemTime>,
    /// The checkpoint's stage and scene, e.g. s02_TricosCave /
    /// s02_02_Care_Step2_001.
    pub stage: Option<String>,
    pub scene: Option<String>,
}

/// The sdmemory folders under `saves` (one per user id and title).
pub fn memory_dirs(saves: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(saves)
        .into_iter()
        .flatten()
        .flatten()
        .flat_map(|e| std::fs::read_dir(e.path()).into_iter().flatten().flatten())
        .filter(|e| is_title(&e.file_name().to_string_lossy()))
        .map(|e| e.path().join("sdmemory"))
        .filter(|d| d.join("memory.dat").is_file() || d.join("memory.dat.bak").is_file())
        .collect();
    v.sort();
    v
}

/// The memory folder of the first user (`saves\1\...` unless only another
/// user has one); of its titles the one saved last (each release's saves lie apart).
pub fn main_memory_dir(saves: &Path) -> PathBuf {
    let dirs = memory_dirs(saves);
    let user = |d: &Path| d.parent().and_then(Path::parent).map(Path::to_path_buf);
    let first = dirs.first().and_then(|d| user(d));
    let saved = |d: &Path| std::fs::metadata(d.join("memory.dat")).or_else(|_| std::fs::metadata(d.join("memory.dat.bak"))).and_then(|m| m.modified()).ok();
    dirs.iter().filter(|d| user(d) == first).max_by_key(|d| saved(d)).cloned().unwrap_or_else(|| saves.join("1").join(TITLE).join("sdmemory"))
}

fn lp_string(d: &[u8], at: usize) -> Option<(String, usize)> {
    let n = u32::from_le_bytes(d.get(at..at + 4)?.try_into().ok()?) as usize;
    if n == 0 || n > 256 {
        return None;
    }
    let s = d.get(at + 4..at + 4 + n)?;
    s.iter().all(|c| c.is_ascii_graphic()).then(|| (String::from_utf8_lossy(s).into_owned(), at + 4 + n))
}

/// The checkpoint (stage, scene) recorded in save-data memory: the
/// GameProgress block's symbol table holds "Stage", <stage>, "Scene",
/// <scene> as length-prefixed strings.
pub fn checkpoint(d: &[u8]) -> (Option<String>, Option<String>) {
    let find = |key: &[u8]| -> Option<String> {
        let mut pat = (key.len() as u32).to_le_bytes().to_vec();
        pat.extend_from_slice(key);
        let at = d.windows(pat.len()).position(|w| w == pat.as_slice())?;
        lp_string(d, at + pat.len()).map(|(s, _)| s)
    };
    (find(b"Stage"), find(b"Scene"))
}

fn info(dir: &Path, mem: &Path) -> SaveInfo {
    let data = std::fs::read(mem.join("memory.dat")).or_else(|_| std::fs::read(mem.join("memory.dat.bak"))).unwrap_or_default();
    let (stage, scene) = checkpoint(&data);
    let modified = std::fs::metadata(mem.join("memory.dat")).and_then(|m| m.modified()).ok();
    SaveInfo { dir: dir.to_path_buf(), modified, stage, scene }
}

/// The current save, if there is one.
pub fn current(saves: &Path) -> Option<SaveInfo> {
    let m = Some(main_memory_dir(saves)).filter(|d| d.join("memory.dat").is_file() || d.join("memory.dat.bak").is_file())?;
    Some(info(&m, &m))
}

/// Backups, newest first.
pub fn backups(backups: &Path) -> Vec<SaveInfo> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(backups)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("sdmemory").join("memory.dat").is_file())
        .collect();
    v.sort();
    v.reverse();
    v.iter().map(|d| info(d, &d.join("sdmemory"))).collect()
}

fn copy_files(from: &Path, to: &Path) -> std::io::Result<u32> {
    let mut n = 0;
    for f in FILES {
        let src = from.join(f);
        if src.is_file() {
            let dst = to.join(f);
            std::fs::create_dir_all(dst.parent().unwrap())?;
            std::fs::copy(&src, &dst)?;
            n += 1;
        }
    }
    Ok(n)
}

/// Copies the save in `mem` (an sdmemory folder) to `backups\<stamp>`; keeps
/// the newest `keep` backups.
pub fn backup(mem: &Path, backups_dir: &Path, stamp: &str, keep: usize) -> std::io::Result<PathBuf> {
    let mut dst = backups_dir.join(stamp);
    let mut k = 1;
    while dst.exists() {
        k += 1;
        dst = backups_dir.join(format!("{stamp}-{k}"));
    }
    let n = copy_files(mem, &dst.join("sdmemory"))?;
    if n == 0 {
        let _ = std::fs::remove_dir_all(&dst);
        return Err(std::io::Error::new(std::io::ErrorKind::NotFound, "no save files to back up"));
    }
    prune(backups_dir, keep);
    Ok(dst)
}

/// When the newest backup was made (by its folder's time).
pub fn newest_backup_time(backups_dir: &Path) -> Option<SystemTime> {
    std::fs::read_dir(backups_dir).ok()?.flatten().filter_map(|e| e.metadata().ok()?.modified().ok()).max()
}

pub fn prune(backups_dir: &Path, keep: usize) {
    let mut v: Vec<PathBuf> = std::fs::read_dir(backups_dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    v.sort();
    if v.len() > keep {
        let n = v.len() - keep;
        for d in v.into_iter().take(n) {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

/// Puts a folder with a save in place of the save there is, which goes to the backups first. (Not while the game runs: it holds the save and
/// would write over it.) The new one is copied beside the old one before anything is moved: all or nothing.
fn put(from: &Path, mem: &Path, backups_dir: &Path) -> Result<(), String> {
    let (taking, aside) = (mem.with_extension("taking"), mem.with_extension("aside"));
    let _ = std::fs::remove_dir_all(&taking);
    let _ = std::fs::remove_dir_all(&aside);
    let n = copy_files(from, &taking).map_err(|e| format!("The backup can't be read. {e}"))?;
    if n == 0 {
        return Err("That backup is gone.".into());
    }
    let had = mem.is_dir();
    if had {
        // (The save as it is, before it goes: nothing is pruned for it, the next one of the game's does that.)
        if mem.join("memory.dat").is_file() {
            backup(mem, backups_dir, &format!("{}{REPLACED}", crate::time::stamp()), usize::MAX).map_err(|e| format!("The save is in use. Nothing was changed. {e}"))?;
        }
        if let Err(e) = std::fs::rename(mem, &aside) {
            let _ = std::fs::remove_dir_all(&taking);
            return Err(format!("The save is in use. Nothing was changed. {e}"));
        }
    }
    if let Err(e) = std::fs::rename(&taking, mem) {
        if had {
            let _ = std::fs::rename(&aside, mem);
        }
        return Err(format!("The backup can't be put back. Nothing was changed. {e}"));
    }
    let _ = std::fs::remove_dir_all(&aside);
    Ok(())
}

/// How the folder of a save that another one took the place of ends.
const REPLACED: &str = "-before-restore";

/// Puts a backup back over the current save.
pub fn restore(saves: &Path, backups_dir: &Path, backup_dir: &Path) -> Result<(), String> {
    if !backup_dir.join("sdmemory").join("memory.dat").is_file() {
        return Err("That backup is gone.".into());
    }
    put(&backup_dir.join("sdmemory"), &main_memory_dir(saves), backups_dir)
}

/// A backup's time (`YYYYMMDD-HHMMSS`, UTC) and whether it is a save that another one took the place of.
pub fn when(backup_dir: &Path) -> (String, bool) {
    let name = backup_dir.file_name().unwrap_or_default().to_string_lossy().into_owned();
    (name.get(..15).unwrap_or(&name).to_string(), name.contains(REPLACED))
}

/// Whether a file is this game's save: as large as its save-data memory, beginning with that size, with a checkpoint in it.
fn is_save(f: &Path) -> bool {
    let size = std::fs::metadata(f).map_or(0, |m| m.len());
    size == MEMORY && std::fs::read(f).is_ok_and(|b| b[..4] == (MEMORY as u32 - 8).to_le_bytes() && checkpoint(&b).0.is_some())
}

/// The folder with this game's save in a folder a player picked, which may lie deeper in it. (A decrypted PS4 save is that file, `memory.dat`, whatever the folders around it are called.)
fn find_save(dir: &Path, deep: u32) -> Option<PathBuf> {
    if is_save(&dir.join("memory.dat")) {
        return Some(dir.to_path_buf());
    }
    let mut l: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    l.sort();
    if deep == 0 { None } else { l.iter().find_map(|d| find_save(d, deep - 1)) }
}

/// Takes in a decrypted save from elsewhere: it becomes the save, the one there was goes to the backups. `title`: whose game the player has.
pub fn import(picked: &Path, saves: &Path, backups_dir: &Path, title: &str) -> Result<(), String> {
    let from = find_save(picked, 5).ok_or("There is no PS4 save in that folder.")?;
    let there = main_memory_dir(saves);
    let mem = if there.is_dir() { there } else { saves.join("1").join(title).join("sdmemory") };
    // (Only the save itself: what else lies beside it there is another program's. What the port keeps beside its own stays.)
    let only = saves.join("import.taking");
    let _ = std::fs::remove_dir_all(&only);
    let copied = std::fs::create_dir_all(&only).and_then(|()| copy_files(&mem, &only)).and_then(|_| std::fs::copy(from.join("memory.dat"), only.join("memory.dat")));
    let _ = std::fs::remove_file(only.join("memory.dat.bak"));
    let r = copied.map_err(|e| format!("The save can't be copied. {e}"));
    let r = r.and_then(|_| {
        std::fs::create_dir_all(mem.parent().unwrap()).map_err(|e| format!("The save can't be copied. {e}"))?;
        put(&only, &mem, backups_dir)
    });
    let _ = std::fs::remove_dir_all(&only);
    r
}

/// The saves get another folder: one that has none yet gets copies of those there are (the old folder keeps its own); one that has some keeps them.
pub fn take_along(from: &Path, to: &Path) -> std::io::Result<()> {
    fn copy(from: &Path, to: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(to)?;
        for e in std::fs::read_dir(from)? {
            let e = e?;
            let to = to.join(e.file_name());
            if e.file_type()?.is_dir() { copy(&e.path(), &to)? } else { std::fs::copy(e.path(), to).map(drop)? }
        }
        Ok(())
    }
    std::fs::create_dir_all(to)?;
    // (Not into itself: that would never end.)
    if from == to || !from.is_dir() || to.starts_with(from) || std::fs::read_dir(to)?.next().is_some() {
        return Ok(());
    }
    copy(from, to)
}

/// A stage of the game's as a place's name: `s02_TricosCave` is Trico's Cave.
pub fn place(stage: &str) -> String {
    let name = stage.split_once('_').map_or(stage, |(a, b)| if a.starts_with('s') && a[1..].bytes().all(|c| c.is_ascii_digit()) { b } else { stage });
    let name = &name.replace("Tricos", "Trico's");
    let mut out = String::new();
    for (i, c) in name.chars().enumerate() {
        let before = name.chars().nth(i.wrapping_sub(1));
        if i > 0 && (c.is_uppercase() && before.is_some_and(|b| b.is_lowercase()) || c.is_ascii_digit() && before.is_some_and(|b| b.is_alphabetic())) {
            out.push(' ');
        }
        out.push(if c == '_' { ' ' } else { c });
    }
    out
}

pub use crate::time::stamp_of as utc_stamp;

#[cfg(test)]
mod tests {
    use super::*;

    fn lp(s: &str) -> Vec<u8> {
        let mut v = (s.len() as u32).to_le_bytes().to_vec();
        v.extend_from_slice(s.as_bytes());
        v
    }

    #[test]
    fn checkpoint_from_symbol_table() {
        let mut d = vec![0u8; 64];
        for s in ["GameFlag", "Stage", "s02_TricosCave", "Scene", "s02_02_Care_Step2_001"] {
            d.extend(lp(s));
        }
        d.extend([0u8; 16]);
        assert_eq!(checkpoint(&d), (Some("s02_TricosCave".into()), Some("s02_02_Care_Step2_001".into())));
        assert_eq!(checkpoint(&[0u8; 32]), (None, None));
    }

    /// A save as the game's: its size, how it begins, and where it stands.
    fn save(stage: &str) -> Vec<u8> {
        let mut d = (MEMORY as u32 - 8).to_le_bytes().to_vec();
        for s in ["Stage", stage, "Scene", "s02_02"] {
            d.extend(lp(s));
        }
        d.resize(MEMORY as usize, 0);
        d
    }
    fn place_of(d: &Path) -> String {
        checkpoint(&std::fs::read(d.join("memory.dat")).unwrap()).0.unwrap()
    }

    #[test]
    fn saves_are_kept_put_back_and_taken_in() {
        let tmp = std::env::temp_dir().join(format!("tlg-config-saves-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let (saves, bk) = (tmp.join("saves"), tmp.join("save-backups"));
        let mem = saves.join("1").join(TITLE).join("sdmemory");
        std::fs::create_dir_all(mem.join("sce_sys")).unwrap();
        std::fs::write(mem.join("memory.dat"), save("s01_One")).unwrap();
        std::fs::write(mem.join("sce_sys").join("param.bin"), b"p").unwrap();
        assert_eq!(main_memory_dir(&saves), mem);
        let b1 = backup(&mem, &bk, "20261015-120000", 20).unwrap();
        std::fs::write(mem.join("memory.dat"), save("s02_Two")).unwrap();
        std::fs::write(mem.join("memory.dat.bak"), save("s01_One")).unwrap();
        let b2 = backup(&mem, &bk, "20261015-120000", 20).unwrap();
        assert!(b2.ends_with("20261015-120000-2"));
        assert_eq!(backups(&bk).len(), 2);
        restore(&saves, &bk, &b1).unwrap();
        // (The write before belongs to the save that went.)
        assert!(place_of(&mem) == "s01_One" && !mem.join("memory.dat.bak").exists() && mem.join("sce_sys/param.bin").exists());
        let list = backups(&bk);
        assert_eq!((list.len(), when(&list[0].dir).1, when(&list[1].dir)), (3, true, ("20261015-120000".to_string(), false)));
        assert_eq!(list[0].stage.as_deref(), Some("s02_Two"));
        assert_eq!(std::fs::read_dir(mem.parent().unwrap()).unwrap().count(), 1);
        assert!(restore(&saves, &bk, &tmp.join("gone")).is_err());
        // From elsewhere: found deeper in what was picked, and only what is this game's save.
        let from = tmp.join("ps4").join("CUSA03627").join("save");
        std::fs::create_dir_all(&from).unwrap();
        std::fs::write(from.join("memory.dat"), b"another game's").unwrap();
        assert_eq!(import(&tmp.join("ps4"), &saves, &bk, TITLE).unwrap_err(), "There is no PS4 save in that folder.");
        std::fs::write(from.join("memory.dat"), save("s09_TheTower")).unwrap();
        import(&tmp.join("ps4"), &saves, &bk, TITLE).unwrap();
        assert_eq!((place_of(&mem).as_str(), backups(&bk).len()), ("s09_TheTower", 4));
        // The same where there is no save yet, in the folder of the player's own release.
        let new = tmp.join("new");
        import(&tmp.join("ps4"), &new, &bk, "CUSA05152").unwrap();
        assert_eq!(place_of(&new.join("1").join("CUSA05152").join("sdmemory")), "s09_TheTower");
        assert_eq!(std::fs::read_dir(&new).unwrap().count(), 1);
        // Another folder for them all: an empty one gets them, one with saves keeps its own.
        let other = tmp.join("other");
        take_along(&saves, &other).unwrap();
        assert_eq!(place_of(&main_memory_dir(&other)), "s09_TheTower");
        take_along(&saves, &new).unwrap();
        assert!(memory_dirs(&new).len() == 1 && take_along(&saves, &saves.join("inside")).is_ok() && !saves.join("inside").join("1").exists());
        prune(&bk, 1);
        assert_eq!(backups(&bk).len(), 1);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn stages_read_as_places() {
        assert_eq!((place("s02_TricosCave").as_str(), place("s12_Tower2").as_str(), place("Other_Place").as_str(), place("").as_str()), ("Trico's Cave", "Tower 2", "Other Place", ""));
    }
}
