//! The game's files: found, and checked before anything else starts, each fault said in plain words. The Last Guardian came out as CUSA03627 (America) and CUSA03745 (Europe), version 01.00, and both need
//! update 01.03, whose program is the same. Players have the game and the update as two folders, or the update merged into the game's. What is checked comes from the player's own files, by what each
//! folder's `param.sfo` says; nothing made from the game is in here. The port decrypts nothing: the programs have to be decrypted already.

use crate::paths::Paths;
use crate::settings::Language;
use crate::{Values, sfo};
use std::path::{Path, PathBuf};

pub const TITLES: [&str; 2] = ["CUSA03627", "CUSA03745"];
pub const BASE_VERSION: &str = "01.00";
pub const UPDATE_VERSION: &str = "01.03";

/// The size of update 01.03's program, the same in both releases: a folder that calls itself 01.00 (merged by hand) holds the update when its program is this one and the update's archives are there.
const EBOOT_0103: u64 = 93_028_655;
const MODULES: [&str; 3] = ["eboot.bin", "sce_module/libc.prx", "sce_module/libSceFios2.prx"];

/// The American game's archives and their sizes; then its update's. (European ones differ in the languages they carry, and so in their sizes: there the names count, and one language at least.)
const BASE: [(&str, u64); 8] = [
    ("trico_001.psarc", 6_216_761_600),
    ("trico_002.psarc", 5_743_801_247),
    ("trico_003.psarc", 7_238_353_034),
    ("trico_boot.psarc", 2_903_783_755),
    ("trico_enu.psarc", 296_510_720),
    ("trico_esl.psarc", 286_613_248),
    ("trico_frc.psarc", 288_351_232),
    ("trico_ptb.psarc", 288_843_008),
];
const UPDATE: [(&str, u64); 8] = [
    ("trico_001p.psarc", 270_074_112),
    ("trico_002p.psarc", 301_924_608),
    ("trico_003p.psarc", 528_810_240),
    ("trico_bootp.psarc", 547_745_304),
    ("trico_enup.psarc", 485_213),
    ("trico_eslp.psarc", 275_172),
    ("trico_frcp.psarc", 275_172),
    ("trico_ptbp.psarc", 275_172),
];
/// How many of them every release has.
const SHARED: usize = 4;

/// What a folder holds, by what it says itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Holds {
    /// Version 01.00 alone.
    Base,
    /// Update 01.03 alone.
    Update,
    /// Update 01.03 merged into 01.00.
    Merged,
    /// Another title, or another version of this one.
    Other,
    /// A program, but nothing that says of what.
    Unsaid,
    Nothing,
}

/// A folder and which title and version it says it is.
struct Folder<'a> {
    dir: &'a Path,
    holds: Holds,
    title: String,
    version: String,
}

fn look(dir: &Path) -> Folder<'_> {
    let about = std::fs::read(dir.join("sce_sys").join("param.sfo")).ok().and_then(|b| sfo::parse(&b));
    let Some(m) = about else {
        let holds = if dir.join("eboot.bin").exists() || dir.join("sce_sys").join("param.sfo").exists() { Holds::Unsaid } else { Holds::Nothing };
        return Folder { dir, holds, title: String::new(), version: String::new() };
    };
    let (title, version, category) = (sfo::text(&m, "TITLE_ID"), sfo::text(&m, "APP_VER"), sfo::text(&m, "CATEGORY"));
    let there = |n: &str| dir.join(n).exists();
    let merged = || std::fs::metadata(dir.join("eboot.bin")).is_ok_and(|m| m.len() == EBOOT_0103) && there("trico_bootp.psarc");
    let holds = match (TITLES.contains(&title.as_str()), version.as_str(), category.as_str()) {
        (true, BASE_VERSION, "gd") => if merged() { Holds::Merged } else { Holds::Base },
        (true, UPDATE_VERSION, "gp") => if there("trico_boot.psarc") { Holds::Merged } else { Holds::Update },
        _ => Holds::Other,
    };
    Folder { dir, holds, title, version }
}

impl Folder<'_> {
    /// A file in it as the player reads it: with the folder's own name.
    fn named(&self, file: &str) -> String {
        Path::new(self.dir.file_name().unwrap_or(self.dir.as_os_str())).join(file.replace('/', std::path::MAIN_SEPARATOR_STR)).display().to_string()
    }
    fn name(&self) -> String {
        self.dir.file_name().unwrap_or(self.dir.as_os_str()).to_string_lossy().into_owned()
    }

    /// What is missing in it or wrong with it, for what it holds.
    fn faults(&self) -> Vec<String> {
        let mut out = Vec::new();
        for m in MODULES {
            match head(&self.dir.join(m)).map(|h| sce_elf::check_head(&h)) {
                None => out.push(format!("{} is missing.", self.named(m))),
                Some(Err(sce_elf::HeadFault::Encrypted)) => out.push(format!("{} is still encrypted. The port needs decrypted files.", self.named(m))),
                Some(Err(sce_elf::HeadFault::Unknown)) => out.push(format!("{} is damaged.", self.named(m))),
                Some(Ok(_)) => {}
            }
        }
        let (base, update) = (matches!(self.holds, Holds::Base | Holds::Merged), matches!(self.holds, Holds::Update | Holds::Merged));
        let american = self.title == TITLES[0];
        for (list, _) in [(BASE, base), (UPDATE, update)].into_iter().filter(|l| l.1) {
            for (n, size) in list.into_iter().take(if american { list.len() } else { SHARED }) {
                match std::fs::metadata(self.dir.join(n)).map(|m| m.len()) {
                    Err(_) => out.push(format!("{} is missing.", self.named(n))),
                    Ok(l) if l == 0 || american && l != size => out.push(format!("{} is incomplete. Copy it again.", self.named(n))),
                    Ok(_) => {}
                }
            }
        }
        if !american {
            let p = if base { "" } else { "p" };
            if Language::available(|c| self.dir.join(format!("trico_{c}{p}.psarc")).exists()).is_empty() {
                out.push(format!("There is no language file in {}, such as {}.", self.name(), format_args!("trico_ene{p}.psarc")));
            }
        }
        out
    }
}

/// The start of a file, if it is there.
fn head(p: &Path) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut b = Vec::new();
    std::fs::File::open(p).ok()?.take(4096).read_to_end(&mut b).ok()?;
    Some(b)
}

/// What is wrong with the game's folder and its update's (None: merged into the game's), in plain words; empty when all is well.
pub fn problems(game: &Path, update: Option<&Path>) -> Vec<String> {
    let g = look(game);
    let needs = |f: &Folder| format!("{} holds {}. The port needs {} or {}.", f.name(), f.title, TITLES[0], TITLES[1]);
    let version = |f: &Folder, want: &str| format!("{} is version {}. The port needs {want}.", f.name(), f.version);
    match g.holds {
        Holds::Nothing => return vec![format!("There are no game files in {}.", g.name())],
        Holds::Unsaid => return vec![format!("{} is missing or damaged.", g.named("sce_sys/param.sfo"))],
        Holds::Other if TITLES.contains(&g.title.as_str()) => return vec![version(&g, BASE_VERSION)],
        Holds::Other => return vec![needs(&g)],
        Holds::Update => return vec![format!("The game folder holds only the update. Choose version {BASE_VERSION} there.")],
        Holds::Base | Holds::Merged => {}
    }
    let mut out = g.faults();
    match (update.map(look), &g.holds) {
        (None, Holds::Merged) => {}
        (None, _) => out.push(format!("The update {UPDATE_VERSION} is missing. Choose its folder too.")),
        (Some(_), Holds::Merged) => out.push("The game folder holds the update already. Leave the update folder empty.".into()),
        (Some(u), _) => match u.holds {
            Holds::Update if u.title != g.title => out.push(format!("The update is for {}. The game is {}.", u.title, g.title)),
            Holds::Update => out.extend(u.faults()),
            Holds::Base | Holds::Merged => out.push(format!("The update folder holds the game. Choose the update {UPDATE_VERSION} there.")),
            Holds::Nothing => out.push(format!("There are no game files in {}.", u.name())),
            Holds::Unsaid => out.push(format!("{} is missing or damaged.", u.named("sce_sys/param.sfo"))),
            Holds::Other if TITLES.contains(&u.title.as_str()) => out.push(version(&u, UPDATE_VERSION)),
            Holds::Other => out.push(needs(&u)),
        },
    }
    out
}

fn folders(dir: &Path) -> Vec<PathBuf> {
    let mut l: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    l.sort();
    l
}

/// The game's folder and its update's that a player means who picked the one, the other, or a folder both lie in. None: nothing of the game is there.
pub fn meant(picked: &Path) -> Option<(PathBuf, Option<PathBuf>)> {
    let beside = |of: &Folder, want: Holds| folders(of.dir.parent()?).into_iter().find(|d| { let o = look(d); o.holds == want && o.title == of.title });
    let f = look(picked);
    match f.holds {
        Holds::Merged => Some((picked.to_path_buf(), None)),
        Holds::Base => Some((picked.to_path_buf(), beside(&f, Holds::Update))),
        Holds::Update => Some((beside(&f, Holds::Base)?, Some(picked.to_path_buf()))),
        _ => {
            let inside = folders(picked);
            let game = inside.iter().find(|d| matches!(look(d).holds, Holds::Base | Holds::Merged))?;
            meant(game)
        }
    }
}

/// The game's folders: those the settings name, else what lies where the port looks by itself: beside its program, in a folder `game` there, and in its own data's.
pub fn find(p: &Paths, v: &Values) -> Option<(PathBuf, Option<PathBuf>)> {
    let set = |k: &str| Some(v.get(k)).filter(|f| !f.is_empty()).map(PathBuf::from);
    if let Some(g) = set("game_dir") {
        return Some((g, set("update_dir")));
    }
    [p.exe_dir.clone(), p.exe_dir.join("game"), p.game_root.clone()].iter().find_map(|d| meant(d))
}

/// The title a folder says it holds (`CUSA03627`).
pub fn title(dir: &Path) -> String {
    look(dir).title
}

/// The languages the game's folder holds (its language archives), each as the setting has it and by the name of the kind it is there.
pub fn languages(game: &Path) -> Vec<(String, String)> {
    Language::available(|c| game.join(format!("trico_{c}.psarc")).exists()).into_iter().map(|(l, _, c)| (l.key().to_string(), crate::settings::variant_label(c).to_string())).collect()
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// A param.sfo with text values (the console's layout: header, entries, keys, data).
    pub fn sfo_bytes(items: &[(&str, &str)]) -> Vec<u8> {
        let (mut keys, mut data, mut entries) = (Vec::new(), Vec::new(), Vec::new());
        for (k, v) in items {
            let mut val = [v.as_bytes(), b"\0"].concat();
            let len = val.len() as u32;
            val.resize(val.len().next_multiple_of(4), 0);
            entries.extend([&(keys.len() as u16).to_le_bytes()[..], &0x0204u16.to_le_bytes(), &len.to_le_bytes(), &(val.len() as u32).to_le_bytes(), &(data.len() as u32).to_le_bytes()].concat());
            keys.extend([k.as_bytes(), b"\0"].concat());
            data.extend(val);
        }
        keys.resize(keys.len().next_multiple_of(4), 0);
        let at = 20 + entries.len() as u32;
        let head = [&b"\0PSF"[..], &0x101u32.to_le_bytes(), &at.to_le_bytes(), &(at + keys.len() as u32).to_le_bytes(), &(items.len() as u32).to_le_bytes()].concat();
        [head, entries, keys, data].concat()
    }
    fn put(p: &Path, b: &[u8]) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, b).unwrap();
    }
    /// A folder that says it is this title, version and kind, with all it needs. (European: there sizes don't count.)
    pub fn folder(d: &Path, title: &str, version: &str, kind: &str) {
        put(&d.join("sce_sys/param.sfo"), &sfo_bytes(&[("APP_VER", version), ("CATEGORY", kind), ("TITLE_ID", title)]));
        MODULES.iter().for_each(|m| put(&d.join(m), &[0x7F, b'E', b'L', b'F', 2, 1]));
        let (list, p) = if kind == "gd" { (BASE, "") } else { (UPDATE, "p") };
        list.iter().take(SHARED).for_each(|a| put(&d.join(a.0), b"x"));
        ["ene", "ger", "frf"].iter().for_each(|l| put(&d.join(format!("trico_{l}{p}.psarc")), b"x"));
    }
    fn place(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("tlg-config-game-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn two_whole_folders_have_no_problems() {
        let t = place("whole");
        let (g, u) = (t.join("CUSA03745"), t.join("CUSA03745-patch"));
        folder(&g, "CUSA03745", "01.00", "gd");
        folder(&u, "CUSA03745", "01.03", "gp");
        assert_eq!(problems(&g, Some(&u)), Vec::<String>::new());
        assert_eq!(languages(&g).iter().map(|l| l.1.as_str()).collect::<Vec<_>>(), ["English (UK)", "Français", "Deutsch"]);
        // Whichever is picked, both are meant.
        let both = Some((g.clone(), Some(u.clone())));
        assert!([&t, &g, &u].iter().all(|p| meant(p) == both) && meant(&t.join("none")).is_none());
        // Said when one is missing, is in the other's place, or is another release's.
        assert_eq!(problems(&g, None), ["The update 01.03 is missing. Choose its folder too."]);
        assert_eq!(problems(&u, None), ["The game folder holds only the update. Choose version 01.00 there."]);
        assert_eq!(problems(&g, Some(&g)), ["The update folder holds the game. Choose the update 01.03 there."]);
        put(&u.join("sce_sys/param.sfo"), &sfo_bytes(&[("APP_VER", "01.03"), ("CATEGORY", "gp"), ("TITLE_ID", "CUSA03627")]));
        assert_eq!(problems(&g, Some(&u)), ["The update is for CUSA03627. The game is CUSA03745."]);
        put(&u.join("sce_sys/param.sfo"), &sfo_bytes(&[("APP_VER", "01.01"), ("CATEGORY", "gp"), ("TITLE_ID", "CUSA03745")]));
        assert_eq!(problems(&g, Some(&u)), ["CUSA03745-patch is version 01.01. The port needs 01.03."]);
        std::fs::remove_dir_all(&t).unwrap();
    }

    /// Merged by hand: the game's own description (01.00), the update's program and archives.
    #[test]
    fn one_merged_folder_is_enough() {
        let t = place("merged");
        folder(&t, "CUSA03745", "01.00", "gd");
        UPDATE.iter().take(SHARED).for_each(|a| put(&t.join(a.0), b"x"));
        let f = std::fs::OpenOptions::new().write(true).open(t.join("eboot.bin")).unwrap();
        f.set_len(EBOOT_0103).unwrap();
        drop(f);
        assert_eq!((problems(&t, None), meant(&t)), (vec![], Some((t.clone(), None))));
        assert_eq!(problems(&t, Some(&t)), ["The game folder holds the update already. Leave the update folder empty."]);
        // Without the update's archives it is the game alone.
        std::fs::remove_file(t.join("trico_bootp.psarc")).unwrap();
        assert_eq!(look(&t).holds, Holds::Base);
        std::fs::remove_dir_all(&t).unwrap();
    }

    #[test]
    fn each_fault_is_said() {
        let t = place("faults");
        let g = t.join("My Game");
        assert_eq!(problems(&g, None), ["There are no game files in My Game."]);
        folder(&g, "CUSA03627", "01.00", "gd");
        // The American release: every archive by its size.
        let said = |l: &[String], s: &str| l.iter().any(|x| x.contains(s));
        let l = problems(&g, None);
        assert!(said(&l, &Path::new("My Game").join("trico_001.psarc is incomplete. Copy it again.").display().to_string()) && said(&l, "trico_enu.psarc is missing."), "{l:?}");
        // A program that is still encrypted, one that is something else, one that isn't there.
        let mut own = vec![0u8; 0x100];
        own[..4].copy_from_slice(&sce_elf::SELF_MAGIC.to_le_bytes());
        own[0x18] = 1;
        own[0x20] = 1 << 1;
        put(&g.join("eboot.bin"), &own);
        put(&g.join("sce_module/libc.prx"), b"PKG");
        std::fs::remove_file(g.join("sce_module/libSceFios2.prx")).unwrap();
        let l = problems(&g, None);
        assert!(said(&l, "eboot.bin is still encrypted. The port needs decrypted files.") && said(&l, "libc.prx is damaged.") && said(&l, "libSceFios2.prx is missing."), "{l:?}");
        put(&g.join("sce_sys/param.sfo"), b"nothing");
        assert!(said(&problems(&g, None), "param.sfo is missing or damaged."));
        put(&g.join("sce_sys/param.sfo"), &sfo_bytes(&[("APP_VER", "01.00"), ("CATEGORY", "gd"), ("TITLE_ID", "CUSA00000")]));
        assert_eq!(problems(&g, None), ["My Game holds CUSA00000. The port needs CUSA03627 or CUSA03745."]);
        std::fs::remove_dir_all(&t).unwrap();
    }

    /// The owner's copies, where they are: all well.
    #[test]
    fn the_local_copies_are_whole() {
        let Some(root) = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().find(|d| d.join("local/game/CUSA03627").is_dir()) else { return eprintln!("skipped: no game here") };
        let d = root.join("local").join("game");
        assert_eq!(problems(&d.join("CUSA03627"), Some(&d.join("CUSA03627-patch"))), Vec::<String>::new());
        assert_eq!(problems(&d.join("CUSA03745"), None), Vec::<String>::new());
        assert_eq!(meant(&d), Some((d.join("CUSA03627"), Some(d.join("CUSA03627-patch")))));
    }
}
