//! The game's files: found, and checked before anything else starts, each fault said in plain words. The Last Guardian came out in five releases, version 01.00, and all need update 01.03, whose program is
//! the same in all of them as far as is known. Players have the game and the update as two folders, or the update merged into the game's. What is checked comes from the player's own files: what each
//! folder's `param.sfo` says and which archives lie in it, whatever the folder is called; nothing made from the game is in here. The port decrypts nothing: the programs have to be decrypted already.

use crate::paths::Paths;
use crate::settings::Language;
use crate::{Values, sfo};
use std::path::{Path, PathBuf};

/// The releases, and whether the port has been tried with one. A release that isn't here is taken as well, if it is this game: its number only says where its saves lie.
/// (The program goes by a number on the same card, `USER_DEFINED_PARAM_1`: 0 Japan, 1 America, 2 Europe, 3 Asia, 4 China.)
pub const RELEASES: [(&str, bool); 5] = [
    ("CUSA03627", true),  // America
    ("CUSA03745", true),  // Europe
    ("CUSA05152", false), // Japan
    ("CUSA04936", false), // Asia
    ("CUSA04937", false), // China
];
pub const UPDATE_VERSION: &str = "01.03";
/// That update's program, by its code (`sce_elf::Module::code_number`).
pub const PROGRAM: u64 = 0x4E02_A8A6_0348_9D45;

const MODULES: [&str; 3] = ["eboot.bin", "sce_module/libc.prx", "sce_module/libSceFios2.prx"];
/// The archives every release has, and its update's beside them; each language has one more.
const BASE: [&str; 4] = ["trico_boot.psarc", "trico_001.psarc", "trico_002.psarc", "trico_003.psarc"];
const UPDATE: [&str; 4] = ["trico_bootp.psarc", "trico_001p.psarc", "trico_002p.psarc", "trico_003p.psarc"];

/// What a folder holds, by what it says itself and by its archives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Holds {
    /// The game alone.
    Base,
    /// Update 01.03 alone.
    Update,
    /// Both in one.
    Merged,
    /// An older update alone.
    Older,
    /// Another game.
    Other,
    /// A program, but nothing that says of what.
    Unsaid,
    Nothing,
}

/// A folder and which release and version it says it is.
struct Folder<'a> {
    dir: &'a Path,
    holds: Holds,
    title: String,
    version: String,
    /// What the game is called.
    called: String,
}

fn look(dir: &Path) -> Folder<'_> {
    let there = |n: &str| dir.join(n).is_file();
    let (base, update) = (there(BASE[0]), there(UPDATE[0]));
    let about = std::fs::read(dir.join("sce_sys").join("param.sfo")).ok().and_then(|b| sfo::parse(&b));
    let Some(m) = about else {
        let holds = if base || update || dir.join("eboot.bin").exists() || dir.join("sce_sys").join("param.sfo").exists() { Holds::Unsaid } else { Holds::Nothing };
        return Folder { dir, holds, title: String::new(), version: String::new(), called: String::new() };
    };
    let (title, version, category) = (sfo::text(&m, "TITLE_ID"), sfo::text(&m, "APP_VER"), sfo::text(&m, "CATEGORY"));
    let ours = base || update || RELEASES.iter().any(|r| r.0 == title);
    let holds = match category.as_str() {
        _ if !ours => Holds::Other,
        "gp" if base && update => Holds::Merged,
        "gp" if version == UPDATE_VERSION => Holds::Update,
        "gp" => Holds::Older,
        // (Sold with the update in it, or put together by hand: then the game's own card may have stayed, and the program says it.)
        _ if version == UPDATE_VERSION => Holds::Merged,
        _ if base && update && program(dir) == Some(PROGRAM) => Holds::Merged,
        _ => Holds::Base,
    };
    let called = Some(sfo::text(&m, "TITLE")).filter(|t| !t.is_empty()).unwrap_or_else(|| title.clone());
    Folder { dir, holds, title, version, called }
}

/// The number of a folder's program, if it can be read.
pub fn program(dir: &Path) -> Option<u64> {
    Some(sce_elf::Module::parse(std::fs::read(dir.join("eboot.bin")).ok()?).ok()?.code_number())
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
        // (Sold with the update in it, there may be no archives of its own.)
        let update = update && (!base || self.dir.join(UPDATE[0]).is_file());
        let p = if base { "" } else { "p" };
        let languages = Language::available(|c| self.dir.join(format!("trico_{c}{p}.psarc")).exists());
        if languages.is_empty() {
            out.push(format!("There is no language file in {}, such as {}.", self.name(), format_args!("trico_enu{p}.psarc")));
        }
        let own: Vec<String> = languages.into_iter().flat_map(|l| [base.then(|| format!("trico_{}.psarc", l.2)), update.then(|| format!("trico_{}p.psarc", l.2))]).flatten().collect();
        // (A language's update isn't asked for: some copies leave it out, and the game does without.)
        let own = own.iter().map(String::as_str).filter(|n| self.dir.join(n).exists());
        for n in BASE.into_iter().filter(|_| base).chain(UPDATE.into_iter().filter(|_| update)).chain(own) {
            match archive(&self.dir.join(n)) {
                None => out.push(format!("{} is missing.", self.named(n))),
                Some(Archive::Whole) => {}
                Some(Archive::Short) => out.push(format!("{} is incomplete. Copy it again.", self.named(n))),
                Some(Archive::Else) => out.push(format!("{} is damaged.", self.named(n))),
            }
        }
        out
    }
}

/// How an archive looks from its own list of contents.
#[derive(Debug, PartialEq)]
enum Archive {
    Whole,
    /// It ends before the last of what it lists.
    Short,
    /// No archive.
    Else,
}
/// Looks at one: its list says where each of its files lies and how large its pieces are. None: there is none.
fn archive(p: &Path) -> Option<Archive> {
    use std::io::Read;
    let mut f = std::fs::File::open(p).ok()?;
    let len = f.metadata().ok()?.len();
    let mut h = [0u8; 32];
    if f.read_exact(&mut h).is_err() {
        return Some(Archive::Short);
    }
    let word = |b: &[u8], at: usize, n: usize| b.get(at..at + n).map(|b| b.iter().fold(0u64, |v, x| v << 8 | *x as u64));
    let w = |at| word(&h, at, 4).unwrap_or(0) as usize;
    let (list, each, files, block) = (w(12), w(16), w(20), w(24) as u64);
    if &h[..4] != b"PSAR" || each != 30 || block == 0 || list < 32 + files * each || list > 1 << 28 {
        return Some(Archive::Else);
    }
    if len < list as u64 {
        return Some(Archive::Short);
    }
    let mut b = vec![0u8; list - 32];
    if f.read_exact(&mut b).is_err() {
        return Some(Archive::Short);
    }
    // (The last one's pieces: as many as its size makes, each with its length; 0 is a whole one.)
    let of = |i: usize| Some((word(&b, i * 30 + 16, 4)?, word(&b, i * 30 + 20, 5)?, word(&b, i * 30 + 25, 5)?));
    let Some((first, size, at)) = (0..files).filter_map(of).max_by_key(|f| f.2) else { return Some(Archive::Else) };
    let wide = if block <= 1 << 16 { 2 } else if block <= 1 << 24 { 3 } else { 4 };
    let mut end = at;
    for k in 0..size.div_ceil(block) {
        end += match word(&b, files * 30 + (first + k) as usize * wide, wide) {
            Some(0) => block.min(size - k * block),
            Some(n) => n,
            None => return Some(Archive::Else),
        };
    }
    Some(if len < end { Archive::Short } else { Archive::Whole })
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
    let other = |f: &Folder| format!("This is {}. The port needs The Last Guardian.", f.called);
    // (Shown as players know it: 1.03.)
    let shown = |v: &str| v.trim_start_matches('0').to_string();
    let missing = format!("Update {} is missing. Put it in the game's folder or beside it.", shown(UPDATE_VERSION));
    let unsaid = |f: &Folder| { let n = "sce_sys/param.sfo"; format!("{} is {}.", f.named(n), if f.dir.join(n).exists() { "damaged" } else { "missing" }) };
    match g.holds {
        Holds::Nothing => return vec!["The game isn't in this folder.".to_string()],
        Holds::Unsaid => return vec![unsaid(&g)],
        Holds::Other => return vec![other(&g)],
        Holds::Update | Holds::Older => return vec!["The game folder holds only the update. Choose version 1.00 there.".to_string()],
        Holds::Base | Holds::Merged => {}
    }
    let mut out = g.faults();
    match (update.map(look), &g.holds) {
        (None, Holds::Merged) => {}
        (None, _) | (Some(Folder { holds: Holds::Nothing, .. }), Holds::Base) => out.push(missing),
        // (The game's folder has it already: the other one isn't needed.)
        (Some(_), Holds::Merged) => {}
        (Some(u), _) => match u.holds {
            Holds::Update if u.title != g.title => out.push(format!("The update is for {}. The game is {}.", u.title, g.title)),
            Holds::Update => out.extend(u.faults()),
            Holds::Base | Holds::Merged => out.push(format!("The update folder holds the game. Choose the update {} there.", shown(UPDATE_VERSION))),
            Holds::Nothing | Holds::Unsaid => out.push(unsaid(&u)),
            Holds::Older => out.push(format!("The update is version {}. The port needs {}.", shown(&u.version), shown(UPDATE_VERSION))),
            Holds::Other => out.push(other(&u)),
        },
    }
    out
}

/// Whether a folder has the game with its update in it.
pub fn is_merged(dir: &Path) -> bool {
    look(dir).holds == Holds::Merged
}

/// Whether the port has been tried with this release of the game.
pub fn tried(title: &str) -> bool {
    RELEASES.iter().any(|r| r.0 == title && r.1)
}

fn folders(dir: &Path) -> Vec<PathBuf> {
    let mut l: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    l.sort();
    l
}

/// The game's folder and its update's that a player means who picked the one, the other, or a folder both lie in. None: nothing of the game is there.
pub fn meant(picked: &Path) -> Option<(PathBuf, Option<PathBuf>)> {
    let among = |dir: &Path, of: &Folder, want: &Holds| folders(dir).into_iter().find(|d| { let o = look(d); o.holds == *want && o.title == of.title });
    let beside = |of: &Folder, want: Holds| among(of.dir.parent()?, of, &want);
    let f = look(picked);
    match f.holds {
        Holds::Merged => Some((picked.to_path_buf(), None)),
        // (Its update beside it, or in a folder in it.)
        Holds::Base => Some((picked.to_path_buf(), beside(&f, Holds::Update).or_else(|| among(picked, &f, &Holds::Update)))),
        Holds::Update => Some((beside(&f, Holds::Base)?, Some(picked.to_path_buf()))),
        _ => {
            let inside = folders(picked);
            let game = inside.iter().find(|d| matches!(look(d).holds, Holds::Base | Holds::Merged))?;
            meant(game)
        }
    }
}

/// The game's folders: those the settings name, else what lies where the port looks by itself: beside its program, in a folder `game` there, and in its own data's.
/// (An update nobody named is looked for beside the game, so that it is found as soon as it is put there.)
pub fn find(p: &Paths, v: &Values) -> Option<(PathBuf, Option<PathBuf>)> {
    let set = |k: &str| Some(v.get(k)).filter(|f| !f.is_empty()).map(PathBuf::from);
    if let Some(g) = set("game_dir") {
        let u = set("update_dir").or_else(|| meant(&g).filter(|m| m.0 == g).and_then(|m| m.1));
        return Some((g, u));
    }
    [p.exe_dir.clone(), p.exe_dir.join("game"), p.game_root.clone()].iter().find_map(|d| meant(d))
}

/// The release a folder says it holds (`CUSA03627`).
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
    /// An archive with two files in it, one of three pieces.
    fn psarc() -> Vec<u8> {
        let (files, block) = ([(0u32, 3u64, 200u64), (1, 140_000, 210)], 1u32 << 16);
        let pieces = [3u16, 0, 5000, 7];
        let mut b = [&b"PSAR"[..], &[0, 1, 0, 4], b"zlib"].concat();
        let list = 32 + files.len() * 30 + pieces.len() * 2;
        [list as u32, 30, files.len() as u32, block, 0].iter().for_each(|v| b.extend(v.to_be_bytes()));
        for (first, size, at) in files {
            b.extend([0; 16]);
            b.extend(first.to_be_bytes());
            b.extend(&size.to_be_bytes()[3..]);
            b.extend(&at.to_be_bytes()[3..]);
        }
        pieces.iter().for_each(|v| b.extend(v.to_be_bytes()));
        b.resize(210 + 65_536 + 5_007, 1);
        b
    }
    /// A program: a module with a little code, which isn't the game's.
    fn eboot() -> Vec<u8> {
        [&[0x7F, b'E', b'L', b'F', 2, 1][..], &[0; 58]].concat()
    }
    /// A folder that says it is this release, version and kind, with all it needs.
    pub fn folder(d: &Path, title: &str, version: &str, kind: &str) {
        put(&d.join("sce_sys/param.sfo"), &sfo_bytes(&[("APP_VER", version), ("CATEGORY", kind), ("TITLE_ID", title)]));
        MODULES.iter().for_each(|m| put(&d.join(m), &eboot()));
        let (list, p) = if kind == "gd" { (BASE, "") } else { (UPDATE, "p") };
        list.iter().for_each(|a| put(&d.join(a), &psarc()));
        ["ene", "ger", "frf"].iter().for_each(|l| put(&d.join(format!("trico_{l}{p}.psarc")), &psarc()));
    }
    fn place(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("tlg-config-game-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    /// Each release, and one nobody has heard of, whatever its folders are called.
    #[test]
    fn two_whole_folders_have_no_problems() {
        for id in RELEASES.iter().map(|r| r.0).chain(["CUSA00042"]) {
            let t = place(&format!("whole-{id}"));
            let (g, u) = (t.join("My Game"), t.join("My Update"));
            folder(&g, id, "01.00", "gd");
            folder(&u, id, "01.03", "gp");
            assert_eq!(problems(&g, Some(&u)), Vec::<String>::new());
            assert_eq!(languages(&g).iter().map(|l| l.1.as_str()).collect::<Vec<_>>(), ["English (UK)", "Français", "Deutsch"]);
            // Whichever is picked, both are meant.
            let both = Some((g.clone(), Some(u.clone())));
            assert!([&t, &g, &u].iter().all(|p| meant(p) == both) && meant(&t.join("none")).is_none());
            // Said when one is missing, is in the other's place, or is another release's.
            assert_eq!(problems(&g, None), ["Update 1.03 is missing. Put it in the game's folder or beside it."]);
            assert_eq!(problems(&u, None), ["The game folder holds only the update. Choose version 1.00 there."]);
            assert_eq!(problems(&g, Some(&g)), ["The update folder holds the game. Choose the update 1.03 there."]);
            // Named or not it is found where it lies, in the game's folder as well.
            let paths = Paths { layout: crate::paths::Layout::Portable, exe_dir: t.join("port"), user: t.join("port"), cache: t.join("port"), game_root: t.join("port") };
            let mut v = Values::default();
            v.put("game_dir", &g.display().to_string()).unwrap();
            assert_eq!(find(&paths, &v), both);
            std::fs::rename(&u, g.join("update")).unwrap();
            assert_eq!(find(&paths, &v), Some((g.clone(), Some(g.join("update")))));
            std::fs::rename(g.join("update"), &u).unwrap();
            put(&u.join("sce_sys/param.sfo"), &sfo_bytes(&[("APP_VER", "01.03"), ("CATEGORY", "gp"), ("TITLE_ID", "CUSA00043")]));
            assert_eq!(problems(&g, Some(&u)), [format!("The update is for CUSA00043. The game is {id}.")]);
            put(&u.join("sce_sys/param.sfo"), &sfo_bytes(&[("APP_VER", "01.01"), ("CATEGORY", "gp"), ("TITLE_ID", id)]));
            assert_eq!(problems(&g, Some(&u)), ["The update is version 1.01. The port needs 1.03."]);
            std::fs::remove_dir_all(&t).unwrap();
        }
        assert!(tried("CUSA03627") && tried("CUSA03745") && !tried("CUSA05152") && !tried("CUSA00042"));
    }

    /// The update's files put into the game's folder with its card, or a game that says it is 01.03 already.
    #[test]
    fn one_merged_folder_is_enough() {
        let t = place("merged");
        folder(&t, "CUSA04936", "01.00", "gd");
        folder(&t, "CUSA04936", "01.03", "gp");
        assert_eq!((problems(&t, None), meant(&t)), (vec![], Some((t.clone(), None))));
        assert_eq!(problems(&t, Some(&t)), Vec::<String>::new());
        // With the game's own card the program counts, and this one isn't the update's.
        put(&t.join("sce_sys/param.sfo"), &sfo_bytes(&[("APP_VER", "01.00"), ("CATEGORY", "gd"), ("TITLE_ID", "CUSA04936")]));
        assert_eq!(look(&t).holds, Holds::Base);
        // One that was sold with the update in it.
        UPDATE.iter().for_each(|a| std::fs::remove_file(t.join(a)).unwrap());
        put(&t.join("sce_sys/param.sfo"), &sfo_bytes(&[("APP_VER", "01.03"), ("CATEGORY", "gd"), ("TITLE_ID", "CUSA04936")]));
        assert_eq!((problems(&t, None), look(&t).holds), (vec![], Holds::Merged));
        std::fs::remove_dir_all(&t).unwrap();
    }

    #[test]
    fn each_fault_is_said() {
        let t = place("faults");
        let g = t.join("My Game");
        assert_eq!(problems(&g, None), ["The game isn't in this folder."]);
        folder(&g, "CUSA05152", "01.00", "gd");
        let said = |l: &[String], s: &str| l.iter().any(|x| x.contains(s));
        // An archive that wasn't copied to its end, one that is none, one that isn't there.
        let whole = psarc();
        assert_eq!(archive(&g.join("trico_001.psarc")), Some(Archive::Whole));
        put(&g.join("trico_001.psarc"), &whole[..whole.len() - 1]);
        put(&g.join("trico_002.psarc"), &[7; 5000]);
        put(&g.join("trico_ger.psarc"), &whole[..20]);
        std::fs::remove_file(g.join("trico_003.psarc")).unwrap();
        let l = problems(&g, None);
        assert!(said(&l, &Path::new("My Game").join("trico_001.psarc is incomplete. Copy it again.").display().to_string()) && said(&l, "trico_002.psarc is damaged.") && said(&l, "trico_003.psarc is missing.") && said(&l, "trico_ger.psarc is incomplete."), "{l:?}");
        // No language at all.
        ["ene", "ger", "frf"].iter().for_each(|l| std::fs::remove_file(g.join(format!("trico_{l}.psarc"))).unwrap());
        assert!(said(&problems(&g, None), "There is no language file in My Game, such as trico_enu.psarc."));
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
        assert!(said(&problems(&g, None), "param.sfo is damaged."));
        std::fs::remove_file(g.join("sce_sys/param.sfo")).unwrap();
        assert!(said(&problems(&g, None), "param.sfo is missing."));
        // Another game.
        let o = t.join("Else");
        put(&o.join("sce_sys/param.sfo"), &sfo_bytes(&[("APP_VER", "01.00"), ("CATEGORY", "gd"), ("TITLE", "Some Game"), ("TITLE_ID", "CUSA00000")]));
        assert_eq!(problems(&o, None), ["This is Some Game. The port needs The Last Guardian."]);
        std::fs::remove_dir_all(&t).unwrap();
    }

    /// The owner's copies, where they are: all well.
    #[test]
    fn the_local_copies_are_whole() {
        let Some(root) = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().find(|d| d.join("local/game/CUSA03627").is_dir()) else { return eprintln!("skipped: no game here") };
        let d = root.join("local").join("game");
        assert_eq!([program(&d.join("CUSA03627-patch")), program(&d.join("CUSA03745"))], [Some(PROGRAM); 2]);
        assert_eq!(problems(&d.join("CUSA03627"), Some(&d.join("CUSA03627-patch"))), Vec::<String>::new());
        assert_eq!(problems(&d.join("CUSA03745"), None), Vec::<String>::new());
        assert_eq!(meant(&d), Some((d.join("CUSA03627"), Some(d.join("CUSA03627-patch")))));
    }
}
