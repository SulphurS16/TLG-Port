//! What the driver made of the game's programs, kept on disk: making one takes it a tenth of a second, taking it from here a
//! thousandth. In a folder for each card with its driver (a new driver makes everything anew; the old one's folder goes once it wasn't
//! used for two weeks): one file with all data, each piece once, and a file that says where all that lies.
//!
//! Three kinds of entries: the driver's pieces; for each pipeline, by the driver's key, the names of the pieces it is made of; and for each program, part of
//! pipelines and pipeline by a name of ours the driver's key. With that a start doesn't ask the driver for keys: it holds for one translator (its mark is in the
//! names), so after a change of it programs are found by the driver's key where that is still the same. (After other ports
//! ports, which found that out.)
//!
//! Each entry has a sum, so whatever an end in the middle of writing leaves behind is noticed and made again.
//!
//! (From another port, `crates/draw/src/store.rs`; what a translation says of a program isn't kept here: a program is translated in less than a millisecond.)

use gpu::{Gpu, Keeper};
use parking_lot::{Mutex, RwLock};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// A file larger than this is looked through at the start: what today's translator has no name for goes, if that is half of it or more.
const LARGE: u64 = 1 << 30;
/// Changes when entries are written otherwise.
const FORM: &str = "4";
/// A folder of another card or driver not used for so long goes.
const UNUSED: std::time::Duration = std::time::Duration::from_secs(14 * 24 * 3600);
/// The kinds of entries, the first letter of their names.
const PIECE: u8 = b'k';
const PIPELINE: u8 = b'p';
const NAME: u8 = b'n';

#[derive(Clone, Copy)]
struct Place {
    at: u64,
    size: u64,
    sum: u64,
}
struct Writing {
    data: File,
    places: File,
    end: u64,
}
pub struct Store {
    /// The data, opened several times: Windows lets one thread at a time read through a file as opened once.
    data: Vec<File>,
    places: RwLock<HashMap<Vec<u8>, Place>>,
    writing: Mutex<Writing>,
}

fn sum(b: &[u8]) -> u64 {
    b.chunks(8).fold(b.len() as u64 ^ 0x1F12_57ED, |h, c| {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        (h ^ u64::from_le_bytes(w)).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)
    })
}
/// How long a line in the second file is: the key (its length in front, 39 bytes of room), where, how long, the sum, the line's own sum.
const LINE: usize = 72;
fn line(key: &[u8], p: &Place) -> [u8; LINE] {
    let mut l = [0u8; LINE];
    l[0] = key.len() as u8;
    l[1..1 + key.len()].copy_from_slice(key);
    [p.at, p.size, p.sum].iter().enumerate().for_each(|(i, v)| l[40 + i * 8..48 + i * 8].copy_from_slice(&v.to_le_bytes()));
    let s = sum(&l[..64]);
    l[64..].copy_from_slice(&s.to_le_bytes());
    l
}
fn place(l: &[u8]) -> Option<(Vec<u8>, Place)> {
    let w = |i: usize| u64::from_le_bytes(l[i..i + 8].try_into().unwrap());
    let n = l[0] as usize;
    (n > 0 && n < 40 && sum(&l[..64]) == w(64)).then(|| (l[1..1 + n].to_vec(), Place { at: w(40), size: w(48), sum: w(56) }))
}
impl Store {
    /// `folder`: where all cards' folders lie. `mark`: of the translator, as the names of what it made begin.
    pub fn open(g: &Gpu, folder: &Path, mark: u64) -> Result<Store, String> {
        let here = folder.join(format!("{}-{FORM}", g.pieces_hold_for()));
        std::fs::create_dir_all(&here).map_err(|e| format!("{}: {e}", here.display()))?;
        // (Its time says when it was used last.)
        let _ = std::fs::write(here.join("used"), []);
        // Other cards' and drivers' folders go once they weren't used for two weeks: a PC may have two cards, a driver may be taken
        // back, and a tool between the port and the driver (a profiler) is another driver to it. (On 2026-12-22 the folder of the
        // driver under NVIDIA's profiler took the place of the plain one, 12,333 programs, and the next plain run took it back.)
        for old in std::fs::read_dir(folder).into_iter().flatten().flatten().filter(|e| e.path() != here && e.path().is_dir()) {
            let used = std::fs::metadata(old.path().join("used")).or_else(|_| std::fs::metadata(old.path())).and_then(|m| m.modified());
            if used.is_ok_and(|t| t.elapsed().is_ok_and(|e| e > UNUSED)) {
                let _ = std::fs::remove_dir_all(old.path());
            }
        }
        let s = Self::open_in(&here)?;
        if s.writing.lock().end < LARGE {
            return Ok(s);
        }
        s.swept(&here, mark)
    }
    /// Reads all of it once, so that the system has it at hand: what is needed in the middle of a frame then doesn't wait for the disk. (Whoever calls lets everybody else read first.)
    pub fn read_through(&self) {
        let (mut b, mut at) = (vec![0u8; 1 << 20], 0);
        while let Ok(n @ 1..) = read_at(&self.data[0], &mut b, at) {
            at += n as u64;
        }
    }
    fn open_in(here: &Path) -> Result<Store, String> {
        let (data, places) = (here.join("programs.bin"), here.join("programs.places"));
        let open = |p: &Path| File::options().create(true).append(true).read(true).open(p).map_err(|e| format!("{}: {e}", p.display()));
        let (d, mut l) = (open(&data)?, open(&places)?);
        let end = d.metadata().map_err(|e| e.to_string())?.len();
        let mut b = Vec::new();
        l.read_to_end(&mut b).map_err(|e| e.to_string())?;
        // (A line that was cut off would shift all behind it.)
        if b.len() % LINE != 0 {
            // (Who may only add to a file can't cut it.)
            let whole = (b.len() / LINE * LINE) as u64;
            File::options().write(true).open(&places).and_then(|f| f.set_len(whole)).map_err(|e| format!("{}: {e}", places.display()))?;
        }
        let there = b.chunks_exact(LINE).filter_map(place).filter(|(_, p)| p.at + p.size <= end).collect();
        let readers = (0..8).map(|_| open(&data)).collect::<Result<_, _>>()?;
        Ok(Store { data: readers, places: RwLock::new(there), writing: Mutex::new(Writing { data: d, places: l, end }) })
    }
    /// What today's translator (`mark`) has names for, in files of their own in the place of these, if that is less than half of it.
    fn swept(self, here: &Path, mark: u64) -> Result<Store, String> {
        let live = self.live(mark);
        let bytes: u64 = { let l = self.places.read(); live.iter().filter_map(|k| l.get(k)).map(|p| p.size).sum() };
        if bytes * 2 > self.writing.lock().end {
            return Ok(self);
        }
        let new = here.join("new");
        let _ = std::fs::remove_dir_all(&new);
        let done = (|| -> Option<()> {
            std::fs::create_dir_all(&new).ok()?;
            let to = Store::open_in(&new).ok()?;
            for k in &live {
                if let Some(b) = self.get(k) {
                    to.put(k, &b).ok()?;
                }
            }
            Some(())
        })();
        gpu::say(0, &format!("kept programs: {} MiB of {} MiB are today's{}", bytes >> 20, self.writing.lock().end >> 20, if done.is_some() { ", the rest goes" } else { "; the rest can't be thrown away" }));
        if done.is_none() {
            let _ = std::fs::remove_dir_all(&new);
            return Ok(self);
        }
        drop(self);
        // (Where it stops between these two, what stands in the list isn't in the data: its sums don't fit, and it is made again.)
        for f in ["programs.bin", "programs.places"] {
            std::fs::rename(new.join(f), here.join(f)).map_err(|e| format!("{}: {e}", here.join(f).display()))?;
        }
        let _ = std::fs::remove_dir_all(&new);
        Self::open_in(here)
    }
    /// All entries that names with this mark lead to.
    fn live(&self, mark: u64) -> HashSet<Vec<u8>> {
        let its = |k: &&Vec<u8>| k[0] == NAME && k.get(1..9) == Some(&mark.to_le_bytes()[..]);
        let names: Vec<Vec<u8>> = self.places.read().keys().filter(its).cloned().collect();
        let mut live: HashSet<Vec<u8>> = HashSet::new();
        for k in names {
            if let Some(key) = self.get(&k)
                && let Some(l) = self.of(&key)
            {
                live.insert(named(PIPELINE, &key));
                live.extend(l.iter().map(|p| named(PIECE, p)));
            }
            live.insert(k);
        }
        live
    }
    fn get(&self, key: &[u8]) -> Option<Vec<u8>> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        thread_local!(static ME: usize = NEXT.fetch_add(1, Relaxed));
        let data = &self.data[ME.with(|n| *n) % self.data.len()];
        let p = *self.places.read().get(key)?;
        let mut b = vec![0u8; p.size as usize];
        let mut n = 0;
        while n < b.len() {
            match read_at(data, &mut b[n..], p.at + n as u64) {
                Ok(0) | Err(_) => return None,
                Ok(m) => n += m,
            }
        }
        (sum(&b) == p.sum).then_some(b)
    }
    fn put(&self, key: &[u8], b: &[u8]) -> std::io::Result<()> {
        let sum = sum(b);
        let mut w = self.writing.lock();
        let p = Place { at: w.end, size: b.len() as u64, sum };
        w.data.write_all(b)?;
        w.end += p.size;
        w.places.write_all(&line(key, &p))?;
        drop(w);
        self.places.write().insert(key.to_vec(), p);
        Ok(())
    }
}
/// Reads from a place in a file, whoever else reads from it; how much came (nothing: its end).
fn read_at(f: &File, to: &mut [u8], at: u64) -> std::io::Result<usize> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::read_at(f, to, at);
    #[cfg(windows)]
    // (Windows tells the end by an error when nothing is left.)
    return match std::os::windows::fs::FileExt::seek_read(f, to, at) {
        Err(e) if e.raw_os_error() == Some(38) => Ok(0),
        r => r,
    };
}
/// Names in the file.
fn named(what: u8, key: &[u8]) -> Vec<u8> {
    std::iter::once(what).chain(key.iter().copied()).take(39).collect()
}
impl Store {
    fn try_put(&self, key: &[u8], b: &[u8]) {
        if let Err(e) = self.put(key, b) {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| gpu::say(1, &format!("programs can't be kept: {e}")));
        }
    }
    /// How many pipelines and parts of them are there.
    pub fn count(&self) -> usize {
        self.places.read().keys().filter(|k| k[0] == PIPELINE).count()
    }
    /// Bytes of all that.
    pub fn bytes(&self) -> u64 {
        self.writing.lock().end
    }
    /// The driver's key for what has this name (the translator's mark in front).
    pub fn key(&self, name: &[u8]) -> Option<Vec<u8>> {
        self.get(&named(NAME, name))
    }
    /// Whether there is one under that name, without reading it.
    pub fn has_key(&self, name: &[u8]) -> bool {
        self.places.read().contains_key(&named(NAME, name)[..])
    }
    pub fn keep_key(&self, name: &[u8], key: &[u8]) {
        self.try_put(&named(NAME, name), key);
    }
}
impl Keeper for Store {
    fn of(&self, pipeline: &[u8]) -> Option<Vec<Vec<u8>>> {
        let b = self.get(&named(PIPELINE, pipeline))?;
        let (mut l, mut at) = (Vec::new(), 0);
        while at < b.len() {
            let n = b[at] as usize;
            l.push(b.get(at + 1..at + 1 + n)?.to_vec());
            at += 1 + n;
        }
        (!l.is_empty()).then_some(l)
    }
    fn piece(&self, key: &[u8]) -> Option<Vec<u8>> {
        let k = named(PIECE, key);
        let b = self.get(&k);
        if b.is_none() {
            // (Broken: the next one that is made takes its place.)
            self.places.write().remove(&k);
        }
        b
    }
    fn has_piece(&self, key: &[u8]) -> bool {
        self.places.read().contains_key(&named(PIECE, key))
    }
    fn keep_piece(&self, key: &[u8], data: &[u8]) {
        self.try_put(&named(PIECE, key), data);
    }
    fn keep(&self, pipeline: &[u8], pieces: &[Vec<u8>]) {
        let b: Vec<u8> = pieces.iter().flat_map(|p| std::iter::once(p.len() as u8).chain(p.iter().copied())).collect();
        self.try_put(&named(PIPELINE, pipeline), &b);
    }
    fn forget(&self, pipeline: &[u8]) {
        let l = self.of(pipeline).unwrap_or_default();
        let mut p = self.places.write();
        p.remove(&named(PIPELINE, pipeline));
        for k in &l {
            p.remove(&named(PIECE, k));
        }
    }
}
/// The store is the driver's keeper and the programs' own.
pub struct Shared(pub std::sync::Arc<Store>);
impl Keeper for Shared {
    fn of(&self, pipeline: &[u8]) -> Option<Vec<Vec<u8>>> {
        self.0.of(pipeline)
    }
    fn piece(&self, key: &[u8]) -> Option<Vec<u8>> {
        self.0.piece(key)
    }
    fn has_piece(&self, key: &[u8]) -> bool {
        self.0.has_piece(key)
    }
    fn keep_piece(&self, key: &[u8], data: &[u8]) {
        self.0.keep_piece(key, data)
    }
    fn keep(&self, pipeline: &[u8], pieces: &[Vec<u8>]) {
        self.0.keep(pipeline, pieces)
    }
    fn forget(&self, pipeline: &[u8]) {
        self.0.forget(pipeline)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn what_is_kept_comes_back_and_what_is_broken_does_not() {
        let here = std::env::temp_dir().join(format!("store-test-{}", std::process::id()));
        std::fs::create_dir_all(&here).unwrap();
        let names = |l: &[&[u8]]| l.iter().map(|n| n.to_vec()).collect::<Vec<_>>();
        let s = Store::open_in(&here).unwrap();
        s.keep_piece(b"one", b"first piece");
        s.keep_piece(b"shared", &[7; 1000]);
        s.keep(b"one", &names(&[b"one", b"shared"]));
        assert_eq!((s.of(b"one"), s.piece(b"shared"), s.of(b"shared")), (Some(names(&[b"one", b"shared"])), Some(vec![7; 1000]), None));
        drop(s);
        // Another run; then an end in the middle of writing: zeros for data, and half a line.
        let s = Store::open_in(&here).unwrap();
        assert_eq!((s.count(), s.piece(b"one")), (1, Some(b"first piece".to_vec())));
        s.keep_piece(b"late", &[9; 800]);
        drop(s);
        let mut d = std::fs::read(here.join("programs.bin")).unwrap();
        let n = d.len();
        d[n - 500..].fill(0);
        std::fs::write(here.join("programs.bin"), d).unwrap();
        File::options().append(true).open(here.join("programs.places")).unwrap().write_all(&[1, 2, 3]).unwrap();
        let s = Store::open_in(&here).unwrap();
        assert_eq!((s.piece(b"one"), s.piece(b"late")), (Some(b"first piece".to_vec()), None));
        s.keep_piece(b"late", &[9; 800]);
        drop(s);
        let s = Store::open_in(&here).unwrap();
        assert_eq!((s.piece(b"late"), s.count()), (Some(vec![9; 800]), 1));
        std::fs::remove_dir_all(&here).unwrap();
    }
    #[test]
    fn what_no_name_leads_to_goes() {
        let here = std::env::temp_dir().join(format!("store-sweep-{}", std::process::id()));
        std::fs::create_dir_all(&here).unwrap();
        let s = Store::open_in(&here).unwrap();
        let name = |mark: u64, n: u8| [&mark.to_le_bytes()[..], &[n]].concat();
        // Three programs, one translated by the translator before, one of whose pieces today's has too.
        for (n, mark, pieces) in [(1u8, 7u64, [b"a", b"b"]), (2, 8, [b"b", b"c"]), (3, 8, [b"c", b"d"])] {
            for p in pieces {
                if !s.has_piece(p) {
                    s.keep_piece(p, &[p[0]; 3000]);
                }
            }
            s.keep(&[n], &pieces.map(|p| p.to_vec()));
            s.keep_key(&name(mark, n), &[n]);
        }
        s.keep_piece(b"nobody's", &[0; 9000]);
        let s = s.swept(&here, 8).unwrap();
        assert_eq!((s.count(), s.key(&name(7, 1)), s.key(&name(8, 2))), (2, None, Some(vec![2])));
        assert_eq!((s.piece(b"a"), s.piece(b"b"), s.piece(b"d"), s.of(&[3])), (None, Some(vec![b'b'; 3000]), Some(vec![b'd'; 3000]), Some(vec![b"c".to_vec(), b"d".to_vec()])));
        // Most of it is today's now: nothing goes.
        let end = s.writing.lock().end;
        let s = s.swept(&here, 8).unwrap();
        assert_eq!(s.writing.lock().end, end);
        // The driver doesn't take one: it and its pieces are made anew.
        s.forget(&[3]);
        assert_eq!((s.of(&[3]), s.has_piece(b"d"), s.has_piece(b"b")), (None, false, true));
        drop(s);
        std::fs::remove_dir_all(&here).unwrap();
    }
}
