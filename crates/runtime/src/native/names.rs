//! The engine's names.
//!
//! Every name in the game (of things, places, bodies, whatever a script says) is there once and known by its number: 32 bytes each in one table, with the text, a sum of it, how many hold it, and the
//! thing that has it.
//!
//! The engine finds one by the sum, and that takes in only the first 31 letters. The bodies of a place are named after its long file with a number behind (`...#417`): all of one length and one
//! beginning, so hundreds of them lie in one row, and each new one is held against all of them, letter by letter, while the other threads wait for the row. Where a part of a level finished loading,
//! 10 ms of one frame went by with it (found 2026-12-28).
//!
//! So a name is found by all of its letters here. The table itself stays as the engine and everything that reads it know it.

use super::patch::{Replace, base, own, rd, wr};
use parking_lot::{Mutex, RwLock};
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, Ordering::*};

own! {
    find_or_add: 0xe45240, fn(u64, u32, u64, u32) -> u32, find_or_add;
    let_go: 0xe45a60, fn(u32), let_go;
}

/// The engine's functions for names, unless they are to stay (`TLG_NAMES=own`, to compare with).
pub fn functions() -> Vec<Replace> {
    match std::env::var("TLG_NAMES").as_deref() {
        Ok("own") => Vec::new(),
        Ok("check") => {
            let mut t = table();
            t[0].ours = checked as extern "sysv64" fn(u64, u32, u64, u32) -> u32 as usize;
            t[1].ours = checked_let_go as extern "sysv64" fn(u32) as usize;
            t
        }
        _ => table(),
    }
}

/// For tests (`TLG_NAMES=check`): what the engine would have found, by its own rows, against what is found here.
static ROWS: Mutex<Option<HashMap<u16, Vec<u32>>>> = Mutex::new(None);
static CHECKED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
extern "sysv64" fn checked(text: u64, engines: u32, len: u64, stays: u32) -> u32 {
    let mut rows = ROWS.lock();
    let rows = rows.get_or_insert_with(HashMap::new);
    // SAFETY: the caller's text; names in the table with theirs. Compared as `strncmp` does.
    let same = |id: u32| unsafe {
        let at = rd::<u64>(entry(id));
        for i in 0..len as u32 as u64 {
            let (a, b) = (rd::<u8>(at + i), rd::<u8>(text + i));
            if a != b {
                return false;
            }
            if a == 0 {
                break;
            }
        }
        rd::<u32>(entry(id) + 8) == engines
    };
    let engines_own = rows.get(&(engines as u16)).and_then(|r| r.iter().rev().copied().find(|id| same(*id)));
    let id = find_or_add(text, engines, len, stays);
    CHECKED[0].fetch_add(1, Relaxed);
    if id == 0 {
        return 0;
    }
    match engines_own {
        Some(x) if x == id => {}
        None => {
            let r = rows.entry(engines as u16).or_default();
            if r.contains(&id) {
                CHECKED[1].fetch_add(1, Relaxed);
                crate::error!("names: {id} is no name of the engine's");
            }
            r.push(id);
        }
        Some(x) => {
            CHECKED[2].fetch_add(1, Relaxed);
            crate::error!("names: {id} where the engine has {x}, a text of {len} letters");
            let r = rows.entry(engines as u16).or_default();
            if !r.contains(&id) {
                r.push(id);
            }
        }
    }
    id
}
extern "sysv64" fn checked_let_go(id: u32) {
    let mut rows = ROWS.lock();
    // SAFETY: a name in the table.
    let row = unsafe { rd::<u32>(entry(id) + 8) } as u16;
    let_go(id);
    if taken_up(id).load(Acquire) == 0
        && let Some(r) = rows.as_mut().and_then(|r| r.get_mut(&row))
    {
        r.retain(|x| *x != id);
    }
}

const TABLE: u64 = 0x1716230;
/// As many as the engine's table has room for; it counts from the second 512 bytes on.
const MOST: u32 = 0x20_0000;
const FIRST: u32 = 16;
/// So many numbers let go wait before the first of them is given out again.
const RESTS: usize = 4096;

/// A name's place in the engine's table.
fn entry(id: u32) -> u64 {
    base() + TABLE + id as u64 * 32
}
/// How many hold it.
fn held(id: u32) -> &'static AtomicU32 {
    // SAFETY: within the engine's table, which stays; it changes the count with locked instructions too.
    unsafe { AtomicU32::from_ptr((entry(id) + 0x10) as *mut u32) }
}
/// How many times it was taken up after nobody held it, less those who came to let it go (the engine's own way to tell whether it is really over).
fn taken_up(id: u32) -> &'static AtomicU16 {
    // SAFETY: as above.
    unsafe { AtomicU16::from_ptr((entry(id) + 0x16) as *mut u16) }
}

/// The sum is one already.
#[derive(Default)]
struct Same(u64);
impl Hasher for Same {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, _: &[u8]) {
        unreachable!("sums only")
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = v;
    }
}

struct Name {
    id: u32,
    /// Letters, and whether the text is ours to give back.
    len: u32,
    ours: bool,
}
#[derive(Default)]
struct Part {
    names: HashMap<u64, Name, BuildHasherDefault<Same>>,
    /// Those whose sum another name has already.
    odd: Vec<(u64, Name)>,
    /// Room for texts by its size in units of 32 bytes, and what is left of the last piece taken for them. (None goes back to the system: whoever still looks at a text let go finds letters.)
    free: [Vec<u64>; 17],
    room: (u64, usize),
}
static PARTS: LazyLock<Box<[RwLock<Part>]>> = LazyLock::new(|| (0..256).map(|_| RwLock::default()).collect());
/// The sum each name was found by.
static SUMS: LazyLock<Box<[AtomicU64]>> = LazyLock::new(|| {
    let at = std::alloc::Layout::array::<AtomicU64>(MOST as usize).unwrap();
    // SAFETY: zeros are such numbers; the box has the same layout.
    unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(std::alloc::alloc_zeroed(at) as *mut AtomicU64, MOST as usize)) }
});
static NEXT: AtomicU32 = AtomicU32::new(FIRST);
static FREE: Mutex<VecDeque<u32>> = Mutex::new(VecDeque::new());

/// Of all letters and the engine's own sum.
fn sum_of(text: &[u8], engines: u32) -> u64 {
    const K: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut h = (engines as u64 ^ ((text.len() as u64) << 32)).wrapping_mul(K);
    let mut mix = |v: u64| {
        h = (h ^ v).wrapping_mul(K);
        h ^= h >> 29;
    };
    let mut c = text.chunks_exact(8);
    for x in &mut c {
        mix(u64::from_le_bytes(x.try_into().unwrap()));
    }
    let mut last = [0u8; 8];
    last[..c.remainder().len()].copy_from_slice(c.remainder());
    mix(u64::from_le_bytes(last));
    h ^ h >> 32
}
fn part(sum: u64) -> &'static RwLock<Part> {
    &PARTS[(sum >> 56) as usize]
}

/// A name's letters.
fn letters(id: u32, len: u32) -> &'static [u8] {
    // SAFETY: a name in the table and its text, of that length.
    unsafe { std::slice::from_raw_parts(rd::<u64>(entry(id)) as *const u8, len as usize) }
}

impl Part {
    fn find(&self, sum: u64, engines: u32, text: &[u8]) -> Option<u32> {
        // SAFETY: a name in the table.
        let is = |n: &Name| unsafe { rd::<u32>(entry(n.id) + 8) } == engines && letters(n.id, n.len) == text;
        match self.names.get(&sum) {
            Some(n) if is(n) => Some(n.id),
            Some(_) => self.odd.iter().find(|(s, n)| *s == sum && is(n)).map(|(_, n)| n.id),
            None => None,
        }
    }
    /// Room for a text and the zero behind it.
    fn place(&mut self, bytes: usize) -> u64 {
        let units = bytes.div_ceil(32);
        if units >= self.free.len() {
            return Box::leak(vec![0u8; bytes].into_boxed_slice()).as_ptr() as u64;
        }
        if let Some(p) = self.free[units].pop() {
            return p;
        }
        if self.room.1 < units * 32 {
            const PIECE: usize = 16 << 10;
            // (What was left of the one before is used by shorter ones.)
            let left = self.room.1 / 32;
            if left > 0 {
                self.free[left].push(self.room.0);
            }
            self.room = (Box::leak(vec![0u8; PIECE].into_boxed_slice()).as_ptr() as u64, PIECE);
        }
        let p = self.room.0;
        self.room = (p + units as u64 * 32, self.room.1 - units * 32);
        p
    }
}

/// A number nobody has.
fn number() -> u32 {
    let mut free = FREE.lock();
    if free.len() > RESTS || NEXT.load(Relaxed) >= MOST {
        if let Some(id) = free.pop_front() {
            return id;
        }
        crate::fatal_exit(tlg_config::exit::FAULT, "no room for more names");
    }
    NEXT.fetch_add(1, Relaxed)
}

/// Another one takes hold of a name that is there.
fn take(id: u32) -> u32 {
    if held(id).fetch_add(1, AcqRel) == 0 {
        taken_up(id).fetch_add(1, AcqRel);
    }
    id
}

/// The number of a name, which is added when it isn't there yet. `stays`: its text is part of the program and isn't copied.
extern "sysv64" fn find_or_add(text: u64, engines: u32, len: u64, stays: u32) -> u32 {
    // SAFETY: the caller's text, of that many letters or ended by a zero before.
    let letters = unsafe {
        if text == 0 || rd::<u8>(text) == 0 {
            return 0;
        }
        let all = std::slice::from_raw_parts(text as *const u8, len as u32 as usize);
        &all[..all.iter().position(|c| *c == 0).unwrap_or(all.len())]
    };
    let sum = sum_of(letters, engines);
    let part = part(sum);
    if let Some(id) = part.read().find(sum, engines, letters) {
        return take(id);
    }
    let mut p = part.write();
    if let Some(id) = p.find(sum, engines, letters) {
        return take(id);
    }
    let (id, ours) = (number(), stays as u8 == 0);
    let at = if ours {
        let at = p.place(letters.len() + 1);
        // SAFETY: room for as much, which nobody else has.
        unsafe {
            std::ptr::copy_nonoverlapping(letters.as_ptr(), at as *mut u8, letters.len());
            wr::<u8>(at + letters.len() as u64, 0);
        }
        at
    } else {
        text
    };
    let e = entry(id);
    // SAFETY: a place in the engine's table that nobody has, filled as the engine does.
    unsafe {
        wr::<u64>(e, at);
        wr::<u32>(e + 8, engines);
        wr::<u32>(e + 0xC, 0);
        wr::<u32>(e + 0x10, 1);
        wr::<u16>(e + 0x14, len as u16);
        wr::<u16>(e + 0x16, 1);
        wr::<u64>(e + 0x18, 0);
    }
    SUMS[id as usize].store(sum, Relaxed);
    let name = Name { id, len: letters.len() as u32, ours };
    if p.names.contains_key(&sum) {
        p.odd.push((sum, name));
    } else {
        p.names.insert(sum, name);
    }
    id
}

/// The last one who held a name lets go of it. (Somebody may have taken it up again since.)
extern "sysv64" fn let_go(id: u32) {
    if id == 0 || id >= MOST {
        return;
    }
    let sum = SUMS[id as usize].load(Relaxed);
    let mut p = part(sum).write();
    if taken_up(id).fetch_sub(1, AcqRel) != 1 {
        return;
    }
    let name = if p.names.get(&sum).is_some_and(|n| n.id == id) {
        let was = p.names.remove(&sum);
        // (Another one with the same sum moves up, so that it is found.)
        if let Some(i) = p.odd.iter().position(|(s, _)| *s == sum) {
            let (_, n) = p.odd.swap_remove(i);
            p.names.insert(sum, n);
        }
        was
    } else {
        p.odd.iter().position(|(s, n)| *s == sum && n.id == id).map(|i| p.odd.swap_remove(i).1)
    };
    let Some(name) = name else { return };
    if name.ours {
        let units = (name.len as usize + 1).div_ceil(32);
        if units < p.free.len() {
            // SAFETY: a name in the table.
            let at = unsafe { rd::<u64>(entry(id)) };
            p.free[units].push(at);
        }
    }
    drop(p);
    FREE.lock().push_back(id);
}

/// How many names there are, how many numbers were given out, and the longest row there would be by the engine's own sums. For development (`names`).
pub fn told() -> String {
    let (mut n, mut odd, mut bytes) = (0, 0, 0u64);
    let mut rows: HashMap<u16, u32> = HashMap::new();
    for p in PARTS.iter() {
        let p = p.read();
        n += p.names.len();
        odd += p.odd.len();
        for x in p.names.values().chain(p.odd.iter().map(|x| &x.1)) {
            bytes += x.len as u64;
            // SAFETY: a name in the table.
            *rows.entry(unsafe { rd::<u32>(entry(x.id) + 8) } as u16).or_default() += 1;
        }
    }
    let mut long: Vec<(u32, u16)> = rows.into_iter().map(|(r, n)| (n, r)).collect();
    long.sort_unstable_by(|a, b| b.cmp(a));
    let of = |row: u16| {
        // SAFETY: as above.
        PARTS.iter().find_map(|p| p.read().names.values().find(|x| unsafe { rd::<u32>(entry(x.id) + 8) } as u16 == row).map(|x| String::from_utf8_lossy(letters(x.id, x.len)).into_owned())).unwrap_or_default()
    };
    let c = [0, 1, 2].map(|i| CHECKED[i].load(Relaxed));
    let checked = if c[0] > 0 { format!("; checked {} times, {} added twice, {} others than the engine's", c[0], c[1], c[2]) } else { String::new() };
    format!(
        "{n} names of {bytes} letters, {odd} odd, {} numbers given out, {} resting; the engine's longest rows: {}{checked}",
        NEXT.load(Relaxed),
        FREE.lock().len(),
        long.iter().take(6).map(|(n, r)| format!("{n} ({})", of(*r))).collect::<Vec<_>>().join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_names_with_one_beginning_have_sums_of_their_own() {
        let mut seen = std::collections::HashSet::new();
        for i in 0..100_000 {
            assert!(seen.insert(sum_of(format!("Collision_A_Very_Long_Name_Of_A_File_That_Many_Share#{i}").as_bytes(), 7)));
        }
        // Shorter by one, a letter changed, another sum of the engine's: all different.
        let s = sum_of(b"abcdefgh", 1);
        assert!(s != sum_of(b"abcdefg", 1) && s != sum_of(b"abcdefgi", 1) && s != sum_of(b"abcdefgh", 2) && s != sum_of(b"abcdefgh\0", 1));
        assert_eq!(s, sum_of(b"abcdefgh", 1));
    }

    #[test]
    fn room_for_texts_is_used_again() {
        let mut p = Part::default();
        let a = p.place(20);
        let b = p.place(33);
        assert_eq!(b, a + 32);
        assert_eq!(p.place(1), b + 64);
        p.free[1].push(a);
        assert_eq!(p.place(32), a);
        // What is too small for the next one goes to shorter ones.
        while p.room.1 >= 512 {
            p.place(500);
        }
        let left = p.room;
        assert!(left.1 > 0);
        p.place(500);
        assert_eq!(p.free[left.1 / 32].last(), Some(&left.0));
        assert!(p.place(4000) != 0);
    }
}
