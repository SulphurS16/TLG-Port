//! Files that must not be lost, a player's settings above all: read with patience (a virus scanner or a backup may hold one for a moment, and that is not the same as there
//! being none), read however an editor saved them, and written beside and then put in their place, so that a program or a PC that stops in the middle leaves the old one whole.
//! (From another port, `crates/files`, 2026-12-24.)

use std::io;
use std::path::Path;
use std::time::Duration;

/// SHA-256 of some bytes, in hexadecimal (FIPS 180-4).
pub fn sha256(data: &[u8]) -> String {
    // (The first 32 bits of the broken parts of the cube roots of the first 64 primes, and of the square roots of the first eight.)
    fn part(n: u64, root: u32) -> u32 {
        // The whole root of n * 2^(32 * root), whose lowest 32 bits are those behind the point.
        let want = (n as u128) << (32 * root);
        let (mut lo, mut hi) = (0u128, 1u128 << 40);
        while hi - lo > 1 {
            let m = (lo + hi) / 2;
            if (0..root).fold(Some(1u128), |p, _| p.and_then(|p| p.checked_mul(m))).is_some_and(|p| p <= want) { lo = m } else { hi = m }
        }
        lo as u32
    }
    let primes: Vec<u64> = (2u64..).filter(|n| (2..*n).take_while(|d| d * d <= *n).all(|d| n % d != 0)).take(64).collect();
    let k: Vec<u32> = primes.iter().map(|&p| part(p, 3)).collect();
    let mut h: [u32; 8] = std::array::from_fn(|i| part(primes[i], 2));
    let mut block = |b: &[u8]| {
        let mut w = [0u32; 64];
        for (w, b) in w.iter_mut().zip(b.chunks_exact(4)) {
            *w = u32::from_be_bytes(b.try_into().unwrap());
        }
        for i in 16..64 {
            let (a, b) = (w[i - 15], w[i - 2]);
            let (a, b) = (a.rotate_right(7) ^ a.rotate_right(18) ^ a >> 3, b.rotate_right(17) ^ b.rotate_right(19) ^ b >> 10);
            w[i] = w[i - 16].wrapping_add(a).wrapping_add(w[i - 7]).wrapping_add(b);
        }
        let mut v = h;
        for i in 0..64 {
            let (a, e) = (v[0], v[4]);
            let one = v[7].wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25)).wrapping_add(e & v[5] ^ !e & v[6]).wrapping_add(k[i]).wrapping_add(w[i]);
            let two = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22)).wrapping_add(a & v[1] ^ a & v[2] ^ v[1] & v[2]);
            v = [one.wrapping_add(two), a, v[1], v[2], v[3].wrapping_add(one), e, v[5], v[6]];
        }
        h.iter_mut().zip(v).for_each(|(h, v)| *h = h.wrapping_add(v));
    };
    let whole = data.chunks_exact(64);
    let mut last = whole.remainder().to_vec();
    whole.for_each(&mut block);
    last.push(0x80);
    last.resize((last.len() + 8).next_multiple_of(64) - 8, 0);
    last.extend((data.len() as u64 * 8).to_be_bytes());
    last.chunks_exact(64).for_each(&mut block);
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// Tries again for a third of a second what somebody else is in the way of.
fn patiently<T>(mut f: impl FnMut() -> io::Result<T>, over: impl Fn(&io::Error) -> bool) -> io::Result<T> {
    let mut tries = 0;
    loop {
        match f() {
            Err(e) if tries < 10 && !over(&e) => std::thread::sleep(Duration::from_millis(30)),
            r => return r,
        }
        tries += 1;
    }
}

/// What a file holds. None: there is none. An error: there is one, and it can't be read now.
pub fn there(p: &Path) -> io::Result<Option<Vec<u8>>> {
    let gone = |e: &io::Error| matches!(e.kind(), io::ErrorKind::NotFound | io::ErrorKind::NotADirectory);
    match patiently(|| std::fs::read(p), gone) {
        Err(e) if gone(&e) => Ok(None),
        r => r.map(Some),
    }
}

/// The text in a file however an editor saved it: UTF-8 with its mark or without, UTF-16 with its mark, else a byte a letter as Western Europe's old pages have them.
pub fn text(b: &[u8]) -> String {
    let wide = |b: &[u8], of: fn([u8; 2]) -> u16| String::from_utf16_lossy(&b.chunks_exact(2).map(|c| of([c[0], c[1]])).collect::<Vec<u16>>());
    match b {
        [0xEF, 0xBB, 0xBF, rest @ ..] => String::from_utf8_lossy(rest).into_owned(),
        [0xFF, 0xFE, rest @ ..] => wide(rest, u16::from_le_bytes),
        [0xFE, 0xFF, rest @ ..] => wide(rest, u16::from_be_bytes),
        _ => String::from_utf8(b.to_vec()).unwrap_or_else(|_| b.iter().map(|c| *c as char).collect()),
    }
}

/// The text of a file that is there.
pub fn read(p: &Path) -> io::Result<Option<String>> {
    Ok(there(p)?.map(|b| text(&b)))
}

/// Puts new contents in a file's place: written beside it and on the disk first, then the one name goes over to them.
pub fn replace(p: &Path, contents: &[u8]) -> io::Result<()> {
    use std::io::Write;
    if let Some(d) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(d)?;
    }
    let mut name = p.file_name().ok_or(io::ErrorKind::InvalidInput)?.to_os_string();
    name.push(format!(".{}.new", std::process::id()));
    let beside = p.with_file_name(name);
    let r = patiently(
        || {
            let mut f = std::fs::File::create(&beside)?;
            f.write_all(contents)?;
            f.sync_all()?;
            drop(f);
            std::fs::rename(&beside, p)
        },
        |e| matches!(e.kind(), io::ErrorKind::StorageFull | io::ErrorKind::ReadOnlyFilesystem),
    );
    if r.is_err() {
        let _ = std::fs::remove_file(&beside);
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sums_are_the_standards() {
        assert_eq!(sha256(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        assert_eq!(sha256(&vec![b'a'; 1_000_000]), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    }

    #[test]
    fn a_text_is_read_however_it_was_saved() {
        let wide = |mark: [u8; 2], of: fn(u16) -> [u8; 2]| mark.into_iter().chain("a = ü".encode_utf16().flat_map(of)).collect::<Vec<u8>>();
        for b in ["a = ü".as_bytes().to_vec(), "\u{feff}a = ü".as_bytes().to_vec(), wide([0xFF, 0xFE], u16::to_le_bytes), wide([0xFE, 0xFF], u16::to_be_bytes), b"a = \xFC".to_vec()] {
            assert_eq!(text(&b), "a = ü");
        }
    }

    #[test]
    fn a_file_is_replaced_whole_and_none_is_none() {
        let d = std::env::temp_dir().join(format!("files-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let f = d.join("deep").join("settings.ini");
        assert!(there(&f).unwrap().is_none());
        replace(&f, b"one").unwrap();
        replace(&f, b"two, longer").unwrap();
        assert_eq!(read(&f).unwrap().as_deref(), Some("two, longer"));
        // Nothing is left beside it.
        assert_eq!(std::fs::read_dir(f.parent().unwrap()).unwrap().count(), 1);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
