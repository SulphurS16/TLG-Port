//! The programs' picture (`res/app.ico`: the owner's own at 32 points, the other sizes drawn after it by `tools/release/icon.py`) for windows on systems that take it from the window, and pictures written as PNG
//! files, for tests.

const ICON: &[u8] = include_bytes!("../../../res/app.ico");

/// The one of 64 points: red, green, blue, alpha a point, and its width and height. (The file holds it as Windows' own programs have it: 32 bits a point, blue first, the lowest row first, under a head of 40
/// bytes. Larger ones are PNG files in it.)
#[cfg_attr(windows, allow(dead_code))]
pub fn picture() -> Option<(Vec<u8>, u32, u32)> {
    let word = |o: usize| ICON.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let entry = (0..ICON[4] as usize).map(|i| 6 + i * 16).find(|&e| ICON.get(e) == Some(&64))?;
    let at = word(entry + 12)? as usize;
    let (head, w, h) = (word(at)? as usize, word(at + 4)? as usize, word(at + 8)? as usize / 2);
    if head != 40 || word(at + 12)? >> 16 != 32 {
        return None;
    }
    let rows = ICON.get(at + head..at + head + w * h * 4)?;
    Some((rows.chunks_exact(w * 4).rev().flat_map(|r| r.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0], p[3]])).collect(), w as u32, h as u32))
}

/// A picture `w` wide as a PNG file.
pub fn png(w: usize, px: &[u8]) -> Vec<u8> {
    let mut rows = Vec::with_capacity(px.len() + px.len() / w / 4);
    for r in px.chunks(w * 4) {
        rows.push(0);
        rows.extend_from_slice(r);
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut part = |kind: &[u8; 4], d: &[u8]| {
        out.extend((d.len() as u32).to_be_bytes());
        let from = out.len();
        out.extend_from_slice(kind);
        out.extend_from_slice(d);
        let sum = crate::update::crc32(&out[from..]);
        out.extend(sum.to_be_bytes());
    };
    let head = [&(w as u32).to_be_bytes()[..], &((px.len() / w / 4) as u32).to_be_bytes(), &[8, 6, 0, 0, 0]].concat();
    part(b"IHDR", &head);
    part(b"IDAT", &miniz_oxide::deflate::compress_to_vec_zlib(&rows, 6));
    part(b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_programs_have_a_picture() {
        let (px, w, h) = super::picture().unwrap();
        assert_eq!((px.len(), w, h), (64 * 64 * 4, 64, 64));
        // (The owner's own is in the file as they gave it.)
        let own = &include_bytes!("../../../res/icon-32.ico")[22..];
        assert!(super::ICON.windows(own.len()).any(|w| w == own));
        // (Light letters on a dark ground.)
        let light = |p: &[u8]| p[0] as u32 + p[1] as u32 + p[2] as u32;
        assert!(px.chunks(4).any(|p| light(p) > 500 && p[3] == 255) && px.chunks(4).any(|p| light(p) < 100 && p[3] == 255));
    }
}
