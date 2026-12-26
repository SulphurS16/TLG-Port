//! How the launcher's words are written: on Windows by the system itself, in its own font for dialogs and with the player's own settings for text, so that they look as in every other window there;
//! elsewhere with the font that comes along. (From another port; Arabic is new.)

use letters::paper::{Colour, Paper, Side};
use letters::ttf::Face;
use letters::Letters;

/// The size of the words, and of those on the button that matters most.
pub const SIZE: f32 = 12.0;
pub const LARGE: f32 = 13.0;

pub trait Words {
    /// How wide a text is, in pixels, `k` of them for a length of 1.
    fn width(&self, t: &str, k: f32, bold: bool) -> f32;
    /// Writes a line whose middle is at the height `y`, from `x` on, inside `clip` (pixels).
    fn write(&self, on: &mut Paper, t: &str, x: f32, y: f32, k: f32, bold: bool, c: Colour, clip: [f32; 4]);
}

/// Whether a text runs from right to left.
#[cfg(windows)]
fn leftwards(t: &str) -> bool {
    t.chars().find(|c| c.is_alphabetic()).is_some_and(|c| (0x590..0x900).contains(&(c as u32)) || (0xFB1D..0xFF00).contains(&(c as u32)))
}

/// The languages whose letters can be written: Arabic joins its letters and runs from right to left, which only the system's own writing does so far.
pub fn writes(language: &str) -> bool {
    language != "ara" || cfg!(windows) && std::env::var_os("TLG_LAUNCHER_OWN_FONT").is_none()
}

/// The font that comes along, and what stands in for the letters it lacks.
pub struct Own {
    plain: Face,
    bold: Face,
}
impl Own {
    pub fn new(language: Option<&str>) -> Own {
        let inter: &'static [u8] = include_bytes!("../font/InterVariable.ttf");
        let own = |w| Face::new(inter, 0, w).expect("the launcher's own font");
        let (mut plain, mut bold) = (own(400.0), own(650.0));
        let l: &[&str] = match language {
            Some("jpn") => &["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc", "C:/Windows/Fonts/YuGothM.ttc"],
            Some("kor") => &["/System/Library/Fonts/AppleSDGothicNeo.ttc", "C:/Windows/Fonts/malgun.ttf"],
            Some("zhc") => &["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Light.ttc", "C:/Windows/Fonts/msyh.ttc"],
            Some("zht") => &["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Light.ttc", "C:/Windows/Fonts/msjh.ttc"],
            _ => &[],
        };
        let more: &[&str] = if l.is_empty() { &[] } else { &["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc"] };
        if let Some(f) = l.iter().chain(more).find_map(|p| std::fs::read(p).ok()) {
            let f: &'static [u8] = Box::leak(f.into_boxed_slice());
            if let (Ok(a), Ok(b)) = (Face::new(f, 0, 400.0), Face::new(f, 0, 700.0)) {
                (plain, bold) = (plain.or(a), bold.or(b));
            }
        }
        Own { plain, bold }
    }
}
impl Words for Own {
    fn width(&self, t: &str, k: f32, bold: bool) -> f32 {
        if bold { self.bold.width(t, LARGE * k) } else { self.plain.width(t, SIZE * k) }
    }
    fn write(&self, on: &mut Paper, t: &str, x: f32, y: f32, k: f32, bold: bool, c: Colour, clip: [f32; 4]) {
        let (f, size) = if bold { (&self.bold, LARGE * k) } else { (&self.plain, SIZE * k) };
        // (Capitals are 0.73 of the size high: their middle is the line's. A line half out of a list isn't written.)
        if y - size * 0.5 >= clip[1] - 1.0 && y + size * 0.5 <= clip[3] + 1.0 {
            on.text(f, t, x, (y + size * 0.364).round(), size, Side::Left, c, 0.0);
        }
    }
}

#[cfg(windows)]
pub mod system {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use windows_sys::Win32::Foundation::SIZE as Extent;
    use windows_sys::Win32::Graphics::Gdi::*;
    use windows_sys::Win32::UI::HiDpi::SystemParametersInfoForDpi;
    use windows_sys::Win32::UI::WindowsAndMessaging::{NONCLIENTMETRICSW, SPI_GETNONCLIENTMETRICS};

    /// The picture a line is written on before it goes back to the window's.
    const WIDE: i32 = 2048;
    const HIGH: i32 = 128;

    /// Windows' own words.
    pub struct Gdi {
        dc: HDC,
        bits: *mut u8,
        fonts: RefCell<HashMap<(i32, bool), HFONT>>,
    }
    impl Gdi {
        pub fn new() -> Option<Gdi> {
            // SAFETY: a drawing place in memory and a picture for it, kept until the program ends.
            unsafe {
                let dc = CreateCompatibleDC(std::ptr::null_mut());
                let mut about: BITMAPINFO = std::mem::zeroed();
                about.bmiHeader = BITMAPINFOHEADER { biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32, biWidth: WIDE, biHeight: -HIGH, biPlanes: 1, biBitCount: 32, ..std::mem::zeroed() };
                let mut bits = std::ptr::null_mut();
                let b = CreateDIBSection(dc, &about, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
                if dc.is_null() || b.is_null() || bits.is_null() {
                    return None;
                }
                SelectObject(dc, b as _);
                SetBkMode(dc, TRANSPARENT as _);
                Some(Gdi { dc, bits: bits as *mut u8, fonts: RefCell::default() })
            }
        }
        /// The font of the system's dialogs, as large as the desktop has it there; the bold one a tenth larger.
        fn font(&self, k: f32, bold: bool) -> HFONT {
            let dpi = (k * 96.0).round() as i32;
            *self.fonts.borrow_mut().entry((dpi, bold)).or_insert_with(|| {
                // SAFETY: a record of the size it says it has.
                unsafe {
                    let mut m: NONCLIENTMETRICSW = std::mem::zeroed();
                    m.cbSize = std::mem::size_of::<NONCLIENTMETRICSW>() as u32;
                    SystemParametersInfoForDpi(SPI_GETNONCLIENTMETRICS, m.cbSize, &mut m as *mut _ as *mut _, 0, dpi as u32);
                    let mut f = m.lfMessageFont;
                    if bold {
                        f.lfHeight = f.lfHeight * 110 / 100;
                        f.lfWeight = 600;
                    }
                    CreateFontIndirectW(&f)
                }
            })
        }
        fn extent(&self, w: &[u16]) -> Extent {
            let mut e = Extent { cx: 0, cy: 0 };
            // SAFETY: the text's letters and their number.
            unsafe { GetTextExtentPoint32W(self.dc, w.as_ptr(), w.len() as i32, &mut e) };
            e
        }
    }
    impl Words for Gdi {
        fn width(&self, t: &str, k: f32, bold: bool) -> f32 {
            let w: Vec<u16> = t.encode_utf16().collect();
            // SAFETY: a font made above.
            unsafe { SelectObject(self.dc, self.font(k, bold) as _) };
            self.extent(&w).cx as f32
        }
        fn write(&self, on: &mut Paper, t: &str, x: f32, y: f32, k: f32, bold: bool, c: Colour, clip: [f32; 4]) {
            let w: Vec<u16> = t.encode_utf16().collect();
            // SAFETY: as above.
            unsafe { SelectObject(self.dc, self.font(k, bold) as _) };
            let e = self.extent(&w);
            let (left, top) = (x.round() as i32, (y - e.cy as f32 / 2.0).round() as i32);
            // (With a margin: letters may reach beyond their own width.)
            let (from, high) = (left - 4, e.cy.min(HIGH));
            let wide = (e.cx + 8).min(WIDE);
            let px = |v: f32| v.round() as i32;
            let area = [from.max(px(clip[0])).max(0), top.max(px(clip[1])).max(0), (from + wide).min(px(clip[2])).min(on.width as i32), (top + high).min(px(clip[3])).min(on.height as i32)];
            if area[2] <= area[0] || area[3] <= area[1] {
                return;
            }
            let each = |on: &mut Paper, f: &dyn Fn(&mut [u8], &mut [u8])| {
                for v in area[1]..area[3] {
                    let at = (v as usize * on.width as usize + area[0] as usize) * 4;
                    let n = (area[2] - area[0]) as usize * 4;
                    // SAFETY: a part of a row of the picture made above: `area` is inside of what the line covers.
                    let row = unsafe { std::slice::from_raw_parts_mut(self.bits.add(((v - top) * WIDE + area[0] - from) as usize * 4), n) };
                    f(&mut on.pixels[at..at + n], row);
                }
            };
            // (Its blue comes first.)
            each(on, &|p, q| p.chunks_exact(4).zip(q.chunks_exact_mut(4)).for_each(|(p, q)| q.copy_from_slice(&[p[2], p[1], p[0], 255])));
            // SAFETY: the text's letters; everything drawn is done before the bits are read.
            unsafe {
                let b = c.map(|v| (v * 255.0).round() as u32);
                SetTextColor(self.dc, b[0] | b[1] << 8 | b[2] << 16);
                // (Its full stop at the left end, where its sentences end.)
                SetTextAlign(self.dc, if leftwards(t) { TA_RTLREADING } else { 0 });
                TextOutW(self.dc, 4, 0, w.as_ptr(), w.len() as i32);
                GdiFlush();
            }
            each(on, &|p, q| p.chunks_exact_mut(4).zip(q.chunks_exact(4)).for_each(|(p, q)| p.copy_from_slice(&[q[2], q[1], q[0], 255])));
        }
    }
}

/// The system's own words where it has some for us, else ours.
pub fn best(language: Option<&str>) -> Box<dyn Words> {
    #[cfg(windows)]
    if std::env::var_os("TLG_LAUNCHER_OWN_FONT").is_none()
        && let Some(g) = system::Gdi::new()
    {
        return Box::new(g);
    }
    Box::new(Own::new(language))
}
