//! Minimal process-wide logger: buffered file sink plus stderr for warnings/errors.

use parking_lot::Mutex;
use std::cell::RefCell;
use std::fmt;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(u8)]
pub enum Level {
    Error = 0,
    Warn = 1,
    Info = 2,
    Debug = 3,
    Trace = 4,
}

pub static LEVEL: AtomicU8 = AtomicU8::new(Level::Info as u8);
/// When set, every HLE call is logged with its arguments and result.
pub static TRACE_HLE: AtomicBool = AtomicBool::new(false);

static SINK: Mutex<Option<BufWriter<File>>> = Mutex::new(None);
static START: OnceLock<Instant> = OnceLock::new();

thread_local! {
    static THREAD_NAME: RefCell<String> = RefCell::new(String::new());
}

pub fn init(path: &Path) -> std::io::Result<()> {
    START.get_or_init(Instant::now);
    let f = File::create(path)?;
    *SINK.lock() = Some(BufWriter::with_capacity(1 << 20, f));
    Ok(())
}

pub fn set_thread_name(name: &str) {
    THREAD_NAME.with(|n| *n.borrow_mut() = name.to_string());
    if let Some(side) = crate::thread::side(name) {
        cores::mine(side);
    }
    crate::sampler::register_current_thread(name);
}

pub fn thread_name() -> String {
    THREAD_NAME.with(|n| {
        let n = n.borrow();
        if n.is_empty() {
            std::thread::current().name().unwrap_or("?").to_string()
        } else {
            n.clone()
        }
    })
}

#[inline]
pub fn enabled(level: Level) -> bool {
    level as u8 <= LEVEL.load(Ordering::Relaxed)
}

/// When logging started (the run's time origin).
pub fn start_instant() -> Instant {
    *START.get_or_init(Instant::now)
}

pub fn elapsed_ms() -> f64 {
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
}

/// Personal data kept out of logs and crash reports: the user profile path,
/// the user and computer names (whole words). (pattern, replacement, whole
/// words only).
fn redactions() -> &'static [(String, &'static str, bool)] {
    static R: OnceLock<Vec<(String, &'static str, bool)>> = OnceLock::new();
    R.get_or_init(|| {
        let var = |n: &str| std::env::var(n).ok().map(|v| v.trim().to_string()).filter(|v| v.len() >= 2);
        let mut v = Vec::new();
        if let Some(p) = var("USERPROFILE").filter(|p| p.len() >= 4) {
            let p = p.replace('/', "\\");
            // (Also as Debug formatting prints paths: backslashes doubled.)
            v.push((p.replace('\\', "\\\\"), "%USERPROFILE%", false));
            v.push((p.replace('\\', "/"), "%USERPROFILE%", false));
            v.push((p, "%USERPROFILE%", false));
        }
        if let Some(u) = var("USERNAME") {
            v.push((u, "<user>", true));
        }
        if let Some(c) = var("COMPUTERNAME") {
            v.push((c, "<computer>", true));
        }
        v
    })
}

/// `s` with personal data replaced (ASCII case-insensitive).
pub fn redact(s: &str) -> std::borrow::Cow<'_, str> {
    let mut out = std::borrow::Cow::Borrowed(s);
    for (pat, rep, words) in redactions() {
        let hay = out.to_ascii_lowercase();
        let pl = pat.to_ascii_lowercase();
        if !hay.contains(&pl) {
            continue;
        }
        let word = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        let mut res = String::with_capacity(out.len());
        let (mut i, src) = (0usize, out.as_ref());
        while let Some(off) = hay[i..].find(&pl) {
            let at = i + off;
            let end = at + pl.len();
            let bounded = !*words || (!word(src[..at].chars().next_back()) && !word(src[end..].chars().next()));
            res.push_str(&src[i..at]);
            res.push_str(if bounded { rep } else { &src[at..end] });
            i = end;
        }
        res.push_str(&src[i..]);
        out = std::borrow::Cow::Owned(res);
    }
    out
}

/// The same for a file of somebody else's making that isn't text all through (the graphics driver's dump of a lost card): letters are written over one by one, in either width, so that nothing in it moves.
pub fn redact_bytes(b: &mut [u8]) {
    for (pat, _, words) in redactions() {
        for wide in [false, true] {
            hide(b, pat.as_bytes(), *words, wide);
        }
    }
}
/// `what` out of `b`, whatever its case; `wide`: each letter with a zero behind it; `words`: only where no letter or digit stands on either side.
fn hide(b: &mut [u8], what: &[u8], words: bool, wide: bool) {
    let step = 1 + wide as usize;
    let n = what.len() * step;
    if !what.is_ascii() || what.is_empty() {
        return;
    }
    let letter = |b: &[u8], i: usize| b.get(i).is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_') && (!wide || b.get(i + 1) == Some(&0));
    let mut i = 0;
    while i + n <= b.len() {
        let here = (0..what.len()).all(|k| b[i + k * step].eq_ignore_ascii_case(&what[k]) && (!wide || b[i + k * step + 1] == 0));
        if here && !(words && (i >= step && letter(b, i - step) || letter(b, i + n))) {
            (0..what.len()).for_each(|k| b[i + k * step] = b'x');
            i += n;
        } else {
            i += 1;
        }
    }
}

pub fn write(level: Level, args: fmt::Arguments) {
    let tag = match level {
        Level::Error => "E",
        Level::Warn => "W",
        Level::Info => "I",
        Level::Debug => "D",
        Level::Trace => "T",
    };
    let line = format!("[{:>10.3}][{}] {}: {}\n", elapsed_ms(), thread_name(), tag, args);
    let line = redact(&line);
    if level <= Level::Warn {
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
    let mut sink = SINK.lock();
    if let Some(w) = sink.as_mut() {
        let _ = w.write_all(line.as_bytes());
        if level <= Level::Warn {
            let _ = w.flush();
        }
    } else if level > Level::Warn {
        let _ = std::io::stderr().write_all(line.as_bytes());
    }
}

pub fn flush() {
    if let Some(w) = SINK.lock().as_mut() {
        let _ = w.flush();
    }
}

/// What a program that ends right after has to say. (The log may be held by this very thread, or by one that no longer runs: not waited for for long.)
pub fn last_words(text: &str) {
    let line = redact(&format!("[{:>10.3}][{}] E: {text}\n", elapsed_ms(), thread_name())).into_owned();
    let _ = std::io::stderr().write_all(line.as_bytes());
    if let Some(mut g) = SINK.try_lock_for(std::time::Duration::from_millis(500)) {
        if let Some(w) = g.as_mut() {
            let _ = w.write_all(line.as_bytes()).and_then(|_| w.flush());
        }
    }
}

/// Flush without blocking if another thread holds the sink (used from crash handlers).
pub fn try_flush() {
    if let Some(mut g) = SINK.try_lock() {
        if let Some(w) = g.as_mut() {
            let _ = w.flush();
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn names_go_out_of_a_file_that_is_no_text() {
        use super::hide;
        let wide = |s: &str| s.encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<u8>>();
        let mut b = b"\0\x01D:\\Games\\Anna\\Games\\tlg.exe\0annabel Anna\0\xff".to_vec();
        hide(&mut b, b"d:\\games\\anna", false, false);
        assert_eq!(b, b"\0\x01xxxxxxxxxxxxx\\Games\\tlg.exe\0annabel Anna\0\xff");
        // (A name only as a word of its own.)
        hide(&mut b, b"anna", true, false);
        assert_eq!(b, b"\0\x01xxxxxxxxxxxxx\\Games\\tlg.exe\0annabel xxxx\0\xff");
        let mut b = [&[7u8][..], &wide("D:\\Games\\Anna\\x Anna Annabel")].concat();
        hide(&mut b, b"Anna", true, true);
        let is = wide("D:\\Games\\xxxx\\x xxxx Annabel");
        assert_eq!(b[1..], is[..]);
    }
    #[test]
    fn redaction() {
        let user = std::env::var("USERNAME").unwrap_or_default();
        let profile = std::env::var("USERPROFILE").unwrap_or_default();
        if user.len() < 2 || profile.len() < 4 {
            return;
        }
        let s = format!("save {}\\AppData\\Roaming\\TLG and {} (by {user}) {user}x", profile.to_ascii_uppercase(), profile.replace('\\', "/"));
        let r = super::redact(&s);
        assert_eq!(r, format!("save %USERPROFILE%\\AppData\\Roaming\\TLG and %USERPROFILE% (by <user>) {user}x"));
        let dbg = format!("{:?}", vec![std::path::PathBuf::from(format!("{profile}\\AppData"))]);
        assert_eq!(super::redact(&dbg), "[\"%USERPROFILE%\\\\AppData\"]");
        assert!(matches!(super::redact("nothing personal"), std::borrow::Cow::Borrowed(_)));
    }
}

#[macro_export]
macro_rules! error { ($($t:tt)*) => { $crate::log::write($crate::log::Level::Error, format_args!($($t)*)) } }
#[macro_export]
macro_rules! warn { ($($t:tt)*) => { if $crate::log::enabled($crate::log::Level::Warn) { $crate::log::write($crate::log::Level::Warn, format_args!($($t)*)) } } }
#[macro_export]
macro_rules! info { ($($t:tt)*) => { if $crate::log::enabled($crate::log::Level::Info) { $crate::log::write($crate::log::Level::Info, format_args!($($t)*)) } } }
#[macro_export]
macro_rules! debug { ($($t:tt)*) => { if $crate::log::enabled($crate::log::Level::Debug) { $crate::log::write($crate::log::Level::Debug, format_args!($($t)*)) } } }
#[macro_export]
macro_rules! trace { ($($t:tt)*) => { if $crate::log::enabled($crate::log::Level::Trace) { $crate::log::write($crate::log::Level::Trace, format_args!($($t)*)) } } }
