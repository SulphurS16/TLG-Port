//! `name = value` text files with `#` comment lines. Lines are kept as they
//! are; `set` replaces the value in the first line with that name (later
//! duplicates are dropped) or appends a line, so comments, order and the
//! player's own spelling survive a rewrite.

use std::path::Path;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KvFile {
    lines: Vec<String>,
}

/// The name and raw value of a setting line (None for blank and comment
/// lines). The value is everything after the first `=`, trimmed.
pub fn split_line(line: &str) -> Option<(String, &str)> {
    let t = line.trim();
    if t.is_empty() || t.starts_with('#') {
        return None;
    }
    let (k, v) = t.split_once('=')?;
    Some((k.trim().to_ascii_lowercase(), v.trim()))
}

/// A value without a trailing ` # comment` (for values that are never
/// paths).
pub fn strip_comment(v: &str) -> &str {
    match v.find(" #").or_else(|| v.find("\t#")) {
        Some(i) => v[..i].trim_end(),
        None if v.starts_with('#') => "",
        None => v,
    }
}

/// A setting's line with another value: the name as the player wrote it, the room around the sign and, with `remark`, what stands
/// behind the value stay.
fn replaced(line: &str, value: &str, remark: bool) -> String {
    let at = line.find('=').map_or(line.len(), |i| i + 1);
    let (name, rest) = line.split_at(at);
    let old = rest.trim();
    let gap = if old.is_empty() { if name.trim_end_matches('=').ends_with(char::is_whitespace) { " " } else { "" } } else { &rest[..rest.len() - rest.trim_start().len()] };
    let behind = if remark { &old[strip_comment(old).len()..] } else { "" };
    format!("{name}{gap}{value}{behind}").trim_end().to_string()
}

impl KvFile {
    pub fn parse(text: &str) -> KvFile {
        KvFile { lines: text.lines().map(|l| l.trim_end_matches('\r').to_string()).collect() }
    }

    /// The file's lines, or an empty file if it does not exist.
    pub fn load(path: &Path) -> std::io::Result<KvFile> {
        Ok(files::read(path)?.map_or_else(KvFile::default, |t| KvFile::parse(&t)))
    }

    /// Setting lines in file order: (line index, lower-case name, raw value).
    pub fn entries(&self) -> impl Iterator<Item = (usize, String, &str)> {
        self.lines.iter().enumerate().filter_map(|(i, l)| split_line(l).map(|(k, v)| (i, k, v)))
    }

    /// The raw value of the first line named `key`.
    pub fn get(&self, key: &str) -> Option<&str> {
        let key = key.to_ascii_lowercase();
        self.entries().find(|(_, k, _)| *k == key).map(|(_, _, v)| v)
    }

    pub fn set(&mut self, key: &str, value: &str) {
        self.put(key, value, false);
    }

    /// The same; `remark`: what stands behind a ` #` in the line is a remark and stays.
    pub fn put(&mut self, key: &str, value: &str, remark: bool) {
        let lk = key.to_ascii_lowercase();
        let idx: Vec<usize> = self.entries().filter(|(_, k, _)| *k == lk).map(|(i, _, _)| i).collect();
        match idx.first() {
            Some(&first) => {
                self.lines[first] = replaced(&self.lines[first], value, remark);
                for &i in idx[1..].iter().rev() {
                    self.lines.remove(i);
                }
            }
            None => self.lines.push(if value.is_empty() { format!("{key} =") } else { format!("{key} = {value}") }),
        }
    }

    /// A line that isn't there yet, with a remark over it (none where the line before says the same).
    pub fn add(&mut self, remark: &str, key: &str, value: &str) {
        if !remark.is_empty() && self.lines.iter().rev().take(2).all(|l| l != remark) {
            self.lines.push(remark.to_string());
        }
        self.put(key, value, false);
    }

    pub fn remove(&mut self, key: &str) {
        let lk = key.to_ascii_lowercase();
        let idx: Vec<usize> = self.entries().filter(|(_, k, _)| *k == lk).map(|(i, _, _)| i).collect();
        for &i in idx.iter().rev() {
            self.lines.remove(i);
        }
    }

    pub fn text(&self) -> String {
        let mut s = self.lines.join("\r\n");
        s.push_str("\r\n");
        s
    }

    /// Writes the file atomically (a temporary file renamed over it).
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        files::replace(path, self.text().as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_keeps_comments_and_order() {
        let mut f = KvFile::parse("# head\nvsync = on\n\n# mode\nDisplay_Mode = windowed # note\nvsync = off\n");
        assert_eq!(f.get("display_mode"), Some("windowed # note"));
        assert_eq!(strip_comment(f.get("display_mode").unwrap()), "windowed");
        assert_eq!(f.get("vsync"), Some("on"));
        f.set("vsync", "fast");
        f.set("monitor", r"\\.\DISPLAY2");
        assert_eq!(f.text(), "# head\r\nvsync = fast\r\n\r\n# mode\r\nDisplay_Mode = windowed # note\r\nmonitor = \\\\.\\DISPLAY2\r\n");
        f.remove("display_mode");
        assert_eq!(f.get("display_mode"), None);
        f.set("game_dir", "");
        assert_eq!(f.get("game_dir"), Some(""));
    }

    #[test]
    fn a_line_keeps_its_form() {
        let mut f = KvFile::parse("VSync=on\t# mine\n  Volume =  50\ngame_dir =\nmonitor=\n");
        f.put("vsync", "off", true);
        f.set("volume", "60");
        f.set("game_dir", r"D:\#1");
        f.set("monitor", "x");
        f.add("# Bloom.", "bloom", "off");
        f.add("# Bloom.", "bloom2", "on");
        assert_eq!(f.text(), "VSync=off\t# mine\r\n  Volume =  60\r\ngame_dir = D:\\#1\r\nmonitor=x\r\n# Bloom.\r\nbloom = off\r\nbloom2 = on\r\n");
    }

    #[test]
    fn comments_stripped_only_after_space() {
        assert_eq!(strip_comment("2.5 # faster"), "2.5");
        assert_eq!(strip_comment(r"C:\Games\#1"), r"C:\Games\#1");
        assert_eq!(strip_comment("# all comment"), "");
    }
}
