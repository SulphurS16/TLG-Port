//! The port's own texts in the languages of the game: `words/<language>.txt`, a line for each: the English text, a tab, the other language's. `{}` stands for what changes in it (a number, a name, a time).
//! What has no line stays English. A language is called by the code of the game's own archive for it (`trico_<code>.psarc`, `settings::Language::variants`). The list of all texts: `words/en.txt`.
//!
//! (After another port, `crates/config/src/words.rs`. The words themselves are their another port's wherever that says the same, Arabic is their another port's: `docs/PROVENANCE.md`.)

use crate::settings::Language;
use std::collections::HashMap;
use std::sync::OnceLock;

/// The languages with words of their own. (American and British English are the port's own. The two kinds of French the game has share one list: the port says nothing in which they differ.)
static FILES: &[(&str, &str)] = &[
    ("ara", include_str!("words/ar.txt")),
    ("dan", include_str!("words/da.txt")),
    ("dut", include_str!("words/nl.txt")),
    ("esl", include_str!("words/es-419.txt")),
    ("ess", include_str!("words/es-ES.txt")),
    ("fin", include_str!("words/fi.txt")),
    ("frc", include_str!("words/fr.txt")),
    ("frf", include_str!("words/fr.txt")),
    ("ger", include_str!("words/de.txt")),
    ("ita", include_str!("words/it.txt")),
    ("jpn", include_str!("words/ja.txt")),
    ("kor", include_str!("words/ko.txt")),
    ("nor", include_str!("words/no.txt")),
    ("pol", include_str!("words/pl.txt")),
    ("ptb", include_str!("words/pt-BR.txt")),
    ("ptp", include_str!("words/pt-PT.txt")),
    ("rus", include_str!("words/ru.txt")),
    ("swe", include_str!("words/sv.txt")),
    ("tur", include_str!("words/tr.txt")),
    ("zhc", include_str!("words/zh-CN.txt")),
    ("zht", include_str!("words/zh-TW.txt")),
];

#[derive(Default)]
struct Words {
    whole: HashMap<&'static str, &'static str>,
    /// Texts with something in them that changes: what stands around it, and the other language's.
    parts: Vec<(Vec<&'static str>, &'static str)>,
}

fn words(language: &str) -> Option<&'static Words> {
    static ALL: OnceLock<HashMap<&'static str, Words>> = OnceLock::new();
    let all = ALL.get_or_init(|| {
        let read = |file: &'static str| {
            let mut w = Words::default();
            for l in file.lines().filter(|l| !l.starts_with('#')) {
                let Some((from, to)) = l.split_once('\t') else { continue };
                if to.is_empty() {
                    continue;
                }
                if from.contains("{}") { w.parts.push((from.split("{}").collect(), to)) } else { w.whole.insert(from, to); }
            }
            // (The text that says the most itself first: `{} is missing or damaged.` before `{} is missing.`)
            w.parts.sort_by_key(|p| std::cmp::Reverse(p.0.iter().map(|s| s.len()).sum::<usize>()));
            w
        };
        FILES.iter().map(|&(language, file)| (language, read(file))).collect()
    });
    all.get(language)
}

/// What stands for each `{}` of a text, put into the other language's in the same order, each with `before` in front.
fn fill(pieces: &[&str], to: &str, text: &str, before: &str) -> Option<String> {
    let mut rest = text.strip_prefix(pieces[0])?;
    let mut given = Vec::new();
    for (k, piece) in pieces[1..].iter().enumerate() {
        // (The last piece ends the text.)
        let i = if k + 2 == pieces.len() { rest.strip_suffix(piece)?.len() } else { rest.find(piece)? };
        given.push(&rest[..i]);
        rest = &rest[i + piece.len()..];
    }
    let mut given = given.into_iter();
    let mut out = String::new();
    for (k, piece) in to.split("{}").enumerate() {
        if k > 0 {
            out.push_str(before);
            out.push_str(given.next()?);
        }
        out.push_str(piece);
    }
    Some(out)
}

/// A text in another language; None where there is nothing for it.
pub fn say(language: &str, text: &str) -> Option<String> {
    let w = words(language)?;
    // (In a text from right to left, numbers and names stay from left to right: 2560 x 1440. An unseen sign says so.)
    let before = if language == "ara" { "\u{200e}" } else { "" };
    let find = |text: &str| w.parts.iter().find_map(|(pieces, to)| fill(pieces, to, text, before));
    // (A text with what went wrong at its end, where nobody knows that.)
    w.whole.get(text).map(|s| s.to_string()).or_else(|| find(text)).or_else(|| find(&format!("{text} ")).map(|t| t.trim_end_matches([' ', '\u{200e}']).to_string()))
}

/// All texts of a language (for tests of how they are drawn).
pub fn all(language: &str) -> Vec<&'static str> {
    FILES.iter().filter(|f| f.0 == language).flat_map(|f| f.1.lines()).filter(|l| !l.starts_with('#')).filter_map(|l| l.split_once('\t')).map(|l| l.1).collect()
}

/// A text in the pieces between which a line may end: after blanks and in paths, and between the signs of languages that have no blanks (but none of them begins with what ends a sentence, and none ends
/// with what opens a bracket).
pub fn pieces(text: &str) -> Vec<&str> {
    let (mut out, mut from) = (Vec::new(), 0);
    let mut l = text.char_indices().peekable();
    while let Some((i, c)) = l.next() {
        let Some(&(_, next)) = l.peek() else { break };
        let wide = |c: char| c as u32 >= 0x2E80;
        let ends = match c {
            ' ' => next != ' ',
            '/' | '\\' => true,
            _ => (wide(c) || wide(next)) && next != ' ',
        };
        if ends && !"、。，．！？）」』】〉》〕］｝ー・々ぁぃぅぇぉっゃゅょァィゥェォッャュョ%.,!?)".contains(next) && !"（「『【〈《〔［｛(".contains(c) {
            out.push(&text[from..i + c.len_utf8()]);
            from = i + c.len_utf8();
        }
    }
    out.push(&text[from..]);
    out
}

/// The language of the player's PC (`de`, and the country where there is one), by the game's code for it. None: English, or one the game has no words for.
pub fn of_pc(language: &str, country: &str) -> Option<&'static str> {
    let l = Language::of_pc(language, country)?;
    let c = country.to_ascii_uppercase();
    // (Of a language with two kinds the one of that country.)
    let own = match l {
        Language::Spanish if matches!(c.as_str(), "" | "ES") => "ess",
        Language::French if c != "CA" => "frf",
        Language::Portuguese if c != "BR" => "ptp",
        l => l.variants()[0].1,
    };
    words(own).map(|_| own)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENGLISH: &str = include_str!("words/en.txt");
    fn known() -> std::collections::HashSet<&'static str> {
        ENGLISH.lines().filter(|l| !l.starts_with('#') && !l.is_empty()).collect()
    }

    #[test]
    fn what_changes_in_a_text_stays_in_place() {
        assert_eq!(fill(&["", " of ", " earned"], "{} von {} erhalten", "3 of 24 earned", "").as_deref(), Some("3 von 24 erhalten"));
        assert_eq!(fill(&["Match Screen (", ")"], "x", "Unlimited", ""), None);
        assert_eq!(fill(&["Backup of ", ""], "Sicherung vom {}", "Backup of 2026-12-23 17:29", "").as_deref(), Some("Sicherung vom 2026-12-23 17:29"));
        // The text that says more itself is the one meant.
        assert_ne!(say("ger", "100 % (Original)"), say("ger", "100 % (Native)"));
        assert!(say("ger", "param.sfo is damaged.").unwrap().starts_with("param.sfo ") && say("fre", "x").is_none());
        assert_eq!((say("ger", "The download stopped."), say("ger", "The game is")), (Some("Der Download wurde abgebrochen.".into()), None));
        assert_eq!(say("frf", "300 nits (Original)").as_deref(), Some("300 nits (d'origine)"));
        assert_eq!((say("ger", "Nothing the port says"), say("enu", "Play")), (None, None));
        assert!(say("ara", "Automatic (2560 x 1440)").unwrap().contains("(\u{200e}2560 x 1440)"));
    }

    #[test]
    fn lines_end_where_they_may() {
        assert_eq!(pieces("The size  of it."), ["The ", "size  ", "of ", "it."]);
        assert_eq!(pieces(r"D:\Games/TLG"), ["D:\\", "Games/", "TLG"]);
        assert_eq!(pieces("画面の大きさ。"), ["画", "面", "の", "大", "き", "さ。"]);
        assert_eq!(pieces("DLSS（低）は4K"), ["DLSS", "（低）", "は", "4K"]);
        assert_eq!((pieces(""), pieces("x")), (vec![""], vec!["x"]));
        // Korean has blanks, but may break anywhere like the others.
        assert_eq!(pieces("화면 크기").concat(), "화면 크기");
    }

    #[test]
    fn a_pc_finds_its_language() {
        let of = |l: &str, c: &str| of_pc(l, c);
        assert_eq!((of("de", "AT"), of("es", "MX"), of("es", "ES"), of("pt", "BR"), of("pt", "PT")), (Some("ger"), Some("esl"), Some("ess"), Some("ptb"), Some("ptp")));
        assert_eq!((of("zh", "TW"), of("zh", "CN"), of("fr", "CA"), of("fr", "BE"), of("nb", "NO"), of("ar", "EG")), (Some("zht"), Some("zhc"), Some("frc"), Some("frf"), Some("nor"), Some("ara")));
        assert_eq!((of("en", "GB"), of("hu", "HU")), (None, None));
        // Every language of the game but English has words.
        for l in Language::ALL.iter().filter(|l| **l != Language::English) {
            assert!(l.variants().iter().all(|v| words(v.1).is_some()), "{l:?}");
        }
    }

    /// What every player knows by its English name (the owner, 2026-12-28; docs/native/WORDS.md).
    const STAYS: [&str; 18] = [
        "Frames In Between", "Upscaling", "Render Scale", "V-Sync", "Low Latency", "Ray-Traced", "Ray Tracing", "Anti-Aliasing", "HDR", "HUD", "Overlay", "Shader", "FPS", "DLSS", "FSR", "XeSS", "Native AA", "Ultra Performance",
    ];
    fn plain(t: &str) -> String {
        t.to_lowercase().replace('-', " ")
    }
    /// The owner's rules (docs/native/WORDS.md): every language has every text, short, as many `{}` on both sides, no colon and no semicolon in any form, a sentence is one everywhere, and what players know by its English name
    /// keeps that. (That each fits where it stands: the launcher's tests.)
    #[test]
    fn every_word_list_is_whole_and_fits() {
        let known = known();
        let mut bad = Vec::new();
        let ends = |t: &str| t.ends_with(['.', '?', '!', '。', '？', '！', '؟']);
        // (Letters of Chinese, Japanese and Korean are as wide as two.)
        let long = |t: &str| t.chars().map(|c| 1 + (c >= '\u{1100}') as usize).sum::<usize>();
        for (language, file) in FILES {
            let mut seen = std::collections::HashSet::new();
            for l in file.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
                let Some((from, to)) = l.split_once('\t') else { bad.push(format!("{language}: no tab: {l}")); continue };
                if !known.contains(from) { bad.push(format!("{language}: not a text of the port's: {from}")); }
                if !seen.insert(from) { bad.push(format!("{language}: twice: {from}")); }
                // (Finnish puts one between a name and its ending: SulphurS16:n.)
                let joins = |s: &str| s.char_indices().filter(|c| c.1 == ':').all(|(i, _)| s[..i].ends_with(char::is_alphanumeric) && s[i + 1..].starts_with(char::is_lowercase));
                if to.contains([';', '\u{ff1a}', '\u{ff1b}', '\u{2236}', '\u{61b}', '\u{fe55}', '\u{fe54}', '\u{a789}']) || !joins(to) { bad.push(format!("{language}: a colon or a semicolon: {to}")); }
                if from.matches("{}").count() != to.matches("{}").count() { bad.push(format!("{language}: other {{}}: {to}")); }
                if to.trim().is_empty() || to.trim() != to { bad.push(format!("{language}: blanks: '{to}'")); }
                // (A word cut short ends with a dot in some.)
                if ends(from) != ends(to) && long(to) > 8 && !from.ends_with("{}") { bad.push(format!("{language}: a sentence or none: {from} / {to}")); }
                if let Some(t) = STAYS.iter().find(|t| plain(from).contains(&plain(t)) && !plain(to).contains(&plain(t).replace("traced", "trac").replace("tracing", "trac"))) {
                    bad.push(format!("{language}: {t} stays English: {from} / {to}"));
                }
                let most = if ends(from) || from.contains("{}") { 100 } else { 40 };
                if long(to) > most { bad.push(format!("{language}: {} long, {most} may be: {to}", long(to))); }
            }
            bad.extend(known.iter().filter(|k| !seen.contains(**k)).map(|k| format!("{language}: missing: {k}")));
        }
        assert!(bad.is_empty(), "{} faults:\n{}", bad.len(), bad.iter().take(80).cloned().collect::<Vec<_>>().join("\n"));
    }

    /// Whatever the table, the lists of controls and the ends of the game say stands in the list the translations are made from.
    #[test]
    fn everything_said_here_is_in_the_list() {
        use crate::table::{self, DEFS, PAGES};
        let known = known();
        // (Numbers, names of makers and of buttons read alike in every language.)
        let same = |t: &str| !t.chars().any(|c| c.is_alphabetic() && c != 'x') || known.contains(t) || known.iter().any(|k| k.contains("{}") && fill(&k.split("{}").collect::<Vec<_>>(), "", t, "").is_some());
        let plain = ["V-Sync", "HDR", "Xbox", "PlayStation", "PS4", "NVIDIA DLSS", "AMD FSR", "Intel XeSS", "NVIDIA Reflex", "Reflex + Boost", "AMD Anti-Lag 2", "Sonic / Atmos", "R1", "R2", "R3", "L1", "L2", "L3", "2x", "3x", "4x", "8x", "16x"];
        let mut texts: Vec<String> = PAGES.iter().flat_map(|p| [p.1.to_string(), p.2.to_string()]).collect();
        let v = crate::Values::default();
        texts.extend([table::BINDINGS.0, table::BINDINGS.1, table::RESTART].map(str::to_string));
        for d in DEFS.iter().filter(|d| !matches!(d.key, "game_dir" | "update_dir") && d.page != table::Page::None && d.shown != table::Shown::File) {
            texts.extend([d.label.to_string(), d.help.to_string()]);
            if !matches!(d.key, "language" | "monitor" | "gpu" | "audio_device") {
                texts.extend(table::values(d.key, &table::tests::everything(), &v).into_iter().map(|e| e.1));
            }
        }
        texts.extend(crate::bindings::CONTROLS.iter().map(|c| c.label.to_string()));
        texts.extend((0..=0xBB20).filter_map(crate::exit::said).map(str::to_string));
        texts.sort();
        texts.dedup();
        let bad: Vec<&String> = texts.iter().filter(|t| !plain.contains(&t.as_str()) && !t.ends_with(" nits") && !t.ends_with(" Hz") && !same(t)).collect();
        assert!(bad.is_empty(), "{} aren't in words/en.txt:\n{bad:#?}", bad.len());
    }
}
