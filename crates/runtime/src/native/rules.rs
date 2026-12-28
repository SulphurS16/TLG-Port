//! In which form the game's shader programs are used, and which two of them are drawn with together, told by the names in their files: so that what no test run ever met is prepared as play will want it.
//!
//! The list the port brings (`known.txt`) holds what test runs met, and those go through the game's places by shortcuts: whatever only a rare moment shows was prepared as it lies in the file, which the
//! driver takes for another program than the one that is needed then. Two rules say the rest, both held against all that was met (2026-12-28, `the_rules_say_what_was_met`):
//! - **Forms.** Some typed buffers hold their numbers in another way than the program's words (the lights of a tile in 16 bits, how wet something is in 8), so a program that reads them is made in another
//!   form. Which ones do goes by the buffer's name alone. Of 3,477 programs 640 read one, and play had met 130 of them.
//! - **Pairs.** A material's two programs have the same name but for `vs` and `ps`, and so have a particle's: 518 of the 522 pairs met. What they are drawn into goes by the flags in a material's name.
//!   Only cards need these that can't join pipelines from parts (`Caps::parts`): elsewhere each program by itself is all that has to be compiled.
//!
//! - **Channels.** What is written into one channel of a picture is written into each of its four in turn, from picture to picture (met: 1, 2, 4 and 8 with two pairs, one of them alone with three more).
//!
//! (That rules do better than lists is another port's finding, `crates/gnm/src/rules.rs`; these are this game's own.)

use shaders::{Entry, EntryKind, ResourceKind, Stage};

/// Counts the rules: with another number everything is prepared anew.
pub const VERSION: u32 = 2;

/// The typed buffers whose format isn't plain words.
const CONVERTED: [&str; 14] =
    ["TileLights", "TileProbes", "WetBuf", "FacialBuf", "ColorSetFur", "FacialWeight", "FacialBlend", "Wetness", "sr_WetData", "OutputLightBuffer", "OutputProbeBuffer", "OutputHRProbeBuffer", "rwTileSphereIndex", "srvTileSphereIndex"];

/// The slots of a program whose formats have to convert when it is drawn with (`shaders::Options::texels`, `rw_texels`). `table`: what it reads and writes, as it is translated with nothing converted.
pub fn form(p: &shaders::Program, table: &[Entry]) -> (u128, u16) {
    let named = |slot: u8, kind: ResourceKind| p.resources.iter().find(|r| r.kind == kind && r.slot == slot as u32).map(|r| &r.name[..]);
    let has = |n: &str| p.resources.iter().any(|r| r.name == n);
    let converts = |n: &str| CONVERTED.contains(&n) || n == "DstBuf" && has("VertexBuf") && !has("SrcBuf");
    let (mut read, mut written) = (0, 0);
    for e in table {
        match e.kind {
            EntryKind::Buffer if named(e.slot, ResourceKind::Typed).is_some_and(converts) => read |= 1 << e.slot,
            EntryKind::RwBuffer if named(e.slot, ResourceKind::RwTyped).is_some_and(converts) => written |= 1 << e.slot,
            _ => {}
        }
    }
    (read, written)
}

/// Whose program a file holds: what its name has in common with that of the other half, the stage, and a material's flags.
fn half(file: &str) -> Option<(String, Stage, Option<u32>)> {
    let n = file.strip_suffix(".sb")?;
    let (folder, n) = (n.rsplit_once('/').map_or("", |x| x.0), n.rsplit('/').next()?);
    let stage = |s: &str| match s {
        "vs" => Some(Stage::Vertex),
        "ps" => Some(Stage::Pixel),
        _ => None,
    };
    if folder.ends_with("particle") {
        let (s, rest) = n.split_once('_')?;
        return Some((format!("particle/{rest}"), stage(s)?, None));
    }
    if !folder.ends_with("material") {
        return None;
    }
    // <template>_<vs|ps>_<sum>_m<mask>_<flags>_ex<flags>
    let mut w = n.rsplitn(6, '_');
    let (ex, flags, mask, sum, s, template) = (w.next()?, w.next()?, w.next()?, w.next()?, w.next()?, w.next()?);
    Some((format!("{template}_{sum}_{mask}_{flags}_{ex}"), stage(s)?, Some(u32::from_str_radix(flags, 16).ok()?)))
}

/// What the scene's targets are blended with: nothing, over it by its alpha, added to it by its alpha, and the last two without the target's own.
const WRITTEN: &str = "00f000000000000";
const NOTHING: &str = "000000000000000";
const OVER: &str = "10f050601020101";
const ADDED: &str = "10f050201020201";
const OVER_COLORS: &str = "107050601020101";
const ADDED_COLORS: &str = "107050201020201";

/// As `frame::Device::known` writes what a pipeline is for: no corners of its own, triangles, these blends (the last for all others), these formats and depth.
fn drawn(blends: &[&str], colors: &str, depth: u8) -> String {
    format!("- - 3 {}{}{NOTHING} {colors} {depth} 1 0", blends.join(","), if blends.is_empty() { "" } else { "," })
}
/// Into what a material's programs with these flags are drawn: every way that was met for the like.
fn material(flags: u32) -> Vec<String> {
    let blended = flags >> 29 & 1 != 0;
    match flags & 0xFFFF {
        // Depth alone: shadows, the scene's depth first, and beside its other targets.
        f if f & 0x4000 != 0 => vec![drawn(&[], "0.0.0.0.0.0.0.0", 40), drawn(&[], "0.0.0.0.0.0.0.0", 20), drawn(&[], "24.26.28.28.34.0.0.0", 20)],
        f if f & 0x8000 != 0 => [OVER, ADDED, ADDED_COLORS].map(|b| drawn(&[b], "26.0.0.0.0.0.0.0", 20)).into(),
        f if f & 0x80 != 0 && blended => vec![drawn(&[&[OVER][..], &[WRITTEN; 5]].concat(), "26.24.26.28.28.34.0.0", 20), drawn(&[OVER_COLORS; 6], "26.24.26.28.28.34.0.0", 20)],
        f if f & 0x80 != 0 => vec![drawn(&[WRITTEN; 6], "26.24.26.28.28.34.0.0", 20)],
        f if f & 0x21 != 0 => vec![drawn(&[WRITTEN; 6], "24.26.28.28.34.26.0.0", 20)],
        f if f & 0x10 != 0 => vec![drawn(&[WRITTEN; 4], "26.24.26.28.0.0.0.0", 20), drawn(&[WRITTEN], "26.0.0.0.0.0.0.0", 20)],
        _ if flags >> 28 & 1 != 0 => vec![drawn(&[WRITTEN; 5], "24.26.28.28.34.0.0.0", 20)],
        _ => vec![drawn(&[WRITTEN], "26.0.0.0.0.0.0.0", 20)],
    }
}
/// The same for a particle's: into the scene, and into a smaller picture of particles alone; over it, or added.
fn particle() -> Vec<String> {
    let of = |blends: [&str; 3], color: &str| blends.map(|b| drawn(&[b], color, 20));
    [of([OVER, "10f050201020101", "10f050203020101"], "26.0.0.0.0.0.0.0"), of(["10f050601010601", "10f050201010201", "10f050203010201"], "10.0.0.0.0.0.0.0")].concat()
}

/// What else a pair is drawn into that was met with this (`frame::Device::known`: the fourth word has the blends): where one of a target's channels is written, each of the others.
pub fn channels(rest: &str) -> Vec<String> {
    const ONE: [&str; 4] = ["001000000000000", "002000000000000", "004000000000000", "008000000000000"];
    let w: Vec<&str> = rest.split(' ').collect();
    let Some(blends) = w.get(3) else { return Vec::new() };
    let mut l = Vec::new();
    for (i, b) in blends.split(',').enumerate().filter(|(_, b)| ONE.contains(b)) {
        for o in ONE.iter().filter(|o| *o != &b) {
            let blends: Vec<&str> = blends.split(',').enumerate().map(|(k, x)| if k == i { *o } else { x }).collect();
            let mut w = w.clone();
            let blends = blends.join(",");
            w[3] = &blends;
            l.push(w.join(" "));
        }
    }
    l
}

/// All pairs the names of these files say, each once: the numbers of the two programs, and what they are drawn into. `files`: names, and the numbers of the programs in them.
pub fn pairs(files: &[(String, usize)]) -> Vec<(usize, usize, String)> {
    use std::collections::{BTreeMap, HashSet};
    let mut halves: BTreeMap<String, ([Vec<usize>; 2], Option<u32>)> = BTreeMap::new();
    for (n, i) in files {
        if let Some((name, stage, flags)) = half(&n.to_ascii_lowercase()) {
            let e = halves.entry(name).or_insert((Default::default(), flags));
            e.0[(stage == Stage::Pixel) as usize].push(*i);
        }
    }
    let mut seen = HashSet::new();
    let mut l = Vec::new();
    for ([v, p], flags) in halves.values() {
        for (v, p) in v.iter().flat_map(|v| p.iter().map(move |p| (*v, *p))) {
            for into in flags.map_or_else(particle, material) {
                if seen.insert((v, p, into.clone())) {
                    l.push((v, p, into));
                }
            }
        }
    }
    l
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn two_programs_belong_together_by_their_names() {
        let (v, p) = ("ps4_shader_cache/material/gbuffertemplate_yup;yup_sh_vs_2af9f48e_m8003bcab_90000080_ex00000040.sb", "ps4_shader_cache/material/gbuffertemplate_yup;yup_sh_ps_2af9f48e_m8003bcab_90000080_ex00000040.sb");
        let (a, b) = (half(v).unwrap(), half(p).unwrap());
        assert_eq!((&a.0, a.1, b.1, a.2), (&b.0, Stage::Vertex, Stage::Pixel, Some(0x9000_0080)));
        assert_eq!(half("ps4_shader_cache/particle/ps_customparticles_01fa010a.sb").unwrap().0, half("ps4_shader_cache/particle/vs_customparticles_01fa010a.sb").unwrap().0);
        assert!(half("ps4_shader_cache/ssao_ps_ssao_ps_5_0_00000000.sb").is_none());
        let l = pairs(&[(v.into(), 3), (p.into(), 7), ("ps4_shader_cache/material/other_ps_2af9f48e_m8003bcab_90000080_ex00000040.sb".into(), 9)]);
        assert_eq!(l, [(3, 7, "- - 3 00f000000000000,00f000000000000,00f000000000000,00f000000000000,00f000000000000,00f000000000000,000000000000000 26.24.26.28.28.34.0.0 20 1 0".to_string())]);
    }

    #[test]
    fn one_channel_stands_for_all_four() {
        let l = channels("0.0.2.0 0.16.0 3 001000000000000,000000000000000 28.0.0.0.0.0.0.0 20 1 0");
        assert_eq!(l, ["002", "004", "008"].map(|c| format!("0.0.2.0 0.16.0 3 {c}000000000000,000000000000000 28.0.0.0.0.0.0.0 20 1 0")));
        assert_eq!(channels("- - 3 00f000000000000,004000000000000,000000000000000 26.28.0.0.0.0.0.0 20 1 0").len(), 3);
        assert!(channels("- - 3 00f000000000000,000000000000000 26.0.0.0.0.0.0.0 20 1 0").is_empty() && channels("a b").is_empty());
    }

    /// Held against the list, with the game's own files (`cargo test -- --ignored rules`): `local/native/shaders/shaders.pack` has every different program (u32 length of the name, u32 of the data, both), `index.txt` all names.
    #[test]
    #[ignore = "needs the game's files"]
    fn the_rules_say_what_was_met() {
        let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/../../local/native/shaders/");
        let d = std::fs::read(format!("{folder}shaders.pack")).unwrap();
        let word = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap()) as usize;
        let (mut o, mut programs) = (0, HashMap::new());
        while o < d.len() {
            let (n, m) = (word(o), word(o + 4));
            let file = &d[o + 8 + n..o + 8 + n + m];
            let file = &file[..shaders::Program::size(file).unwrap_or(m).min(m)];
            programs.insert(super::super::things::name_of(file), shaders::Program::parse(file).unwrap());
            o += 8 + n + m;
        }
        let mut forms: HashMap<u64, Vec<(u128, u16)>> = HashMap::new();
        for l in super::super::prepare::KNOWN.lines().filter(|l| l.starts_with("f ")) {
            let w: Vec<u128> = l.split(' ').skip(1).map(|x| u128::from_str_radix(x, 16).unwrap()).collect();
            forms.entry(w[0] as u64).or_default().push((w[1], w[2] as u16));
        }
        let (mut held, mut wrong) = (0, Vec::new());
        for (n, met) in &forms {
            let Some(p) = programs.get(n) else { continue };
            let Ok(s) = shaders::translate(p, &shaders::Options::default()) else { continue };
            let f = form(p, &s.table);
            for m in met.iter().filter(|m| **m != (0, 0)) {
                held += 1;
                if *m != f {
                    wrong.push(format!("{n:016x}: met {m:x?}, by the rules {f:x?}"));
                }
            }
        }
        let special = programs.values().filter(|p| shaders::translate(p, &shaders::Options::default()).is_ok_and(|s| form(p, &s.table) != (0, 0))).count();
        println!("{held} forms with something converted met, {} not by the rules; {special} of {} programs have one", wrong.len(), programs.len());
        assert!(held > 100 && wrong.is_empty(), "{wrong:#?}");
    }
}
