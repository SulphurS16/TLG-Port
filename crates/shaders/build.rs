//! Names the translator by what it is made of (`TRANSLATOR`): what earlier runs kept of its work holds as long as that is the same, and nobody has to
//! remember to count a version up. (From another port.)

use std::path::{Path, PathBuf};

fn files(d: &Path, l: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            files(&p, l);
        } else if p.extension().is_some_and(|x| x == "rs") {
            l.push(p);
        }
    }
}
fn main() {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut add = |b: &[u8]| b.iter().filter(|b| **b != b'\r').for_each(|b| h = (h ^ *b as u64).wrapping_mul(0x100_0000_01b3));
    for d in ["src", "../gcn/src"] {
        println!("cargo:rerun-if-changed={d}");
        let mut l = Vec::new();
        files(Path::new(d), &mut l);
        l.sort();
        for f in l {
            add(f.file_name().unwrap().to_string_lossy().as_bytes());
            add(&std::fs::read(&f).unwrap());
        }
    }
    // (The library that writes the words down.)
    println!("cargo:rerun-if-changed=../../Cargo.lock");
    let lock = std::fs::read_to_string("../../Cargo.lock").unwrap_or_default();
    for p in ["rspirv", "spirv"] {
        add(lock.split("[[package]]").find(|x| x.contains(&format!("name = \"{p}\"\n"))).unwrap_or("").as_bytes());
    }
    println!("cargo:rustc-env=TRANSLATOR={h:016x}");
}
