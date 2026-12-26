include!("../../res/resources.rs");

fn main() {
    // Windows' media libraries, which its N editions lack, are loaded when a movie needs them (`avplayer/mf.rs`), not at the start.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        for dll in ["mfplat.dll", "mfreadwrite.dll"] {
            println!("cargo:rustc-link-arg-bins=/DELAYLOAD:{dll}");
        }
        println!("cargo:rustc-link-lib=delayimp");
    }
    // Keep bottom-up allocations (heaps, stacks) in the low 4 GiB so the PS4 guest
    // address range (16 GiB .. 1 TiB) can be reserved at startup. Image ASLR stays on.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/HIGHENTROPYVA:NO");
    } else {
        println!("cargo:rustc-link-arg-bins=-Wl,--disable-high-entropy-va");
    }
    // LibAtrac9 (vendored, MIT): ATRAC9 decoding for NGS2 sampler voices.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party/libatrac9/src");
    let mut build = cc::Build::new();
    for e in std::fs::read_dir(&dir).expect("third_party/libatrac9/src") {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "c") {
            println!("cargo:rerun-if-changed={}", p.display());
            build.file(&p);
        }
    }
    build.include(&dir).opt_level(2).warnings(false).compile("atrac9");
    embed_resources("The Last Guardian (unofficial PC port)");
    // Symbol names for log lines (data/ps4-names.txt) where the checkout has
    // them - not in release builds (TLG_RELEASE_BUILD): the public tree has no
    // such file, and a PGO profile trained in this checkout must fit the
    // release build's code (the cfg changes how the crate is split up and
    // inlined, and with it the profiled functions' shapes).
    println!("cargo:rustc-check-cfg=cfg(nid_names)");
    println!("cargo:rerun-if-env-changed=TLG_RELEASE_BUILD");
    let names = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/ps4-names.txt");
    println!("cargo:rerun-if-changed={}", names.display());
    if names.is_file() && std::env::var_os("TLG_RELEASE_BUILD").is_none() {
        println!("cargo:rustc-cfg=nid_names");
    }
}
