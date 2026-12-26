// (From another port, `res/resources.rs`.)
// What Windows shows of a program and how it treats it (icon, version, manifest: `app.ico`, `app.manifest`), put into it while it is built. Included by the build
// scripts of the programs that players start. Compiled by Visual Studio's rc.exe, or llvm-mingw's windres where that is the toolchain; without either the program still builds.
fn embed_resources(what: &str) {
    use std::path::{Path, PathBuf};
    println!("cargo:rerun-if-env-changed=RC");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let res = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../res").canonicalize().expect("res");
    for f in ["resources.rs", "app.manifest", "app.ico"] {
        println!("cargo:rerun-if-changed={}", res.join(f).display());
    }
    let path = |f: &str| res.join(f).display().to_string().trim_start_matches(r"\\?\").replace('\\', "\\\\");
    let v = std::env::var("CARGO_PKG_VERSION").unwrap();
    let n = v.split(['.', '-']).filter_map(|p| p.parse::<u16>().ok()).chain([0, 0, 0, 0]).take(4).map(|n| n.to_string()).collect::<Vec<_>>().join(",");
    let name = std::env::var("CARGO_PKG_NAME").unwrap();
    let text = format!(
        "1 ICON \"{}\"\n1 24 \"{}\"\n1 VERSIONINFO\nFILEVERSION {n}\nPRODUCTVERSION {n}\nFILEOS 0x40004\nFILETYPE 1\nBEGIN\nBLOCK \"StringFileInfo\"\nBEGIN\nBLOCK \"040904B0\"\nBEGIN\n\
         VALUE \"FileDescription\", \"{what}\"\nVALUE \"ProductName\", \"{what}\"\nVALUE \"FileVersion\", \"{v}\"\nVALUE \"ProductVersion\", \"{v}\"\nVALUE \"InternalName\", \"{name}\"\n\
         VALUE \"OriginalFilename\", \"{name}.exe\"\nEND\nEND\nBLOCK \"VarFileInfo\"\nBEGIN\nVALUE \"Translation\", 0x409, 0x4B0\nEND\nEND\n",
        path("app.ico"),
        path("app.manifest")
    );
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let rc = out.join("app.rc");
    std::fs::write(&rc, text).unwrap();
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    // (The newest of the Windows kits, unless one is given or on the path.)
    let tool = std::env::var("RC").map(PathBuf::from).ok().or_else(|| {
        if !msvc {
            return Some("x86_64-w64-mingw32-windres".into());
        }
        let kits = PathBuf::from(std::env::var_os("ProgramFiles(x86)")?).join("Windows Kits/10/bin");
        std::fs::read_dir(kits).ok()?.flatten().map(|e| e.path().join("x64/rc.exe")).filter(|p| p.is_file()).max()
    });
    let made = out.join(if msvc { "app.res" } else { "app_res.o" });
    let r = tool.ok_or("no resource compiler".to_string()).and_then(|t| {
        let mut c = std::process::Command::new(&t);
        if msvc { c.arg("/nologo").arg("/fo").arg(&made).arg(&rc) } else { c.arg("-i").arg(&rc).arg("-o").arg(&made) };
        c.output().map_err(|e| format!("{}: {e}", t.display())).and_then(|o| if o.status.success() { Ok(()) } else { Err(String::from_utf8_lossy(&o.stdout).into_owned()) })
    });
    match r {
        Ok(()) => println!("cargo:rustc-link-arg-bins={}", made.display()),
        Err(e) => println!("cargo:warning={name}: no icon and version put in ({})", e.trim().replace('\n', " ")),
    }
}
