//! NVIDIA's file for DLSS, fetched while the game runs, once the player has chosen DLSS on the port's page and said yes (`pc_settings`). The game itself reaches no network: the launcher's program does it
//! (`tlg-launcher --fetch-dlss`), says how far it is, and puts the file among the player's things, where every later version finds it.
//!
//! (After another port, `crates/iss/src/fetch.rs`.)

use parking_lot::Mutex;
use std::io::BufRead;
use std::process::{Command, Stdio};

/// What the page says meanwhile, in English; and that there is something new to show on it (once).
static SAYS: Mutex<(String, bool)> = Mutex::new((String::new(), false));
static GOES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn say(t: String, done: bool) {
    *SAYS.lock() = (t, done);
}
/// How far it is, or what came of it (that once), and whether the page's settings are others now.
pub fn says() -> Option<(String, bool)> {
    let mut s = SAYS.lock();
    if s.0.is_empty() {
        return None;
    }
    let out = s.clone();
    if !GOES.load(std::sync::atomic::Ordering::Relaxed) {
        s.0.clear();
    }
    Some(out)
}

/// Fetches it, unless that is under way. Once it is there DLSS is on.
pub fn begin() {
    use std::sync::atomic::Ordering::Relaxed;
    if GOES.swap(true, Relaxed) {
        return;
    }
    say("Downloading DLSS, 0 %".into(), false);
    let _ = std::thread::Builder::new().name("fetches DLSS".into()).spawn(|| {
        let end = fetch();
        crate::info!("DLSS: {}", end.as_ref().err().map_or("NVIDIA's file is there", String::as_str));
        match end {
            Ok(()) => {
                crate::pc_here::has_dlss();
                let r = crate::pc_settings::set("upscaler", "dlss");
                crate::info!("DLSS: chosen, {r}");
                say(if r == "start" { tlg_config::table::RESTART.into() } else { "DLSS is ready.".into() }, true);
            }
            Err(e) => say(e, true),
        }
        GOES.store(false, Relaxed);
    });
}
fn fetch() -> Result<(), String> {
    let dir = crate::config::paths().exe_dir.clone();
    let mut c = Command::new(tlg_config::paths::program(&dir, tlg_config::paths::LAUNCHER));
    c.current_dir(&dir).arg("--fetch-dlss").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
    {
        use std::os::windows::process::CommandExt;
        // (No window of a console.)
        c.creation_flags(0x0800_0000);
    }
    let mut c = c.spawn().map_err(|e| format!("The download stopped. {e}"))?;
    let mut said = String::new();
    for l in c.stdout.take().into_iter().flat_map(|o| std::io::BufReader::new(o).lines()).map_while(Result::ok) {
        match l.trim().parse::<u32>() {
            Ok(n) => say(format!("Downloading DLSS, {} %", n.min(100)), false),
            Err(_) => said = l.trim().to_string(),
        }
    }
    let _ = c.wait();
    match said.as_str() {
        "ready" => Ok(()),
        "" => Err("The download stopped.".into()),
        _ => Err(said),
    }
}
