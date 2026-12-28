//! NVIDIA's library for DLSS. It is NVIDIA's software under NVIDIA's licence and no part of the download: the player has the launcher fetch it from NVIDIA's own repository (as in the owner's other
//! launchers), or puts a copy of their own there. What comes has to be exactly that file.
//!
//! It lies among the player's things (`Paths::upscalers`), where every later version of the port finds it. (Beside the programs until 2026-12-28: a new version unzipped somewhere else had to fetch it again.
//! After another port.)

use std::path::Path;
use tlg_config::Here;
use tlg_config::paths::Paths;

pub const FILE: &str = "nvngx_dlss.dll";
/// NVIDIA's repository at the release the port was made with: the file, its size and SHA-256, the licence.
const FROM: &str = "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlss.dll";
const SIZE: u64 = 58_956_912;
const SUM: &str = "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e";
pub const LICENCE: &str = "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt";

/// Fetches it into `folder`. `far`: how far it is, 0 to 1.
pub fn fetch(folder: &Path, far: impl Fn(f32)) -> Result<(), String> {
    let cant = |e: std::io::Error| format!("The file can't be saved. {e}");
    let from = crate::update::here_only("TLG_DLSS_URL").unwrap_or_else(|| FROM.to_string());
    std::fs::create_dir_all(folder).map_err(cant)?;
    let (part, to) = (folder.join(format!("{FILE}.part")), folder.join(FILE));
    crate::update::download(&from, &part, SIZE, &far)?;
    let sum = std::fs::read(&part).map(|b| files::sha256(&b)).map_err(cant)?;
    if sum != SUM {
        let _ = std::fs::remove_file(&part);
        return Err("The download is damaged. Nothing was changed.".into());
    }
    std::fs::rename(&part, &to).map_err(cant)
}

/// Whether the game finds it: among the player's things, or beside the programs. (What this PC was found to offer may be an earlier version's word, which had it in its own folder.)
pub fn is_there(p: &Paths) -> bool {
    [p.upscalers(), p.exe_dir.join("upscalers"), p.exe_dir.clone()].iter().any(|d| d.join(FILE).is_file())
}

/// It is there now: noted among what this PC offers, for the launcher the next time.
pub fn noted(p: &Paths) {
    if let Ok(Some(t)) = files::read(&p.this_pc()) {
        let _ = files::replace(&p.this_pc(), Here { dlss: true, dlss_file: false, ..Here::read(&t) }.text().as_bytes());
    }
}

/// One that lies beside the programs, where an earlier version put it or the player did, is kept for the next versions too.
pub fn keep(p: &Paths) {
    let (from, to) = (p.exe_dir.join("upscalers").join(FILE), p.upscalers().join(FILE));
    if from.is_file() && !to.exists() {
        let _ = std::fs::create_dir_all(p.upscalers()).and_then(|()| std::fs::copy(&from, to.with_extension("part"))).and_then(|_| std::fs::rename(to.with_extension("part"), &to));
    }
}
