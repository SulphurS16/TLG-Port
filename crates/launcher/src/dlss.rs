//! NVIDIA's library for DLSS. It is NVIDIA's software under NVIDIA's licence and no part of the download: the player has the launcher fetch it from NVIDIA's own repository (as in the owner's other
//! launchers), or puts a copy of their own there, in the folder `upscalers` beside the programs. What comes has to be exactly that file.

use std::path::{Path, PathBuf};

pub const FILE: &str = "nvngx_dlss.dll";
/// NVIDIA's repository at the release the port was made with: the file, its size and SHA-256, the licence.
const FROM: &str = "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlss.dll";
const SIZE: u64 = 58_956_912;
const SUM: &str = "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e";
pub const LICENCE: &str = "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt";

/// Fetches it into `folder`. `far`: how far it is, 0 to 1.
pub fn fetch(folder: &Path, far: impl Fn(f32)) -> Result<(), String> {
    let from = crate::update::here_only("TLG_DLSS_URL").unwrap_or_else(|| FROM.to_string());
    std::fs::create_dir_all(folder).map_err(|e| format!("The folder can't be written to. {e}"))?;
    let (part, to): (PathBuf, PathBuf) = (folder.join(format!("{FILE}.part")), folder.join(FILE));
    crate::update::download(&from, &part, SIZE, &far)?;
    let sum = std::fs::read(&part).map(|b| files::sha256(&b)).map_err(|e| e.to_string())?;
    if sum != SUM {
        let _ = std::fs::remove_file(&part);
        return Err("The download isn't right. Nothing was changed.".into());
    }
    std::fs::rename(&part, &to).map_err(|e| format!("The folder can't be written to. {e}"))
}
