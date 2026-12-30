//! NVIDIA's library for DLSS. It is NVIDIA's software under NVIDIA's licence and no part of the download: the player has the launcher fetch it from NVIDIA's own repository (as in the owner's other
//! launchers), or puts a copy of their own there. What comes has to be exactly that file.
//!
//! It lies among the player's things (`Paths::upscalers`), where every later version of the port finds it. (Beside the programs until 2026-12-28: a new version unzipped somewhere else had to fetch it again.
//! After another port.)

use std::path::Path;
use tlg_config::Here;
use tlg_config::paths::Paths;

pub const FILE: &str = "nvngx_dlss.dll";
/// NVIDIA's repository on GitHub at the release the port was made with gives the file in two ways: by GitHub's servers for files, and by its interface for programs, which has to be asked for the file itself. Some lines reach
/// only one of them (a player's download failed, with another port), and what comes is checked wherever it comes from.
const WAYS: [(&str, &str); 2] = [
    ("https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlss.dll", "application/octet-stream"),
    ("https://api.github.com/repos/NVIDIA/DLSS/contents/lib/Windows_x86_64/rel/nvngx_dlss.dll?ref=v310.9.16", "application/vnd.github.raw+json"),
];
/// So often it is tried at the most, by each way in turn, each time from where the last one stopped.
const TRIES: usize = 4;
/// Its size and SHA-256; the licence.
const SIZE: u64 = 58_956_912;
const SUM: &str = "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e";
pub const LICENCE: &str = "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt";

/// Fetches it into `folder`. `far`: how far it is, 0 to 1.
pub fn fetch(folder: &Path, far: impl Fn(f32)) -> Result<(), String> {
    // (A test has it from places on this PC: one for both ways, or one for each.)
    let [first, second] = ["TLG_DLSS_URL", "TLG_DLSS_URL2"].map(crate::update::here_only);
    let own = [first.clone(), second.or(first)];
    let ways: Vec<(&str, &str)> = WAYS.iter().zip(&own).map(|((from, accept), own)| (own.as_deref().unwrap_or(from), *accept)).collect();
    fetch_by(&ways, folder, SIZE, SUM, far)
}
fn fetch_by(ways: &[(&str, &str)], folder: &Path, size: u64, sum: &str, far: impl Fn(f32)) -> Result<(), String> {
    let cant = |e: std::io::Error| format!("The file can't be saved. {e}");
    std::fs::create_dir_all(folder).map_err(cant)?;
    let (part, to) = (folder.join(format!("{FILE}.part")), folder.join(FILE));
    let mut why = String::new();
    for (k, (from, accept)) in ways.iter().cycle().take(TRIES).enumerate() {
        if k > 0 {
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
        if let Err(e) = crate::update::download(from, accept, &part, size, &far) {
            why = e;
            continue;
        }
        if std::fs::read(&part).map(|b| files::sha256(&b)).map_err(cant)? == sum {
            return std::fs::rename(&part, &to).map_err(cant);
        }
        // (As large, and not NVIDIA's file: none of it is gone on with.)
        let _ = std::fs::remove_file(&part);
        why = "The download is damaged. Nothing was changed.".into();
    }
    Err(why)
}

/// Whether the game finds it: among the player's things, or beside the programs. (What this PC was found to offer may be an earlier version's word, which had it in its own folder.)
pub fn is_there(p: &Paths) -> bool {
    [p.upscalers(), p.exe_dir.join("upscalers"), p.exe_dir.clone()].iter().any(|d| d.join(FILE).is_file())
}

/// It is there now: noted among what this PC offers, for the launcher the next time.
pub fn noted(p: &Paths) {
    if let Ok(Some(t)) = files::read(&p.this_pc()) {
        let _ = files::replace(&p.this_pc(), Here { dlss: true, dlss_file: false, dlss_failed: false, ..Here::read(&t) }.text().as_bytes());
    }
}

/// One that lies beside the programs, where an earlier version put it or the player did, is kept for the next versions too.
pub fn keep(p: &Paths) {
    let (from, to) = (p.exe_dir.join("upscalers").join(FILE), p.upscalers().join(FILE));
    if from.is_file() && !to.exists() {
        let _ = std::fs::create_dir_all(p.upscalers()).and_then(|()| std::fs::copy(&from, to.with_extension("part"))).and_then(|_| std::fs::rename(to.with_extension("part"), &to));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::sync::{Arc, Mutex};

    /// A server on this PC, which writes down what it is asked: `/ends` sends the first half and hangs up, `/page` sends another page in the file's place, `/other` a file of the same size, `/whole` what is asked for.
    fn server(file: Vec<u8>) -> (String, Arc<Mutex<Vec<String>>>) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let (at, asked) = (format!("http://{}", l.local_addr().unwrap()), Arc::new(Mutex::new(Vec::new())));
        let told = asked.clone();
        std::thread::spawn(move || {
            for c in l.incoming().map_while(Result::ok) {
                let mut r = BufReader::new(c);
                let head: Vec<String> = r.by_ref().lines().map_while(Result::ok).take_while(|l| !l.is_empty()).collect();
                let of = |k: &str| head.iter().find_map(|l| l.split_once(": ").filter(|x| x.0.eq_ignore_ascii_case(k)).map(|x| x.1.to_string())).unwrap_or_default();
                let way = head[0].split(' ').nth(1).unwrap_or("").to_string();
                let from: usize = of("Range").trim_start_matches("bytes=").trim_end_matches('-').parse().unwrap_or(0);
                told.lock().unwrap().push(format!("{way} {from} {}", of("Accept")));
                let mut c = r.into_inner();
                let (body, all) = match way.as_str() {
                    "/ends" => (file[from..file.len() / 2].to_vec(), file.len() - from),
                    "/page" => (b"<html>".to_vec(), 6),
                    "/other" => (vec![7; file.len()], file.len()),
                    _ => (file[from..].to_vec(), file.len() - from),
                };
                let status = if from > 0 { format!("206 Partial Content\r\nContent-Range: bytes {from}-{}/{}", file.len() - 1, file.len()) } else { "200 OK".into() };
                let _ = c.write_all(format!("HTTP/1.1 {status}\r\nContent-Length: {all}\r\nConnection: close\r\n\r\n").as_bytes()).and_then(|()| c.write_all(&body));
            }
        });
        (at, asked)
    }

    #[test]
    fn the_second_way_goes_on_where_the_first_one_stopped() {
        let file: Vec<u8> = (0..200_000u32).flat_map(|i| (i.wrapping_mul(2_654_435_761) >> 7).to_le_bytes()).collect();
        let (n, sum) = (file.len(), files::sha256(&file));
        let (at, asked) = server(file.clone());
        let d = std::env::temp_dir().join(format!("launcher-dlss-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let get = |ways: [&str; 2]| {
            asked.lock().unwrap().clear();
            let ways = ways.map(|w| format!("{at}{w}"));
            let r = fetch_by(&[(&ways[0], "one"), (&ways[1], "two")], &d, n as u64, &sum, |_| {});
            let there = std::fs::read(d.join(FILE)).ok();
            let _ = std::fs::remove_dir_all(&d);
            (r, there == Some(file.clone()), asked.lock().unwrap().clone())
        };
        assert_eq!(get(["/ends", "/whole"]), (Ok(()), true, vec!["/ends 0 one".into(), format!("/whole {} two", n / 2)]));
        // What came in its place is thrown away, whatever its size.
        assert_eq!(get(["/page", "/whole"]), (Ok(()), true, vec!["/page 0 one".into(), "/whole 0 two".into()]));
        assert_eq!(get(["/other", "/whole"]), (Ok(()), true, vec!["/other 0 one".into(), "/whole 0 two".into()]));
        // Neither way: said at the end, and nothing lies there as if it were the file.
        let (r, there, asked) = get(["/other", "/page"]);
        assert!(r.is_err_and(|e| e.starts_with("The download")) && !there && asked.len() == TRIES);
    }
}
