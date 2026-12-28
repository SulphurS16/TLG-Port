//! tlg: runs the PS4 The Last Guardian executable natively on Windows x86-64
//! with high-level emulation of the PS4 system libraries.
//!
//! A windowed (GUI subsystem) program: no console window. Development runs
//! redirect stdout/stderr (tools/run.ps1, drive.ps1); the command-line tools
//! (--decode-at9, --probe-media) attach to the starting console.

#![windows_subsystem = "windows"]

#[macro_use]
mod log;
mod audio;
mod bytime;
mod config;
mod controllers;
mod debug_mem;
mod sampler;
mod tune;
mod ehframe;
mod envmon;
mod exception;
mod guides;
mod hle;
mod input;
mod layers;
mod loader;
mod mem;
mod pacing;
mod pads;
mod perf;
mod menu_patches;
mod menu_pointer;
mod native;
mod patch;
mod pc_files;
mod fetch;
mod pc_here;
mod achievements;
mod pc_auto;
mod card_speed;
mod pc_menu;
mod pc_prompts;
mod pc_settings;
mod playing;
mod png;
mod script_fixes;
mod shares;
mod sizes;
mod spans;
mod sse4a;
mod steps;
mod thread;
mod title_patches;
mod track;
mod tls;
mod window;
mod xinput;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tlg_config::exit;

pub struct Config {
    /// Where this build keeps settings, saves, caches and logs.
    pub paths: config::Paths,
    /// Game folders from the command line (else settings.txt, else the defaults).
    pub game: Option<PathBuf>,
    pub update: Option<PathBuf>,
    pub no_update: bool,
    pub seconds: Option<u64>,
    /// Development control channel (see `poll_control`).
    pub control: Option<PathBuf>,
    pub trace: bool,
    pub lenient: bool,
    pub debug: bool,
    pub headless: bool,
    /// `--safe`: one start with the picture's settings as at first and without overlays (`config::init`).
    pub safe_mode: bool,
    /// `--from-launcher`: whoever started it tells the player why it ended.
    pub launcher: bool,
    /// Player-facing message boxes (off with `--from-launcher`, `--no-dialogs`
    /// and in scripted or development runs).
    pub dialogs: bool,
    /// `--this-pc`: writes down what this PC offers for the settings, then ends (`pc_here`).
    pub this_pc: bool,
    /// `--prepare`: has the graphics driver make all of the game's programs, then ends (`native::prepare`).
    pub prepare: bool,
    /// `--prepared`: says `ready` if they are all there, and makes none.
    pub prepared: bool,
    /// `--reboot`: the title's own restart (`restart_game`): the title gets
    /// "-reboot" as its argument, as from a PS4's LoadExec.
    pub reboot: bool,
    /// `--wait-for <pid>`: the process that started this one for the title's
    /// restart, waited for before this one starts.
    pub wait_for: Option<u32>,
}

/// Exit status of a run that started the game again for the title's own
/// restart (`restart_game`): the launcher then follows the new process,
/// named in `last-run.txt`.
pub const RESTARTED: i32 = exit::AGAIN as i32;

/// This run's `--reboot` (`restart_game`, the title's argv).
static REBOOT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub static RUN_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// This run's directory (logs, screenshots, profiles).
pub fn run_dir() -> Option<&'static Path> {
    RUN_DIR.get().map(|p| p.as_path())
}

/// The user settings directory: `input.txt`, `settings.txt`, saves.
pub fn data_dir() -> Option<&'static Path> {
    config::try_paths().map(|p| p.user.as_path())
}

fn utc_stamp() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs() as i64;
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    // Civil-from-days (Howard Hinnant).
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{:04}{:02}{:02}-{:02}{:02}{:02}", y, m, d, rem / 3600, (rem / 60) % 60, rem % 60)
}

fn parse_args() -> Config {
    let mut paths = config::Paths::current();
    let mut game: Option<PathBuf> = None;
    let mut update: Option<PathBuf> = None;
    let mut no_update = false;
    let mut seconds = None;
    let mut trace = false;
    let mut lenient = false;
    let mut debug = false;
    let mut headless = false;
    let mut control = None;
    let mut safe_mode = false;
    let mut launcher = false;
    let mut no_dialogs = false;
    let mut this_pc = false;
    let (mut prepare, mut prepared) = (false, false);
    let mut reboot = false;
    let mut wait_for = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--version" => {
                println!("tlg {}", tlg_config::VERSION);
                std::process::exit(0);
            }
            // A folder of the game's (the settings' own if none is said), what is wrong with it a line each.
            "--check-game" => {
                let found = match args.next() {
                    Some(d) => tlg_config::game::meant(Path::new(&d)).or(Some((d.into(), None))),
                    None => tlg_config::Values::read(&paths).ok().and_then(|(v, _)| tlg_config::game::find(&paths, &v)),
                };
                let wrong = found.map_or(vec!["Choose the folder that holds the game and its update.".to_string()], |(g, u)| tlg_config::game::problems(&g, u.as_deref()));
                wrong.iter().for_each(|w| println!("{w}"));
                std::process::exit(if wrong.is_empty() { exit::FINE } else { exit::FILES } as i32);
            }
            "--this-pc" => this_pc = true,
            "--prepare" => prepare = true,
            "--prepared" => prepared = true,
            "--probe-media" => {
                hle::libs::avplayer::probe(Path::new(&args.next().expect("--probe-media needs a file")));
                std::process::exit(0);
            }
            "--decode-at9" => {
                let i = args.next().expect("--decode-at9 <in.at9> <out.wav>");
                let o = args.next().expect("--decode-at9 <in.at9> <out.wav>");
                match hle::libs::atrac9::decode_file(Path::new(&i), Path::new(&o)) {
                    Ok(()) => std::process::exit(0),
                    Err(e) => {
                        eprintln!("{e}");
                        std::process::exit(1)
                    }
                }
            }
            "--seconds" => seconds = args.next().and_then(|s| s.parse().ok()),
            "--trace" => trace = true,
            "--lenient" => lenient = true,
            "--debug" => debug = true,
            "--headless" => headless = true,
            // Test runs: a window behind all others, without the focus and without any device.
            "--behind" => window::BEHIND.store(true, std::sync::atomic::Ordering::Relaxed),
            // A development checkout's root (its `local\` holds everything).
            "--root" => {
                let local = PathBuf::from(args.next().expect("--root needs a path")).join("local");
                paths = config::Paths { layout: config::Layout::Dev, exe_dir: paths.exe_dir.clone(), user: local.clone(), cache: local.clone(), game_root: local.join("game") };
            }
            "--game" => game = Some(PathBuf::from(args.next().expect("--game needs a path"))),
            "--update" => update = Some(PathBuf::from(args.next().expect("--update needs a path"))),
            // The base application alone (01.00), ignoring a prepared update overlay.
            "--no-update" => no_update = true,
            "--control" => control = Some(PathBuf::from(args.next().expect("--control needs a path"))),
            // (The second of each: as launchers up to 0.8.3 call them.)
            "--safe" | "--safe-mode" => safe_mode = true,
            "--from-launcher" | "--launcher" => launcher = true,
            "--no-dialogs" => no_dialogs = true,
            "--reboot" => reboot = true,
            "--wait-for" => wait_for = args.next().and_then(|s| s.parse().ok()),
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(exit::ARGUMENT as i32);
            }
        }
    }
    let dialogs = !launcher && !no_dialogs && !headless && control.is_none() && seconds.is_none() && paths.layout != config::Layout::Dev;
    REBOOT.store(reboot, std::sync::atomic::Ordering::Relaxed);
    Config { paths, game, update, no_update, seconds, trace, lenient, debug, headless, control, safe_mode, launcher, dialogs, this_pc, prepare, prepared, reboot, wait_for }
}

/// Waits (at most 30 s) for the process that started this one for the
/// title's restart to exit: it holds the single-instance mutex and the saves
/// until then.
fn wait_for_process(pid: u32) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject};
    unsafe {
        let h = OpenProcess(PROCESS_SYNCHRONIZE, 0, pid);
        if !h.is_null() {
            WaitForSingleObject(h, 30_000);
            CloseHandle(h);
        }
    }
}

/// The title's own restart: after its engine exits it asks to start itself
/// again (sceSystemServiceLoadExec of its own executable with "-reboot", the
/// way back to the title screen after the ending; LOG: The ending's
/// restart). A PS4 starts the application again; here this executable starts
/// again with the same arguments plus `--reboot` and `--wait-for` this
/// process, and this one shuts down (status `RESTARTED` for the launcher,
/// which follows the new process). Player runs only (not development or
/// scripted runs), and not within a minute of the start (a
/// title that keeps asking at once would loop). False: not restarted.
pub fn restart_game() -> bool {
    // (TLG_RESTART_TEST=1: in development and scripted runs too, for tests.)
    if !config::dialogs() && !config::launched() && !std::env::var("TLG_RESTART_TEST").is_ok_and(|v| v == "1") {
        info!("restart: the title asked to start again (not done in development and scripted runs)");
        return false;
    }
    let up_ms = crate::log::elapsed_ms();
    if up_ms < 60_000.0 {
        warn!("restart: the title asked to start again {:.0} s after the start (not restarted: it would loop)", up_ms / 1000.0);
        return false;
    }
    let exe = match std::env::current_exe() {
        Ok(e) => e,
        Err(e) => {
            warn!("restart: this executable's path: {e}");
            return false;
        }
    };
    let mut args: Vec<String> = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--reboot" => {}
            "--wait-for" => {
                it.next();
            }
            _ => args.push(a),
        }
    }
    args.push("--reboot".into());
    args.push("--wait-for".into());
    args.push(std::process::id().to_string());
    let dir = exe.parent().map(Path::to_path_buf).unwrap_or_default();
    match std::process::Command::new(&exe).args(&args).current_dir(dir).spawn() {
        Ok(child) => {
            info!("restart: the title asked to start again; started process {} ({})", child.id(), args.join(" "));
            true
        }
        Err(e) => {
            warn!("restart: could not start {}: {e}", exe.display());
            false
        }
    }
}

/// Ends this run after `restart_game` started the next one: as a normal
/// exit, with `RESTARTED` for the launcher when it started this run.
pub fn restart_exit() -> ! {
    shutdown(if config::launched() { RESTARTED } else { 0 })
}

/// The folders mounted at /app0, highest priority first: the update (01.03)
/// over the base application (01.00). Command line, then settings.txt, then
/// the layout's default folders; an update nobody named lies with the game.
fn app_dirs(cfg: &Config, s: &config::Settings) -> Vec<PathBuf> {
    let base = cfg.game.clone().or_else(|| s.game_dir.clone()).unwrap_or_else(|| cfg.paths.default_base());
    let update = match (cfg.no_update, cfg.update.clone().or_else(|| s.update_dir.clone())) {
        (true, _) => None,
        (false, Some(u)) => Some(u),
        (false, None) => Some(cfg.paths.default_update()).filter(|u| u.join("eboot.bin").is_file()).or_else(|| tlg_config::game::meant(&base).filter(|m| m.0 == base).and_then(|m| m.1)),
    };
    update.into_iter().chain([base]).collect()
}

/// Only one game process at a time (both would write the same saves).
fn single_instance() -> bool {
    use windows_sys::Win32::Foundation::{ERROR_ALREADY_EXISTS, GetLastError};
    use windows_sys::Win32::System::Threading::CreateMutexW;
    // (Tests run several at once, each in a home of its own.)
    let home = std::env::var("TLG_HOME").map_or(String::new(), |h| h.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect());
    let name: Vec<u16> = format!("Local\\tlg-the-last-guardian-runtime{home}").encode_utf16().chain([0]).collect();
    let h = unsafe { CreateMutexW(std::ptr::null(), 0, name.as_ptr()) };
    // (The handle stays open for the process lifetime.)
    !h.is_null() && unsafe { GetLastError() } != ERROR_ALREADY_EXISTS
}

/// The game's code runs on this CPU as it is, with instructions of the PS4's
/// CPU (tlgdis `--isa` over the 01.03 eboot: AVX ~714,000, BMI1 1,501, LZCNT
/// 78, POPCNT 19, MOVBE 17; SSE4a is emulated, sse4a.rs). Missing ones are
/// named for the player before the game starts; it goes on (code that uses
/// them may never run), but most likely stops with an error later.
fn cpu_check() {
    // (MOVBE: CPUID leaf 1, ECX bit 22.)
    let movbe = core::arch::x86_64::__cpuid(1).ecx >> 22 & 1 != 0;
    let need = [
        ("AVX", std::arch::is_x86_feature_detected!("avx")),
        ("BMI1", std::arch::is_x86_feature_detected!("bmi1")),
        ("LZCNT", std::arch::is_x86_feature_detected!("lzcnt")),
        ("POPCNT", std::arch::is_x86_feature_detected!("popcnt")),
        ("MOVBE", movbe),
    ];
    // (Test hook: `TLG_CPU_PRETEND_MISSING=<name>` takes that one as missing.)
    let pretend = std::env::var("TLG_CPU_PRETEND_MISSING").unwrap_or_default();
    let missing: Vec<&str> = need.iter().filter(|(n, ok)| !ok || pretend.eq_ignore_ascii_case(n)).map(|(n, _)| *n).collect();
    if missing.is_empty() {
        info!("CPU: the instructions the game's code uses are all there (AVX, BMI1, LZCNT, POPCNT, MOVBE)");
        return;
    }
    // (It goes on all the same: code that uses them may never run. If the game then stops, this is why: `cause`.)
    LACKING.store(true, std::sync::atomic::Ordering::Relaxed);
    config::user_error(&format!("the processor lacks {}", missing.join(", ")), exit::said(exit::PROCESSOR).unwrap_or(""));
}
/// The processor lacks instructions the game's code uses.
static LACKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What a fault comes from, where that is known: the exit code that says so.
fn cause(code: u32) -> u32 {
    use std::sync::atomic::Ordering::Relaxed;
    match code {
        exit::FAULT if mem::COMMIT_REFUSED.load(Relaxed) != 0 => exit::MEMORY,
        exit::FAULT if LACKING.load(Relaxed) => exit::PROCESSOR,
        c => c,
    }
}

/// Whether Windows is Wine here.
fn under_wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: a library every program has, and a name ending in 0.
    unsafe { GetProcAddress(GetModuleHandleA(c"ntdll.dll".as_ptr().cast()), c"wine_get_version".as_ptr().cast()) }.is_some()
}

/// Per-monitor DPI awareness (v2): the window's pixels are the screen's,
/// not scaled by Windows.
fn dpi_aware() {
    use windows_sys::Win32::UI::HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext};
    unsafe {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }
}

/// Keeps the newest run directories (and any containing a KEEP marker).
fn prune_runs(runs: &Path, keep: usize) {
    let Ok(rd) = std::fs::read_dir(runs) else { return };
    let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    if dirs.len() <= keep {
        return;
    }
    let n = dirs.len() - keep;
    for d in dirs.into_iter().take(n) {
        if !d.join("KEEP").exists() {
            let _ = std::fs::remove_dir_all(&d);
        }
    }
}

/// Development control channel (`--control <file>`): executes complete lines
/// appended to the file since the last poll.
///   press <buttons> [hold]   e.g. `press down`, `press cross 10`, `press ls_up+r1 30`
///   hold <buttons>, release <buttons>|all
///   pretend ...              tells the game how long its frames last (`bytime`)
///   shot <name>              screenshot of the next presented flip -> shot_<name>.png
///   native ...               looks at what is drawn (`native::command`)
///   loglevel trace|debug|info  change logging at run time (trace = every HLE call)
///   tune <name> <value>      change a run-time tunable (see `tune.rs`)
///   mark <text>              log a marker (scripts/session/ab.sh)
///   quit                     orderly shutdown
fn poll_control(path: &Path, offset: &mut u64) {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut f) = std::fs::File::open(path) else { return };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    if len < *offset {
        *offset = 0; // truncated: start over
    }
    if len == *offset || f.seek(SeekFrom::Start(*offset)).is_err() {
        return;
    }
    let mut buf = String::new();
    if f.read_to_string(&mut buf).is_err() {
        return;
    }
    let Some(end) = buf.rfind('\n') else { return };
    *offset += end as u64 + 1;
    for line in buf[..end].lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        run_line(line);
    }
}

/// Carries out one line of the control channel.
pub fn run_line(line: &str) {
    {
        let mut parts = line.split_whitespace();
        let cmd = parts.next().unwrap_or("");
        let flip = pacing::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        let result = match cmd {
            "press" => {
                let names = parts.next().unwrap_or("");
                let hold = parts.next().and_then(|h| h.parse().ok()).unwrap_or(6);
                input::press_now(names, hold)
            }
            "mash" => {
                // mash <buttons,...> <count> [every flips, 4] [hold flips, 2]
                let names = parts.next().unwrap_or("");
                let mut n = |d: u64| parts.next().and_then(|v| v.parse().ok()).unwrap_or(d);
                let (count, every, hold) = (n(0), n(4), n(2));
                input::mash(names, count, every, hold)
            }
            "hold" => input::hold(parts.next().unwrap_or("")),
            "release" => {
                input::release(parts.next().unwrap_or("all"));
                Ok(())
            }
            "pretend" => bytime::command(&parts.collect::<Vec<_>>()),
            "away" => {
                // away on|off: as if another window were in front.
                window::away(parts.next() == Some("on"));
                Ok(())
            }
            "window" => {
                // window <name>: what the window gets, with what lies over it.
                *native::screen::WINDOW_REQUEST.lock() = Some(parts.next().unwrap_or("window").to_string());
                Ok(())
            }
            "shot" => {
                let name: String = parts.next().unwrap_or("x").chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
                if parts.next() == Some("after") {
                    // shot <name> after <n>: so many pictures after the game has next begun somewhere.
                    *native::screen::SHOT_LATER.lock() = Some((name, parts.next().and_then(|v| v.parse().ok()).unwrap_or(1), false));
                } else {
                    *native::screen::SHOT_REQUEST.lock() = Some(name);
                }
                Ok(())
            }
            "shots" => {
                // shots <name> <n> [every]: screenshots of n frames, one
                // after another or every so many (shot_<name>_0.png...).
                let name: String = parts.next().unwrap_or("x").chars().filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-').collect();
                let mut n = || parts.next().and_then(|v| v.parse::<u32>().ok());
                let (left, every) = (n().unwrap_or(2).clamp(1, 600), n().unwrap_or(1).max(1));
                *native::screen::SHOT_SERIES.lock() = Some(native::screen::Series { name, left, every, frame: 0 });
                Ok(())
            }
            "restart" => {
                // restart: what the title's own restart does
                // (sceSystemServiceLoadExec, `restart_game`; scripted runs
                // need TLG_RESTART_TEST=1).
                if restart_game() {
                    restart_exit();
                }
                Err("restart: not started (see the log)".into())
            }
            "pcmenu" => {
                // Opens the in-game PC settings (as F10 does).
                pc_menu::request_open();
                Ok(())
            }
            "pcset" => {
                // pcset <key> <value>: a PC setting changed as its page
                // changes it (testing; persisted like the page's changes).
                let (k, v) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
                let r = pc_settings::set(k, v);
                info!("pcset {k} {v} -> {r}");
                Ok(())
            }
            "luafile" => {
                // luafile <path>: that file's text run as `lua` (development:
                // the port's script reloaded while the game runs).
                match std::fs::read_to_string(line[8..].trim()) {
                    Ok(t) => {
                        pc_menu::queue_lua(&t);
                        Ok(())
                    }
                    Err(e) => Err(format!("luafile: {e}")),
                }
            }
            "lua" => {
                // lua <code>: run by the port's game script on its next
                // tick (development: the engine's objects live).
                pc_menu::queue_lua(line[3..].trim());
                Ok(())
            }
            // `fault library|thread`: a crash as a graphics driver's would be, to see that it is told.
            "fault" => exception::fault(parts.next().unwrap_or("")),
            "break" => {
                // break <hex main-module offset>: a logging breakpoint there.
                match (u64::from_str_radix(parts.next().unwrap_or("").trim_start_matches("0x"), 16), loader::main_module()) {
                    (Ok(off), Some(m)) => exception::install_breakpoint(m.base + off, m.base).map(|()| info!("breakpoint at {}", loader::describe_addr(m.base + off))),
                    (Err(_), _) => Err("break: expected a hex offset".into()),
                    (_, None) => Err("break: no main module".into()),
                }
            }
            "breakpeek" => {
                // breakpeek <expr,...>: values logged with each breakpoint hit
                // (TLG_BREAK_PEEK syntax: rbx, rsi+c24, rdi*+10).
                *exception::BREAK_PEEK.lock() = Some(parts.collect::<Vec<_>>().join(","));
                Ok(())
            }
            "jitter" => {
                // Debug: jitter <x> <y> - the scene's sub-pixel jitter in
                // pixels ("jitter 0 0" clears).
                let mut n = || parts.next().and_then(|v| v.parse::<f32>().ok());
                match (n(), n()) {
                    (Some(x), Some(y)) => {
                        let bits = if x == 0.0 && y == 0.0 { 0 } else { (x.to_bits() as u64) << 32 | y.to_bits() as u64 };
                        sizes::JITTER.store(bits, std::sync::atomic::Ordering::Relaxed);
                        sizes::JITTER_DEBUG.store(bits != 0, std::sync::atomic::Ordering::Relaxed);
                        Ok(())
                    }
                    _ => Err("jitter: expected <x> <y>".into()),
                }
            }
            "trophy" => {
                // Debug: trophy <id> unlocks it as the title would (recorded, pop-up).
                match parts.next().and_then(|v| v.parse::<i32>().ok()) {
                    Some(id) => {
                        let (new, plat) = achievements::unlock(id);
                        info!("trophy {id}: {}{}", if new { "unlocked" } else { "already unlocked" }, if plat.is_some() { ", the platinum too" } else { "" });
                        Ok(())
                    }
                    None => Err("trophy: expected an id".into()),
                }
            }
            "mouse" => {
                // mouse <dx> <dy> [ms]: as if the mouse moved so many counts. mouse wave <counts> <period ms> <ms>: to and fro. mouse hand <ms> [<how strongly>] [<which>], mouse spin <counts a second> <ms>.
                let words: Vec<&str> = line.split_whitespace().skip(1).collect();
                let n = |i: usize, no: f64| words.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(no);
                match words.first() {
                    Some(&"hand") => return window::inject_hand(n(1, 5000.0) as u64, n(2, 1.0), n(3, 1.0) as u64),
                    Some(&"spin") => return window::inject_spin(n(1, 3000.0), n(2, 5000.0) as u64),
                    _ => {}
                }
                if line.split_whitespace().nth(1) == Some("wave") {
                    let n: Vec<f64> = line.split_whitespace().skip(2).filter_map(|v| v.parse().ok()).collect();
                    if let [counts, period, ms] = n[..] {
                        window::inject_wave(counts, period.max(10.0), ms as u64);
                    }
                    return;
                }
                let mut n = || parts.next().and_then(|v| v.parse::<i64>().ok());
                match (n(), n(), n()) {
                    (Some(dx), Some(dy), ms) => {
                        window::inject_mouse(dx, dy, ms.unwrap_or(0).max(0) as u64);
                        Ok(())
                    }
                    _ => Err("mouse: expected <dx> <dy> [ms]".into()),
                }
            }
            "hwwatch" => {
                // hwwatch <addr> [len] [w] | hwwatch off (see exception.rs).
                match parts.next().unwrap_or("") {
                    "off" => {
                        exception::hw_watch_off();
                        Ok(())
                    }
                    a => {
                        let len = parts.next().and_then(|v| v.parse().ok()).unwrap_or(4);
                        let write_only = parts.next() == Some("w");
                        debug_mem::parse_addr(a).and_then(|addr| exception::hw_watch(addr, len, write_only))
                    }
                }
            }
            "breaklog" => {
                let n = parts.next().and_then(|v| v.parse().ok()).unwrap_or(1000);
                exception::BREAK_VERBOSE.store(n, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "loglevel" => {
                let (lvl, hle) = match parts.next().unwrap_or("") {
                    "trace" => (log::Level::Debug, true),
                    "debug" => (log::Level::Debug, false),
                    "info" => (log::Level::Info, false),
                    other => {
                        warn!("control: unknown log level '{other}'");
                        (log::Level::Info, false)
                    }
                };
                log::LEVEL.store(lvl as u8, std::sync::atomic::Ordering::Relaxed);
                log::TRACE_HLE.store(hle, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            "ime" => {
                // Text for a pending system IME dialog (e.g. the character name).
                let text = line.trim_start().strip_prefix("ime").unwrap_or("").trim().to_string();
                *hle::libs::ime_dialog::CONTROL_TEXT.lock() = Some(text);
                Ok(())
            }
            "pressms" => {
                let names = parts.next().unwrap_or("");
                let ms = parts.next().and_then(|h| h.parse().ok()).unwrap_or(100);
                input::press_ms(names, ms)
            }
            "memsnap" => {
                // memsnap <0|1|2> [host <addr> <len>] / memfind [width]: where a toggled value lives.
                // (`memsnap <slot> direct`: with the title's CPU heap.)
                let slot = parts.next().and_then(|v| v.parse().ok()).unwrap_or(9);
                let mut direct = false;
                let host = match parts.next() {
                    Some("host") => {
                        let a = parts.next().and_then(|v| debug_mem::parse_addr(v).ok());
                        let n = parts.next().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
                        a.zip(n)
                    }
                    Some("direct") => {
                        direct = true;
                        None
                    }
                    _ => None,
                };
                debug_mem::memsnap_with(slot, host, direct)
            }
            "key" => {
                // key <vk hex> [ms]: a keyboard key held (default 100 ms).
                match parts.next().and_then(|v| u8::from_str_radix(v.trim_start_matches("0x"), 16).ok()) {
                    Some(vk) => {
                        window::inject_key(vk, parts.next().and_then(|v| v.parse().ok()).unwrap_or(100));
                        Ok(())
                    }
                    None => Err("key: expected a virtual-key code in hex".into()),
                }
            }
            // pad plug <kind> | use <n> | hold <inputs> | press <inputs> [ms] | rest | unplug: controllers that aren't there (`controllers`).
            "pad" => controllers::command(&parts.collect::<Vec<_>>()),
            "mousebtn" => {
                // mousebtn <mask> [wheel]: a PC page's mouse buttons (1 left, 2 right).
                let mask = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                let wheel = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                window::inject_mouse_buttons(mask, wheel);
                Ok(())
            }
            // point <x> <y>: the system's pointer over a window that lies behind others is there now, in the window's points; press <button>, let <button>: 0 left, 1 right; turn <notches>.
            "point" => {
                use windows_sys::Win32::UI::WindowsAndMessaging::{WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_MOUSEWHEEL, WM_RBUTTONDOWN, WM_RBUTTONUP};
                let (a, b) = (parts.next().unwrap_or(""), parts.next().and_then(|v| v.parse::<i32>().ok()).unwrap_or(0));
                match a {
                    "press" => window::test_message([WM_LBUTTONDOWN, WM_RBUTTONDOWN][b as usize & 1], 0, 0),
                    "let" => window::test_message([WM_LBUTTONUP, WM_RBUTTONUP][b as usize & 1], 0, 0),
                    "turn" => window::test_message(WM_MOUSEWHEEL, ((b * 120) as u16 as usize) << 16, 0),
                    x => x.parse::<i32>().map_err(|_| "point <x> <y> | press <button> | let <button> | turn <notches>".to_string()).and_then(|x| window::test_message(WM_MOUSEMOVE, 0, (x as u16 as isize) | (b as u16 as isize) << 16)),
                }
            }
            // front on|off: as if the window had come to the front, or another had.
            "front" => window::test_front(parts.next() == Some("on")),
            // click <mask> <ms>: one click as a hand makes it.
            "click" => {
                let mut n = || parts.next().and_then(|v| v.parse::<u64>().ok());
                let (mask, ms) = (n().unwrap_or(1), n().unwrap_or(80));
                window::inject_click(mask as u32, ms);
                Ok(())
            }
            "memsearch" => debug_mem::memsearch(parts.next().unwrap_or("")),
            "memfind" => {
                // memfind <width> [small|step] (debug_mem::memfind_mode), or
                // memfind <width> vals <a> <b> <c> (debug_mem::memfind_values).
                let w = parts.next().and_then(|v| v.parse().ok()).unwrap_or(1);
                match parts.next() {
                    Some("vals") => {
                        let n: Vec<u32> = parts.by_ref().take(3).filter_map(|v| v.parse().ok()).collect();
                        if n.len() == 3 { debug_mem::memfind_values(w, [n[0], n[1], n[2]]) } else { Err("memfind <width> vals <a> <b> <c>".into()) }
                    }
                    m => debug_mem::memfind_mode(w, m.unwrap_or("")),
                }
            }
            "symfind" => {
                // symfind <name>: the game's symbol ids with that name.
                let name = parts.next().unwrap_or("");
                info!("symfind {name}: {:?}", title_patches::symbol_ids(name));
                Ok(())
            }
            "peek" => {
                // Debug: `peek <addr> [bytes]`, addr like 0x10a0, main+55404f8
                // or [main+55404f8]+8 ([..] reads a pointer).
                let a = parts.next().unwrap_or("");
                let n = parts.next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(64).min(4096);
                debug_mem::peek(a, n)
            }
            "poke" => {
                // Debug: `poke <addr> <hex u32>...` (code pages included).
                let a = parts.next().unwrap_or("").to_string();
                let words: Vec<String> = parts.map(|s| s.to_string()).collect();
                debug_mem::poke(&a, &words)
            }
            "vmas" => {
                // Debug: guest address space layout.
                let m = crate::mem::map_read();
                let mut s = format!("{} guest mappings:", m.vmas.len());
                for v in m.vmas.values() {
                    s.push_str(&format!("\n  {:#014x}-{:#014x} {:>10} KiB {:?} prot {:#x} phys {:#x} '{}'", v.start, v.end(), v.size >> 10, v.kind, v.prot, v.phys, v.name));
                }
                drop(m);
                info!("{s}");
                Ok(())
            }
            "cores" => match parts.next().and_then(cores::Plan::by_name) {
                Some(p) => {
                    info!("cores: {}", cores::settle(p));
                    Ok(())
                }
                None => Err("cores all|home|split|near|half|lone|fast".into()),
            },
            "spans" => {
                let (name, n) = (parts.next().unwrap_or("frame").to_string(), parts.next());
                // spans catch <ms>: around every frame that takes as long.
                match name == "catch" {
                    true => spans::catch(&name, n.and_then(|v| v.parse().ok()).unwrap_or(20.0)),
                    false => spans::begin(&name, n.and_then(|v| v.parse().ok()).unwrap_or(6)),
                }
                Ok(())
            }
            "mark" => {
                pacing::mark(parts.next().unwrap_or("?"));
                Ok(())
            }
            "threads" => {
                thread::dump_threads("control");
                Ok(())
            }
            "cpu" => {
                thread::cpu_report();
                Ok(())
            }
            "mouselat" => {
                // mouselat <n>: n injected turns timed until the game camera moves.
                title_patches::mouse_latency_probe(parts.next().and_then(|v| v.parse().ok()).unwrap_or(30));
                Ok(())
            }
            "camlog" => {
                // camlog <flips>: the game camera at each displayed flip.
                title_patches::camlog(parts.next().and_then(|v| v.parse().ok()).unwrap_or(60));
                Ok(())
            }
            "display" => {
                // display windowed|borderless|fullscreen|toggle: as Alt+Enter / settings.
                let m = match parts.next().unwrap_or("") {
                    "windowed" => Some(Some(config::DisplayMode::Windowed)),
                    "borderless" => Some(Some(config::DisplayMode::Borderless)),
                    "fullscreen" => Some(Some(config::DisplayMode::Fullscreen)),
                    "toggle" => Some(None),
                    _ => None,
                };
                match m {
                    Some(m) => window::request_mode(m),
                    None => Err("display: windowed, borderless, fullscreen or toggle".into()),
                }
            }
            "sample" => {
                let ms = parts.next().and_then(|v| v.parse().ok()).unwrap_or(3000);
                thread::sample_threads(ms);
                Ok(())
            }
            "tune" => {
                let name = parts.next().unwrap_or("");
                let r = tune::set(name, parts.next().unwrap_or(""));
                if r.is_ok() && name == "guest_prio" {
                    thread::reapply_guest_priorities();
                }
                r
            }
            "native" => native::command(&parts.collect::<Vec<_>>()),
            "quit" => {
                info!("control: quit at flip {flip}");
                shutdown(0);
            }
            _ => Err(format!("unknown command '{cmd}'")),
        };
        match result {
            Ok(()) => info!("control: '{line}' at flip {flip}, audio dump frame {}", audio::dumped_frames(0)),
            Err(e) => warn!("control: '{line}': {e}"),
        }
    }
}

pub fn fatal_report(text: &str) {
    crate::log::write(crate::log::Level::Error, format_args!("{text}"));
    crash_file(text);
}
/// What ended the game, in a file of its own in the run's folder.
pub fn crash_file(text: &str) {
    if let Some(dir) = RUN_DIR.get() {
        let _ = std::fs::write(dir.join("crash.txt"), crate::log::redact(text).as_bytes());
    }
}

fn thread_summary() -> String {
    let mut s = String::new();
    if let Some(threads) = thread::THREADS.try_lock() {
        for t in threads.iter() {
            let state = match t.exited.try_lock() {
                Some(g) => match *g {
                    Some(v) => format!("exited({v:#x})"),
                    None => "running".into(),
                },
                None => "?".into(),
            };
            s.push_str(&format!("    thread {} '{}' host-tid {} {}\n", t.id, t.name(), t.host_tid.load(std::sync::atomic::Ordering::Relaxed), state));
        }
    }
    s
}

/// Ends the program here and now, without waiting for any thread of its own or of a driver's.
pub fn end_now(code: u32) -> ! {
    // SAFETY: this process.
    unsafe { windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code) };
    std::process::abort()
}

pub fn fatal_exit(code: u32, reason: &str) -> ! {
    let code = cause(code);
    crate::log::write(crate::log::Level::Error, format_args!("terminating: {reason}\n{}", thread_summary()));
    crate::log::try_flush();
    config::note_run("fault");
    // (A save-data write in progress on another thread finishes first.)
    hle::libs::savedata::wait_writes(Duration::from_millis(1500));
    config::write_settings();
    // (A display mode switched for exclusive fullscreen goes back.)
    window::restore_display();
    native::last(Duration::from_millis(700));
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code);
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

/// The game can't start: said to the player (`exit::said`), with the details in the log; exit.
fn startup_failure(details: &str, code: u32) -> ! {
    config::user_error(details, exit::said(code).unwrap_or(""));
    fatal_exit(code, details);
}

/// The game's files aren't there or can't be used. Started by itself, the launcher takes over, where the player chooses the folders.
fn no_files(details: &str) -> ! {
    error!("{details}");
    to_launcher(None, "it asks for the game's files");
    startup_failure(details, exit::FILES)
}

/// Started past the launcher, and something is missing that only it can do: it takes over, and this program ends as one that had nothing to do. Comes back where the launcher started the game or can't be opened.
fn to_launcher(more: Option<&str>, why: &str) {
    if !config::dialogs() {
        return;
    }
    let launcher = tlg_config::paths::program(&config::paths().exe_dir, tlg_config::paths::LAUNCHER);
    // (Before the launcher looks how the last run ended: this one is neither running nor did it fail.)
    config::note_run("ended");
    if let Err(e) = std::process::Command::new(&launcher).args(more).spawn() {
        warn!("{}: {e}", launcher.display());
        return config::note_run(&format!("running {}", std::process::id()));
    }
    info!("the launcher takes over, {why}");
    log::try_flush();
    native::last(Duration::from_millis(700));
    // SAFETY: this program.
    unsafe { windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), exit::FINE) };
}

/// PGO training builds (`-Cprofile-generate`, tools/pgo.ps1, which exports
/// the profiler runtime's `__llvm_profile_write_file`): the process ends with
/// TerminateProcess, which skips the profiler runtime's exit handler, so the
/// counters are written here. Looked up at run time rather than behind a cfg:
/// the training build has to compile the same code as the player build (the
/// cfg moved items between codegen units, and 0.7.1's first package lost the
/// profiles of 73 functions).
fn write_pgo_profile() {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    let write = unsafe { GetProcAddress(GetModuleHandleW(std::ptr::null()), c"__llvm_profile_write_file".as_ptr().cast()) };
    if let Some(write) = write {
        let write: unsafe extern "C" fn() -> i32 = unsafe { std::mem::transmute(write) };
        let r = unsafe { write() };
        info!("PGO profile written (status {r})");
    }
}

pub fn shutdown(code: i32) -> ! {
    controllers::quiet();
    // (A graphics driver that never comes back from a call doesn't keep the program: `native::watch_the_driver`.)
    let _ = std::thread::Builder::new().name("the end".into()).spawn(move || {
        std::thread::sleep(Duration::from_secs(25));
        warn!("the program ends without the graphics driver");
        // SAFETY: this program.
        unsafe { windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code as u32) };
    });
    // A save being written finishes first.
    hle::libs::savedata::wait_writes(Duration::from_secs(3));
    config::write_settings();
    window::restore_display();
    config::note_run(if code == 0 || code == RESTARTED { "ended" } else { "fault" });
    native::watching::finish();
    pacing::finish();
    if let Some(n) = title_patches::foot_pin_misses().filter(|&n| n > 0) {
        info!("foot pins: {n} lookups of Trico's skeleton found none yet (the game's crash at +0xe19214 avoided)");
    }
    write_pgo_profile();
    hle::write_calls();
    info!("shutdown with status {code}\n{}", thread_summary());
    native::last(Duration::from_secs(2));
    crate::log::flush();
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), code as u32);
    }
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

fn read_proc_param(m: &loader::LoadedModule) -> (u64, String, i32) {
    let mut stack = 0u64;
    let mut name = "GAME_MainThread".to_string();
    let mut prio = hle::kernel::pthread::PRIO_DEFAULT;
    if let Some(pp) = m.proc_param {
        unsafe {
            let size = *(pp as *const u64);
            let magic = *((pp + 8) as *const u32);
            let sdk = *((pp + 0x10) as *const u64);
            hle::kernel::misc::SDK_VERSION.store(sdk, std::sync::atomic::Ordering::Relaxed);
            info!("proc param at {pp:#x}: size {size:#x} magic {magic:#x} sdk {sdk:#x}");
            let field = |off: u64| if off + 8 <= size { *((pp + off) as *const u64) } else { 0 };
            let name_pp = field(0x20);
            if name_pp != 0 && *(name_pp as *const u64) != 0 {
                name = hle::cstr(*(name_pp as *const u64) as *const u8).to_string();
            }
            let prio_p = field(0x28);
            if prio_p != 0 {
                prio = *(prio_p as *const i32);
            }
            let stack_p = field(0x30);
            if stack_p != 0 {
                stack = *(stack_p as *const u32) as u64;
            }
        }
    }
    (stack, name, prio)
}

fn main() {
    // (A panic of the port's own ends the program at once, `panic = "abort"`: what it was has to be said before.)
    std::panic::set_hook(Box::new(|i| exception::panicked(i)));
    // The guest address range must be reserved before the process grows, and
    // the TLS slots taken first. A failure is reported once the log exists
    // (GitHub #14: under Proton the launcher saw exit code 2 and no log).
    let mut early_error: Option<String> = None;
    if let Err(e) = mem::reserve_guest_range() {
        eprintln!("{e}");
        early_error = Some(format!("the game's memory range could not be reserved ({e})"));
    }
    let slot = match tls::init_slot() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            early_error.get_or_insert_with(|| format!("no usable thread-local storage slot ({e})"));
            0
        }
    };
    if std::env::args().any(|a| matches!(a.as_str(), "--decode-at9" | "--probe-media" | "--check-game" | "--version")) {
        unsafe { windows_sys::Win32::System::Console::AttachConsole(windows_sys::Win32::System::Console::ATTACH_PARENT_PROCESS) };
    }
    dpi_aware();
    tlg_config::bindings::know_keyboard();
    let cfg = parse_args();
    if cfg.this_pc {
        return pc_here::this_pc(&cfg.paths);
    }
    if cfg.prepare || cfg.prepared {
        let _ = config::init(cfg.paths.clone(), false, false, true);
        let does = if cfg.prepare { native::prepare::run } else { native::prepare::tell };
        end_now(tlg_config::Values::read(&cfg.paths).map_or(exit::START, |(v, _)| does(&cfg.paths, &v)));
    }
    // (First start: settings that suit this PC, before they are read.)
    let first_start = pc_auto::first_start(&cfg.paths, cfg.safe_mode);
    let setting_errors = config::init(cfg.paths.clone(), cfg.safe_mode, cfg.dialogs, cfg.launcher);
    if let Some(pid) = cfg.wait_for {
        // (The run that started this one for the title's restart: its saves
        // written and its single-instance mutex released first.)
        wait_for_process(pid);
    }
    if !single_instance() {
        config::user_error("a second start", exit::said(exit::RUNNING).unwrap_or(""));
        std::process::exit(exit::RUNNING as i32);
    }
    let paths = config::paths();
    let runs = paths.logs();
    prune_runs(&runs, paths.logs_kept());
    let run_dir = runs.join(utc_stamp());
    if let Err(e) = std::fs::create_dir_all(&run_dir).and_then(|_| log::init(&run_dir.join("tlg.log"))) {
        config::user_error(&format!("{}: {e}", run_dir.display()), "The port can't write to its folder. The disk may be full.");
        config::note_run("running");
        config::note_run("fault");
        std::process::exit(exit::START as i32);
    }
    RUN_DIR.set(run_dir.clone()).ok();
    log::set_thread_name("host");
    if let Some(e) = early_error {
        config::note_run("running");
        if under_wine() {
            config::user_error(&e, "The game doesn't run under Wine or Proton yet.");
            fatal_exit(exit::ADDRESSES, "Wine or Proton");
        }
        startup_failure(&e, exit::ADDRESSES);
    }
    // (Left like this if the run does not end cleanly: the launcher offers a safe start.)
    config::note_run(&format!("running {}", std::process::id()));
    let app_dirs = app_dirs(&cfg, config::settings());
    if cfg.debug || cfg.trace {
        log::LEVEL.store(log::Level::Debug as u8, std::sync::atomic::Ordering::Relaxed);
    }
    log::TRACE_HLE.store(cfg.trace, std::sync::atomic::Ordering::Relaxed);
    if let Some(ms) = std::env::var("TLG_SLOW_HLE_MS").ok().and_then(|v| v.trim().parse::<f64>().ok()) {
        hle::SLOW_NS.store((ms * 1e6) as u64, std::sync::atomic::Ordering::Relaxed);
        info!("logging HLE calls of {ms} ms or more");
    }
    hle::LENIENT_IMPORTS.store(cfg.lenient, std::sync::atomic::Ordering::Relaxed);
    info!("tlg {} | run dir {} | TLS slot {}", env!("CARGO_PKG_VERSION"), run_dir.display(), slot);
    info!(
        "layout {:?}: settings and saves {}, caches {}{}{}",
        paths.layout,
        paths.user.display(),
        paths.cache.display(),
        if cfg.safe_mode { " | SAFE MODE (the picture's settings as at first, in a window, no overlays)" } else { "" },
        if cfg.launcher { " | started by the launcher" } else { "" }
    );
    if let Some(t) = &first_start {
        info!("{t}");
    }
    for e in &setting_errors {
        warn!("{e} (default used)");
    }
    {
        let s = config::settings();
        info!(
            "settings: {:?} on {}, resolution {:?} (the window was {}x{}) @ {} Hz, vsync {:?}, scaling {:?} {:?}, frame cap {:?}, gpu {}, volume {}",
            s.display_mode, s.monitor, s.resolution, s.window_width, s.window_height, s.refresh_rate, s.vsync, s.scaling, s.filter, s.frame_cap, s.gpu, s.volume
        );
    }
    cpu_check();
    exception::install();
    if std::env::var_os("TLG_TEST_FAULT").is_some() {
        info!("TLG_TEST_FAULT: writing to an invalid address from host code");
        unsafe { std::ptr::write_volatile(0x32c3be8 as *mut u64, 1) };
    }
    hle::kernel::time::init();
    // TLG_CPU_AFFINITY=<hex mask>: run on those logical CPUs only (e.g. 0xfff:
    // six cores with SMT, to measure a smaller CPU than the host's).
    if let Some(mask) = std::env::var("TLG_CPU_AFFINITY").ok().and_then(|v| usize::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()) {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessAffinityMask};
        if unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) } != 0 {
            info!("CPU affinity {mask:#x} ({} logical CPUs)", mask.count_ones());
        } else {
            warn!("TLG_CPU_AFFINITY {mask:#x}: SetProcessAffinityMask failed");
        }
    }
    // (`TLG_CORES=all|home|split|near|half`, for comparisons; `cores` on the control channel.)
    info!("cores: {}", cores::settle(std::env::var("TLG_CORES").ok().and_then(|v| cores::Plan::by_name(v.trim())).unwrap_or(thread::PLAN)));
    tune::awake();
    {
        let n = thread::apply_cpu_budget();
        use tune::{HRT_SPIN, MUTEX_SPINS, get};
        info!("CPU budget: {n} logical processors: guest mutexes spin {} pauses, timer spin {}", get(MUTEX_SPINS), get(HRT_SPIN));
    }
    for (a, n) in mem::around() {
        warn!("memory: {a:#x}+{n:#x} is held by something else in this process since the start; the game goes around it");
    }
    // The game files first: nothing else is worth starting without them.
    info!("game folders (highest priority first): {:?}", app_dirs);
    let Some(eboot_path) = app_dirs.iter().map(|d| d.join("eboot.bin")).find(|p| p.exists()) else {
        no_files(&format!("no eboot.bin in {app_dirs:?}"));
    };
    // (Said for the log. The launcher checks before it starts the game; here it is tried all the same.)
    if let Some((base, update)) = app_dirs.split_last() {
        for p in tlg_config::game::problems(base, update.first().map(PathBuf::as_path)) {
            warn!("the game's files: {p}");
        }
    }
    let test = cfg.headless || window::BEHIND.load(std::sync::atomic::Ordering::Relaxed);
    controllers::NONE_READ.store(test, std::sync::atomic::Ordering::Relaxed);
    audio::SILENT.store(test, std::sync::atomic::Ordering::Relaxed);
    if test {
        info!("audio: a test run, nothing of it is heard");
    }
    let title = if cfg.safe_mode { format!("{} ({})", tlg_config::NAME, pc_menu::tr("Safe Mode")) } else { tlg_config::NAME.to_string() };
    // The renderer runs whether or not its pictures reach a window: unseen runs draw all the same.
    if let Err(e) = native::start() {
        config::user_error(&format!("the graphics can't start: {e}"), exit::said(exit::START).unwrap_or(""));
        fatal_exit(exit::START, "no graphics");
    }
    // (Started past the launcher, and not made ready for this card yet: the launcher asks whether to do that first. Where it can't be opened the game goes on as it is.)
    if config::dialogs() && !native::prepare::is_prepared() {
        to_launcher(Some("--play"), "it asks whether to prepare the shaders first");
    }
    if !cfg.headless {
        if let Err(e) = native::screen::open(&title) {
            startup_failure(&format!("the window can't be opened: {e}"), exit::START);
        }
    }

    // Guest file system.
    let rt = paths.runtime();
    for d in ["temp0", "download0", "data", "savedata"] {
        hle::kernel::fs::ensure_dir(&rt.join(d));
    }
    hle::kernel::fs::mount("/app0", app_dirs.clone(), false);
    hle::kernel::fs::mount("/hostapp", app_dirs.clone(), false);
    // (The port's own archive for the in-game PC settings, from memory.)
    pc_files::init();
    pc_settings::init();
    hle::kernel::fs::mount("/temp0", vec![rt.join("temp0")], true);
    hle::kernel::fs::mount("/temp", vec![rt.join("temp0")], true);
    hle::kernel::fs::mount("/download0", vec![rt.join("download0")], true);
    hle::kernel::fs::mount("/data", vec![rt.join("data")], true);
    hle::libs::savedata::init(match config::settings().pc.get("save_folder").map(String::as_str) { Some(s) if s != "default" => std::path::PathBuf::from(s), _ => paths.saves() }, paths.save_backups());

    // Modules.
    let t0 = Instant::now();
    let eboot = loader::load(&eboot_path, true).unwrap_or_else(|e| {
        no_files(&format!("{} can't be loaded: {e}", eboot_path.display()));
    });
    let mut libs: Vec<Arc<loader::LoadedModule>> = Vec::new();
    for name in ["libc.prx", "libSceFios2.prx"] {
        let p = app_dirs.iter().map(|d| d.join("sce_module").join(name)).find(|p| p.exists());
        match p {
            Some(p) => match loader::load(&p, false) {
                Ok(m) => libs.push(m),
                Err(e) => no_files(&format!("{} can't be loaded: {e}", p.display())),
            },
            None => warn!("{name} not found in sce_module"),
        }
    }
    let _ = hle::registry();
    let modules: Vec<Arc<loader::LoadedModule>> = loader::MODULES.read().clone();
    for m in &modules {
        match loader::relocate(m) {
            Ok(s) => info!("{}: linked (lle {}, hle {}, unresolved {}, weak-null {})", m.name, s.lle, s.hle, s.unresolved, s.weak_null),
            Err(e) => {
                error!("relocating {} failed: {e}", m.name);
                fatal_exit(exit::FAULT, "link failure");
            }
        }
    }
    for m in &modules {
        match loader::finalize(m) {
            Ok(s) => loader::report_patch(m, &s),
            Err(e) => {
                error!("finalizing {} failed: {e}", m.name);
                fatal_exit(exit::FAULT, "patch failure");
            }
        }
    }
    let unresolved = hle::UNRESOLVED.read().len();
    info!("load+link+patch took {:.1} ms; {} distinct unresolved function imports", t0.elapsed().as_secs_f64() * 1000.0, unresolved);
    {
        // The full list (library, name or NID, importer) for triage: unresolved.txt.
        let mut lines: Vec<String> = hle::UNRESOLVED
            .read()
            .iter()
            .map(|u| format!("{:<28} {:<48} {}{}", u.lib, hle::describe_nid(&u.nid), u.importer, if u.is_data { " (data)" } else { "" }))
            .collect();
        lines.sort();
        lines.dedup();
        let _ = std::fs::write(run_dir.join("unresolved.txt"), lines.join("\n") + "\n");
    }

    // Guest main thread.
    let (stack, name, prio) = read_proc_param(&eboot);
    let stack = stack.max(8 << 20);
    let main_t = thread::new_thread(&name, eboot.entry, 0, stack, prio);
    let eboot2 = eboot.clone();
    thread::spawn_host(
        &name,
        stack as usize + (1 << 20),
        Box::new(move || {
            thread::enter(main_t);
            for m in &libs {
                if let Some(init) = m.init {
                    info!("starting module {} at {}", m.name, loader::describe_addr(init));
                    let r = thread::run_entry(main_t, init, 0, 0);
                    info!("module {} start returned {:#x}", m.name, r);
                }
            }
            let params = mem::arena_alloc(40, 8);
            unsafe {
                *(params as *mut u32) = 1;
                *((params + 8) as *mut u64) = mem::arena_cstr("eboot.bin");
                // (The title's own restart passes "-reboot": `restart_game`.)
                if REBOOT.load(std::sync::atomic::Ordering::Relaxed) {
                    *(params as *mut u32) = 2;
                    *((params + 16) as *mut u64) = mem::arena_cstr("-reboot");
                    *((params + 24) as *mut u64) = 0;
                    info!("the title starts with \"-reboot\" (its own restart)");
                }
            }
            if let Ok(list) = std::env::var("TLG_BREAK") {
                for tok in list.split(',').map(str::trim).filter(|t| !t.is_empty()) {
                    let Ok(off) = u64::from_str_radix(tok.trim_start_matches("0x"), 16) else {
                        warn!("TLG_BREAK: '{tok}' is not a hex offset: ignored");
                        continue;
                    };
                    match exception::install_breakpoint(eboot2.base + off, eboot2.base) {
                        Ok(()) => info!("breakpoint at {}", loader::describe_addr(eboot2.base + off)),
                        Err(e) => warn!("breakpoint {off:#x}: {e}"),
                    }
                }
            }
            info!("entering {} at {}", eboot2.name, loader::describe_addr(eboot2.entry));
            let r = thread::run_entry(main_t, eboot2.entry, params, hle::kernel::misc::rtld_exit_fn());
            info!("eboot entry returned {r:#x}");
            shutdown(r as i32);
        }),
    )
    .expect("spawn main thread");

    let start = Instant::now();
    // (A run the title's restart started reads only commands sent after it
    // started, not those the run before it obeyed.)
    let mut control = cfg.control.clone().map(|p| {
        let at = if cfg.reboot { std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0) } else { 0 };
        (p, at)
    });
    let mut ticks = 0u64;
    let mut restart_after: Option<u64> = std::env::var("TLG_RESTART_AFTER").ok().and_then(|v| v.trim().parse().ok());
    // Hang report: once flips have started, a 10 s gap logs what every thread is in.
    let (mut last_flip, mut last_flip_at, mut hang_reported) = (0u64, Instant::now(), false);
    loop {
        std::thread::sleep(Duration::from_millis(250));
        ticks += 1;
        if ticks % 40 == 1 {
            envmon::report();
        }
        let flip = pacing::FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        if flip != last_flip {
            (last_flip, last_flip_at, hang_reported) = (flip, Instant::now(), false);
        } else if flip > 0 && !hang_reported && last_flip_at.elapsed() > Duration::from_secs(10) {
            hang_reported = true;
            warn!("no flip for 10 s (last flip {flip})");
            thread::dump_threads("no flips");
        }
        if ticks % 8 == 0 && exception::break_stats_enabled() {
            exception::dump_break_stats();
        }
        crate::log::try_flush();
        if let Some((path, offset)) = control.as_mut() {
            poll_control(path, offset);
        }
        if window::CLOSED.load(std::sync::atomic::Ordering::SeqCst) {
            info!("window closed by user");
            shutdown(0);
        }
        if let Some(s) = cfg.seconds {
            if start.elapsed() >= Duration::from_secs(s) {
                info!("time limit of {s}s reached");
                shutdown(0);
            }
        }
        // TLG_RESTART_AFTER=<s> (test, tools/restart_e2e.ps1): the title's own
        // restart once, s seconds after the start (not again in the run it
        // starts).
        if let Some(s) = restart_after.filter(|s| !cfg.reboot && start.elapsed() >= Duration::from_secs(*s)) {
            restart_after = None;
            info!("TLG_RESTART_AFTER: the title's restart after {s} s (test)");
            if restart_game() {
                restart_exit();
            }
        }
    }
}
