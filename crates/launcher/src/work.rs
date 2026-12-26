//! What takes its time, on threads of its own; what comes of it goes to the window's thread, which is woken for it. (From another port; the game's own restart is this one's.)

use crate::update::{self, Offer};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tlg_config::exit;
use tlg_config::paths::GAME;

/// What a folder was picked for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum For {
    Game,
    Update,
    Saves,
    Import,
}

#[derive(Debug)]
pub enum Told {
    Picked(For, Option<PathBuf>),
    /// The game has ended, with this code.
    Ended(u32),
    /// The game wrote down what this PC offers.
    ThisPc,
    Release(Result<Option<Offer>, String>),
    /// How far the download is.
    Far(f32),
    Fetched(Offer, Result<Vec<String>, String>),
    Installed(Result<(), String>),
    /// NVIDIA's file for DLSS: how far it is, then how it went.
    DlssFar(f32),
    Dlss(Result<(), String>),
}

#[derive(Clone)]
pub struct Tell {
    to: Sender<Told>,
    wake: Arc<dyn Fn() + Send + Sync>,
}
impl Tell {
    pub fn tell(&self, t: Told) {
        let _ = self.to.send(t);
        (self.wake)();
    }
}

pub struct Work {
    pub tell: Tell,
    from: Receiver<Told>,
}

impl Work {
    pub fn new(wake: Arc<dyn Fn() + Send + Sync>) -> Work {
        let (to, from) = channel();
        Work { tell: Tell { to, wake }, from }
    }
    pub fn next(&self) -> Option<Told> {
        self.from.try_recv().ok()
    }
    /// For tests: waits for it.
    pub fn wait(&self, ms: u64) -> Option<Told> {
        self.from.recv_timeout(Duration::from_millis(ms)).ok()
    }
    fn on(&self, f: impl FnOnce(&Tell) + Send + 'static) {
        let tell = self.tell.clone();
        std::thread::spawn(move || f(&tell));
    }

    /// Starts the game; `Ended` comes when it, or what it started in its own place, has ended.
    pub fn play(&self, last_run: &Path, program: &Path, safe: bool) -> Result<(), String> {
        let mut c = Command::new(program);
        c.current_dir(program.parent().unwrap_or(Path::new("."))).arg("--from-launcher").args(safe.then_some("--safe"));
        // (Tests hand the game more.)
        c.args(std::env::var("TLG_LAUNCHER_ARGS").unwrap_or_default().split_whitespace());
        update::quiet(c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()));
        let mut child = c.spawn().map_err(|e| e.to_string())?;
        let last = last_run.to_path_buf();
        self.on(move |t| {
            let mut pid = child.id();
            let mut code = child.wait().ok().and_then(|s| s.code()).unwrap_or(1) as u32;
            // (After its ending the game starts itself again: the next one says that it runs once it has begun.)
            while code == exit::AGAIN {
                let from = Instant::now();
                let next = loop {
                    match running(&last).filter(|p| *p != pid) {
                        None if from.elapsed() < Duration::from_secs(60) => std::thread::sleep(Duration::from_millis(250)),
                        p => break p,
                    }
                };
                code = next.map_or(exit::FINE, |p| {
                    pid = p;
                    wait_for(p)
                });
            }
            t.tell(Told::Ended(code));
        });
        Ok(())
    }
    /// The game runs already: `Ended` comes when it has.
    pub fn watch(&self, pid: u32) {
        self.on(move |t| t.tell(Told::Ended(wait_for(pid))));
    }
    /// Has the game write down what this PC offers.
    pub fn this_pc(&self, program: &Path) {
        let mut c = Command::new(program);
        c.arg("--this-pc").current_dir(program.parent().unwrap_or(Path::new(".")));
        update::quiet(c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()));
        self.on(move |t| {
            if c.status().is_ok_and(|s| s.success()) {
                t.tell(Told::ThisPc);
            }
        });
    }
    pub fn release(&self) {
        self.on(|t| t.tell(Told::Release(update::check())));
    }
    pub fn fetch(&self, root: &Path, o: &Offer) {
        let (root, o) = (root.to_path_buf(), o.clone());
        self.on(move |t| {
            let r = update::fetch(&root, &o, |f| t.tell(Told::Far(f)));
            t.tell(Told::Fetched(o, r));
        });
    }
    pub fn dlss(&self, folder: PathBuf) {
        self.on(move |t| {
            let r = crate::dlss::fetch(&folder, |f| t.tell(Told::DlssFar(f)));
            t.tell(Told::Dlss(r));
        });
    }
    pub fn install(&self, root: &Path, names: Vec<String>, o: &Offer) {
        let (root, o) = (root.to_path_buf(), o.clone());
        self.on(move |t| t.tell(Told::Installed(update::install(&root, &names, &o))));
    }
}

/// The game's process that runs now, by what it wrote down itself.
pub fn running(last_run: &Path) -> Option<u32> {
    let t = files::read(last_run).ok()??;
    let pid = t.lines().next()?.strip_prefix("running ")?.trim().parse().ok()?;
    alive(pid).then_some(pid)
}

/// Whether a process still runs and is the game (the system gives a number out again some time), and what it gave back if it doesn't and that is known.
#[cfg(windows)]
fn state(pid: u32) -> Result<(), Option<u32>> {
    use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW};
    // SAFETY: a handle for asking only, closed again; a name as long as its place is.
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return Err(None);
        }
        let (mut code, mut name, mut n) = (0u32, [0u16; 1024], 1024u32);
        let known = GetExitCodeProcess(h, &mut code) != 0;
        let named = QueryFullProcessImageNameW(h, 0, name.as_mut_ptr(), &mut n) != 0;
        CloseHandle(h);
        let name = PathBuf::from(String::from_utf16_lossy(&name[..if named { n as usize } else { 0 }]));
        if !name.file_stem().is_some_and(|s| s.eq_ignore_ascii_case(GAME)) {
            return Err(None);
        }
        if known && code == STILL_ACTIVE as u32 { Ok(()) } else { Err(known.then_some(code)) }
    }
}
#[cfg(not(windows))]
fn state(pid: u32) -> Result<(), Option<u32>> {
    // (Every Unix has it: the program's name, or nothing where there is no such process.)
    let o = Command::new("ps").args(["-p", &pid.to_string(), "-o", "comm="]).stderr(Stdio::null()).output();
    let name = o.map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
    if Path::new(&name).file_name().is_some_and(|n| n == GAME) { Ok(()) } else { Err(None) }
}
fn alive(pid: u32) -> bool {
    state(pid).is_ok()
}
fn wait_for(pid: u32) -> u32 {
    loop {
        match state(pid) {
            Ok(()) => std::thread::sleep(Duration::from_millis(500)),
            Err(code) => return code.unwrap_or(exit::FINE),
        }
    }
}
