//! What takes its time, on threads of its own; what comes of it goes to the window's thread, which is woken for it. (From another port; the game's own restart is this one's.)

use crate::update::{self, Offer};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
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
    /// The game wrote down what this PC offers, or couldn't.
    ThisPc(bool),
    /// Whether the graphics card is prepared, or with which code the game's program ended instead of saying so.
    There(Result<bool, u32>),
    /// So much of what the graphics driver has to make for play is there (0 to 1); all of that; and: it has ended, with this code.
    Preparing(f32),
    Ready,
    Prepared(u32),
    Release(Result<Option<Offer>, String>),
    /// The Reshelve Launcher is out. (Nothing is told while it isn't.)
    Reshelve,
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
    /// The game's program while it prepares.
    prepares: Arc<Mutex<Option<Child>>>,
}

impl Work {
    pub fn new(wake: Arc<dyn Fn() + Send + Sync>) -> Work {
        let (to, from) = channel();
        Work { tell: Tell { to, wake }, from, prepares: Arc::default() }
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

    /// Asks the game's program whether everything is ready for this graphics card (`tlg --prepared`). It makes nothing.
    pub fn is_prepared(&self, program: &Path) {
        let mut c = Command::new(program);
        c.current_dir(program.parent().unwrap_or(Path::new("."))).arg("--prepared");
        update::quiet(c.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()));
        self.on(move |t| {
            let mut ask = || match c.output() {
                Ok(o) if o.status.success() => Ok(String::from_utf8_lossy(&o.stdout).lines().any(|l| l.trim() == "ready")),
                r => Err(r.ok().and_then(|o| o.status.code()).map_or(exit::FAULT, |c| c as u32)),
            };
            let said = ask();
            t.tell(Told::There(if said.is_err_and(crashed) { ask() } else { said }))
        });
    }
    /// Has the game's program get everything ready for this graphics card (`tlg --prepare`), unless it is at it already.
    pub fn prepare(&self, program: &Path) {
        let mut l = self.prepares.lock().unwrap();
        if l.is_some() {
            return;
        }
        let mut c = Command::new(program);
        c.current_dir(program.parent().unwrap_or(Path::new("."))).arg("--prepare");
        update::quiet(c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()));
        let Ok(mut c) = c.spawn() else {
            drop(l);
            return self.tell.tell(Told::Prepared(exit::FILES));
        };
        let out = c.stdout.take();
        *l = Some(c);
        drop(l);
        let held = self.prepares.clone();
        self.on(move |t| {
            use std::io::BufRead;
            for l in out.into_iter().flat_map(|o| std::io::BufReader::new(o).lines()).map_while(Result::ok) {
                if l.trim() == "ready" {
                    t.tell(Told::Ready);
                } else if let Some((n, of)) = l.split_once(' ').and_then(|(n, of)| Some((n.parse::<f32>().ok()?, of.trim().parse::<f32>().ok()?))) {
                    t.tell(Told::Preparing(n / of.max(1.0)));
                }
            }
            // (Nobody there any more: it was ended for the game to begin, and nothing is told.)
            if let Some(mut c) = held.lock().unwrap().take() {
                t.tell(Told::Prepared(c.wait().ok().and_then(|s| s.code()).map_or(exit::FAULT, |c| c as u32)));
            }
        });
    }
    /// Ends that, if it goes on: what it has made by then is kept. It is asked to first: killed, whatever the driver was at then would count as something it crashes in (`gpu`'s guard). Whether it had to be.
    pub fn leave_it(&self) -> bool {
        let Some(mut c) = self.prepares.lock().unwrap().take() else { return false };
        drop(c.stdin.take());
        let from = Instant::now();
        while matches!(c.try_wait(), Ok(None)) && from.elapsed() < Duration::from_secs(4) {
            std::thread::sleep(Duration::from_millis(20));
        }
        let goes_on = matches!(c.try_wait(), Ok(None));
        let _ = c.kill();
        let _ = c.wait();
        goes_on
    }

    /// Starts the game; `Ended` comes when it, or what it started in its own place, has ended.
    pub fn play(&self, last_run: &Path, program: &Path, safe: bool) -> Result<(), String> {
        self.leave_it();
        let mut c = Command::new(program);
        c.current_dir(program.parent().unwrap_or(Path::new("."))).arg("--from-launcher").args(safe.then_some("--safe"));
        // (Tests hand the game more.)
        c.args(std::env::var("TLG_LAUNCHER_ARGS").unwrap_or_default().split_whitespace());
        update::quiet(c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()));
        let mut child = c.spawn().map_err(|e| e.to_string())?;
        // (Its window may come to the front, which the system lets only whoever is there now say.)
        #[cfg(windows)]
        // SAFETY: a number.
        unsafe {
            windows_sys::Win32::UI::WindowsAndMessaging::AllowSetForegroundWindow(child.id())
        };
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
            let mut look = || c.status().map_or(exit::FILES, |s| s.code().map_or(exit::FAULT, |c| c as u32));
            let ended = look();
            t.tell(Told::ThisPc(if crashed(ended) { look() } else { ended } == exit::FINE));
        });
    }
    pub fn release(&self) {
        self.on(|t| t.tell(Told::Release(update::check())));
    }
    /// Asks whether the Reshelve Launcher is out.
    pub fn reshelve(&self) {
        self.on(|t| if update::reshelve() { t.tell(Told::Reshelve) });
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

impl Drop for Work {
    fn drop(&mut self) {
        self.leave_it();
    }
}

/// The game's program ended without a word: inside the graphics driver, most likely. It is asked once more then: where it was the start of what DLSS runs on, it goes around that from the next time on
/// (`native::opening` there), and the player sees nothing of it.
fn crashed(code: u32) -> bool {
    ![exit::FINE, exit::START, exit::ARGUMENT, exit::FILES, exit::ADDRESSES, exit::RUNNING, exit::PROCESSOR].contains(&code)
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
