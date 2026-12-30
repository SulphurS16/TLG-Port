//! What came of making the graphics device with what NVIDIA's DLSS asks for: a step into the driver that is refused on some PCs, and on some ends the program right there (`native::opening` in the game's program, where it is taken).
//! While it runs a note lies here, and a program that ends in it leaves that: the next start goes without DLSS then, for as long as the driver and the port are the same ones. The launcher and the game's own page say that DLSS
//! couldn't start, and whoever chooses it again has it tried once more.
//!
//! (After another port, `crates/dsconfig/src/trials.rs`, 11f11376. There two such starts in a row are waited for. Here one is enough: it is this one step and nothing around it.)

use std::fs::{File, TryLockError};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// A step that takes longer hangs: whoever ends the program then has a reason to.
const HANGS: Duration = Duration::from_secs(20);

/// The folder all of it lies in.
pub struct Trials(PathBuf);

/// The step under way; over once this goes.
pub struct UnderWay {
    note: PathBuf,
    /// Held as long as the program lives, however it ends: a note nobody holds any more is one that was left.
    _held: File,
}
impl Drop for UnderWay {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.note);
    }
}

impl Trials {
    pub fn at(folder: PathBuf) -> Trials {
        Trials(folder)
    }
    /// What the last one came to, where that wasn't good: `ended` or `refused`, then the driver and the port it was with.
    fn outcome(&self) -> PathBuf {
        self.0.join("failed.txt")
    }
    fn write(&self, what: &str, who: &str) {
        let _ = files::replace(&self.outcome(), format!("{what}\n{who}\n").as_bytes());
    }

    /// The step begins, with this driver and this port (`who`).
    pub fn begin(&self, who: &str) -> Option<UnderWay> {
        std::fs::create_dir_all(&self.0).ok()?;
        // (Each program has a note of its own: the launcher's runs and the game may come to it at the same time.)
        let note = self.0.join(format!("{}.now", std::process::id()));
        let mut f = File::create(&note).ok()?;
        let _ = f.write_all(who.as_bytes()).and_then(|()| f.sync_all());
        let _ = f.try_lock();
        Some(UnderWay { note, _held: f })
    }
    /// The notes nobody holds: where they lie, how old they are, with which driver and port that was.
    fn left(&self) -> Vec<(PathBuf, Duration, String)> {
        let one = |p: PathBuf| {
            let mut f = File::options().read(true).write(true).open(&p).ok()?;
            if matches!(f.try_lock(), Err(TryLockError::WouldBlock)) {
                return None;
            }
            let mut who = String::new();
            let _ = f.read_to_string(&mut who);
            let age = f.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).unwrap_or_default();
            Some((p, age, who))
        };
        let there = std::fs::read_dir(&self.0).into_iter().flatten().flatten().map(|e| e.path());
        there.filter(|p| p.extension().is_some_and(|x| x == "now")).filter_map(one).collect()
    }

    /// Whether a program ended in it, with this driver and this port, and nobody has chosen DLSS again since.
    pub fn ended(&self, who: &str) -> bool {
        for (p, _, w) in self.left() {
            if w == who {
                self.write("ended", who);
            }
            let _ = std::fs::remove_file(p);
        }
        let t = files::read(&self.outcome()).ok().flatten().unwrap_or_default();
        let mut l = t.lines();
        if l.next() == Some("ended") && l.next() == Some(who) {
            return true;
        }
        // (With another driver or another version of the port it begins anew.)
        false
    }
    /// The driver said no, or DLSS didn't get any further afterwards. (The next start tries it again by itself.)
    pub fn refused(&self, who: &str) {
        self.write("refused", who);
    }
    /// The device is made with it.
    pub fn works(&self) {
        let _ = std::fs::remove_file(self.outcome());
    }
    /// Whether it couldn't start the last time.
    pub fn failed(&self) -> bool {
        self.outcome().is_file() || !self.left().is_empty()
    }
    /// The player chose it again: the next start tries it as if nothing had been.
    pub fn again(&self) {
        self.works();
        self.left().iter().for_each(|(p, ..)| drop(std::fs::remove_file(p)));
    }
    /// The program was ended from outside, by the player or as the PC was shut down: a step under way wasn't what ended it, unless it hung.
    pub fn stopped(&self) {
        self.left().iter().filter(|(_, age, _)| *age < HANGS).for_each(|(p, ..)| drop(std::fs::remove_file(p)));
    }
    /// Its folder.
    pub fn folder(&self) -> &Path {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(name: &str) -> Trials {
        let d = std::env::temp_dir().join(format!("tlg-trials-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        Trials::at(d)
    }
    /// A program that ended in the step: its note, held by nobody.
    fn dies(t: &Trials, who: &str) {
        std::fs::create_dir_all(&t.0).unwrap();
        std::fs::write(t.0.join("1.now"), who).unwrap();
    }

    #[test]
    fn a_start_that_ended_in_it_keeps_the_next_ones_out_until_it_is_chosen_again() {
        let t = at("ended");
        assert!(!t.ended("driver 1") && !t.failed());
        dies(&t, "driver 1");
        assert!(t.failed() && t.ended("driver 1") && t.ended("driver 1") && t.failed());
        // Another driver, or another version of the port, begins anew.
        assert!(!t.ended("driver 2"));
        t.again();
        assert!(!t.ended("driver 1") && !t.failed());
        dies(&t, "driver 1");
        assert!(!t.ended("driver 2") && !t.ended("driver 1"));
        std::fs::remove_dir_all(t.folder()).unwrap();
    }

    #[test]
    fn a_step_that_comes_back_leaves_nothing_and_a_refusal_is_only_told() {
        let t = at("refused");
        let now = t.begin("driver 1").unwrap();
        // (While it runs it is nobody's end, whoever looks: another program may be at it.)
        assert!(!t.ended("driver 1") && !t.failed());
        drop(now);
        assert!(!t.ended("driver 1") && std::fs::read_dir(t.folder()).unwrap().count() == 0);
        t.refused("driver 1");
        assert!(t.failed() && !t.ended("driver 1"));
        t.works();
        assert!(!t.failed());
        std::fs::remove_dir_all(t.folder()).unwrap();
    }

    #[test]
    fn a_program_ended_from_outside_is_no_end_in_it_unless_it_hung() {
        let t = at("stopped");
        dies(&t, "driver 1");
        t.stopped();
        assert!(!t.ended("driver 1"));
        dies(&t, "driver 1");
        let old = std::time::SystemTime::now() - 2 * HANGS;
        File::options().write(true).open(t.0.join("1.now")).unwrap().set_modified(old).unwrap();
        t.stopped();
        assert!(t.ended("driver 1"));
        std::fs::remove_dir_all(t.folder()).unwrap();
    }
}
