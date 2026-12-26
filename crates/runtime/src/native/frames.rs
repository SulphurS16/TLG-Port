//! Finished recordings on their way to the device. Threads of their own run them one after another, so that the engine goes on
//! meanwhile: one those that draw, one the compute work that runs beside the drawing. Each recording has a number, from 1 on and
//! with `BESIDE` for the second kind, that others can wait for.

use super::{device, log};
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::mpsc;

/// Marks the numbers of recordings that run beside the drawing: they count by themselves.
pub const BESIDE: u64 = 1 << 62;

/// What is to happen once a recording has been handed to the device, with the number of its submission.
pub type After = Box<dyn FnOnce(u64) + Send>;

/// Runs the commands of a recording several times, each time with something else before them. Returns the last submission's number.
pub type Often = Box<dyn FnOnce(&mut frame::Made) -> Result<u64, String> + Send>;

struct Job {
    tape: frame::Tape,
    often: Option<Often>,
    after: Option<After>,
    /// How many recordings beside the drawing have been handed over before this: it may use what they write.
    comes_after: u64,
}

struct State {
    sent: u64,
    /// The last one that is through, what was to happen after it included.
    through: u64,
    /// The last one handed to the device.
    ran: u64,
    /// Numbers of recordings and of the submissions they became, until those are over.
    submissions: VecDeque<(u64, u64)>,
    failed: bool,
}

/// One of the two kinds.
struct Lane {
    sender: Mutex<Option<mpsc::Sender<Job>>>,
    state: Mutex<State>,
    on: Condvar,
}

static LANES: [Lane; 2] = [const { Lane { sender: Mutex::new(None), state: Mutex::new(State { sent: 0, through: 0, ran: 0, submissions: VecDeque::new(), failed: false }), on: Condvar::new() } }; 2];

fn lane(number: u64) -> (&'static Lane, u64) {
    (&LANES[(number & BESIDE != 0) as usize], number & !BESIDE)
}

/// Starts the threads. `failed` is told why, should a recording not run.
pub fn start(failed: fn(u64, &str)) -> Result<(), String> {
    for (i, l) in LANES.iter().enumerate() {
        let (tx, rx) = mpsc::channel::<Job>();
        *l.sender.lock() = Some(tx);
        let name = ["native frames", "native beside"][i];
        // (Threads of the game have small stacks, too small for a graphics driver.)
        std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                crate::log::set_thread_name(name);
                crate::thread::raise_priority();
                while let Ok(j) = rx.recv() {
                    l.run(j, failed);
                }
            })
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

impl Lane {
    fn run(&self, j: Job, failed: fn(u64, &str)) {
        if j.comes_after != 0 {
            let _s = crate::spans::span("waits for the work beside", 0);
            ran(j.comes_after | BESIDE);
        }
        let _s = crate::spans::span("makes commands", 0);
        super::deaf();
        let ran = match j.often {
            None => device().run(j.tape),
            Some(f) => device().make(j.tape).and_then(|mut m| {
                let r = f(&mut m);
                device().forget(m);
                r
            }),
        };
        let n = {
            let mut s = self.state.lock();
            s.ran += 1;
            match &ran {
                Ok(n) => {
                    let number = s.ran;
                    s.submissions.push_back((number, *n));
                }
                Err(_) => s.failed = true,
            }
            self.on.notify_all();
            s.ran
        };
        match ran {
            Ok(s) => {
                if let Some(f) = j.after {
                    f(s);
                }
            }
            Err(e) => failed(n, &e),
        }
        self.state.lock().through = n;
        self.on.notify_all();
    }
}

/// Hands a recording over, of work beside the drawing or of drawing. Returns its number.
pub fn send(beside: bool, tape: frame::Tape, after: Option<After>) -> u64 {
    give(beside, tape, None, after)
}
/// The same for one of drawing that is run several times.
pub fn send_often(tape: frame::Tape, often: Often) -> u64 {
    give(false, tape, Some(often), None)
}
fn give(beside: bool, tape: frame::Tape, often: Option<Often>, after: Option<After>) -> u64 {
    let l = &LANES[beside as usize];
    let comes_after = if beside { 0 } else { LANES[1].state.lock().sent };
    // (The numbers are in the order the thread gets them.)
    let g = l.sender.lock();
    let n = {
        let mut s = l.state.lock();
        s.sent += 1;
        s.sent
    };
    if !g.as_ref().is_some_and(|t| t.send(Job { tape, often, after, comes_after }).is_ok()) {
        log(2, "the thread for frames is gone");
        l.state.lock().failed = true;
    }
    n | if beside { BESIDE } else { 0 }
}

/// Waits until a recording has been handed to the device: its submission, 0 if that is long over. None: one has failed.
pub fn ran(number: u64) -> Option<u64> {
    let (l, number) = lane(number);
    let mut s = l.state.lock();
    while s.ran < number && !s.failed {
        l.on.wait(&mut s);
    }
    if s.failed {
        return None;
    }
    Some(s.submissions.iter().find(|x| x.0 == number).map_or(0, |x| x.1))
}

/// Waits until a recording is through, with what was to happen after it.
pub fn through(number: u64) {
    let (l, number) = lane(number);
    let mut s = l.state.lock();
    while s.through < number && !s.failed {
        l.on.wait(&mut s);
    }
}

/// Waits until the device has finished a recording. False: it was never handed over.
pub fn finished(number: u64) -> bool {
    match ran(number) {
        Some(0) => true,
        Some(n) => {
            super::done(n);
            true
        }
        None => false,
    }
}

/// Whether the device has finished a recording by now.
pub fn over(number: u64) -> bool {
    let (l, number) = lane(number);
    let mut s = l.state.lock();
    while s.submissions.front().is_some_and(|x| device().gpu.over(x.1)) {
        s.submissions.pop_front();
    }
    number <= s.ran && s.submissions.front().is_none_or(|x| x.0 > number)
}
