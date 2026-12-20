//! Finished recordings on their way to the device. A thread of its own runs them one after another, so that the engine goes on
//! meanwhile; each has a number, from 1 on, that others can wait for.

use super::{device, log};
use parking_lot::{Condvar, Mutex};
use std::collections::VecDeque;
use std::sync::mpsc;

/// What is to happen once a recording has been handed to the device, with the number of its submission.
pub type After = Box<dyn FnOnce(u64) + Send>;

struct Job {
    tape: frame::Tape,
    after: Option<After>,
}

#[derive(Default)]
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

static SENDER: Mutex<Option<mpsc::Sender<Job>>> = Mutex::new(None);
static STATE: Mutex<State> = Mutex::new(State { sent: 0, through: 0, ran: 0, submissions: VecDeque::new(), failed: false });
static ON: Condvar = Condvar::new();

/// Starts the thread. `failed` is told why, once, should a recording not run.
pub fn start(failed: fn(u64, &str)) -> Result<(), String> {
    let (tx, rx) = mpsc::channel::<Job>();
    *SENDER.lock() = Some(tx);
    // (Threads of the game have small stacks, too small for a graphics driver.)
    std::thread::Builder::new()
        .name("native frames".into())
        .spawn(move || {
            crate::log::set_thread_name("native frames");
            crate::thread::raise_priority();
            while let Ok(j) = rx.recv() {
                let ran = device().run(j.tape);
                let n = {
                    let mut s = STATE.lock();
                    s.ran += 1;
                    match &ran {
                        Ok(n) => {
                            let number = s.ran;
                            s.submissions.push_back((number, *n));
                        }
                        Err(_) => s.failed = true,
                    }
                    ON.notify_all();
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
                STATE.lock().through = n;
                ON.notify_all();
            }
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Hands a recording over. Returns its number.
pub fn send(tape: frame::Tape, after: Option<After>) -> u64 {
    // (The numbers are in the order the thread gets them.)
    let g = SENDER.lock();
    let n = {
        let mut s = STATE.lock();
        s.sent += 1;
        s.sent
    };
    if !g.as_ref().is_some_and(|t| t.send(Job { tape, after }).is_ok()) {
        log(2, "the thread for frames is gone");
        STATE.lock().failed = true;
    }
    n
}

/// Waits until a recording has been handed to the device: its submission. None: one has failed.
pub fn ran(number: u64) -> Option<u64> {
    let mut s = STATE.lock();
    while s.ran < number && !s.failed {
        ON.wait(&mut s);
    }
    if s.failed {
        return None;
    }
    // (One no longer listed is over.)
    Some(s.submissions.iter().find(|x| x.0 == number).map_or(0, |x| x.1))
}

/// Waits until a recording is through, with what was to happen after it.
pub fn through(number: u64) {
    let mut s = STATE.lock();
    while s.through < number && !s.failed {
        ON.wait(&mut s);
    }
}

/// Waits until the device has finished a recording. False: it won't.
pub fn finished(number: u64) -> bool {
    match ran(number) {
        Some(0) => true,
        Some(n) => device().gpu.wait(n),
        None => false,
    }
}

/// Whether the device has finished a recording by now.
pub fn over(number: u64) -> bool {
    let done = device().gpu.finished();
    let mut s = STATE.lock();
    while s.submissions.front().is_some_and(|x| x.1 <= done) {
        s.submissions.pop_front();
    }
    number <= s.ran && s.submissions.front().is_none_or(|x| x.0 > number)
}
