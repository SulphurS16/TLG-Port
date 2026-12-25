//! The engine's jobs. Seven threads do them (0xe4c420); each runs one by 0xe4baf0: what it calls is at +8 of the job, what it gets behind +0x30, the task it belongs to at +0.
//!
//! A frame of the game is 125 tasks (`tasks`), each of which waits for others: its main thread (0xe4a040) puts one after the other in as a job when all it waits for is done, and they put in jobs of
//! their own.

use super::patch::{base, own, rd};
use crate::spans;

own! {
    run(also): 0xe4baf0 0x0 of 36, fn(u64, u64, u32) -> u64, run;
}

const TASK: u64 = 0xe4a840;

/// Two of the threads do something of their own before each look for work (0xe4c63f), which is of no use here. The first waits until the recording thread is through with its frame: on the console
/// they share a core. Here it did nothing for nearly all of a frame. The last one takes a lock that others hold for long (the scripts' own), sets a flag, takes it back and lets go.
pub fn patch(p: &mut crate::patch::Patcher) -> Result<(), String> {
    const AT: usize = 0xe4c63f;
    // cmp eax, 7; je +0x2c; cmp eax, 1; jne: what follows is where both end.
    const WAS: [u8; 10] = [0x83, 0xF8, 0x07, 0x74, 0x2C, 0x83, 0xF8, 0x01, 0x0F, 0x85];
    const ON: usize = 0xe4c704;
    if p.image.get(AT..AT + WAS.len()) != Some(&WAS[..]) {
        return Err(format!("other code at +{AT:#x}"));
    }
    p.image[AT] = 0xE9;
    p.image[AT + 1..AT + 5].copy_from_slice(&((ON - AT - 5) as i32).to_le_bytes());
    Ok(())
}

extern "sysv64" fn run(jobs: u64, job: u64, x: u32) -> u64 {
    if !spans::on() {
        return own::run()(jobs, job, x);
    }
    // SAFETY: the engine's job. (It is given back by the time it is done.) Those of the frame's tasks all call one function, which calls the task's own.
    // (With the number of the task it belongs to.)
    let what = unsafe {
        let (f, task) = (rd::<u64>(job + 8).wrapping_sub(base()), rd::<u64>(job));
        let f = if f == TASK { rd::<u64>(rd::<u64>(task) + 0x28).wrapping_sub(base()) } else { f };
        f & 0xFFFF_FFFF | if task != 0 { (rd::<u32>(task + 0xC) as u64) << 32 } else { 0 }
    };
    let from = spans::ticks();
    let r = own::run()(jobs, job, x);
    spans::note("job", what, from, spans::ticks());
    r
}

/// The frame's tasks as the engine keeps them, in its order: name, what it calls, what it comes after. (0xe4a040 goes through them.) For development.
pub fn tasks() -> String {
    use std::fmt::Write;
    let mut s = String::new();
    // SAFETY: the engine's scheduler, its list of tasks and theirs of those they come after, which stay as they are while a place is played.
    unsafe {
        let jobs = rd::<u64>(base() + SCHEDULER);
        if jobs == 0 {
            return s;
        }
        let name = |t: u64| {
            let p = rd::<u64>(base() + NAMES + rd::<u32>(t + 0xC) as u64 * 32);
            if crate::mem::is_guest(p, 1) { crate::hle::cstr(p as *const u8).to_string() } else { format!("{p:x}") }
        };
        let (l, n) = (rd::<u64>(jobs + 0x28), rd::<u32>(jobs + 0x30));
        for i in 0..n as u64 {
            let t = rd::<u64>(l + i * 8);
            let (d, m) = (rd::<u64>(t + 0x40), rd::<u32>(t + 0x48));
            let after: Vec<String> = (0..m as u64).map(|k| rd::<u64>(d + k * 8)).filter(|x| *x != 0).map(name).collect();
            let _ = writeln!(s, "{:x}\t{}\t{:x}\t{:x}\t{}", rd::<u64>(rd::<u64>(t) + 0x28).wrapping_sub(base()), name(t), rd::<u32>(t + 0xC), rd::<u32>(t + 0x84), after.join(","));
        }
    }
    s
}
const SCHEDULER: u64 = 0x59f2b40;
const NAMES: u64 = 0x1716230;
