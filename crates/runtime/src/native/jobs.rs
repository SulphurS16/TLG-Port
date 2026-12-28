//! The engine's jobs. Seven threads do them (0xe4c420); each runs one by 0xe4baf0: what it calls is at +8 of the job, what it gets behind +0x30, the task it belongs to at +0.
//!
//! A frame of the game is 125 tasks (`tasks`), each of which waits for others: its main thread (0xe4a040) puts one after the other in as a job when all it waits for is done, and they put in jobs of
//! their own. What the engine relies on without saying it is said here (`RULES`).

use super::patch::{base, own, rd};
use crate::spans;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

own! {
    run(also): 0xe4baf0, fn(u64, u64, u32) -> u64, run;
    frame(also): 0xe4a040, fn(u64), frame;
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

/// Tasks that have to be over before others begin, each by the function it calls.
///
/// The things of the game ask the card in every frame what is around them (the skin a hand can hold, the ground under a foot), all on one list. At the beginning of the next frame a job takes the
/// answers back (0x729b90), the tasks named first read them, and those named second ask anew. On the console the taking back is over long before anyone asks again, so nothing says that it has to be.
/// Here the answer or a free thread may be milliseconds late, most of all in the first second of a place: the new questions were then on the list the old answers are filed by, and got what was
/// found for others. The game crashed over bodies its question didn't name (0x28c193, with Trico in the place, 2026-12-26).
/// What is held up by it: a tenth of the frames, by a third of a millisecond, on a PC with much else to do.
///
/// The last one is about the flat pictures over everything. What is over the whole screen (the paintings while the game loads, the credits: 0x27a200) and the menus put them on one list without a lock, and
/// both of their tasks begin with the frame. The game ended in the credits by it, after minutes at 400 frames a second (0xd3026b, 2026-12-28). Everybody else who puts something there comes after both.
/// The first takes 2 microseconds as a rule, so it goes first.
const RULES: [(u64, u64); 10] = [
    // What is around the boy and all others; the animations, which ask for everyone. (Whom the engine finishes a frame late, it lets go on by itself.)
    (0x256850, 0xd0ded0),
    // Those about Trico's body, and those about what follows him.
    (0x24c1a0, 0xd0ded0),
    (0x252330, 0xd0ded0),
    // Trico's own asking, before and after the physics, and that of what follows him.
    (0x24c1a0, 0x24bfc0),
    (0x252330, 0x24bfc0),
    (0x24c1a0, 0x249ed0),
    (0x252330, 0x249ed0),
    (0x24c1a0, 0x251a70),
    (0x252330, 0x251a70),
    (0x25e500, 0x915320),
];
/// The engine's own function that makes a task come after another. (It leaves out what is there already. The next frame goes by it.)
const COMES_AFTER: u64 = 0xe473b0;

/// A frame of the engine's, on its main thread.
extern "sysv64" fn frame(jobs: u64) {
    static TOLD: AtomicU32 = AtomicU32::new(0);
    // SAFETY: the engine's scheduler with its list of tasks, which is this thread's.
    let n = unsafe { rd::<u32>(jobs + 0x30) };
    // (They are all made at the start. `TLG_JOBS=own` leaves the engine as it is.)
    if n != TOLD.swap(n, Relaxed) && !kept() {
        rule(jobs, n);
    }
    crate::window::hold_while_away(true);
    super::latency::begin();
    own::frame()(jobs);
}
fn rule(jobs: u64, n: u32) {
    // SAFETY: as above, and the engine's own function with two of its tasks.
    let told = unsafe {
        let l = rd::<u64>(jobs + 0x28);
        let of = |f: u64| (0..n as u64).map(|i| rd::<u64>(l + i * 8)).find(|t| rd::<u64>(rd::<u64>(*t) + 0x28).wrapping_sub(base()) == f);
        let comes_after: extern "sysv64" fn(u64, u64) = std::mem::transmute(base() + COMES_AFTER);
        RULES.iter().filter_map(|&(first, then)| of(first).zip(of(then))).map(|(first, then)| comes_after(then, first)).count()
    };
    crate::info!("jobs: {n} tasks a frame, {told} of {} rules told", RULES.len());
}
/// Whether the engine's jobs stay as they were, to compare with.
pub fn kept() -> bool {
    std::env::var("TLG_JOBS").is_ok_and(|v| v == "own")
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
