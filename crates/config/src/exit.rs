//! How the port ends, for whoever started it: what its program gives back. Written down in `docs/native/STARTING.md`; a number never changes its meaning, and other ports give the same ones.

pub const FINE: u32 = 0;
/// No window, or no graphics card it can use.
pub const START: u32 = 1;
/// An argument it doesn't know.
pub const ARGUMENT: u32 = 2;
/// The game's files aren't there, or aren't right (`--check-game` says what is wrong).
pub const FILES: u32 = 3;
/// The part of a program's memory the game's code needs is taken.
pub const ADDRESSES: u32 = 4;
/// It runs already.
pub const RUNNING: u32 = 5;
/// The game started itself again, as it does after its ending: the next run's process is in `last-run.txt`, and whoever started this one waits for that. (This port's own.)
pub const AGAIN: u32 = 75;
/// From here on: something stopped it while it ran. The first is a fault of the game's or the port's (`crash.txt` in the run's folder).
pub const FAULT: u32 = 0xBB01;
pub const MEMORY: u32 = 0xBB13;
pub const PROCESSOR: u32 = 0xBB14;
pub const CARD: u32 = 0xBB20;

/// It was ended from outside: with the Task Manager, with its console, or as the PC was shut down. (The first is `START` as well, which no code tells apart.)
pub fn outside(code: u32) -> bool {
    matches!(code, 1 | 0xC000_013A | 0x4001_0004)
}

/// What a player is told about an end (None: a good one). (Worded as in another port.)
pub fn said(code: u32) -> Option<&'static str> {
    Some(match code {
        FINE | AGAIN => return None,
        START => "The game needs Vulkan 1.3. Updating your graphics driver may help.",
        ARGUMENT => "The game was started the wrong way. Use the launcher.",
        FILES => "The game's files are incomplete or damaged.",
        ADDRESSES => "Another program is blocking the game. Close overlays and try again.",
        RUNNING => "The game is already running.",
        MEMORY => "Your PC ran out of memory. Close other programs and try again.",
        PROCESSOR => "Your processor is too old for the game.",
        CARD => "The graphics driver stopped responding. Updating it may help.",
        _ => "The game crashed. The logs show what happened.",
    })
}
