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

/// What a player is told about an end (None: a good one).
pub fn said(code: u32) -> Option<&'static str> {
    Some(match code {
        FINE | AGAIN => return None,
        START => "The game couldn't start. A current graphics driver may help.",
        ARGUMENT => "The game was started in a way it doesn't know.",
        FILES => "The game's files aren't right.",
        ADDRESSES => "Another program is in the way of the game. Close overlays and try again.",
        RUNNING => "The game is already running.",
        MEMORY => "The PC ran out of memory. Close other programs and try again.",
        PROCESSOR => "This PC's processor is too old for the game.",
        CARD => "The graphics card stopped answering. A current driver may help.",
        _ => "The game stopped because of a fault.",
    })
}
