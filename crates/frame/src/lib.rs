//! Direct3D 11's model (buffers and textures with views, states, draws, dispatches, copies, updates) for an engine that records
//! its frame on one thread.
//!
//! The engine's thread only writes a tape (`Recorder`): for each draw what it uses, whole, as places of memory and numbers in the
//! one table of resources; for everything else a step. While it does, each step is put in order by what it touches (`order`):
//! work that needn't wait for anything goes in front of the drawing under way instead of cutting it, and runs of compute work are
//! laid on levels with one stop between two of them. The finished tape (`Tape`) belongs to whoever runs it (`Device::run`): other
//! threads make the card's commands of it, in pieces, while the engine goes on with the next frame.
//!
//! Nothing here knows an engine. What a draw uses is asked of whoever draws in the terms of the programs' files (`shaders`).

mod build;
mod crew;
mod device;
mod log;
mod order;
mod profile;
mod programs;
mod recorder;
mod resource;
mod store;
mod tape;

pub use crew::Crew;
pub use device::{Device, Made, Stats, TIME_ALL, TIMED, Timed};
pub use log::{Again, Call, Dispatched, Drew, Keep, Log};
pub use programs::{Helpers, Plain, Program};
pub use recorder::{Draw, Piece, ROOMS, Recorder, TAKEN, Uses};
pub use resource::{BufferDesc, Cpu, Resource, TextureDesc, ViewKey, bind, follows};
pub use tape::{Bound, CONSTANTS, Each, KINDS, Memory, Tape, Target, Targets, VERTICES};

pub(crate) fn say(level: u8, text: &str) {
    gpu::say(level, text);
}
