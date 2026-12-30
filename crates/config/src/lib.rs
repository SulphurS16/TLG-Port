//! What the port and its launcher both know: every setting with its name, its help and what it may be (`table`), as the player's files have
//! them (`values`; `settings.txt` and `input.txt` are `name = value` lines with `#` remarks, `kv`) and as the runtime works with them
//! (`settings`, `bindings`); the texts in the game's languages (`words`); where a build keeps its files (`paths`), and what an earlier
//! version left (`carry`); the game's folders and what may be wrong with them (`game`); saves and their backups (`saves`); the PC's screens
//! (`screens`); how the port ends (`exit`), and what came of DLSS's start (`trials`).
//!
//! (`table`, `values`, `words`, `exit`, `sfo` and `time` are after another port, `crates/config` there.)

pub mod bindings;
pub mod carry;
pub mod exit;
pub mod game;
pub mod kv;
pub mod paths;
pub mod saves;
pub mod screens;
pub mod settings;
pub mod sfo;
pub mod table;
pub mod time;
pub mod trials;
pub mod trophy;
pub mod values;
pub mod words;

pub use table::Here;
pub use values::Values;

/// What the game is called in the port's own windows and shortcuts.
pub const NAME: &str = "The Last Guardian";
/// The release version (workspace version).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
