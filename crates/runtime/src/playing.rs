//! Commands played by the game's own time (control command `pretend play FILE`): the same presses at the same moments of the game whatever the
//! frame rate and however long the frames take, to compare how the game goes at 30, 60 and 450 frames a second (`bytime`). From another port
//! port, `crates/runtime/src/playing.rs` there.
//!
//! A line each: the second it is due, then a command as the control file has it: `0.5 hold ls_up`, `3.2 release ls_up`, `4 pretend track 600 name`.

use parking_lot::Mutex;

struct List {
    name: String,
    /// The game's seconds since it began, and what is left, the next last.
    time: f64,
    left: Vec<(f64, String)>,
}
static LIST: Mutex<Option<List>> = Mutex::new(None);

pub fn play(file: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let mut left: Vec<(f64, String)> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| l.split_once(char::is_whitespace).and_then(|(t, c)| Some((t.parse().ok()?, c.trim().to_string()))))
        .collect();
    left.sort_by(|a, b| b.0.total_cmp(&a.0));
    let name = std::path::Path::new(file).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    crate::info!("playing {name}: {} commands over {:.1} s of the game's time", left.len(), left.first().map_or(0.0, |l| l.0));
    *LIST.lock() = Some(List { name, time: 0.0, left });
    crate::bytime::wake();
    Ok(())
}

/// Before each frame: what is due by now. `last`: how far the last one went.
pub fn frame(last: f32) {
    let mut due = Vec::new();
    {
        let mut g = LIST.lock();
        let Some(l) = g.as_mut() else { return };
        l.time += last as f64;
        while l.left.last().is_some_and(|x| x.0 <= l.time + 1e-6) {
            due.extend(l.left.pop().map(|x| x.1));
        }
        if l.left.is_empty() {
            crate::info!("playing {}: done after {:.2} s of the game's time", l.name, l.time);
            *g = None;
        }
    }
    due.iter().for_each(|c| crate::run_line(c));
}
