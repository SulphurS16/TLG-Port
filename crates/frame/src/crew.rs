//! A few threads that share work which must be done at once: numbered pieces, taken one after another by whoever is free, the
//! caller included.

use parking_lot::{Condvar, Mutex};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::*};

struct Work {
    /// What to do with a piece. Only called while `run` waits, which is as long as what it names lives.
    f: &'static (dyn Fn(usize) + Sync),
    count: usize,
    next: AtomicUsize,
    left: AtomicUsize,
}

#[derive(Default)]
struct Shared {
    work: Mutex<(u64, Option<Arc<Work>>)>,
    go: Condvar,
    over: Condvar,
}

/// What each thread of a crew does first, with its name (the port's side: logs, profilers).
pub static STARTED: std::sync::OnceLock<fn(&str)> = std::sync::OnceLock::new();

pub struct Crew {
    shared: Arc<Shared>,
    threads: usize,
}

impl Work {
    /// Takes pieces until there are none; true: the last one was finished here.
    fn help(&self) -> bool {
        let mut last = false;
        loop {
            let i = self.next.fetch_add(1, Relaxed);
            if i >= self.count {
                return last;
            }
            (self.f)(i);
            last = self.left.fetch_sub(1, AcqRel) == 1;
        }
    }
}

impl Crew {
    pub fn new(threads: usize) -> Crew {
        let shared = Arc::new(Shared::default());
        for i in 0..threads {
            let s = shared.clone();
            std::thread::Builder::new()
                .name(format!("crew {i}"))
                // (Programs are translated here when a frame needs one first: that takes a deep stack.)
                .stack_size(16 << 20)
                .spawn(move || {
                    if let Some(f) = STARTED.get() {
                        f(&format!("crew {i}"));
                    }
                    let mut seen = 0;
                    loop {
                        let w = {
                            let mut g = s.work.lock();
                            loop {
                                if g.0 != seen {
                                    seen = g.0;
                                    if let Some(w) = &g.1 {
                                        break w.clone();
                                    }
                                }
                                s.go.wait(&mut g);
                            }
                        };
                        if w.help() {
                            let _g = s.work.lock();
                            s.over.notify_all();
                        }
                    }
                })
                .ok();
        }
        Crew { shared, threads }
    }

    /// Does pieces 0 to `count` - 1, here and on the other threads; back when all are done.
    pub fn run(&self, count: usize, f: &(dyn Fn(usize) + Sync)) {
        if count <= 1 || self.threads == 0 {
            (0..count).for_each(f);
            return;
        }
        // SAFETY: nobody calls it after the last piece is done, and this waits for that.
        let f = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(f) };
        let w = Arc::new(Work { f, count, next: AtomicUsize::new(0), left: AtomicUsize::new(count) });
        {
            let mut g = self.shared.work.lock();
            *g = (g.0 + 1, Some(w.clone()));
        }
        if count > self.threads {
            self.shared.go.notify_all();
        } else {
            (1..count).for_each(|_| {
                self.shared.go.notify_one();
            });
        }
        w.help();
        let mut g = self.shared.work.lock();
        while w.left.load(Acquire) != 0 {
            self.shared.over.wait(&mut g);
        }
        g.1 = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_piece_once() {
        let c = Crew::new(4);
        for n in [0usize, 1, 2, 7, 1000] {
            let l: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            c.run(n, &|i| {
                l[i].fetch_add(1, Relaxed);
            });
            assert!(l.iter().all(|x| x.load(Relaxed) == 1));
        }
    }
}
