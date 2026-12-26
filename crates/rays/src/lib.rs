//! Occlusion and shadows by rays, from the triangles an engine draws anyway. (From another port, `crates/rays`, its commit bf42977, which has it from their another port;
//! the owner's own work. Here fitted to frames that may be run several times, for pictures between.)
//!
//! * `Scene` keeps the triangles sorted for rays (trees, `gpu::Tree`): a mesh that stays as it is within itself once (`Model`), however often it stands somewhere; what moves within itself (skin, cloth) anew for
//!   each picture. All of it on the device: corners, indices and matrices are read where the engine's own programs read them, by address.
//! * `Light` sends the rays, puts successive pictures together, evens out what is left and puts the result into images of the engine's. How a picture is seen is read on the device too, since a picture
//!   between two frames has another camera.
//!
//! What is drawn, what belongs together and where the results go is the caller's to say; nothing here knows an engine.

mod light;
mod scene;

pub use light::{Kind, Light, Seen, Times, Want};
pub use scene::{Built, Caster, Joined, Mesh, Model, Scene};

fn program(gpu: &'static gpu::Gpu, b: &[u8]) -> Result<gpu::Pipeline, String> {
    gpu.compute(&module(gpu, b)?, 0)
}
fn module(gpu: &'static gpu::Gpu, b: &[u8]) -> Result<gpu::Module, String> {
    let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    gpu.module(&w)
}
/// An address as two words.
pub fn two(a: u64) -> [u32; 2] {
    [a as u32, (a >> 32) as u32]
}

/// Memory the processor writes for one recording, taken again once the device is past it. (Recordings are made and handed over one after another, by one thread.)
struct Uploads {
    gpu: &'static gpu::Gpu,
    /// The submission it is used by, at most (0: none).
    made: Vec<(u64, gpu::Buffer)>,
    /// Those taken for the recording at hand.
    now: Vec<gpu::Buffer>,
}
impl Uploads {
    fn new(gpu: &'static gpu::Gpu) -> Uploads {
        Uploads { gpu, made: Vec::new(), now: Vec::new() }
    }
    /// What is taken from now on is for another recording: the last one has been handed over, or goes with this one.
    fn turn(&mut self) {
        let last = self.gpu.next_submission() + 1;
        self.made.extend(self.now.drain(..).map(|b| (last, b)));
    }
    /// The bytes, where programs find them (at a multiple of 256).
    fn put(&mut self, bytes: &[u8]) -> Result<u64, String> {
        let (need, done) = (bytes.len() as u64 + 256, self.gpu.finished());
        let b = match self.made.iter().position(|b| b.0 <= done && b.1.size >= need) {
            Some(i) => self.made.swap_remove(i).1,
            None => {
                self.made.retain(|b| b.0 > done);
                self.gpu.upload_buffer(need.next_power_of_two().max(65536))?
            }
        };
        let at = b.address.next_multiple_of(256) - b.address;
        // SAFETY: nobody else writes it, and it has room for as much.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.ptr().add(at as usize), bytes.len()) };
        let a = b.address + at;
        self.now.push(b);
        Ok(a)
    }
    fn words(&mut self, w: &[u32]) -> Result<u64, String> {
        // SAFETY: plain numbers, looked at as bytes.
        self.put(unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 4) })
    }
    fn longs(&mut self, w: &[[u64; 2]]) -> Result<u64, String> {
        // SAFETY: as above.
        self.put(unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len() * 16) })
    }
}
