//! The camera a frame's scene is drawn with, as the engine hands it to its programs (`ConstantBufferNode`, slot 0 of nearly all of them): the game's own
//! camera, the scripted ones of cutscenes, whichever is in force.

use super::js::{self, Slots};
use super::patch::rd;

/// Its fields that count here, by their places: WorldToScreen, WorldToCamera, CameraToScreen, CameraPosition, CameraDirection. Matrices are for points as rows in front of them.
const TO_SCREEN: u64 = 0x10;
const TO_CAMERA: u64 = 0x50;
const TO_PICTURE: u64 = 0x90;
const POSITION: u64 = 0x150;
const DIRECTION: u64 = 0x160;

#[derive(Clone, Copy, Debug)]
pub struct View {
    pub to_screen: [[f32; 4]; 4],
    pub to_camera: [[f32; 4]; 4],
    /// From the camera to the screen.
    pub to_picture: [[f32; 4]; 4],
    pub at: [f32; 3],
    pub direction: [f32; 3],
}

impl View {
    /// From a stage's slots at one of the scene's draws. None: nothing that looks like a camera is there.
    pub fn of(s: &Slots) -> Option<View> {
        // SAFETY: a slot of one of the engine's contexts, and the contents of what is bound there, 688 bytes of them.
        let v = unsafe {
            let o: u64 = rd(s.constants);
            if o == 0 || js::Resource::of(js::Obj(o))?.width < 0x230 {
                return None;
            }
            let c = js::contents(js::Obj(o));
            View { to_screen: rd(c + TO_SCREEN), to_camera: rd(c + TO_CAMERA), to_picture: rd(c + TO_PICTURE), at: rd(c + POSITION), direction: rd(c + DIRECTION) }
        };
        let l = v.direction.iter().map(|x| x * x).sum::<f32>();
        (v.at.iter().all(|x| x.is_finite()) && (0.9..1.1).contains(&l)).then_some(v)
    }

    /// How far it went and turned since `before`: metres, degrees.
    pub fn step(&self, before: &View) -> (f32, f32) {
        let m = (0..3).map(|i| (self.at[i] - before.at[i]).powi(2)).sum::<f32>().sqrt();
        // (By the turned axes, which tell a roll too: the trace of one rotation times the other's inverse.)
        let trace: f32 = (0..3).map(|r| (0..3).map(|c| self.to_camera[r][c] * before.to_camera[r][c]).sum::<f32>()).sum();
        (m, ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees())
    }

    /// Another camera, not the same one a frame later. `turned`: by how much it turned the time before (one that is turned fast goes on so: no cut).
    pub fn cut(&self, before: &View, turned: f32) -> bool {
        let (m, d) = self.step(before);
        m > 2.0 || d > (turned * 2.5).clamp(30.0, 90.0)
    }
}

#[cfg(test)]
mod tests {
    use super::View;

    fn looking(yaw: f32, at: [f32; 3]) -> View {
        let (s, c) = yaw.to_radians().sin_cos();
        View { to_screen: [[0.0; 4]; 4], to_picture: [[0.0; 4]; 4], to_camera: [[c, 0.0, s, 0.0], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 0.0], [0.0, 0.0, 0.0, 1.0]], at, direction: [s, 0.0, c] }
    }

    #[test]
    fn steps_and_cuts() {
        let a = looking(10.0, [0.0; 3]);
        let b = looking(25.0, [0.3, 0.4, 0.0]);
        let (m, d) = b.step(&a);
        assert!((m - 0.5).abs() < 1e-5 && (d - 15.0).abs() < 0.01, "{m} {d}");
        assert!(!b.cut(&a, 0.0));
        // Turned by 40 degrees: a cut, but not for a camera that turned nearly as fast before.
        let c = looking(65.0, [0.3, 0.4, 0.0]);
        assert!(c.cut(&b, 2.0) && !c.cut(&b, 20.0));
        assert!(looking(10.0, [3.0, 0.0, 0.0]).cut(&a, 0.0));
    }
}
