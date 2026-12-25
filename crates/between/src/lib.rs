//! Pictures between two states of a game that are both known: where a camera, a thing or a corner is at any moment between them.
//!
//! `part` is 0 at the state before and 1 at the one now. Matrices are four rows of four, for points as rows in front of them: the first three rows are the axes, the last
//! is the place. So `mul(a, b)` does a first, then b. They are worked with in twice the precision a game keeps them in: far from the world's middle the places of a thing
//! and of the camera are large numbers that nearly cancel out.

/// The card's programs, compiled: corners, rows and particles for another moment; the places of things.
pub const CORNERS: &[u8] = include_bytes!("../shaders/corners.comp.spv");
pub const PLACES: &[u8] = include_bytes!("../shaders/places.comp.spv");
/// What a thing in the table of `places.comp` is: where it was, told as standing though it moves, seen by a light.
pub const STANDS: u32 = 1;
pub const STRAY: u32 = 2;
pub const LIGHT: u32 = 4;
/// Words of a thing in that table, and how many of them are its numbers (the last ones).
pub const THING: usize = 80;
pub const NUMBERS: usize = 76;
/// Where `corners.comp` finds the share for the picture itself and for the one before it.
pub const PART: u32 = 0;
pub const OLD: u32 = 1;

pub type M4 = [[f64; 4]; 4];
type M3 = [[f64; 3]; 3];

pub const ONE: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

pub fn wide(m: &[[f32; 4]; 4]) -> M4 {
    m.map(|r| r.map(|x| x as f64))
}

pub fn mul(a: &M4, b: &M4) -> M4 {
    std::array::from_fn(|r| std::array::from_fn(|c| a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c] + a[r][3] * b[3][c]))
}

/// Back from any matrix. None: there is no way back.
pub fn inverse(m: &M4) -> Option<M4> {
    // (Gauss and Jordan, with the largest number of what is left first.)
    let mut a: [[f64; 8]; 4] = std::array::from_fn(|r| std::array::from_fn(|c| if c < 4 { m[r][c] } else { (c - 4 == r) as u32 as f64 }));
    for i in 0..4 {
        let p = (i..4).max_by(|x, y| a[*x][i].abs().total_cmp(&a[*y][i].abs()))?;
        if a[p][i].abs() < 1e-30 || !a[p][i].is_finite() {
            return None;
        }
        a.swap(i, p);
        let d = a[i][i];
        a[i].iter_mut().for_each(|x| *x /= d);
        for r in 0..4 {
            if r != i {
                let f = a[r][i];
                let row = a[i];
                a[r].iter_mut().zip(row).for_each(|(x, y)| *x -= f * y);
            }
        }
    }
    Some(std::array::from_fn(|r| std::array::from_fn(|c| a[r][c + 4])))
}

fn axes(m: &M4) -> M3 {
    std::array::from_fn(|r| std::array::from_fn(|c| m[r][c]))
}
fn mul3(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}
fn inverse3(m: &M3) -> Option<M3> {
    let co: M3 = std::array::from_fn(|r| std::array::from_fn(|c| m[(r + 1) % 3][(c + 1) % 3] * m[(r + 2) % 3][(c + 2) % 3] - m[(r + 1) % 3][(c + 2) % 3] * m[(r + 2) % 3][(c + 1) % 3]));
    let d: f64 = (0..3).map(|c| m[0][c] * co[0][c]).sum();
    (d.abs() > 1e-18).then(|| std::array::from_fn(|r| std::array::from_fn(|c| co[c][r] / d)))
}

/// Where a thing is between two places: its turn about its own axis, as one, the place on the way. What grows or bends goes evenly number by number.
pub fn between(before: &M4, now: &M4, part: f64) -> M4 {
    if before == now || part == 1.0 {
        return *now;
    }
    if part == 0.0 {
        return *before;
    }
    let mut out: M4 = std::array::from_fn(|r| std::array::from_fn(|c| before[r][c] + (now[r][c] - before[r][c]) * part));
    let (a, b) = (axes(before), axes(now));
    // (now = before x turn, as rows.)
    if let Some(t) = inverse3(&a).map(|i| mul3(&i, &b)) {
        let even = (0..3).all(|r| (0..3).all(|c| ((0..3).map(|k| t[r][k] * t[c][k]).sum::<f64>() - (r == c) as u32 as f64).abs() < 0.02));
        let angle = ((t[0][0] + t[1][1] + t[2][2] - 1.0) / 2.0).clamp(-1.0, 1.0).acos();
        if even && angle < 2.8 {
            // The axis, as long as the angle's sine, twice; for rows: t = 1 + sin K + (1 - cos) K².
            let w = [t[1][2] - t[2][1], t[2][0] - t[0][2], t[0][1] - t[1][0]];
            let long = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if long > 1e-9 {
                let u = w.map(|x| x / long);
                let (s, c) = (angle * part).sin_cos();
                let k: M3 = [[0.0, u[2], -u[1]], [-u[2], 0.0, u[0]], [u[1], -u[0], 0.0]];
                let kk = mul3(&k, &k);
                let turn: M3 = std::array::from_fn(|r| std::array::from_fn(|i| (r == i) as u32 as f64 + s * k[r][i] + (1.0 - c) * kk[r][i]));
                let m = mul3(&a, &turn);
                for r in 0..3 {
                    out[r][..3].copy_from_slice(&m[r]);
                }
            }
        }
    }
    out
}

/// How far a thing's place went.
pub fn went(before: &M4, now: &M4) -> f64 {
    (0..3).map(|c| (now[3][c] - before[3][c]).powi(2)).sum::<f64>().sqrt()
}

/// A camera: from the world to its view, and from its view to the picture.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub to_view: M4,
    pub to_picture: M4,
}

impl Camera {
    /// From the world to the picture.
    pub fn whole(&self) -> M4 {
        mul(&self.to_view, &self.to_picture)
    }
    /// The same with the whole picture shifted, in its own units (from -1 to 1 across and up).
    pub fn shifted(mut self, by: (f64, f64)) -> Camera {
        for r in &mut self.to_picture {
            r[0] += r[3] * by.0;
            r[1] += r[3] * by.1;
        }
        self
    }
    /// Between two: it stands on the way from one place to the other and turns as a thing does.
    pub fn between(before: &Camera, now: &Camera, part: f64) -> Option<Camera> {
        if part == 1.0 {
            return Some(*now);
        }
        if part == 0.0 {
            return Some(*before);
        }
        let to_view = inverse(&between(&inverse(&before.to_view)?, &inverse(&now.to_view)?, part))?;
        // (How wide it looks may change too.)
        let to_picture = std::array::from_fn(|r| std::array::from_fn(|c| before.to_picture[r][c] + (now.to_picture[r][c] - before.to_picture[r][c]) * part));
        Some(Camera { to_view, to_picture })
    }
}

/// What the card's programs are told of a moment (`moment.glsl`): where it is between the frame before and this one, where the picture before it was, how far something may go in
/// a frame, its camera.
pub fn numbers(part: f64, old: f64, far: f64, eye: &Camera) -> Option<[f32; 64]> {
    let from = inverse(&eye.to_view)?;
    let mut view = eye.to_view;
    view[3] = [0.0, 0.0, 0.0, 1.0];
    let whole = mul(&view, &eye.to_picture);
    let mut n = [0f32; 64];
    (n[0], n[1], n[2]) = (part as f32, old as f32, (far * far) as f32);
    for c in 0..3 {
        let at = from[3][c] as f32;
        (n[4 + c], n[8 + c]) = (at, (from[3][c] - at as f64) as f32);
    }
    for (to, m) in [(12, &whole), (28, &view)] {
        for r in 0..4 {
            for c in 0..4 {
                n[to + 4 * r + c] = m[r][c] as f32;
            }
        }
    }
    Some(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turned(axis: usize, angle: f64, at: [f64; 3], scale: f64) -> M4 {
        let (s, c) = angle.sin_cos();
        let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
        let mut m = ONE;
        (m[i][i], m[i][j], m[j][i], m[j][j]) = (c, s, -s, c);
        for r in m.iter_mut().take(3) {
            r.iter_mut().for_each(|x| *x *= scale);
        }
        m[3] = [at[0], at[1], at[2], 1.0];
        m
    }
    fn near(a: &M4, b: &M4, by: f64) -> bool {
        a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| (x - y).abs() < by)
    }

    #[test]
    fn turns_go_evenly() {
        for axis in 0..3 {
            let (a, b) = (turned(axis, 0.3, [1.0, 2.0, 3.0], 1.5), turned(axis, 0.7, [3.0, 2.0, 1.0], 1.5));
            assert!(near(&between(&a, &b, 0.25), &turned(axis, 0.4, [1.5, 2.0, 2.5], 1.5), 1e-9));
            assert_eq!(between(&a, &b, 1.0), b);
            assert_eq!(between(&a, &b, 0.0), a);
        }
    }

    #[test]
    fn what_grows_goes_number_by_number() {
        let (a, b) = (turned(1, 0.0, [0.0; 3], 1.0), turned(1, 0.0, [0.0; 3], 2.0));
        assert!(near(&between(&a, &b, 0.5), &turned(1, 0.0, [0.0; 3], 1.5), 1e-9));
    }

    #[test]
    fn back_from_a_picture() {
        let picture: M4 = [[1.2, 0.0, 0.0, 0.0], [0.0, 2.1, 0.0, 0.0], [0.0, 0.0, 1.0001, 1.0], [0.0, 0.0, -0.1, 0.0]];
        let c = |t: f64| Camera { to_view: inverse(&turned(1, 0.2 + 0.4 * t, [10.0 * t, 1.0, -5.0], 1.0)).unwrap(), to_picture: picture };
        let half = Camera::between(&c(0.0), &c(1.0), 0.5).unwrap();
        assert!(near(&half.to_view, &c(0.5).to_view, 1e-9));
        let w = half.whole();
        assert!(near(&mul(&w, &inverse(&w).unwrap()), &ONE, 1e-9));
    }
}
