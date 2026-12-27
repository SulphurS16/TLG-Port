//! Pictures between two states of a game that are both known: where a camera, a thing or a corner is at any moment between them.
//!
//! `part` is 0 at the state before and 1 at the one now. Matrices are four rows of four, for points as rows in front of them: the first three rows are the axes, the last
//! is the place. So `mul(a, b)` does a first, then b. They are worked with in twice the precision a game keeps them in: far from the world's middle the places of a thing
//! and of the camera are large numbers that nearly cancel out.

/// The card's programs, compiled: corners, rows and particles for another moment, all as one; the places of things.
pub const MOVED: &[u8] = include_bytes!("../shaders/moved.comp.spv");
pub const PLACES: &[u8] = include_bytes!("../shaders/places.comp.spv");
/// A pass over a whole depth image, and one that gives it another's depth.
pub const WHOLE: &[u8] = include_bytes!("../shaders/depth.vert.spv");
pub const DEPTH: &[u8] = include_bytes!("../shaders/depth.frag.spv");
/// What a thing in the table of `places.comp` is: where it was, told as standing though it moves, seen by a light.
pub const STANDS: u32 = 1;
pub const STRAY: u32 = 2;
pub const LIGHT: u32 = 4;
/// Words of a thing in that table, and how many of them are its numbers (the last ones).
pub const THING: usize = 80;
pub const NUMBERS: usize = 76;
/// Where `moved.comp` finds the share for the picture itself and for the one before it.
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

/// How a direction or a way turns with somebody who looks `ahead` and turns to the left about the world's upright (its second axis), and up.
pub fn turning(ahead: [f64; 3], left: f64, up: f64) -> impl Fn([f64; 3]) -> [f64; 3] {
    // (Level, across where it looks. Straight up or down there is none, and only the turn to the left is left.)
    let long = ahead[0].hypot(ahead[2]);
    let across = if long > 1e-6 { [-ahead[2] / long, 0.0, ahead[0] / long] } else { [0.0; 3] };
    let (s, c) = up.sin_cos();
    let (sl, cl) = left.sin_cos();
    move |v| {
        let cross = [across[1] * v[2] - across[2] * v[1], across[2] * v[0] - across[0] * v[2], across[0] * v[1] - across[1] * v[0]];
        let dot: f64 = (0..3).map(|i| across[i] * v[i]).sum();
        let v: [f64; 3] = if long > 1e-6 { std::array::from_fn(|i| v[i] * c + cross[i] * s + across[i] * dot * (1.0 - c)) } else { v };
        [v[0] * cl + v[2] * sl, v[1], v[2] * cl - v[0] * sl]
    }
}

impl Camera {
    /// Where it stands.
    pub fn at(&self) -> Option<[f64; 3]> {
        inverse(&self.to_view).map(|m| [m[3][0], m[3][1], m[3][2]])
    }
    /// By what angle this one looks elsewhere than `o` (radians).
    pub fn angle(&self, o: &Camera) -> f64 {
        // (The axis it looks along lies in the third column.)
        let ahead = |c: &Camera| [0, 1, 2].map(|r| c.to_view[r][2]);
        let (a, b) = (ahead(self), ahead(o));
        let long = |v: [f64; 3]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        // (By how far their ends are apart: right for small angles too, where the cosine says nothing.)
        2.0 * (long([0, 1, 2].map(|k| a[k] / long(a).max(1e-9) - b[k] / long(b).max(1e-9))) / 2.0).clamp(0.0, 1.0).asin()
    }
    /// Which way it looks: to the left from the world's third axis on, and up, in radians.
    pub fn look(&self) -> Option<[f64; 2]> {
        let m = inverse(&self.to_view)?;
        let a = m[2];
        Some([a[0].atan2(a[2]), a[1].atan2(a[0].hypot(a[2]))])
    }
    /// The same turned about a point: to the left about the world's upright (its second axis), and up. It goes along with that by `aside` at most, and turns on the spot from there on.
    /// Its eye is never farther from the point than `off`.
    pub fn turned(&self, about: [f64; 3], left: f64, up: f64, aside: f64, off: f64) -> Option<Camera> {
        let mut m = inverse(&self.to_view)?;
        let ahead: [f64; 3] = std::array::from_fn(|c| about[c] - m[3][c]);
        let turn = turning(ahead, left, up);
        for r in 0..3 {
            let v = turn([m[r][0], m[r][1], m[r][2]]);
            m[r][..3].copy_from_slice(&v);
        }
        let from = turn(ahead);
        let way: [f64; 3] = std::array::from_fn(|i| ahead[i] - from[i]);
        let far = way.iter().map(|x| x * x).sum::<f64>().sqrt();
        let share = if far > aside { aside / far } else { 1.0 };
        for i in 0..3 {
            m[3][i] += way[i] * share;
        }
        let away: [f64; 3] = std::array::from_fn(|i| m[3][i] - about[i]);
        let is = away.iter().map(|x| x * x).sum::<f64>().sqrt();
        if is > off {
            for i in 0..3 {
                m[3][i] = about[i] + away[i] * off / is;
            }
        }
        Some(Camera { to_view: inverse(&m)?, to_picture: self.to_picture })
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
    fn turned_about_a_point() {
        // At the middle, looking along the third axis at a point three metres ahead.
        let c = Camera { to_view: ONE, to_picture: ONE };
        let about = [0.0, 0.0, 3.0];
        let look = |c: &Camera| inverse(&c.to_view).unwrap();
        // To the left and up, going along: it still looks at the point from three metres away.
        let t = look(&c.turned(about, 0.3, 0.2, 10.0, f64::MAX).unwrap());
        for i in 0..3 {
            assert!((t[3][i] + 3.0 * t[2][i] - about[i]).abs() < 1e-9);
        }
        assert!((t[2][0].atan2(t[2][2]) - 0.3).abs() < 1e-9 && (t[2][1].asin() - 0.2).abs() < 1e-9);
        // On the spot: the same look, from where it stood.
        let s = look(&c.turned(about, 0.3, 0.2, 0.0, f64::MAX).unwrap());
        assert!((0..3).all(|i| (s[2][i] - t[2][i]).abs() < 1e-9 && s[3][i].abs() < 1e-9));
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
