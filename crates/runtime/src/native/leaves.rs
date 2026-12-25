//! Leaves, plants and pieces of cloth of the places (`VertexCluster`): what the game writes for each of their clusters every frame, 13,000 to 22,000 of them, and hands to
//! the card whole, 5 MB of it. The game's own loop (0xd7d7fb in 0xd7d260) reads what holds for the whole plant again for each. Ours looks whether anything of a plant has
//! changed at all, which it does only where a plant stands on something that moves, writes what has, together with how much of it this frame takes (`shares`), and says which parts
//! the card has to be given (`changed`).

use super::patch::{instead, rd};
use crate::shares::{Goes, length, of};
use parking_lot::Mutex;

/// A cluster as the programs on the card have it. They read its first twelve numbers, which are those the game writes.
const SIZE: u64 = 0x70;
type Cluster = [[f32; 4]; 3];

/// What the card has.
struct State {
    /// The engine's array, where its elements lie and how many they are; another one is new to the card as a whole.
    array: u64,
    /// The number of the buffer they were given to.
    to: u64,
    from: u64,
    count: u32,
    whole: bool,
    /// By the first of a plant's clusters: a sum of all they were worked out from.
    sums: Vec<u64>,
    clusters: Vec<Cluster>,
    /// Those that have changed since it was given them, from which to which.
    parts: Vec<(u32, u32)>,
    /// How long a frame counts, for the shares: taken anew only when it is something else by this much. (They are the plant's numbers too: each change is one of all plants.)
    length: f32,
}
const ANEW: f32 = 0.03;
static STATE: Mutex<State> = Mutex::new(State { array: 0, to: 0, from: 0, count: 0, whole: true, sums: Vec::new(), clusters: Vec::new(), parts: Vec::new(), length: 1.0 });

/// A plant's numbers as its clusters get them.
unsafe fn ways(plant: u64, scale: f32, k: f32) -> [[f32; 4]; 2] {
    // SAFETY: the caller's.
    unsafe {
        let own = rd::<u64>(plant + 0x108);
        let number = |at: u64| rd::<f32>(own + at);
        let part = |at: u64| of(number(at), Goes::Takes, k);
        // How they follow the wind and what pushes them, how they come and go; whether they are seen at all.
        let seen = if rd::<f32>(plant + 0x64) > 0.0 { number(0x3c) } else { 0.0 };
        [[part(0x24), part(0x28), seen, number(0x2c)], [part(0x60), part(0x64), number(0x70), scale * number(0x68)]]
    }
}

/// The clusters of `plant`: `count` of them to `out`, whose nodes are counted from `first` on. (All in the game's memory.)
extern "sysv64" fn clusters(plant: u64, count: i32, out: u64, scale: u32, first: u32, manager: u64) {
    let count = count.max(0) as u32;
    let mut g = STATE.lock();
    let s = &mut *g;
    // SAFETY: the plant, its manager and what they name, which the game's function has just used itself; `out` has room for them all, as it has seen to.
    unsafe {
        let array = rd::<u64>(manager + 0x80);
        let (from, all) = (rd::<u64>(array + 0x50), rd::<u32>(array + 0x48));
        // (Of another kind it is memory of the card's: written each time.)
        let ours = matches!(rd::<u32>(array + 0x40), 1 | 2) && out >= from && (out - from) % SIZE == 0;
        let at = (out.wrapping_sub(from) / SIZE) as usize;
        let ours = ours && at + count as usize <= all as usize;
        if ours && (s.array, s.from, s.count) != (array, from, all) {
            (s.array, s.from, s.count, s.whole) = (array, from, all, true);
            s.sums.clear();
            s.sums.resize(all as usize, 0);
            s.clusters.clear();
            s.clusters.resize(all as usize, [[f32::NAN; 4]; 3]);
            s.parts.clear();
        }
        let k = length();
        if (k / s.length - 1.0).abs() > ANEW {
            s.length = k;
        }
        let scale = scale as f32;
        let ways = ways(plant, scale, s.length);
        let there = if rd::<u32>(plant + 0x54) & 8 == 0 { 1.0f32 } else { 0.0 };
        let (places, nodes, node_count) = (rd::<u64>(plant + 0x110), rd::<u64>(plant + 0x128), rd::<u32>(plant + 0x130));
        let node = |n: u32| rd::<[[f32; 4]; 4]>(rd::<u64>(nodes + 8 * n as u64) + 0x70);
        if ours && count != 0 {
            let mut sum = Sum(0x9E37_79B9_7F4A_7C15);
            [plant, places, count as u64 | (first as u64) << 32, scale.to_bits() as u64 | (there.to_bits() as u64) << 32, node_count as u64].iter().for_each(|v| sum.add(*v));
            ways.iter().for_each(|r| sum.row(r));
            (0..node_count).for_each(|n| node(n).iter().for_each(|r| sum.row(r)));
            let sum = sum.0 | 1;
            if s.sums[at] == sum {
                return;
            }
            // (What was noted for others that had some of these places counts no longer.)
            s.sums[at..at + count as usize].fill(0);
            s.sums[at] = sum;
        }
        let mut out = out;
        let mut to = at;
        let (mut last, mut m) = (u32::MAX, [[0.0f32; 4]; 4]);
        for i in 0..count as u64 {
            let p = rd::<[f32; 4]>(places + 16 * i);
            let n = p[3] as i32 as u32;
            if n >= node_count {
                continue;
            }
            if n != last {
                (last, m) = (n, node(n));
            }
            let (x, y, z) = (scale * p[0], scale * p[1], scale * p[2]);
            let mut place: [f32; 4] = std::array::from_fn(|j| (x * m[0][j] + m[3][j] + (y * m[1][j] + z * m[2][j])) * there);
            place[3] = n.wrapping_add(first) as i32 as f32;
            let c: Cluster = [place, ways[0], ways[1]];
            if !ours || s.clusters[to].map(|r| r.map(f32::to_bits)) != c.map(|r| r.map(f32::to_bits)) {
                (out as *mut Cluster).write_unaligned(c);
                if ours {
                    s.clusters[to] = c;
                    match s.parts.last_mut() {
                        Some(l) if to as u32 >= l.0 && to as u32 <= l.1 + NEAR => l.1 = to as u32 + 1,
                        _ => s.parts.push((to as u32, to as u32 + 1)),
                    }
                }
            }
            out += SIZE;
            to += 1;
        }
    }
}
/// As many unchanged clusters between two that have changed are given to the card along with them.
const NEAR: u32 = 16;
/// With more parts than this they are given as fewer longer ones.
const PARTS: usize = 64;

/// The array goes to the card, into the buffer with number `to`: which of its bytes (first, how many) have changed since it did last. None: all of them, or nobody knows.
pub fn changed(array: u64, count: u32, to: u64) -> Option<Vec<(u32, u32)>> {
    let mut g = STATE.lock();
    // SAFETY: the engine's array.
    if g.array != array || g.count != count || g.from != unsafe { rd::<u64>(array + 0x50) } {
        return None;
    }
    let mut l = std::mem::take(&mut g.parts);
    let another = std::mem::replace(&mut g.to, to) != to;
    if std::mem::take(&mut g.whole) || another {
        return None;
    }
    l.sort_unstable();
    let mut near = NEAR;
    loop {
        l.dedup_by(|b, a| {
            let joins = b.0 <= a.1 + near;
            if joins {
                a.1 = a.1.max(b.1);
            }
            joins
        });
        if l.len() <= PARTS {
            break;
        }
        near *= 4;
    }
    Some(l.into_iter().map(|(a, b)| (a * SIZE as u32, (b - a) * SIZE as u32)).collect())
}

/// A quick sum, number by number.
struct Sum(u64);
impl Sum {
    #[inline]
    fn add(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(0xFF51_AFD7_ED55_8CCD).rotate_left(31);
    }
    #[inline]
    fn row(&mut self, r: &[f32; 4]) {
        self.add(r[0].to_bits() as u64 | (r[1].to_bits() as u64) << 32);
        self.add(r[2].to_bits() as u64 | (r[3].to_bits() as u64) << 32);
    }
}

pub fn patch(p: &mut crate::patch::Patcher) {
    let done = instead(p, 0xd7d7fb, 0x0, 0xd7dbe4, |a, on| {
        use iced_x86::code_asm::*;
        // (What the game's function holds there: the plant in r14, how many in r13, where to in rcx, the scale in r8, the first node in r9, the manager on the stack. It takes up
        // all else anew behind the loop, and its own registers are kept by ours.)
        a.vzeroupper()?;
        a.mov(rdi, r14)?;
        a.mov(esi, r13d)?;
        a.mov(rdx, rcx)?;
        a.mov(ecx, r8d)?;
        a.mov(r8d, r9d)?;
        a.mov(r9, qword_ptr(rsp + 0x48))?;
        a.mov(rax, clusters as *const () as usize as u64)?;
        a.call(rax)?;
        a.jmp(on)
    });
    if let Err(e) = done {
        crate::warn!("native: leaves: {e}; the game's own loop stays");
    }
}
