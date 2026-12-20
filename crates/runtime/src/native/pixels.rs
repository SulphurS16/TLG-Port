//! The pixels of the game's textures as they lie in its memory: where each level and layer is, and how they come into rows.

use super::tiling;
use crate::gpu::desc::{self, Tsharp};
use crate::gpu::resources::copy_from_guest;

pub struct Pixels {
    pub t: Tsharp,
    levels: Vec<tiling::MipLevel>,
    /// Bytes of a pixel, or of a block of 4x4.
    pub bytes: u32,
    /// Slices of a volume, else 0; how many of them share a tile.
    slices: u32,
    thick: u32,
    pub layers: u32,
}

impl Pixels {
    /// By the descriptor the engine keeps of it. `slices`: of a volume, else 0.
    pub fn of(words: &[u32; 8], mips: u32, layers: u32, slices: u32, cube: bool) -> Pixels {
        let t = Tsharp::decode(words);
        let (bytes, block) = desc::format_bytes(t.dfmt);
        let thick = if slices != 0 { tiling::thickness(t.tiling_index) } else { 1 };
        let levels = tiling::mip_levels(t.width, t.height, t.pitch, block, bytes * 8, t.tiling_index, t.pow2_pad && mips > 1, mips, if slices != 0 { slices.next_multiple_of(thick) } else { layers }, cube);
        Pixels { t, levels, bytes, slices, thick, layers }
    }

    /// Bytes from the first one to the end of the last level.
    pub fn size(&self) -> u64 {
        self.levels.last().map_or(0, |l| l.offset + l.slice_bytes * l.slices as u64)
    }

    /// Whether all of it can be read. (Volumes have one level, or thin tiles.)
    pub fn known(&self) -> bool {
        self.thick == 1 || self.t.tiling_index == 19 && self.levels.len() == 1
    }

    /// Level `mip` of `layer`, of a volume all its slices, as tight rows; `base`: where the first byte of all would lie.
    pub fn read(&self, base: u64, mip: u32, layer: u32, out: &mut [u8]) {
        let Some(l) = self.levels.get(mip as usize) else { return };
        let bpp = self.bytes * 8;
        if self.thick > 1 {
            let mut src = vec![0u8; (l.slice_bytes * l.slices as u64) as usize];
            copy_from_guest(&mut src, base + l.offset);
            return tiling::detile_thick_1d(&src, out, l.width, l.height, self.slices, l.pitch, l.pheight, bpp, self.thick);
        }
        let one = l.width as usize * l.height as usize * self.bytes as usize;
        let (first, n) = if self.slices != 0 { (0, (self.slices >> mip).max(1)) } else { (layer, 1) };
        let mut src = vec![0u8; l.slice_bytes as usize];
        for (i, to) in out.chunks_mut(one.max(1)).enumerate().take(n as usize) {
            copy_from_guest(&mut src, base + l.offset + l.slice_bytes * (first as u64 + i as u64));
            tiling::detile_slice(&src, to, l.width, l.height, l.pitch, l.pheight, bpp, l.mode);
        }
    }

    /// The level and layer that begin at this byte, and how many bytes they take (of a volume the whole level).
    pub fn at(&self, offset: u64) -> Option<(u32, u32, u64)> {
        self.levels.iter().enumerate().find_map(|(m, l)| {
            let into = offset.checked_sub(l.offset)?;
            let one = l.slice_bytes * if self.slices != 0 { l.slices as u64 } else { 1 };
            (into < l.slice_bytes * l.slices as u64 && into % one == 0).then(|| (m as u32, (into / one) as u32, one))
        })
    }

    /// For notes.
    pub fn say(&self) -> String {
        let t = &self.t;
        format!("{:#x} {}x{}x{} pitch {} format {}/{} tiles {} type {} levels {} layers {}-{}", t.base, t.width, t.height, t.depth, t.pitch, t.dfmt, t.nfmt, t.tiling_index, t.ty, self.levels.len(), t.base_array, t.last_array)
    }
}
