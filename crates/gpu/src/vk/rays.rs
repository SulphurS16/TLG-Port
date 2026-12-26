//! Triangles sorted for rays (`Caps::rays`): a bottom tree holds triangles, a top tree places bottom trees in the world. Programs
//! find a top tree by its address.

use super::resources::Buffer;
use super::{Commands, Garbage, Gpu, err};
use ash::vk;

/// Triangles in buffers, by their addresses.
#[derive(Clone, Copy, Debug)]
pub struct Triangles {
    /// The position of the vertex an index of 0 names: three floats. Bytes to the next one, and the highest index.
    pub vertices: u64,
    pub stride: u32,
    pub most: u32,
    /// The first index, of 32 bits each or 16; 0: the vertices as they come, three and three.
    pub indices: u64,
    pub wide: bool,
    pub triangles: u32,
    /// Nothing shines through: rays don't ask their program about them.
    pub opaque: bool,
    /// Three rows of four numbers that put them where they are (at a multiple of 16); 0: they are there already.
    pub rows: u64,
}

pub struct Tree {
    gpu: &'static Gpu,
    raw: vk::AccelerationStructureKHR,
    /// What it lies in.
    _memory: Buffer,
    pub address: u64,
    pub size: u64,
}
// SAFETY: a handle, used by whoever holds it.
unsafe impl Send for Tree {}
unsafe impl Sync for Tree {}

impl Drop for Tree {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::Tree(self.raw));
    }
}

/// What a build needs: the tree's size and that of the memory to work in (from an address that is a multiple of
/// `Caps::scratch_align`).
#[derive(Clone, Copy, Debug, Default)]
pub struct TreeSize {
    pub tree: u64,
    pub scratch: u64,
}

/// How a bottom tree is built: for many frames' rays, with room given back later (`Commands::compact`), or for this frame's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Build {
    Keep,
    Quick,
}

pub struct TreeBuild<'a> {
    pub to: &'a Tree,
    pub from: &'a [Triangles],
    pub how: Build,
    pub scratch: u64,
}

fn flags(how: Build) -> vk::BuildAccelerationStructureFlagsKHR {
    use vk::BuildAccelerationStructureFlagsKHR as F;
    match how {
        Build::Keep => F::PREFER_FAST_TRACE | F::ALLOW_COMPACTION,
        Build::Quick => F::PREFER_FAST_BUILD,
    }
}

fn geometry(t: &Triangles) -> vk::AccelerationStructureGeometryKHR<'static> {
    let data = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
        .vertex_format(vk::Format::R32G32B32_SFLOAT)
        .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: t.vertices })
        .vertex_stride(t.stride as u64)
        .max_vertex(t.most)
        .index_type(if t.indices == 0 { vk::IndexType::NONE_KHR } else if t.wide { vk::IndexType::UINT32 } else { vk::IndexType::UINT16 })
        .index_data(vk::DeviceOrHostAddressConstKHR { device_address: t.indices })
        .transform_data(vk::DeviceOrHostAddressConstKHR { device_address: t.rows });
    // (Each triangle at most once to the program: what shines through is counted.)
    let f = if t.opaque { vk::GeometryFlagsKHR::OPAQUE } else { vk::GeometryFlagsKHR::NO_DUPLICATE_ANY_HIT_INVOCATION };
    vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::TRIANGLES).geometry(vk::AccelerationStructureGeometryDataKHR { triangles: data }).flags(f)
}

fn places(address: u64) -> vk::AccelerationStructureGeometryKHR<'static> {
    let data = vk::AccelerationStructureGeometryInstancesDataKHR::default().data(vk::DeviceOrHostAddressConstKHR { device_address: address });
    vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::INSTANCES).geometry(vk::AccelerationStructureGeometryDataKHR { instances: data })
}

impl Gpu {
    fn sizes(&self, ty: vk::AccelerationStructureTypeKHR, f: vk::BuildAccelerationStructureFlagsKHR, g: &[vk::AccelerationStructureGeometryKHR], n: &[u32]) -> TreeSize {
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(ty).flags(f).mode(vk::BuildAccelerationStructureModeKHR::BUILD).geometries(g);
        let mut s = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: only descriptions are read, not what the addresses name.
        unsafe { self.trees.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, n, &mut s) };
        TreeSize { tree: s.acceleration_structure_size, scratch: s.build_scratch_size }
    }
    pub fn size_of(&self, l: &[Triangles], how: Build) -> TreeSize {
        let g: Vec<_> = l.iter().map(geometry).collect();
        let n: Vec<u32> = l.iter().map(|t| t.triangles).collect();
        self.sizes(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL, flags(how), &g, &n)
    }
    /// For a top tree of at most so many places.
    pub fn size_of_top(&self, most: u32) -> TreeSize {
        self.sizes(vk::AccelerationStructureTypeKHR::TOP_LEVEL, vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE, &[places(0)], &[most])
    }

    pub fn tree(&'static self, size: u64, top: bool) -> Result<Tree, String> {
        let memory = self.tree_buffer(size)?;
        let ty = if top { vk::AccelerationStructureTypeKHR::TOP_LEVEL } else { vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL };
        let info = vk::AccelerationStructureCreateInfoKHR::default().buffer(memory.raw).size(size).ty(ty);
        // SAFETY: plain object creation, in memory of its own.
        unsafe {
            let raw = err("tree", self.trees.create_acceleration_structure(&info, None))?;
            let address = self.trees.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(raw));
            Ok(Tree { gpu: self, raw, _memory: memory, address, size })
        }
    }
}

impl Commands {
    /// Builds bottom trees, all at once: none may use another's scratch memory. What they read and where they work must be ready
    /// (`Access::Build`).
    pub fn build(&mut self, l: &[TreeBuild]) {
        if l.is_empty() {
            return;
        }
        let g: Vec<Vec<_>> = l.iter().map(|b| b.from.iter().map(geometry).collect()).collect();
        let r: Vec<Vec<_>> = l.iter().map(|b| b.from.iter().map(|t| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(t.triangles)).collect()).collect();
        let infos: Vec<_> = l
            .iter()
            .zip(&g)
            .map(|(b, g)| {
                vk::AccelerationStructureBuildGeometryInfoKHR::default()
                    .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
                    .flags(flags(b.how))
                    .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
                    .dst_acceleration_structure(b.to.raw)
                    .geometries(g)
                    .scratch_data(vk::DeviceOrHostAddressKHR { device_address: b.scratch })
            })
            .collect();
        let ranges: Vec<&[_]> = r.iter().map(|x| &x[..]).collect();
        // SAFETY: recording; what the infos name outlives the call.
        unsafe { self.gpu().trees.cmd_build_acceleration_structures(self.raw(), &infos, &ranges) };
    }

    /// Builds a top tree from `count` places (of 64 bytes, as the interface has them) at an address.
    pub fn build_top(&mut self, to: &Tree, from: u64, count: u32, scratch: u64) {
        let g = [places(from)];
        let info = [vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .dst_acceleration_structure(to.raw)
            .geometries(&g)
            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch })];
        let r = [vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count)];
        // SAFETY: as above.
        unsafe { self.gpu().trees.cmd_build_acceleration_structures(self.raw(), &info, &[&r[..]]) };
    }

    /// Asks how small a tree built to keep can become (`Query::Size`). After its build.
    pub fn ask_size(&mut self, t: &Tree, at: u32) {
        // SAFETY: recording.
        unsafe { self.gpu().trees.cmd_write_acceleration_structures_properties(self.raw(), &[t.raw], vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, self.gpu().queries.pool(super::Query::Size), at) };
    }
    /// Copies a tree into one of that size.
    pub fn compact(&mut self, from: &Tree, to: &Tree) {
        let info = vk::CopyAccelerationStructureInfoKHR::default().src(from.raw).dst(to.raw).mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
        // SAFETY: recording.
        unsafe { self.gpu().trees.cmd_copy_acceleration_structure(self.raw(), &info) };
    }
}
