//! Images, buffers, views, samplers, and the one table of descriptors every program indexes.

use super::memory::{Kind, Memory, Thing};
use super::{Garbage, Gpu, err};
use crate::gpu_log;
use crate::{Compare, Filter, Format, FormatClass, ImageDesc, ImageKind, SAMPLER_PLACES, SamplerDesc, ViewDesc, ViewKind, Wrap, usage};
use ash::vk;
use parking_lot::Mutex;
use std::collections::{HashMap, HashSet};

/// Vulkan's format of each DXGI number.
#[rustfmt::skip]
pub(crate) fn vk_format(f: Format) -> vk::Format {
    use vk::Format as V;
    match f.0 {
        1 | 2 => V::R32G32B32A32_SFLOAT, 3 => V::R32G32B32A32_UINT, 4 => V::R32G32B32A32_SINT,
        5 | 6 => V::R32G32B32_SFLOAT, 7 => V::R32G32B32_UINT, 8 => V::R32G32B32_SINT,
        9 | 10 => V::R16G16B16A16_SFLOAT, 11 => V::R16G16B16A16_UNORM, 12 => V::R16G16B16A16_UINT, 13 => V::R16G16B16A16_SNORM, 14 => V::R16G16B16A16_SINT,
        15 | 16 => V::R32G32_SFLOAT, 17 => V::R32G32_UINT, 18 => V::R32G32_SINT,
        19..=22 | 44..=47 => V::D32_SFLOAT_S8_UINT,
        23 | 24 => V::A2B10G10R10_UNORM_PACK32, 25 => V::A2B10G10R10_UINT_PACK32, 26 => V::B10G11R11_UFLOAT_PACK32,
        27 | 28 => V::R8G8B8A8_UNORM, 29 => V::R8G8B8A8_SRGB, 30 => V::R8G8B8A8_UINT, 31 => V::R8G8B8A8_SNORM, 32 => V::R8G8B8A8_SINT,
        33 | 34 => V::R16G16_SFLOAT, 35 => V::R16G16_UNORM, 36 => V::R16G16_UINT, 37 => V::R16G16_SNORM, 38 => V::R16G16_SINT,
        39 | 41 => V::R32_SFLOAT, 40 => V::D32_SFLOAT, 42 => V::R32_UINT, 43 => V::R32_SINT,
        48 | 49 => V::R8G8_UNORM, 50 => V::R8G8_UINT, 51 => V::R8G8_SNORM, 52 => V::R8G8_SINT,
        53 | 56 => V::R16_UNORM, 54 => V::R16_SFLOAT, 55 => V::D16_UNORM, 57 => V::R16_UINT, 58 => V::R16_SNORM, 59 => V::R16_SINT,
        60 | 61 | 65 => V::R8_UNORM, 62 => V::R8_UINT, 63 => V::R8_SNORM, 64 => V::R8_SINT,
        67 => V::E5B9G9R9_UFLOAT_PACK32,
        70 | 71 => V::BC1_RGBA_UNORM_BLOCK, 72 => V::BC1_RGBA_SRGB_BLOCK, 73 | 74 => V::BC2_UNORM_BLOCK, 75 => V::BC2_SRGB_BLOCK,
        76 | 77 => V::BC3_UNORM_BLOCK, 78 => V::BC3_SRGB_BLOCK, 79 | 80 => V::BC4_UNORM_BLOCK, 81 => V::BC4_SNORM_BLOCK,
        82 | 83 => V::BC5_UNORM_BLOCK, 84 => V::BC5_SNORM_BLOCK, 85 => V::R5G6B5_UNORM_PACK16, 86 => V::A1R5G5B5_UNORM_PACK16,
        87 | 88 | 90 | 92 => V::B8G8R8A8_UNORM, 91 | 93 => V::B8G8R8A8_SRGB,
        94 | 95 => V::BC6H_UFLOAT_BLOCK, 96 => V::BC6H_SFLOAT_BLOCK, 97 | 98 => V::BC7_UNORM_BLOCK, 99 => V::BC7_SRGB_BLOCK,
        _ => V::UNDEFINED,
    }
}

pub struct Image {
    gpu: &'static Gpu,
    pub(crate) raw: vk::Image,
    memory: Memory,
    pub desc: ImageDesc,
    /// The format it was made with.
    pub(crate) format: vk::Format,
    pub(crate) aspect: vk::ImageAspectFlags,
}

impl Image {
    /// For the vendors' libraries (`Gpu::raw`): the image, its format, and what it was made to be used for.
    pub fn raw(&self) -> (vk::Image, vk::Format, vk::ImageUsageFlags) {
        let mut u = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        for (bit, flag) in [(usage::SAMPLED, vk::ImageUsageFlags::SAMPLED), (usage::STORAGE, vk::ImageUsageFlags::STORAGE), (usage::COLOR, vk::ImageUsageFlags::COLOR_ATTACHMENT), (usage::DEPTH, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)] {
            if self.desc.usage & bit != 0 {
                u |= flag;
            }
        }
        (self.raw, self.format, u)
    }
    /// Whether it was made for views of this format too.
    fn sees(&self, f: Format) -> bool {
        let (a, b) = (self.desc.format.color(), f.color());
        a == b || self.desc.format.is_typeless() && a.family() == b.family() || a.srgb_twins().is_some_and(|p| b == p.0 || b == p.1)
    }
}

/// A view of an image, with its places in the table (0xFFFF: none).
pub struct View {
    gpu: &'static Gpu,
    pub(crate) raw: vk::ImageView,
    pub sampled: u32,
    pub storage: u32,
    pub desc: ViewDesc,
}

pub struct Buffer {
    gpu: &'static Gpu,
    pub(crate) raw: vk::Buffer,
    memory: Memory,
    pub size: u64,
    /// Its place in the table's storage buffers (whole buffer).
    pub index: u32,
    /// Where it lies, for programs and builds that read it by address; 0 without `Caps::rays`.
    pub address: u64,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

/// A buffer, or part of one, seen as texels of a format, with its places in the table (u32::MAX: none).
pub struct Texels {
    gpu: &'static Gpu,
    raw: vk::BufferView,
    pub read: u32,
    pub write: u32,
}

impl Buffer {
    /// It lies in the card's own memory.
    pub fn on_card(&self) -> bool {
        self.memory.card
    }
}

impl Drop for Texels {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::Texels(self.raw, self.read, self.write));
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::Image(self.raw, self.memory));
    }
}
impl Drop for View {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::View(self.raw, self.sampled, self.storage));
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::Buffer(self.raw, self.memory, self.index, self.address));
    }
}

impl Image {
    /// An image owned by something else (a swapchain).
    pub(crate) fn borrowed(gpu: &'static Gpu, raw: vk::Image, desc: ImageDesc, format: vk::Format) -> Image {
        Image { gpu, raw, memory: Memory::NONE, desc, format, aspect: vk::ImageAspectFlags::COLOR }
    }
    pub fn bytes(&self) -> u64 {
        self.memory.size
    }
}

impl View {
    /// For the vendors' libraries.
    pub fn raw(&self) -> vk::ImageView {
        self.raw
    }
}

impl Buffer {
    /// The processor's view of it; null for device memory.
    pub fn ptr(&self) -> *mut u8 {
        self.memory.ptr
    }
}

/// Places in the table: images by number, the first ones standing for nothing.
pub(crate) const NULLS: u32 = 4;
const MAX_IMAGES: u32 = 65535;
/// How many steps finer a sampler can be, where the device has room for as many.
const FINER: u32 = 31;
const MAX_STORAGE: u32 = 16384;
const MAX_BUFFERS: u32 = 65535;
const MAX_TEXELS: u32 = 65535;
const MAX_WRITTEN_TEXELS: u32 = 16384;

struct Places {
    next: u32,
    max: u32,
    free: Vec<u32>,
}

impl Places {
    fn take(&mut self) -> Option<u32> {
        self.free.pop().or_else(|| {
            (self.next < self.max).then(|| {
                self.next += 1;
                self.next - 1
            })
        })
    }
}

pub(crate) struct Table {
    pub layout: vk::DescriptorSetLayout,
    pub set: vk::DescriptorSet,
    images: Mutex<Places>,
    storage: Mutex<Places>,
    buffers: Mutex<Places>,
    texels: Mutex<Places>,
    written_texels: Mutex<Places>,
    samplers: Mutex<Samplers>,
    /// How many steps finer there is room for.
    steps: u32,
}

#[derive(Default)]
struct Samplers {
    next: u32,
    known: HashMap<SamplerDesc, u32>,
    /// The finer ones that are made, by their numbers, and by how much new ones are to be had finer as well.
    finer: HashSet<u32>,
    now: u32,
}

impl Table {
    /// `samplers`: how many a set may have. `unused`: places nobody uses may be written while the device works with others.
    pub fn new(dev: &ash::Device, samplers: u32, unused: bool) -> Result<Table, String> {
        let steps = (samplers / SAMPLER_PLACES).saturating_sub(1).min(FINER);
        let kinds = [(vk::DescriptorType::SAMPLED_IMAGE, MAX_IMAGES), (vk::DescriptorType::SAMPLER, SAMPLER_PLACES * (steps + 1)), (vk::DescriptorType::STORAGE_IMAGE, MAX_STORAGE), (vk::DescriptorType::STORAGE_BUFFER, MAX_BUFFERS), (vk::DescriptorType::UNIFORM_TEXEL_BUFFER, MAX_TEXELS), (vk::DescriptorType::STORAGE_TEXEL_BUFFER, MAX_WRITTEN_TEXELS)];
        let binds: Vec<_> = kinds.iter().enumerate().map(|(i, k)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(k.0).descriptor_count(k.1).stage_flags(vk::ShaderStageFlags::ALL)).collect();
        let f = vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND | if unused { vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING } else { vk::DescriptorBindingFlags::empty() };
        let flags = [f; 6];
        let mut bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        // SAFETY: plain object creation.
        unsafe {
            let layout = err("table layout", dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds).flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL).push_next(&mut bf), None))?;
            let sizes: Vec<_> = kinds.iter().map(|k| vk::DescriptorPoolSize { ty: k.0, descriptor_count: k.1 }).collect();
            let pool = err("table pool", dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes).flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND), None))?;
            let layouts = [layout];
            let set = err("table", dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)))?[0];
            let places = |max: u32| Mutex::new(Places { next: 0, max, free: Vec::new() });
            Ok(Table { layout, set, images: places(MAX_IMAGES), storage: places(MAX_STORAGE), buffers: places(MAX_BUFFERS), texels: places(MAX_TEXELS), written_texels: places(MAX_WRITTEN_TEXELS), samplers: Mutex::default(), steps })
        }
    }

    pub fn free(&self, sampled: u32, storage: u32) {
        if sampled != u32::MAX && sampled >= NULLS {
            self.images.lock().free.push(sampled);
        }
        if storage != u32::MAX {
            self.storage.lock().free.push(storage);
        }
    }
    pub fn free_buffer(&self, index: u32) {
        if index != u32::MAX {
            self.buffers.lock().free.push(index);
        }
    }
    pub fn free_texels(&self, read: u32, write: u32) {
        if read != u32::MAX {
            self.texels.lock().free.push(read);
        }
        if write != u32::MAX {
            self.written_texels.lock().free.push(write);
        }
    }
}

impl Gpu {
    /// The places that stand for an unbound resource: black images of each shape.
    pub(crate) fn fill_nulls(&'static self) -> Result<(), String> {
        let d = ImageDesc { kind: ImageKind::D2, format: Format::RGBA8, width: 1, height: 1, depth: 1, layers: 1, mips: 1, samples: 1, usage: usage::SAMPLED, cube: false };
        let v = ViewDesc { kind: ViewKind::D2, format: Format::RGBA8, mip: 0, mips: 1, layer: 0, layers: 1, stencil: false, swizzle: crate::IDENTITY, usage: usage::SAMPLED };
        let a = self.image(&d)?;
        let b = self.image(&ImageDesc { kind: ImageKind::D3, ..d })?;
        let c = self.image(&ImageDesc { layers: 6, cube: true, ..d })?;
        let views = [self.view(&a, &v)?, self.view(&b, &ViewDesc { kind: ViewKind::D3, ..v })?, self.view(&c, &ViewDesc { kind: ViewKind::Cube, layers: 6, ..v })?, self.view(&c, &ViewDesc { kind: ViewKind::D2Array, layers: 6, ..v })?];
        for (i, v) in views.iter().enumerate() {
            assert_eq!(v.sampled, i as u32);
        }
        let mut cmd = self.commands()?;
        for i in [&a, &b, &c] {
            cmd.image(i, crate::Access::Nothing, crate::Access::CopyTo);
        }
        cmd.barriers();
        for i in [&a, &b, &c] {
            cmd.clear_color(i, 0, i.desc.layers, [0.0; 4]);
        }
        for i in [&a, &b, &c] {
            cmd.image(i, crate::Access::CopyTo, crate::Access::Read);
        }
        let made = cmd.finish();
        if made.broken() {
            return Err("no memory for the first recording".into());
        }
        let n = self.submit(vec![made], &[], None)?;
        self.wait(n);
        std::mem::forget((a, b, c, views));
        let z = self.buffer_in(256, Kind::Device, true)?;
        let mut cmd = self.commands()?;
        cmd.fill_buffer(&z, 0, 256, 0);
        cmd.buffers(crate::Access::CopyTo, crate::Access::Arguments);
        self.submit(vec![cmd.finish()], &[], None)?;
        assert_eq!(z.index, 0);
        let t = self.texels(&z, 0, 16, Format::R32UI, true)?;
        assert_eq!((t.read, t.write), (0, 0));
        std::mem::forget((z, t));
        Ok(())
    }

    pub fn image(&'static self, d: &ImageDesc) -> Result<Image, String> {
        let depth = d.usage & usage::DEPTH != 0;
        let f = if depth { d.format.depth() } else { d.format.color() };
        let format = vk_format(f);
        if format == vk::Format::UNDEFINED {
            return Err(format!("no format for {:?}", d.format));
        }
        let mut u = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        for (bit, flag) in [(usage::SAMPLED, vk::ImageUsageFlags::SAMPLED), (usage::STORAGE, vk::ImageUsageFlags::STORAGE), (usage::COLOR, vk::ImageUsageFlags::COLOR_ATTACHMENT), (usage::DEPTH, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)] {
            if d.usage & bit != 0 {
                u |= flag;
            }
        }
        let mut flags = vk::ImageCreateFlags::empty();
        if d.cube {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        // Other members of the family its views may name: the sRGB twin alone, unless it was made without a type.
        let list: Vec<vk::Format> = match d.format.srgb_twins() {
            Some((a, b)) if !depth => vec![vk_format(a), vk_format(b)],
            _ => vec![],
        };
        let mutable = !depth && (d.format.is_typeless() || !list.is_empty());
        if mutable {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        }
        if !list.is_empty() && d.usage & usage::STORAGE != 0 {
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE; // (no device stores to sRGB)
        }
        let mut fl = vk::ImageFormatListCreateInfo::default().view_formats(&list);
        let mut info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(if d.kind == ImageKind::D3 { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D })
            .format(format)
            .extent(vk::Extent3D { width: d.width.max(1), height: d.height.max(1), depth: d.depth.max(1) })
            .mip_levels(d.mips.max(1))
            .array_layers(d.layers.max(1))
            .samples(vk::SampleCountFlags::from_raw(d.samples.max(1)))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(u)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if mutable && !list.is_empty() {
            info = info.push_next(&mut fl);
        }
        let aspect = match f.class() {
            FormatClass::DepthStencil => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            FormatClass::Depth if depth => vk::ImageAspectFlags::DEPTH,
            _ => vk::ImageAspectFlags::COLOR,
        };
        // SAFETY: plain object creation, the memory bound before anything uses the image.
        unsafe {
            let raw = self.dev.create_image(&info, None).map_err(|e| format!("image {d:?}: {e}"))?;
            let req = self.dev.get_image_memory_requirements(raw);
            // (What is only read from may lie in the processor's memory once the system leaves no more of the card's.)
            let spill = d.usage & (usage::STORAGE | usage::COLOR | usage::DEPTH) == 0;
            let memory = match self.memory.alloc(&self.dev, req, Kind::Device, false, spill, Thing::Image(d.width, d.height, d.mips, d.layers, d.format.0 as u32, d.usage as u8)) {
                Ok(m) => m,
                Err(e) => {
                    self.dev.destroy_image(raw, None);
                    return Err(e);
                }
            };
            err("bind image", self.dev.bind_image_memory(raw, memory.raw, memory.offset))?;
            Ok(Image { gpu: self, raw, memory, desc: *d, format, aspect })
        }
    }

    pub fn view(&'static self, i: &Image, d: &ViewDesc) -> Result<View, String> {
        let depth = i.desc.usage & usage::DEPTH != 0;
        let format = if depth { i.format } else { vk_format(d.format.color()) };
        if format == vk::Format::UNDEFINED {
            return Err(format!("no format for a view of {:?}", d.format));
        }
        if !depth && !i.sees(d.format) {
            gpu_log!(1, "an image made as {:?} ({}x{}, usage {}) is seen as {:?}", i.desc.format, i.desc.width, i.desc.height, i.desc.usage, d.format);
        }
        let target = d.usage & (usage::COLOR | usage::DEPTH) != 0;
        let aspect = match (depth, target, d.stencil) {
            (false, ..) => vk::ImageAspectFlags::COLOR,
            (true, true, _) => i.aspect,
            (true, false, true) => vk::ImageAspectFlags::STENCIL,
            (true, false, false) => vk::ImageAspectFlags::DEPTH,
        };
        let c = |k: usize| match d.swizzle[k] {
            0 => vk::ComponentSwizzle::R,
            1 => vk::ComponentSwizzle::G,
            2 => vk::ComponentSwizzle::B,
            3 => vk::ComponentSwizzle::A,
            5 => vk::ComponentSwizzle::ONE,
            _ => vk::ComponentSwizzle::ZERO,
        };
        let plain = target || d.usage & usage::STORAGE != 0;
        let mut u = vk::ImageUsageFlags::empty();
        for (bit, flag) in [(usage::SAMPLED, vk::ImageUsageFlags::SAMPLED), (usage::STORAGE, vk::ImageUsageFlags::STORAGE), (usage::COLOR, vk::ImageUsageFlags::COLOR_ATTACHMENT), (usage::DEPTH, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)] {
            if d.usage & bit != 0 {
                u |= flag;
            }
        }
        let mut vu = vk::ImageViewUsageCreateInfo::default().usage(u);
        let info = vk::ImageViewCreateInfo::default()
            .image(i.raw)
            .view_type(match d.kind {
                ViewKind::D2 => vk::ImageViewType::TYPE_2D,
                ViewKind::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
                ViewKind::Cube => vk::ImageViewType::CUBE,
                ViewKind::CubeArray => vk::ImageViewType::CUBE_ARRAY,
                ViewKind::D3 => vk::ImageViewType::TYPE_3D,
            })
            .format(format)
            .components(if plain { vk::ComponentMapping::default() } else { vk::ComponentMapping { r: c(0), g: c(1), b: c(2), a: c(3) } })
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: d.mip, level_count: d.mips.max(1), base_array_layer: d.layer, layer_count: d.layers.max(1) })
            .push_next(&mut vu);
        // SAFETY: plain object creation; the table's free place belongs to this view until it is freed.
        unsafe {
            let raw = self.dev.create_image_view(&info, None).map_err(|e| format!("view {d:?} of {:?}: {e}", i.desc))?;
            let mut v = View { gpu: self, raw, sampled: u32::MAX, storage: u32::MAX, desc: *d };
            if d.usage & usage::SAMPLED != 0 {
                v.sampled = self.table.images.lock().take().ok_or("the table of images is full")?;
                self.write_image(vk::DescriptorType::SAMPLED_IMAGE, 0, v.sampled, raw, if depth { vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL } else { vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL });
            }
            if d.usage & usage::STORAGE != 0 {
                v.storage = self.table.storage.lock().take().ok_or("the table of storage images is full")?;
                self.write_image(vk::DescriptorType::STORAGE_IMAGE, 2, v.storage, raw, vk::ImageLayout::GENERAL);
            }
            Ok(v)
        }
    }

    unsafe fn write_image(&self, ty: vk::DescriptorType, binding: u32, at: u32, view: vk::ImageView, layout: vk::ImageLayout) {
        let info = [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: layout }];
        let w = [vk::WriteDescriptorSet::default().dst_set(self.table.set).dst_binding(binding).dst_array_element(at).descriptor_type(ty).image_info(&info)];
        unsafe { self.dev.update_descriptor_sets(&w, &[]) };
    }

    pub(crate) fn buffer_in(&'static self, size: u64, kind: Kind, storage: bool) -> Result<Buffer, String> {
        use vk::BufferUsageFlags as U;
        let mut usage = match kind {
            // (Programs count into some of them.)
            Kind::Readback => U::TRANSFER_DST | U::STORAGE_BUFFER,
            _ => U::TRANSFER_SRC | U::TRANSFER_DST | U::VERTEX_BUFFER | U::INDEX_BUFFER | U::UNIFORM_BUFFER | U::STORAGE_BUFFER | U::INDIRECT_BUFFER | U::UNIFORM_TEXEL_BUFFER | U::STORAGE_TEXEL_BUFFER,
        };
        if self.caps.conditional && kind != Kind::Readback {
            usage |= U::CONDITIONAL_RENDERING_EXT;
        }
        if self.caps.rays {
            usage |= U::SHADER_DEVICE_ADDRESS;
            if kind != Kind::Readback {
                usage |= U::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
            }
        }
        self.buffer_for(size, kind, storage, usage)
    }
    /// What a tree lies in.
    pub(crate) fn tree_buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_for(size, Kind::Device, false, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
    }

    fn buffer_for(&'static self, size: u64, kind: Kind, storage: bool, usage: vk::BufferUsageFlags) -> Result<Buffer, String> {
        let size = size.max(16).next_multiple_of(16);
        // SAFETY: as for images.
        unsafe {
            let families = self.families();
            let mut info = vk::BufferCreateInfo::default().size(size).usage(usage);
            if let Some(f) = &families {
                info = info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(f);
            }
            let raw = err("buffer", self.dev.create_buffer(&info, None))?;
            let req = self.dev.get_buffer_memory_requirements(raw);
            let tree = usage.contains(vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR);
            let name = if tree { "tree" } else { ["device", "upload", "staging", "readback"][kind as usize] };
            let memory = match self.memory.alloc(&self.dev, req, kind, true, false, Thing::Buffer(size, name)) {
                Ok(m) => m,
                Err(e) => {
                    self.dev.destroy_buffer(raw, None);
                    return Err(e);
                }
            };
            err("bind buffer", self.dev.bind_buffer_memory(raw, memory.raw, memory.offset))?;
            let address = if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) { self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(raw)) } else { 0 };
            self.fault.made(address, size, name);
            let mut b = Buffer { gpu: self, raw, memory, size, index: u32::MAX, address };
            if storage {
                b.index = self.storage_place(&b, 0, size)?;
            }
            Ok(b)
        }
    }

    /// Device memory for `size` bytes; `storage`: with a place in the table.
    pub fn buffer(&'static self, size: u64, storage: bool) -> Result<Buffer, String> {
        self.buffer_in(size, Kind::Device, storage)
    }
    /// Memory the processor fills in order and the device reads, with a place in the table.
    pub fn upload_buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_in(size, Kind::Upload, true)
    }
    /// The same for what is only copied from.
    pub fn staging_buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_in(size, Kind::Staging, false)
    }
    pub fn readback_buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_in(size, Kind::Readback, false)
    }

    /// Part of a buffer seen as texels of a format. `offset` is a multiple of `Caps::texel_align`.
    pub fn texels(&'static self, b: &Buffer, offset: u64, size: u64, format: Format, written: bool) -> Result<Texels, String> {
        let f = vk_format(format);
        let bytes = format.bytes() as u64;
        if f == vk::Format::UNDEFINED || bytes == 0 || offset >= b.size {
            return Err(format!("no texels of {format:?} from byte {offset} of {}", b.size));
        }
        let size = size.min(b.size - offset) / bytes * bytes;
        if size / bytes > self.caps.texels as u64 || size == 0 {
            return Err(format!("{} texels in one buffer, {} are possible", size / bytes, self.caps.texels));
        }
        // SAFETY: plain object creation; the places are new or were freed after their last use.
        unsafe {
            let raw = self.dev.create_buffer_view(&vk::BufferViewCreateInfo::default().buffer(b.raw).format(f).offset(offset).range(size), None).map_err(|e| format!("texels {format:?} from {offset}: {e}"))?;
            let mut t = Texels { gpu: self, raw, read: u32::MAX, write: u32::MAX };
            let v = [raw];
            t.read = self.table.texels.lock().take().ok_or("the table of texel buffers is full")?;
            self.dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(self.table.set).dst_binding(4).dst_array_element(t.read).descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER).texel_buffer_view(&v)], &[]);
            if written {
                t.write = self.table.written_texels.lock().take().ok_or("the table of written texel buffers is full")?;
                self.dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(self.table.set).dst_binding(5).dst_array_element(t.write).descriptor_type(vk::DescriptorType::STORAGE_TEXEL_BUFFER).texel_buffer_view(&v)], &[]);
            }
            Ok(t)
        }
    }

    /// A place in the table for a part of a buffer.
    pub fn storage_place(&self, b: &Buffer, offset: u64, size: u64) -> Result<u32, String> {
        let at = self.table.buffers.lock().take().ok_or("the table of buffers is full")?;
        let info = [vk::DescriptorBufferInfo { buffer: b.raw, offset, range: size.min(b.size - offset) }];
        let w = [vk::WriteDescriptorSet::default().dst_set(self.table.set).dst_binding(3).dst_array_element(at).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&info)];
        // SAFETY: the place is new or was freed after its last use.
        unsafe { self.dev.update_descriptor_sets(&w, &[]) };
        Ok(at)
    }

    /// Gives a place back once the device has passed what may still name it.
    pub fn free_storage_place(&self, at: u32) {
        self.retire(Garbage::Buffer(vk::Buffer::null(), Memory::NONE, at, 0));
    }

    /// A sampler's number, made on first use and kept; with `CAN_BE_FINER` where it has finer ones beside it (`finer`).
    pub fn sampler(&self, d: &SamplerDesc) -> Result<u32, String> {
        // (Where near and far are filtered differently a level more would change the filter, too.)
        let can = d.compare.is_none() && d.min == d.mag && self.table.steps != 0;
        let mark = if can { crate::CAN_BE_FINER } else { 0 };
        let mut g = self.table.samplers.lock();
        if let Some(&i) = g.known.get(d) {
            return Ok(i | mark);
        }
        if g.next == SAMPLER_PLACES {
            return Err("the table of samplers is full".into());
        }
        let at = g.next;
        self.put_sampler(at, d, 0.0)?;
        g.next += 1;
        g.known.insert(*d, at);
        if can && g.now != 0 {
            let n = at | g.now * SAMPLER_PLACES;
            self.put_sampler(n, d, g.now as f32 / -8.0)?;
            g.finer.insert(n);
        }
        Ok(at | mark)
    }

    /// From now on every sampler that can be has one beside it so many eighths of a level finer, at its number + `SAMPLER_PLACES` times that: for a
    /// picture that is brought up to a larger one or put together from several. Returns by how much there is room for.
    pub fn finer(&self, eighths: u32) -> Result<u32, String> {
        let e = eighths.min(self.table.steps);
        let mut g = self.table.samplers.lock();
        if g.now != e && e != 0 {
            let l: Vec<(SamplerDesc, u32)> = g.known.iter().filter(|(d, _)| d.compare.is_none() && d.min == d.mag).map(|(d, i)| (*d, i | e * SAMPLER_PLACES)).filter(|x| !g.finer.contains(&x.1)).collect();
            for (d, n) in l {
                self.put_sampler(n, &d, e as f32 / -8.0)?;
                g.finer.insert(n);
            }
        }
        g.now = e;
        Ok(e)
    }

    fn put_sampler(&self, at: u32, d: &SamplerDesc, more: f32) -> Result<(), String> {
        let f = |x: Filter| if x == Filter::Linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        let w = |x: Wrap| match x {
            Wrap::Repeat => vk::SamplerAddressMode::REPEAT,
            Wrap::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
            Wrap::MirrorOnce if self.caps.mirror_once => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
            Wrap::Clamp | Wrap::MirrorOnce => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            Wrap::Border => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        };
        let an = (d.anisotropy as f32).min(self.caps.anisotropy);
        let border = d.border.map(f32::from_bits);
        let fixed = match border {
            [0.0, 0.0, 0.0, 0.0] => Some(vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
            [0.0, 0.0, 0.0, 1.0] => Some(vk::BorderColor::FLOAT_OPAQUE_BLACK),
            [1.0, 1.0, 1.0, 1.0] => Some(vk::BorderColor::FLOAT_OPAQUE_WHITE),
            _ => None,
        };
        let mut custom = vk::SamplerCustomBorderColorCreateInfoEXT::default().custom_border_color(vk::ClearColorValue { float32: border });
        let mut info = vk::SamplerCreateInfo::default()
            .min_filter(f(d.min))
            .mag_filter(f(d.mag))
            .mipmap_mode(if d.mip == Filter::Linear { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
            .address_mode_u(w(d.wrap[0]))
            .address_mode_v(w(d.wrap[1]))
            .address_mode_w(w(d.wrap[2]))
            .mip_lod_bias((f32::from_bits(d.bias) + more).clamp(-15.0, 15.0))
            .anisotropy_enable(an > 1.0)
            .max_anisotropy(an.max(1.0))
            .compare_enable(d.compare.is_some())
            .compare_op(compare(d.compare.unwrap_or(Compare::Never)))
            .min_lod(f32::from_bits(d.min_lod))
            .max_lod(f32::from_bits(d.max_lod))
            .border_color(fixed.unwrap_or(if border[0] + border[1] + border[2] > 1.5 { vk::BorderColor::FLOAT_OPAQUE_WHITE } else { vk::BorderColor::FLOAT_TRANSPARENT_BLACK }));
        if fixed.is_none() && d.wrap.contains(&Wrap::Border) && self.caps.custom_border {
            info = info.border_color(vk::BorderColor::FLOAT_CUSTOM_EXT).push_next(&mut custom);
        }
        // SAFETY: plain object creation; samplers live as long as the device.
        unsafe {
            let s = err("sampler", self.dev.create_sampler(&info, None))?;
            let ii = [vk::DescriptorImageInfo { sampler: s, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }];
            let wr = [vk::WriteDescriptorSet::default().dst_set(self.table.set).dst_binding(1).dst_array_element(at).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&ii)];
            self.dev.update_descriptor_sets(&wr, &[]);
            Ok(())
        }
    }
}

pub(crate) fn compare(c: Compare) -> vk::CompareOp {
    vk::CompareOp::from_raw(c as i32)
}
