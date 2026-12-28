//! Programs and pipelines.

use super::pieces::{How, in_front};
use super::resources::{compare, vk_format};
use super::{Garbage, Gpu, err};
use crate::{Blend, Format, FormatClass, PipelineDesc, Topology};
use ash::vk;
use std::ffi::c_void;
use std::sync::Arc;

/// A program for pipelines. (Copies are the same one.)
#[derive(Clone)]
pub struct Module(Arc<Raw>);

struct Raw {
    gpu: &'static Gpu,
    raw: vk::ShaderModule,
    /// The sum of its words.
    sum: u64,
}

impl Drop for Raw {
    fn drop(&mut self) {
        // SAFETY: whole pipelines don't need their modules once made, and parts keep theirs. (None is destroyed too: `no_module`.)
        unsafe { self.gpu.dev.destroy_shader_module(self.raw, None) };
    }
}

pub struct Pipeline {
    gpu: &'static Gpu,
    pub(crate) raw: vk::Pipeline,
    pub(crate) compute: bool,
    /// What it was joined from: the interface has that live as long.
    parts: Vec<Arc<Part>>,
    key: Option<Vec<u8>>,
}
impl Pipeline {
    /// What its pieces are kept by (`Keeper`): with it it is made again without its programs (`Gpu::graphics_known`, `Gpu::compute_known`). None: they aren't kept.
    pub fn key(&self) -> Option<&[u8]> {
        self.key.as_deref()
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::Pipeline(self.raw, std::mem::take(&mut self.parts)));
    }
}

/// A part of pipelines, made before what it is joined with is known (`Caps::parts`).
pub struct Part {
    gpu: &'static Gpu,
    raw: vk::Pipeline,
    /// (AMD's driver still reads them when pipelines are joined.)
    _modules: Vec<Module>,
    key: Option<Vec<u8>>,
}
impl Part {
    /// As `Pipeline::key` (`Gpu::part_known`).
    pub fn key(&self) -> Option<&[u8]> {
        self.key.as_deref()
    }
}

impl Drop for Part {
    fn drop(&mut self) {
        // SAFETY: pipelines joined from it hold it; none is ever recorded itself.
        unsafe { self.gpu.dev.destroy_pipeline(self.raw, None) };
    }
}

type Lib = vk::GraphicsPipelineLibraryFlagsEXT;

/// Uniform buffers pushed with each draw.
pub(crate) const CONSTANTS: u32 = 32;
/// The first of them and of the words are the vertex program's, the rest the pixel program's; a compute program has all.
pub const VERTEX_CONSTANTS: u32 = 12;
pub const VERTEX_WORDS: u32 = 10;
pub(crate) const WORDS: u32 = 32;

/// The layout of all pipelines that draw, or that compute: the table, the uniform buffers, the words. Each stage is given only what is its own: the device binds a buffer once for each stage that may
/// read it, and there are thousands of draws in a picture.
pub(crate) fn layout(dev: &ash::Device, table: vk::DescriptorSetLayout, compute: bool) -> Result<vk::PipelineLayout, String> {
    use vk::ShaderStageFlags as S;
    let of = |first: bool| if compute { S::COMPUTE } else if first { S::VERTEX } else { S::FRAGMENT };
    let b: Vec<_> = (0..CONSTANTS).map(|i| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(1).stage_flags(of(i < VERTEX_CONSTANTS))).collect();
    let words = [
        vk::PushConstantRange::default().stage_flags(of(true)).size(if compute { WORDS * 4 } else { VERTEX_WORDS * 4 }),
        vk::PushConstantRange::default().stage_flags(of(false)).offset(VERTEX_WORDS * 4).size((WORDS - VERTEX_WORDS) * 4),
    ];
    // SAFETY: plain object creation.
    unsafe {
        let set = err("constants layout", dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR).bindings(&b), None))?;
        err("pipeline layout", dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[table, set]).push_constant_ranges(&words[..2 - compute as usize]), None))
    }
}

fn factor(f: u8) -> vk::BlendFactor {
    use vk::BlendFactor as F;
    match f {
        1 => F::ZERO,
        2 => F::ONE,
        3 => F::SRC_COLOR,
        4 => F::ONE_MINUS_SRC_COLOR,
        5 => F::SRC_ALPHA,
        6 => F::ONE_MINUS_SRC_ALPHA,
        7 => F::DST_ALPHA,
        8 => F::ONE_MINUS_DST_ALPHA,
        9 => F::DST_COLOR,
        10 => F::ONE_MINUS_DST_COLOR,
        11 => F::SRC_ALPHA_SATURATE,
        14 => F::CONSTANT_COLOR,
        15 => F::ONE_MINUS_CONSTANT_COLOR,
        16 => F::SRC1_COLOR,
        17 => F::ONE_MINUS_SRC1_COLOR,
        18 => F::SRC1_ALPHA,
        19 => F::ONE_MINUS_SRC1_ALPHA,
        _ => F::ONE,
    }
}

fn operation(o: u8) -> vk::BlendOp {
    match o {
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

fn blend(b: &Blend) -> vk::PipelineColorBlendAttachmentState {
    vk::PipelineColorBlendAttachmentState {
        blend_enable: b.enable as u32,
        src_color_blend_factor: factor(b.color[0]),
        dst_color_blend_factor: factor(b.color[1]),
        color_blend_op: operation(b.color[2]),
        src_alpha_blend_factor: factor(b.alpha[0]),
        dst_alpha_blend_factor: factor(b.alpha[1]),
        alpha_blend_op: operation(b.alpha[2]),
        color_write_mask: vk::ColorComponentFlags::from_raw(b.mask as u32 & 15),
    }
}

impl Gpu {
    pub fn module(&'static self, spirv: &[u32]) -> Result<Module, String> {
        // `GPU_COLD=1`: as on a first start. No cache, the driver's own included, knows these words (the third one says which
        // tool made them, nothing else). `GPU_COLD=<n>`: marked with that number, the same in several programs one after the other.
        static COLD: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        let now = || std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_secs() as u32);
        let cold = COLD.get_or_init(|| std::env::var("GPU_COLD").ok()?.trim().parse::<u32>().ok().filter(|n| *n > 0).map(|n| if n == 1 { now() } else { n }));
        let mut marked = Vec::new();
        let spirv = match cold {
            Some(n) if spirv.len() > 5 => {
                marked.extend_from_slice(spirv);
                marked[2] = *n;
                &marked[..]
            }
            _ => spirv,
        };
        let sum = spirv.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, w| (h ^ *w as u64).wrapping_mul(0x100_0000_01B3));
        // SAFETY: the words come from this port's own translators, checked by the validator in development.
        let raw = err("program", unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None) })?;
        Ok(Module(Arc::new(Raw { gpu: self, raw, sum })))
    }

    /// Stands for a program that isn't there, where a pipeline is made of kept pieces.
    pub fn no_module(&'static self) -> Module {
        Module(Arc::new(Raw { gpu: self, raw: vk::ShaderModule::null(), sum: 0 }))
    }
    /// `known`: only from the pieces kept by this key. `own`: what the port knows it by.
    #[allow(clippy::type_complexity)]
    fn kept_or_known(&self, info: *const c_void, flags: vk::PipelineCreateFlags, own: u64, known: Option<&[u8]>, make: &dyn Fn(*mut c_void, How) -> Result<vk::Pipeline, String>) -> Result<(vk::Pipeline, Option<Vec<u8>>), String> {
        match known {
            Some(k) => self.known(k, make).map(|p| (p, Some(k.to_vec()))).ok_or_else(|| "its pieces aren't there".into()),
            None => self.kept(info, flags, own, make),
        }
    }
    /// The cache the driver is to look in for a pipeline, and to keep it in.
    fn cache_for(&self, how: How) -> vk::PipelineCache {
        match how {
            How::Cached => self.cache,
            How::Apart(c) => c,
            How::Pieces | How::Kept => vk::PipelineCache::null(),
        }
    }

    /// `ask` has the driver compile the pipeline the port knows by `key`. One it crashes in is left out, now and from the next start on (`guard`).
    fn asked(&self, key: u64, how: How, ask: impl FnOnce() -> Result<vk::Pipeline, vk::Result>) -> Result<vk::Pipeline, String> {
        if how == How::Pieces {
            return ask().map_err(|e| e.to_string());
        }
        let _under_way = self.compiling.begin();
        let r = match self.guard.get() {
            Some(g) => g.run(key, ask),
            None => crate::guard::call(ask).unwrap_or(Err(vk::Result::ERROR_UNKNOWN)).map_err(crate::guard::Broken::Refused),
        };
        r.map_err(|b| match b {
            crate::guard::Broken::Refused(e) => e.to_string(),
            crate::guard::Broken::Crashed => "the driver crashes in it".into(),
        })
    }
    /// From now on what the driver crashes in is noted in this folder, and left out at the next starts.
    pub fn guard_in(&self, folder: &std::path::Path) {
        let driver: String = format!("{} {}", self.caps.name, self.caps.driver).chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '-' }).collect();
        _ = self.guard.set(crate::guard::Guard::new(Some(folder.join("driver")), &driver));
    }
    /// The program ends: what is being compiled now is no sign of a crash.
    pub fn ended(&self) {
        self.guard.get().into_iter().for_each(|g| g.ended());
    }

    /// `lanes`: how many have to run together (0: whatever the device likes).
    pub fn compute(&'static self, m: &Module, lanes: u32) -> Result<Pipeline, String> {
        self.make_compute(m, lanes, None)
    }
    /// The same from the pieces kept by this key. None: they aren't there (any more).
    pub fn compute_known(&'static self, key: &[u8], lanes: u32) -> Option<Pipeline> {
        self.make_compute(&self.no_module(), lanes, Some(key)).ok()
    }
    fn make_compute(&'static self, m: &Module, lanes: u32, known: Option<&[u8]>) -> Result<Pipeline, String> {
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(lanes);
        let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m.0.raw).name(c"main");
        if lanes != 0 && self.caps.lanes.0 != self.caps.lanes.1 && (self.caps.lanes.0..=self.caps.lanes.1).contains(&lanes) {
            stage = stage.push_next(&mut size);
        }
        let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layouts[1]);
        let own = m.0.sum.rotate_left(7) ^ lanes as u64;
        let make = |extra: *mut c_void, how: How| {
            let mut i = info;
            let ask = || {
                // SAFETY: plain object creation; `extra` is null or a structure of the interface's.
                unsafe {
                    i.p_next = in_front(extra, info.p_next);
                    self.dev.create_compute_pipelines(self.cache_for(how), &[i], None)
                }
                .map(|p| p[0])
                .map_err(|e| e.1)
            };
            self.asked(own, how, ask).map_err(|e| format!("compute pipeline: {e}"))
        };
        let (raw, key) = self.kept_or_known(&raw const info as *const c_void, info.flags, own, known, &make)?;
        Ok(Pipeline { gpu: self, raw, compute: true, parts: vec![], key })
    }

    /// A whole pipeline, made in one piece.
    pub fn graphics(&'static self, d: &PipelineDesc) -> Result<Pipeline, String> {
        let (raw, key) = self.make(d, None, None)?;
        Ok(Pipeline { gpu: self, raw, compute: false, parts: vec![], key })
    }
    /// The same from the pieces kept by this key (its programs: `no_module`). None: they aren't there (any more).
    pub fn graphics_known(&'static self, d: &PipelineDesc, key: &[u8]) -> Option<Pipeline> {
        let (raw, key) = self.make(d, None, Some(key)).ok()?;
        Some(Pipeline { gpu: self, raw, compute: false, parts: vec![], key })
    }

    fn part(&'static self, d: &PipelineDesc, which: Lib, known: Option<&[u8]>, modules: Vec<Module>) -> Result<Part, String> {
        let (raw, key) = self.make(d, Some(which), known)?;
        Ok(Part { gpu: self, raw, _modules: modules, key })
    }
    /// The part of the programs before the rasterizer, or of the pixel program where the description has one, from the pieces kept by this key (its programs: `no_module`). None: they aren't there (any more).
    pub fn part_known(&'static self, d: &PipelineDesc, key: &[u8]) -> Option<Part> {
        self.part(d, if d.pixel.is_some() { Lib::FRAGMENT_SHADER } else { Lib::PRE_RASTERIZATION_SHADERS }, Some(key), vec![]).ok()
    }

    /// The layout of vertices, made ready for pipelines to be joined from parts. Of `d` only the layout and the topology count.
    pub fn part_input(&'static self, d: &PipelineDesc) -> Result<Part, String> {
        self.part(d, Lib::VERTEX_INPUT_INTERFACE, None, vec![])
    }
    /// The programs before the rasterizer, with the size of patches, wireframe and the clamping of depth.
    pub fn part_front(&'static self, d: &PipelineDesc) -> Result<Part, String> {
        self.part(d, Lib::PRE_RASTERIZATION_SHADERS, None, [d.vertex, d.control, d.evaluation, d.geometry].into_iter().flatten().cloned().collect())
    }
    /// The pixel program (or that there is none).
    pub fn part_pixel(&'static self, d: &PipelineDesc) -> Result<Part, String> {
        self.part(d, Lib::FRAGMENT_SHADER, None, d.pixel.into_iter().cloned().collect())
    }
    /// The targets' formats, samples and blending.
    pub fn part_output(&'static self, d: &PipelineDesc) -> Result<Part, String> {
        self.part(d, Lib::FRAGMENT_OUTPUT_INTERFACE, None, vec![])
    }
    /// One pipeline of the four kinds of part. `best`: as good as one made in one piece, which takes about as long; a joined one
    /// is there at once otherwise.
    pub fn join(&'static self, parts: [Arc<Part>; 4], best: bool) -> Result<Pipeline, String> {
        let raw = parts.each_ref().map(|p| p.raw);
        let mut l = vk::PipelineLibraryCreateInfoKHR::default().libraries(&raw);
        let flags = if best { vk::PipelineCreateFlags::LINK_TIME_OPTIMIZATION_EXT } else { vk::PipelineCreateFlags::empty() };
        let info = [vk::GraphicsPipelineCreateInfo::default().flags(flags).layout(self.layouts[0]).push_next(&mut l)];
        // (Little or nothing is compiled here, but a driver can crash in it all the same: NVIDIA's 621.40 did in another port, 2026-12-26.)
        let made = crate::guard::call(|| {
            crate::guard::may_break();
            // (Where the port keeps programs itself, joined ones aren't kept: joining again costs microseconds.)
            // SAFETY: plain object creation.
            unsafe { self.dev.create_graphics_pipelines(if self.keeper.get().is_some() { vk::PipelineCache::null() } else { self.cache }, &info, None) }
        });
        let p = made.ok_or("joined pipeline: the driver crashes in it")?.map_err(|e| format!("joined pipeline: {}", e.1))?;
        Ok(Pipeline { gpu: self, raw: p[0], compute: false, parts: parts.into(), key: None })
    }

    /// `part`: which part alone, None for a whole pipeline. What doesn't belong to a part is ignored by the interface's rules. `known`: only from the pieces kept by this key. With the key it is kept by.
    fn make(&self, d: &PipelineDesc, part: Option<Lib>, known: Option<&[u8]>) -> Result<(vk::Pipeline, Option<Vec<u8>>), String> {
        let has = |l: Lib| part.is_none_or(|p| p == l);
        let mut stages = Vec::new();
        for (m, s, of) in [
            (d.vertex, vk::ShaderStageFlags::VERTEX, Lib::PRE_RASTERIZATION_SHADERS),
            (d.control, vk::ShaderStageFlags::TESSELLATION_CONTROL, Lib::PRE_RASTERIZATION_SHADERS),
            (d.evaluation, vk::ShaderStageFlags::TESSELLATION_EVALUATION, Lib::PRE_RASTERIZATION_SHADERS),
            (d.geometry, vk::ShaderStageFlags::GEOMETRY, Lib::PRE_RASTERIZATION_SHADERS),
            (d.pixel, vk::ShaderStageFlags::FRAGMENT, Lib::FRAGMENT_SHADER),
        ] {
            if let (Some(m), true) = (m, has(of)) {
                stages.push(vk::PipelineShaderStageCreateInfo::default().stage(s).module(m.0.raw).name(c"main"));
            }
        }
        let attrs: Vec<_> = d.layout.attributes.iter().map(|a| vk::VertexInputAttributeDescription { location: a.location as u32, binding: a.buffer as u32, format: vk_format(a.format), offset: a.offset as u32 }).collect();
        let binds: Vec<_> =
            d.layout.buffers.iter().map(|b| vk::VertexInputBindingDescription { binding: b.0 as u32, stride: b.1 as u32, input_rate: if b.2 { vk::VertexInputRate::INSTANCE } else { vk::VertexInputRate::VERTEX } }).collect();
        let vi = vk::PipelineVertexInputStateCreateInfo::default().vertex_attribute_descriptions(&attrs).vertex_binding_descriptions(&binds);
        let (topology, points) = match d.topology {
            Topology::Points => (vk::PrimitiveTopology::POINT_LIST, 0),
            Topology::Lines => (vk::PrimitiveTopology::LINE_LIST, 0),
            Topology::LineStrip => (vk::PrimitiveTopology::LINE_STRIP, 0),
            Topology::Triangles => (vk::PrimitiveTopology::TRIANGLE_LIST, 0),
            Topology::TriangleStrip => (vk::PrimitiveTopology::TRIANGLE_STRIP, 0),
            Topology::Patches(n) => (vk::PrimitiveTopology::PATCH_LIST, n as u32),
        };
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
        let tess = vk::PipelineTessellationStateCreateInfo::default().patch_control_points(points.max(1));
        let vp = vk::PipelineViewportStateCreateInfo::default();
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(if d.wireframe && self.caps.wide_fill { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL })
            .depth_clamp_enable(d.clamp_depth)
            .rasterizer_discard_enable(d.undrawn)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::from_raw(d.samples.max(1) as u32)).alpha_to_coverage_enable(d.alpha_to_coverage);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default().max_depth_bounds(1.0);
        let n = d.colors.iter().rposition(|f| *f != Format::NONE).map_or(0, |i| i + 1);
        let formats: Vec<_> = d.colors[..n].iter().map(|&f| vk_format(f)).collect();
        let blends: Vec<_> = (0..n).map(|i| if d.colors[i] == Format::NONE { Default::default() } else { blend(&d.blend[i]) }).collect();
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        use vk::DynamicState as D;
        let dynamic = [
            D::VIEWPORT_WITH_COUNT,
            D::SCISSOR_WITH_COUNT,
            D::CULL_MODE,
            D::FRONT_FACE,
            D::PRIMITIVE_TOPOLOGY,
            D::DEPTH_TEST_ENABLE,
            D::DEPTH_WRITE_ENABLE,
            D::DEPTH_COMPARE_OP,
            D::STENCIL_TEST_ENABLE,
            D::STENCIL_OP,
            D::STENCIL_COMPARE_MASK,
            D::STENCIL_WRITE_MASK,
            D::STENCIL_REFERENCE,
            D::DEPTH_BIAS_ENABLE,
            D::DEPTH_BIAS,
            D::BLEND_CONSTANTS,
            D::DEPTH_CLAMP_ENABLE_EXT,
        ];
        // (The last one only where the device has it.)
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic[..dynamic.len() - !self.caps.dynamic_clamp as usize]);
        let depth = vk_format(d.depth);
        let stencil = if d.depth.class() == FormatClass::DepthStencil { depth } else { vk::Format::UNDEFINED };
        let mut ri = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(depth).stencil_attachment_format(stencil);
        let mut lib = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(part.unwrap_or_default());
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .tessellation_state(&tess)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(self.layouts[0])
            .push_next(&mut ri);
        if part.is_some() {
            info = info.flags(vk::PipelineCreateFlags::LIBRARY_KHR | vk::PipelineCreateFlags::RETAIN_LINK_TIME_OPTIMIZATION_INFO_EXT).push_next(&mut lib);
        }
        let what = if part.is_some() { "part of a pipeline" } else { "pipeline" };
        let make = |extra: *mut c_void, how: How| {
            let mut i = info;
            let mut ask = || {
                // SAFETY: plain object creation; `extra` is null or a structure of the interface's.
                unsafe {
                    i.p_next = in_front(extra, info.p_next);
                    self.dev.create_graphics_pipelines(self.cache_for(how), &[i], None)
                }
                .map(|p| p[0])
                .map_err(|e| e.1)
            };
            // (Parts without a program are nothing to compile.)
            if stages.is_empty() { ask().map_err(|e| format!("{what}: {e}")) } else { self.asked(key(d, part), how, ask).map_err(|e| format!("{what}: {e}")) }
        };
        if stages.is_empty() {
            return make(std::ptr::null_mut(), How::Cached).map(|p| (p, None));
        }
        self.kept_or_known(&raw const info as *const c_void, info.flags, key(d, part), known, &make)
    }
}

/// Counts how this file asks for pipelines: with another number what earlier versions kept isn't looked for any more (`frame`'s store).
pub const MADE_BY: &str = "1";

/// What a pipeline is known by from one start to the next: its programs, the part of it, and what else the driver may compile it by.
fn key(d: &PipelineDesc, part: Option<Lib>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::hash::DefaultHasher::new();
    for m in [d.vertex, d.control, d.evaluation, d.geometry, d.pixel] {
        m.map_or(0, |m| m.0.sum).hash(&mut h);
    }
    (part.map_or(0, |p| p.as_raw()), d.samples, d.wireframe, d.clamp_depth, d.alpha_to_coverage, d.undrawn).hash(&mut h);
    if part.is_none() {
        (d.colors, d.depth, d.blend).hash(&mut h);
    }
    h.finish()
}

pub(crate) fn stencil_op(o: u8) -> vk::StencilOp {
    use vk::StencilOp as S;
    // Direct3D 11's order, less one.
    [S::KEEP, S::ZERO, S::REPLACE, S::INCREMENT_AND_CLAMP, S::DECREMENT_AND_CLAMP, S::INVERT, S::INCREMENT_AND_WRAP, S::DECREMENT_AND_WRAP][o as usize & 7]
}

pub(crate) fn compare_index(i: u8) -> vk::CompareOp {
    compare(crate::Compare::from_index(i as u32))
}
