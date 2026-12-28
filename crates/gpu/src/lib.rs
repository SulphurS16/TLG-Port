//! A thin layer of our own over the system's graphics interface: memory, images, buffers, one table of resources, pipelines,
//! recording, submitting, presenting. Vulkan 1.3 is its first implementation (`vk`); what the rest of the renderer sees is
//! named here in no graphics interface's terms, so another one (Metal) is another implementation and not another renderer.
//!
//! The base path uses only what AMD, Intel, NVIDIA and Mesa drivers all offer. Anything beyond is in `Caps`, asked for by
//! feature and never by maker, and can be switched off (`GPU_WITHOUT`) to try its fallback.

mod format;
pub mod guard;
mod rest;
mod vk;

pub use format::{Format, FormatClass};
pub use rest::{Counts, Due, Rest};
pub use vk::{
    Keeper, MADE_BY, compiled_here,
    BESIDE, Barriers, Buffer, Build, Census, Commands, Extras, Gpu, Image, LagStep, Latency, Mark, MappedRange, Memory, Module, Next, Part, Pass, Pipeline, Present, Presented, Query, Raw, Semaphore, Sleep, Submission, Surface, Swapchain, Texels, Timing, Tree, TreeBuild, TreeSize, Triangles, VERTEX_CONSTANTS, VERTEX_WORDS, View,
};

/// What a device can do beyond the base path.
#[derive(Clone, Debug, Default)]
pub struct Caps {
    pub name: String,
    pub driver: String,
    pub geometry: bool,
    pub tessellation: bool,
    pub dual_source: bool,
    pub wide_fill: bool,
    pub anisotropy: f32,
    pub storage_read_any: bool,
    pub flush_denormals: bool,
    /// Programs can ask that infinities, what is not a number and the sign of zero are kept.
    pub keep_nan: bool,
    pub custom_border: bool,
    /// Reads outside buffers give zero, and an index may point to nothing.
    pub robust: bool,
    pub uniform_align: u64,
    pub storage_align: u64,
    /// Bytes of video memory the processor can write directly.
    pub direct_memory: u64,
    pub video_memory: u64,
    /// A card of its own, not part of the processor.
    pub discrete: bool,
    pub timestamps_ns: f64,
    /// Counts of samples are exact, not just whether there were any.
    pub exact_samples: bool,
    /// Pipelines can be joined from parts made ahead, at once (`Gpu::join`).
    pub parts: bool,
    /// Whether depth is clamped instead of clipped is set while recording (`Commands::clamp_depth`), not in the pipeline.
    pub dynamic_clamp: bool,
    /// Programs can ask what a ray meets, and buffers have addresses (`Gpu::tree`).
    pub rays: bool,
    pub scratch_align: u64,
    /// The fewest and most lanes a compute program's subgroup can be asked to have, and how many it has unasked.
    pub lanes: (u32, u32),
    pub usual_lanes: u32,
    /// Lanes that went apart meet again where the program's structure says so.
    pub reconverge: bool,
    /// Bytes of group memory of a compute program.
    pub group_memory: u32,
    /// What the first byte of a buffer seen as texels must be a multiple of, and how many texels it can have.
    pub texel_align: u64,
    pub texels: u32,
    /// Coordinates can be mirrored once and then held.
    pub mirror_once: bool,
    /// Draws can be told to happen only where a word in a buffer isn't zero.
    pub conditional: bool,
    /// The device says how much video memory this program may use.
    pub budget: bool,
    /// Compute work can run beside drawing, on a queue of its own.
    pub beside: bool,
    /// Presents carry numbers (`Swapchain::present`).
    pub ids: bool,
    /// A present can be waited for until it is shown (`Latency::wait_shown`).
    pub present_wait: bool,
    /// The driver itself says when to begin a frame: NVIDIA's Reflex (`Latency::sleep`).
    pub reflex: bool,
    /// AMD's Anti-Lag 2 (`Gpu::anti_lag`).
    pub anti_lag: bool,
    /// The device's clock can be read together with the processor's (`Gpu::when`).
    pub clocks: bool,
}

/// Places for samplers in the table. A sampler's number may lie beyond: from bit 10 on it says by how many eighths of a level it reads finer levels
/// (`Gpu::finer`). Programs that say the level themselves go by the place alone.
pub const SAMPLER_PLACES: u32 = 1024;
/// In what `Gpu::sampler` returns: it may be one that reads finer levels.
pub const CAN_BE_FINER: u32 = 1 << 31;

/// What a file holds; none: there is no such file. One that is there and can't be read for a moment (a virus scanner has it, the system is out of
/// memory) is tried again for a third of a second before that is an error: whoever took it for a missing one would begin it anew, and all it
/// holds would be gone. (From another port.)
pub fn read_there(p: &std::path::Path) -> std::io::Result<Option<Vec<u8>>> {
    let mut tries = 0;
    loop {
        match std::fs::read(p) {
            Ok(b) => return Ok(Some(b)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) if tries == 10 => return Err(e),
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(30)),
        }
        tries += 1;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageKind {
    D2,
    D3,
}

/// What an image is used for.
pub mod usage {
    pub const SAMPLED: u32 = 1;
    pub const STORAGE: u32 = 2;
    pub const COLOR: u32 = 4;
    pub const DEPTH: u32 = 8;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageDesc {
    pub kind: ImageKind,
    pub format: Format,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub layers: u32,
    pub mips: u32,
    pub samples: u32,
    pub usage: u32,
    pub cube: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViewKind {
    D2,
    D2Array,
    Cube,
    CubeArray,
    D3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ViewDesc {
    pub kind: ViewKind,
    pub format: Format,
    pub mip: u32,
    pub mips: u32,
    pub layer: u32,
    pub layers: u32,
    /// Seen as depth (or stencil) and not as colour.
    pub stencil: bool,
    /// Which channel each component reads: 0-3, 4 zero, 5 one.
    pub swizzle: [u8; 4],
    pub usage: u32,
}

pub const IDENTITY: [u8; 4] = [0, 1, 2, 3];

/// Stages of programs.
pub mod stages {
    pub const VERTEX: u8 = 1;
    pub const PIXEL: u8 = 2;
    pub const COMPUTE: u8 = 4;
    pub const ALL: u8 = 7;
}

/// An access and, where programs make it, the stages they run in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Use {
    pub access: Access,
    pub stages: u8,
}
impl Use {
    pub const NOTHING: Use = Use { access: Access::Nothing, stages: 0 };
    pub const fn new(access: Access, stages: u8) -> Use {
        Use { access, stages }
    }
    /// Whether it may change what it touches.
    pub const fn writes(self) -> bool {
        matches!(self.access, Access::Storage | Access::Apart | Access::Others | Access::Color | Access::Depth | Access::DepthHalf | Access::CopyTo | Access::Build)
    }
}
impl From<Access> for Use {
    fn from(access: Access) -> Use {
        Use { access, stages: stages::ALL }
    }
}

/// What an access needs to have happened before it, and leaves behind it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Access {
    /// Contents that don't matter (a new image, or one written whole next).
    #[default]
    Nothing,
    /// Read by shaders of any stage.
    Read,
    /// Read and written by shaders.
    Storage,
    /// The same, by programs each of which writes places of its own: they may run at the same time.
    Apart,
    /// Whatever code that isn't ours does with it (an upscaler's, which also clears and copies); in the layout for any use.
    Others,
    Color,
    Depth,
    /// Tested against, and read by shaders, at once.
    DepthRead,
    /// The same, while the stencil beside it is written.
    DepthHalf,
    CopyFrom,
    CopyTo,
    Present,
    /// Vertices, indices, constants, and what programs read of buffers. (Not the arguments of draws: a barrier that names those
    /// costs NVIDIA's cards 4 to 9 us, any other 0.9. Measured by other ports.)
    Input,
    /// Arguments of indirect draws and dispatches, and what says whether something is drawn, alone.
    Indirect,
    /// Both of these.
    Arguments,
    /// Trees being built: they, their scratch memory, and the triangles and places they are built from.
    Build,
    /// Trees asked by programs.
    Trace,
    /// Read by the processor, once the submission is over. (Buffers it sees.)
    Host,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Filter {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Wrap {
    Repeat,
    Mirror,
    Clamp,
    Border,
    MirrorOnce,
}

/// Comparisons, in the order every interface numbers them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Compare {
    Never,
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

impl Compare {
    pub fn from_index(i: u32) -> Compare {
        use Compare::*;
        [Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always][i as usize & 7]
    }
}

/// A sampler (floats by their bits, so that it can be a key).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerDesc {
    pub min: Filter,
    pub mag: Filter,
    pub mip: Filter,
    pub wrap: [Wrap; 3],
    pub anisotropy: u8,
    pub compare: Option<Compare>,
    pub bias: u32,
    pub min_lod: u32,
    pub max_lod: u32,
    pub border: [u32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Blend {
    pub enable: bool,
    /// Direct3D 11's numbers of the factors and operations: source, destination, operation; then for alpha.
    pub color: [u8; 3],
    pub alpha: [u8; 3],
    pub mask: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Topology {
    Points,
    Lines,
    LineStrip,
    #[default]
    Triangles,
    TriangleStrip,
    /// Patches of so many control points.
    Patches(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Attribute {
    pub location: u8,
    pub buffer: u8,
    pub format: Format,
    pub offset: u16,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct VertexLayout {
    pub attributes: Vec<Attribute>,
    /// (buffer, bytes between elements, advanced per instance).
    pub buffers: Vec<(u8, u16, bool)>,
}

/// All that is fixed in a pipeline. What isn't here is set while recording: viewport, scissor, culling, winding, depth and
/// stencil tests, depth bias, blend constants, the topology within its class.
#[derive(Clone, Default)]
pub struct PipelineDesc<'a> {
    pub vertex: Option<&'a Module>,
    pub control: Option<&'a Module>,
    pub evaluation: Option<&'a Module>,
    pub geometry: Option<&'a Module>,
    pub pixel: Option<&'a Module>,
    pub layout: VertexLayout,
    pub topology: Topology,
    pub blend: [Blend; 8],
    pub colors: [Format; 8],
    pub depth: Format,
    pub samples: u8,
    pub wireframe: bool,
    pub clamp_depth: bool,
    pub alpha_to_coverage: bool,
    /// Nothing goes on to the rasterizer: for programs that only write buffers.
    pub undrawn: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min: f32,
    pub max: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct StencilFace {
    /// Direct3D 11's numbers, less one: fail, depth fail, pass.
    pub ops: [u8; 3],
    pub compare: u8,
}

/// The state set while recording.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasterState {
    pub cull_front: bool,
    pub cull_back: bool,
    pub front_ccw: bool,
    pub bias: [f32; 3],
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: Compare,
    pub stencil: bool,
    pub stencil_read: u8,
    pub stencil_write: u8,
    pub front: StencilFace,
    pub back: StencilFace,
    pub stencil_ref: u8,
}

/// What happens to a target when a pass begins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Load {
    Keep,
    Discard,
    Clear([f32; 4]),
}

/// A part of an image a copy touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub mip: u32,
    pub layer: u32,
    pub layers: u32,
    pub offset: [i32; 3],
    pub size: [u32; 3],
}

/// Where the driver's own dump of a lost device goes, if it gives one.
pub(crate) static DUMPS: std::sync::OnceLock<(std::path::PathBuf, fn(&mut [u8]))> = std::sync::OnceLock::new();
/// `clean`: takes out of it what is nobody's business, before it is written.
pub fn dumps_to(folder: std::path::PathBuf, clean: fn(&mut [u8])) {
    DUMPS.set((folder, clean)).ok();
}

/// Where messages of this crate go.
pub type Log = fn(level: u8, text: &str);
static LOG: std::sync::OnceLock<Log> = std::sync::OnceLock::new();
pub fn set_log(f: Log) {
    LOG.set(f).ok();
}
/// Writes a message the way this crate's own go (0 a note, 1 a warning, 2 an error).
pub fn say(level: u8, text: &str) {
    log(level, format_args!("{text}"));
}
pub(crate) fn log(level: u8, text: std::fmt::Arguments) {
    match LOG.get() {
        Some(f) => f(level, &text.to_string()),
        None => eprintln!("gpu: {text}"),
    }
}
#[macro_export]
#[doc(hidden)]
macro_rules! gpu_log {
    ($l:expr, $($a:tt)*) => { $crate::log($l, format_args!($($a)*)) };
}
