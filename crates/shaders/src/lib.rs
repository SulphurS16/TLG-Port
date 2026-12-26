//! PS4 shader programs (Sony's `.sb` files, as a game ships them) to SPIR-V for a native renderer.
//!
//! Each program is translated once, ahead of time, from its file alone: nothing depends on a draw. The file lists the
//! resource slots the program uses (textures, samplers, constant buffers, writable resources), the kind and element type of
//! each, the constant buffers' sizes, the vertex inputs and the values passed between stages; the machine code only says in
//! which registers the descriptors of those slots arrive. So descriptors disappear: a resource access becomes an access to a
//! slot (`Entry`, `Constants`), and the renderer binds slots.
//!
//! **What a program expects to be bound** (one pipeline layout for everything):
//! * set 0, a table of descriptors shared by all programs, each binding an unbounded array: 0 sampled images, 1 samplers,
//!   2 storage images, 3 storage buffers (plain words), 4 uniform texel buffers, 5 storage texel buffers;
//! * push constants, 32 words: 16-bit indices into those arrays, two to a word, the first in the lower half; a stage's entries
//!   start at its region's first word (`Region::word`) in the order of `Shader::table`, and it declares only that region;
//! * set 1, pushed per draw: uniform buffers; a stage's constant buffers take consecutive bindings from its region's first
//!   (`Region::constant`) in the order of `Shader::constants`.
//!
//! Values passed between stages use the program's own semantics as locations, so any vertex program fits any pixel program
//! that fits it on the console. Vertex inputs stand at the location of their semantic as well.
//!
//! **Typed buffers** (`DataBuffer<float>` and the like) have their format in the view that is bound, not in the program. Nearly
//! always it is one of 32 bits per channel, and then the bits must arrive untouched: a word of a "float" stream may be a
//! packed normal, which a float fetch would flush. So a typed slot is read and written as plain words, with the elements'
//! size from the declared type (`Entry::stride`). Where the bound format is another one, the renderer asks for the slot to be
//! converted by its format (`Options::texels`, `Options::rw_texels`).
//!
//! **What a device has to offer**: indexing arrays of sampled images, storage images and storage buffers by numbers known only
//! while running (texel buffers too where slots are converted), arrays of descriptors without a size, images written without
//! naming their format, pixels demoted to helpers, groups of 1,024 threads (256 in x). Some programs need more and say so:
//! `Shader::reads_storage`, `Shader::quads`, draw parameters with `Shader::reads_base` or vertex inputs, cube arrays by the
//! kinds in the table. How many lanes a subgroup has never matters (`Shader::lanes` is 0 for all of this game's programs).
//!
//! **The tools** (`examples`): `all`, `one`, `names` and `dis` look at the programs of a pack, `validate` runs `spirv-val` over
//! them, `compile` and `offline` the drivers, and `check` compares what each gives with a model of the console.

mod emit;
mod listing;
pub mod program;
mod slots;

pub use emit::translate;
pub use listing::listing;
pub use program::{Program, ResourceKind, Stage};
pub use slots::{Constants, Entry, EntryKind, FIXED_SAMPLERS};

/// What this translator is called by what it is made of: the same as long as nothing of it changes (`build.rs`).
pub const TRANSLATOR: &str = env!("TRANSLATOR");

/// Descriptor table bindings (set 0).
pub const IMAGES: u32 = 0;
pub const SAMPLERS: u32 = 1;
pub const STORAGE_IMAGES: u32 = 2;
pub const BUFFERS: u32 = 3;
pub const TEXELS: u32 = 4;
pub const STORAGE_TEXELS: u32 = 5;
pub const SET_TABLE: u32 = 0;
pub const SET_CONSTANTS: u32 = 1;
/// Words of push constants shared by the stages of a draw (or used by one dispatch).
pub const PUSH_WORDS: u32 = 32;
/// Samplers there can be; the same ones follow in finer steps. A program that says the level itself goes by the place alone.
pub const SAMPLER_PLACES: u32 = 1024;
/// Uniform buffer bindings of set 1.
pub const CONSTANT_BINDINGS: u32 = 32;

/// Dimensions of an image as the programs declare them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Dim {
    /// Bound as a 2D image of height 1 (Metal has no other that can be written or have mips).
    D1,
    D2,
    D3,
    Cube,
    D2Array,
    CubeArray,
    D2Ms,
}

/// What kind of numbers a program reads or writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Num {
    #[default]
    Float,
    Int,
    Uint,
}

/// The part of the push constants and of the uniform buffer bindings a stage uses: first word and word count, first binding
/// and binding count. The stages of one draw never overlap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub word: u32,
    pub words: u32,
    pub constant: u32,
    pub constants: u32,
}

/// The region of a stage.
pub const fn region(stage: Stage) -> Region {
    match stage {
        Stage::Vertex => Region { word: 0, words: 10, constant: 0, constants: 12 },
        Stage::Pixel => Region { word: 10, words: 22, constant: 12, constants: 20 },
        Stage::Compute => Region { word: 0, words: 32, constant: 0, constants: 32 },
    }
}

/// What differs between devices, and the few things about what is bound that a program must know.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Options {
    /// Flush 32-bit denormals to zero, as the programs ask (needs `shaderDenormFlushToZeroFloat32`).
    pub flush_denormals: bool,
    /// Treat infinities, what is not a number and the sign of zero as the console does, instead of leaving them to the
    /// driver's shortcuts (needs `shaderSignedZeroInfNanPreserveFloat32`).
    pub keep_nan: bool,
    /// The device itself gives zeros past the end of buffers and images and drops writes there (robustness2's buffers and
    /// images). If not, the program looks first.
    pub robust: bool,
    /// Typed slots that are read through their bound format instead of as words: bit n for `t`n.
    pub texels: u128,
    /// The same for writable typed slots: bit n for `u`n.
    pub rw_texels: u16,
    /// Pixel programs: locations the vertex program beside it doesn't write. They read the value the file names for that.
    pub unfed: u32,
    /// Numbers in the program's own instructions that are read from a block of the port's instead, which is then the last of
    /// `Shader::constants` (slot `NUMBERS`): four bytes each, in this order.
    pub numbers: &'static [Number],
    /// Compute programs: one dispatch does many, each of some groups in x and one in y and z. The program finds which of them a
    /// group belongs to in a table, a storage buffer of set 0; nothing is bound in set 1. The first three push constants say
    /// where: the buffer, the row (four words) the pieces begin at, the word the groups begin at. A piece is a dispatch, in
    /// `Shader::piece_rows` rows: its push constants, then for each of `Shader::constants` the storage buffer it lies in and
    /// the row it begins at there (it has to be as large as the program takes it to be). A group is one word: its piece, and in
    /// the upper half its number within that.
    pub many: bool,
}

/// A number as a program's instructions hold it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Number {
    pub bits: u32,
    /// Only in instructions of this name; empty: wherever it stands.
    pub only: &'static str,
}

impl Shader {
    /// Rows of four words a dispatch takes in the table of `Options::many`.
    pub fn piece_rows(&self) -> usize {
        piece_rows(self.table.len(), self.constants.len())
    }
}
pub(crate) fn piece_rows(table: usize, constants: usize) -> usize {
    (table.div_ceil(2) + 2 * constants).div_ceil(4).max(1)
}

/// The slot of the block that `Options::numbers` are read from.
pub const NUMBERS: u8 = 255;

impl Default for Options {
    fn default() -> Self {
        Options { flush_denormals: true, keep_nan: true, robust: true, texels: 0, rw_texels: 0, unfed: 0, numbers: &[], many: false }
    }
}

/// When the depth and stencil tests come.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tests {
    /// After the program: it decides the depth.
    After,
    /// Before it where the device can, which changes nothing anyone sees.
    May,
    /// Before it: the program asks for that and writes memory. (The translation says so to the device.)
    Must,
}

/// A translated program.
#[derive(Clone, Debug)]
pub struct Shader {
    pub stage: Stage,
    pub spirv: Vec<u32>,
    /// What the stage's 16-bit push constant entries point to, in order.
    pub table: Vec<Entry>,
    pub constants: Vec<Constants>,
    /// Samplers that stand in the program itself, as the console's descriptors (S#): the one of table slot
    /// `FIXED_SAMPLERS` + n is the n-th.
    pub samplers: Vec<[u32; 4]>,
    /// Vertex programs: (location, number class, components) of each input that comes from a vertex buffer.
    pub vertex_inputs: Vec<(u8, Num, u8)>,
    /// Their names in the source: (location, semantic, its index).
    pub input_names: Vec<(u8, String, u8)>,
    /// Vertex programs: the program reads the draw's base vertex or base instance itself, so the draw must be given the real
    /// ones. (Programs with `vertex_inputs` need them too, for the inputs.) Its own count of vertices starts at 0 either way.
    pub reads_base: bool,
    /// Locations written for the next stage, or read from the previous one (pixel programs).
    pub locations: u32,
    /// Render targets written, and the kind of numbers each gets.
    pub targets: u8,
    pub target_numbers: [Num; 8],
    pub writes_depth: bool,
    pub discards: bool,
    pub tests: Tests,
    pub clip_distances: u32,
    /// Whether it writes buffers or images.
    pub writes: bool,
    /// Whether it reads storage images or storage texel buffers, whose format the program doesn't name (needs
    /// `shaderStorageImageReadWithoutFormat`).
    pub reads_storage: bool,
    /// Whether pixels of a quad look at each other (needs subgroup quad operations in pixel programs).
    pub quads: bool,
    /// Compute programs: threads per group, and bytes of group memory.
    pub group: [u32; 3],
    pub group_memory: u32,
    /// The lanes a compute program must have in a subgroup; 0: any number.
    pub lanes: u32,
    /// Anything here counts as a failure.
    pub warnings: Vec<String>,
}
