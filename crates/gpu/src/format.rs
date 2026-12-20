//! Formats, by the numbers of DXGI_FORMAT: the vocabulary most engines already speak.

#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
pub struct Format(pub u8);

impl std::fmt::Debug for Format {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatClass {
    Color,
    Depth,
    DepthStencil,
    /// 4x4 blocks.
    Block,
    None,
}

#[rustfmt::skip]
const NAMES: [&str; 100] = [
    "none", "rgba32", "rgba32f", "rgba32ui", "rgba32i", "rgb32", "rgb32f", "rgb32ui", "rgb32i", "rgba16", "rgba16f", "rgba16un", "rgba16ui", "rgba16sn", "rgba16i",
    "rg32", "rg32f", "rg32ui", "rg32i", "r32g8x24", "d32fs8", "r32fx8x24", "x32g8ui", "rgb10a2", "rgb10a2un", "rgb10a2ui", "r11g11b10f", "rgba8", "rgba8un", "rgba8srgb",
    "rgba8ui", "rgba8sn", "rgba8i", "rg16", "rg16f", "rg16un", "rg16ui", "rg16sn", "rg16i", "r32", "d32f", "r32f", "r32ui", "r32i", "r24g8", "d24s8", "r24x8", "x24g8ui",
    "rg8", "rg8un", "rg8ui", "rg8sn", "rg8i", "r16", "r16f", "d16", "r16un", "r16ui", "r16sn", "r16i", "r8", "r8un", "r8ui", "r8sn", "r8i", "a8un", "r1", "rgb9e5",
    "rg8bg8", "gr8gb8", "bc1", "bc1un", "bc1srgb", "bc2", "bc2un", "bc2srgb", "bc3", "bc3un", "bc3srgb", "bc4", "bc4un", "bc4sn", "bc5", "bc5un", "bc5sn", "b5g6r5", "b5g5r5a1",
    "bgra8un", "bgrx8un", "xr", "bgra8", "bgra8srgb", "bgrx8", "bgrx8srgb", "bc6h", "bc6hu", "bc6hs", "bc7", "bc7un", "bc7srgb",
];

/// Bytes of a texel, or of a block.
#[rustfmt::skip]
const BYTES: [u8; 100] = [
    0, 16, 16, 16, 16, 12, 12, 12, 12, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 4, 4, 4, 8, 8, 8, 16, 16, 16, 16, 16, 16, 8, 8, 8, 16, 16, 16, 2, 2, 4, 4, 4, 4, 4, 4, 4,
    16, 16, 16, 16, 16, 16,
];

impl Format {
    pub const NONE: Format = Format(0);
    pub const RGBA16F: Format = Format(10);
    pub const RGBA8: Format = Format(28);
    pub const RGBA8_SRGB: Format = Format(29);
    pub const BGRA8: Format = Format(87);
    pub const D32F: Format = Format(40);
    pub const R32UI: Format = Format(42);
    pub const R32F: Format = Format(41);

    pub fn name(self) -> &'static str {
        NAMES.get(self.0 as usize).copied().unwrap_or("?")
    }

    pub fn bytes(self) -> u32 {
        BYTES.get(self.0 as usize).copied().unwrap_or(0) as u32
    }

    pub fn class(self) -> FormatClass {
        match self.0 {
            1..=18 | 23..=38 | 41..=43 | 48..=54 | 56..=69 | 85..=93 => FormatClass::Color,
            39 | 40 | 55 => FormatClass::Depth, // (39, r32, is colour unless the image is a depth target)
            19..=22 | 44..=47 => FormatClass::DepthStencil,
            70..=84 | 94..=99 => FormatClass::Block,
            _ => FormatClass::None,
        }
    }

    pub fn is_block(self) -> bool {
        self.class() == FormatClass::Block
    }

    /// The family a format belongs to: its typeless member.
    pub fn family(self) -> Format {
        Format(match self.0 {
            1..=4 => 1,
            5..=8 => 5,
            9..=14 => 9,
            15..=18 => 15,
            19..=22 => 19,
            23..=25 => 23,
            27..=32 => 27,
            33..=38 => 33,
            39..=43 => 39,
            44..=47 => 44,
            48..=52 => 48,
            53..=59 => 53,
            60..=65 => 60,
            70..=72 => 70,
            73..=75 => 73,
            76..=78 => 76,
            79..=81 => 79,
            82..=84 => 82,
            87 | 90 | 91 => 90,
            88 | 92 | 93 => 92,
            94..=96 => 94,
            97..=99 => 97,
            x => x,
        })
    }

    pub fn is_typeless(self) -> bool {
        self.family() == self && !matches!(self.0, 0 | 26 | 66..=69 | 85 | 86 | 89)
    }

    /// The depth format of a depth target of this format or family.
    pub fn depth(self) -> Format {
        Format(match self.family().0 {
            19 | 44 => 20,
            39 => 40,
            53 => 55,
            _ => 0,
        })
    }

    /// What an image that is never a depth target has in place of a depth format: the same bits as a colour.
    pub fn color(self) -> Format {
        Format(match self.0 {
            40 => 41,
            55 => 56,
            x => x,
        })
    }

    /// The linear and the sRGB member of a family that has both.
    pub fn srgb_pair(self) -> Option<(Format, Format)> {
        Some(match self.family().0 {
            27 => (Format(28), Format(29)),
            70 => (Format(71), Format(72)),
            73 => (Format(74), Format(75)),
            76 => (Format(77), Format(78)),
            90 => (Format(87), Format(91)),
            92 => (Format(88), Format(93)),
            97 => (Format(98), Format(99)),
            _ => return None,
        })
    }

    /// The same, if this is one of the two.
    pub fn srgb_twins(self) -> Option<(Format, Format)> {
        self.srgb_pair().filter(|p| self == p.0 || self == p.1)
    }

    pub fn is_srgb(self) -> bool {
        self.srgb_pair().is_some_and(|p| p.1 == self)
    }

    /// Rows of blocks (or texels) and bytes per row for a size in texels.
    pub fn rows(self, width: u32, height: u32) -> (u32, u32) {
        if self.is_block() { (height.div_ceil(4), width.div_ceil(4) * self.bytes()) } else { (height, width * self.bytes()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn twins_are_the_two_themselves() {
        assert_eq!(Format(28).srgb_twins(), Some((Format(28), Format(29))));
        assert_eq!(Format(29).srgb_twins(), Some((Format(28), Format(29))));
        // Neither the family without a type nor its other members.
        assert_eq!(Format(27).srgb_twins(), None);
        assert_eq!(Format(31).srgb_twins(), None);
        assert_eq!(Format(87).srgb_twins(), Some((Format(87), Format(91))));
    }
}
