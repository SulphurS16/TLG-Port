# Third-party components

The port's own code is licensed under the GNU General Public License, version 3 or (at
your option) any later version ([LICENSE](LICENSE); releases up to 0.5.1 were MIT
licensed). The components below keep their own licenses, all of which allow their use in
a program under the GPL version 3 (MIT, Apache-2.0, ISC, BSD, Zlib, 0BSD; Unicode-3.0 only
in a crate used while building).

## Rust crates (fetched by Cargo, not included; versions pinned in `Cargo.lock`)

| Crate | Use | License |
| --- | --- | --- |
| windows-sys / windows | Win32 API bindings (memory, threads, WASAPI/COM, Media Foundation; the launcher's letters, shortcuts and screens) | MIT OR Apache-2.0 |
| iced-x86 | x86-64 decoding and encoding for load-time patching (TLS, SSE4a trampolines) | MIT |
| parking_lot, smallvec | synchronization primitives, inline vectors | MIT OR Apache-2.0 |
| ash | Vulkan bindings (loads `vulkan-1.dll` at run time) | MIT OR Apache-2.0 |
| rspirv / spirv | SPIR-V module builder for the GCN shader translator | Apache-2.0 |
| ruzstd | unpacking and packing what the graphics driver makes of shader programs, kept in the store of `crates/frame` | MIT |
| miniz_oxide / adler2 | zlib for PNG screenshots and the trophy icons, unpacking the launcher's updates and what the driver makes of programs | MIT OR Zlib OR Apache-2.0 / 0BSD OR MIT OR Apache-2.0 |
| ed25519-compact | the signature on the launcher's updates | MIT |
| serde_json (with serde_core, itoa, memchr, zmij) | what the release page says of a new version (the launcher) | MIT OR Apache-2.0 (memchr: Unlicense OR MIT; zmij: MIT) |
| ttf-parser | the outlines of a font's letters, for the launcher on systems other than Windows (`crates/letters`) | MIT OR Apache-2.0 |
| aes (RustCrypto; with cipher, inout, crypto-common, generic-array, typenum, cpufeatures) | AES-128 for the trophy set's encrypted names, with the player's own key | MIT OR Apache-2.0 (generic-array: MIT) |
| cc (build dependency) | compiles the vendored LibAtrac9 C sources | MIT OR Apache-2.0 |

Their dependencies are MIT and/or Apache-2.0, except libloading (ISC; it loads `vulkan-1.dll`
for ash) and unicode-ident (also Unicode-3.0; used only while building).

## In this repository

| Component | Location | Use | License |
| --- | --- | --- | --- |
| LibAtrac9 (Alex Barney), C implementation | `third_party/libatrac9` (source, licence and origin with SHA-256 in its README), unmodified | ATRAC9 decoding for NGS2 sampler voices | MIT |
| vgmstream, the HE-VAG predictor table | `crates/runtime/src/hle/libs/hevag.rs` (the table of `src/coding/psv_decoder.c`, with the notice below) | HE-VAG decoding for NGS2 sampler voices | ISC-style (below) |
| Inter (Rasmus Andersson) | `crates/letters/font/InterVariable.ttf`, unmodified | the launcher's letters on systems other than Windows, the performance overlay's everywhere | SIL Open Font License 1.1 (`Inter-LICENSE.txt` beside it) |
| License texts of crates that ship none, and of the libraries shipped beside the programs | `third_party/licenses` | for the notices in the download | iced-x86: MIT (its repository's text); rspirv, spirv: Apache-2.0 (the license text); SDL3, hidapi, FidelityFX, XeSS: their makers' own |

vgmstream's notice (its `COPYING`), for the HE-VAG predictor table:

    Copyright (c) 2008-2025 Adam Gashlin, Fastelbja, Ronny Elfert, bnnm,
                            Christopher Snowhill, NicknineTheEagle, bxaimc,
                            Thealexbarney, CyberBotX, EdnessP, et al

    Portions Copyright (c) 2004-2008, Marko Kreen
    Portions Copyright 2001-2007  jagarl / Kazunori Ueno <jagarl@creator.club.ne.jp>
    Portions Copyright (c) 1998, Justin Frankel/Nullsoft Inc.
    Portions Copyright (C) 2006 Nullsoft, Inc.
    Portions Copyright (c) 2005-2007 Paul Hsieh
    Portions Copyright (C) 2000-2004 Leshade Entis, Entis-soft.
    Portions Public Domain originating with Sun Microsystems

    Permission to use, copy, modify, and distribute this software for any
    purpose with or without fee is hereby granted, provided that the above
    copyright notice and this permission notice appear in all copies.

    THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
    WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
    MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
    ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
    WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
    ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
    OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

## Build tools (not included)

| Tool | Version | License |
| --- | --- | --- |
| Rust (rustup, `x86_64-pc-windows-msvc`) | 1.96.0 | MIT OR Apache-2.0 |
| Visual Studio 2022 Build Tools, Windows SDK | MSVC 14.44, SDK 10.0.26100 | Microsoft's; its C runtime, linked into the programs, may be passed on with them |
| CMake and Ninja (for `tools/sdl/build.sh`) | 4.4.3, 1.13.2 | BSD-3-Clause, Apache-2.0 |

## In the programs built from this repository

`tlg.exe` and `tlg-launcher.exe` contain the Rust standard library (MIT OR Apache-2.0) and the
crates and components above. Their notices are in the package's `licenses/NOTICES.txt`, beside the
text of the GPL (`LICENSE.txt`) and this file.

## Shipped beside the programs

`SDL3.dll` is loaded by both programs. The makers' upscalers in the folder `upscalers` are loaded
by `tlg.exe` for the Anti-Aliasing setting, unmodified, from the vendors' release archives. They
are not under the GPL: the port's license adds a section 7 permission to link with and ship them
under their own terms (docs/license.md).

| Component | Files | License (in the package's `licenses`) |
| --- | --- | --- |
| SDL 3.4.22, built from its official source release by `tools/sdl/build.sh` | SDL3.dll | zlib (SDL3.txt); its hidapi part BSD (hidapi-BSD.txt) |
| Intel XeSS 3.0.2 | upscalers/libxess.dll | Intel Simplified Software License (XeSS.txt; its third-party notices in XeSS-third-party.txt) |
| AMD FSR SDK 2.4.0 (FSR 3.1.6, FSR 4.1.2) | upscalers/amd_fidelityfx_loader_vk.dll, amd_fidelityfx_upscaler_vk.dll | MIT (FidelityFX.md, which lists the files under each license) |

Not shipped: NVIDIA DLSS (`nvngx_dlss.dll`, under NVIDIA's RTX SDKs license). Players who want it
have the launcher fetch it from NVIDIA's own repository after accepting NVIDIA's license, or put
their own copy in the folder. The section 7 permission covers linking with it.

NVIDIA DLSS is a trademark and/or registered trademark of NVIDIA
Corporation; Intel XeSS is a trademark of Intel Corporation; AMD FSR and FidelityFX are
trademarks of Advanced Micro Devices, Inc.

## Used from Windows at run time (not redistributed)

Vulkan (`vulkan-1.dll`, installed with the graphics driver), WASAPI, Media Foundation, XInput,
HID, the common controls and the Universal C Runtime.

## Own artwork

The application icon (`res/app.ico`, the letters TLG) is the project author's; no game
assets are used.

## The game

The Last Guardian is © Sony Interactive Entertainment Inc. The port contains none of its data
or code; each player provides their own copy.
