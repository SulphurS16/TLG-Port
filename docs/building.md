# Building from source

[Back to the main page](../README.md)

You need Windows, [Rust](https://rustup.rs) 1.88 or newer and the C++ build tools of Visual Studio 2022.

```
cargo build --release -p tlg -p tlg-launcher
```

The programs are then in `target/release`. They also need these files beside them. Take them from the [latest release](https://github.com/SulphurS16/TLG-Port/releases/latest) or build them yourself.

| File | What it is |
| --- | --- |
| `SDL3.dll` | SDL 3, built from its own sources with `tools/sdl/build.sh` |
| `upscalers` | AMD's and Intel's libraries for FSR and XeSS |

No game files, game code or keys are in the sources or needed to build them.
