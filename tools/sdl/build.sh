#!/usr/bin/env bash
# Builds SDL 3's library from SDL's official source release into local/native/sdl3/out (SDL3_OUT=<another folder than local/native/sdl3>). The launcher loads it when it starts (crates/sdl): from
# beside its program, as in a download, else from there. (From another port, tools/sdl/build.sh.)
#   tools/sdl/build.sh <SDL3-3.4.22.tar.gz>     (github.com/libsdl-org/SDL/releases, release-3.4.22; its SHA-256 is checked)
# Needs CMake (4.4.3 here) and Ninja (1.13.2) on PATH, or CMAKE= and NINJA=; on Windows Visual Studio's C compiler (VCVARS=<its vcvars64.bat>, else the Build Tools'
# usual place). Elsewhere the system's C compiler.
set -e
cd "$(dirname "$0")/../.."
src=${1:?the .tar.gz of the release}; want=60311d7eb782ba4db8dcf29c01c25e04071973a464a31dd96016dcdbe3ec9427
[ "$(sha256sum "$src" | cut -d' ' -f1)" = "$want" ] || { echo "$src is not SDL 3.4.22's release (SHA-256)" >&2; exit 1; }
out=${SDL3_OUT:-local/native/sdl3}; rm -rf "$out/src" "$out/build"; mkdir -p "$out/src" "$out/out"
tar -xzf "$src" -C "$out/src"
CMAKE=${CMAKE:-cmake}; NINJA=${NINJA:-ninja}
flags="-S $out/src/SDL3-3.4.22 -B $out/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSDL_SHARED=ON -DSDL_STATIC=OFF -DSDL_TEST_LIBRARY=OFF -DSDL_TESTS=OFF -DSDL_EXAMPLES=OFF"
case "$(uname -s)" in
MINGW* | MSYS* | CYGWIN*)
    # (No runtime library of Visual Studio's for players to install, and nothing of this PC's folders in it: what the compiler finds in CL it does as well.)
    flags="$flags -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"; here=$(cygpath -aw "$out/src/SDL3-3.4.22")
    vc=${VCVARS:-C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat}
    printf '@call "%s" >nul\r\n@set CL=/d1trimfile:"%s\\\\"\r\n@"%s" %s -DCMAKE_MAKE_PROGRAM="%s" || exit /b 1\r\n@"%s" -C %s || exit /b 1\r\n' "$(cygpath -w "$vc")" "$here" "$(cygpath -w "$(command -v "$CMAKE")")" "$flags" "$(cygpath -m "$(command -v "$NINJA")")" "$(cygpath -w "$(command -v "$NINJA")")" "$out/build" > "$out/build.cmd"
    cmd //c "$(cygpath -w "$out/build.cmd")"
    lib=SDL3.dll ;;
Darwin) "$CMAKE" $flags -DCMAKE_MAKE_PROGRAM="$NINJA" && "$NINJA" -C "$out/build"; lib=libSDL3.0.dylib ;;
*) "$CMAKE" $flags -DCMAKE_MAKE_PROGRAM="$NINJA" && "$NINJA" -C "$out/build"; lib=libSDL3.so.0 ;;
esac
cp -L "$out/build/$lib" "$out/out/$lib"
echo "$out/out/$lib"
