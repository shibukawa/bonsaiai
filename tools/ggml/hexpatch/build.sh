#!/bin/sh
# build.sh LLAMACPP OUT: build LLAMACPP's ggml-hexagon (host DLLs and the v81 HTP skel), copy it into
# OUT and sign the skel's catalog with the certificate THUMBPRINT (CurrentUser\My). See README.md.
set -e
S=$(cd "$1" && pwd); mkdir -p "$2"; O=$(cd "$2" && pwd)
: "${THUMBPRINT:?the signing certificate's thumbprint}"
SDK=${HEXAGON_SDK_ROOT:-C:\\Qualcomm\\Hexagon_SDK\\6.7.0.0}
VS=${VS_ROOT:-C:\\Program Files\\Microsoft Visual Studio\\18\\Community}
K=${WINDOWS_KITS_BIN:-/c/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0}
cat > "$O/build.cmd" <<CMD
@echo off
call "$VS\\VC\\Auxiliary\\Build\\vcvarsarm64.bat" >nul || exit /b 1
set "PATH=C:\\Program Files\\LLVM\\bin;$VS\\Common7\\IDE\\CommonExtensions\\Microsoft\\CMake\\Ninja;%PATH%"
set "HEXAGON_SDK_ROOT=$SDK"
set "HEXAGON_TOOLS_ROOT=$SDK\\tools\\HEXAGON_Tools\\21.0.04"
set "WINDOWS_SDK_BIN=$(cygpath -w "$K")"
cd /d "$(cygpath -w "$S")" || exit /b 1
if not exist build-wos\\CMakeCache.txt (
  cmake --preset arm64-windows-snapdragon-release -B build-wos -DGGML_OPENCL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF || exit /b 1
)
cmake --build build-wos --target ggml ggml-hexagon ggml-cpu htp-v81 -j 10 || exit /b 1
CMD
cmd //c "$(cygpath -w "$O/build.cmd")" > "$O/build.log" 2>&1 || { tail -30 "$O/build.log"; exit 1; }
rm -f "$O"/*.cat
cp "$S"/build-wos/bin/ggml-base.dll "$S"/build-wos/bin/ggml-cpu.dll "$S"/build-wos/bin/ggml-hexagon.dll "$S"/build-wos/bin/ggml.dll "$O"/
cp "$S"/build-wos/ggml/src/ggml-hexagon/libggml-htp-v81.so "$O"/
sed -e '/v73\|v75\|v79\|v85/d' "$S"/ggml/src/ggml-hexagon/libggml-htp.inf > "$O"/libggml-htp.inf
"$K/x86/Inf2Cat.exe" /driver:"$(cygpath -w "$O")" /os:10_25H2_ARM64 > /dev/null
"$K/arm64/signtool.exe" sign //q //fd sha256 //sha1 "$THUMBPRINT" //s My "$(cygpath -w "$O")\\libggml-htp.cat"
echo "built and signed: $O"
