#!/bin/bash
# Builds AMD FastFlowLM's Qwen4 decode overlay (MIT; https://github.com/ROCm/FastFlowLM, tag v1.0.15,
# flm-dev-kit/FLM_Xclbin/Qwen4/decode_layer) with bonsaiai's patch (qwen4-decode-layout.patch: the
# experts' gate | up units in bonsaiai's layout, internal/llm/flmdec.GUUnit), for internal/llm/flmdec.
#
# Needs FastFlowLM's pinned toolchain (its flm-dev-kit/FLM_Xclbin/README.md: mlir-aie of the flm_build
# branch and Peano 22.0.0.2026090201+a36c62b9) in $FLM_TOOLCHAIN (default ~/flm-toolchain).
#
#   tools/amd/flm/build.sh OUTDIR     # writes OUTDIR/decode.xclbin
set -euo pipefail
out=$(realpath -m "${1:?the output directory}")
here=$(cd "$(dirname "$0")" && pwd)
tc=${FLM_TOOLCHAIN:-$HOME/flm-toolchain}
src=$(mktemp -d)
trap 'rm -rf "$src"' EXIT
git clone -q --depth 1 --branch v1.0.15 --filter=blob:none --sparse https://github.com/ROCm/FastFlowLM.git "$src/FastFlowLM"
cd "$src/FastFlowLM"
git sparse-checkout set flm-dev-kit/FLM_Xclbin
git apply "$here/qwen4-decode-layout.patch"
export MLIR_AIE_DIR=$tc/mlir-aie PEANO_INSTALL_DIR=$tc/peano/llvm-aie
set +u  # FastFlowLM's setup reads unset variables
source flm-dev-kit/FLM_Xclbin/setup.sh
set -u
cd flm-dev-kit/FLM_Xclbin/Qwen4/decode_layer
make bitstream
mkdir -p "$out"
cp build/xclbins/decode.xclbin "$out/decode.xclbin"
echo "$out/decode.xclbin"
