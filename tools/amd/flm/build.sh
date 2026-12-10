#!/bin/bash
# Builds AMD FastFlowLM's Qwen4 overlays (MIT; https://github.com/ROCm/FastFlowLM, tag v1.0.15,
# flm-dev-kit/FLM_Xclbin/Qwen4) for internal/llm/flmdec:
#   decode.xclbin          decode_layer with bonsaiai's patch (qwen4-decode-layout.patch: the experts'
#                          gate | up units in bonsaiai's layout, internal/llm/flmdec.GUUnit)
#   prefill.xclbin         prefill_overlay as it is (the base xclbin: the cores' programs alone)
#   prefill-switch.bin     the prefill overlay's op switch as an instruction sequence (FastFlowLM's
#                          gen_switch on its generated host/op_configs.hpp), and prefill_gold.bin, its
#                          gen_dq_seq of internal/llm/flmdec/testdata/prefill_cases.txt (gzip it into
#                          testdata): both by prefill-gold.cpp, which needs XRT's headers and
#                          libxrt_coreutil ($XRT_INCLUDE, default /opt/xilinx/xrt/include; skipped
#                          without them)
# internal/llm/flmdec/overlay embeds decode.xclbin, prefill.xclbin and prefill-switch.bin
# (qwen4-decode.xclbin, qwen4-prefill.xclbin, qwen4-prefill-switch.bin).
#
# Needs FastFlowLM's pinned toolchain (its flm-dev-kit/FLM_Xclbin/README.md: mlir-aie of the flm_build
# branch and Peano 22.0.0.2026090201+a36c62b9) in $FLM_TOOLCHAIN (default ~/flm-toolchain).
#
#   tools/amd/flm/build.sh OUTDIR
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
cd ../prefill_overlay
make bitstream regs
cp build/xclbins/overlay.xclbin "$out/prefill.xclbin"
echo "$out/prefill.xclbin"
xrt=${XRT_INCLUDE:-/opt/xilinx/xrt/include}
if [ -f "$xrt/xrt/xrt_bo.h" ]; then
  g++ -std=c++20 -O1 -w -Ihost -I../../host_common -I"$xrt" "$here/prefill-gold.cpp" -o "$src/prefill-gold" \
    ${XRT_LIB:+-L"$XRT_LIB"} -l:libxrt_coreutil.so.2
  "$src/prefill-gold" switch "$out/prefill-switch.bin"
  "$src/prefill-gold" cases "$here/../../../internal/llm/flmdec/testdata/prefill_cases.txt" "$out/prefill_gold.bin"
  echo "$out/prefill-switch.bin $out/prefill_gold.bin"
else
  echo "no XRT headers in $xrt: prefill-switch.bin and prefill_gold.bin not made" >&2
fi
