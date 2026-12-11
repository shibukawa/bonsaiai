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

# qwen35: FastFlowLM's Qwen3.5-4B overlays (internal/llm/flmdec's F35) from its dev kit at commit
# c8106a2 (main after v1.0.15: the q4_k head as a guest of the layer's context, the acc16 prompt
# matmul), built as they are: tools/amd/flm/build.sh OUTDIR qwen35
if [ "${2:-}" = qwen35 ]; then
  cd "$src/FastFlowLM"
  git fetch -q --depth 1 origin c8106a253a557c6641b4de792a3281d91637efa5 && git checkout -q FETCH_HEAD
  git sparse-checkout set flm-dev-kit/FLM_Xclbin flm-dev-kit/aie2p-launchlib
  cd flm-dev-kit/FLM_Xclbin
  (cd Qwen3_5/qwen3_5_decoding && make bitstream MODEL_TYPE=QWEN3_5_4B)
  (cd Qwen3_5/lm_head_npu_bin && make bitstream MODEL_TYPE=QWEN3_5_4B_Q4K)
  (cd Qwen3_5/decode_switches && make bitstream)
  (cd dequant_mm_bfp16_acc16_512x1024 && make bitstream MODEL_TYPE=TEXT)
  (cd Qwen3_5/prefill_switches_acc16 && make bitstream)
  (cd Qwen3_5/verify_switches && make bitstream)
  cp Qwen3_5/qwen3_5_decoding/build/QWEN3_5_4B/xclbins/layer.xclbin "$out/qwen35-layer.xclbin"
  cp Qwen3_5/lm_head_npu_bin/build/QWEN3_5_4B_Q4K/xclbins/lm_head.xclbin "$out/qwen35-lmhead-q4k.xclbin"
  cp Qwen3_5/decode_switches/build/xclbins/qwen3_5_decode.switches "$out/qwen35-decode.switches"
  cp dequant_mm_bfp16_acc16_512x1024/build/TEXT/xclbins/dequant_mm.xclbin "$out/qwen35-mm-acc16.xclbin"
  cp Qwen3_5/prefill_switches_acc16/build/xclbins/qwen3_5_acc16.switches "$out/qwen35-acc16.switches"
  cp Qwen3_5/verify_switches/build/xclbins/verify.xclbin "$out/qwen35-verify.xclbin"
  cp Qwen3_5/verify_switches/build/xclbins/qwen3_5_verify.switches "$out/qwen35-verify.switches"
  echo "$out/qwen35-*"
fi
