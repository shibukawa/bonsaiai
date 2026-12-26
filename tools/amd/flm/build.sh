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
#   tools/amd/flm/build.sh OUTDIR [qwen35 | gemma4 | gemma4-gold CONFIG.json]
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

# gemma4: FastFlowLM's Gemma 4 E4B overlays (internal/llm/flmdec's G4) from its dev kit at commit
# c8106a2, built as they are: tools/amd/flm/build.sh OUTDIR gemma4. The decode layer
# (Gemma4/decoding) and the LM head (Gemma4/lm_head_npu_bin) for GEMMA4_E4B, the fused prefill
# (Gemma4/fused_prefill, MODEL_TYPE gemma4: its per-layer inputs' bf16 matmul and the short passes'
# attention), the 8-column Q4_1 GEMM (dequant_mm_Q4_1_bfp16) and the standalone attentions
# (Gemma4/attention_DH_512_prefill, attention_DH_256_prefill) for GEMMA4_E4B. Each build's RTP
# addresses are checked against those flmdec writes (a stale one hangs the NPU).
if [ "${2:-}" = gemma4 ]; then
  cd "$src/FastFlowLM"
  git fetch -q --depth 1 origin c8106a253a557c6641b4de792a3281d91637efa5 && git checkout -q FETCH_HEAD
  git sparse-checkout set flm-dev-kit/FLM_Xclbin
  cd flm-dev-kit/FLM_Xclbin
  (cd Gemma4/decoding && make bitstream MODEL_TYPE=GEMMA4_E4B)
  (cd Gemma4/lm_head_npu_bin && make bitstream MODEL_TYPE=GEMMA4_E4B)
  (cd Gemma4/fused_prefill && make bitstream MODEL_TYPE=gemma4)
  (cd dequant_mm_Q4_1_bfp16 && make bitstream MODEL_TYPE=GEMMA4_E4B)
  (cd Gemma4/attention_DH_512_prefill && make bitstream MODEL_TYPE=GEMMA4_E4B)
  (cd Gemma4/attention_DH_256_prefill && make bitstream MODEL_TYPE=GEMMA4_E4B)
  # want DIR SYM ADDR: the build's mlir places SYM (a core's RTP buffer) at ADDR
  want() {
    local got
    got=$(grep -rhoE "address = [0-9]+ : i32[^}]*sym_name = .$2." "$1" --include='*.mlir' | grep -oE '^address = [0-9]+' | sort -u | grep -oE '[0-9]+')
    [ "$got" = "$3" ] || { echo "$1: $2 at '$got', flmdec writes $3" >&2; exit 1; }
  }
  grep -q "RTP_L_attn_qk_core_2_2 57344" Gemma4/decoding/build/GEMMA4_E4B/xclbins/rtp_addresses.txt
  want Gemma4/lm_head_npu_bin/build/GEMMA4_E4B rtp_2_0 10240
  want Gemma4/attention_DH_512_prefill/build/GEMMA4_E4B L_begin_attn_core_2_0 59520
  want Gemma4/attention_DH_256_prefill/build/GEMMA4_E4B L_begin_attn_core_2_0 61568
  want dequant_mm_Q4_1_bfp16/build/GEMMA4_E4B K_div_k_2_0 53760
  grep -q "K_div_k_2_1 53248" Gemma4/fused_prefill/build/gemma4/xclbins/rtp_addresses.txt
  cp Gemma4/decoding/build/GEMMA4_E4B/xclbins/layer.xclbin "$out/gemma4-e4b-layer.xclbin"
  cp Gemma4/lm_head_npu_bin/build/GEMMA4_E4B/xclbins/lm_head.xclbin "$out/gemma4-e4b-lmhead.xclbin"
  cp Gemma4/fused_prefill/build/gemma4/xclbins/fused_prefill.xclbin "$out/gemma4-prefill.xclbin"
  cp dequant_mm_Q4_1_bfp16/build/GEMMA4_E4B/xclbins/dequant_mm.xclbin "$out/gemma4-e4b-mm.xclbin"
  cp Gemma4/attention_DH_512_prefill/build/GEMMA4_E4B/xclbins/attn.xclbin "$out/gemma4-e4b-attn512.xclbin"
  cp Gemma4/attention_DH_256_prefill/build/GEMMA4_E4B/xclbins/attn.xclbin "$out/gemma4-e4b-attn256.xclbin"
  echo "$out/gemma4-*"
fi

# gemma4-gold: flmdec's G4 test data from FastFlowLM's host code at c8106a2
# (tools/amd/flm/build.sh OUTDIR gemma4-gold CONFIG.json): gemma4-gold.cpp (the decode layer's and
# the head's sequences on Gemma 4 E4B's CONFIG.json, MAX_L 4096: g4_gold.bin), gemma4-pre-gold.cpp
# (the fused prefill's: g4pre_gold.bin), gemma4-mm-gold.cpp (the GEMM's and its X packing:
# g4mm_gold.bin), gemma4-attn-gold.cpp (the standalone attentions': g4attn_gold.bin), and the Q4_1
# packing of cpu_q4_1.hpp (g4_q41.bin); gzip them into internal/llm/flmdec/testdata. Needs XRT's
# headers ($XRT_INCLUDE), nlohmann's json (the dev kit's FLM_DLL/include) and Boost's
# program_options ($BOOST_ROOT: include and lib).
if [ "${2:-}" = gemma4-gold ]; then
  cfg=$(realpath "${3:?the config.json of Gemma 4 E4B}")
  cd "$src/FastFlowLM"
  git fetch -q --depth 1 origin c8106a253a557c6641b4de792a3281d91637efa5 && git checkout -q FETCH_HEAD
  git sparse-checkout set flm-dev-kit/FLM_Xclbin flm-dev-kit/FLM_DLL/include flm-dev-kit/src
  K=$PWD/flm-dev-kit/FLM_Xclbin
  xrt=${XRT_INCLUDE:-/opt/xilinx/xrt/include}
  boost=${BOOST_ROOT:-/usr}
  cc() { g++ -std=c++20 -O1 -w -march=native -fopenmp "$@" -I"$K/host_common" -I"$xrt" -I"$K/../FLM_DLL/include" -I"$boost/include" \
    -l:libxrt_coreutil.so.2 "$K/../../src/lib/xrt/libaiebu.a" "$boost/lib/x86_64-linux-gnu/libboost_program_options.a"; }
  cp "$K/Gemma4/lm_head_npu_bin/host/host.cpp" "$src/lm_head_host.cpp"
  cc -I"$src" -I"$K/Gemma4/decoding/host" "$here/gemma4-gold.cpp" "$K/Gemma4/decoding/host/decoding_layer.cpp" -o "$src/g4gold"
  cc -I"$K/Gemma4/fused_prefill/host" -I"$K/Gemma4/fused_prefill/kernel" "$here/gemma4-pre-gold.cpp" -o "$src/g4pregold"
  cc -I"$K/dequant_mm_Q4_1_bfp16/host" -I"$K/dequant_mm_Q4_1_bfp16/kernel" "$here/gemma4-mm-gold.cpp" -o "$src/g4mmgold"
  cc -I"$K/Gemma4" "$here/gemma4-attn-gold.cpp" -o "$src/g4attngold"
  "$src/g4gold" "$cfg" 4096 "$out/g4_gold.bin"
  "$src/g4pregold" "$out/g4pre_gold.bin"
  "$src/g4mmgold" "$out/g4mm_gold.bin"
  "$src/g4attngold" "$out/g4attn_gold.bin"
  echo "$out/g4*_gold.bin (the Q4_1 packing's g4_q41.bin: tools/amd/flm/gemma4-q41-gold.cpp)"
fi
