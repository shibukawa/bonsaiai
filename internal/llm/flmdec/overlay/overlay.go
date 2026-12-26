// Package overlay holds AMD FastFlowLM's Qwen4 overlays (decode and prefill) as bonsaiai builds them: the decode overlay
// (qwen4-decode.xclbin: tools/amd/flm/build.sh, FastFlowLM v1.0.15's
// flm-dev-kit/FLM_Xclbin/Qwen4/decode_layer with tools/amd/flm/qwen4-decode-layout.patch), which
// internal/llm/flmdec drives. FastFlowLM's developer kit is MIT-licensed (LICENSE, from its
// LICENSE_RUNTIME.txt); "Powered by FastFlowLM (https://github.com/ROCm/FastFlowLM)".
package overlay

import _ "embed"

// Qwen4Decode is the overlay's xclbin.
//
//go:embed qwen4-decode.xclbin
var Qwen4Decode []byte

// License is FastFlowLM's developer kit's license (MIT), which the overlay is built from.
//
//go:embed LICENSE
var License string

// Qwen4Prefill is FastFlowLM's Qwen4 prefill overlay (FLM_Xclbin/Qwen4/prefill_overlay, built as it
// is by tools/amd/flm/build.sh): a base xclbin of the cores' programs alone.
//
//go:embed qwen4-prefill.xclbin
var Qwen4Prefill []byte

// Qwen4PrefillSwitch is the instruction sequence of the prefill overlay's op switch (FastFlowLM's
// gen_switch on its generated host/op_configs.hpp: the routes, BDs, locks and chain starts of the
// dequantizing product), as tools/amd/flm/prefill-gold.cpp writes it: the header's 4 words, then the
// commands.
//
//go:embed qwen4-prefill-switch.bin
var Qwen4PrefillSwitch []byte

// AMD FastFlowLM's Qwen3.5-4B overlays (tools/amd/flm/build.sh qwen35: its dev kit at commit
// c8106a2, FLM_Xclbin/Qwen3_5 and dequant_mm_bfp16_acc16_512x1024, built as they are), which
// internal/llm/flmdec's F35 drives: the decode layer (Qwen3_5/qwen3_5_decoding, MODEL_TYPE QWEN3_5_4B),
// the q4_k LM head (Qwen3_5/lm_head_npu_bin, QWEN3_5_4B_Q4K), the switches that run the head as a guest
// of the layer's context (Qwen3_5/decode_switches), the prompt's acc16 matmul
// (dequant_mm_bfp16_acc16_512x1024, TEXT) and the switches of its guests, the short convolution, the
// Gated DeltaNet and the attention (Qwen3_5/prefill_switches_acc16); the 8-row verify of drafts
// (Qwen3_5/verify_switches: the Gated DeltaNet and attention layers over 8 rows, the 8-row q4_k head
// and the DFlash2 drafter, one context, and the switches between them).
var (
	//go:embed qwen35-layer.xclbin
	Qwen35Layer []byte
	//go:embed qwen35-lmhead-q4k.xclbin
	Qwen35LMHead []byte
	//go:embed qwen35-decode.switches
	Qwen35DecodeSwitches []byte
	//go:embed qwen35-mm-acc16.xclbin
	Qwen35MM []byte
	//go:embed qwen35-acc16.switches
	Qwen35PromptSwitches []byte
	//go:embed qwen35-verify.xclbin
	Qwen35Verify []byte
	//go:embed qwen35-verify.switches
	Qwen35VerifySwitches []byte
)

// AMD FastFlowLM's Gemma 4 E4B overlays (tools/amd/flm/build.sh gemma4: its dev kit at commit
// c8106a2, FLM_Xclbin/Gemma4, built as they are for MODEL_TYPE GEMMA4_E4B), which
// internal/llm/flmdec's G4 drives: the decode layer (Gemma4/decoding) and the LM head
// (Gemma4/lm_head_npu_bin: the final norm, the head in Q4_1, the logits' softcap); and the fused
// prefill overlay (Gemma4/fused_prefill, MODEL_TYPE gemma4: the Q4_1 or bf16 matmul, the full
// and the sliding attention in one xclbin, E2B's and E4B's alike); and the 8-column Q4_1 prefill
// GEMM (dequant_mm_Q4_1_bfp16, MODEL_TYPE GEMMA4_E4B: X as block float, each weight tile
// dequantized once); the standalone prefill attentions (Gemma4/attention_DH_512_prefill and
// attention_DH_256_prefill, GEMMA4_E4B: the whole array each).
var (
	//go:embed gemma4-e4b-attn512.xclbin
	Gemma4E4BAttn512 []byte
	//go:embed gemma4-e4b-attn256.xclbin
	Gemma4E4BAttn256 []byte
	//go:embed gemma4-e4b-mm.xclbin
	Gemma4E4BMM []byte
	//go:embed gemma4-e4b-layer.xclbin
	Gemma4E4BLayer []byte
	//go:embed gemma4-e4b-lmhead.xclbin
	Gemma4E4BLMHead []byte
	//go:embed gemma4-prefill.xclbin
	Gemma4Prefill []byte
)
