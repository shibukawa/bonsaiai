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
