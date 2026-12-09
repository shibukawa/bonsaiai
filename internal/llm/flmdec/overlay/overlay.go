// Package overlay holds AMD FastFlowLM's Qwen4 decode overlay as bonsaiai builds it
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
