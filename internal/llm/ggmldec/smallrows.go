package ggmldec

import devenv "github.com/shibukawa/bonsaiai/internal/dev"

// hmxMinRows is the most rows ggml-hexagon's matrix products take on HVX
// (HTP_MM_HMX_MIN_NROWS); from one more they take HMX.
const hmxMinRows = 4

// f16Rows is the most rows of a call whose matrix products ask for f32 accumulation.
const f16Rows = 32

// decoderCheckRowsN is the most tokens a check of drafts of a dense model on decoder's graphs
// reads: with smallRowsF32, 8 rows cost what 4 do (Gemma 4 E2B 1.67 steps, LFM3-1.7B 1.76,
// PLaMo 3 Translate 0.8B 1.55), 32 rows about 2 (Gemma 4 1.98, LFM3 2.04); chat's draftGrow reads 8
// and 32 only where the drafts keep coming right (docs/design/qualcomm-hexagon.md).
const decoderCheckRowsN = 32

// smallRowsF32 is whether a call of n rows asks its matrix products for f32 accumulation: 5 to
// f16Rows rows (BONSAIAI_DEV=ggml.f16rows=N: to N, 0 for none). ggml-hexagon then takes its FP16
// HMX kernels, not W8A8, whose int8 activations and per-call weight rescaling (FWHT for Q8_0)
// cost a check of drafts more and part further from the CPU's logits. Prompts keep W8A8,
// faster over hundreds of rows (LFM3-1.7B: 2048 tokens 0.24 s against 0.44 in FP16).
func smallRowsF32(n int) bool {
	return n > hmxMinRows && n <= devenv.Int("ggml.f16rows", f16Rows)
}

// decoderCheckRows is the most tokens a check of drafts of a model on decoder's graphs reads:
// def, or decoderCheckRowsN when def is 0; BONSAIAI_DEV=ggml.checkrows=N over both (2 to maxCheckRows).
func decoderCheckRows(def int) int {
	if def == 0 {
		def = decoderCheckRowsN
	}
	return max(2, min(maxCheckRows, devenv.Int("ggml.checkrows", def)))
}

// maxCheckRows is the most tokens ggml.checkrows asks a check of drafts to read.
const maxCheckRows = 32
