package moge

import "github.com/shibukawa/bonsaiai/internal/llm"

// This file holds what MoGe-2 does differently on an NPU other than Apple's, Intel's and AMD's:
// the Core AI versions do not hash it (model-recipes.yaml apple.code), so that a change for that
// NPU asks for no new version of the Core AI exports (internal/recipe TestAppleCodeNamesNoOtherNPU).

func init() {
	// the ViT's architecture in its metadata, for qnnlower's PreciseActivations: the HTP's Gelu
	// took moge-2-vits's ViT 3.7 % off the CPU interpreter (random patches), the tanh form 0.61 %
	vitArch[llm.BackendQNN] = "moge-vit"
}
