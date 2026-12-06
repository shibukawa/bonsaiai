package speech

import "github.com/shibukawa/bonsaiai/internal/llm"

// This file holds what the speech output does differently on an NPU other than Apple's and AMD's:
// the Core AI versions do not hash it (model-recipes.yaml apple.code), so that a change for that
// NPU asks for no new version of the Core AI exports (internal/recipe TestAppleCodeNamesNoOtherNPU).

func init() {
	// the text model without its head (128000 x 2048, 262 MB of int8 read a frame for logits
	// the speech output does not read)
	hiddenOnly[llm.BackendQNN] = true
}
