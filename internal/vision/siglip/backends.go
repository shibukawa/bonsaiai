package siglip

import "github.com/shibukawa/bonsaiai/internal/llm"

// This file holds what SigLIP 2 does differently on an NPU other than Apple's and AMD's: the Core
// AI versions do not hash it (model-recipes.yaml apple.code), so that a change for that NPU asks
// for no new version of the Core AI exports (internal/recipe TestAppleCodeNamesNoOtherNPU).

func init() {
	// the Hexagon NPU's export (NAME-vN.qnn): the towers' Core ML packages, which it lowers as
	// they load (an export of Format coreml would open Apple's Neural Engine)
	ownFormats[llm.BackendQNN] = true
}
