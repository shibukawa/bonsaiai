package depth

import "github.com/shibukawa/bonsaiai/internal/llm"

// This file holds what the depth models (DA3, MoGe-2) do differently on an NPU other than Apple's,
// Intel's and AMD's: the Core AI versions do not hash it (model-recipes.yaml apple.code), so that
// a change for that NPU asks for no new version of the Core AI exports (internal/recipe
// TestAppleCodeNamesNoOtherNPU).

func init() {
	// the Hexagon NPU's export of its own (NAME-vN.qnn), Core ML packages its programs lower from
	// as they load: MoGe-2's ViT says what it is there (moge's vitArch), which the coreml export
	// of the CPU does not
	ownFormats[llm.BackendQNN] = true
}
