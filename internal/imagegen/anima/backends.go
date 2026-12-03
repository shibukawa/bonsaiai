package anima

import (
	"github.com/shibukawa/bonsaiai/internal/imagegen/anima/mil"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

// This file holds what Anima does differently on an NPU other than Apple's and Intel's: the Core
// AI versions do not hash it (model-recipes.yaml apple.code), so that a change for that NPU asks
// for no new version of the Core AI exports (internal/recipe TestAppleCodeNamesNoOtherNPU).

func init() {
	// Qualcomm's Hexagon NPU: Core ML packages that internal/qnn/qnnlower lowers as they load,
	// the DiT's attention as Intel's (heads together, the queries in chunks: at 1024 x 1024 a
	// block's self-attention took 37 ms so, chunks of 256 to 4096 queries alike; qnnlower's
	// TestImageAttention). Its VAE stages load ahead and close in the background: a stage of
	// 1024 x 1024 took about 1.4 s to load from the compile cache and 1.1 s to free, against 0.4 s
	// to run (the VAE 15 -> 5.5 s at 1024 x 1024 on a Snapdragon X2 Plus); holding the ten instead
	// took 6.9 GB.
	otherFormats[llm.BackendQNN] = true
	mil.HeadsTogether[llm.BackendQNN] = true
	aheadStages[llm.BackendQNN] = true
	// its programs, compiled when the model is prepared, are not all loaded to be checked first:
	// the DiT's groups load in the background, two at a time, while the prompt is read (a group of
	// 1024 x 1024 takes about 1.5 s to read back, two at once 0.6 of that), the VAE's stages as
	// they run. Loading all at once took 23 s
	behind[llm.BackendQNN] = true
}
