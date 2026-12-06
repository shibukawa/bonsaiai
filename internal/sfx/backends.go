package sfx

import "github.com/shibukawa/bonsaiai/internal/llm"

// This file holds what the sound effects do differently on an NPU other than Apple's and AMD's:
// the Core AI versions do not hash it (model-recipes.yaml apple.code), so that a change for that
// NPU asks for no new version of the Core AI exports (internal/recipe TestAppleCodeNamesNoOtherNPU).

func init() {
	// The Hexagon NPU's compiler (optimization 3) takes far longer over more frames, and not
	// steadily: stage 0 over 1026 frames was still in "VTCM Allocation" after 55 min (at
	// optimization 1, 10 min 37 s; over 513 3 min 49 s, over 261 1 min 42 s), stage 1 over 801
	// after 25 min, while stage 1 over 207 took 2 min 37 s and over 405 59 s. A frame costs about
	// the same over any of them (stage 0 at optimization 1: 1.26, 1.19, 1.19 ms). These compiled
	// in 5 min 14 s, 59 s, 3 min 26 s, 1 min 41 s and 3 min 41 s and run a call in 183, 65, 75,
	// 51 and 35 ms, 0.10 to 0.17 % off the CPU interpreter (random inputs). The outputs are
	// multiples of 9, as phaseConv takes them
	dacFrames[llm.BackendQNN] = []int{261, 405, 999, 2250, 3996}
	// the attention's scale on the queries: the HTP's multiply of the self-attention's 12 x 1500 x
	// 1500 scores took 31 ms of its 39 (the queries scaled, 8.5 ms the whole; qnnlower's
	// TestDiTAttentionForms), the scale is free in the queries' norm weight
	scaledQueries[llm.BackendQNN] = true
	// the feed-forward's GELU exact: the HTP's Gelu fuses into the linear before it, where the
	// tanh form's six operations over 1500 x 8960 took 22 ms of the feed-forward's 51 (qnnlower's
	// TestFFNRows: 28.7 ms with Gelu)
	exactGELU[llm.BackendQNN] = true
	// sounds of up to 60 seconds over the window of 60 (Lengths), its groups programs of their
	// own: the HTP's context has no tensors shared between graphs (QnnTensor_createContextTensor
	// is NOT_SUPPORTED on HNRD 2.41), so the weights are in each; they compile at their first load
	windowPrograms[llm.BackendQNN] = true
}
