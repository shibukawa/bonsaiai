package lfm3

// The inputs of a step that only a run makes (llm.Cached's StepInputs, llm.Paged's
// PagedStepInputs): model-recipes.yaml leaves this file out of the exports' CodeHash
// (!internal/llm/lfm3/step.go), and the package's other files must not use what it defines.

import "github.com/shibukawa/bonsaiai/internal/llm/blocks"

// StepInputs gives the masks and rotary tables of a step of valid tokens from pos (llm.Cached).
// Query t (position pos+t) sees cached position j < pos and step token u <= t, and in a sliding
// layer only those less than the window behind it. A sliding layer's cache is a ring when the
// window is shorter than the cache: slot j holds the latest position before pos congruent to j.
// A cache in chunks (llm.CacheChunks) has the mask in parts: mask_TYPE_cJ over each chunk and
// mask_TYPE_self over the step's tokens.
func (c *Config) StepInputs(pos, valid, q, cache int) map[string][]float32 {
	return c.stepInputs(pos, q, cache, false)
}

// PagedStepInputs is StepInputs for a program split at its attention (llm.Paged): the full
// attention layers' rotary tables without their masks, which the host's attention makes.
func (c *Config) PagedStepInputs(pos, valid, q, cache int) map[string][]float32 {
	return c.stepInputs(pos, q, cache, true)
}

func (c *Config) stepInputs(pos, q, cache int, paged bool) map[string][]float32 {
	out := map[string][]float32{}
	for _, lt := range c.LayerTypes {
		if _, done := out["rope_cos_"+lt]; done || lt == "conv" {
			continue
		}
		if paged && lt == "full_attention" {
			out["rope_cos_"+lt], out["rope_sin_"+lt] = blocks.RopeValues(c.RopeInvFreq(lt), pos, q, c.HeadDim)
			continue
		}
		window := 0
		if lt == "sliding_attention" {
			window = c.SlidingWindow
		}
		blocks.PutStepMask(out, lt, pos, q, cache, window)
		out["rope_cos_"+lt], out["rope_sin_"+lt] = blocks.RopeValues(c.RopeInvFreq(lt), pos, q, c.HeadDim)
	}
	return out
}
