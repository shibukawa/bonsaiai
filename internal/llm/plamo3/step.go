package plamo3

// The inputs of a step that only a run makes (llm.Cached's StepInputs, llm.Paged's
// PagedStepInputs): model-recipes.yaml leaves this file out of the exports' CodeHash
// (!internal/llm/plamo3/step.go), and the package's other files must not use what it defines.

import "github.com/shibukawa/bonsaiai/internal/llm/blocks"

// StepInputs gives the masks and rotary tables of a step of valid tokens from pos (llm.Cached),
// one of each for the sliding and the full layers. Query t (position pos+t) sees cached position
// j < pos and step token u <= t, and in a sliding layer only those less than the window behind
// it. A sliding layer's cache is a ring when the window is shorter than the cache: slot j holds
// the latest position before pos congruent to j.
func (c *Config) StepInputs(pos, valid, q, cache int) map[string][]float32 {
	return c.stepInputs(pos, q, cache, false)
}

func (c *Config) stepInputs(pos, q, cache int, paged bool) map[string][]float32 {
	out := map[string][]float32{}
	for _, full := range []bool{false, true} {
		lt := layerType(full)
		if !c.has(full) {
			continue
		}
		out["rope_cos_"+lt], out["rope_sin_"+lt] = blocks.RopeValues(c.RopeInvFreq(full), pos, q, c.HeadDim)
		if paged && full {
			continue // the host's attention masks
		}
		window := 0
		if !full {
			window = c.Window
		}
		out["mask_"+lt] = blocks.StepMask(pos, q, cache, window)
	}
	return out
}

// PagedStepInputs is StepInputs for a program split at its attention (llm.Paged): the full
// attention layers' rotary tables without their mask, which the host's attention makes.
func (c *Config) PagedStepInputs(pos, valid, q, cache int) map[string][]float32 {
	return c.stepInputs(pos, q, cache, true)
}
