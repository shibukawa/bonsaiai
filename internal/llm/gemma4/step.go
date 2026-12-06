package gemma4

// The inputs of a step that only a run makes (llm.Cached's StepInputs, llm.Paged's
// PagedStepInputs): model-recipes.yaml leaves this file out of the exports' CodeHash
// (!internal/llm/gemma4/step.go), and the package's other files must not use what it defines.

import "github.com/shibukawa/bonsaiai/internal/llm/blocks"

// StepInputs gives the masks and rotary tables of a step of valid tokens from pos (llm.Cached),
// one of each per layer type. Query t (position pos+t) sees cached position j < pos and step
// token u <= t, and in a sliding layer only those less than the window behind it. A sliding
// layer's cache is a ring when the window is shorter than the cache: slot j holds the latest
// position before pos congruent to j.
func (c *Config) StepInputs(pos, valid, q, cache int) map[string][]float32 {
	return c.stepInputs(pos, q, cache, false)
}

func (c *Config) stepInputs(pos, q, cache int, paged bool) map[string][]float32 {
	out := map[string][]float32{}
	for _, lt := range c.LayerTypes {
		if _, done := out["rope_cos_"+lt]; done {
			continue
		}
		if paged && lt == "full_attention" {
			out["rope_cos_"+lt], out["rope_sin_"+lt] = blocks.RopeValues(c.RopeInvFreq(lt), pos, q, c.headDim(lt))
			continue
		}
		window := 0
		if lt == "sliding_attention" {
			window = c.SlidingWindow
		}
		out["mask_"+lt] = blocks.StepMask(pos, q, cache, window)
		out["rope_cos_"+lt], out["rope_sin_"+lt] = blocks.RopeValues(c.RopeInvFreq(lt), pos, q, c.headDim(lt))
	}
	return out
}

// PagedStepInputs is StepInputs for a program split at its attention (llm.Paged): the full
// attention layers' rotary tables without their mask, which the host's attention makes.
func (c *Config) PagedStepInputs(pos, valid, q, cache int) map[string][]float32 {
	return c.stepInputs(pos, q, cache, true)
}
