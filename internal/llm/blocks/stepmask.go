package blocks

// The masks a step's inputs carry, which only a run makes (the architectures' StepInputs):
// model-recipes.yaml leaves this file out of the exports' CodeHash (!internal/llm/blocks/stepmask.go).

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// StepMask returns the additive causal mask (0 for visible keys, -1e4 otherwise) of shape
// (q, keys+q) for a step of q tokens starting at pos with a KV cache of capacity cache. When
// window > 0, a query sees at most window positions ending at itself, and when window < cache the
// cached keys are treated as a ring buffer of length window written at position mod window.
func StepMask(pos, q, cache, window int) []float32 {
	keys := cache
	if window > 0 && window < keys {
		keys = window
	}
	ring := keys < cache
	mask := make([]float32, q*(keys+q))
	for t := 0; t < q; t++ {
		p := pos + t
		row := mask[t*(keys+q):]
		for j := 0; j < keys+q; j++ {
			var key int
			var visible bool
			switch {
			case j >= keys:
				key = pos + j - keys
				visible = j-keys <= t
			case ring:
				key = pos - 1 - ((pos-1-j)%keys+keys)%keys
				visible = key >= 0
			default:
				key = j
				visible = j < pos
			}
			if window > 0 && p-key >= window {
				visible = false
			}
			if !visible {
				row[j] = -1e4
			}
		}
	}
	return mask
}

// PutStepMask writes StepMask into out under "mask_"+lt, or split across chunked KV cache inputs
// ("mask_"+lt+"_c0", ..., "mask_"+lt+"_self") when keys exceeds llm.CacheChunkOver.
func PutStepMask(out map[string][]float32, lt string, pos, q, cache, window int) {
	keys := cache
	if window > 0 && window < keys {
		keys = window
	}
	mask := StepMask(pos, q, cache, window)
	if lens, chunked := llm.CacheChunks(keys); chunked {
		part := func(name string, from, n int) {
			v := make([]float32, 0, q*n)
			for t := 0; t < q; t++ {
				v = append(v, mask[t*(keys+q)+from:t*(keys+q)+from+n]...)
			}
			out[name] = v
		}
		off := 0
		for j, l := range lens {
			part(fmt.Sprintf("mask_%s_c%d", lt, j), off, l)
			off += l
		}
		part("mask_"+lt+"_self", keys, q)
		return
	}
	out["mask_"+lt] = mask
}
