package qwen4

import (
	"strings"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/paged"
)

// Split at its attention (llm.Paged), the model's attention layers run on the host's cache in
// chunks, a step's cost following the conversation rather than the cache, and their indexer on
// the host too (llm.Indexed: hostIndexer), which narrows the attention's masks past DenseContext.

var (
	_ llm.Paged       = (*Config)(nil)
	_ llm.Indexed     = (*Config)(nil)
	_ llm.HostTensors = (*Config)(nil)
)

// FullLayers are the attention layers.
func (c *Config) FullLayers() []int {
	var out []int
	for i := range c.NumLayers {
		if !c.IsLinear(i) {
			out = append(out, i)
		}
	}
	return out
}

// PagedLayers are the attention layers.
func (c *Config) PagedLayers() []int { return c.FullLayers() }

// PagedShape is the attention's heads, kv heads and head size, its values' weights scaled as
// Qwen3.5's (its values are not normed either).
func (c *Config) PagedShape() paged.Shape {
	return paged.Shape{Heads: c.NumHeads, KVHeads: c.NumKVHeads, HeadDim: c.HeadDim, OutScale: 64}
}

// PagedKV is layer itself.
func (c *Config) PagedKV(layer int) int { return layer }

// MaxContext is max_position_embeddings.
func (c *Config) MaxContext() int { return c.MaxPositions }

// PagedStepInputs is StepInputs without the attention's mask and the program's indexer's inputs,
// which a program split at its attention has not.
func (c *Config) PagedStepInputs(pos, valid, q, cache int) map[string][]float32 {
	in := c.StepInputs(pos, valid, q, 0)
	for k := range in {
		if k == "mask_full_attention" || strings.HasPrefix(k, "idx_") || strings.HasPrefix(k, "mask_idx_") {
			delete(in, k)
		}
	}
	return in
}
