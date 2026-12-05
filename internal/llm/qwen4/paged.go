package qwen4

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/llm/paged"
	"github.com/shibukawa/bonsaiai/internal/vecops"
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

// HostTensors are the indexers' key norms, which the host's indexers read.
func (c *Config) HostTensors() []string {
	var out []string
	for _, l := range c.FullLayers() {
		out = append(out, c.layer(l)+"self_attn.indexer.k_layernorm.weight")
	}
	return out
}

// Indexers are the host's indexers of the attention layers (llm.Indexed).
func (c *Config) Indexers(w llm.Weights) (map[int]llm.Indexer, error) {
	out := map[int]llm.Indexer{}
	for _, l := range c.FullLayers() {
		name := c.layer(l) + "self_attn.indexer.k_layernorm.weight"
		v, _, err := w.Get(name)
		if err != nil {
			return nil, fmt.Errorf("qwen4: the indexer's key norm: %w", err)
		}
		if len(v) != c.IndexerHeadDim {
			return nil, fmt.Errorf("qwen4: %s has %d values, not %d", name, len(v), c.IndexerHeadDim)
		}
		out[l] = newHostIndexer(c, v)
	}
	return out, nil
}

// hostIndexer is a layer's indexer on the host (Qwen4MoeTextQSAIndexer, select_compression_indices
// with the program's rule for ties, indexer.go): the raw keys of every position written, the keys
// of the complete groups made as they are written (their mean through k_layernorm, rotated at the
// group's first position), and the choice of a query's groups by their scores.
type hostIndexer struct {
	d, heads, g, budget, dense, rot int
	norm                            []float32 // 1 + k_layernorm's weight
	eps                             float64
	inv                             []float64
	raw                             []float32 // positions × d
	keys                            []float32 // groups × d
	done                            int       // the complete groups whose keys are made
}

func newHostIndexer(c *Config, w []float32) *hostIndexer {
	norm := make([]float32, len(w))
	for i, v := range w {
		norm[i] = 1 + v
	}
	return &hostIndexer{d: c.IndexerHeadDim, heads: c.IndexerHeads, g: c.IndexerCompress, budget: c.IndexerBudget,
		dense: c.DenseContext(), rot: c.RotaryDim(), norm: norm, eps: c.NormEps, inv: blocks.DefaultRopeInvFreq(c.RopeParameters.Theta, c.RotaryDim())}
}

func (x *hostIndexer) Write(keys []byte, pos, rows int) {
	d := x.d
	if need := (pos + rows) * d; len(x.raw) < need {
		x.raw = slices.Grow(x.raw, need-len(x.raw))[:need]
	}
	vecops.F16ToF32(x.raw[pos*d:(pos+rows)*d], keys[:2*rows*d])
	// the groups from the one pos is in are made again; those complete after the write made
	x.done = min(x.done, pos/x.g)
	end := (pos + rows) / x.g
	if need := end * d; len(x.keys) < need {
		x.keys = slices.Grow(x.keys, need-len(x.keys))[:need]
	}
	for k := x.done; k < end; k++ {
		x.groupKey(k)
	}
	x.done = end
}

// groupKey makes the key of group k from its raw keys.
func (x *hostIndexer) groupKey(k int) {
	d, g := x.d, x.g
	key := x.keys[k*d : (k+1)*d]
	clear(key)
	for j := range g {
		for e, v := range x.raw[(k*g+j)*d : (k*g+j+1)*d] {
			key[e] += v
		}
	}
	var ms float64
	for e := range key {
		key[e] /= float32(g)
		ms += float64(key[e]) * float64(key[e])
	}
	r := float32(1 / math.Sqrt(ms/float64(d)+x.eps))
	for e := range key {
		key[e] *= r * x.norm[e]
	}
	// rotate_half over the first rot dimensions, at the group's first position
	half, p := x.rot/2, float64(k*g)
	for e := range half {
		cs, sn := math.Cos(p*x.inv[e]), math.Sin(p*x.inv[e])
		a, b := float64(key[e]), float64(key[e+half])
		key[e], key[e+half] = float32(a*cs-b*sn), float32(b*cs+a*sn)
	}
}

func (x *hostIndexer) Choose(q []byte, count int, keep []bool) bool {
	if count <= x.dense {
		return false
	}
	d, g := x.d, x.g
	complete := min(count/g, x.done)
	qs := make([]float32, x.heads*d)
	vecops.F16ToF32(qs, q[:2*len(qs)])
	scores := make([]float32, complete)
	scale := float32(1 / math.Sqrt(float64(d)))
	for k := range complete {
		key := x.keys[k*d : (k+1)*d]
		var sum float32
		for h := range x.heads {
			if v := dot(qs[h*d:(h+1)*d], key); v > 0 {
				sum += v
			}
		}
		scores[k] = sum * scale
	}
	for i := range keep[:count] {
		keep[i] = false
	}
	n := x.budget / g
	thr := float32(math.Inf(-1))
	if complete > n {
		s := slices.Clone(scores)
		slices.SortFunc(s, func(a, b float32) int {
			switch {
			case a > b:
				return -1
			case a < b:
				return 1
			}
			return 0
		})
		thr = s[n-1] // the budget's last, and the groups tied with it (as the program)
	}
	for k, s := range scores {
		if s >= thr {
			for j := range g {
				keep[k*g+j] = true
			}
		}
	}
	for j := complete * g; j < count; j++ {
		keep[j] = true // the unfinished group up to the query
	}
	return true
}

func dot(a, b []float32) float32 {
	var s0, s1, s2, s3 float32
	n := len(a) &^ 3
	for i := 0; i < n; i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for i := n; i < len(a); i++ {
		s0 += a[i] * b[i]
	}
	return s0 + s1 + s2 + s3
}
