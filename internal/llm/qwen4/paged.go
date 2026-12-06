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
// with the program's rule for ties, indexer.go): the keys of the complete groups made as their raw
// keys are written (their mean through k_layernorm, rotated at the group's first position), and
// the choice of a query's groups by their scores. The raw keys are the session's cache.
type hostIndexer struct {
	d, heads, g, budget, dense, rot int
	norm                            []float32 // 1 + k_layernorm's weight
	eps                             float64
	inv                             []float64
	keys                            []float32 // groups × d
	done                            int       // the complete groups whose keys are made
	row                             []float32 // a raw key, decoded
	qs, scores, sel                 []float32 // Choose's, kept for the next query
}

func newHostIndexer(c *Config, w []float32) *hostIndexer {
	norm := make([]float32, len(w))
	for i, v := range w {
		norm[i] = 1 + v
	}
	return &hostIndexer{d: c.IndexerHeadDim, heads: c.IndexerHeads, g: c.IndexerCompress, budget: c.IndexerBudget,
		dense: c.DenseContext(), rot: c.RotaryDim(), norm: norm, eps: c.NormEps, inv: blocks.DefaultRopeInvFreq(c.RopeParameters.Theta, c.RotaryDim()),
		row: make([]float32, c.IndexerHeadDim)}
}

func (x *hostIndexer) Update(key func(pos int) []byte, from, to int) {
	d := x.d
	// the groups from the one from is in are made again; those complete after the write made
	x.done = min(x.done, from/x.g)
	end := to / x.g
	if need := end * d; len(x.keys) < need {
		x.keys = slices.Grow(x.keys, need-len(x.keys))[:need]
	}
	for k := x.done; k < end; k++ {
		x.groupKey(k, key)
	}
	x.done = max(x.done, end)
}

// groupKey makes the key of group k from its raw keys.
func (x *hostIndexer) groupKey(k int, raw func(pos int) []byte) {
	d, g := x.d, x.g
	key := x.keys[k*d : (k+1)*d]
	clear(key)
	for j := range g {
		vecops.F16ToF32(x.row, raw(k*g + j)[:2*d])
		for e, v := range x.row {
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
	x.qs = grow(x.qs, x.heads*d)
	vecops.F16ToF32(x.qs, q[:2*len(x.qs)])
	x.scores = grow(x.scores, complete)
	scores := x.scores
	scale := float32(1 / math.Sqrt(float64(d)))
	if !scoreKernel(scores, x.keys, x.qs, x.heads, d, scale) {
		for k := range complete {
			key := x.keys[k*d : (k+1)*d]
			var sum float32
			for h := range x.heads {
				if v := dot(x.qs[h*d:(h+1)*d], key); v > 0 {
					sum += v
				}
			}
			scores[k] = sum * scale
		}
	}
	clear(keep[:count])
	n := x.budget / g
	thr := float32(math.Inf(-1))
	if complete > n {
		// the budget's last, and the groups tied with it (as the program): the n-th largest
		x.sel = append(x.sel[:0], scores...)
		thr = nthLargest(x.sel, n-1)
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

func grow(b []float32, n int) []float32 {
	if cap(b) < n {
		return make([]float32, n)
	}
	return b[:n]
}

// nthLargest is the k-th largest (from 0) of v, which it reorders: a quickselect.
func nthLargest(v []float32, k int) float32 {
	lo, hi := 0, len(v)-1
	for lo < hi {
		p := v[lo+(hi-lo)/2]
		i, j := lo, hi
		for i <= j {
			for v[i] > p {
				i++
			}
			for v[j] < p {
				j--
			}
			if i <= j {
				v[i], v[j] = v[j], v[i]
				i, j = i+1, j-1
			}
		}
		switch {
		case k <= j:
			hi = j
		case k >= i:
			lo = i
		default:
			return v[k]
		}
	}
	return v[k]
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
