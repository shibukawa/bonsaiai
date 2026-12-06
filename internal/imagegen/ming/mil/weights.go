package mil

import (
	"fmt"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/imagegen/milweights"
)

// Weights reads Ming-Image's image parts under one set of names: "dit." and the transformer's
// (transformer/), "vae." and the VAE's (vae/), "mlp." and mlp/'s (the learned queries and the
// projections around the connector), "con." and the connector's (connector/). The DiT's query
// and key projections and their norms come with each head's rows permuted (milweights.RopePerm),
// so that the rotary embedding's pairs, Ming's (2i, 2i + 1), are blocks.ApplyRope's
// (i, i + head_dim / 2).
type Weights struct {
	*milweights.Store
	headDim int
}

// OpenWeights opens root's transformer/, vae/, mlp/ and connector/ (each one file or the shards
// of an index.json) for heads of headDim; parts missing from root are left out, and so are a
// folder of configs alone (an export's image/) and a shard not here (deleted after the
// conversion: Get says so when one of its tensors is asked for).
func OpenWeights(root string, headDim int) (*Weights, error) {
	s, err := milweights.Open(root, []milweights.Dir{
		{Prefix: "dit.", Dir: "transformer", Base: "diffusion_pytorch_model"},
		{Prefix: "vae.", Dir: "vae", Base: "diffusion_pytorch_model"},
		{Prefix: "mlp.", Dir: "mlp", Base: "model"},
		{Prefix: "con.", Dir: "connector", Base: "model"},
		{Prefix: "vis.", Dir: "mllm", Base: "model"}, // the vision tower and linear_proj (an edit's image)
	}, milweights.Options{Pkg: "ming", SkipMissing: true})
	if err != nil {
		return nil, err
	}
	return &Weights{s, headDim}, nil
}

// roped reports whether the DiT's tensor name has its rows in RopePerm's order.
func roped(name string) bool {
	if !strings.HasPrefix(name, "dit.") {
		return false
	}
	for _, s := range []string{"attention.to_q.", "attention.to_k.", "attention.norm_q.", "attention.norm_k."} {
		if strings.Contains(name, s) {
			return true
		}
	}
	return false
}

// Get returns a tensor as float32 and its shape.
func (w *Weights) Get(name string) ([]float32, []int, error) {
	v, shape, err := w.Float32(name)
	if err != nil {
		return nil, nil, err
	}
	if roped(name) {
		v = milweights.PermuteRows(v, shape[0], w.headDim)
	}
	return v, shape, nil
}

// Rows returns rows [begin, end) of a matrix (not of a permuted one).
func (w *Weights) Rows(name string, begin, end int) ([]float32, error) {
	if roped(name) && w.Has(name) {
		return nil, fmt.Errorf("ming: %s is read whole (its rows are permuted)", name)
	}
	return w.Store.Rows(name, begin, end)
}
