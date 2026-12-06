package mil

import (
	"fmt"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/imagegen/milweights"
)

// Weights reads a FLUX.3 klein repository's checkpoints under one set of names: "dit." and the
// transformer's (transformer/, diffusers' names), "text." and Qwen3-VL's (text_encoder/:
// model.language_model.*), "vae." and the VAE's.
//
// A block's ff.linear_in.weight is read in parts, #gate (its first half of rows) and #up (the
// second: Flux3SwiGLU's silu(x[:half]) * x[half:]). The DiT's query and key projections and their
// norms come with each head's rows permuted (milweights.RopePerm), so that the rotary embedding's
// pairs, FLUX's (2i, 2i + 1), are blocks.ApplyRope's (i, i + head_dim / 2).
type Weights struct {
	*milweights.Store
	dit Dit
}

// OpenWeights opens root's transformer/, text_encoder/ and vae/ (each one file or the shards of an
// index.json) for the DiT of c's shape. Those of parts missing from root are left out.
func OpenWeights(root string, c Dit) (*Weights, error) {
	s, err := milweights.Open(root, []milweights.Dir{
		{Prefix: "dit.", Dir: "transformer", Base: "diffusion_pytorch_model"},
		{Prefix: "text.", Dir: "text_encoder", Base: "model"},
		{Prefix: "vae.", Dir: "vae", Base: "diffusion_pytorch_model"},
	}, milweights.Options{Pkg: "flux3klein"})
	if err != nil {
		return nil, err
	}
	return &Weights{s, c}, nil
}

// Roped reports whether the DiT's tensor (or part) name has its rows in RopePerm's order.
func Roped(name string) bool {
	if !strings.HasPrefix(name, "dit.") {
		return false
	}
	for _, s := range []string{"attn.to_q.", "attn.to_k.", "attn.norm_q.", "attn.norm_k."} {
		if strings.Contains(name, s) {
			return true
		}
	}
	return false
}

// Get returns a tensor (or a part, NAME#gate or NAME#up of a linear_in) as float32 and its shape.
func (w *Weights) Get(name string) ([]float32, []int, error) {
	if base, part, ok := strings.Cut(name, "#"); ok {
		return w.getPart(base, part)
	}
	v, shape, err := w.Float32(name)
	if err != nil {
		return nil, nil, err
	}
	if len(shape) == 4 && shape[2] == 1 && shape[3] == 1 {
		shape = shape[:2]
	}
	if Roped(name) {
		v = milweights.PermuteRows(v, shape[0], w.dit.HeadDim)
	}
	return v, shape, nil
}

func (w *Weights) getPart(base, part string) ([]float32, []int, error) {
	if strings.HasSuffix(base, "context_embedder.weight") && (part == "c0" || part == "c1") {
		// its columns in two halves: 20480 in-features are past the Neural Engine's 16384 a
		// dimension, so Ctx takes the eight hidden states as two inputs of four
		v, shape, err := w.Get(base)
		if err != nil {
			return nil, nil, err
		}
		rows, cols := shape[0], shape[1]
		half := cols / 2
		lo := 0
		if part == "c1" {
			lo = half
		}
		out := make([]float32, rows*half)
		for r := 0; r < rows; r++ {
			copy(out[r*half:(r+1)*half], v[r*cols+lo:r*cols+lo+half])
		}
		return out, []int{rows, half}, nil
	}
	if !strings.HasSuffix(base, "linear_in.weight") || (part != "gate" && part != "up") {
		return nil, nil, fmt.Errorf("flux3klein: %s#%s: no such part", base, part)
	}
	f, full, err := w.Find(base)
	if err != nil {
		return nil, nil, err
	}
	t, _ := f.Lookup(full)
	rows, cols := t.Shape[0], t.Shape[1]
	half := rows / 2
	lo := 0
	if part == "up" {
		lo = half
	}
	v, err := f.Float32Range(full, lo*cols, (lo+half)*cols)
	if err != nil {
		return nil, nil, err
	}
	return v, []int{half, cols}, nil
}

// Rows returns rows [begin, end) of a matrix (not of a permuted one, nor of a part).
func (w *Weights) Rows(name string, begin, end int) ([]float32, error) {
	if Roped(name) && w.Has(name) {
		return nil, fmt.Errorf("flux3klein: %s is read whole (its rows are permuted)", name)
	}
	return w.Store.Rows(name, begin, end)
}
