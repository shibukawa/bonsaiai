package mil

import (
	"fmt"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/imagegen/milweights"
)

// Weights reads a FLUX.2 klein repository's checkpoints under one set of names: "dit." and the
// transformer's, "text." and Qwen3's (text_encoder/), "vae." and the VAE's.
//
// The DiT's fused matrices are read in parts, named NAME#PART: a single block's
// attn.to_qkv_mlp_proj.weight#q, #k, #v, #gate and #up (its rows), its attn.to_out.weight#attn
// and #mlp (its columns over [attention, MLP]), a double block's ff.linear_in.weight#gate and #up
// (and ff_context's). The DiT's query and key projections (and their norms) come with each head's
// rows permuted (milweights.RopePerm), so that the rotary embedding's pairs, FLUX's (2i, 2i + 1),
// are blocks.ApplyRope's (i, i + head_dim / 2).
type Weights struct {
	*milweights.Store
	dit Dit
}

// OpenWeights opens root's transformer/, text_encoder/ and vae/ (each one file or the shards of an
// index.json) for the DiT of c's shape. Those of parts missing from root are left out (a check of
// one part).
func OpenWeights(root string, c Dit) (*Weights, error) {
	s, err := milweights.Open(root, []milweights.Dir{
		{Prefix: "dit.", Dir: "transformer", Base: "diffusion_pytorch_model"},
		{Prefix: "text.", Dir: "text_encoder", Base: "model"},
		{Prefix: "vae.", Dir: "vae", Base: "diffusion_pytorch_model"},
	}, milweights.Options{Pkg: "flux2klein"})
	if err != nil {
		return nil, err
	}
	return &Weights{s, c}, nil
}

// roped reports whether the DiT's tensor (or part) name has its rows in RopePerm's order.
func roped(name string) bool {
	if !strings.HasPrefix(name, "dit.") {
		return false
	}
	if strings.HasSuffix(name, "to_qkv_mlp_proj.weight#q") || strings.HasSuffix(name, "to_qkv_mlp_proj.weight#k") {
		return true
	}
	for _, s := range []string{"attn.to_q.", "attn.to_k.", "attn.add_q_proj.", "attn.add_k_proj.",
		"attn.norm_q.", "attn.norm_k.", "attn.norm_added_q.", "attn.norm_added_k."} {
		if strings.Contains(name, s) {
			return true
		}
	}
	return false
}

// rowParts are the parts of the fused matrices cut by rows: the suffix and the part's rows
// [lo, hi) in units of the hidden width E and the MLP's M (lo = a E + b M).
func (w *Weights) rowPart(name string) (base string, lo, hi int, ok bool) {
	base, p, found := strings.Cut(name, "#")
	if !found {
		return "", 0, 0, false
	}
	E, M := w.dit.Hidden, w.dit.MLP
	switch {
	case strings.HasSuffix(base, "to_qkv_mlp_proj.weight"):
		at := map[string][2]int{"q": {0, E}, "k": {E, 2 * E}, "v": {2 * E, 3 * E}, "gate": {3 * E, 3*E + M}, "up": {3*E + M, 3*E + 2*M}}
		if r, ok := at[p]; ok {
			return base, r[0], r[1], true
		}
	case strings.HasSuffix(base, "linear_in.weight"):
		at := map[string][2]int{"gate": {0, M}, "up": {M, 2 * M}}
		if r, ok := at[p]; ok {
			return base, r[0], r[1], true
		}
	}
	return "", 0, 0, false
}

// Get returns a tensor (or a part, NAME#PART) as float32 and its shape.
func (w *Weights) Get(name string) ([]float32, []int, error) {
	if base, part, ok := strings.Cut(name, "#"); ok {
		return w.getPart(name, base, part)
	}
	v, shape, err := w.Float32(name)
	if err != nil {
		return nil, nil, err
	}
	if len(shape) == 4 && shape[2] == 1 && shape[3] == 1 {
		shape = shape[:2]
	}
	if roped(name) {
		v = milweights.PermuteRows(v, shape[0], w.dit.HeadDim)
	}
	return v, shape, nil
}

func (w *Weights) getPart(name, base, part string) ([]float32, []int, error) {
	if b, lo, hi, ok := w.rowPart(name); ok {
		f, full, err := w.Find(b)
		if err != nil {
			return nil, nil, err
		}
		t, _ := f.Lookup(full)
		cols := t.Shape[1]
		v, err := f.Float32Range(full, lo*cols, hi*cols)
		if err != nil {
			return nil, nil, err
		}
		if roped(name) {
			v = milweights.PermuteRows(v, hi-lo, w.dit.HeadDim)
		}
		return v, []int{hi - lo, cols}, nil
	}
	if strings.HasSuffix(base, "attn.to_out.weight") && (part == "attn" || part == "mlp") {
		v, shape, err := w.Get(base)
		if err != nil {
			return nil, nil, err
		}
		E := w.dit.Hidden
		rows, cols := shape[0], shape[1]
		lo, hi := 0, E
		if part == "mlp" {
			lo, hi = E, cols
		}
		out := make([]float32, rows*(hi-lo))
		for r := 0; r < rows; r++ {
			copy(out[r*(hi-lo):(r+1)*(hi-lo)], v[r*cols+lo:r*cols+hi])
		}
		return out, []int{rows, hi - lo}, nil
	}
	return nil, nil, fmt.Errorf("flux2klein: %s: no such part", name)
}

// Rows returns rows [begin, end) of a matrix (not of a permuted one, nor of a part).
func (w *Weights) Rows(name string, begin, end int) ([]float32, error) {
	if roped(name) && w.Has(name) {
		return nil, fmt.Errorf("flux2klein: %s is read whole (its rows are permuted)", name)
	}
	return w.Store.Rows(name, begin, end)
}
