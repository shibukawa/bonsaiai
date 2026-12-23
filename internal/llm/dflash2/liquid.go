package dflash2

import (
	"fmt"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// liquidNames are the tensors of a Liquid AI drafter (LFM's names) by the names this program
// reads (sglang's): the suffix of a layer's tensor.
var liquidNames = map[string]string{
	"self_attn.o_proj.weight": "self_attn.out_proj.weight",
	"self_attn.q_norm.weight": "self_attn.q_layernorm.weight",
	"self_attn.k_norm.weight": "self_attn.k_layernorm.weight",
	"mlp.gate_proj.weight":    "mlp.w1.weight",
	"mlp.up_proj.weight":      "mlp.w3.weight",
	"mlp.down_proj.weight":    "mlp.w2.weight",
}

// LiquidWeights is w, a Liquid AI drafter's checkpoint (Config.Liquid), as this program reads it:
// its tensors under sglang's names, and the queries' and keys' projections and norms with each
// head's dims from pairs (2i, 2i+1, which lfm3-metal rotates together) to halves (i, i+hd/2, which
// the program does): the same scores, as both the queries and the keys move alike. Other
// checkpoints are w.
func (c *Config) LiquidWeights(w llm.Weights) llm.Weights {
	if !c.Liquid {
		return w
	}
	return &liquidWeights{Weights: w, hd: c.HeadDim}
}

type liquidWeights struct {
	llm.Weights
	hd int
}

// name is the checkpoint's name of the tensor this program calls n, and whether its rows (or, for
// a norm, its values) are a head's dims in pairs.
func (w *liquidWeights) name(n string) (string, bool) {
	if !strings.HasPrefix(n, "layers.") {
		return n, false
	}
	_, rest, ok := strings.Cut(n[len("layers."):], ".")
	if !ok {
		return n, false
	}
	prefix := n[:len(n)-len(rest)]
	pairs := rest == "self_attn.q_proj.weight" || rest == "self_attn.k_proj.weight" ||
		rest == "self_attn.q_norm.weight" || rest == "self_attn.k_norm.weight"
	if to, ok := liquidNames[rest]; ok {
		return prefix + to, pairs
	}
	return n, pairs
}

func (w *liquidWeights) Get(n string) ([]float32, []int, error) {
	name, pairs := w.name(n)
	v, shape, err := w.Weights.Get(name)
	if err != nil || !pairs {
		return v, shape, err
	}
	cols := 1
	if len(shape) == 2 {
		cols = shape[1]
	}
	rows := len(v) / cols
	if rows%w.hd != 0 {
		return nil, nil, fmt.Errorf("dflash2: %s has %d rows, not heads of %d", name, rows, w.hd)
	}
	return halves(v, rows, cols, w.hd), shape, nil
}

func (w *liquidWeights) Rows(n string, begin, end int) ([]float32, error) {
	name, pairs := w.name(n)
	if pairs {
		return nil, fmt.Errorf("dflash2: rows of %s are not read", n)
	}
	return w.Weights.Rows(name, begin, end)
}

// halves reorders the rows of v (rows x cols, heads of hd rows) from pairs to halves: within a
// head, row i is v's 2i and row hd/2+i v's 2i+1 (lfm3-metal's lfm.py interleaved, inverted).
func halves(v []float32, rows, cols, hd int) []float32 {
	out := make([]float32, len(v))
	half := hd / 2
	for h := 0; h < rows; h += hd {
		for i := range half {
			for s := range 2 {
				copy(out[(h+s*half+i)*cols:(h+s*half+i+1)*cols], v[(h+2*i+s)*cols:(h+2*i+s+1)*cols])
			}
		}
	}
	return out
}
