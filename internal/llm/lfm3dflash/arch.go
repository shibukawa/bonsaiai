package lfm3dflash

import (
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// Arch registers the drafter. Its config.json names no architecture: it is loaded by its name
// (llm.LoadConfig(path, "lfm3dflash")).
var Arch = &llm.Arch{
	Name:       "lfm3dflash",
	Title:      "LFM3 DFlash-style drafter (Lottolabs)",
	Format:     "lut8",
	LoadConfig: llm.LoadModel(ParseConfig),
}

func init() { llm.Register(Arch) }

var _ llm.Cached = (*Config)(nil)

// Hidden is the width of x, the anchor's embedding (the target's).
func (c *Config) Hidden() int { return c.HiddenSize }

// Layers is the number of decoder layers.
func (c *Config) Layers() int { return c.NumLayers }

// Output is the logits of the block's rows after the anchor over the target's vocabulary (of
// the draft vocabulary with llm.Options.HeadRows).
func (c *Config) Output() (int, bool) { return c.VocabSize, true }

// Embedding names the target's embedding table (tied: also Head).
func (c *Config) Embedding() string { return c.Head }

// Tensors lists the tensors the program reads: the drafter's, and the target's output layer
// (Head).
func (c *Config) Tensors() map[string][]int {
	d, hd := c.HiddenSize, c.HeadDim
	t := map[string][]int{
		c.Head:               {c.VocabSize, c.TargetHidden},
		"fc.weight":          {d, c.Features()},
		"hidden_norm.weight": {d},
		"norm.weight":        {d},
		"mask":               {c.BlockSize, d},
		"ctx_gain":           {d},
	}
	for i := range c.NumLayers {
		p := c.layer(i)
		t[p+"n1.weight"] = []int{d}
		t[p+"n2.weight"] = []int{d}
		t[p+"q.weight"] = []int{c.NumHeads * hd, d}
		t[p+"k.weight"] = []int{c.NumKVHeads * hd, d}
		t[p+"v.weight"] = []int{c.NumKVHeads * hd, d}
		t[p+"o.weight"] = []int{d, c.NumHeads * hd}
		t[p+"q_norm.weight"] = []int{hd}
		t[p+"k_norm.weight"] = []int{hd}
		t[p+"gate.weight"] = []int{c.IntermediateSize, d}
		t[p+"up.weight"] = []int{c.IntermediateSize, d}
		t[p+"down.weight"] = []int{d, c.IntermediateSize}
	}
	return t
}

// Build writes the program without a cache: a block with no context before it.
func (c *Config) Build(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins []mlpackage.Feature, out mlpackage.Feature, err error) {
	return llm.BuildUncached(Arch.Name, c, b, w, opts)
}

// StepInputs gives the inputs of a call (llm.Cached) besides x, ctx and the caches: the
// context's rows before it are positions [0, pos), the last cache of them in the ring kv_k_N,
// kv_v_N at position mod cache; the call adds valid context rows (positions pos to pos+valid-1,
// ctx's first rows) and drafts the block of q rows at the anchor's position a = pos+valid.
//
//   - last (1, 1, q): one-hot, ctx's row of position a-1 (valid-1; row 0 for a call of none, whose
//     ctx row 0 the host sets to that position's features again)
//   - mask (1, 1, q, cache+2q): the block's rows' over the ring, the new context rows and the
//     block: the context rows a-window … a-1, and every row of the block
//   - rope_cos, rope_sin (1, q, 1, head_dim) rotate the block's rows (positions a …), ctx_cos and
//     ctx_sin the context rows (positions pos …)
func (c *Config) StepInputs(pos, valid, q, cache int) map[string][]float32 {
	a := pos + valid
	from := a - c.Window() // the first context position a block sees
	keys := cache + 2*q
	row := make([]float32, keys)
	for i := range row {
		row[i] = maskOff
	}
	for j := range cache {
		// the last position before pos that slot j holds
		if p := pos - 1 - ((pos-1-j)%cache+cache)%cache; p >= 0 && p >= from {
			row[j] = 0
		}
	}
	for r := range min(valid, q) {
		if pos+r >= from {
			row[cache+r] = 0
		}
	}
	for j := range q {
		row[cache+q+j] = 0
	}
	mask := make([]float32, 0, q*keys)
	for range q {
		mask = append(mask, row...)
	}
	last := make([]float32, q)
	last[max(min(valid, q)-1, 0)] = 1
	inv := blocks.DefaultRopeInvFreq(c.RopeTheta, c.HeadDim)
	cos, sin := blocks.RopeValues(inv, a, q, c.HeadDim)
	ccos, csin := blocks.RopeValues(inv, pos, q, c.HeadDim)
	return map[string][]float32{"last": last, "mask": mask, "rope_cos": cos, "rope_sin": sin, "ctx_cos": ccos, "ctx_sin": csin}
}

// maskOff is the additive mask of a key a query does not see.
const maskOff = -1e4
