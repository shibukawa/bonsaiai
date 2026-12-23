package dflash2

import (
	"math"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// Arch registers the drafter. Its config.json says model_type qwen3, which is Qwen3's: it is
// loaded by its name (llm.LoadConfig(path, "dflash2")) or found by its architectures.
var Arch = &llm.Arch{
	Name:          "dflash2",
	Title:         "DFlash2 drafter",
	Architectures: []string{"DFlash2DraftModel", "DFlash2BeamDraftModel", "DFlash2DraftLfm3"},
	Format:        "lut8",
	LoadConfig:    llm.LoadModel(ParseConfig),
}

func init() { llm.Register(Arch) }

var _ llm.Cached = (*Config)(nil)

// Hidden is the width of x, the block's token embeddings (the target's).
func (c *Config) Hidden() int { return c.HiddenSize }

// Layers is the number of decoder layers.
func (c *Config) Layers() int { return c.NumLayers }

// Output is the target's logits of the block's mask rows (of a part of the vocabulary with
// llm.Options.HeadRows).
func (c *Config) Output() (int, bool) { return c.VocabSize, true }

// Embedding names the target's embedding table (Embed).
func (c *Config) Embedding() string { return c.Embed }

// Tensors lists the tensors the program reads: the drafter's, and the target's output layer
// (Head). The candidate selector's codebooks are the host's (Selector).
func (c *Config) Tensors() map[string][]int {
	d, hd, g := c.HiddenSize, c.HeadDim, c.DFlash
	t := map[string][]int{
		c.Head:               {c.VocabSize, d},
		"fc.weight":          {d, c.Features()},
		"hidden_norm.weight": {d},
		"norm.weight":        {d},
		"candidate_selector.hidden_projection.weight": {g.SelectorRank, d},
	}
	for i := range c.NumLayers {
		p := c.layer(i)
		t[p+"input_layernorm.weight"] = []int{d}
		t[p+"post_attention_layernorm.weight"] = []int{d}
		a := p + "self_attn."
		t[a+"q_proj.weight"] = []int{c.NumHeads * hd, d}
		t[a+"k_proj.weight"] = []int{c.NumKVHeads * hd, d}
		t[a+"v_proj.weight"] = []int{c.NumKVHeads * hd, d}
		t[a+"o_proj.weight"] = []int{d, c.NumHeads * hd}
		t[a+"q_norm.weight"] = []int{hd}
		t[a+"k_norm.weight"] = []int{hd}
		m := p + "mlp."
		t[m+"gate_proj.weight"] = []int{c.IntermediateSize, d}
		t[m+"up_proj.weight"] = []int{c.IntermediateSize, d}
		t[m+"down_proj.weight"] = []int{d, c.IntermediateSize}
		for _, cv := range []string{"attention_conv.", "mlp_conv."} {
			t[p+cv+"base_kernel"] = []int{2, g.ConvKernel, d}
			t[p+cv+"kernel_projection.weight"] = []int{2 * g.ConvKernel * d / g.ConvGroup, d}
		}
	}
	return t
}

// Build writes the program without a cache: a block with no context before it.
func (c *Config) Build(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins []mlpackage.Feature, out mlpackage.Feature, err error) {
	return llm.BuildUncached(Arch.Name, c, b, w, opts)
}

// StepInputs gives the inputs of a call (llm.Cached) besides x, ctx and the caches: the
// context's entries before it are positions [0, pos), the last cache of them in the ring
// kv_k_N, kv_v_N at position mod cache; the call adds valid context rows (positions pos to
// pos+valid-1, of ctx's q rows) and the block, its anchor at pos+valid. mask (1, 1, q, cache+2q)
// is the block's rows' over the ring, the new context rows and the block, causal and within the
// window (sglang's: causal, a row sees the window's positions before it; Speculators: every row
// of the block, and the window's positions before the anchor), of the sliding layers;
// mask_full, of a Speculators drafter with full_attention layers, the same over the whole ring
// (the context's last cache positions: a longer context is cut to them); rope_cos and rope_sin
// (1, q, 1, head_dim) rotate the block's rows, ctx_cos and ctx_sin the context rows.
func (c *Config) StepInputs(pos, valid, q, cache int) map[string][]float32 {
	b := q
	anchor := pos + valid
	keys := cache + 2*b
	build := func(win int) []float32 {
		if win <= 0 {
			win = math.MaxInt
		}
		mask := make([]float32, b*keys)
		for i := range mask {
			mask[i] = maskOff
		}
		// a context position p is seen by the block's row i (at anchor+i)
		sees := func(i, p int) bool {
			if c.blockSeesAll() {
				return anchor-p <= win
			}
			return anchor+i-p < win
		}
		for i := range b {
			row := mask[i*keys : (i+1)*keys]
			for j := range cache {
				// the last position before pos that slot j holds
				p := pos - 1 - ((pos-1-j)%cache+cache)%cache
				if p >= 0 && sees(i, p) {
					row[j] = 0
				}
			}
			for r := range min(valid, b) {
				if sees(i, pos+r) {
					row[cache+r] = 0
				}
			}
			for j := range b {
				if j <= i || c.blockSeesAll() {
					row[cache+b+j] = 0
				}
			}
		}
		return mask
	}
	inv := blocks.DefaultRopeInvFreq(c.RopeTheta, c.HeadDim)
	cos, sin := blocks.RopeValues(inv, anchor, b, c.HeadDim)
	ccos, csin := blocks.RopeValues(inv, pos, b, c.HeadDim)
	in := map[string][]float32{"rope_cos": cos, "rope_sin": sin, "ctx_cos": ccos, "ctx_sin": csin}
	if c.hasSliding() {
		in["mask"] = build(c.Window())
	}
	if c.hasFull() {
		in["mask_full"] = build(0)
	}
	return in
}

// hasSliding reports whether any layer is not a full_attention layer (the program's input mask:
// none in Liquid AI's drafters, all full).
func (c *Config) hasSliding() bool {
	for i := range c.NumLayers {
		if !c.full(i) {
			return true
		}
	}
	return false
}

// full reports whether layer i is a full_attention layer (Speculators').
func (c *Config) full(i int) bool {
	return len(c.LayerTypes) > i && c.LayerTypes[i] == "full_attention"
}

// hasFull reports whether any layer is a full_attention layer.
func (c *Config) hasFull() bool {
	for i := range c.NumLayers {
		if c.full(i) {
			return true
		}
	}
	return false
}

// maskOff is the additive mask of a key a query does not see.
const maskOff = -1e4
