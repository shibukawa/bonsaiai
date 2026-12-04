package inkling2

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// Arch registers Inkling 2 with the whitelist in internal/llm. Every layer's MLP is a mixture of
// experts, which the host runs: the programs are cut at each layer's router (llm.Routed), as
// gpt-oss's and Qwen3.6's.
var Arch = &llm.Arch{
	Name:          "inkling2loop",
	Title:         "Inkling 2",
	ModelTypes:    []string{"inkling2_loop", "inkling2_loop_text"},
	Architectures: []string{"Inkling2LoopForConditionalGeneration", "Inkling2LoopForCausalLM"},
	Format:        "lut8",
	LastRow:       true,
	// 1: the logits' soft cap left to the host (HostSoftcap): with it, Core AI put the output
	// layer's part on the GPU; 2: the full attention layers' relative distances in two blocks
	Revision:   3,
	LoadConfig: func(raw []byte) (llm.Model, error) { return ParseConfig(raw) },
}

func init() { llm.Register(Arch) }

// prefix is where the text model's tensors are in the checkpoint (the release's own names, not
// transformers': transformers renames them on load, conversion_mapping.py's inkling2_loop_text).
const prefix = "model.llm."

// Embedding names the token embedding table, which the host reads (the rows before embed_norm).
func (c *Config) Embedding() string { return prefix + "embed.weight" }

// layerPrefix names the weights of decoder layer l.
func layerPrefix(l int) string { return fmt.Sprintf("%slayers.%d.", prefix, l) }

// Tensors lists the tensors the programs read. Not read:
//
//   - the experts (mlp.experts.w13_weight, w2_weight and their scales): the host runs them
//   - model.visual.: the vision tower, of the multimodal model only
//   - unembed.weight's rows past unpadded_vocab_size are read but cut from the logits
//     (Inkling2UnpadVocab)
func (c *Config) Tensors() map[string][]int {
	d, hd, nh, nkv, k := c.HiddenSize, c.HeadDim, c.NumHeads, c.NumKVHeads, c.ConvKernel
	t := map[string][]int{
		c.Embedding():                    {c.VocabSize, d},
		prefix + "embed_norm.weight":     {d},
		prefix + "norm.weight":           {d},
		prefix + "unembed.weight":        {c.VocabSize, d},
		prefix + "attn_res.output_query": {d},
	}
	if c.Passes > 1 {
		t[prefix+"middle_cycle_cross_pass_queries"] = []int{2 * c.loopLayers(), d}
		t[prefix+"middle_cycle_cross_pass_kv_queries"] = []int{2 * c.loopLayers(), d}
	}
	for l := 0; l < c.NumLayers; l++ {
		p := layerPrefix(l)
		a := p + "attn."
		if c.isSliding(l) {
			t[p+"attn_norm.weight"] = []int{d}
			t[a+"k_sconv.weight"] = []int{nkv * hd, 1, k}
			t[a+"v_sconv.weight"] = []int{nkv * hd, 1, k}
		} else {
			for _, n := range []string{"q", "k", "v"} {
				t[p+n+"_input_norm.weight"] = []int{d}
			}
			for _, n := range []string{"k", "v"} {
				t[a+n+"_sconv.static_w"] = []int{k, nkv * hd}
				t[a+n+"_sconv.weight_proj"] = []int{nkv * k, d}
			}
		}
		t[a+"wq_du.weight"] = []int{nh * hd, d}
		t[a+"wk_dv.weight"] = []int{nkv * hd, d}
		t[a+"wv_dv.weight"] = []int{nkv * hd, d}
		t[a+"wo_ud.weight"] = []int{d, nh * hd}
		t[a+"gate_attn.weight"] = []int{nh * hd, d}
		t[a+"attn_sink_proj.weight"] = []int{nh, d}
		t[a+"wr_du.weight"] = []int{nh * c.DRel, d}
		t[a+"rel_logits_proj.proj"] = []int{c.DRel, c.relExtent(l)}
		t[a+"q_l2_clip.scale"] = []int{nh, hd}
		t[a+"rel_l2_clip.scale"] = []int{nh, c.DRel}
		t[p+"attn_sconv.weight"] = []int{d, 1, k}
		t[p+"mlp_sconv.weight"] = []int{d, 1, k}
		t[p+"mlp_norm.weight"] = []int{d}
		t[p+"mlp.gate.weight"] = []int{c.NumExperts, d}
		t[p+"mlp.gate.bias"] = []int{c.NumExperts}
		if l > 0 {
			t[c.attnQueryName(l)] = c.attnQueryShape(l)
		}
		t[fmt.Sprintf("%sattn_res.mlp_queries.%d", prefix, l)] = []int{d}
		if c.Passes > 1 && l >= c.LoopStart && l < c.LoopEnd {
			for _, g := range []string{"attn", "k", "v", "mlp"} {
				cp := p + "controllers." + g + "."
				t[cp+"down_weight"] = []int{c.GateRank, 2 * d}
				t[cp+"forget_weight"] = []int{d, c.GateRank}
				t[cp+"gain_weight"] = []int{d, c.GateRank}
			}
		}
	}
	return t
}

// relExtent is the distances layer l's relative position bias covers: the window of a sliding
// window layer, rel_extent of a full attention one.
func (c *Config) relExtent(l int) int {
	if c.isSliding(l) {
		return c.SlidingWindow
	}
	return c.RelExtent
}

// attnQueries is the number of queries of layer l's attention input: three (the query's, the
// key's and the value's inputs) for a full attention layer, one for a sliding window one.
func (c *Config) attnQueries(l int) int {
	if c.isSliding(l) {
		return 1
	}
	return 3
}

// attnQueryName names layer l's attention input query (l > 0): the checkpoint's list starts at
// layer 1 (Inkling2IndexOffsetWeightRename).
func (c *Config) attnQueryName(l int) string {
	return fmt.Sprintf("%sattn_res.attn_queries.%d", prefix, l-1)
}

func (c *Config) attnQueryShape(l int) []int {
	if n := c.attnQueries(l); n > 1 {
		return []int{n, c.HiddenSize}
	}
	return []int{c.HiddenSize}
}

// RoutedLayers are every layer (llm.Routed).
func (c *Config) RoutedLayers() []int { return llm.LayerRange(0, c.Layers()) }

// ExpertShape is the experts' sizes.
func (c *Config) ExpertShape() experts.Shape {
	return experts.Shape{Hidden: c.HiddenSize, Inter: c.Intermediate, Experts: c.NumExperts, TopK: c.TopK}
}

// Routing is Inkling2LoopTopKRouter's: the sigmoid of the logits, the router's bias added to
// choose the experts only, the chosen scores divided by their sum and times route_scale.
func (c *Config) Routing() experts.Routing {
	return experts.Routing{Score: "sigmoid", Bias: true, Norm: true, Scale: c.RouteScale}
}

// ExpertNames are layer v's router bias; its experts are in the checkpoint as NVFP4 or MXFP8
// tensors that the host reads itself.
func (c *Config) ExpertNames(v int) experts.Names {
	return experts.Names{Bias: layerPrefix(c.WeightLayer(v)) + "mlp.gate.bias"}
}

// Build writes a part of the model without a KV cache (llm.Routed: a part is cut at each layer's
// router).
func (c *Config) Build(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins []mlpackage.Feature, out mlpackage.Feature, err error) {
	return llm.BuildUncached("inkling2loop", c, b, w, opts)
}

// BuildCached writes a part of the model with every input and output (llm.Cached, llm.Routed).
func (c *Config) BuildCached(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins, outs []mlpackage.Feature, err error) {
	return Build(b, c, w, opts)
}

// StepInputs gives the inputs of a step of valid tokens from pos that the host makes (llm.Cached),
// for a program built with Seq q and Cache cache:
//
//   - mask_sliding, mask_full (1, 1, q, keys+q): the additive causal masks (blocks.StepMask), the
//     sliding window layers' cache a ring of the window
//   - rel_sliding, rel_full (1, 1, extent, keys): a 1 at row δ for a cached key δ positions before
//     pos, δ under the layers' relative extent (Build's cachedBias); of a cache of whole blocks of
//     the extent, rel_full_a and rel_full_b (1, 1, extent, extent) for the blocks of slot pos-1 and
//     the one before, and rel_full_c, rel_full_p (1, 1, blocks, 1) that pick them
//   - log_scale (1, q, 1, 1): the full attention layers' factors of the queries' positions
//   - step_window (1, taps-1, q+taps-1) with more than a token a step: the rows of the
//     convolutions' windows after the valid tokens (Build's window)
func (c *Config) StepInputs(pos, valid, q, cache int) map[string][]float32 {
	in := map[string][]float32{}
	var hasSliding, hasFull bool
	for l := range c.NumLayers {
		hasSliding = hasSliding || c.isSliding(l)
		hasFull = hasFull || !c.isSliding(l)
	}
	dist := func(keys, extent int, ring bool) []float32 {
		out := make([]float32, extent*keys)
		for j := range keys {
			key := j // the position slot j holds
			if ring {
				key = pos - 1 - ((pos-1-j)%keys+keys)%keys
			}
			if d := pos - key; key >= 0 && d >= 1 && d < extent {
				out[d*keys+j] = 1
			}
		}
		return out
	}
	if hasSliding {
		n := min(c.SlidingWindow, cache)
		in["mask_sliding"] = blocks.StepMask(pos, q, cache, c.SlidingWindow)
		in["rel_sliding"] = dist(n, c.SlidingWindow, n < cache)
	}
	if hasFull {
		in["mask_full"] = blocks.StepMask(pos, q, cache, 0)
		if e := c.RelExtent; blockedDistances(cache, e) {
			// the blocks of slots pos-1 and the one before (cachedBias)
			nb, b := cache/e, (pos-1)/e
			for _, blk := range []struct {
				oneHot, sel string
				at          int
			}{{"a", "c", b}, {"b", "p", b - 1}} {
				oh, sel := make([]float32, e*e), make([]float32, nb)
				if pos > 0 && blk.at >= 0 {
					sel[blk.at] = 1
					for j := range e {
						if d := pos - (blk.at*e + j); d >= 1 && d < e {
							oh[d*e+j] = 1
						}
					}
				}
				in["rel_full_"+blk.oneHot], in["rel_full_"+blk.sel] = oh, sel
			}
		} else {
			in["rel_full"] = dist(cache, c.RelExtent, false)
		}
		ls := make([]float32, q)
		for t := range ls {
			ls[t] = float32(c.logScale(pos + t))
		}
		in["log_scale"] = ls
	}
	if k := c.ConvKernel; k > 1 && q > 1 {
		// row j picks row valid+j of the window and the step's rows
		w := make([]float32, (k-1)*(q+k-1))
		for j := range k - 1 {
			w[j*(q+k-1)+min(valid, q)+j] = 1
		}
		in["step_window"] = w
	}
	return in
}

// UnpagedContext is the cache of the programs (llm.Unpaged: every layer attends in the program,
// whose relative position bias and sinks the host's attention does not take): 8192, so that a
// prompt's call of 128 tokens stays within the Neural Engine's 16384 keys, and within
// log_scaling_n_floor (8192), below which the full attention layers' query scale is 1. The full
// attention layers' keys and values are 8 × 4 KiB a token, 256 MiB at 8192.
func (c *Config) UnpagedContext() int { return min(8192, c.MaxPositions) }

var (
	_ llm.Routed  = (*Config)(nil)
	_ llm.Looped  = (*Config)(nil)
	_ llm.Unpaged = (*Config)(nil)
)

// Head names the output layer, which is not the embeddings (llm.EstimateBytes: the host keeps
// the embedding table).
func (c *Config) Head() string { return prefix + "unembed.weight" }

// HostSoftcap is the logits' soft cap, which the host applies (llm.LogitSoftcap):
// final_logit_softcapping, 30.
func (c *Config) HostSoftcap(llm.Options) float64 { return c.LogitSoftcap }

var _ llm.LogitSoftcap = (*Config)(nil)
