package qwen4

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// Arch registers Qwen4-MoE with the whitelist in internal/llm. As Qwen3.6's (qwen35moe), the
// model is cut at every layer's experts (llm.Routed): the Neural Engine runs the token mixers,
// the gated residual, the router's logits and the shared expert, and the host picks the experts
// and runs them on its CPU in MXFP4 (llm.HostRouted). Between the parts the residual streams
// pass as outputs taken by name (hc_res_N, hc_inj_N; buildRouted), and the n-gram embedding's
// rows, which the host reads from its table (NGramTable), are the input ngram of the part with
// its layer.
var Arch = &llm.Arch{
	Name:          "qwen4moe",
	Title:         "Qwen4-MoE",
	ModelTypes:    []string{"qwen4_moe", "qwen4_moe_text"},
	Architectures: []string{"Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"},
	Format:        "lut8",
	LastRow:       true,
	LoadConfig:    llm.LoadModel(ParseConfig),
	Params: []llm.Param{
		{Name: "hidden-out", Default: "0", Optional: true, Usage: "1: a program with a KV cache also outputs h, the streams (hc_count x hidden) after the last layer of every row it computes logits for, before the final mixer, which the MTP layer (-arch qwen4moe-mtp) reads for speculative decoding"},
		{Name: "state-rows", Default: "0", Usage: "1: a program of several tokens a step with a KV cache also outputs st_rec_N_rows (each row's k, v, beta and decay of the Gated DeltaNet layer N) and its windows with the step's rows, so that the host keeps a beginning of a step's tokens without running them again (drafts checked, Config.ReplayState)"},
	},
}

func init() { llm.Register(Arch) }

var (
	_ llm.Cached     = (*Config)(nil)
	_ llm.HostRouted = (*Config)(nil)
)

func (c *Config) prefix() string { return c.Prefix }
func (c *Config) layer(i int) string {
	if c.mtp {
		return fmt.Sprintf("%slayers.%d.", mtpPrefix, i)
	}
	return fmt.Sprintf("%slayers.%d.", c.Prefix, i)
}

// mixer begins the names of the last mixer of the streams.
func (c *Config) mixer() string {
	if c.mtp {
		return mtpPrefix + "hyper_connection_mixer."
	}
	return c.prefix() + "hyper_connection_mixer."
}
func (c *Config) keyDim() int   { return c.LinearKeyHeads * c.LinearKeyDim }
func (c *Config) valueDim() int { return c.LinearValueHeads * c.LinearValueDim }
func (c *Config) convDim() int  { return 2*c.keyDim() + c.valueDim() }
func (c *Config) streams() int  { return c.HCCount * c.HiddenSize }

// Hidden is the hidden size, the width of the token embedding (x of the first part).
func (c *Config) Hidden() int { return c.HiddenSize }

// Layers is the number of layers.
func (c *Config) Layers() int { return c.NumLayers }

// Output is the logits.
func (c *Config) Output() (int, bool) { return c.VocabSize, true }

// Embedding names the token embedding table.
func (c *Config) Embedding() string { return c.prefix() + "embed_tokens.weight" }

// Head names the output layer's weight: lm_head, or the embedding table when they are tied.
func (c *Config) Head() string {
	if c.TieWordEmbed {
		return c.Embedding()
	}
	return "lm_head.weight"
}

// hyperTensors are a gated residual's tensors (Qwen4MoeTextGatedResidual): its streams' norm, the
// mixing gate's two projections, and with combine the block's injection weights.
func (c *Config) hyperTensors(t map[string][]int, p string, combine bool) {
	hc := c.streams()
	t[p+"hc_norm.weight"] = []int{hc}
	t[p+"input_mix_weight_down.weight"] = []int{c.HCLowRank, hc}
	t[p+"input_mix_weight_up.weight"] = []int{hc, c.HCLowRank}
	if combine {
		t[p+"block_inject_weight.weight"] = []int{c.HCCount, hc}
	}
}

// Tensors lists the tensors the programs read. The checkpoint has more, which they do not:
//   - the routed experts (mlp.experts.*), which the host runs (HostExperts)
//   - the n-gram embedding's table and its hashing buffers (ple.ple_embedding.*), which the host
//     reads (NGramTable)
//   - the vision encoder (model.visual.) and the multi-token prediction layer (mtp.)
func (c *Config) Tensors() map[string][]int {
	d, hd, hc := c.HiddenSize, c.HeadDim, c.streams()
	t := map[string][]int{c.Embedding(): {c.VocabSize, d}}
	if !c.TieWordEmbed {
		t[c.Head()] = []int{c.VocabSize, d}
	}
	c.hyperTensors(t, c.mixer(), false)
	for i := range c.NumLayers {
		p := c.layer(i)
		c.hyperTensors(t, p+"attn_hyper_connection.", true)
		c.hyperTensors(t, p+"mlp_hyper_connection.", true)
		if i == c.NGramLayer() {
			e := p + "ple."
			t[e+"key_proj.weight"] = []int{hc, c.PLEEmbedDim}
			t[e+"value_proj.weight"] = []int{d, c.PLEEmbedDim}
			t[e+"norm_key.weight"] = []int{hc}
			t[e+"norm_query.weight"] = []int{hc}
			t[e+"norm_conv.weight"] = []int{hc}
			t[e+"conv1d.weight"] = []int{hc, 1, c.PLEConvKernel}
		}
		if c.IsLinear(i) {
			a := p + "linear_attn."
			hv := c.LinearValueHeads
			t[a+"in_proj_qkv.weight"] = []int{c.convDim(), d}
			t[a+"in_proj_z.weight"] = []int{c.valueDim(), d}
			t[a+"in_proj_b.weight"] = []int{hv, d}
			t[a+"in_proj_a.weight"] = []int{hv, d}
			t[a+"conv1d.weight"] = []int{c.convDim(), 1, c.ConvKernel}
			t[a+"dt_bias"] = []int{hv}
			t[a+"A_log"] = []int{hv}
			t[a+"norm.weight"] = []int{c.LinearValueDim}
			t[a+"out_proj.weight"] = []int{d, c.valueDim()}
		} else {
			a := p + "self_attn."
			t[a+"q_proj.weight"] = []int{2 * c.NumHeads * hd, d}
			t[a+"k_proj.weight"] = []int{c.NumKVHeads * hd, d}
			t[a+"v_proj.weight"] = []int{c.NumKVHeads * hd, d}
			t[a+"o_proj.weight"] = []int{d, c.NumHeads * hd}
			t[a+"q_norm.weight"] = []int{hd}
			t[a+"k_norm.weight"] = []int{hd}
			if !c.mtp {
				// the indexer, which a program reads past DenseContext (indexer.go)
				x := a + "indexer."
				t[x+"index_qk_proj.weight"] = []int{(c.IndexerHeads + c.IndexerKVHeads) * c.IndexerHeadDim, d}
				t[x+"q_layernorm.weight"] = []int{c.IndexerHeadDim}
				t[x+"k_layernorm.weight"] = []int{c.IndexerHeadDim}
			}
		}
		m := p + "mlp."
		t[m+"gate.weight"] = []int{c.NumExperts, d}
		t[m+"shared_expert.gate_proj.weight"] = []int{c.SharedIntermediate, d}
		t[m+"shared_expert.up_proj.weight"] = []int{c.SharedIntermediate, d}
		t[m+"shared_expert.down_proj.weight"] = []int{d, c.SharedIntermediate}
		t[m+"shared_expert_gate.weight"] = []int{1, d}
	}
	return t
}

// Build writes a program without a KV cache (a part, as llm.Routed cuts it).
func (c *Config) Build(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins []mlpackage.Feature, out mlpackage.Feature, err error) {
	return llm.BuildUncached(Arch.Name, c, b, w, opts)
}

// RoutedLayers are every layer (llm.Routed).
func (c *Config) RoutedLayers() []int { return llm.LayerRange(0, c.NumLayers) }

// ExpertShape is the experts' sizes.
func (c *Config) ExpertShape() experts.Shape {
	return experts.Shape{Hidden: c.HiddenSize, Inter: c.MoEIntermediate, Experts: c.NumExperts, TopK: c.TopK}
}

// Routing is Qwen4MoeTextTopKRouter's: the softmax over every expert's logit, the top k of it
// renormalized to sum to 1.
func (c *Config) Routing() experts.Routing { return experts.Routing{Score: "softmax", Norm: true} }

// ExpertNames is empty: the host runs the experts in MXFP4 (HostExperts).
func (c *Config) ExpertNames(int) experts.Names { return experts.Names{} }

// HostExperts are layer's experts in MXFP4, as a checkpoint derived from the release holds them
// (the release's are bf16, as Qwen3.6's), and the router, from which the host guesses the next
// layer's experts: with no norm, the next router runs on this layer's input (moe_x_N, the gated
// residual's mix, already normed), where Qwen3.6's guess turns one norm's into the next's.
func (c *Config) HostExperts(layer int) experts.MXFP4 {
	p := c.layer(layer) + "mlp."
	e := p + "experts."
	return experts.MXFP4{
		GateUpBlocks: e + "gate_up_proj_blocks", GateUpScales: e + "gate_up_proj_scales",
		DownBlocks: e + "down_proj_blocks", DownScales: e + "down_proj_scales",
		Router: p + "gate.weight",
	}
}

// ExpertAct is the SwiGLU: silu(gate)·up.
func (c *Config) ExpertAct() experts.Act { return experts.Act{Kind: experts.ActSiLU} }

// StepInputs gives the inputs of a step of valid tokens from pos (llm.Cached): the full attention
// layers' causal mask and rotary tables, step_valid, and with more than a token a step the
// windows' picks: step_window for the Gated DeltaNet's convolutions, step_window_ple for the
// n-gram embedding's (row j picks row valid+j of the window and the step's rows).
func (c *Config) StepInputs(pos, valid, q, cache int) map[string][]float32 {
	ok := make([]float32, q)
	for t := range min(valid, q) {
		ok[t] = 1
	}
	cos, sin := blocks.RopeValues(c.RopeInvFreq(), pos, q, c.RotaryDim())
	in := map[string][]float32{
		"mask_full_attention":     blocks.StepMask(pos, q, cache, 0),
		"rope_cos_full_attention": cos,
		"rope_sin_full_attention": sin,
		"step_valid":              ok,
	}
	pick := func(w int) []float32 {
		p := make([]float32, w*(q+w))
		for j := range w {
			p[j*(q+w)+min(valid, q)+j] = 1
		}
		return p
	}
	if k := c.ConvKernel; k > 1 && q > 1 {
		in["step_window"] = pick(k - 1)
	}
	if c.NGramLayer() >= 0 && c.pleWindow() > 0 && q > 1 {
		in["step_window_ple"] = pick(c.pleWindow())
	}
	if cache+q > c.DenseContext() {
		for k, v := range c.idxInputs(pos, valid, q, cache) {
			in[k] = v
		}
	}
	return in
}

// RopeInvFreq is the inverse frequencies of the rotary dimensions.
func (c *Config) RopeInvFreq() []float64 {
	return blocks.DefaultRopeInvFreq(c.RopeParameters.Theta, c.RotaryDim())
}

// pleWindow is the rows before a token the n-gram embedding's convolution reads: kernel-1 taps
// ngram_size apart.
func (c *Config) pleWindow() int { return (c.PLEConvKernel - 1) * c.NGramSize }
