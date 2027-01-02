package nemotronh

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/llm/paged"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// Arch registers Nemotron-H with the whitelist in internal/llm. As Qwen3.6's (qwen35moe) the
// model is cut at every MoE layer's experts (llm.Routed): the Neural Engine runs the Mamba-2 and
// attention layers, the routers' logits and the shared experts, and the host picks the experts and
// runs them on its CPU.
var Arch = &llm.Arch{
	Name:          "nemotron_h",
	Title:         "Nemotron-H",
	ModelTypes:    []string{"nemotron_h"},
	Architectures: []string{"NemotronHForCausalLM"},
	Format:        "lut8",
	LastRow:       true,
	LoadConfig:    llm.LoadModel(ParseConfig),
}

func init() { llm.Register(Arch) }

var (
	_ llm.HostRouted   = (*Config)(nil)
	_ llm.SharedRouted = (*Config)(nil)
	_ llm.Paged        = (*Config)(nil)
)

// Hidden is the hidden size.
func (c *Config) Hidden() int { return c.HiddenSize }

// Layers is the number of layers, each one block (Kind).
func (c *Config) Layers() int { return c.NumLayers }

// Output is the logits.
func (c *Config) Output() (int, bool) { return c.VocabSize, true }

// Embedding names the token embedding table.
func (c *Config) Embedding() string { return "backbone.embeddings.weight" }

// Head names the output layer's weight.
func (c *Config) Head() string { return "lm_head.weight" }

// finalNorm names the norm after the last layer.
func (c *Config) finalNorm() string { return "backbone.norm_f.weight" }

// layer is the prefix of layer i's tensors.
func layer(i int) string { return fmt.Sprintf("backbone.layers.%d.", i) }

// Tensors lists the tensors the programs read: not the routed experts', which the host runs
// (HostExperts), nor the routers' correction bias, which only the host's choice of the experts
// reads (experts.Routing.Bias).
func (c *Config) Tensors() map[string][]int {
	d := c.HiddenSize
	t := map[string][]int{
		c.Embedding(): {c.VocabSize, d},
		c.finalNorm(): {d},
		c.Head():      {c.VocabSize, d},
	}
	for i := range c.NumLayers {
		p := layer(i)
		m := p + "mixer."
		t[p+"norm.weight"] = []int{d}
		switch c.Kind(i) {
		case Mamba:
			t[m+"in_proj.weight"] = []int{c.inProj(), d}
			t[m+"conv1d.weight"] = []int{c.convDim(), 1, c.ConvKernel}
			if c.convBias() {
				t[m+"conv1d.bias"] = []int{c.convDim()}
			}
			t[m+"dt_bias"] = []int{c.MambaHeads}
			t[m+"A_log"] = []int{c.MambaHeads}
			t[m+"D"] = []int{c.MambaHeads}
			t[m+"norm.weight"] = []int{c.mambaInter()}
			t[m+"out_proj.weight"] = []int{d, c.mambaInter()}
		case Attention:
			hd := c.HeadDim
			t[m+"q_proj.weight"] = []int{c.NumHeads * hd, d}
			t[m+"k_proj.weight"] = []int{c.NumKVHeads * hd, d}
			t[m+"v_proj.weight"] = []int{c.NumKVHeads * hd, d}
			t[m+"o_proj.weight"] = []int{d, c.NumHeads * hd}
		case MoELayer:
			t[m+"gate.weight"] = []int{c.NumExperts, d}
			t[m+"shared_experts.up_proj.weight"] = []int{c.SharedIntermediate, d}
			t[m+"shared_experts.down_proj.weight"] = []int{d, c.SharedIntermediate}
		case MLP:
			t[m+"up_proj.weight"] = []int{c.Intermediate, d}
			t[m+"down_proj.weight"] = []int{d, c.Intermediate}
		}
	}
	return t
}

// MaxContext is max_position_embeddings: 1048576 for the 30B-A3B models.
func (c *Config) MaxContext() int { return c.MaxPositions }

// RoutedLayers are the MoE layers (llm.Routed).
func (c *Config) RoutedLayers() []int { return c.LayersOf(MoELayer) }

// HasSharedExpert reports that every MoE layer has a shared expert (llm.SharedRouted).
func (c *Config) HasSharedExpert() bool { return true }

// ExpertShape is the experts' sizes.
func (c *Config) ExpertShape() experts.Shape {
	return experts.Shape{Hidden: c.HiddenSize, Inter: c.MoEIntermediate, Experts: c.NumExperts, TopK: c.TopK}
}

// Routing is NemotronHTopkRouter's: the sigmoid of every expert's logit, the experts chosen by it
// plus e_score_correction_bias, their sigmoids renormalized (norm_topk_prob) and multiplied by
// routed_scaling_factor.
func (c *Config) Routing() experts.Routing {
	return experts.Routing{Score: "sigmoid", Bias: true, Norm: true, Scale: c.RoutedScale}
}

// ExpertNames are layer's experts as the release holds them: an up and a down projection each
// (no gate), and the router's correction bias.
func (c *Config) ExpertNames(l int) experts.Names {
	m := layer(l) + "mixer."
	return experts.Names{
		Up:   func(e int) string { return fmt.Sprintf("%sexperts.%d.up_proj.weight", m, e) },
		Down: func(e int) string { return fmt.Sprintf("%sexperts.%d.down_proj.weight", m, e) },
		Bias: m + "gate.e_score_correction_bias",
	}
}

// HostExperts are layer's experts in a checkpoint written for the host, an expert's up
// projection in the place of the gate and up rows of the others (experts.ActReLU2).
func (c *Config) HostExperts(l int) experts.MXFP4 {
	p := layer(l)
	e := p + "mixer.experts."
	return experts.MXFP4{
		GateUpBlocks: e + "up_proj_blocks", GateUpScales: e + "up_proj_scales",
		DownBlocks: e + "down_proj_blocks", DownScales: e + "down_proj_scales",
		Router: p + "mixer.gate.weight", Norm: p + "norm.weight",
		ChoiceBias: p + "mixer.gate.e_score_correction_bias",
	}
}

// ExpertAct is relu²: relu(up)² (no gate).
func (c *Config) ExpertAct() experts.Act { return experts.Act{Kind: experts.ActReLU2} }

// Build writes a program without a KV cache (a part, as llm.Routed cuts it).
func (c *Config) Build(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins []mlpackage.Feature, out mlpackage.Feature, err error) {
	return llm.BuildUncached("nemotronh", c, b, w, opts)
}

// BuildCached writes a part of the model (llm.Cached, llm.Routed): a part ends where an MoE
// layer's experts begin, and with opts.Paged where an attention layer begins.
func (c *Config) BuildCached(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins, outs []mlpackage.Feature, err error) {
	if _, chunked := llm.CacheChunks(opts.Cache); opts.Cache > 0 && opts.Paged == 0 && chunked {
		return nil, nil, fmt.Errorf("nemotronh: a KV cache of %d is over the Neural Engine's dimension limit; split the model at its attention (Paged) for a longer one", opts.Cache)
	}
	routed := func(i int) bool { return c.Kind(i) == MoELayer }
	isPaged := func(i int) bool { return opts.Paged > 0 && opts.Cache > 0 && c.Kind(i) == Attention }
	first, afterAttn, err := blocks.NormalizeRoutedOptions("nemotronh", &opts, c.NumLayers, Arch.Format, nil, routed, isPaged)
	if err != nil {
		return nil, nil, err
	}
	m := &builder{Graph: &blocks.Graph{Name: "nemotronh", B: b, W: w, Opts: opts}, cfg: c, opts: opts, seq: opts.Seq, d: c.HiddenSize}
	return buildRouted(m, first, afterAttn, m.seq, m.d, c.NumLayers, c.VocabSize, c.Head())
}

// StepInputs gives the inputs of a step of valid tokens from pos (llm.Cached): the attention's
// causal mask over the cache and the step, and PagedStepInputs's.
func (c *Config) StepInputs(pos, valid, q, cache int) map[string][]float32 {
	in := c.PagedStepInputs(pos, valid, q, cache)
	in["mask_attention"] = blocks.StepMask(pos, q, cache, 0)
	return in
}

// PagedStepInputs is StepInputs for a program split at its attention (llm.Paged): step_valid (1,
// seq, 1), 1 for the step's tokens and 0 for padding, and with more than a token a step
// step_window (1, ConvKernel-1, seq+ConvKernel-1), which picks the convolutions' window after the
// step's tokens. The attention has no positional encoding: no rotary tables.
func (c *Config) PagedStepInputs(pos, valid, q, cache int) map[string][]float32 {
	ok := make([]float32, q)
	for t := range min(valid, q) {
		ok[t] = 1
	}
	in := map[string][]float32{"step_valid": ok}
	if k := c.ConvKernel; k > 1 && q > 1 {
		w := make([]float32, (k-1)*(q+k-1))
		for j := range k - 1 {
			w[j*(q+k-1)+min(valid, q)+j] = 1
		}
		in["step_window"] = w
	}
	return in
}

// PagedLayers are the attention layers.
func (c *Config) PagedLayers() []int { return c.LayersOf(Attention) }

// PagedShape is the attention's heads, kv heads and head size, its scores scaled by
// 1/sqrt(head_dim).
func (c *Config) PagedShape() paged.Shape {
	return paged.Shape{Heads: c.NumHeads, KVHeads: c.NumKVHeads, HeadDim: c.HeadDim}
}

// PagedKV is layer itself: every attention layer has its own keys and values.
func (c *Config) PagedKV(layer int) int { return layer }
