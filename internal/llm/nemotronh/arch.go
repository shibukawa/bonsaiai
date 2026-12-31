package nemotronh

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// Arch registers Nemotron-H's mixture of experts models with the whitelist in internal/llm. As
// Qwen3.6's and Qwen4's, the model is cut at its experts (llm.Routed): the Neural Engine runs the
// Mamba2 and attention layers, the router's logits and the shared expert, and the host picks the
// experts and runs them on its CPU. Only the E blocks are routed, so a part holds the Mamba2 and
// attention blocks between two of them.
var Arch = &llm.Arch{
	Name:          "nemotron_h_moe",
	Title:         "Nemotron-H MoE",
	ModelTypes:    []string{"nemotron_h"},
	Architectures: []string{"NemotronHForCausalLM"},
	Format:        "lut8",
	LastRow:       true,
	LoadConfig:    llm.LoadModel(ParseConfig),
}

func init() { llm.Register(Arch) }

var (
	_ llm.Cached = (*Config)(nil)
	_ llm.Routed = (*Config)(nil)
)

const prefix = "backbone."

func (c *Config) layer(i int) string { return fmt.Sprintf("%slayers.%d.", prefix, i) }

// Hidden is the hidden size, the width of the token embedding (x of the first part).
func (c *Config) Hidden() int { return c.HiddenSize }

// Layers is the number of blocks.
func (c *Config) Layers() int { return c.NumLayers }

// Output is the logits.
func (c *Config) Output() (int, bool) { return c.VocabSize, true }

// Embedding names the token embedding table.
func (c *Config) Embedding() string { return prefix + "embeddings.weight" }

// Head names the output layer's weight: lm_head, or the embedding table when they are tied.
func (c *Config) Head() string {
	if c.TieWordEmbed {
		return c.Embedding()
	}
	return "lm_head.weight"
}

// Tensors lists the tensors the programs read. The checkpoint also has the routed experts
// (mixer.experts.N.up_proj, down_proj) and the bias of their choice (mixer.gate.
// e_score_correction_bias, F32), which the host reads.
func (c *Config) Tensors() map[string][]int {
	d := c.HiddenSize
	t := map[string][]int{c.Embedding(): {c.VocabSize, d}, prefix + "norm_f.weight": {d}}
	if !c.TieWordEmbed {
		t[c.Head()] = []int{c.VocabSize, d}
	}
	for i := range c.NumLayers {
		p := c.layer(i)
		t[p+"norm.weight"] = []int{d}
		x := p + "mixer."
		switch c.Kind(i) {
		case Mamba:
			t[x+"in_proj.weight"] = []int{c.InProj(), d}
			t[x+"conv1d.weight"] = []int{c.ConvDim(), 1, c.ConvKernel}
			if c.convBias() {
				t[x+"conv1d.bias"] = []int{c.ConvDim()}
			}
			t[x+"dt_bias"] = []int{c.MambaHeads}
			t[x+"A_log"] = []int{c.MambaHeads}
			t[x+"D"] = []int{c.MambaHeads}
			t[x+"norm.weight"] = []int{c.Inner()}
			t[x+"out_proj.weight"] = []int{d, c.Inner()}
		case Attention:
			nh, nkv, hd := c.NumHeads, c.NumKVHeads, c.HeadDim
			t[x+"q_proj.weight"] = []int{nh * hd, d}
			t[x+"k_proj.weight"] = []int{nkv * hd, d}
			t[x+"v_proj.weight"] = []int{nkv * hd, d}
			t[x+"o_proj.weight"] = []int{d, nh * hd}
		case MoE:
			t[x+"gate.weight"] = []int{c.NumExperts, d}
			t[x+"shared_experts.up_proj.weight"] = []int{c.SharedInter, d}
			t[x+"shared_experts.down_proj.weight"] = []int{d, c.SharedInter}
		case MLP:
			t[x+"up_proj.weight"] = []int{c.Intermediate, d}
			t[x+"down_proj.weight"] = []int{d, c.Intermediate}
		}
	}
	return t
}

// Build writes a program without a KV cache (a part, as llm.Routed cuts it).
func (c *Config) Build(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins []mlpackage.Feature, out mlpackage.Feature, err error) {
	return llm.BuildUncached(Arch.Name, c, b, w, opts)
}

// RoutedLayers are the mixture of experts blocks (E).
func (c *Config) RoutedLayers() []int {
	return llm.LayersWhere([]byte(c.Pattern), func(_ int, k byte) bool { return k == MoE })
}

// ExpertShape is the experts' sizes.
func (c *Config) ExpertShape() experts.Shape {
	return experts.Shape{Hidden: c.HiddenSize, Inter: c.MoEIntermediate, Experts: c.NumExperts, TopK: c.TopK}
}

// Routing is NemotronHTopkRouter's: each expert's score the sigmoid of its logit, the top k
// chosen by the score plus e_score_correction_bias, weighed by their scores renormalized to sum
// to 1, times routed_scaling_factor.
func (c *Config) Routing() experts.Routing {
	return experts.Routing{Score: "sigmoid", Bias: true, Norm: true, Scale: c.RoutedScale}
}

// ExpertNames are layer's experts in the checkpoint: one projection up and one down (not gated),
// and the bias of the choice.
func (c *Config) ExpertNames(layer int) experts.Names {
	e := c.layer(layer) + "mixer.experts."
	return experts.Names{
		Up:   func(i int) string { return fmt.Sprintf("%s%d.up_proj.weight", e, i) },
		Down: func(i int) string { return fmt.Sprintf("%s%d.down_proj.weight", e, i) },
		Bias: c.layer(layer) + "mixer.gate.e_score_correction_bias",
	}
}

// StepInputs gives the inputs of a step of valid tokens from pos (llm.Cached): the attention
// layers' causal mask, step_valid (the padded rows leave the Mamba2 state as it is), and with more
// than a token a step step_window, the convolutions' pick of the window after the step's tokens
// (row j picks row valid+j of the window and the step's rows).
func (c *Config) StepInputs(pos, valid, q, cache int) map[string][]float32 {
	ok := make([]float32, q)
	for t := range min(valid, q) {
		ok[t] = 1
	}
	in := map[string][]float32{"step_valid": ok}
	if c.HasKind(Attention) {
		in["mask_attention"] = blocks.StepMask(pos, q, cache, 0)
	}
	if k := c.ConvKernel; k > 1 && q > 1 && c.HasKind(Mamba) {
		w := k - 1
		p := make([]float32, w*(q+w))
		for j := range w {
			p[j*(q+w)+min(valid, q)+j] = 1
		}
		in["step_window"] = p
	}
	return in
}
