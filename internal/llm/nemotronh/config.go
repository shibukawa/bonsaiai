// Package nemotronh converts NVIDIA's Nemotron-H mixture of experts models (Hugging Face
// `nemotron_h`, NemotronHForCausalLM: Nemotron 3 Nano 30B-A3B and Nemotron-Labs-Cascade-3-30B-A3B,
// post-trained from it) for bonsaiai.
//
// A layer is one block of one kind, after hybrid_override_pattern: M a Mamba2 mixer, * an attention
// layer, E a mixture of experts, - a dense MLP. Each block is a pre-norm residual: x + mixer(norm(x)).
// Cascade-3 has 52: 23 Mamba2, 23 mixtures of experts (128 experts of which 6 a token, and a shared
// one) and 6 attention layers.
//
//   - Mamba2 (NemotronHMamba2Mixer): in_proj gives the gate z, xBC and dt (one a head); a
//     depthwise causal convolution and silu over xBC; the state space scan of each head (head_dim
//     values, ssm_state_size states; B and C of n_groups groups, each shared by num_heads/n_groups
//     consecutive heads); D times x added; the gated RMS norm over groups of the heads' values
//     (norm(y silu(z)), each of n_groups groups normed alone); out_proj.
//   - attention: grouped query attention with no position embedding (no RoPE: the Mamba2 layers
//     carry the order) and no norms of the queries and keys.
//   - the experts and the shared expert are not gated: down(relu(up x)^2). The router scores the
//     experts by the sigmoid of their logits, chooses the top k by the score plus a bias
//     (e_score_correction_bias), and weighs them by their scores renormalized, times
//     routed_scaling_factor.
package nemotronh

import (
	"cmp"
	"encoding/json"
	"fmt"
	"strings"
)

// Config is the subset of config.json the conversion needs.
type Config struct {
	HiddenSize    int     `json:"hidden_size"`
	NumLayers     int     `json:"num_hidden_layers"`
	VocabSize     int     `json:"vocab_size"`
	Pattern       string  `json:"hybrid_override_pattern"`
	NormEps       float64 `json:"layer_norm_epsilon"`
	TieWordEmbed  bool    `json:"tie_word_embeddings"`
	ResidualFP32  bool    `json:"residual_in_fp32"`
	MaxPositions  int     `json:"max_position_embeddings"`
	EOSTokenID    int     `json:"eos_token_id"`
	MLPHiddenAct  string  `json:"mlp_hidden_act"`
	MLPBias       bool    `json:"mlp_bias"`
	Intermediate  int     `json:"intermediate_size"`
	AttentionBias bool    `json:"attention_bias"`

	// attention
	NumHeads   int `json:"num_attention_heads"`
	NumKVHeads int `json:"num_key_value_heads"`
	HeadDim    int `json:"head_dim"`

	// Mamba2
	MambaHeads   int       `json:"mamba_num_heads"`
	MambaHeadDim int       `json:"mamba_head_dim"`
	StateSize    int       `json:"ssm_state_size"`
	Groups       int       `json:"n_groups"`
	ConvKernel   int       `json:"conv_kernel"`
	ConvBias     *bool     `json:"use_conv_bias"`
	ProjBias     bool      `json:"use_bias"`
	MambaAct     string    `json:"mamba_hidden_act"`
	DtLimit      []float64 `json:"time_step_limit"`

	// mixture of experts
	NumExperts      int     `json:"n_routed_experts"`
	TopK            int     `json:"num_experts_per_tok"`
	MoEIntermediate int     `json:"moe_intermediate_size"`
	SharedInter     int     `json:"moe_shared_expert_intermediate_size"`
	SharedExperts   int     `json:"n_shared_experts"`
	NormTopK        *bool   `json:"norm_topk_prob"`
	RoutedScale     float64 `json:"routed_scaling_factor"`
	NGroup          int     `json:"n_group"`
	TopKGroup       int     `json:"topk_group"`
}

// The kinds of block (hybrid_override_pattern's letters).
const (
	Mamba     = 'M'
	Attention = '*'
	MoE       = 'E'
	MLP       = '-'
)

// ParseConfig parses config.json (nemotron_h) and rejects settings the conversion does not handle.
func ParseConfig(raw []byte) (*Config, error) {
	var top struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, fmt.Errorf("nemotronh: %w", err)
	}
	if top.ModelType != "nemotron_h" {
		return nil, fmt.Errorf("nemotronh: model_type %q is not nemotron_h", top.ModelType)
	}
	var c Config
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("nemotronh: %w", err)
	}
	if err := c.check(); err != nil {
		return nil, err
	}
	return &c, nil
}

// check fills the defaults (configuration_nemotron_h.py's) and rejects what is not implemented.
func (c *Config) check() error {
	c.NormEps = cmp.Or(c.NormEps, 1e-5)
	c.MLPHiddenAct = cmp.Or(c.MLPHiddenAct, "relu2")
	c.MambaAct = cmp.Or(c.MambaAct, "silu")
	c.Groups = cmp.Or(c.Groups, 8)
	c.ConvKernel = cmp.Or(c.ConvKernel, 4)
	c.MambaHeadDim = cmp.Or(c.MambaHeadDim, 64)
	c.StateSize = cmp.Or(c.StateSize, 128)
	c.NGroup = cmp.Or(c.NGroup, 1)
	c.TopKGroup = cmp.Or(c.TopKGroup, 1)
	c.SharedExperts = cmp.Or(c.SharedExperts, 1)
	c.RoutedScale = cmp.Or(c.RoutedScale, 1)
	if c.HeadDim == 0 && c.NumHeads > 0 {
		c.HeadDim = c.HiddenSize / c.NumHeads
	}

	if c.NumLayers <= 0 || len(c.Pattern) != c.NumLayers {
		return fmt.Errorf("nemotronh: hybrid_override_pattern of %d blocks for %d layers", len(c.Pattern), c.NumLayers)
	}
	if strings.Trim(c.Pattern, "M*E-") != "" {
		return fmt.Errorf("nemotronh: hybrid_override_pattern %q has blocks other than M, *, E and -", c.Pattern)
	}
	if !strings.ContainsRune(c.Pattern, MoE) {
		return fmt.Errorf("nemotronh: no mixture of experts layer (E) in %q: the dense Nemotron-H models are not supported", c.Pattern)
	}
	if c.MLPHiddenAct != "relu2" {
		return fmt.Errorf("nemotronh: mlp_hidden_act %q is not supported (relu2 is)", c.MLPHiddenAct)
	}
	if c.MambaAct != "silu" {
		return fmt.Errorf("nemotronh: mamba_hidden_act %q is not supported (silu is)", c.MambaAct)
	}
	if c.MLPBias || c.AttentionBias || c.ProjBias {
		return fmt.Errorf("nemotronh: biases of the MLPs, the attention or the Mamba2 projections are not supported")
	}
	if c.ResidualFP32 {
		return fmt.Errorf("nemotronh: residual_in_fp32 is not supported")
	}
	if len(c.DtLimit) == 2 && (c.DtLimit[0] > 0 || c.DtLimit[1] < 1e30) {
		// the checkpoint's is (0, inf), which clamps nothing
		return fmt.Errorf("nemotronh: time_step_limit %v is not supported", c.DtLimit)
	}
	if c.HasKind(Attention) && (c.NumKVHeads <= 0 || c.NumHeads%c.NumKVHeads != 0 || c.HeadDim <= 0) {
		return fmt.Errorf("nemotronh: %d attention heads of %d over %d kv heads", c.NumHeads, c.HeadDim, c.NumKVHeads)
	}
	if c.HasKind(Mamba) {
		switch {
		case c.MambaHeads <= 0 || c.Groups <= 0 || c.MambaHeads%c.Groups != 0:
			return fmt.Errorf("nemotronh: %d Mamba2 heads over %d groups", c.MambaHeads, c.Groups)
		case c.ConvKernel < 1:
			return fmt.Errorf("nemotronh: conv_kernel %d", c.ConvKernel)
		}
	}
	if c.HasKind(MLP) && c.Intermediate <= 0 {
		return fmt.Errorf("nemotronh: intermediate_size %d of the dense MLPs", c.Intermediate)
	}
	switch {
	case c.NumExperts <= 0 || c.TopK <= 0 || c.TopK > c.NumExperts:
		return fmt.Errorf("nemotronh: %d of %d experts a token", c.TopK, c.NumExperts)
	case c.NormTopK != nil && !*c.NormTopK:
		return fmt.Errorf("nemotronh: the chosen experts' weights not renormalized (norm_topk_prob false) are not supported")
	case c.NGroup != 1 || c.TopKGroup != 1:
		return fmt.Errorf("nemotronh: the experts chosen within groups (n_group %d, topk_group %d) are not supported", c.NGroup, c.TopKGroup)
	case c.MoEIntermediate <= 0 || c.MoEIntermediate%32 != 0 || c.HiddenSize%32 != 0:
		return fmt.Errorf("nemotronh: experts of %d x %d: MXFP4 takes sizes of whole blocks of 32", c.HiddenSize, c.MoEIntermediate)
	case c.SharedExperts != 1 || c.SharedInter <= 0:
		return fmt.Errorf("nemotronh: %d shared experts of %d (one is supported)", c.SharedExperts, c.SharedInter)
	}
	if c.VocabSize <= 0 {
		return fmt.Errorf("nemotronh: vocab_size %d", c.VocabSize)
	}
	return nil
}

// Kind is block i's kind: Mamba, Attention, MoE or MLP.
func (c *Config) Kind(i int) byte { return c.Pattern[i] }

// HasKind reports whether some block is of kind k.
func (c *Config) HasKind(k byte) bool { return strings.IndexByte(c.Pattern, k) >= 0 }

// Inner is a Mamba2 layer's values: its heads times their dimension (intermediate_size of the mixer).
func (c *Config) Inner() int { return c.MambaHeads * c.MambaHeadDim }

// ConvDim is the channels of the Mamba2 convolution: x, B and C.
func (c *Config) ConvDim() int { return c.Inner() + 2*c.Groups*c.StateSize }

// InProj is the rows of in_proj: z, xBC and dt.
func (c *Config) InProj() int { return c.Inner() + c.ConvDim() + c.MambaHeads }

// convBias reports whether the Mamba2 convolution has a bias (use_conv_bias, true by default).
func (c *Config) convBias() bool { return c.ConvBias == nil || *c.ConvBias }

// IsConfig reports whether config.json (raw) is of a Nemotron-H model.
func IsConfig(raw []byte) bool {
	var top struct {
		ModelType string `json:"model_type"`
	}
	return json.Unmarshal(raw, &top) == nil && top.ModelType == "nemotron_h"
}
