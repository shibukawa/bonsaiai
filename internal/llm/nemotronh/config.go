// Package nemotronh converts NVIDIA's Nemotron-H language models (Hugging Face `nemotron_h`:
// Nemotron-3-Nano-30B-A3B and its post-trained Nemotron-Labs-Cascade-3-30B-A3B) into Core ML
// programs for the Neural Engine.
//
// A Nemotron-H layer is one block of four kinds, as hybrid_override_pattern spells them: a
// Mamba-2 mixer (M), grouped query attention without positional encoding (*), a mixture of experts
// (E) or a dense MLP (-). Each is a pre-norm block, the residual plus the block of the RMS normed
// input. The MLPs and the experts are an up and a down projection with relu² between them (no
// gate). The router is DeepSeek-V3's: a sigmoid of the logits, a bias added to choose the experts
// and not to weigh them, the chosen ones' scores renormalized and multiplied by
// routed_scaling_factor, and a shared expert added to every token.
package nemotronh

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
)

// Layer kinds, as hybrid_override_pattern spells them.
const (
	Mamba     = 'M'
	Attention = '*'
	MoELayer  = 'E'
	MLP       = '-'
)

// Config is the subset of config.json the conversion needs.
type Config struct {
	HiddenSize   int     `json:"hidden_size"`
	NumLayers    int     `json:"num_hidden_layers"`
	Pattern      string  `json:"hybrid_override_pattern"`
	VocabSize    int     `json:"vocab_size"`
	NormEps      float64 `json:"layer_norm_epsilon"`
	TieWordEmbed bool    `json:"tie_word_embeddings"`
	MaxPositions int     `json:"max_position_embeddings"`

	// attention
	NumHeads      int  `json:"num_attention_heads"`
	NumKVHeads    int  `json:"num_key_value_heads"`
	HeadDim       int  `json:"head_dim"`
	AttentionBias bool `json:"attention_bias"`

	// Mamba-2: heads of MambaHeadDim channels, the state of each head (MambaHeadDim, StateSize),
	// its B and C shared by consecutive heads in NGroups groups, a depthwise convolution of
	// ConvKernel over x, B and C.
	MambaHeads   int     `json:"mamba_num_heads"`
	MambaHeadDim int     `json:"mamba_head_dim"`
	StateSize    int     `json:"ssm_state_size"`
	NGroups      int     `json:"n_groups"`
	MambaNGroups int     `json:"mamba_n_groups"` // the name of configuration_nemotron_h.py's argument
	ConvKernel   int     `json:"conv_kernel"`
	ConvBias     *bool   `json:"use_conv_bias"`
	MambaAct     string  `json:"mamba_hidden_act"`
	MambaBias    bool    `json:"mamba_proj_bias"`
	UseBias      bool    `json:"use_bias"`
	TimeStepLim  []any   `json:"time_step_limit"`
	ChunkSize    int     `json:"chunk_size"`
	ResidualFP32 bool    `json:"residual_in_fp32"`
	mambaLimit   float64 // the upper limit of dt (time_step_limit), +Inf for none

	// MLPs and experts
	MLPAct             string  `json:"mlp_hidden_act"`
	MLPBias            bool    `json:"mlp_bias"`
	Intermediate       int     `json:"intermediate_size"`
	NumExperts         int     `json:"n_routed_experts"`
	TopK               int     `json:"num_experts_per_tok"`
	MoEIntermediate    int     `json:"moe_intermediate_size"`
	SharedIntermediate int     `json:"moe_shared_expert_intermediate_size"`
	SharedExperts      *int    `json:"n_shared_experts"`
	NormTopK           *bool   `json:"norm_topk_prob"`
	RoutedScale        float64 `json:"routed_scaling_factor"`
	NGroup             int     `json:"n_group"`
	TopKGroup          int     `json:"topk_group"`
}

// ParseConfig parses config.json and rejects settings the conversion does not handle.
func ParseConfig(raw []byte) (*Config, error) {
	var top struct {
		ModelType string `json:"model_type"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, fmt.Errorf("nemotronh: %w", err)
	}
	if top.ModelType != "nemotron_h" {
		return nil, fmt.Errorf("nemotronh: model_type %q is not supported", top.ModelType)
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

// check fills the defaults (configuration_nemotron_h.py's) and rejects what Build does not
// implement.
func (c *Config) check() error {
	c.NormEps = cmp.Or(c.NormEps, 1e-5)
	c.MambaAct = cmp.Or(c.MambaAct, "silu")
	c.MLPAct = cmp.Or(c.MLPAct, "relu2")
	c.ConvKernel = cmp.Or(c.ConvKernel, 4)
	c.NGroups = cmp.Or(c.NGroups, c.MambaNGroups, 8)
	if c.HeadDim == 0 && c.NumHeads > 0 {
		c.HeadDim = c.HiddenSize / c.NumHeads
	}
	if c.NumLayers <= 0 || len(c.Pattern) != c.NumLayers {
		return fmt.Errorf("nemotronh: a hybrid_override_pattern of %d for %d layers", len(c.Pattern), c.NumLayers)
	}
	var mamba, attn, moe, mlp int
	for i, k := range c.Pattern {
		switch k {
		case Mamba:
			mamba++
		case Attention:
			attn++
			if i == 0 {
				// llm.Paged splits the model before an attention layer, never before layer 0
				return fmt.Errorf("nemotronh: an attention layer first is not supported")
			}
		case MoELayer:
			moe++
		case MLP:
			mlp++
		default:
			return fmt.Errorf("nemotronh: layer kind %q in hybrid_override_pattern", k)
		}
	}
	switch {
	case c.HiddenSize <= 0 || c.VocabSize <= 0:
		return fmt.Errorf("nemotronh: hidden size %d, vocabulary %d", c.HiddenSize, c.VocabSize)
	case c.TieWordEmbed:
		return fmt.Errorf("nemotronh: tied word embeddings are not supported")
	case c.ResidualFP32:
		// the residual stream is fp16 on the Neural Engine; the release keeps it in bf16
		return fmt.Errorf("nemotronh: residual_in_fp32 is not supported")
	}
	if attn > 0 {
		switch {
		case c.NumHeads <= 0 || c.NumKVHeads <= 0 || c.NumHeads%c.NumKVHeads != 0:
			return fmt.Errorf("nemotronh: %d attention heads over %d kv heads", c.NumHeads, c.NumKVHeads)
		case c.AttentionBias:
			return fmt.Errorf("nemotronh: attention_bias is not supported")
		}
	}
	if mamba > 0 {
		switch {
		case c.MambaHeads <= 0 || c.MambaHeadDim <= 0 || c.StateSize <= 0:
			return fmt.Errorf("nemotronh: Mamba heads %d of %d, state %d", c.MambaHeads, c.MambaHeadDim, c.StateSize)
		case c.NGroups <= 0 || c.MambaHeads%c.NGroups != 0:
			return fmt.Errorf("nemotronh: %d Mamba heads in %d groups", c.MambaHeads, c.NGroups)
		case c.mambaInter()%c.NGroups != 0:
			return fmt.Errorf("nemotronh: the gated norm's groups: %d channels in %d", c.mambaInter(), c.NGroups)
		case c.MambaAct != "silu":
			return fmt.Errorf("nemotronh: mamba_hidden_act %q is not supported", c.MambaAct)
		case c.MambaBias || c.UseBias:
			return fmt.Errorf("nemotronh: biases of the Mamba projections (mamba_proj_bias, use_bias) are not supported")
		case c.ConvKernel < 1:
			return fmt.Errorf("nemotronh: conv_kernel %d", c.ConvKernel)
		}
		lim, err := timeStepLimit(c.TimeStepLim)
		if err != nil {
			return err
		}
		c.mambaLimit = lim
	}
	if moe+mlp > 0 {
		switch {
		case c.MLPAct != "relu2":
			return fmt.Errorf("nemotronh: mlp_hidden_act %q is not supported", c.MLPAct)
		case c.MLPBias:
			return fmt.Errorf("nemotronh: mlp_bias is not supported")
		}
	}
	if mlp > 0 && c.Intermediate <= 0 {
		return fmt.Errorf("nemotronh: intermediate_size %d", c.Intermediate)
	}
	if moe > 0 {
		switch {
		case c.NumExperts <= 0 || c.TopK <= 0 || c.TopK > c.NumExperts:
			return fmt.Errorf("nemotronh: %d of %d experts a token", c.TopK, c.NumExperts)
		case c.NumExperts > 32767:
			return fmt.Errorf("nemotronh: %d experts", c.NumExperts)
		case c.NormTopK != nil && !*c.NormTopK:
			return fmt.Errorf("nemotronh: the chosen experts' weights not renormalized (norm_topk_prob false) are not supported")
		case c.NGroup > 1 || c.TopKGroup > 1:
			return fmt.Errorf("nemotronh: grouped routing (n_group %d, topk_group %d) is not supported", c.NGroup, c.TopKGroup)
		case c.SharedExperts != nil && *c.SharedExperts != 1:
			return fmt.Errorf("nemotronh: %d shared experts (n_shared_experts) are not supported", *c.SharedExperts)
		case c.MoEIntermediate <= 0 || c.MoEIntermediate%32 != 0 || c.HiddenSize%32 != 0:
			return fmt.Errorf("nemotronh: experts of %d x %d: MXFP4 takes sizes of whole blocks of 32", c.HiddenSize, c.MoEIntermediate)
		case c.SharedIntermediate <= 0:
			return fmt.Errorf("nemotronh: no shared expert (moe_shared_expert_intermediate_size %d)", c.SharedIntermediate)
		}
		c.RoutedScale = cmp.Or(c.RoutedScale, 1)
	}
	return nil
}

// timeStepLimit reads time_step_limit, (low, high) of dt after its softplus: the release has none
// (configuration_nemotron_h.py's default (0, inf), which changes nothing). A lower limit above 0 is
// not supported.
func timeStepLimit(v []any) (float64, error) {
	if len(v) == 0 {
		return math.Inf(1), nil
	}
	num := func(x any) (float64, bool) {
		switch t := x.(type) {
		case float64:
			return t, true
		case string: // json has no infinity: "inf" in some exports
			if t == "inf" || t == "Infinity" {
				return math.Inf(1), true
			}
		}
		return 0, false
	}
	lo, ok1 := num(v[0])
	hi, ok2 := num(v[len(v)-1])
	if len(v) != 2 || !ok1 || !ok2 || lo != 0 || hi <= 0 {
		return 0, fmt.Errorf("nemotronh: time_step_limit %v is not supported", v)
	}
	return hi, nil
}

// Kind is layer i's kind (Mamba, Attention, MoELayer or MLP).
func (c *Config) Kind(i int) byte { return c.Pattern[i] }

// LayersOf are the layers of kind k.
func (c *Config) LayersOf(k byte) []int {
	var out []int
	for i := range c.NumLayers {
		if c.Pattern[i] == k {
			out = append(out, i)
		}
	}
	return out
}

// mambaInter is the Mamba mixer's inner width (heads times their size), convDim its
// convolution's channels (x, B and C) and inProj the rows of in_proj: the gate z, x, B, C and dt.
func (c *Config) mambaInter() int { return c.MambaHeads * c.MambaHeadDim }
func (c *Config) groupDim() int   { return c.NGroups * c.StateSize }
func (c *Config) convDim() int    { return c.mambaInter() + 2*c.groupDim() }
func (c *Config) inProj() int     { return c.mambaInter() + c.convDim() + c.MambaHeads }

// convBias reports whether the convolution has a bias (use_conv_bias, true by default).
func (c *Config) convBias() bool { return c.ConvBias == nil || *c.ConvBias }
