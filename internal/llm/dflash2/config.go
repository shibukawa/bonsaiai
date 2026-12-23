// Package dflash2 is a DFlash2 drafter (sglang's DFlash2DraftModel, models/dflash.py, trained by
// SpecForge): a small decoder that guesses a block of tokens at once from a target model's
// features, for speculative decoding. The target's features at a position are the hidden states of
// some of its layers (dflash_config.target_layer_ids), side by side; the drafter projects them
// (fc, hidden_norm) into the keys and values of its context, one entry a position, in a window of
// its own KV cache. A block is the token just picked (the anchor) and block_size-1 mask tokens
// after it: each decoder layer attends, causally, over the context and the block, with a dynamic
// convolution across the block's rows around the attention and the MLP. The target's output
// layer gives each mask row its top_k candidates, and a low-rank lattice (the candidate selector)
// scores each candidate after each of the row before's: the drafts are its best path.
//
// The drafter has no embedding table and no output layer of its own: both are the target's.
package dflash2

import (
	"encoding/json"
	"fmt"
	"slices"
)

// Config is the drafter's config.json.
type Config struct {
	HiddenSize       int     `json:"hidden_size"`
	NumLayers        int     `json:"num_hidden_layers"`
	NumHeads         int     `json:"num_attention_heads"`
	NumKVHeads       int     `json:"num_key_value_heads"`
	HeadDim          int     `json:"head_dim"`
	IntermediateSize int     `json:"intermediate_size"`
	VocabSize        int     `json:"vocab_size"`
	DraftVocabSize   int     `json:"draft_vocab_size"`
	NormEps          float64 `json:"rms_norm_eps"`
	HiddenAct        string  `json:"hidden_act"`
	AttentionBias    bool    `json:"attention_bias"`
	GemmaNorm        bool    `json:"use_gemma_norm"`
	IsCausal         *bool   `json:"is_causal"`
	LayerTypes       []string
	SlidingWindow    int     `json:"sliding_window"`
	PartialRotary    float64 `json:"partial_rotary_factor"`
	NeoX             *bool   `json:"rope_is_neox_style"`
	RopeTheta        float64
	EmbedTokens      bool `json:"has_embed_tokens"`
	DFlash           DFlashConfig
	Architectures    []string `json:"architectures"`

	// Embed and Head name the target's embedding table (read on the host) and output layer (in
	// the program): set by the caller, the drafter's checkpoint has neither
	Embed, Head string

	// Speculators is a checkpoint of vLLM's speculators (speculators_model_type dflash2, its
	// models/dflash's create_anchor_block_mask_mod), whose attention differs from sglang's: every
	// row of a block sees every other (sliding_window_non_causal, and full layers always), a
	// sliding layer sees the window's positions before the anchor (not before each row), and
	// full_attention layers see the whole context. Its target_layer_ids (aux_hidden_state_layer_ids)
	// are vLLM's: id k is the hidden state entering the target's layer k (k = its layers: after
	// the last, before the final norm).
	Speculators bool

	// Liquid is a native checkpoint of Liquid AI's LFM3-DFlash2 (model_type lfm3_dflash2_draft,
	// parseLiquid): LFM's tensor names (LiquidWeights), RoPE on pairs of adjacent dims, and the
	// attention of lfm3-metal's drafter (lfm.mm, lfm.metal's attention with Dims.draft): every row
	// of a block sees every other and the whole context before the anchor (full_attention layers),
	// as Speculators' do. Its target_layer_ids are the target's layers whose output it reads.
	Liquid bool
}

// blockSeesAll reports whether every row of a block sees every other and the context before the
// anchor (Speculators', Liquid's), not the rows before it (sglang's).
func (c *Config) blockSeesAll() bool { return c.Speculators || c.Liquid }

// DFlashConfig is config.json's dflash_config.
type DFlashConfig struct {
	BlockSize       int      `json:"block_size"`
	TargetLayers    []int    `json:"target_layer_ids"`
	MaskToken       int      `json:"mask_token_id"`
	AttentionMode   string   `json:"attention_mode"`
	ConvKernel      int      `json:"conv_kernel_size"`
	ConvGroup       int      `json:"conv_group_size"`
	SelectorRank    int      `json:"selector_rank"`
	SelectorTopK    int      `json:"selector_top_k"`
	OutputMult      float64  `json:"output_multiplier"`
	Softcap         *float64 `json:"final_logit_softcapping"`
	ProjectorType   *string  `json:"projector_type"`
	SinkBias        bool     `json:"attention_sink_bias"`
	ValueScale      *float64 `json:"attention_value_scale"`
	NumTargetLayers *int     `json:"num_target_layers"`
	// the target's features: how each is read off a target whose residual is in streams (a
	// hyper-connection, Qwen4). The drafters of RadixArk were trained on the next layer's mix
	// (post_next_hc_mix) and do not say so; one that says another is refused.
	FeatureSource string `json:"feature_source"`
}

// ParseConfig parses the drafter's config.json and refuses what the program does not implement:
// sglang's (dflash_config) or vLLM speculators' (speculators_model_type dflash2).
func ParseConfig(raw []byte) (*Config, error) {
	var kind struct {
		Speculators string `json:"speculators_model_type"`
		ModelType   string `json:"model_type"`
	}
	if err := json.Unmarshal(raw, &kind); err != nil {
		return nil, err
	}
	if kind.Speculators != "" {
		return parseSpeculators(raw, kind.Speculators)
	}
	if kind.ModelType == liquidModelType {
		return parseLiquid(raw)
	}
	var c Config
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, err
	}
	var extra struct {
		LayerTypes []string        `json:"layer_types"`
		DFlash     *DFlashConfig   `json:"dflash_config"`
		RopeTheta  float64         `json:"rope_theta"`
		Rope       json.RawMessage `json:"rope_parameters"`
		Scaling    *struct {
			Type    string  `json:"rope_type"`
			Theta   float64 `json:"rope_theta"`
			Partial float64 `json:"partial_rotary_factor"`
			FoPE    bool    `json:"use_fope"`
			Dim     *int    `json:"rope_dim"`
		} `json:"rope_scaling"`
	}
	if err := json.Unmarshal(raw, &extra); err != nil {
		return nil, err
	}
	c.LayerTypes, c.RopeTheta = extra.LayerTypes, extra.RopeTheta
	if extra.DFlash == nil {
		return nil, fmt.Errorf("dflash2: no dflash_config")
	}
	c.DFlash = *extra.DFlash
	if c.HeadDim == 0 && c.NumHeads > 0 {
		c.HeadDim = c.HiddenSize / c.NumHeads
	}
	if c.NumKVHeads == 0 {
		c.NumKVHeads = c.NumHeads
	}
	if c.PartialRotary == 0 {
		c.PartialRotary = 1
	}
	if c.NormEps == 0 {
		c.NormEps = 1e-6
	}
	if c.DFlash.OutputMult == 0 {
		c.DFlash.OutputMult = 1
	}
	if s := extra.Scaling; s != nil {
		if s.Theta != 0 {
			c.RopeTheta = s.Theta
		}
		switch {
		case s.Type != "" && s.Type != "default":
			return nil, fmt.Errorf("dflash2: rope_type %q is not supported (default only)", s.Type)
		case s.FoPE:
			return nil, fmt.Errorf("dflash2: use_fope is not supported")
		case s.Dim != nil && *s.Dim != c.HeadDim:
			return nil, fmt.Errorf("dflash2: rope_dim %d is not supported (the whole head, %d)", *s.Dim, c.HeadDim)
		case s.Partial != 0 && s.Partial != 1:
			return nil, fmt.Errorf("dflash2: partial_rotary_factor %g is not supported (1 only)", s.Partial)
		}
	}
	return c.check()
}

// parseSpeculators parses a checkpoint of vLLM's speculators: the decoder's settings in
// transformer_layer_config, the drafter's at the top.
func parseSpeculators(raw []byte, kind string) (*Config, error) {
	var s struct {
		Architectures    []string        `json:"architectures"`
		AuxLayers        []int           `json:"aux_hidden_state_layer_ids"`
		BlockSize        int             `json:"block_size"`
		ConvGroup        int             `json:"conv_group_size"`
		ConvKernel       int             `json:"conv_kernel_size"`
		DraftVocab       int             `json:"draft_vocab_size"`
		MaskToken        *int            `json:"mask_token_id"`
		FromAnchor       bool            `json:"sample_from_anchor"`
		SelectorRank     int             `json:"selector_rank"`
		SelectorTopK     int             `json:"selector_top_k"`
		NonCausal        *bool           `json:"sliding_window_non_causal"`
		TargetHidden     *int            `json:"target_hidden_size"`
		TransformerLayer json.RawMessage `json:"transformer_layer_config"`
	}
	if err := json.Unmarshal(raw, &s); err != nil {
		return nil, err
	}
	switch {
	case kind != "dflash2":
		return nil, fmt.Errorf("dflash2: speculators_model_type %q is not dflash2", kind)
	case s.FromAnchor:
		return nil, fmt.Errorf("dflash2: sample_from_anchor is not supported (the anchor is the verified token)")
	case s.NonCausal == nil || !*s.NonCausal:
		return nil, fmt.Errorf("dflash2: sliding layers causal within the block (sliding_window_non_causal false) are not supported")
	case s.MaskToken == nil:
		return nil, fmt.Errorf("dflash2: no mask_token_id")
	case len(s.TransformerLayer) == 0:
		return nil, fmt.Errorf("dflash2: no transformer_layer_config")
	}
	var t struct {
		Hidden     int      `json:"hidden_size"`
		Layers     int      `json:"num_hidden_layers"`
		Heads      int      `json:"num_attention_heads"`
		KVHeads    int      `json:"num_key_value_heads"`
		HeadDim    int      `json:"head_dim"`
		Inter      int      `json:"intermediate_size"`
		Vocab      int      `json:"vocab_size"`
		Eps        float64  `json:"rms_norm_eps"`
		Act        string   `json:"hidden_act"`
		Bias       bool     `json:"attention_bias"`
		LayerTypes []string `json:"layer_types"`
		Window     int      `json:"sliding_window"`
		Rope       struct {
			Theta   float64 `json:"rope_theta"`
			Type    string  `json:"rope_type"`
			Partial float64 `json:"partial_rotary_factor"`
		} `json:"rope_parameters"`
		Theta float64 `json:"rope_theta"`
	}
	if err := json.Unmarshal(s.TransformerLayer, &t); err != nil {
		return nil, err
	}
	if t.Rope.Type != "" && t.Rope.Type != "default" {
		return nil, fmt.Errorf("dflash2: rope_type %q is not supported (default only)", t.Rope.Type)
	}
	if s.TargetHidden != nil && *s.TargetHidden != t.Hidden {
		return nil, fmt.Errorf("dflash2: target_hidden_size %d is not the drafter's %d", *s.TargetHidden, t.Hidden)
	}
	causal := true
	c := Config{HiddenSize: t.Hidden, NumLayers: t.Layers, NumHeads: t.Heads, NumKVHeads: t.KVHeads, HeadDim: t.HeadDim,
		IntermediateSize: t.Inter, VocabSize: t.Vocab, DraftVocabSize: s.DraftVocab, NormEps: t.Eps, HiddenAct: t.Act,
		AttentionBias: t.Bias, IsCausal: &causal, LayerTypes: t.LayerTypes, SlidingWindow: t.Window, PartialRotary: t.Rope.Partial,
		RopeTheta: cmpOr(t.Rope.Theta, t.Theta), Architectures: s.Architectures, Speculators: true,
		DFlash: DFlashConfig{BlockSize: s.BlockSize, TargetLayers: s.AuxLayers, MaskToken: *s.MaskToken, ConvKernel: s.ConvKernel,
			ConvGroup: s.ConvGroup, SelectorRank: s.SelectorRank, SelectorTopK: s.SelectorTopK, OutputMult: 1}}
	if c.HeadDim == 0 && c.NumHeads > 0 {
		c.HeadDim = c.HiddenSize / c.NumHeads
	}
	if c.PartialRotary == 0 {
		c.PartialRotary = 1
	}
	if c.NormEps == 0 {
		c.NormEps = 1e-6
	}
	if c.DraftVocabSize != c.VocabSize {
		// speculators' DFlash2 takes the whole vocabulary (its core.py refuses a part of it)
		return nil, fmt.Errorf("dflash2: draft_vocab_size %d is not the vocabulary's %d", c.DraftVocabSize, c.VocabSize)
	}
	for _, k := range s.AuxLayers {
		if k < 1 {
			return nil, fmt.Errorf("dflash2: aux_hidden_state_layer_ids %v: 0 (the scaled embeddings) is not supported", s.AuxLayers)
		}
	}
	return c.check()
}

// liquidModelType is the model_type of Liquid AI's native DFlash2 checkpoints.
const liquidModelType = "lfm3_dflash2_draft"

// IsLiquid reports whether modelType, a config.json's model_type (JSON), is Liquid AI's native
// DFlash2 checkpoints'.
func IsLiquid(modelType json.RawMessage) bool {
	var t string
	return json.Unmarshal(modelType, &t) == nil && t == liquidModelType
}

// liquidRing is the context positions a Liquid AI drafter's full attention layers see, the last of
// them (the ring of the chat's drafter, as long as the sliding window of the others').
const liquidRing = 2048

// LiquidMaskToken is the token of a block's rows after the anchor in Liquid AI's drafters: LFM3's
// <|pad|>, which their config.json does not say (lfm3-metal's lfm.py: "this engine masks the block
// with <|pad|> (124893)", the GGUF's tokenizer.ggml.mask_token_id).
const LiquidMaskToken = 124893

// parseLiquid parses a native checkpoint of Liquid AI's LFM3-DFlash2 (LiquidAI/LFM3-1.7B-DFlash2):
// a flat config.json, every layer full attention, SiLU, no attention bias, the embeddings and the
// output layer the target's. RoPE is on pairs of adjacent dims (rope_is_neox_style false), which
// LiquidWeights turns into the neox halves this program rotates.
func parseLiquid(raw []byte) (*Config, error) {
	var s struct {
		Architectures []string `json:"architectures"`
		Hidden        int      `json:"hidden_size"`
		Heads         int      `json:"num_attention_heads"`
		KVHeads       int      `json:"num_key_value_heads"`
		HeadDim       int      `json:"head_dim"`
		Inter         int      `json:"intermediate_size"`
		Layers        int      `json:"num_hidden_layers"`
		Block         int      `json:"block_size"`
		Targets       []int    `json:"target_layer_ids"`
		Theta         float64  `json:"rope_theta"`
		Eps           float64  `json:"norm_eps"`
		ConvKernel    int      `json:"conv_kernel_size"`
		ConvGroup     int      `json:"conv_group_size"`
		SelectorRank  int      `json:"selector_rank"`
		SelectorTopK  int      `json:"selector_top_k"`
		Vocab         int      `json:"vocab_size"`
		NeoX          *bool    `json:"rope_is_neox_style"`
		Anchors       *int     `json:"verified_anchor_tokens"`
		Predicted     *int     `json:"prediction_tokens"`
	}
	if err := json.Unmarshal(raw, &s); err != nil {
		return nil, err
	}
	switch {
	case !slices.Contains(s.Architectures, "DFlash2DraftLfm3"):
		return nil, fmt.Errorf("dflash2: architectures %v is not DFlash2DraftLfm3", s.Architectures)
	case s.NeoX == nil || *s.NeoX:
		return nil, fmt.Errorf("dflash2: a Liquid AI drafter with neox RoPE is not supported (lfm3-metal's are pairs)")
	case s.Anchors != nil && *s.Anchors != 1:
		return nil, fmt.Errorf("dflash2: verified_anchor_tokens %d is not supported (1)", *s.Anchors)
	case s.Predicted != nil && *s.Predicted != s.Block-1:
		return nil, fmt.Errorf("dflash2: prediction_tokens %d is not block_size-1 (%d)", *s.Predicted, s.Block-1)
	}
	causal, neox := true, true
	// every layer is full attention: SlidingWindow is no layer's window but the ring the context
	// is cut to (Window, the chat's ring: the last liquidRing positions; lfm3-metal keeps all)
	types := make([]string, s.Layers)
	for i := range types {
		types[i] = "full_attention"
	}
	c := Config{HiddenSize: s.Hidden, NumLayers: s.Layers, NumHeads: s.Heads, NumKVHeads: s.KVHeads, HeadDim: s.HeadDim,
		IntermediateSize: s.Inter, VocabSize: s.Vocab, NormEps: s.Eps, HiddenAct: "silu", IsCausal: &causal,
		LayerTypes: types, SlidingWindow: liquidRing, PartialRotary: 1, NeoX: &neox, RopeTheta: s.Theta,
		Architectures: s.Architectures, Liquid: true,
		DFlash: DFlashConfig{BlockSize: s.Block, TargetLayers: s.Targets, MaskToken: LiquidMaskToken, ConvKernel: s.ConvKernel,
			ConvGroup: s.ConvGroup, SelectorRank: s.SelectorRank, SelectorTopK: s.SelectorTopK, OutputMult: 1}}
	if c.NumKVHeads == 0 {
		c.NumKVHeads = c.NumHeads
	}
	if c.HeadDim == 0 && c.NumHeads > 0 {
		c.HeadDim = c.HiddenSize / c.NumHeads
	}
	if c.NormEps == 0 {
		c.NormEps = 1e-5
	}
	if c.HeadDim%2 != 0 {
		return nil, fmt.Errorf("dflash2: head_dim %d is odd", c.HeadDim)
	}
	return c.check()
}

func cmpOr(a, b float64) float64 {
	if a != 0 {
		return a
	}
	return b
}

// check refuses what the program does not implement.
func (c Config) check() (*Config, error) {
	d := &c.DFlash
	switch {
	case !slices.Contains(c.Architectures, "DFlash2DraftModel") && !slices.Contains(c.Architectures, "DFlash2BeamDraftModel") && !(c.Liquid && slices.Contains(c.Architectures, "DFlash2DraftLfm3")):
		return nil, fmt.Errorf("dflash2: architectures %v is not DFlash2DraftModel", c.Architectures)
	case c.HiddenSize <= 0 || c.NumLayers <= 0 || c.NumHeads <= 0 || c.IntermediateSize <= 0 || c.VocabSize <= 0:
		return nil, fmt.Errorf("dflash2: hidden_size, num_hidden_layers, num_attention_heads, intermediate_size and vocab_size are needed")
	case c.NumHeads%c.NumKVHeads != 0:
		return nil, fmt.Errorf("dflash2: %d heads over %d kv heads", c.NumHeads, c.NumKVHeads)
	case c.HiddenAct != "silu":
		return nil, fmt.Errorf("dflash2: hidden_act %q is not supported (silu)", c.HiddenAct)
	case c.AttentionBias:
		return nil, fmt.Errorf("dflash2: attention_bias is not supported")
	case c.GemmaNorm:
		return nil, fmt.Errorf("dflash2: use_gemma_norm is not supported")
	case c.EmbedTokens:
		return nil, fmt.Errorf("dflash2: an embedding table of its own (has_embed_tokens) is not supported")
	case c.DraftVocabSize != 0 && c.DraftVocabSize != c.VocabSize:
		return nil, fmt.Errorf("dflash2: draft_vocab_size %d is not the vocabulary's %d", c.DraftVocabSize, c.VocabSize)
	case c.PartialRotary != 1:
		return nil, fmt.Errorf("dflash2: partial_rotary_factor %g is not supported (1 only)", c.PartialRotary)
	case c.NeoX != nil && !*c.NeoX:
		return nil, fmt.Errorf("dflash2: rotary embedding not neox style is not supported")
	case c.RopeTheta <= 0:
		return nil, fmt.Errorf("dflash2: no rope_theta")
	case !c.blockSeesAll() && (c.IsCausal == nil || !*c.IsCausal):
		return nil, fmt.Errorf("dflash2: attention not causal is not supported (is_causal)")
	case d.BlockSize < 2:
		return nil, fmt.Errorf("dflash2: block_size %d", d.BlockSize)
	case len(d.TargetLayers) == 0:
		return nil, fmt.Errorf("dflash2: no target_layer_ids")
	case d.NumTargetLayers != nil:
		return nil, fmt.Errorf("dflash2: num_target_layers is not supported (target_layer_ids)")
	case d.AttentionMode != "" && d.AttentionMode != "gqa":
		return nil, fmt.Errorf("dflash2: attention_mode %q is not supported (gqa)", d.AttentionMode)
	case d.ConvKernel < 1 || d.ConvGroup < 1 || c.HiddenSize%d.ConvGroup != 0 || d.ConvKernel > d.BlockSize:
		return nil, fmt.Errorf("dflash2: conv_kernel_size %d and conv_group_size %d", d.ConvKernel, d.ConvGroup)
	case d.SelectorRank <= 0 || d.SelectorTopK <= 0:
		return nil, fmt.Errorf("dflash2: no candidate selector (selector_rank, selector_top_k)")
	case d.Softcap != nil:
		return nil, fmt.Errorf("dflash2: final_logit_softcapping is not supported")
	case d.ProjectorType != nil:
		return nil, fmt.Errorf("dflash2: projector_type %q is not supported", *d.ProjectorType)
	case d.SinkBias:
		return nil, fmt.Errorf("dflash2: attention_sink_bias is not supported")
	case d.ValueScale != nil:
		return nil, fmt.Errorf("dflash2: attention_value_scale is not supported")
	case d.FeatureSource != "" && d.FeatureSource != "post_next_hc_mix" && d.FeatureSource != "attn_mix" && d.FeatureSource != "attn_in_next":
		return nil, fmt.Errorf("dflash2: feature_source %q is not supported (post_next_hc_mix)", d.FeatureSource)
	}
	if len(c.LayerTypes) != 0 && len(c.LayerTypes) != c.NumLayers {
		return nil, fmt.Errorf("dflash2: %d layer_types for %d layers", len(c.LayerTypes), c.NumLayers)
	}
	for _, t := range c.LayerTypes {
		if t != "sliding_attention" && !(c.blockSeesAll() && t == "full_attention") {
			// sglang's rule: causal sliding layers (with full layers bidirectional, which this
			// does not implement)
			return nil, fmt.Errorf("dflash2: layer type %q is not supported (sliding_attention)", t)
		}
	}
	if len(c.LayerTypes) > 0 && c.SlidingWindow <= 0 {
		return nil, fmt.Errorf("dflash2: sliding layers without sliding_window")
	}
	c.Embed, c.Head = "embed_tokens.weight", "lm_head.weight"
	return &c, nil
}

// Features is the width of the target's features at a position: its layers' side by side.
func (c *Config) Features() int { return len(c.DFlash.TargetLayers) * c.HiddenSize }

// Block is the tokens of a block: the anchor and block_size-1 drafts.
func (c *Config) Block() int { return c.DFlash.BlockSize }

// Window is the most positions a query sees, itself included (0: all).
func (c *Config) Window() int {
	if len(c.LayerTypes) == 0 {
		return 0
	}
	return c.SlidingWindow
}

func (c *Config) layer(i int) string { return fmt.Sprintf("layers.%d.", i) }
