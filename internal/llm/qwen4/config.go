// Package qwen4 converts the text model of Qwen's Qwen4-MoE (Hugging Face `qwen4_moe`:
// Qwen4-35B-A3B) for bonsaiai.
//
// Its layers are Qwen3.5-MoE's (qwen35: three Gated DeltaNet layers to one full attention layer,
// 256 experts of which 8 a token and a shared one) with three things added:
//
//   - the residual stream is hc_count streams of hidden_size (gated residual, "hyper
//     connections"): before each token mixer and each MLP the streams are normed, mixed down to one
//     through a low rank gate, and the block's output is added back to every stream with a weight
//     of its own; a last mixer makes one stream before the final norm.
//   - an n-gram embedding (PLE) at the layers of ple_layer_ids: each token's bigram and trigram
//     of the tokens before it hashed into 16 rows of a table of 160M rows of 128 (20B values, 41
//     GB in bf16), which a gate and a short dilated convolution add to the streams. The host
//     hashes the tokens and reads the rows (NGram, NGramTable), from the table in 4 bit MXFP4
//     mapped from the disk (10.9 GB): a token reads 16 rows of 68 bytes.
//   - the full attention layers attend to the tokens an indexer chooses ("Qwen Sparse
//     Attention"): groups of indexer_compress_ratio tokens scored by a small attention of their
//     own, the best indexer_budget tokens' groups and the unfinished last group. Up to
//     indexer_budget + indexer_compress_ratio - 1 tokens every group is chosen, and the attention
//     is the dense causal one.
//
// The Gated DeltaNet's output gate is output_gate_type's (sigmoid in Qwen4-35B-A3B, silu in
// Qwen3.5).
package qwen4

import (
	"cmp"
	"encoding/json"
	"fmt"
	"slices"
)

// Config is the subset of the text model's config.json the conversion needs.
type Config struct {
	HiddenSize     int      `json:"hidden_size"`
	NumLayers      int      `json:"num_hidden_layers"`
	NumHeads       int      `json:"num_attention_heads"`
	NumKVHeads     int      `json:"num_key_value_heads"`
	HeadDim        int      `json:"head_dim"`
	VocabSize      int      `json:"vocab_size"`
	NormEps        float64  `json:"rms_norm_eps"`
	LayerTypes     []string `json:"layer_types"`
	TieWordEmbed   bool     `json:"tie_word_embeddings"`
	MaxPositions   int      `json:"max_position_embeddings"`
	HiddenAct      string   `json:"hidden_act"`
	AttentionBias  bool     `json:"attention_bias"`
	OutputGateType string   `json:"output_gate_type"`
	EOSTokenID     eosID    `json:"eos_token_id"`

	LinearKeyHeads   int `json:"linear_num_key_heads"`
	LinearValueHeads int `json:"linear_num_value_heads"`
	LinearKeyDim     int `json:"linear_key_head_dim"`
	LinearValueDim   int `json:"linear_value_head_dim"`
	ConvKernel       int `json:"linear_conv_kernel_dim"`

	RopeParameters struct {
		Theta         float64  `json:"rope_theta"`
		PartialFactor *float64 `json:"partial_rotary_factor"`
		Type          string   `json:"rope_type"`
		MropeSection  []int    `json:"mrope_section"`
	} `json:"rope_parameters"`

	NumExperts         int   `json:"num_experts"`
	TopK               int   `json:"num_experts_per_tok"`
	MoEIntermediate    int   `json:"moe_intermediate_size"`
	SharedIntermediate int   `json:"shared_expert_intermediate_size"`
	NormTopK           *bool `json:"norm_topk_prob"`

	// The gated residual: streams, and the rank of their mixing gate.
	HCCount   int `json:"hc_count"`
	HCLowRank int `json:"hc_lowrank"`

	// The n-gram embedding (NGram).
	PLELayerIDs       []int  `json:"ple_layer_ids"` // 1-based: layer i+1 adds it before its token mixer
	PLEEmbedDim       int    `json:"ple_embed_dim"`
	PLEConvKernel     int    `json:"ple_conv_kernel_size"`
	NGramSize         int    `json:"ngram_size"`
	HeadsPerNGram     int    `json:"heads_per_ngram"`
	NGramVocabBase    int64  `json:"ngram_vocab_size_base"`
	NGramVocabDivisor int64  `json:"make_ngram_vocab_size_divisible_by"`
	Seed              *int64 `json:"seed"`

	// The sparse attention's indexer.
	IndexerHeads    int `json:"indexer_n_heads"`
	IndexerKVHeads  int `json:"indexer_kv_heads"`
	IndexerHeadDim  int `json:"indexer_head_dim"`
	IndexerBudget   int `json:"indexer_budget"`
	IndexerCompress int `json:"indexer_compress_ratio"`

	// The multi-token prediction layer (MTP, mtp.go): how many layers the checkpoint has under
	// mtp., whether it has an embedding table of its own, and its settings.
	MTPLayers        int  `json:"mtp_num_hidden_layers"`
	MTPOwnEmbeddings bool `json:"mtp_use_dedicated_embeddings"`
	MTPConfig        struct {
		Layers     int      `json:"num_hidden_layers"`
		LayerTypes []string `json:"layer_types"`
		RopeTheta  float64  `json:"rope_theta"`
		HiddenFrom *int     `json:"mtp_use_hidden_state_from_layer"`
	} `json:"mtp"`

	// Prefix begins the names of the text model's tensors: "model.language_model." in an image
	// and text checkpoint, "model." in a text only one.
	Prefix string `json:"-"`

	// mtp: the config of the multi-token prediction layer as a model of one layer (MTP): its
	// layer's and mixer's tensors are under mtp., its attention dense whatever the length
	mtp bool
}

// eosID is eos_token_id, a number or a list of them (the first is the n-gram's).
type eosID int

func (e *eosID) UnmarshalJSON(b []byte) error {
	var one int
	if err := json.Unmarshal(b, &one); err == nil {
		*e = eosID(one)
		return nil
	}
	var list []int
	if err := json.Unmarshal(b, &list); err != nil || len(list) == 0 {
		return fmt.Errorf("eos_token_id %s is neither a token nor a list of them", b)
	}
	*e = eosID(list[0])
	return nil
}

// ParseConfig parses config.json (qwen4_moe, its text model under text_config, or a text only
// qwen4_moe_text) and rejects settings the conversion does not handle.
func ParseConfig(raw []byte) (*Config, error) {
	var top struct {
		ModelType  string          `json:"model_type"`
		TextConfig json.RawMessage `json:"text_config"`
		Tie        *bool           `json:"tie_word_embeddings"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, fmt.Errorf("qwen4: %w", err)
	}
	var c Config
	text := raw
	switch top.ModelType {
	case "qwen4_moe":
		if len(top.TextConfig) == 0 {
			return nil, fmt.Errorf("qwen4: qwen4_moe config has no text_config")
		}
		var t struct {
			ModelType string `json:"model_type"`
		}
		if err := json.Unmarshal(top.TextConfig, &t); err != nil {
			return nil, fmt.Errorf("qwen4: text_config: %w", err)
		}
		if t.ModelType != "" && t.ModelType != "qwen4_moe_text" {
			return nil, fmt.Errorf("qwen4: text_config model_type %q is not qwen4_moe_text", t.ModelType)
		}
		text, c.Prefix = top.TextConfig, "model.language_model."
	case "qwen4_moe_text":
		c.Prefix = "model."
	default:
		return nil, fmt.Errorf("qwen4: model_type %q is not supported", top.ModelType)
	}
	if err := json.Unmarshal(text, &c); err != nil {
		return nil, fmt.Errorf("qwen4: %w", err)
	}
	if top.Tie != nil && c.Prefix == "model.language_model." {
		c.TieWordEmbed = *top.Tie
	}
	if err := c.check(); err != nil {
		return nil, err
	}
	return &c, nil
}

// check fills the defaults (configuration_qwen4_moe.py's) and rejects what is not implemented.
func (c *Config) check() error {
	if c.HeadDim == 0 && c.NumHeads > 0 {
		c.HeadDim = c.HiddenSize / c.NumHeads
	}
	c.NormEps = cmp.Or(c.NormEps, 1e-6)
	c.HiddenAct = cmp.Or(c.HiddenAct, "silu")
	c.OutputGateType = cmp.Or(c.OutputGateType, c.HiddenAct)
	c.HCCount = cmp.Or(c.HCCount, 4)
	c.HCLowRank = cmp.Or(c.HCLowRank, 320)
	c.PLEEmbedDim = cmp.Or(c.PLEEmbedDim, c.HiddenSize)
	c.PLEConvKernel = cmp.Or(c.PLEConvKernel, 4)
	c.NGramSize = cmp.Or(c.NGramSize, 3)
	c.HeadsPerNGram = cmp.Or(c.HeadsPerNGram, 8)
	c.NGramVocabBase = cmp.Or(c.NGramVocabBase, 20_000_000)
	c.NGramVocabDivisor = cmp.Or(c.NGramVocabDivisor, 128)
	if c.Seed == nil {
		s := int64(1234)
		c.Seed = &s
	}
	c.PLELayerIDs = slices.Compact(slices.Sorted(slices.Values(c.PLELayerIDs)))

	if c.HiddenAct != "silu" {
		return fmt.Errorf("qwen4: hidden_act %q is not supported", c.HiddenAct)
	}
	if c.OutputGateType != "sigmoid" && c.OutputGateType != "silu" {
		return fmt.Errorf("qwen4: output_gate_type %q is not supported", c.OutputGateType)
	}
	if c.AttentionBias {
		return fmt.Errorf("qwen4: attention_bias is not supported")
	}
	if c.NumLayers <= 0 || len(c.LayerTypes) != c.NumLayers {
		return fmt.Errorf("qwen4: %d layer_types for %d layers", len(c.LayerTypes), c.NumLayers)
	}
	for _, t := range c.LayerTypes {
		// the checkpoint names the indexed attention layers full_attention
		if t != "linear_attention" && t != "full_attention" && t != "indexed_attention" {
			return fmt.Errorf("qwen4: unknown layer type %q", t)
		}
	}
	if c.NumKVHeads <= 0 || c.NumHeads%c.NumKVHeads != 0 {
		return fmt.Errorf("qwen4: %d attention heads over %d kv heads", c.NumHeads, c.NumKVHeads)
	}
	if c.LinearKeyHeads <= 0 || c.LinearValueHeads%c.LinearKeyHeads != 0 {
		return fmt.Errorf("qwen4: %d linear value heads over %d key heads", c.LinearValueHeads, c.LinearKeyHeads)
	}
	if c.ConvKernel < 1 || c.LinearKeyDim <= 0 || c.LinearValueDim <= 0 {
		return fmt.Errorf("qwen4: linear attention sizes key %d, value %d, kernel %d", c.LinearKeyDim, c.LinearValueDim, c.ConvKernel)
	}
	r := c.RopeParameters
	if r.Type != "" && r.Type != "default" {
		return fmt.Errorf("qwen4: rope type %q is not supported", r.Type)
	}
	if r.Theta <= 0 {
		return fmt.Errorf("qwen4: rope_theta %g", r.Theta)
	}
	rot := c.RotaryDim()
	if rot <= 0 || rot%2 != 0 || rot > c.HeadDim {
		return fmt.Errorf("qwen4: rotary dimension %d of a head of %d", rot, c.HeadDim)
	}
	// text tokens have the same position on the multimodal RoPE's three axes: the one
	// dimensional RoPE, interleaved or not; its sections only need to cover the rotary pairs
	if s := r.MropeSection; len(s) > 0 {
		sum := 0
		for _, v := range s {
			sum += v
		}
		if sum != rot/2 {
			return fmt.Errorf("qwen4: mrope_section %v does not cover the %d rotary pairs", s, rot/2)
		}
	}
	switch {
	case c.NumExperts <= 0 || c.TopK <= 0 || c.TopK > c.NumExperts:
		return fmt.Errorf("qwen4: %d of %d experts a token", c.TopK, c.NumExperts)
	case c.NormTopK != nil && !*c.NormTopK:
		return fmt.Errorf("qwen4: the chosen experts' weights not renormalized (norm_topk_prob false) are not supported")
	case c.MoEIntermediate <= 0 || c.MoEIntermediate%32 != 0 || c.HiddenSize%32 != 0:
		return fmt.Errorf("qwen4: experts of %d x %d: MXFP4 takes sizes of whole blocks of 32", c.HiddenSize, c.MoEIntermediate)
	case c.SharedIntermediate <= 0:
		return fmt.Errorf("qwen4: no shared expert (shared_expert_intermediate_size %d)", c.SharedIntermediate)
	case c.HCCount < 2 || c.HCLowRank <= 0:
		return fmt.Errorf("qwen4: %d residual streams of a gate of rank %d", c.HCCount, c.HCLowRank)
	}
	if err := c.checkNGram(); err != nil {
		return err
	}
	return c.checkIndexer()
}

// checkNGram checks the n-gram embedding: at most one layer has it (the host reads one table),
// heads of whole MXFP4 blocks.
func (c *Config) checkNGram() error {
	if len(c.PLELayerIDs) == 0 {
		return nil
	}
	if len(c.PLELayerIDs) > 1 {
		return fmt.Errorf("qwen4: n-gram embeddings at %d layers (ple_layer_ids %v): one is supported", len(c.PLELayerIDs), c.PLELayerIDs)
	}
	if l := c.PLELayerIDs[0]; l < 1 || l > c.NumLayers {
		return fmt.Errorf("qwen4: ple_layer_ids %v outside the %d layers", c.PLELayerIDs, c.NumLayers)
	}
	heads := c.NGramHeads()
	switch {
	case c.NGramSize < 2:
		return fmt.Errorf("qwen4: ngram_size %d", c.NGramSize)
	case heads <= 0 || c.PLEEmbedDim%heads != 0:
		return fmt.Errorf("qwen4: ple_embed_dim %d over %d n-gram heads", c.PLEEmbedDim, heads)
	case c.NGramHeadDim()%32 != 0:
		return fmt.Errorf("qwen4: n-gram rows of %d: MXFP4 takes whole blocks of 32", c.NGramHeadDim())
	case c.NGramVocabBase < 2 || c.NGramVocabDivisor <= 0:
		return fmt.Errorf("qwen4: ngram_vocab_size_base %d, make_ngram_vocab_size_divisible_by %d", c.NGramVocabBase, c.NGramVocabDivisor)
	case c.VocabSize <= 0 || c.EOSTokenID < 0 || int(c.EOSTokenID) >= c.VocabSize:
		return fmt.Errorf("qwen4: eos_token_id %d of a vocabulary of %d", c.EOSTokenID, c.VocabSize)
	case c.PLEConvKernel < 1:
		return fmt.Errorf("qwen4: ple_conv_kernel_size %d", c.PLEConvKernel)
	}
	return nil
}

// checkIndexer checks the sparse attention's settings as configuration_qwen4_moe.py does.
func (c *Config) checkIndexer() error {
	switch {
	case c.IndexerHeads <= 0 || c.IndexerHeadDim <= 0 || c.IndexerBudget <= 0 || c.IndexerCompress <= 0:
		return fmt.Errorf("qwen4: indexer of %d heads of %d, budget %d, groups of %d", c.IndexerHeads, c.IndexerHeadDim, c.IndexerBudget, c.IndexerCompress)
	case c.IndexerKVHeads != 1:
		return fmt.Errorf("qwen4: indexer_kv_heads %d (1 is supported)", c.IndexerKVHeads)
	case c.IndexerBudget%c.IndexerCompress != 0:
		return fmt.Errorf("qwen4: indexer_budget %d is not a multiple of indexer_compress_ratio %d", c.IndexerBudget, c.IndexerCompress)
	case c.RotaryDim() > c.IndexerHeadDim:
		return fmt.Errorf("qwen4: rotary dimension %d over the indexer's heads of %d", c.RotaryDim(), c.IndexerHeadDim)
	}
	return nil
}

// RotaryDim is the leading dimensions of each head that RoPE rotates (partial_rotary_factor).
func (c *Config) RotaryDim() int {
	f := 1.0
	if p := c.RopeParameters.PartialFactor; p != nil {
		f = *p
	}
	return int(float64(c.HeadDim) * f)
}

// IsLinear reports whether layer i is a Gated DeltaNet layer.
func (c *Config) IsLinear(i int) bool { return c.LayerTypes[i] == "linear_attention" }

// DenseContext is the longest context whose attention is the dense causal one: with at most
// indexer_budget tokens in whole groups before it, a token's indexer chooses every group, and the
// unfinished group is added outside the budget (select_compression_indices).
func (c *Config) DenseContext() int { return c.IndexerBudget + c.IndexerCompress - 1 }

// NGramLayer is the 0-based layer the n-gram embedding is added at, -1 for none.
func (c *Config) NGramLayer() int {
	if len(c.PLELayerIDs) == 0 {
		return -1
	}
	return c.PLELayerIDs[0] - 1
}

// NGramHeads is the n-gram embedding's heads: heads_per_ngram for each n from 2 to ngram_size.
func (c *Config) NGramHeads() int { return (c.NGramSize - 1) * c.HeadsPerNGram }

// NGramHeadDim is a head's row of the table.
func (c *Config) NGramHeadDim() int { return c.PLEEmbedDim / c.NGramHeads() }

// IsConfig reports whether config.json (raw) is of a Qwen4-MoE model.
func IsConfig(raw []byte) bool {
	var top struct {
		ModelType string `json:"model_type"`
	}
	return json.Unmarshal(raw, &top) == nil && (top.ModelType == "qwen4_moe" || top.ModelType == "qwen4_moe_text")
}
