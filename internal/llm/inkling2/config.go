// Package inkling2 converts Thinking Machines' Inkling 2 looped mixture of experts language model
// (Hugging Face `inkling2_loop`, Inkling2LoopForConditionalGeneration in transformers'
// modeling_inkling2_loop.py: thinkingmachines/Inkling-2-Mini) into programs for the Neural
// Engine, the experts run by the host. Only the text model is converted; the vision tower
// (model.visual.) and the multi-token prediction layers (mtp.safetensors) are not read.
//
// A decoder layer of Inkling 2 is unlike a Llama layer in most of its parts:
//
//   - the residual is mixed by "attention residuals" (Inkling2LoopBlockAttentionResidual): the
//     layers are in blocks of n_layers_per_attn_res_block (6); the hidden state entering each
//     block is kept, and the input of the attention and of the MLP is a softmax over the kept
//     states and the current one, each normalized (an RMS norm without a weight), weighted by
//     a learned query per layer. A layer that starts a block does not add its input to its
//     output: that input is kept as a block instead
//   - the attention's keys and values pass through short causal convolutions (4 taps): plain
//     depthwise ones in the sliding window layers, ones whose taps also depend on the token in
//     the full attention layers (Inkling2LoopDynamicShortConvolution); the attention's and the
//     MLP's outputs too (post_attention_convolution, post_mlp_convolution)
//   - the queries and keys are clipped to an L2 norm (22.6), the queries and the relative
//     position states after a learned scale; the values are RMS normed without a weight; each
//     token has a learned attention sink per head (sink_proj); a relative position bias is
//     computed from each query (Inkling2LoopRelativePositionBias) for distances below
//     rel_extent; there is no RoPE. The full attention layers scale their queries and relative
//     states by 1 + 0.1 log(max((pos+1)/8192, 1)) (Inkling2LoopLogScale): 1 within 8192 tokens
//   - the attention's output is gated by the sigmoid of a projection of its input
//   - the MLP is a mixture of experts (128, 8 a token, no shared expert): sigmoid scores, a bias
//     added to choose them only, the chosen scores normalized and times route_scale (8); an
//     expert's gated unit is 4 tanh(g/4) sigmoid(g) · 25 tanh(u/25)
//   - the token embeddings are RMS normed (with a weight) before layer 0, and the logits soft
//     capped at 30
//
// Layers 6 to 17 (loop_config's core) run three times on each token, the same weights each
// time, each pass from the hidden state and the blocks that entered layer 6. Each layer of the
// second and third passes mixes into its query, key, value and MLP inputs "messages" from the
// pass before (Inkling2LoopMessageAttentionResidual over that pass's last block state and its
// output, then a rank 64 gate, Inkling2LoopMessageGate). Each pass keeps its own caches.
//
// As Ouro's (internal/llm/ouro), the passes count as layers of their own: Layers is 24 + 2 × 12
// = 48, layer v running the weights of WeightLayer(v).
package inkling2

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"slices"
)

// Config is the subset of the text config the conversion needs. Missing fields take the defaults
// of Inkling2LoopTextConfig (configuration_inkling2_loop.py).
type Config struct {
	HiddenSize       int     `json:"hidden_size"`
	NumLayers        int     `json:"num_hidden_layers"`
	VocabSize        int     `json:"vocab_size"`
	UnpaddedVocab    int     `json:"unpadded_vocab_size"`
	NumHeads         int     `json:"num_attention_heads"`
	NumKVHeads       int     `json:"num_key_value_heads"`
	HeadDim          int     `json:"head_dim"`
	SWANumHeads      int     `json:"swa_num_attention_heads"`
	SWANumKVHeads    int     `json:"swa_num_key_value_heads"`
	SWAHeadDim       int     `json:"swa_head_dim"`
	SlidingWindow    int     `json:"sliding_window_size"`
	DRel             int     `json:"d_rel"`
	RelExtent        int     `json:"rel_extent"`
	LogScaleFloor    float64 `json:"log_scaling_n_floor"`
	LogScaleAlpha    float64 `json:"log_scaling_alpha"`
	NormEps          float64 `json:"rms_norm_eps"`
	ConvKernel       int     `json:"sconv_kernel_size"`
	BlockLayers      int     `json:"n_layers_per_attn_res_block"`
	NumExperts       int     `json:"n_routed_experts"`
	TopK             int     `json:"num_experts_per_tok"`
	SharedExperts    int     `json:"n_shared_experts"`
	Intermediate     int     `json:"intermediate_size"`
	GateSoftcap      float64 `json:"mlp_gate_softcap"`
	UpSoftcap        float64 `json:"mlp_up_softcap"`
	RouteScale       float64 `json:"route_scale"`
	LogitSoftcap     float64 `json:"final_logit_softcapping"`
	QKClip           float64 `json:"qk_l2_clip_threshold"`
	RelClip          float64 `json:"rel_l2_clip_threshold"`
	MaxPositions     int     `json:"model_max_length"`
	LayerTypes       []string
	LoopStart        int
	LoopEnd          int
	Passes           int
	GateRank         int
	hasLocalLayerIDs bool
	derived          *derived // of a checkpoint DeriveHostExperts wrote

	// Settings the conversion rejects unless they are what Inkling 2 Mini has.
	ModelType       string          `json:"model_type"`
	ScoringFunc     string          `json:"scoring_func"`
	HiddenAct       string          `json:"hidden_act"`
	UseGateBias     *bool           `json:"use_gate_bias"`
	QBias           bool            `json:"q_bias"`
	OBias           bool            `json:"o_bias"`
	ValueNormNoGam  *bool           `json:"use_value_norm_no_gamma"`
	NormalizeValues *bool           `json:"attn_res_normalize_values"`
	RawLayerTypes   []string        `json:"layer_types"`
	LocalLayerIDs   []int           `json:"local_layer_ids"`
	LoopConfig      *loopConfig     `json:"loop_config"`
	RopeScaling     json.RawMessage `json:"rope_scaling"`
}

type loopConfig struct {
	CoreStart *int  `json:"core_start"`
	CoreEnd   *int  `json:"core_end"`
	NumPasses *int  `json:"num_passes"`
	GateRank  *int  `json:"gate_rank"`
	VarLoop   *bool `json:"is_varloop"`
}

// Layer types of layer_types.
const (
	sliding = "hybrid_sliding"
	full    = "hybrid"
)

const maxShapeDimension = 1<<31 - 1

// LoadConfig reads config.json.
func LoadConfig(path string) (*Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	c, err := ParseConfig(raw)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return c, nil
}

// ParseConfig parses config.json, the multimodal one (inkling2_loop, the text model's settings in
// text_config) or a text model's (inkling2_loop_text), and rejects settings the conversion does
// not handle.
func ParseConfig(raw []byte) (*Config, error) {
	var top struct {
		ModelType  string          `json:"model_type"`
		TextConfig json.RawMessage `json:"text_config"`
		Derived    *derived        `json:"bonsaiai_host_experts"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, fmt.Errorf("inkling2: %w", err)
	}
	text := raw
	switch top.ModelType {
	case "inkling2_loop":
		if len(top.TextConfig) == 0 {
			return nil, fmt.Errorf("inkling2: inkling2_loop config has no text_config")
		}
		text = top.TextConfig
	case "inkling2_loop_text":
	default:
		return nil, fmt.Errorf("inkling2: model_type %q is not inkling2_loop", top.ModelType)
	}
	c := Config{
		HiddenSize: 2304, NumLayers: 24, VocabSize: 201024, UnpaddedVocab: 200058,
		NumHeads: 24, NumKVHeads: 8, HeadDim: 128, SWANumHeads: 24, SWANumKVHeads: 8, SWAHeadDim: 128,
		SlidingWindow: 1024, DRel: 16, RelExtent: 1024, LogScaleFloor: 8192, LogScaleAlpha: 0.1,
		NormEps: 1e-6, ConvKernel: 4, BlockLayers: 6, NumExperts: 128, TopK: 8, Intermediate: 1152,
		GateSoftcap: 4, UpSoftcap: 25, RouteScale: 8, LogitSoftcap: 30, QKClip: 22.627416997969522,
		RelClip: 8, MaxPositions: 1048576, ScoringFunc: "sigmoid", HiddenAct: "silu",
		ModelType: "inkling2_loop_text", LoopStart: 6, LoopEnd: 18, Passes: 3, GateRank: 64,
	}
	if err := json.Unmarshal(text, &c); err != nil {
		return nil, fmt.Errorf("inkling2: text_config: %w", err)
	}
	if lc := c.LoopConfig; lc != nil {
		set := func(dst *int, v *int) {
			if v != nil {
				*dst = *v
			}
		}
		set(&c.LoopStart, lc.CoreStart)
		set(&c.LoopEnd, lc.CoreEnd)
		set(&c.Passes, lc.NumPasses)
		set(&c.GateRank, lc.GateRank)
	}
	c.LayerTypes = c.RawLayerTypes
	if c.LayerTypes == nil {
		// Inkling2LoopTextConfig's default: every sixth layer attends to the whole sequence
		c.LayerTypes = make([]string, c.NumLayers)
		for i := range c.LayerTypes {
			c.LayerTypes[i] = sliding
			if (i+1)%6 == 0 {
				c.LayerTypes[i] = full
			}
		}
	}
	c.hasLocalLayerIDs = c.LocalLayerIDs != nil
	c.derived = top.Derived
	if err := c.check(); err != nil {
		return nil, fmt.Errorf("inkling2: %w", err)
	}
	return &c, nil
}

func (c *Config) check() error {
	notTrue := func(b *bool) bool { return b != nil && !*b }
	switch {
	case c.ModelType != "inkling2_loop_text" && c.ModelType != "":
		return fmt.Errorf("text_config model_type %q is not inkling2_loop_text", c.ModelType)
	case c.HiddenSize <= 0 || c.HiddenSize > maxShapeDimension:
		return fmt.Errorf("hidden_size %d", c.HiddenSize)
	case c.NumLayers < 1:
		return fmt.Errorf("num_hidden_layers %d", c.NumLayers)
	case c.VocabSize < 1 || c.UnpaddedVocab < 1 || c.UnpaddedVocab > c.VocabSize:
		return fmt.Errorf("vocab_size %d and unpadded_vocab_size %d", c.VocabSize, c.UnpaddedVocab)
	case c.NumHeads != c.SWANumHeads || c.NumKVHeads != c.SWANumKVHeads || c.HeadDim != c.SWAHeadDim:
		return fmt.Errorf("the sliding window layers' heads (%d, %d kv, %d wide) differ from the full attention layers' (%d, %d, %d): not supported",
			c.SWANumHeads, c.SWANumKVHeads, c.SWAHeadDim, c.NumHeads, c.NumKVHeads, c.HeadDim)
	case c.NumHeads <= 0 || c.HeadDim <= 0 || int64(c.NumHeads)*int64(c.HeadDim) > maxShapeDimension:
		return fmt.Errorf("num_attention_heads %d and head_dim %d", c.NumHeads, c.HeadDim)
	case c.NumKVHeads <= 0 || c.NumHeads%c.NumKVHeads != 0:
		return fmt.Errorf("%d heads do not share %d key and value heads evenly", c.NumHeads, c.NumKVHeads)
	case c.SlidingWindow < 1 || c.RelExtent < 1 || c.DRel < 1:
		return fmt.Errorf("sliding_window_size %d, rel_extent %d, d_rel %d", c.SlidingWindow, c.RelExtent, c.DRel)
	case c.ConvKernel < 1:
		return fmt.Errorf("sconv_kernel_size %d", c.ConvKernel)
	case c.BlockLayers < 1:
		return fmt.Errorf("n_layers_per_attn_res_block %d", c.BlockLayers)
	case c.NumExperts < 1 || c.TopK < 1 || c.TopK > c.NumExperts || c.Intermediate < 1:
		return fmt.Errorf("%d of %d experts of %d", c.TopK, c.NumExperts, c.Intermediate)
	case c.SharedExperts != 0:
		return fmt.Errorf("n_shared_experts %d is not supported (Inkling 2 has none)", c.SharedExperts)
	case c.ScoringFunc != "sigmoid":
		return fmt.Errorf("scoring_func %q is not supported (only sigmoid)", c.ScoringFunc)
	case c.HiddenAct != "silu":
		return fmt.Errorf("hidden_act %q is not supported (the experts' gated unit is the soft capped SwiGLU)", c.HiddenAct)
	case notTrue(c.UseGateBias):
		return fmt.Errorf("use_gate_bias false is not supported (the router's bias is read)")
	case c.QBias || c.OBias:
		return fmt.Errorf("q_bias and o_bias are not supported")
	case notTrue(c.ValueNormNoGam):
		return fmt.Errorf("use_value_norm_no_gamma false is not supported (the values are normed without a weight)")
	case notTrue(c.NormalizeValues):
		return fmt.Errorf("attn_res_normalize_values false is not supported (the attention residuals' values are normed)")
	case len(c.RopeScaling) > 0 && string(c.RopeScaling) != "null":
		return fmt.Errorf("rope_scaling %s is not supported (Inkling 2 has no RoPE)", c.RopeScaling)
	case c.GateSoftcap <= 0 || c.UpSoftcap <= 0:
		return fmt.Errorf("mlp_gate_softcap %g and mlp_up_softcap %g must be positive", c.GateSoftcap, c.UpSoftcap)
	case c.QKClip <= 0 || c.RelClip <= 0:
		return fmt.Errorf("qk_l2_clip_threshold %g and rel_l2_clip_threshold %g must be positive", c.QKClip, c.RelClip)
	case c.LogScaleFloor <= 0:
		return fmt.Errorf("log_scaling_n_floor %g", c.LogScaleFloor)
	case c.LoopConfig != nil && c.LoopConfig.VarLoop != nil && *c.LoopConfig.VarLoop:
		return fmt.Errorf("loop_config is_varloop is not supported (a fixed number of passes)")
	case c.Passes < 1:
		return fmt.Errorf("loop num_passes %d", c.Passes)
	case c.LoopStart <= 0 || c.LoopEnd <= c.LoopStart || c.LoopEnd > c.NumLayers:
		return fmt.Errorf("loop core [%d, %d) of %d layers", c.LoopStart, c.LoopEnd, c.NumLayers)
	case c.LoopStart%c.BlockLayers != 0 || c.LoopEnd%c.BlockLayers != 0:
		return fmt.Errorf("loop core [%d, %d) does not start and end at blocks of %d layers", c.LoopStart, c.LoopEnd, c.BlockLayers)
	case c.GateRank < 1:
		return fmt.Errorf("loop gate_rank %d", c.GateRank)
	case len(c.LayerTypes) != c.NumLayers:
		return fmt.Errorf("%d layer_types for %d layers", len(c.LayerTypes), c.NumLayers)
	}
	for i, t := range c.LayerTypes {
		if t != sliding && t != full {
			return fmt.Errorf("layer %d is %q: only hybrid_sliding and hybrid are supported", i, t)
		}
	}
	// transformers ignores local_layer_ids and takes layer_types (or its default); a checkpoint
	// whose local layers differ from those would be run otherwise than it was trained
	if c.hasLocalLayerIDs {
		var local []int
		for i, t := range c.LayerTypes {
			if t == sliding {
				local = append(local, i)
			}
		}
		if !slices.Equal(local, c.LocalLayerIDs) {
			return fmt.Errorf("local_layer_ids %v differ from the sliding window layers of layer_types %v", c.LocalLayerIDs, local)
		}
	}
	return nil
}

// isSliding reports whether decoder layer l (of the weights) attends over a window.
func (c *Config) isSliding(l int) bool { return c.LayerTypes[l] == sliding }

// loopLayers is the number of decoder layers in the loop.
func (c *Config) loopLayers() int { return c.LoopEnd - c.LoopStart }

// Layers is the number of layers the model runs on a token: the decoder layers, those of the
// loop once for each pass.
func (c *Config) Layers() int { return c.NumLayers + (c.Passes-1)*c.loopLayers() }

// WeightLayer is the decoder layer whose weights layer v runs (llm.Looped).
func (c *Config) WeightLayer(v int) int {
	switch {
	case v < c.LoopStart:
		return v
	case v < c.LoopStart+c.Passes*c.loopLayers():
		return c.LoopStart + (v-c.LoopStart)%c.loopLayers()
	default:
		return v - (c.Passes-1)*c.loopLayers()
	}
}

// pass is the pass of the loop layer v is in, from 0; -1 for a layer outside the loop.
func (c *Config) pass(v int) int {
	if v < c.LoopStart || v >= c.LoopStart+c.Passes*c.loopLayers() {
		return -1
	}
	return (v - c.LoopStart) / c.loopLayers()
}

// passStart is the first layer of pass p.
func (c *Config) passStart(p int) int { return c.LoopStart + p*c.loopLayers() }

// startsBlock reports whether layer v keeps its input as a block (is_block_boundary).
func (c *Config) startsBlock(v int) bool { return c.WeightLayer(v)%c.BlockLayers == 0 }

// blocksOf is the block states entering layer v, in order, each named by the layer whose input it
// is (passInput): the blocks the layers before v in its stream kept. A pass after the first
// starts from the blocks that entered the loop, and its first layer's input is the first pass's.
func (c *Config) blocksOf(v int) []int {
	var out []int
	for u := 0; u <= v; u++ {
		if p := c.pass(u); p > 0 && u == c.passStart(p) {
			// the pass restarts from the blocks entering the loop
			out = slices.DeleteFunc(out, func(b int) bool { return b >= c.LoopStart })
		}
		if u == v {
			break
		}
		if c.startsBlock(u) {
			out = append(out, c.passInput(u))
		}
	}
	return out
}

// passInput is the layer whose input is the hidden state entering layer v: v itself, but for the
// first layer of a pass after the first, which takes what entered the loop.
func (c *Config) passInput(v int) int {
	if p := c.pass(v); p > 0 && v == c.passStart(p) {
		return c.LoopStart
	}
	return v
}

// messageBank is what a layer of pass p > 0 takes its messages from: the pass before's last
// block state (the input of the layer starting its second block, the bank after the first core
// block) and that pass's output, named by the layer whose input it is and by the pass.
func (c *Config) messageBank(p int) (blocks []int, pass int) {
	for u := c.passStart(p-1) + 1; u < c.passStart(p); u++ {
		if c.startsBlock(u) {
			blocks = append(blocks, u)
		}
	}
	return blocks, p - 1
}

// Hidden is the hidden size.
func (c *Config) Hidden() int { return c.HiddenSize }

// Output is the logits over the unpadded vocabulary.
func (c *Config) Output() (int, bool) { return c.UnpaddedVocab, true }

// logScale is Inkling2LoopLogScale's factor at position pos: 1 + alpha log(max((pos+1)/floor, 1)).
func (c *Config) logScale(pos int) float64 {
	return 1 + c.LogScaleAlpha*math.Log(max(float64(pos+1)/c.LogScaleFloor, 1))
}

// cacheLen is the keys and values decoder layer l keeps with a cache of cache positions: a ring
// of its window for a sliding window layer.
func (c *Config) cacheLen(l, cache int) int {
	if c.isSliding(l) {
		return min(c.SlidingWindow, cache)
	}
	return cache
}
