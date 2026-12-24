package gemma4

import (
	"fmt"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/paged"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// Arch registers Gemma 4 with the whitelist in internal/llm.
var Arch = &llm.Arch{
	Name:          "gemma4",
	Title:         "Gemma 4",
	ModelTypes:    []string{"gemma4", "gemma4_text"},
	Architectures: []string{"Gemma4ForConditionalGeneration", "Gemma4ForCausalLM"},
	// 4 bit tables cost E2B too much (KL 2.54 nats against the reference, against 0.25 with
	// 6 bits and 0.05 with 8); 6 bits keeps 2 parts on the M3 and runs at 31 ms a token, against
	// 24 with 4 bits and 41 with 8 (docs/design/llm-models.md).
	Format: "lut6",
	// the soft cap on the host (the soft cap in the program, flat or folded, was removed 2026-11-26)
	Fixed: map[string]string{"logits": "host"},
	Params: []llm.Param{
		{Name: "hidden-out", Default: "0", Usage: "1: a program with the output layer also outputs h, the final hidden state after the final norm (1, rows, hidden) of the rows it gives logits of, which Gemma 4's MTP assistant reads for its first draft (-arch gemma4-assistant, transformers' hidden_states[-1])"},
		{Name: "taps", Default: "", Usage: "layers K (comma separated, 1 to the layers) whose entering hidden state a drafter reads (vLLM's aux_hidden_state_layer_ids: the output of layer K-1, its per-layer input and layer_scalar applied; K = the layers is the last layer's, before the final norm): the programs also output tap_K (1, seq, hidden), and a program of the last row's logits computes every row up to them (internal/llm/dflash2)"},
	},
	// 1: the soft cap on the host (2026-11-08)
	Revision:   1,
	LoadConfig: func(raw []byte) (llm.Model, error) { return ParseConfig(raw) },
	LastRow:    true,
}

func init() { llm.Register(Arch) }

func options(opts llm.Options) Options {
	return Options{Options: opts}
}

// HostSoftcap is final_logit_softcapping, which the programs leave to the host
// (llm.LogitSoftcap); 0 for a model without one.
func (c *Config) HostSoftcap(opts llm.Options) float64 {
	if c.Softcap == nil {
		return 0
	}
	return *c.Softcap
}

// Hidden is the hidden size.
func (c *Config) Hidden() int { return c.HiddenSize }

// Layers is the number of decoder layers.
func (c *Config) Layers() int { return c.NumLayers }

// Output is the logits.
func (c *Config) Output() (int, bool) { return c.VocabSize, true }

// Embedding names the token embedding table, also the output layer.
func (c *Config) Embedding() string { return c.Prefix + "embed_tokens.weight" }

// perLayerTable names the per-layer embeddings: for each token, a slice of PerLayerDim values
// for every layer.
func (c *Config) perLayerTable() string { return c.Prefix + "embed_tokens_per_layer.weight" }

// TokenInputs is the per-layer embeddings, which the host looks up like the token embeddings
// (llm.TokenInputs): the program's input ple, the rows as they are in the checkpoint. The
// tables file holds them in int8 with a scale a layer's slice (Group).
func (c *Config) TokenInputs() []llm.TokenInput {
	if c.PerLayerDim == 0 {
		return nil
	}
	return []llm.TokenInput{{Input: "ple", Table: c.perLayerTable(), Width: c.NumLayers * c.PerLayerDim, Group: c.PerLayerDim}}
}

// BeforeLayers reports the tensors of the per-layer embeddings' projection, which the program
// runs before layer 0 (llm.Prologue).
func (c *Config) BeforeLayers(name string) bool {
	return name == c.Prefix+"per_layer_model_projection.weight" || name == c.Prefix+"per_layer_projection_norm.weight"
}

// Tensors lists the tensors the conversion reads. The checkpoint has more that it leaves alone:
// the vision and audio towers and their embedders (audio_tower, vision_tower, embed_audio,
// embed_vision), and the k_proj, v_proj and k_norm of the layers that reuse an earlier layer's
// keys and values, which transformers does not load either (_keys_to_ignore_on_load_unexpected).
func (c *Config) Tensors() map[string][]int {
	d, p := c.HiddenSize, c.Prefix
	t := map[string][]int{
		c.Embedding():     {c.VocabSize, d},
		p + "norm.weight": {d},
	}
	if c.PerLayerDim > 0 {
		t[c.perLayerTable()] = []int{c.PerLayerVocab, c.NumLayers * c.PerLayerDim}
		t[p+"per_layer_model_projection.weight"] = []int{c.NumLayers * c.PerLayerDim, d}
		t[p+"per_layer_projection_norm.weight"] = []int{c.PerLayerDim}
	}
	for i := 0; i < c.NumLayers; i++ {
		l := fmt.Sprintf("%slayers.%d.", p, i)
		for _, n := range []string{"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"} {
			t[l+n+".weight"] = []int{d}
		}
		t[l+"layer_scalar"] = []int{1}
		f := c.mlpWidth(i)
		t[l+"mlp.gate_proj.weight"] = []int{f, d}
		t[l+"mlp.up_proj.weight"] = []int{f, d}
		t[l+"mlp.down_proj.weight"] = []int{d, f}
		hd := c.headDim(c.LayerTypes[i])
		a := l + "self_attn."
		t[a+"q_proj.weight"] = []int{c.NumHeads * hd, d}
		t[a+"q_norm.weight"] = []int{hd}
		t[a+"o_proj.weight"] = []int{d, c.NumHeads * hd}
		if !c.shared(i) {
			t[a+"k_proj.weight"] = []int{c.NumKVHeads * hd, d}
			t[a+"v_proj.weight"] = []int{c.NumKVHeads * hd, d}
			t[a+"k_norm.weight"] = []int{hd}
		}
		if c.PerLayerDim > 0 {
			t[l+"per_layer_input_gate.weight"] = []int{c.PerLayerDim, d}
			t[l+"per_layer_projection.weight"] = []int{d, c.PerLayerDim}
			t[l+"post_per_layer_input_norm.weight"] = []int{d}
		}
	}
	return t
}

// Build writes the program. It returns x and y only; a part of a split model has more inputs and
// outputs, which BuildCached returns.
func (c *Config) Build(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins []mlpackage.Feature, out mlpackage.Feature, err error) {
	ins, outs, err := Build(b, c, w, options(opts))
	if err != nil {
		return nil, out, err
	}
	return ins, outs[0], nil
}

// BuildCached writes the program with every input and output (llm.Cached), with or without a
// KV cache.
func (c *Config) BuildCached(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins, outs []mlpackage.Feature, err error) {
	return Build(b, c, w, options(opts))
}

// PagedLayers are the full attention layers: split at them (llm.Options.Paged), their attention
// runs on the host's cache in chunks, and the sliding ones keep their rings in the program.
func (c *Config) PagedLayers() []int {
	var out []int
	for i, t := range c.LayerTypes {
		if t == "full_attention" {
			out = append(out, i)
		}
	}
	return out
}

// PagedShape is the full attention layers' heads, kv heads and head size (llm.Paged), with
// unscaled scores: the query and key norms take the place of the scaling.
func (c *Config) PagedShape() paged.Shape {
	return paged.Shape{Heads: c.NumHeads, KVHeads: c.NumKVHeads, HeadDim: c.GlobalHeadDim, Scale: 1}
}

// PagedKV is the layer whose keys and values a full attention layer attends over: its own, or for
// a shared layer those of the last full attention layer before the shared ones.
func (c *Config) PagedKV(layer int) int {
	if c.shared(layer) {
		return c.source(c.LayerTypes[layer])
	}
	return layer
}

// MaxContext is max_position_embeddings: 131072 for E2B and E4B.
func (c *Config) MaxContext() int { return c.MaxPositions }

// CacheLayers is the layers before the first shared one (llm.CacheWriters): the shared layers
// reuse the keys and values of the last layer of each type before them and write no cache.
func (c *Config) CacheLayers() int {
	if c.KVShared <= 0 {
		return c.NumLayers
	}
	return c.firstShared()
}

var (
	_ llm.Paged        = (*Config)(nil)
	_ llm.CacheWriters = (*Config)(nil)
	_ llm.LogitSoftcap = (*Config)(nil)
)

// sharedName is the name of the keys ("k") or values ("v") of the layers of a type that the
// shared layers reuse, as an output of the program that computes them and an input of a later
// part that reuses them (internal/llm/chain binds the two).
func sharedName(kv, layerType string) string {
	return "shared_" + kv + "_" + strings.TrimSuffix(layerType, "_attention")
}
