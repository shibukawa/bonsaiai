package gemma4

import (
	"encoding/json"
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// Assistant is Gemma 4's multi-token prediction drafter (transformers' Gemma4AssistantForCausalLM,
// google/gemma-4-E2B-it-assistant): a small Gemma 4 text model whose every layer reuses the
// target's keys and values (the last layer of its type before the target's shared layers,
// shared_kv_states) in place of its own, drafting from one position. A step reads the target's
// embedding of the last token beside the hidden state after it (the target's final one, after
// its norm, for the first draft of a round; the assistant's own after that), projects them into
// its width (pre_projection), runs its layers at the position of the last token the target saw,
// and gives its next hidden state (post_projection, the target's width) and its token: the
// tokens of the centroids_top_k best of num_centroids clusters (masked_embedding) scored against
// its embedding table, on the host.
type Assistant struct {
	Text           Config // the text model: every layer shared, External
	BackboneHidden int    `json:"backbone_hidden_size"`
	Centroids      int    `json:"num_centroids"`
	CentroidTopK   int    `json:"centroid_intermediate_top_k"`
	Ordered        bool   `json:"use_ordered_embeddings"`
}

// AssistantArch registers the drafter; it is found by its architectures.
var AssistantArch = &llm.Arch{
	Name:          "gemma4-assistant",
	Title:         "Gemma 4 MTP assistant",
	Architectures: []string{"Gemma4AssistantForCausalLM"},
	ModelTypes:    []string{"gemma4_assistant"},
	Format:        "lut8",
	LoadConfig:    func(raw []byte) (llm.Model, error) { return ParseAssistant(raw) },
}

func init() { llm.Register(AssistantArch) }

var _ llm.Model = (*Assistant)(nil)

// ParseAssistant parses the drafter's config.json (model_type gemma4_assistant) and rejects what
// the program does not implement: an output layer over the whole vocabulary (use_ordered_embeddings
// false), layers with keys and values of their own, per-layer embeddings.
func ParseAssistant(raw []byte) (*Assistant, error) {
	var top struct {
		ModelType  string          `json:"model_type"`
		TextConfig json.RawMessage `json:"text_config"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, fmt.Errorf("gemma4: %w", err)
	}
	if top.ModelType != "gemma4_assistant" || len(top.TextConfig) == 0 {
		return nil, fmt.Errorf("gemma4: model_type %q with a text_config is not gemma4_assistant's", top.ModelType)
	}
	a := &Assistant{}
	if err := json.Unmarshal(raw, a); err != nil {
		return nil, fmt.Errorf("gemma4: %w", err)
	}
	// the text model as a gemma4_text config of its own, its tensors under model.
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(top.TextConfig, &fields); err != nil {
		return nil, fmt.Errorf("gemma4: %w", err)
	}
	fields["model_type"] = json.RawMessage(`"gemma4_text"`)
	text, err := json.Marshal(fields)
	if err != nil {
		return nil, err
	}
	c := Config{
		HiddenSize: 256, IntermediateSize: 2048, NumLayers: 4, NumHeads: 4, NumKVHeads: 1, HeadDim: 256,
		GlobalHeadDim: 512, VocabSize: 262144, NormEps: 1e-6, SlidingWindow: 512, HiddenAct: "gelu_pytorch_tanh",
		TieWordEmbed: true, MaxPositions: 131072, Prefix: "model.", External: true,
	}
	if err := json.Unmarshal(text, &c); err != nil {
		return nil, fmt.Errorf("gemma4: %w", err)
	}
	if err := c.check(); err != nil {
		return nil, fmt.Errorf("gemma4: the assistant's text_config: %w", err)
	}
	a.Text = c
	switch {
	case !a.Ordered:
		return nil, fmt.Errorf("gemma4: an assistant without use_ordered_embeddings (an output layer over the whole vocabulary) is not supported")
	case c.KVShared != c.NumLayers:
		return nil, fmt.Errorf("gemma4: an assistant with %d of %d layers sharing the target's keys and values is not supported (all)", c.KVShared, c.NumLayers)
	case c.PerLayerDim != 0:
		return nil, fmt.Errorf("gemma4: an assistant with per-layer embeddings is not supported")
	case a.BackboneHidden <= 0:
		return nil, fmt.Errorf("gemma4: no backbone_hidden_size")
	case a.Centroids <= 0 || c.VocabSize%a.Centroids != 0 || a.CentroidTopK <= 0 || a.CentroidTopK > a.Centroids:
		return nil, fmt.Errorf("gemma4: num_centroids %d and centroid_intermediate_top_k %d of a vocabulary of %d", a.Centroids, a.CentroidTopK, c.VocabSize)
	}
	return a, nil
}

// Hidden is the width of x: the target's embedding of a token beside a hidden state.
func (a *Assistant) Hidden() int { return 2 * a.BackboneHidden }

// Layers is the number of decoder layers.
func (a *Assistant) Layers() int { return a.Text.NumLayers }

// Output is the centroids' logits (masked_embedding.centroids), the program's y.
func (a *Assistant) Output() (int, bool) { return a.Centroids, true }

// Embedding names the drafter's own embedding table, which scores the tokens of the clusters on
// the host (the tied lm_head); x is not looked up from it.
func (a *Assistant) Embedding() string { return a.Text.Prefix + "embed_tokens.weight" }

// Tensors lists the tensors the program reads, and the host's: the embedding table and the
// clusters' tokens (masked_embedding.token_ordering, int64, which llm.Weights does not read).
func (a *Assistant) Tensors() map[string][]int {
	t := a.Text.Tensors()
	d := a.Text.HiddenSize
	t["pre_projection.weight"] = []int{d, 2 * a.BackboneHidden}
	t["post_projection.weight"] = []int{a.BackboneHidden, d}
	t["masked_embedding.centroids.weight"] = []int{a.Centroids, d}
	return t
}

// Build refuses a program without the target's keys and values.
func (a *Assistant) Build(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins []mlpackage.Feature, out mlpackage.Feature, err error) {
	return nil, mlpackage.Feature{}, fmt.Errorf("gemma4: the assistant reads the target's keys and values: build it with a cache (BuildCached)")
}

// BuildCached writes a step of the drafter, opts.Cache the target's cache. It takes
//
//   - x (1, 1, 2*backbone): the target's embedding of the last token (scaled, as the target's
//     embedding layer gives it) beside the hidden state after it
//   - shared_k_TYPE and shared_v_TYPE (1, kv heads, keys, head_dim) of each layer type: the
//     target's keys and values of its source layer of that type, keys its cache's length for
//     the type (the window's for a sliding layer) and one more slot, which mask_TYPE (1, 1, 1,
//     keys) masks or keeps as the host fills them
//   - rope_cos_TYPE and rope_sin_TYPE (1, 1, 1, head_dim): the rotation at the last seen position
//
// and outputs y (1, 1, num_centroids), the centroids' logits; h (1, 1, backbone), the next step's
// hidden state (post_projection); and hn (1, 1, hidden), the final norm's output, which scores the
// clusters' tokens on the host.
func (a *Assistant) BuildCached(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins, outs []mlpackage.Feature, err error) {
	c := &a.Text
	switch {
	case opts.Cache <= 0:
		return nil, nil, fmt.Errorf("gemma4: the assistant needs the target's cache length (Cache)")
	case opts.Seq != 0 && opts.Seq != 1:
		return nil, nil, fmt.Errorf("gemma4: the assistant drafts a token a call, not %d", opts.Seq)
	case opts.Start != 0 || opts.Layers != 0 && opts.Layers != c.NumLayers || opts.Paged != 0 || opts.LastRow:
		return nil, nil, fmt.Errorf("gemma4: the assistant is one program (no -start, -layers, -paged, -last-row)")
	}
	if opts.Group == 0 {
		opts.Group = 16
	}
	if opts.Format == "" {
		opts.Format = AssistantArch.Format
	}
	opts.Seq = 1
	m := &builder{Graph: &blocks.Graph{Name: AssistantArch.Name, B: b, W: w, Opts: opts}, cfg: c, opts: Options{Options: opts},
		seq: 1, d: c.HiddenSize, end: c.NumLayers, rows: 1,
		rope: map[string][2]*mlpackage.Var{}, masks: map[string]*mlpackage.Var{}, shared: map[string][2]*mlpackage.Var{}}
	err = blocks.Run(func() {
		x := b.Input("x", mlpackage.Float16, 1, 1, 2*a.BackboneHidden)
		h := m.Linear(x, "pre_projection.weight", "", c.HiddenSize)
		for i := range c.NumLayers {
			h = m.layer(i, h, nil)
		}
		hn := m.norm(h, c.Prefix+"norm.weight", c.HiddenSize)
		m.Output(m.Linear(hn, "post_projection.weight", "", a.BackboneHidden), "h")
		m.Output(hn, "hn")
		y := m.Linear(hn, "masked_embedding.centroids.weight", "", a.Centroids)
		ins, outs = m.Features(x, m.IdentityY(y))
	})
	return ins, outs, err
}

var _ llm.Cached = (*Assistant)(nil)

// AssistantTypes are the layer types whose target keys and values a step reads, in the order of
// the program's inputs.
var AssistantTypes = []string{"sliding_attention", "full_attention"}

// SharedKeys is the slots of the target's keys and values of a layer type a step of a program
// built with Cache cache takes: the type's cache and one more (BuildCached).
func (a *Assistant) SharedKeys(layerType string, cache int) int {
	return a.Text.cacheLen(layerType, cache) + 1
}

// StepInputs gives a step's rotary tables at pos (the last position the target saw) and masks
// that see every slot but the last of each type: the host's drafter (internal/chat) makes the
// masks of the slots it filled itself (AssistantMasks).
func (a *Assistant) StepInputs(pos, valid, q, cache int) map[string][]float32 {
	out := a.Rope(pos)
	for _, lt := range AssistantTypes {
		seen := make([]bool, a.SharedKeys(lt, cache))
		for i := range len(seen) - 1 {
			seen[i] = true
		}
		out["mask_"+lt] = AssistantMask(seen)
	}
	return out
}

// Rope is a step's rotary tables (rope_cos_TYPE, rope_sin_TYPE, 1 x head_dim) at pos.
func (a *Assistant) Rope(pos int) map[string][]float32 {
	c := &a.Text
	out := map[string][]float32{}
	for _, lt := range AssistantTypes {
		out["rope_cos_"+lt], out["rope_sin_"+lt] = blocks.RopeValues(c.RopeInvFreq(lt), pos, 1, c.headDim(lt))
	}
	return out
}

// AssistantMask is a step's additive mask over its slots of a layer type: 0 for those seen.
func AssistantMask(seen []bool) []float32 {
	m := make([]float32, len(seen))
	for i, ok := range seen {
		if !ok {
			m[i] = -1e4
		}
	}
	return m
}

// SourceLayer is the target's layer whose keys and values its shared layers of a type reuse, and
// an assistant reads (-1 for none).
func (c *Config) SourceLayer(layerType string) int { return c.source(layerType) }

// SharedInput names an assistant's input of the target's keys ("k") or values ("v") of a type.
func SharedInput(kv, layerType string) string { return sharedName(kv, layerType) }

// HeadDimOf is the head dimension of a layer type.
func (c *Config) HeadDimOf(layerType string) int { return c.headDim(layerType) }
