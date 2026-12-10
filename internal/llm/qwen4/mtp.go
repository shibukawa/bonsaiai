package qwen4

import (
	"fmt"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// mtpPrefix begins the names of the multi-token prediction layer's tensors.
const mtpPrefix = "mtp."

// MTP is the multi-token prediction layer of a Qwen4-MoE checkpoint (its tensors under mtp.) as a
// causal model of its own (transformers' MtpLayerHC). At position t it reads the model's streams
// after its last layer, before the final mixer (h_t, hc_count x hidden: the model's output h,
// Arch's hidden-out), and the embedding of token t+1, and its logits guess token t+2: the draft
// of speculative decoding, which the model then checks in the call that reads token t+1.
//
//	e = fc_embedding(norm(embed(t+1)))
//	x = fc_hidden(group norm(h_t)) a stream, + e on each
//	x = the decoder layer mtp.layers.0 on x: a full attention over its own KV cache, its
//	    mixture of experts, the gated residuals
//	logits = lm_head(mtp.hyper_connection_mixer(x))
//
// As an llm.Model it is Qwen4-MoE's with one layer (Config's builder, the layer's and the last
// mixer's tensors under mtp.), cut at its experts as the model is (llm.Routed): a part up to the
// router, the host's experts (llm.HostRouted: the layer has 256 of its own), and a part from
// them to the logits. The program takes x, the embedding of the next token, and hid, the model's
// streams (llm.TokenInputs: the host fills it per token from the model's output h). Its
// attention is the dense one whatever the length (no indexer), over a cache the program holds:
// it starts where the drafts do, and RoPE sees the positions' differences alone. The output
// layer is the model's.
type MTP struct{ c *Config }

// MTPArch registers the multi-token prediction layer of a Qwen4-MoE checkpoint as a model of its
// own; it is chosen with -arch.
var MTPArch = &llm.Arch{
	Name:       "qwen4moe-mtp",
	Title:      "Qwen4-MoE multi-token prediction",
	Format:     "lut8",
	LastRow:    true,
	LoadConfig: llm.LoadModel(ParseMTP),
}

func init() { llm.Register(MTPArch) }

// ParseMTP parses config.json for the MTP model and rejects what it does not implement.
func ParseMTP(raw []byte) (*MTP, error) {
	c, err := ParseConfig(raw)
	if err != nil {
		return nil, err
	}
	m := c.MTPConfig
	switch {
	case c.MTPLayers == 0:
		return nil, fmt.Errorf("qwen4: the checkpoint has no multi-token prediction layer (mtp_num_hidden_layers)")
	case c.MTPLayers > 1 || m.Layers > 1:
		return nil, fmt.Errorf("qwen4: %d multi-token prediction layers; only 1 is supported", max(c.MTPLayers, m.Layers))
	case c.MTPOwnEmbeddings:
		return nil, fmt.Errorf("qwen4: multi-token prediction with embeddings of its own (mtp_use_dedicated_embeddings) is not supported")
	case m.HiddenFrom != nil:
		return nil, fmt.Errorf("qwen4: multi-token prediction from the hidden state of layer %d (mtp_use_hidden_state_from_layer) is not supported", *m.HiddenFrom)
	case len(m.LayerTypes) > 0 && m.LayerTypes[0] != "full_attention":
		return nil, fmt.Errorf("qwen4: a multi-token prediction layer of type %q is not supported", m.LayerTypes[0])
	}
	one := *c
	one.mtp = true
	one.NumLayers = 1
	one.LayerTypes = []string{"full_attention"}
	one.PLELayerIDs = nil
	if m.RopeTheta > 0 {
		one.RopeParameters.Theta = m.RopeTheta
	}
	return &MTP{&one}, nil
}

var (
	_ llm.Cached      = (*MTP)(nil)
	_ llm.HostRouted  = (*MTP)(nil)
	_ llm.TokenInputs = (*MTP)(nil)
	_ llm.Prologue    = (*MTP)(nil)
)

// Hidden is the hidden size, the width of the token embedding (x).
func (m *MTP) Hidden() int { return m.c.HiddenSize }

// Layers is 1: the decoder layer.
func (m *MTP) Layers() int { return 1 }

// Output is the logits.
func (m *MTP) Output() (int, bool) { return m.c.VocabSize, true }

// Embedding names the model's token embedding table, which the host reads.
func (m *MTP) Embedding() string { return m.c.Embedding() }

// Head names the output layer's weight, the model's.
func (m *MTP) Head() string { return m.c.Head() }

// TokenInputs is hid, the model's streams at the position (hc_count x hidden), which the host
// gives per token from the model's output h (no table: Table is empty).
func (m *MTP) TokenInputs() []llm.TokenInput {
	return []llm.TokenInput{{Input: "hid", Width: m.c.streams()}}
}

// Tensors lists the tensors the MTP program reads: its own under mtp. but for its experts, which
// the host runs (HostExperts), and the model's output layer. The embedding table is the
// model's, read on the host.
func (m *MTP) Tensors() map[string][]int {
	c := m.c
	d := c.HiddenSize
	t := c.Tensors() // of one layer, under mtp.
	t[mtpPrefix+"pre_fc_norm_embedding.weight"] = []int{d}
	t[mtpPrefix+"pre_fc_norm_hidden.weight"] = []int{c.streams()}
	t[mtpPrefix+"fc_embedding.weight"] = []int{d, d}
	t[mtpPrefix+"fc_hidden.weight"] = []int{d, d}
	return t
}

// BeforeLayers reports the front's tensors (llm.Prologue): the norms of the two inputs and their
// projections are before the decoder layer, not after it with the last mixer and the output
// layer.
func (m *MTP) BeforeLayers(name string) bool {
	return strings.HasPrefix(name, mtpPrefix+"pre_fc_norm_") || strings.HasPrefix(name, mtpPrefix+"fc_")
}

// Build writes a part without a cache.
func (m *MTP) Build(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins []mlpackage.Feature, out mlpackage.Feature, err error) {
	return llm.BuildUncached(MTPArch.Name, m, b, w, opts)
}

// BuildCached writes a part of the program (llm.Cached, llm.Routed), as Config.BuildCached's of a
// model of one layer: the first (Start 0, NoLayers) takes x and hid and runs the layer up to its
// router, the second finishes it from the experts' output and gives the logits. With opts.Cache
// the host holds the layer's KV cache between steps, kv_k_0 and kv_v_0.
func (m *MTP) BuildCached(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins, outs []mlpackage.Feature, err error) {
	if opts.Paged > 0 {
		return nil, nil, fmt.Errorf("%s: the layer's attention is in its program (no -paged)", MTPArch.Name)
	}
	if len(opts.HeadRows) > 0 {
		// the drafts of a part of the vocabulary (llm.Options.HeadRows): the model checks each,
		// so a token outside it only goes undrafted
		w = llm.SelectRows(w, m.c.Head(), opts.HeadRows)
	}
	return m.c.BuildCached(b, w, opts)
}

// mtpStreams is the streams entering the MTP layer: the model's streams hid (the input, (1, seq,
// hc_count*hidden)) normed a stream at a time and through fc_hidden, each plus the next token's
// embedding x normed and through fc_embedding.
func (m *builder) mtpStreams(x *mlpackage.Var) *mlpackage.Var {
	s, hc, d := m.seq, m.hc, m.d
	hid := m.Input("hid", 1, s, hc*d)
	e := m.Linear(m.norm(x, mtpPrefix+"pre_fc_norm_embedding.weight"), mtpPrefix+"fc_embedding.weight", "", d)
	// fc_hidden over each stream: the streams as rows
	hn := m.reshape(m.groupNorm(hid, mtpPrefix+"pre_fc_norm_hidden.weight"), 1, s*hc, d)
	f := m.reshape(m.Linear(hn, mtpPrefix+"fc_hidden.weight", "", d), 1, s, hc*d)
	return m.Op("add", map[string]any{"x": f, "y": m.streamsOf(e)}, 1, s, hc*d)
}

// RoutedLayers is the decoder layer (llm.Routed).
func (m *MTP) RoutedLayers() []int { return []int{0} }

// ExpertShape is the experts' sizes, the model's.
func (m *MTP) ExpertShape() experts.Shape { return m.c.ExpertShape() }

// Routing is the model's.
func (m *MTP) Routing() experts.Routing { return m.c.Routing() }

// ExpertNames is empty: the host runs the experts in MXFP4 (HostExperts).
func (m *MTP) ExpertNames(int) experts.Names { return experts.Names{} }

// HostExperts are the layer's experts in MXFP4 and its router, as the file derived from the
// release holds them (MTPFile, DeriveMTP).
func (m *MTP) HostExperts(layer int) experts.MXFP4 { return m.c.HostExperts(layer) }

// ExpertAct is the SwiGLU: silu(gate)·up.
func (m *MTP) ExpertAct() experts.Act { return m.c.ExpertAct() }

// StepInputs gives the inputs of a step of valid tokens from pos (llm.Cached): the attention's
// causal mask over the cache and the step, and the rotary tables.
func (m *MTP) StepInputs(pos, valid, q, cache int) map[string][]float32 {
	c := m.c
	cos, sin := blocks.RopeValues(c.RopeInvFreq(), pos, q, c.RotaryDim())
	return map[string][]float32{
		"mask_full_attention":     blocks.StepMask(pos, q, cache, 0),
		"rope_cos_full_attention": cos,
		"rope_sin_full_attention": sin,
	}
}
