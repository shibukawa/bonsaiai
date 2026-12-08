package cohereasr

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// Arch registers the text decoder with the whitelist: what model_type cohere_asr_v2 selects.
var Arch = &llm.Arch{
	Name:          "cohere-asr",
	Title:         "Cohere Transcribe text decoder",
	ModelTypes:    []string{"cohere_asr_v2"},
	Architectures: []string{"CohereAsrV2ForConditionalGeneration", "CohereAsrV2Model"},
	Params: []llm.Param{
		{Name: "audio-frames", Default: "3500", Usage: "mel frames of the encoder's program, whose positions (Tokens) the cross attention reads"},
		{Name: "norm-scale", Default: "16", Usage: "Cohere Transcribe decoder: power of two the input of each RMSNorm of the residual stream is divided by before its squares, but layer 0's first, which reads the token embeddings (under 0.1): the stream of cohere-transcribe-2.0-nano reaches 916 after layer 0; 1 disables"},
	},
	Format:     "lut8",
	LoadConfig: func(raw []byte) (llm.Model, error) { return ParseDecoderConfig(raw) },
}

func init() { llm.Register(Arch) }

// Decoder is the text decoder of a Cohere Transcribe checkpoint (llm.Cached).
type Decoder struct{ *Config }

// ParseDecoderConfig parses config.json for the text decoder.
func ParseDecoderConfig(raw []byte) (*Decoder, error) {
	c, err := ParseConfig(raw)
	if err != nil {
		return nil, err
	}
	return &Decoder{c}, nil
}

// Hidden is the decoder's width.
func (d *Decoder) Hidden() int { return d.Dec.HiddenSize }

// Layers is the number of decoder layers.
func (d *Decoder) Layers() int { return d.Dec.NumLayers }

// Output is the logits.
func (d *Decoder) Output() (int, bool) { return d.Dec.VocabSize, true }

// Embedding names the token embedding table, which is the output layer too (proj_out is tied to
// it).
func (d *Decoder) Embedding() string { return embedTokens }

// Tensors lists the tensors the decoder reads. The cross attention's key and value projections
// and key norms are the cross program's (CrossArch), as is the projector: they turn the
// encoder's output into the inputs xk_N and xv_N once per clip.
func (d *Decoder) Tensors() map[string][]int {
	c := d.Dec
	dm, f, hd := c.HiddenSize, c.IntermediateSize, c.HeadDim
	t := map[string][]int{
		embedTokens:                     {c.VocabSize, dm},
		decPrefix + "final_norm.weight": {dm},
	}
	for i := 0; i < c.NumLayers; i++ {
		l := decLayer(i)
		for _, n := range []string{"self_norm", "cross_norm", "ffn_norm"} {
			t[l+n+".weight"] = []int{dm}
		}
		sa := l + "self_attention."
		t[sa+"q_proj.weight"] = []int{c.NumHeads * hd, dm}
		t[sa+"k_proj.weight"] = []int{c.NumKVHeads * hd, dm}
		t[sa+"v_proj.weight"] = []int{c.NumKVHeads * hd, dm}
		t[sa+"o_proj.weight"] = []int{dm, c.NumHeads * hd}
		t[sa+"q_norm.weight"] = []int{hd}
		t[sa+"k_norm.weight"] = []int{hd}
		ca := l + "cross_attention."
		t[ca+"q_proj.weight"] = []int{dm, dm}
		t[ca+"o_proj.weight"] = []int{dm, dm}
		t[ca+"q_norm.weight"] = []int{hd}
		if c.AttentionBias {
			t[sa+"q_proj.bias"] = []int{c.NumHeads * hd}
			t[sa+"k_proj.bias"] = []int{c.NumKVHeads * hd}
			t[sa+"v_proj.bias"] = []int{c.NumKVHeads * hd}
			t[sa+"o_proj.bias"] = []int{dm}
			t[ca+"q_proj.bias"] = []int{dm}
			t[ca+"o_proj.bias"] = []int{dm}
		}
		t[l+"ffn.gate_proj.weight"] = []int{f, dm}
		t[l+"ffn.up_proj.weight"] = []int{f, dm}
		t[l+"ffn.down_proj.weight"] = []int{dm, f}
		if c.MLPBias {
			t[l+"ffn.gate_proj.bias"] = []int{f}
			t[l+"ffn.up_proj.bias"] = []int{f}
			t[l+"ffn.down_proj.bias"] = []int{dm}
		}
	}
	return t
}

type decoder struct {
	*blocks.Graph
	cfg       *DecoderConfig
	seq       int
	n         int // the encoder's positions
	opts      llm.Options
	normScale float64
	cos, sin  *mlpackage.Var
	mask      *mlpackage.Var
	xbias     *mlpackage.Var
}

// Build writes the decoder without a KV cache, for opts.Seq tokens from position 0 (what
// bonsaiai-dev check runs). Its inputs are x, the token embeddings (1, seq, hidden), xmask (1,
// positions), 1 for the clip's encoder positions and 0 after them, and for each built layer N
// xk_N and xv_N, the cross attention's keys and values of the clip (1, heads, positions,
// head_dim) that the cross program computes; its output y is the logits (1, seq, vocab), or the
// hidden state after the last built layer of a truncated program.
func (d *Decoder) Build(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins []mlpackage.Feature, out mlpackage.Feature, err error) {
	if opts.Cache > 0 {
		return nil, out, fmt.Errorf("cohereasr: a decoder with a KV cache is BuildCached's")
	}
	ins, outs, err := d.build(b, w, opts)
	if err != nil {
		return nil, out, err
	}
	return ins, outs[0], nil
}

// BuildCached writes the decoder for opts.Seq tokens per step with a KV cache of opts.Cache
// positions (llm.Cached): besides x, xmask and xk_N, xv_N its inputs are rope_cos and rope_sin (1,
// seq, 1, head_dim), the rotary tables of the step's positions, mask (1, 1, seq, cache + seq),
// and each layer's cache kv_k_N, kv_v_N (1, kv heads, cache, head_dim), whose outputs
// kv_k_N_new, kv_v_N_new are the step's keys (after RoPE) and values.
func (d *Decoder) BuildCached(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins, outs []mlpackage.Feature, err error) {
	if opts.Cache <= 0 {
		return nil, nil, fmt.Errorf("cohereasr: BuildCached needs a KV cache")
	}
	return d.build(b, w, opts)
}

func (d *Decoder) build(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins, outs []mlpackage.Feature, err error) {
	c := &d.Dec
	frames, err := Frames(Arch.Param(opts, "audio-frames"))
	if err != nil {
		return nil, nil, err
	}
	if opts.Seq <= 0 {
		return nil, nil, fmt.Errorf("cohereasr: no tokens per call")
	}
	if opts.Cache+opts.Seq > c.MaxPositions {
		return nil, nil, fmt.Errorf("cohereasr: %d positions over the decoder's %d", opts.Cache+opts.Seq, c.MaxPositions)
	}
	if opts.Paged > 0 || opts.LastRow {
		return nil, nil, fmt.Errorf("cohereasr: the decoder is not split at its attention, nor has it the logits of the last row alone")
	}
	if opts.Group == 0 {
		opts.Group = 16
	}
	if opts.Format == "" {
		opts.Format = Arch.Format
	}
	nl := c.NumLayers
	if opts.Layers <= 0 || opts.Start+opts.Layers > nl {
		opts.Layers = nl - opts.Start
	}
	normScale, err := NormScale(Arch.Param(opts, "norm-scale"))
	if err != nil {
		return nil, nil, err
	}
	m := &decoder{Graph: &blocks.Graph{Name: "cohereasr", B: b, W: w, Opts: opts}, cfg: c, seq: opts.Seq, n: Tokens(frames), opts: opts, normScale: normScale}
	err = blocks.Run(func() {
		x := b.Input("x", mlpackage.Float16, 1, m.seq, c.HiddenSize)
		m.xbias = m.MaskBias(m.Input("xmask", 1, m.n))
		h := x
		for i := opts.Start; i < opts.Start+opts.Layers; i++ {
			h = m.layer(i, h)
		}
		if opts.Start+opts.Layers == nl && !opts.NoHead {
			h = m.norm(h, decPrefix+"final_norm.weight", m.normScale)
			h = m.LinearPadded(h, embedTokens, "", c.VocabSize)
		}
		ins, outs = m.Features(x, m.IdentityY(h))
	})
	if err != nil {
		return nil, nil, err
	}
	return ins, outs, nil
}

// layer is CohereAsrV2DecoderLayer: pre norm causal self attention, cross attention over the
// clip and the MLP, each with a residual.
func (m *decoder) layer(i int, h *mlpackage.Var) *mlpackage.Var {
	p, c := decLayer(i), m.cfg
	add := func(x, y *mlpackage.Var) *mlpackage.Var {
		return m.Op("add", map[string]any{"x": x, "y": y}, x.Shape...)
	}
	first := m.normScale
	if i == 0 {
		first = 1 // the token embeddings, whose squares norm-scale would push under fp16's normals
	}
	h = add(h, m.selfAttention(i, m.norm(h, p+"self_norm.weight", first)))
	h = add(h, m.crossAttention(i, m.norm(h, p+"cross_norm.weight", m.normScale)))
	f := m.norm(h, p+"ffn_norm.weight", m.normScale)
	g := m.SiLU(linear(m.Graph, f, p+"ffn.gate_proj", c.MLPBias, c.IntermediateSize))
	u := linear(m.Graph, f, p+"ffn.up_proj", c.MLPBias, c.IntermediateSize)
	f = linear(m.Graph, m.Op("mul", map[string]any{"x": g, "y": u}, g.Shape...), p+"ffn.down_proj", c.MLPBias, c.HiddenSize)
	return add(h, f)
}

// norm is CohereAsrV2RMSNorm of the residual stream, its input divided by scale before the
// squares (blocks.RMSNormScaled).
func (m *decoder) norm(x *mlpackage.Var, name string, scale float64) *mlpackage.Var {
	return m.RMSNormScaled(x, name, m.Get(name, m.cfg.HiddenSize), m.cfg.RMSNormEps, scale)
}

// rope returns the rotary tables (1, seq, 1, head_dim): constants for positions 0..seq-1, or
// inputs that StepInputs fills with a KV cache.
func (m *decoder) rope() (cos, sin *mlpackage.Var) {
	if m.cos == nil {
		hd := m.cfg.HeadDim
		if m.opts.Cache > 0 {
			m.cos, m.sin = m.Input("rope_cos", 1, m.seq, 1, hd), m.Input("rope_sin", 1, m.seq, 1, hd)
		} else {
			m.cos, m.sin = m.RopeTables("dec", blocks.DefaultRopeInvFreq(m.cfg.Rope.Theta, hd), m.seq, hd)
		}
	}
	return m.cos, m.sin
}

// causal is the self attention's additive mask over keys: the input mask with a KV cache
// (StepInputs), else a constant one.
func (m *decoder) causal(keys int) *mlpackage.Var {
	if m.mask == nil {
		if m.opts.Cache > 0 {
			m.mask = m.Input("mask", 1, 1, m.seq, keys)
		} else {
			m.mask = m.CausalMask("mask", m.seq, 0)
		}
	}
	return m.mask
}

// selfAttention is CohereAsrV2Attention: causal grouped query attention, the queries and keys RMS
// normalized per head before RoPE; with a KV cache, over the cached keys and values followed by
// the step's, which are outputs.
func (m *decoder) selfAttention(i int, x *mlpackage.Var) *mlpackage.Var {
	c := m.cfg
	p := decLayer(i) + "self_attention."
	hd := c.HeadDim
	cos, sin := m.rope()
	q := m.SplitHeads(linear(m.Graph, x, p+"q_proj", c.AttentionBias, c.NumHeads*hd), c.NumHeads, hd)
	q = m.ToHeads(m.ApplyRope(m.RMSNorm(q, p+"q_norm.weight", hd, c.RMSNormEps, 1), cos, sin))
	k := m.SplitHeads(linear(m.Graph, x, p+"k_proj", c.AttentionBias, c.NumKVHeads*hd), c.NumKVHeads, hd)
	k = m.ToHeads(m.ApplyRope(m.RMSNorm(k, p+"k_norm.weight", hd, c.RMSNormEps, 1), cos, sin))
	v := m.ToHeads(m.SplitHeads(linear(m.Graph, x, p+"v_proj", c.AttentionBias, c.NumKVHeads*hd), c.NumKVHeads, hd))
	keys := m.seq
	if t := m.opts.Cache; t > 0 {
		k, v = m.AppendKV(i, k, v, t)
		keys += t
	}
	o := m.SDPA(q, k, v, func() *mlpackage.Var { return m.causal(keys) })
	return linear(m.Graph, m.FromHeads(o), p+"o_proj", c.AttentionBias, c.HiddenSize)
}

// crossAttention is CohereAsrV2CrossAttention: its queries from x, RMS normalized per head (no
// RoPE), its keys and values the inputs xk_N and xv_N (the cross program's), over the clip's
// positions (xmask).
func (m *decoder) crossAttention(i int, x *mlpackage.Var) *mlpackage.Var {
	c := m.cfg
	p := decLayer(i) + "cross_attention."
	nh, hd := c.NumHeads, c.HeadDim
	q := m.SplitHeads(linear(m.Graph, x, p+"q_proj", c.AttentionBias, nh*hd), nh, hd)
	q = m.ToHeads(m.RMSNorm(q, p+"q_norm.weight", hd, c.RMSNormEps, 1))
	k := m.Input(fmt.Sprintf("xk_%d", i), 1, nh, m.n, hd)
	v := m.Input(fmt.Sprintf("xv_%d", i), 1, nh, m.n, hd)
	o := m.SDPA(q, k, v, func() *mlpackage.Var { return m.xbias })
	return linear(m.Graph, m.FromHeads(o), p+"o_proj", c.AttentionBias, c.HiddenSize)
}

// StepInputs gives a step's rotary tables of positions pos.. and its mask: a step's token t sees
// the cache's first pos positions and the step's tokens up to itself.
func (d *Decoder) StepInputs(pos, valid, q, cache int) map[string][]float32 {
	cos, sin := blocks.RopeValues(blocks.DefaultRopeInvFreq(d.Dec.Rope.Theta, d.Dec.HeadDim), pos, q, d.Dec.HeadDim)
	return map[string][]float32{"rope_cos": cos, "rope_sin": sin, "mask": blocks.StepMask(pos, q, cache, 0)}
}
