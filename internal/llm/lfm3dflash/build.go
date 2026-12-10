package lfm3dflash

import (
	"fmt"
	"math"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

type builder struct {
	*blocks.Graph
	c     *Config
	b     int // the block's rows (Seq)
	cache int
}

// BuildCached writes the drafter's call (llm.Cached), opts.Seq the block size and opts.Cache the
// ring of the context's keys and values (at least the window). It takes
//
//   - x (1, 1, hidden): the anchor's embedding (the target's)
//   - ctx (1, block, features): the target's taps of the context rows the call adds (valid of
//     them, StepInputs), which it projects into each layer's keys and values, outputs as
//     kv_k_N_new and kv_v_N_new (1, kv_heads, block, head_dim) for the host to write into the
//     ring kv_k_N, kv_v_N (1, kv_heads, cache, head_dim), and attends over with the ring's
//   - last, mask, rope_cos, rope_sin, ctx_cos, ctx_sin (StepInputs)
//
// and outputs y, the target's logits of the block's rows after the anchor (1, block-1, vocab, of
// opts.HeadRows when given).
func (c *Config) BuildCached(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins, outs []mlpackage.Feature, err error) {
	if opts.Seq != c.Block() {
		return nil, nil, fmt.Errorf("lfm3dflash: a call is a block of %d rows, not %d", c.Block(), opts.Seq)
	}
	if opts.Cache < c.Window() {
		return nil, nil, fmt.Errorf("lfm3dflash: a ring of %d for a window of %d", opts.Cache, c.Window())
	}
	if opts.Start != 0 || opts.Layers != 0 || opts.Paged != 0 || opts.LastRow || opts.KVOnly || opts.Hidden {
		return nil, nil, fmt.Errorf("lfm3dflash: the drafter is one program (no -start, -layers, -paged, -last-row, -kv-only, -hidden)")
	}
	if c.TargetHidden != c.HiddenSize {
		return nil, nil, fmt.Errorf("lfm3dflash: the target's width %d is not the drafter's %d (its embedding is the block's)", c.TargetHidden, c.HiddenSize)
	}
	vocab := c.VocabSize
	if len(opts.HeadRows) > 0 {
		w = llm.SelectRows(w, c.Head, opts.HeadRows)
		vocab = len(opts.HeadRows)
	}
	m := &builder{Graph: &blocks.Graph{Name: Arch.Name, B: b, W: w, Opts: opts}, c: c, b: opts.Seq, cache: opts.Cache}
	err = blocks.Run(func() {
		d := c.HiddenSize
		x := b.Input("x", mlpackage.Float16, 1, 1, d)
		ctx := m.context(m.Input("ctx", 1, m.b, c.Features()))
		// the direct path: every row embed(anchor) + ctx_gain · ctx[a-1] + mask[row]
		last := m.LastRow(ctx, m.Input("last", 1, 1, m.b))
		last = m.Op("mul", map[string]any{"x": last, "y": m.F16s("ctx_gain", []int{1, 1, d}, m.Get("ctx_gain", d))}, last.Shape...)
		h := m.Op("add", map[string]any{"x": x, "y": last}, 1, 1, d)
		h = m.Op("add", map[string]any{"x": h, "y": m.F16s("offsets", []int{1, m.b, d}, m.Get("mask", m.b, d))}, 1, m.b, d)
		for i := range c.NumLayers {
			h = m.layer(i, h, ctx)
		}
		h = m.norm(h, "norm.weight", streamNorm)
		h = m.rowsAfterAnchor(h)
		y := m.LinearPadded(h, c.Head, "", vocab)
		ins, outs = m.Features(x, m.IdentityY(y))
	})
	return ins, outs, err
}

// Scales of the squares of the norms in fp16 (blocks.RMSNormScaled divides a norm's input by them
// before its squares), from the largest values of the float32 reference on LFM3-1.7B's own taps
// (tools/ref/ref_lfm3dflash.py --ranges, 40 blocks of Japanese prose and code): the taps of
// layers 2, 12 and 23 reach 4.5, 9.9 and 16, fc's output 27, the queries and keys before their
// norms 24, and the drafter's stream 580 (it is 0.28 at the block's start, whose squares stay
// above fp16's subnormals divided by 8).
const (
	tapNorm    = 4 // the taps, each normed without a weight
	streamNorm = 8 // n1, n2 and the final norm of the block's stream
	ctxNorm    = 4 // hidden_norm (fc's output)
	headNorm   = 4 // q_norm and k_norm
)

// norm is RMSNorm (w·x) over the last axis of x, divided by sq before its squares.
func (m *builder) norm(x *mlpackage.Var, name string, sq float64) *mlpackage.Var {
	return m.RMSNormScaled(x, name, m.Get(name, x.Shape[len(x.Shape)-1]), NormEps, sq)
}

// context is the target's taps ctx (1, rows, features) as context rows: each tap RMS normed
// without a weight, side by side, through fc and hidden_norm.
func (m *builder) context(ctx *mlpackage.Var) *mlpackage.Var {
	c := m.c
	n, t := len(c.TargetLayers), c.TargetHidden
	taps := m.Op("reshape", map[string]any{"x": ctx, "shape": m.B.Ints(1, int32(m.b), int32(n), int32(t))}, 1, m.b, n, t)
	taps = m.RMSNormScaled(taps, "", nil, TapEps, tapNorm)
	taps = m.Op("reshape", map[string]any{"x": taps, "shape": m.B.Ints(1, int32(m.b), int32(n*t))}, 1, m.b, n*t)
	return m.norm(m.Linear(taps, "fc.weight", "", c.HiddenSize), "hidden_norm.weight", ctxNorm)
}

// layer is decoder layer i on the block's rows h, its attention over the context rows ctx (as
// projected) and the ring: pre-norm attention and MLP, each added to the residual.
func (m *builder) layer(i int, h, ctx *mlpackage.Var) *mlpackage.Var {
	p := m.c.layer(i)
	o := m.attention(i, m.norm(h, p+"n1.weight", streamNorm), ctx)
	h = m.Op("add", map[string]any{"x": h, "y": o}, h.Shape...)
	o = m.SwiGLU(m.norm(h, p+"n2.weight", streamNorm), p+"gate.weight", p+"up.weight", p+"down.weight", m.c.IntermediateSize, m.c.HiddenSize, 1)
	return m.Op("add", map[string]any{"x": h, "y": o}, h.Shape...)
}

// heads is the projection x (1, rows, n*hd) as (1, n, rows, hd), each head normed (norm, w·x)
// and rotated by cos and sin (1, rows, 1, hd) when norm is given.
func (m *builder) heads(x *mlpackage.Var, n int, norm string, cos, sin *mlpackage.Var) *mlpackage.Var {
	x = m.SplitHeads(x, n, m.c.HeadDim)
	if norm != "" {
		x = m.ApplyRope(m.norm(x, norm, headNorm), cos, sin)
	}
	return m.ToHeads(x)
}

// attention is layer i's attention: the block's queries, keys and values from hn, the context
// rows' keys and values from ctx as it is (Layer.kv of drafter.py: k normed and rotated at the
// row's position), output for the ring, and the block's queries over the ring, the new context
// rows and the block, with mask.
func (m *builder) attention(i int, hn, ctx *mlpackage.Var) *mlpackage.Var {
	c := m.c
	p := c.layer(i)
	nh, nkv, hd := c.NumHeads, c.NumKVHeads, c.HeadDim
	rope := func(n string) *mlpackage.Var { return m.Input(n, 1, m.b, 1, hd) }
	cos, sin := rope("rope_cos"), rope("rope_sin")
	ccos, csin := rope("ctx_cos"), rope("ctx_sin")
	kc := m.heads(m.Linear(ctx, p+"k.weight", "", nkv*hd), nkv, p+"k_norm.weight", ccos, csin)
	vc := m.heads(m.Linear(ctx, p+"v.weight", "", nkv*hd), nkv, "", nil, nil)
	m.OutputKV(i, kc, vc)
	q := m.heads(m.Linear(hn, p+"q.weight", "", nh*hd), nh, p+"q_norm.weight", cos, sin)
	k := m.heads(m.Linear(hn, p+"k.weight", "", nkv*hd), nkv, p+"k_norm.weight", cos, sin)
	v := m.heads(m.Linear(hn, p+"v.weight", "", nkv*hd), nkv, "", nil, nil)
	keys := m.cache + 2*m.b
	cat := func(name string, new, blk *mlpackage.Var) *mlpackage.Var {
		ring := m.Input(name, 1, nkv, m.cache, hd)
		return m.Op("concat", map[string]any{"values": []*mlpackage.Var{ring, new, blk}, "axis": m.B.ScalarI32(2), "interleave": m.B.ScalarBool(false)}, 1, nkv, keys, hd)
	}
	ks, vs := cat(fmt.Sprintf("kv_k_%d", i), kc, k), cat(fmt.Sprintf("kv_v_%d", i), vc, v)
	o := m.SDPAGrouped(q, ks, vs, 1/math.Sqrt(float64(hd)), func() *mlpackage.Var { return m.Input("mask", 1, 1, m.b, keys) })
	return m.Linear(m.FromHeads(o), p+"o.weight", "", c.HiddenSize)
}

// rowsAfterAnchor is h's rows 1 to block-1: the drafts'.
func (m *builder) rowsAfterAnchor(h *mlpackage.Var) *mlpackage.Var {
	d := h.Shape[2]
	return m.Op("slice_by_index", map[string]any{"x": h, "begin": m.B.Ints(0, 1, 0), "end": m.B.Ints(1, int32(m.b), int32(d))}, 1, m.b-1, d)
}
