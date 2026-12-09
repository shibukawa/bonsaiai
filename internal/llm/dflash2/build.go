package dflash2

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
//   - x (1, block, hidden): the block's token embeddings (the target's): the anchor, then the
//     mask token
//   - ctx (1, block, features): the target's features of the context rows the call adds (valid
//     of them, StepInputs), which it projects into each layer's keys and values, outputs as
//     kv_k_N_new and kv_v_N_new (1, kv_heads, block, head_dim) for the host to write into the
//     ring kv_k_N, kv_v_N (1, kv_heads, cache, head_dim), and attends over with the ring's
//   - mask, rope_cos, rope_sin, ctx_cos, ctx_sin (StepInputs)
//
// and outputs y, the target's logits of the block's rows after the anchor (1, block-1, vocab, of
// opts.HeadRows when given), and sel (1, block-1, selector_rank), the candidate selector's
// projection of those rows' hidden states (Selector).
func (c *Config) BuildCached(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins, outs []mlpackage.Feature, err error) {
	if opts.Seq != c.Block() {
		return nil, nil, fmt.Errorf("dflash2: a call is a block of %d rows, not %d", c.Block(), opts.Seq)
	}
	if opts.Cache <= 0 || (c.Window() > 0 && opts.Cache < c.Window()) {
		return nil, nil, fmt.Errorf("dflash2: a ring of %d for a window of %d", opts.Cache, c.Window())
	}
	if opts.Start != 0 || opts.Layers != 0 || opts.Paged != 0 || opts.LastRow || opts.KVOnly || opts.Hidden {
		return nil, nil, fmt.Errorf("dflash2: the drafter is one program (no -start, -layers, -paged, -last-row, -kv-only, -hidden)")
	}
	vocab := c.VocabSize
	if len(opts.HeadRows) > 0 {
		w = llm.SelectRows(w, c.Head, opts.HeadRows)
		vocab = len(opts.HeadRows)
	}
	m := &builder{Graph: &blocks.Graph{Name: Arch.Name, B: b, W: w, Opts: opts}, c: c, b: opts.Seq, cache: opts.Cache}
	err = blocks.Run(func() {
		x := b.Input("x", mlpackage.Float16, 1, m.b, c.HiddenSize)
		ctx := m.context(m.Input("ctx", 1, m.b, c.Features()))
		h := m.Op("mul", map[string]any{"x": x, "y": m.B.ScalarF16(1 / resScale)}, x.Shape...)
		for i := range c.NumLayers {
			h = m.layer(i, h, x, ctx)
		}
		h = m.norm(h, "norm.weight", resScale, streamNorm)
		h = m.rowsAfterAnchor(h)
		m.Output(m.Linear(h, "candidate_selector.hidden_projection.weight", "", c.DFlash.SelectorRank), "sel")
		y := m.LinearPadded(h, c.Head, "", vocab)
		if c.DFlash.OutputMult != 1 {
			y = m.Op("mul", map[string]any{"x": y, "y": m.B.ScalarF16(float32(c.DFlash.OutputMult))}, y.Shape...)
		}
		ins, outs = m.Features(x, m.IdentityY(y))
	})
	return ins, outs, err
}

// context is the target's features ctx projected into the drafter's width (project_target_hidden:
// fc, then hidden_norm).
func (m *builder) context(ctx *mlpackage.Var) *mlpackage.Var {
	return m.norm(m.Linear(ctx, "fc.weight", "", m.c.HiddenSize), "hidden_norm.weight", 1, ctxNorm)
}

// The values in fp16. RadixArk's drafter for Qwen4-35B-A3B has a residual stream of 18 000 after
// its first attention and 128 000 at its end (the float32 reference on the model's own features),
// past fp16's largest (65 504); fc's output reaches 1 000 and the queries 440, whose squares
// overflow in a norm. So the stream is carried divided by resScale (the attention's and the MLP's
// outputs too: their last projections' weights divided), which the norms after it do not see but
// in their epsilon, and each norm takes its input divided by a power of 2 before the squares
// (blocks.RMSNormScaled). The embeddings (at most 0.04) are normed as they are: divided, their
// squares would be fp16 subnormals.
const (
	resScale   = 16.0 // the stream's divisor (a float: 1/resScale is not 0)
	streamNorm = 32   // the norms of the stream (divided): at most 8 000 / 32 = 250
	ctxNorm    = 16   // hidden_norm (fc's output)
	headNorm   = 8    // q_norm and k_norm
)

// norm is RMSNorm (w·x) over the last axis of x, which is the norm's input divided by in; x is
// divided by sq before its squares.
func (m *builder) norm(x *mlpackage.Var, name string, in, sq float64) *mlpackage.Var {
	return m.RMSNormScaled(x, name, m.Get(name, x.Shape[len(x.Shape)-1]), m.c.NormEps/(in*in), sq)
}

// layer is DFlashDecoderLayer i on the block's rows h (the stream divided by resScale), its
// attention over the context's rows ctx (projected) and the ring: pre-norm attention and MLP,
// each wrapped in a convolution across the block (DFlashGroupedConv), added to the residual. x
// are the embeddings, layer 0's stream as it is.
func (m *builder) layer(i int, h, x, ctx *mlpackage.Var) *mlpackage.Var {
	p := m.c.layer(i)
	var hn *mlpackage.Var
	if i == 0 {
		hn = m.norm(x, p+"input_layernorm.weight", 1, 1)
	} else {
		hn = m.norm(h, p+"input_layernorm.weight", resScale, streamNorm)
	}
	hn, coef := m.convPrepare(hn, p+"attention_conv.")
	o := m.convFinish(m.attention(i, hn, ctx), coef)
	h = m.Op("add", map[string]any{"x": h, "y": o}, h.Shape...)
	hn = m.norm(h, p+"post_attention_layernorm.weight", resScale, streamNorm)
	hn, coef = m.convPrepare(hn, p+"mlp_conv.")
	mp := p + "mlp."
	o = m.SwiGLU(hn, mp+"gate_proj.weight", mp+"up_proj.weight", mp+"down_proj.weight", m.c.IntermediateSize, m.c.HiddenSize, 1/resScale)
	o = m.convFinish(o, coef)
	return m.Op("add", map[string]any{"x": h, "y": o}, h.Shape...)
}

// heads is the projection x (1, rows, n*hd) as (1, n, rows, hd), each head normed (norm, w·x)
// and rotated by cos and sin (1, rows, 1, hd), neox style.
func (m *builder) heads(x *mlpackage.Var, n int, norm string, cos, sin *mlpackage.Var) *mlpackage.Var {
	hd := m.c.HeadDim
	x = m.SplitHeads(x, n, hd)
	if norm != "" {
		x = m.norm(x, norm, 1, headNorm)
		x = m.ApplyRope(x, cos, sin)
	}
	return m.ToHeads(x)
}

// attention is DFlashAttention of layer i: the block's queries, keys and values from hn, the
// context rows' keys and values from ctx (kv_proj_only: no norm before, the key normed and
// rotated at the row's position), output for the ring, and the block's queries over the ring,
// the context rows and the block, with mask.
func (m *builder) attention(i int, hn, ctx *mlpackage.Var) *mlpackage.Var {
	c := m.c
	a := c.layer(i) + "self_attn."
	nh, nkv, hd := c.NumHeads, c.NumKVHeads, c.HeadDim
	rope := func(n string) *mlpackage.Var { return m.Input(n, 1, m.b, 1, hd) }
	cos, sin := rope("rope_cos"), rope("rope_sin")
	ccos, csin := rope("ctx_cos"), rope("ctx_sin")
	kc := m.heads(m.Linear(ctx, a+"k_proj.weight", "", nkv*hd), nkv, a+"k_norm.weight", ccos, csin)
	vc := m.heads(m.Linear(ctx, a+"v_proj.weight", "", nkv*hd), nkv, "", nil, nil)
	m.OutputKV(i, kc, vc)
	q := m.heads(m.Linear(hn, a+"q_proj.weight", "", nh*hd), nh, a+"q_norm.weight", cos, sin)
	k := m.heads(m.Linear(hn, a+"k_proj.weight", "", nkv*hd), nkv, a+"k_norm.weight", cos, sin)
	v := m.heads(m.Linear(hn, a+"v_proj.weight", "", nkv*hd), nkv, "", nil, nil)
	keys := m.cache + 2*m.b
	cat := func(name string, new, blk *mlpackage.Var) *mlpackage.Var {
		ring := m.Input(name, 1, nkv, m.cache, hd)
		return m.Op("concat", map[string]any{"values": []*mlpackage.Var{ring, new, blk}, "axis": m.B.ScalarI32(2), "interleave": m.B.ScalarBool(false)}, 1, nkv, keys, hd)
	}
	ks, vs := cat(fmt.Sprintf("kv_k_%d", i), kc, k), cat(fmt.Sprintf("kv_v_%d", i), vc, v)
	mask := "mask"
	if c.full(i) {
		mask = "mask_full" // a full_attention layer's (Speculators')
	}
	o := m.SDPAGrouped(q, ks, vs, 1/math.Sqrt(float64(hd)), func() *mlpackage.Var { return m.Input(mask, 1, 1, m.b, keys) })
	return m.LinearS(m.FromHeads(o), a+"o_proj.weight", "", c.HiddenSize, 1/resScale)
}

// convPrepare is DFlashGroupedConv.prepare on x (1, block, hidden): the kernels of both sides from
// one projection of x (kernel_projection, a value a group of conv_group_size channels for each
// side and tap, added to base_kernel's per channel), x convolved with the input side's, and the
// output side's kernels for convFinish.
func (m *builder) convPrepare(x *mlpackage.Var, p string) (*mlpackage.Var, []*mlpackage.Var) {
	c := m.c
	d, k, g := c.HiddenSize, c.DFlash.ConvKernel, c.DFlash.ConvGroup
	groups := d / g
	proj := m.Linear(x, p+"kernel_projection.weight", "", 2*k*groups)
	// each group's value over its channels: (1, b, 2k·groups) -> (1, b, 2k·groups, g) -> (1, b, 2k·d)
	e := m.Op("reshape", map[string]any{"x": proj, "shape": m.B.Ints(1, int32(m.b), int32(2*k*groups), 1)}, 1, m.b, 2*k*groups, 1)
	e = m.Op("tile", map[string]any{"x": e, "reps": m.B.Ints(1, 1, 1, int32(g))}, 1, m.b, 2*k*groups, g)
	e = m.Op("reshape", map[string]any{"x": e, "shape": m.B.Ints(1, int32(m.b), int32(2*k*d))}, 1, m.b, 2*k*d)
	base := m.Get(p+"base_kernel", 2, k, d)
	e = m.Op("add", map[string]any{"x": e, "y": m.F16s(p+"base_kernel", []int{1, 1, 2 * k * d}, base)}, e.Shape...)
	coef := make([]*mlpackage.Var, 2*k)
	for i := range coef {
		coef[i] = m.slice(e, i*d, (i+1)*d)
	}
	return m.convolve(x, coef[:k]), coef[k:]
}

// convFinish is DFlashGroupedConv.finish: x convolved with the output side's kernels.
func (m *builder) convFinish(x *mlpackage.Var, coef []*mlpackage.Var) *mlpackage.Var {
	return m.convolve(x, coef)
}

// convolve is x (1, block, hidden) convolved across the block's rows: row t is the sum over the
// taps a of coef[a]'s row t times x's row t-a (none before the block's first).
func (m *builder) convolve(x *mlpackage.Var, coef []*mlpackage.Var) *mlpackage.Var {
	out := m.Op("mul", map[string]any{"x": coef[0], "y": x}, x.Shape...)
	d := x.Shape[2]
	for a := 1; a < len(coef); a++ {
		head := m.Op("slice_by_index", map[string]any{"x": x, "begin": m.B.Ints(0, 0, 0), "end": m.B.Ints(1, int32(m.b-a), int32(d))}, 1, m.b-a, d)
		shifted := m.Op("concat", map[string]any{"values": []*mlpackage.Var{m.F16s(fmt.Sprintf("conv_zeros_%d", a), []int{1, a, d}, make([]float32, a*d)), head}, "axis": m.B.ScalarI32(1), "interleave": m.B.ScalarBool(false)}, x.Shape...)
		t := m.Op("mul", map[string]any{"x": coef[a], "y": shifted}, x.Shape...)
		out = m.Op("add", map[string]any{"x": out, "y": t}, x.Shape...)
	}
	return out
}

// slice is x's last axis [from, to).
func (m *builder) slice(x *mlpackage.Var, from, to int) *mlpackage.Var {
	n := len(x.Shape)
	begin, end := make([]int32, n), make([]int32, n)
	bm, em := make([]bool, n), make([]bool, n)
	for i := range x.Shape {
		end[i] = int32(x.Shape[i])
		bm[i], em[i] = true, true
	}
	bm[n-1], em[n-1] = false, false
	begin[n-1], end[n-1] = int32(from), int32(to)
	shape := append(append([]int{}, x.Shape[:n-1]...), to-from)
	return m.Op("slice_by_index", map[string]any{"x": x, "begin": m.B.Ints(begin...), "end": m.B.Ints(end...), "begin_mask": m.Bools(bm...), "end_mask": m.Bools(em...)}, shape...)
}

// rowsAfterAnchor is h's rows 1 to block-1: the drafts' (_draft_rows).
func (m *builder) rowsAfterAnchor(h *mlpackage.Var) *mlpackage.Var {
	d := h.Shape[2]
	return m.Op("slice_by_index", map[string]any{"x": h, "begin": m.B.Ints(0, 1, 0), "end": m.B.Ints(1, int32(m.b), int32(d))}, 1, m.b-1, d)
}
