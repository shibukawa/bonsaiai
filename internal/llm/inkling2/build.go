package inkling2

import (
	"fmt"
	"maps"
	"math"
	"slices"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// The values a layer takes from earlier layers besides the hidden state entering it are named
// so that a part takes them from the part that made them (internal/llm/chain) and the check from
// the reference (check.Ref.Extra):
//
//   - blk_V, the hidden state entering layer V that starts a block: a block state of the layers
//     after it (blocksOf)
//   - loop_P, the output of pass P of the loop: the messages of pass P+1 (messageBank)
func blockName(v int) string { return fmt.Sprintf("blk_%d", v) }
func loopName(p int) string  { return fmt.Sprintf("loop_%d", p) }

type builder struct {
	*blocks.Graph
	cfg    *Config
	opts   llm.Options
	seq, d int

	// vals are the named values (blockName, loopName) the program computes, which a later part
	// takes as inputs; a value the program needs and does not compute is an input
	vals map[string]*mlpackage.Var
	// consts are the constants held once in the program by name: the passes of a layer share them
	consts map[string]*mlpackage.Var
}

// Build writes a part of the model into b and returns its inputs and outputs, x and y first. The
// model is cut at every layer's router (llm.Routed, llm.PlanRouted):
//
//   - the first part (opts.Layers llm.NoLayers) takes x, the token embeddings (1, seq, hidden), the
//     rows of the table as they are, and runs layer 0 up to its router
//   - the part of layer v (opts.Start v, opts.Layers 1) takes x, the residual layer v's experts are
//     added to, and moe_o_v, the experts' weighted output (1, seq, hidden), finishes layer v and
//     runs layer v+1 up to its router, or the final norm and the output layer after the last
//     layer (or with opts.NoHead, outputs the last layer's output)
//
// A part that runs a layer up to its router outputs moe_x_V, the input of the router and the
// experts, and moe_logits_V, the router's logits, and its y is the layer's residual. The values
// a layer needs from earlier layers (blockName, loopName) are inputs of a part that does not
// compute them, and outputs of the part that does.
//
// With opts.Cache, each layer (of Layers: each pass its own) keeps its keys and values (kv_k_V,
// kv_v_V: a ring of the window for a sliding window layer, Cache positions for a full attention
// one) and the windows of its four short convolutions (win_k_V, win_v_V on the keys' and values'
// projections, win_a_V on the attention's output, win_m_V on the experts'), as llm.Cached
// describes; StepInputs gives the masks (mask_sliding, mask_full), the distances of the cached
// keys (rel_sliding, rel_full), the queries' log scales (log_scale) and step_window.
func Build(b *mlpackage.Builder, cfg *Config, w llm.Weights, opts llm.Options) (ins, outs []mlpackage.Feature, err error) {
	if err := cfg.check(); err != nil {
		return nil, nil, fmt.Errorf("inkling2: %w", err)
	}
	if opts.Seq <= 0 || opts.Seq > maxShapeDimension {
		return nil, nil, fmt.Errorf("inkling2: sequence length %d", opts.Seq)
	}
	if opts.Paged > 0 {
		return nil, nil, fmt.Errorf("inkling2: the attention's relative position bias and sinks are the program's: it is not split at its attention (Paged)")
	}
	if opts.Cache < 0 || opts.Cache+opts.Seq > llm.NeuralEngineMaxDim {
		return nil, nil, fmt.Errorf("inkling2: a KV cache of %d and %d tokens a step are over the Neural Engine's dimension limit %d", opts.Cache, opts.Seq, llm.NeuralEngineMaxDim)
	}
	if opts.LastRow && opts.Cache <= 0 {
		return nil, nil, fmt.Errorf("inkling2: the logits of the last row alone (LastRow) are of a program with a KV cache")
	}
	if opts.Group == 0 {
		opts.Group = 16
	}
	if opts.Format == "" {
		opts.Format = Arch.Format
	}
	n := cfg.Layers()
	first := opts.Layers == llm.NoLayers
	switch {
	case first && opts.Start != 0:
		return nil, nil, fmt.Errorf("inkling2: a part of no layers is the first part, layer 0 up to its router")
	case !first && (opts.Start < 0 || opts.Start >= n):
		return nil, nil, fmt.Errorf("inkling2: no layer %d of %d", opts.Start, n)
	case !first && opts.Layers != 1:
		return nil, nil, fmt.Errorf("inkling2: a part is one layer's step from its experts (opts.Layers 1, llm.PlanRouted), not %d layers", opts.Layers)
	}
	m := &builder{Graph: &blocks.Graph{Name: "inkling2", B: b, W: w, Opts: opts}, cfg: cfg, opts: opts, seq: opts.Seq, d: cfg.HiddenSize,
		vals: map[string]*mlpackage.Var{}, consts: map[string]*mlpackage.Var{}}
	err = blocks.Run(func() {
		x := b.Input("x", mlpackage.Float16, 1, m.seq, m.d)
		var y *mlpackage.Var
		if first {
			h := m.norm(x, prefix+"embed_norm.weight", 1)
			m.vals[blockName(0)] = h
			y = m.IdentityY(m.layerHead(0, h))
		} else {
			v := opts.Start
			out := m.layerTail(v, x, m.Input(fmt.Sprintf("moe_o_%d", v), 1, m.seq, m.d))
			switch next := v + 1; {
			case next == n && opts.NoHead:
				y = m.IdentityY(out)
			case next == n:
				y = m.head(out)
			default:
				y = m.IdentityY(m.layerHead(next, m.enter(next, out)))
			}
		}
		for _, name := range slices.Sorted(maps.Keys(m.vals)) {
			if !m.isInput(name) {
				m.Output(m.vals[name], name)
			}
		}
		ins, outs = m.Features(x, y)
	})
	return ins, outs, err
}

// isInput reports whether the program takes the named value as an input.
func (m *builder) isInput(name string) bool { return m.vals[name] != nil && m.vals[name].Name == name }

// val is a named value: computed by the program, or else an input.
func (m *builder) val(name string) *mlpackage.Var {
	if v, ok := m.vals[name]; ok {
		return v
	}
	v := m.Input(name, 1, m.seq, m.d)
	m.vals[name] = v
	return v
}

// enter is the hidden state entering layer v, given the output of the layer before it: that
// output, but for the first layer of a pass after the first, which takes what entered the loop
// (the first pass's first block), the output being the pass before's (loopName).
func (m *builder) enter(v int, out *mlpackage.Var) *mlpackage.Var {
	c := m.cfg
	if p := c.pass(v); p > 0 && v == c.passStart(p) {
		m.vals[loopName(p-1)] = out
		return m.val(blockName(c.LoopStart))
	}
	if c.startsBlock(v) {
		m.vals[blockName(v)] = out
	}
	return out
}

// head is Inkling2LoopTextModel's end and the output layer: the final attention residual over the
// blocks and the last layer's output, the norm and unembed, its rows past the unpadded vocabulary
// cut off. The logits' soft cap is left to the host (HostSoftcap).
func (m *builder) head(out *mlpackage.Var) *mlpackage.Var {
	c := m.cfg
	h := m.attnRes(m.blockVals(c.Layers()), out, prefix+"attn_res.output_query", 1)[0]
	if m.opts.LastRow {
		h = m.LastRow(h, m.Input("last", 1, 1, m.seq))
	}
	h = m.norm(h, prefix+"norm.weight", 1)
	logits := m.Linear(h, c.Head(), "", c.VocabSize)
	if c.UnpaddedVocab < c.VocabSize {
		logits = m.slice(logits, 2, 0, c.UnpaddedVocab)
	}
	// the soft cap is the host's (HostSoftcap): with its tanh over the 200058 logits Core AI put
	// the whole part on the GPU on an M3
	return m.IdentityY(logits)
}

// blockVals are the block states entering layer v.
func (m *builder) blockVals(v int) []*mlpackage.Var {
	var out []*mlpackage.Var
	for _, b := range m.cfg.blocksOf(v) {
		out = append(out, m.val(blockName(b)))
	}
	return out
}

// layerHead is decoder layer v up to its router, from h, the hidden state entering it: the
// attention input, the messages of a pass after the first, the attention and its convolution,
// the residual and the MLP input with its norm. It outputs moe_x_v and moe_logits_v and returns
// the residual the MLP's output is added to (Inkling2Loop*DecoderLayer.forward).
func (m *builder) layerHead(v int, h *mlpackage.Var) *mlpackage.Var {
	c := m.cfg
	l := c.WeightLayer(v)
	p := layerPrefix(l)
	blocks := m.blockVals(v)
	var msgs []*mlpackage.Var // query, key, value and MLP messages of a pass after the first
	if pass := c.pass(v); pass > 0 {
		msgs = m.messages(v, pass)
	}
	var qIn, kIn, vIn *mlpackage.Var
	if c.isSliding(l) {
		a := h
		if l > 0 {
			a = m.attnRes(blocks, h, c.attnQueryName(l), 1)[0]
		}
		if msgs == nil {
			qIn = m.norm(a, p+"attn_norm.weight", 1)
			kIn, vIn = qIn, qIn
		} else {
			qIn = m.norm(m.messageGate(a, msgs[0], p+"controllers.attn."), p+"attn_norm.weight", 1)
			kIn = m.norm(m.messageGate(a, msgs[1], p+"controllers.k."), p+"attn_norm.weight", 1)
			vIn = m.norm(m.messageGate(a, msgs[2], p+"controllers.v."), p+"attn_norm.weight", 1)
		}
	} else {
		qa, ka, va := h, h, h
		if l > 0 {
			in := m.attnRes(blocks, h, c.attnQueryName(l), 3)
			qa, ka, va = in[0], in[1], in[2]
		}
		if msgs != nil {
			qa = m.messageGate(qa, msgs[0], p+"controllers.attn.")
			ka = m.messageGate(ka, msgs[1], p+"controllers.k.")
			va = m.messageGate(va, msgs[2], p+"controllers.v.")
		}
		qIn = m.norm(qa, p+"q_input_norm.weight", 1)
		kIn = m.norm(ka, p+"k_input_norm.weight", 1)
		vIn = m.norm(va, p+"v_input_norm.weight", 1)
	}
	a := m.shortConv(m.attention(v, qIn, kIn, vIn), p+"attn_sconv.weight", fmt.Sprintf("a_%d", v))
	residual := a
	mlpBlocks := blocks
	if c.startsBlock(v) {
		mlpBlocks = append(append([]*mlpackage.Var(nil), blocks...), h) // the layer's input kept as a block
	} else {
		residual = m.add(h, a)
	}
	f := m.attnRes(mlpBlocks, residual, fmt.Sprintf("%sattn_res.mlp_queries.%d", prefix, l), 1)[0]
	if msgs != nil {
		f = m.messageGate(f, msgs[3], p+"controllers.mlp.")
	}
	f = m.norm(f, p+"mlp_norm.weight", 1)
	m.EmitMoERouter(v, f, p+"mlp.gate.weight", "", c.NumExperts)
	return residual
}

// layerTail is the end of decoder layer v: the experts' output moeO through post_mlp_convolution,
// added to the residual.
func (m *builder) layerTail(v int, residual, moeO *mlpackage.Var) *mlpackage.Var {
	return m.add(residual, m.shortConv(moeO, layerPrefix(m.cfg.WeightLayer(v))+"mlp_sconv.weight", fmt.Sprintf("m_%d", v)))
}

// messages are Inkling2LoopMessageAttentionResidual's for layer v of pass p > 0: the query, key,
// value and MLP messages, attention residuals over the pass before's bank (its last block state
// and its output) with the layer's four queries.
func (m *builder) messages(v, p int) []*mlpackage.Var {
	c := m.cfg
	bankBlocks, bankPass := c.messageBank(p)
	var bank []*mlpackage.Var
	for _, b := range bankBlocks {
		bank = append(bank, m.val(blockName(b)))
	}
	name := fmt.Sprintf("%smessage_queries.%d", prefix, c.WeightLayer(v)-c.LoopStart)
	q, ok := m.consts[name]
	if !ok {
		q = m.F16s(name, []int{4, m.d}, c.messageQueries(m.Get, c.WeightLayer(v)-c.LoopStart))
		m.consts[name] = q
	}
	return m.attnResWith(bank, m.val(loopName(bankPass)), q)
}

// messageQueries are the four queries of loop layer i's messages (query, key, value, MLP), from
// the checkpoint's two lists: middle_cycle_cross_pass_queries holds each loop layer's query and
// MLP queries, middle_cycle_cross_pass_kv_queries its key and value ones
// (Inkling2LoopMergeMessageQueries).
func (c *Config) messageQueries(get func(string, ...int) []float32, i int) []float32 {
	d := c.HiddenSize
	qm := get(prefix+"middle_cycle_cross_pass_queries", 2*c.loopLayers(), d)
	kv := get(prefix+"middle_cycle_cross_pass_kv_queries", 2*c.loopLayers(), d)
	out := make([]float32, 0, 4*d)
	out = append(out, qm[2*i*d:(2*i+1)*d]...)
	out = append(out, kv[2*i*d:(2*i+2)*d]...)
	return append(out, qm[(2*i+1)*d:(2*i+2)*d]...)
}

// attnRes is Inkling2LoopBlockAttentionResidual with the named queries (n of them, n × hidden):
// over the block states and h, each normalized (an RMS norm without a weight), the softmax of the
// queries' scaled dot products with them weighs them; one output (1, seq, hidden) a query.
func (m *builder) attnRes(states []*mlpackage.Var, h *mlpackage.Var, query string, n int) []*mlpackage.Var {
	q, ok := m.consts[query]
	if !ok {
		shape := []int{m.d}
		if n > 1 {
			shape = []int{n, m.d}
		}
		q = m.F16s(query, []int{n, m.d}, m.Get(query, shape...))
		m.consts[query] = q
	}
	return m.attnResWith(states, h, q)
}

// attnResWith is attnRes with the queries q (n, hidden) given.
func (m *builder) attnResWith(states []*mlpackage.Var, h, q *mlpackage.Var) []*mlpackage.Var {
	s, d, nq := m.seq, m.d, q.Shape[0]
	all := append(append([]*mlpackage.Var(nil), states...), h)
	k := len(all)
	rows := make([]*mlpackage.Var, k)
	for i, v := range all {
		rows[i] = m.reshape(v, 1, s, 1, d)
	}
	stack := rows[0]
	if k > 1 {
		stack = m.Op("concat", map[string]any{"values": rows, "axis": m.B.ScalarI32(2), "interleave": m.B.ScalarBool(false)}, 1, s, k, d)
	}
	normed := m.maxAbsNorm(stack, 1e-6)
	scores := m.Op("linear", map[string]any{"x": normed, "weight": q}, 1, s, k, nq)
	scores = m.scale(scores, 1/math.Sqrt(float64(d)))
	probs := m.Op("softmax", map[string]any{"x": scores, "axis": m.B.ScalarI32(2)}, 1, s, k, nq)
	o := m.Op("matmul", map[string]any{"x": probs, "y": normed, "transpose_x": m.B.ScalarBool(true), "transpose_y": m.B.ScalarBool(false)}, 1, s, nq, d)
	out := make([]*mlpackage.Var, nq)
	for i := range out {
		out[i] = m.reshape(m.slice(o, 2, i, i+1), 1, s, d)
	}
	return out
}

// messageGate is Inkling2LoopMessageGate (the checkpoint's controllers): (1 - forget) h + gain
// msg, forget and gain the tanh of rank-r projections of the normalized h and msg side by side.
func (m *builder) messageGate(h, msg *mlpackage.Var, p string) *mlpackage.Var {
	c := m.cfg
	s, d := m.seq, m.d
	both := m.Op("concat", map[string]any{"values": []*mlpackage.Var{m.unitNorm(h, c.NormEps, residualScale), m.unitNorm(msg, c.NormEps, residualScale)},
		"axis": m.B.ScalarI32(2), "interleave": m.B.ScalarBool(false)}, 1, s, 2*d)
	r := m.F16Linear(both, p+"down_weight", "", c.GateRank)
	forget := m.tanh(m.F16Linear(r, p+"forget_weight", "", d))
	gain := m.tanh(m.F16Linear(r, p+"gain_weight", "", d))
	keep := m.Op("sub", map[string]any{"x": m.B.ScalarF16(1), "y": forget}, h.Shape...)
	return m.add(m.mul(keep, h), m.mul(gain, msg))
}

// attention is Inkling2LoopSlidingAttention or Inkling2LoopFullAttention of layer v on the normed
// inputs of its queries (hq: also of the relative position bias, the sinks and the output gate),
// keys and values. With a cache, the step's keys and values follow the layer's cached ones.
func (m *builder) attention(v int, hq, hk, hv *mlpackage.Var) *mlpackage.Var {
	c := m.cfg
	l := c.WeightLayer(v)
	a := layerPrefix(l) + "attn."
	nh, nkv, hd, s := c.NumHeads, c.NumKVHeads, c.HeadDim, m.seq
	sliding := c.isSliding(l)

	q := m.reshape(m.Linear(hq, a+"wq_du.weight", "", nh*hd), 1, s, nh, hd)
	q = m.l2Clip(m.mul(q, m.headScale(a+"q_l2_clip.scale", nh, hd)), c.QKClip)
	if !sliding {
		q = m.posScale(q)
	}
	q = m.heads(q)

	var k, vv *mlpackage.Var
	if sliding {
		k = m.shortConv(m.Linear(hk, a+"wk_dv.weight", "", nkv*hd), a+"k_sconv.weight", fmt.Sprintf("k_%d", v))
		vv = m.shortConv(m.Linear(hv, a+"wv_dv.weight", "", nkv*hd), a+"v_sconv.weight", fmt.Sprintf("v_%d", v))
	} else {
		k = m.dynamicConv(m.Linear(hk, a+"wk_dv.weight", "", nkv*hd), hk, a+"k_sconv.", fmt.Sprintf("k_%d", v))
		vv = m.dynamicConv(m.Linear(hv, a+"wv_dv.weight", "", nkv*hd), hv, a+"v_sconv.", fmt.Sprintf("v_%d", v))
	}
	k = m.heads(m.l2Clip(m.reshape(k, 1, s, nkv, hd), c.QKClip))
	vv = m.heads(m.unitNorm(m.reshape(vv, 1, s, nkv, hd), c.NormEps, 1))

	r := m.reshape(m.Linear(hq, a+"wr_du.weight", "", nh*c.DRel), 1, s, nh, c.DRel)
	r = m.l2Clip(m.mul(r, m.headScale(a+"rel_l2_clip.scale", nh, c.DRel)), c.RelClip)
	if !sliding {
		r = m.posScale(r)
	}
	r = m.heads(r)
	sinks := m.heads(m.reshape(m.F16Linear(hq, a+"attn_sink_proj.weight", "", nh), 1, s, nh, 1))

	window, kind := 0, "full"
	if sliding {
		window, kind = c.SlidingWindow, "sliding"
	}
	extent := c.relExtent(l)
	bias := m.relBias(r, a+"rel_logits_proj.proj", extent) // of the step's keys
	if t := m.opts.Cache; t <= 0 {
		bias = m.add(bias, m.mask(window))
	} else {
		m.Output(k, fmt.Sprintf("kv_k_%d_new", v))
		m.Output(vv, fmt.Sprintf("kv_v_%d_new", v))
		n := c.cacheLen(l, t)
		cat := func(name string, x *mlpackage.Var) *mlpackage.Var {
			in := m.Input(name, 1, nkv, n, hd)
			return m.Op("concat", map[string]any{"values": []*mlpackage.Var{in, x}, "axis": m.B.ScalarI32(2), "interleave": m.B.ScalarBool(false)}, 1, nkv, n+s, hd)
		}
		k, vv = cat(fmt.Sprintf("kv_k_%d", v), k), cat(fmt.Sprintf("kv_v_%d", v), vv)
		cached := m.cachedBias(r, a+"rel_logits_proj.proj", extent, "rel_"+kind, n)
		bias = m.add(m.Op("concat", map[string]any{"values": []*mlpackage.Var{cached, bias}, "axis": m.B.ScalarI32(3), "interleave": m.B.ScalarBool(false)}, 1, nh, s, n+s),
			m.Input("mask_"+kind, 1, 1, s, n+s))
	}
	o := m.sdpa(q, k, vv, bias, sinks, 1/math.Sqrt(float64(hd)))
	o = m.reshape(m.Op("transpose", map[string]any{"x": o, "perm": m.B.Ints(0, 2, 1, 3)}, 1, s, nh, hd), 1, s, nh*hd)
	gate := m.Sigmoid(m.Linear(hq, a+"gate_attn.weight", "", nh*hd))
	return m.Linear(m.mul(o, gate), a+"wo_ud.weight", "", m.d)
}

// sdpa is eager_attention_forward with sinks: the scaled scores of q (1, heads, seq, head_dim)
// against k (1, kv heads, keys, head_dim) plus bias (1, heads, seq, keys), with one more logit
// per query, sinks (1, heads, seq, 1), whose probability is dropped; query head j reads kv head
// j / (heads / kv heads) (repeat_kv).
func (m *builder) sdpa(q, k, v, bias, sinks *mlpackage.Var, scale float64) *mlpackage.Var {
	nh, s, hd := q.Shape[1], q.Shape[2], q.Shape[3]
	nkv, sk := k.Shape[1], k.Shape[2]
	rep := nh / nkv
	qg := m.reshape(q, 1, nkv, rep*s, hd)
	scores := m.Op("matmul", map[string]any{"x": qg, "y": k, "transpose_x": m.B.ScalarBool(false), "transpose_y": m.B.ScalarBool(true)}, 1, nkv, rep*s, sk)
	scores = m.reshape(m.scale(scores, scale), 1, nh, s, sk)
	scores = m.add(scores, bias)
	all := m.Op("concat", map[string]any{"values": []*mlpackage.Var{scores, sinks}, "axis": m.B.ScalarI32(3), "interleave": m.B.ScalarBool(false)}, 1, nh, s, sk+1)
	probs := m.slice(m.Op("softmax", map[string]any{"x": all, "axis": m.B.ScalarI32(-1)}, 1, nh, s, sk+1), 3, 0, sk)
	o := m.Op("matmul", map[string]any{"x": m.reshape(probs, 1, nkv, rep*s, sk), "y": v, "transpose_x": m.B.ScalarBool(false), "transpose_y": m.B.ScalarBool(false)}, 1, nkv, rep*s, hd)
	return m.reshape(o, 1, nh, s, hd)
}

// mask is the additive causal mask (1, 1, seq, seq), within window positions when not 0.
func (m *builder) mask(window int) *mlpackage.Var {
	name := fmt.Sprintf("mask_%d", window)
	if v, ok := m.consts[name]; ok {
		return v
	}
	v := m.CausalMask(name, m.seq, window)
	m.consts[name] = v
	return v
}

// relBias is Inkling2LoopRelativePositionBias's bias (1, heads, seq, seq) from the relative
// states r (1, heads, seq, d_rel): query t's bias for key j is r_t · proj[:, t-j] for a distance
// t-j in [0, extent), else 0. r times proj's columns of the distances up to seq-1, reversed, gives
// row t the bias of key j at column e-1+j-t (e of those distances); padded with seq zero columns
// and read with rows one shorter (the relative shift of Transformer-XL), row t starts at column
// e-1-t: the key j at j. Distances of extent and more, and keys after the query, read zeros.
func (m *builder) relBias(r *mlpackage.Var, name string, extent int) *mlpackage.Var {
	c := m.cfg
	nh, s := r.Shape[1], r.Shape[2]
	e := min(extent, s)
	key := fmt.Sprintf("%s.rev%d", name, e)
	proj, ok := m.consts[key]
	if !ok {
		all := m.Get(name, c.DRel, extent)
		rev := make([]float32, e*c.DRel) // (e, d_rel): row k is distance e-1-k
		for k := 0; k < e; k++ {
			for i := 0; i < c.DRel; i++ {
				rev[k*c.DRel+i] = all[i*extent+e-1-k]
			}
		}
		proj = m.F16s(key, []int{e, c.DRel}, rev)
		m.consts[key] = proj
	}
	x := m.Op("linear", map[string]any{"x": r, "weight": proj}, 1, nh, s, e)
	return m.skew(x, s, e-1, -1) // query t, key u: distance t-u, column e-1-(t-u)
}

// skewLimit is the size of a dimension from which the Neural Engine does not run an operation
// (a variable for the tests to make skew's groups small).
var skewLimit = 16384

// skew is out (1, heads, seq, n) of x (1, heads, seq, cols): out[t, j] = x[t, j+a+b·t] (b ±1),
// zero where that is outside x. Rows are shifted by reading them flattened with rows one longer
// or shorter, in groups of rows whose flattening is under skewLimit: one flattening of all 128
// rows of a prompt step would be 128 × 1152 for the cached keys and the Neural Engine would
// leave the whole part to the GPU.
func (m *builder) skew(x *mlpackage.Var, n, a, b int) *mlpackage.Var {
	nh, s, cols := x.Shape[1], x.Shape[2], x.Shape[3]
	cat := func(axis int, vs ...*mlpackage.Var) *mlpackage.Var {
		if len(vs) == 1 {
			return vs[0]
		}
		shape := append([]int(nil), vs[0].Shape...)
		shape[axis] = 0
		for _, v := range vs {
			shape[axis] += v.Shape[axis]
		}
		return m.Op("concat", map[string]any{"values": vs, "axis": m.B.ScalarI32(int32(axis)), "interleave": m.B.ScalarBool(false)}, shape...)
	}
	lo, hi := a+min(0, b*(s-1)), n-1+a+max(0, b*(s-1)) // the columns read
	left, right := max(0, -lo), max(0, hi-(cols-1))
	var parts []*mlpackage.Var
	if left > 0 {
		parts = append(parts, m.zeros(1, nh, s, left))
	}
	parts = append(parts, x)
	if right > 0 {
		parts = append(parts, m.zeros(1, nh, s, right))
	}
	x = cat(3, parts...)
	if s == 1 {
		return m.slice(x, 3, a+left, a+left+n)
	}
	g := s // rows a group: g × (n+g) under skewLimit
	for g*(n+g) >= skewLimit {
		g--
	}
	var groups []*mlpackage.Var
	for t0 := 0; t0 < s; t0 += g {
		k := min(g, s-t0)
		w := n + k - 1 // the columns the group's rows read
		c0 := a + t0 + left
		if b < 0 {
			c0 = a - (t0 + k - 1) + left
		}
		y := m.slice(m.slice(x, 2, t0, t0+k), 3, c0, c0+w)
		y = m.reshape(y, 1, nh, k*w)
		if b > 0 { // out[i, j] = y[i, i+j]: rows one longer
			y = cat(2, y, m.zeros(1, nh, k))
			y = m.reshape(y, 1, nh, k, w+1)
		} else { // out[i, j] = y[i, j+k-1-i]: rows one shorter from column k-1
			y = m.slice(y, 2, k-1, k-1+k*(w-1))
			y = m.reshape(y, 1, nh, k, w-1)
		}
		groups = append(groups, m.slice(y, 3, 0, n))
	}
	return cat(2, groups...)
}

// cachedBias is the relative position bias of the queries' relative states r (1, heads, seq, d_rel)
// for the keys cached in keys slots, from the host's distances named dist (StepInputs): one
// one-hot (dist, Config.blockedDistances) or the two blocks of it that can be other than zero.
//
// one-hot: // for the cached keys (1, heads, seq, keys): dist (1, 1, extent, keys), one-hot, has a 1 at row
// δ of a key δ positions before the step's first token (StepInputs); query t is t positions
// later, so its bias is r_t · proj[:, t+δ]: r times proj is skewed to that (row t shifted left by
// t, columns past extent zero) and times dist.
func (m *builder) cachedBias(r *mlpackage.Var, name string, extent int, dist string, keys int) *mlpackage.Var {
	c := m.cfg
	nh, s := r.Shape[1], r.Shape[2]
	key := name + ".T"
	proj, ok := m.consts[key]
	if !ok {
		all := m.Get(name, c.DRel, extent)
		t := make([]float32, extent*c.DRel) // (extent, d_rel)
		for k := 0; k < extent; k++ {
			for i := 0; i < c.DRel; i++ {
				t[k*c.DRel+i] = all[i*extent+k]
			}
		}
		proj = m.F16s(key, []int{extent, c.DRel}, t)
		m.consts[key] = proj
	}
	x := m.Op("linear", map[string]any{"x": r, "weight": proj}, 1, nh, s, extent)
	if s > 1 {
		x = m.skew(x, extent, 0, 1) // row t shifted left by t
	}
	x = m.reshape(x, 1, 1, nh*s, extent)
	mm := func(y *mlpackage.Var, n int) *mlpackage.Var {
		return m.Op("matmul", map[string]any{"x": x, "y": y, "transpose_x": m.B.ScalarBool(false), "transpose_y": m.B.ScalarBool(false)}, 1, 1, nh*s, n)
	}
	if !blockedDistances(keys, extent) {
		return m.reshape(mm(m.Input(dist, 1, 1, extent, keys), keys), 1, nh, s, keys)
	}
	// the keys in blocks of extent slots: those under extent positions before the step are in the
	// block of the slot before it (dist_a, with dist_c the one-hot of that block) and the one
	// before (dist_b, dist_p); every other block's bias is 0
	nb := keys / extent
	block := func(oneHot, sel string) *mlpackage.Var {
		y := m.reshape(mm(m.Input(dist+"_"+oneHot, 1, 1, extent, extent), extent), 1, nh*s, 1, extent)
		return m.mul(y, m.Input(dist+"_"+sel, 1, 1, nb, 1))
	}
	sum := m.add(block("a", "c"), block("b", "p")) // (1, heads × seq, blocks, extent)
	return m.reshape(sum, 1, nh, s, keys)
}

// blockedDistances reports whether a cache of keys slots takes its relative distances in two
// blocks of extent (cachedBias): a multiple of extent, more than one block. Inkling-2-Mini's full
// attention layers' cache of 8192 then reads 2 × 1024 × 1024 one-hot values a step, not 1024 ×
// 8192 (33.5 MB of float32 the host made and 16.8 MB of fp16 each of the 8 layers read).
func blockedDistances(keys, extent int) bool { return keys > extent && keys%extent == 0 }

// shortConv is Inkling2LoopShortConvolution on x (1, seq, channels): the causal depthwise
// convolution of the named weight (channels, 1, taps), its last tap on the token itself, added
// to x and divided by sqrt(taps + 1). win names its window of the rows before the step (win_WIN).
func (m *builder) shortConv(x *mlpackage.Var, name, win string) *mlpackage.Var {
	s, ch, k := m.seq, x.Shape[2], m.cfg.ConvKernel
	w := m.Get(name, ch, 1, k)
	ext := m.window(x, win)
	sum := x
	for j := 0; j < k; j++ {
		tap := make([]float32, ch)
		for i := range tap {
			tap[i] = w[i*k+j]
		}
		sum = m.add(sum, m.mul(m.slice(ext, 1, j, j+s), m.F16s(fmt.Sprintf("%s.%d", name, j), []int{1, 1, ch}, tap)))
	}
	return m.scale(sum, 1/math.Sqrt(float64(k+1)))
}

// dynamicConv is Inkling2LoopDynamicShortConvolution on x (1, seq, kv heads × head_dim): the
// causal convolution whose tap for the token lag steps back is static_w[lag] plus, shared by a
// head's channels, weight_proj of in (the token's own input of the projection), added to x and
// divided by sqrt(2 taps + 1). win names its window (shortConv).
func (m *builder) dynamicConv(x, in *mlpackage.Var, p, win string) *mlpackage.Var {
	c := m.cfg
	s, ch, k, nkv := m.seq, x.Shape[2], c.ConvKernel, c.NumKVHeads
	hd := ch / nkv
	static := m.Get(p+"static_w", k, ch)
	dyn := m.reshape(m.F16Linear(in, p+"weight_proj", "", nkv*k), 1, s, nkv, k)
	ext := m.window(x, win)
	sum := x
	for lag := 0; lag < k; lag++ {
		xl := m.slice(ext, 1, k-1-lag, k-1-lag+s)
		sum = m.add(sum, m.mul(xl, m.F16s(fmt.Sprintf("%sstatic_w.%d", p, lag), []int{1, 1, ch}, static[lag*ch:(lag+1)*ch])))
		d := m.mul(m.reshape(xl, 1, s, nkv, hd), m.slice(dyn, 3, lag, lag+1))
		sum = m.add(sum, m.reshape(d, 1, s, ch))
	}
	return m.scale(sum, 1/math.Sqrt(float64(2*k+1)))
}

// window is x (1, seq, channels) after the taps-1 rows before it: zeros without a cache; with
// one the input win_NAME, the window after the step's valid tokens output as win_NAME_new (the
// last rows of a step of one token, picked by step_window otherwise).
func (m *builder) window(x *mlpackage.Var, name string) *mlpackage.Var {
	s, ch, k := m.seq, x.Shape[2], m.cfg.ConvKernel
	if k == 1 {
		return x
	}
	var before *mlpackage.Var
	if m.opts.Cache > 0 {
		before = m.Input("win_"+name, 1, k-1, ch)
	} else {
		before = m.zeros(1, k-1, ch)
	}
	ext := m.Op("concat", map[string]any{"values": []*mlpackage.Var{before, x}, "axis": m.B.ScalarI32(1), "interleave": m.B.ScalarBool(false)}, 1, s+k-1, ch)
	if m.opts.Cache > 0 {
		next := m.slice(ext, 1, s, s+k-1)
		if s > 1 {
			pick := m.Input("step_window", 1, k-1, s+k-1)
			next = m.Op("matmul", map[string]any{"x": pick, "y": ext, "transpose_x": m.B.ScalarBool(false), "transpose_y": m.B.ScalarBool(false)}, 1, k-1, ch)
		}
		m.Output(next, "win_"+name+"_new")
	}
	return ext
}

// l2Clip is Inkling2LoopL2Clip over the last axis: x times min(threshold / (|x| + 1e-6), 1).
// The squares are of x/8, so that a norm up to 2000 stays in fp16.
func (m *builder) l2Clip(x *mlpackage.Var, threshold float64) *mlpackage.Var {
	const pre = 8
	xs := m.scale(x, 1.0/pre)
	sumShape := append(append([]int{}, x.Shape[:len(x.Shape)-1]...), 1)
	ss := m.Op("reduce_sum", map[string]any{"x": m.mul(xs, xs), "axes": m.B.Ints(-1), "keep_dims": m.B.ScalarBool(true)}, sumShape...)
	n := m.add(m.scale(m.Op("sqrt", map[string]any{"x": ss}, sumShape...), pre), m.B.ScalarF16(1e-6))
	f := m.Op("real_div", map[string]any{"x": m.B.ScalarF16(float32(threshold)), "y": n}, sumShape...)
	f = m.Op("clip", map[string]any{"x": f, "alpha": m.B.ScalarF16(0), "beta": m.B.ScalarF16(1)}, sumShape...)
	return m.mul(x, f)
}

// posScale is Inkling2LoopLogScale on x (1, seq, heads, n): each position's factor, log_scale
// (1, seq, 1, 1) with a cache.
func (m *builder) posScale(x *mlpackage.Var) *mlpackage.Var {
	s := m.seq
	if m.opts.Cache > 0 {
		return m.mul(x, m.Input("log_scale", 1, s, 1, 1))
	}
	if m.cfg.logScale(s-1) == 1 {
		return x // within the floor every factor is 1
	}
	f := make([]float32, s)
	for t := range f {
		f[t] = float32(m.cfg.logScale(t))
	}
	return m.mul(x, m.F16s(fmt.Sprintf("log_scale_%d", s), []int{1, s, 1, 1}, f))
}

// headScale is a (heads, n) learned scale as a constant (1, 1, heads, n).
func (m *builder) headScale(name string, nh, n int) *mlpackage.Var {
	if v, ok := m.consts[name]; ok {
		return v
	}
	v := m.F16s(name, []int{1, 1, nh, n}, m.Get(name, nh, n))
	m.consts[name] = v
	return v
}

// residualScale is how much the norms of the hidden states scale their input down before
// taking the squares (Ouro's residualScale). Not measured on Inkling's states yet.
const residualScale = 1

// norm is Inkling2LoopRMSNorm over the last axis with the named weight; x is scaled down by
// scale before its squares.
func (m *builder) norm(x *mlpackage.Var, name string, scale float64) *mlpackage.Var {
	w, ok := m.consts[name]
	if !ok {
		shape := make([]int, len(x.Shape))
		for i := range shape {
			shape[i] = 1
		}
		n := x.Shape[len(x.Shape)-1]
		shape[len(shape)-1] = n
		w = m.F16s(name, shape, m.Get(name, n))
		m.consts[name] = w
	}
	return m.mul(m.unitNorm(x, m.cfg.NormEps, scale), w)
}

// unitNorm is an RMS norm without a weight over the last axis (Inkling2LoopUnweightedRMSNorm),
// x scaled down by scale before its squares.
func (m *builder) unitNorm(x *mlpackage.Var, eps, scale float64) *mlpackage.Var {
	msShape := append(append([]int{}, x.Shape[:len(x.Shape)-1]...), 1)
	xs := x
	if scale != 1 {
		xs = m.scale(x, 1/scale)
	}
	ms := m.Op("reduce_mean", map[string]any{"x": m.mul(xs, xs), "axes": m.B.Ints(-1), "keep_dims": m.B.ScalarBool(true)}, msShape...)
	r := m.Op("rsqrt", map[string]any{"x": ms, "epsilon": m.B.ScalarF16(float32(eps / (scale * scale)))}, msShape...)
	return m.mul(xs, r)
}

// maxAbsNorm is unitNorm of states of the residual stream, of any size: each row is divided by
// its largest magnitude m before its squares, which overflow fp16 past 256 (the random weights of
// the tests' models reach 900), and the epsilon added to the scaled mean square is eps/m², as
// (sqrt(eps)/m)², which stays in fp16 for any m from the floor 2^-14 up.
func (m *builder) maxAbsNorm(x *mlpackage.Var, eps float64) *mlpackage.Var {
	rowShape := append(append([]int{}, x.Shape[:len(x.Shape)-1]...), 1)
	mx := m.Op("reduce_max", map[string]any{"x": m.Op("abs", map[string]any{"x": x}, x.Shape...), "axes": m.B.Ints(-1), "keep_dims": m.B.ScalarBool(true)}, rowShape...)
	mx = m.add(mx, m.B.ScalarF16(1.0/16384)) // a row of zeros stays zeros
	xs := m.Op("real_div", map[string]any{"x": x, "y": mx}, x.Shape...)
	ms := m.Op("reduce_mean", map[string]any{"x": m.mul(xs, xs), "axes": m.B.Ints(-1), "keep_dims": m.B.ScalarBool(true)}, rowShape...)
	e := m.Op("real_div", map[string]any{"x": m.B.ScalarF16(float32(math.Sqrt(eps))), "y": mx}, rowShape...)
	r := m.Op("rsqrt", map[string]any{"x": m.add(ms, m.mul(e, e)), "epsilon": m.B.ScalarF16(0)}, rowShape...)
	return m.mul(xs, r)
}

// heads turns (1, seq, heads, n) into (1, heads, seq, n).
func (m *builder) heads(x *mlpackage.Var) *mlpackage.Var {
	sh := x.Shape
	return m.Op("transpose", map[string]any{"x": x, "perm": m.B.Ints(0, 2, 1, 3)}, sh[0], sh[2], sh[1], sh[3])
}

func (m *builder) reshape(x *mlpackage.Var, shape ...int) *mlpackage.Var {
	s := make([]int32, len(shape))
	for i, v := range shape {
		s[i] = int32(v)
	}
	return m.Op("reshape", map[string]any{"x": x, "shape": m.B.Ints(s...)}, shape...)
}

// slice is x's [lo, hi) along axis.
func (m *builder) slice(x *mlpackage.Var, axis, lo, hi int) *mlpackage.Var {
	begin, end := make([]int32, len(x.Shape)), make([]int32, len(x.Shape))
	out := append([]int(nil), x.Shape...)
	for i, d := range x.Shape {
		end[i] = int32(d)
	}
	begin[axis], end[axis], out[axis] = int32(lo), int32(hi), hi-lo
	return m.Op("slice_by_index", map[string]any{"x": x, "begin": m.B.Ints(begin...), "end": m.B.Ints(end...)}, out...)
}

// zeros is an fp16 constant of zeros.
func (m *builder) zeros(shape ...int) *mlpackage.Var {
	name := fmt.Sprintf("zeros_%v", shape)
	if v, ok := m.consts[name]; ok {
		return v
	}
	n := 1
	for _, s := range shape {
		n *= s
	}
	v := m.F16s(name, shape, make([]float32, n))
	m.consts[name] = v
	return v
}

func (m *builder) add(x, y *mlpackage.Var) *mlpackage.Var {
	return m.Op("add", map[string]any{"x": x, "y": y}, broadcast(x.Shape, y.Shape)...)
}

func (m *builder) mul(x, y *mlpackage.Var) *mlpackage.Var {
	return m.Op("mul", map[string]any{"x": x, "y": y}, broadcast(x.Shape, y.Shape)...)
}

func (m *builder) scale(x *mlpackage.Var, s float64) *mlpackage.Var {
	return m.Op("mul", map[string]any{"x": x, "y": m.B.ScalarF16(float32(s))}, x.Shape...)
}

func (m *builder) tanh(x *mlpackage.Var) *mlpackage.Var {
	return m.Op("tanh", map[string]any{"x": x}, x.Shape...)
}

// broadcast is the shape of an elementwise operation on x and y, aligned at their last axes.
func broadcast(x, y []int) []int {
	if len(y) > len(x) {
		x, y = y, x
	}
	out := append([]int(nil), x...)
	for i := range y {
		j := len(out) - len(y) + i
		out[j] = max(out[j], y[i])
	}
	return out
}
