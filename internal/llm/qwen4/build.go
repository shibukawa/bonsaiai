package qwen4

import (
	"fmt"
	"math"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// The token mixers (the Gated DeltaNet, the gated attention, the delta rule over chunks) are
// Qwen3.5's, written here again rather than shared with internal/llm/qwen35: that package is in
// Qwen3.6-35B-A3B's exports' code (model-recipes.yaml), which a change there would make stale.

type builder struct {
	*blocks.Graph
	cfg  *Config
	opts llm.Options
	seq  int
	d    int
	hc   int // the streams
	// sparse builds the attention layers' indexer (indexer.go): a program whose positions may
	// go past DenseContext
	sparse   bool
	idxConst map[string][]float32 // the indexer's inputs of a program without a cache
	// stateRows: the program (of several tokens a step, with a cache) outputs st_rec_N_rows and
	// its windows with the step's rows (Arch param state-rows, Config.ReplayState)
	stateRows bool
}

// BuildCached writes a part of the model (llm.Cached, llm.Routed): every layer ends with its
// experts, so a part is one layer's step between two of the host's (llm.PlanRouted):
//
//   - the first part (Start 0, NoLayers) takes x, the token embeddings (1, seq, hidden), makes
//     the hc_count streams of them (hidden_states.repeat), and runs layer 0 up to its router
//   - the part of layer N (Layers 1) finishes layer N: its MLP's output is the part before's y
//     (the shared expert's, gated) plus moe_o_N (the routed experts', from the host), added to
//     the streams hc_res_N (1, seq, hc_count*hidden) with their weights hc_inj_N (1, seq,
//     hc_count), both outputs of the part before; then it runs layer N+1 up to its router, or
//     after the last layer the final mixer of the streams and the output layer
//
// Up to its router a layer is: the n-gram embedding at its layer (the input ngram, (1, seq,
// ple_embed_dim), which the host reads from the table), the gated residual and the token mixer,
// the MLP's gated residual, whose mix of the streams the router and the experts read (moe_x_N,
// moe_logits_N), and the shared expert (y).
//
// With opts.Cache the state the host holds between steps: kv_k_N, kv_v_N of the attention layers,
// win_conv_N and st_rec_N of the Gated DeltaNet layers (as Qwen3.5-MoE's), win_ple_N of the
// n-gram embedding's convolution; StepInputs gives the rest.
func (c *Config) BuildCached(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins, outs []mlpackage.Feature, err error) {
	// split at its attention (Paged), the host attends, its indexer choosing the keys
	// (llm.Indexed); else the program's attention has the indexer past the dense context
	sparse := opts.Paged == 0 && opts.Cache+opts.Seq > c.DenseContext() && !c.mtp
	if sparse && opts.Cache%c.IndexerCompress != 0 {
		return nil, nil, fmt.Errorf("qwen4moe: a KV cache of %d is not of whole groups of %d (the indexer's)", opts.Cache, c.IndexerCompress)
	}
	if _, chunked := llm.CacheChunks(opts.Cache); opts.Cache > 0 && opts.Paged == 0 && chunked {
		return nil, nil, fmt.Errorf("qwen4moe: a KV cache of %d is in chunks", opts.Cache)
	}
	routed := func(int) bool { return true }
	paged := func(i int) bool { return opts.Paged > 0 && opts.Cache > 0 && !c.IsLinear(i) }
	first, afterAttn, err := blocks.NormalizeRoutedOptions(Arch.Name, &opts, c.NumLayers, Arch.Format, nil, routed, paged)
	if err != nil {
		return nil, nil, err
	}
	m := &builder{Graph: &blocks.Graph{Name: Arch.Name, B: b, W: w, Opts: opts}, cfg: c, opts: opts, seq: opts.Seq, d: c.HiddenSize, hc: c.HCCount, sparse: sparse,
		stateRows: opts.Cache > 0 && opts.Seq > 1 && Arch.Param(opts, "state-rows") == "1"}
	err = blocks.Run(func() {
		var x, y *mlpackage.Var
		if !afterAttn {
			x = b.Input("x", mlpackage.Float16, 1, m.seq, m.d)
		}
		switch {
		case first && c.mtp:
			y = m.upToRouter(0, m.mtpStreams(x))
		case first:
			y = m.upToRouter(0, m.streamsOf(x))
		case afterAttn:
			// x the streams entering layer Start, whose attention the host ran
			x = b.Input("x", mlpackage.Float16, 1, m.seq, m.hc*m.d)
			y = m.afterAttention(opts.Start, x)
		default:
			start, end := opts.Start, opts.Start+opts.Layers
			if end != start+1 {
				m.Fail("the part of layers %d to %d holds a layer's experts: a part is one layer's step (llm.PlanRouted)", start, end-1)
			}
			h := m.afterExperts(start, x)
			switch {
			case end < c.NumLayers && paged(end):
				y = m.beforeAttention(end, h)
			case end < c.NumLayers:
				y = m.upToRouter(end, h)
			case opts.NoHead:
				y = m.IdentityY(h)
			default:
				if opts.LastRow {
					h = m.LastRow(h, m.Input("last", 1, 1, m.seq))
				}
				if opts.Cache > 0 && Arch.Param(opts, "hidden-out") == "1" {
					m.Output(h, "h") // the streams the MTP layer reads (mtp.go)
				}
				h, _, _ = m.hyper(h, c.mixer(), false)
				if opts.Hidden {
					y = m.IdentityY(h)
				} else {
					vocab := c.VocabSize
					if len(opts.HeadRows) > 0 {
						vocab = len(opts.HeadRows) // the weights read the rows alone (MTP.BuildCached)
					}
					y = m.Linear(h, c.Head(), "y", vocab)
				}
			}
		}
		ins, outs = m.Features(x, y)
	})
	return ins, outs, err
}

// streamsOf is the streams of the token embeddings x: hc_count copies side by side.
func (m *builder) streamsOf(x *mlpackage.Var) *mlpackage.Var {
	vals := make([]*mlpackage.Var, m.hc)
	for i := range vals {
		vals[i] = x
	}
	return m.Op("concat", map[string]any{"values": vals, "axis": m.B.ScalarI32(2), "interleave": m.B.ScalarBool(false)}, 1, m.seq, m.hc*m.d)
}

// afterExperts is the streams after layer i's MLP: x, the shared expert's output, plus the
// routed experts' moe_o_N, added to the streams with their weights.
func (m *builder) afterExperts(i int, x *mlpackage.Var) *mlpackage.Var {
	o := m.Op("add", map[string]any{"x": x, "y": m.Input(fmt.Sprintf("moe_o_%d", i), 1, m.seq, m.d)}, x.Shape...)
	res := m.Input(fmt.Sprintf("hc_res_%d", i), 1, m.seq, m.hc*m.d)
	inj := m.Input(fmt.Sprintf("hc_inj_%d", i), 1, m.seq, m.hc)
	return m.inject(res, inj, o)
}

// upToRouter is layer i (Qwen4MoeTextDecoderLayer) on the streams h up to its experts: it
// outputs what the host and the next part take (moe_x_N, moe_logits_N, hc_res_N, hc_inj_N) and
// returns y, the shared expert's output.
func (m *builder) upToRouter(i int, h *mlpackage.Var) *mlpackage.Var {
	mixed, res, inj := m.beforeMixer(i, h)
	var o *mlpackage.Var
	if m.cfg.IsLinear(i) {
		o = m.gatedDeltaNet(i, mixed)
	} else {
		o = m.attention(i, mixed)
	}
	return m.mlpHead(i, m.inject(res, inj, o))
}

// beforeMixer is layer i up to its token mixer: the n-gram embedding at its layer, and the
// gated residual's mix of the streams h, with the streams and the weights the mixer's output is
// added with.
func (m *builder) beforeMixer(i int, h *mlpackage.Var) (mixed, res, inj *mlpackage.Var) {
	if i == m.cfg.NGramLayer() {
		h = m.Op("add", map[string]any{"x": h, "y": m.ple(i, h)}, h.Shape...)
	}
	return m.hyper(h, m.cfg.layer(i)+"attn_hyper_connection.", true)
}

// mlpHead is layer i from its streams after the token mixer up to its experts: the MLP's gated
// residual (hc_res_N, hc_inj_N for the next part), the router and the shared expert (y).
func (m *builder) mlpHead(i int, h *mlpackage.Var) *mlpackage.Var {
	mixed, res, inj := m.hyper(h, m.cfg.layer(i)+"mlp_hyper_connection.", true)
	m.Output(res, fmt.Sprintf("hc_res_%d", i))
	m.Output(inj, fmt.Sprintf("hc_inj_%d", i))
	return m.IdentityY(m.moeHead(i, mixed))
}

// beforeAttention is attention layer i up to its attention, which the host runs (llm.Paged): it
// outputs the queries, the step's keys and values (attn_q_N, kv_k_N_new, kv_v_N_new), the output
// gate (attn_gate_N), the injection's weights (hc_inja_N) and the indexer's queries and raw keys
// (idx_q_N, kv_idx_N_new: llm.Indexed), and returns y, the streams entering the layer.
func (m *builder) beforeAttention(i int, h *mlpackage.Var) *mlpackage.Var {
	mixed, res, inj := m.beforeMixer(i, h)
	q, k, v, gate := m.qkvGate(i, mixed)
	m.EmitPagedQKV(i, q, k, v)
	m.Output(gate, fmt.Sprintf("attn_gate_%d", i))
	m.Output(inj, fmt.Sprintf("hc_inja_%d", i))
	iq, ik := m.indexerQK(i, mixed)
	m.Output(iq, fmt.Sprintf("idx_q_%d", i))
	m.Output(m.reshape(ik, 1, 1, m.seq, m.cfg.IndexerHeadDim), fmt.Sprintf("kv_idx_%d_new", i))
	return m.IdentityY(res)
}

// afterAttention is attention layer i from the host's attention, attn_o_N (1, heads, seq,
// head_dim), with the gate and the injection's weights the part before output and x the streams
// entering the layer, up to its experts.
func (m *builder) afterAttention(i int, x *mlpackage.Var) *mlpackage.Var {
	s, nh, hd := m.seq, m.cfg.NumHeads, m.cfg.HeadDim
	o := m.Input(fmt.Sprintf("attn_o_%d", i), 1, nh, s, hd)
	gate := m.Input(fmt.Sprintf("attn_gate_%d", i), 1, s, nh, hd)
	inj := m.Input(fmt.Sprintf("hc_inja_%d", i), 1, s, m.hc)
	return m.mlpHead(i, m.inject(x, inj, m.attnOutput(i, o, gate)))
}

// moeHead is Qwen4MoeTextSparseMoeBlock on the mix f but for the routed experts: it outputs f as
// moe_x_N and the router's logits moe_logits_N (its weight in fp16: the choice of the experts
// turns on small differences of the logits), and returns the shared expert's output times the
// sigmoid of its gate, to which the next part adds the routed experts' (moe_o_N).
func (m *builder) moeHead(i int, f *mlpackage.Var) *mlpackage.Var {
	p := m.cfg.layer(i) + "mlp."
	c := m.cfg
	m.EmitMoERouter(i, f, p+"gate.weight", "", c.NumExperts)
	sh := m.SiLU(m.Linear(f, p+"shared_expert.gate_proj.weight", "", c.SharedIntermediate))
	sh = m.Op("mul", map[string]any{"x": sh, "y": m.Linear(f, p+"shared_expert.up_proj.weight", "", c.SharedIntermediate)}, sh.Shape...)
	sh = m.Linear(sh, p+"shared_expert.down_proj.weight", "", m.d)
	g := m.WideAct(m.F16Linear(f, p+"shared_expert_gate.weight", "", 1), m.Sigmoid)
	return m.Op("mul", map[string]any{"x": sh, "y": g}, sh.Shape...)
}

// groupNorm is Qwen4MoeTextRMSNorm over x (1, seq, hc_count*hidden) a stream at a time
// (group_size hidden), zero centered: each stream normalized, times 1 + w.
func (m *builder) groupNorm(x *mlpackage.Var, name string) *mlpackage.Var {
	s, n := x.Shape[1], x.Shape[2]
	w := m.Get(name, n)
	for i := range w {
		w[i]++
	}
	x4 := m.reshape(x, 1, s, n/m.d, m.d)
	sq := m.Op("mul", map[string]any{"x": x4, "y": x4}, x4.Shape...)
	ms := m.Op("reduce_mean", map[string]any{"x": sq, "axes": m.B.Ints(-1), "keep_dims": m.B.ScalarBool(true)}, 1, s, n/m.d, 1)
	r := m.Op("rsqrt", map[string]any{"x": ms, "epsilon": m.B.ScalarF16(float32(m.cfg.NormEps))}, ms.Shape...)
	y := m.reshape(m.Op("mul", map[string]any{"x": x4, "y": r}, x4.Shape...), 1, s, n)
	return m.Op("mul", map[string]any{"x": y, "y": m.F16s(name, []int{1, 1, n}, w)}, y.Shape...)
}

// norm is Qwen4MoeTextRMSNorm over the last axis, zero centered: x normalized times 1 + w.
func (m *builder) norm(x *mlpackage.Var, name string) *mlpackage.Var {
	n := x.Shape[len(x.Shape)-1]
	w := m.Get(name, n)
	for i := range w {
		w[i]++
	}
	return m.RMSNormWith(x, name, w, m.cfg.NormEps, 1)
}

// hyper is Qwen4MoeTextGatedResidual on the streams h: the streams normed (hn), the mix of them
// mean_k(sigmoid(up(silu(down(hn) / hc))) * hn)_k, and with combine the block's injection
// weights 2 sigmoid(inject(hn) / hc), one a stream. It returns the mix, h (the streams the block's
// output is added to) and the weights.
func (m *builder) hyper(h *mlpackage.Var, p string, combine bool) (mixed, res, inj *mlpackage.Var) {
	s, hc := m.seq, m.hc
	if h.Shape[1] != s {
		s = h.Shape[1] // the last row alone (LastRow)
	}
	n := hc * m.d
	inv := m.B.ScalarF16(1 / float32(hc))
	hn := m.groupNorm(h, p+"hc_norm.weight")
	a := m.Linear(hn, p+"input_mix_weight_down.weight", "", m.cfg.HCLowRank)
	a = m.SiLU(m.Op("mul", map[string]any{"x": a, "y": inv}, a.Shape...))
	u := m.Sigmoid(m.Linear(a, p+"input_mix_weight_up.weight", "", n))
	prod := m.reshape(m.Op("mul", map[string]any{"x": u, "y": hn}, hn.Shape...), 1, s, hc, m.d)
	mixed = m.Op("reduce_mean", map[string]any{"x": prod, "axes": m.B.Ints(2), "keep_dims": m.B.ScalarBool(false)}, 1, s, m.d)
	if !combine {
		return mixed, nil, nil
	}
	// the injection's weights in fp16 (four rows, not a lookup table's group)
	g := m.F16Linear(hn, p+"block_inject_weight.weight", "", hc)
	g = m.WideAct(m.Op("mul", map[string]any{"x": g, "y": inv}, g.Shape...), m.Sigmoid)
	inj = m.Op("mul", map[string]any{"x": g, "y": m.B.ScalarF16(2)}, g.Shape...)
	return mixed, h, inj
}

// inject is the streams res plus the block's output o (1, seq, hidden) times each stream's weight
// inj (1, seq, hc_count).
func (m *builder) inject(res, inj, o *mlpackage.Var) *mlpackage.Var {
	s, hc := m.seq, m.hc
	o4 := m.reshape(m.streamsOf(o), 1, s, hc, m.d)
	w := m.reshape(inj, 1, s, hc, 1)
	add := m.reshape(m.Op("mul", map[string]any{"x": o4, "y": w}, o4.Shape...), 1, s, hc*m.d)
	return m.Op("add", map[string]any{"x": res, "y": add}, res.Shape...)
}

// ple is Qwen4MoeTextPLELayer of layer i on the streams h: the token's n-gram embedding (the
// input ngram) projected to a key a stream and one value; each stream's gate the dot product of
// its normed key and its normed stream over sqrt(hidden), its signed square root through a
// sigmoid, weighing the value; the gated values plus the dilated causal convolution of their
// norm.
func (m *builder) ple(i int, h *mlpackage.Var) *mlpackage.Var {
	p := m.cfg.layer(i) + "ple."
	s, hc, d := m.seq, m.hc, m.d
	emb := m.Input("ngram", 1, s, m.cfg.PLEEmbedDim)
	key := m.groupNorm(m.Linear(emb, p+"key_proj.weight", "", hc*d), p+"norm_key.weight")
	val := m.Linear(emb, p+"value_proj.weight", "", d)
	q := m.groupNorm(h, p+"norm_query.weight")
	kq := m.reshape(m.Op("mul", map[string]any{"x": key, "y": q}, key.Shape...), 1, s, hc, d)
	// the sum over the stream / sqrt(d) as its mean times sqrt(d)
	g := m.Op("reduce_mean", map[string]any{"x": kq, "axes": m.B.Ints(-1), "keep_dims": m.B.ScalarBool(false)}, 1, s, hc)
	g = m.Op("mul", map[string]any{"x": g, "y": m.B.ScalarF16(float32(math.Sqrt(float64(d))))}, g.Shape...)
	// sign(g) sqrt(max(|g|, 1e-6)) as g / sqrt(max(|g|, 2^-14)): the same where |g| >= 2^-14,
	// fp16's least normal value, which a floor of 1e-6 would be below
	floor := m.Op("maximum", map[string]any{"x": m.Op("abs", map[string]any{"x": g}, g.Shape...), "y": m.B.ScalarF16(1.0 / 16384)}, g.Shape...)
	g = m.Op("real_div", map[string]any{"x": g, "y": m.Op("sqrt", map[string]any{"x": floor}, g.Shape...)}, g.Shape...)
	g = m.reshape(m.WideAct(g, m.Sigmoid), 1, s, hc, 1)
	gv := m.Op("mul", map[string]any{"x": m.reshape(m.streamsOf(val), 1, s, hc, d), "y": g}, 1, s, hc, d)
	gv = m.reshape(gv, 1, s, hc*d)
	conv := m.pleConv(i, m.groupNorm(gv, p+"norm_conv.weight"))
	return m.Op("add", map[string]any{"x": gv, "y": conv}, gv.Shape...)
}

// pleConv is the n-gram embedding's depthwise causal convolution over x (1, seq, channels), its
// taps ngram_size rows apart, then silu: the sequence padded on the left by zeros, or with a cache
// by the rows before the step (win_ple_N, output as the window after the step's tokens).
func (m *builder) pleConv(i int, x *mlpackage.Var) *mlpackage.Var {
	p := m.cfg.layer(i) + "ple."
	s, ch, k, dil := m.seq, x.Shape[2], m.cfg.PLEConvKernel, m.cfg.NGramSize
	return m.depthwise(fmt.Sprintf("win_ple_%d", i), "step_window_ple", p+"conv1d.weight", x, s, ch, k, dil)
}

// depthwise is a depthwise causal convolution over x (1, seq, ch) with k taps dil rows apart and
// silu (causal_conv1d_fn), the weight (ch, 1, k). With a cache the (k-1)*dil rows before the step
// are the input win and the output win_new, picked with pick when the step is more than a row.
func (m *builder) depthwise(win, pick, weight string, x *mlpackage.Var, s, ch, k, dil int) *mlpackage.Var {
	cw := m.Get(weight, ch, 1, k)
	w := (k - 1) * dil
	padded := x
	if w > 0 {
		if m.opts.Cache > 0 {
			prev := m.Input(win, 1, w, ch)
			padded = m.Op("concat", map[string]any{"values": []*mlpackage.Var{prev, x}, "axis": m.B.ScalarI32(1), "interleave": m.B.ScalarBool(false)}, 1, s+w, ch)
			var next *mlpackage.Var
			switch {
			case m.stateRows:
				next = padded // the window and the step's rows: the host takes the window after those it keeps
			case s == 1:
				next = m.slice(padded, 1, 1, w+1) // after the token
			default:
				pk := m.Input(pick, 1, w, s+w)
				next = m.Op("matmul", map[string]any{"x": pk, "y": padded, "transpose_x": m.B.ScalarBool(false), "transpose_y": m.B.ScalarBool(false)}, 1, w, ch)
			}
			m.Output(next, win+"_new")
		} else {
			padded = m.Op("pad", map[string]any{"x": x, "pad": m.B.Ints(int32(w), 0, 0, 0), "mode": m.Str("constant"), "constant_val": m.B.ScalarF16(0)}, 1, s+w, ch)
		}
	}
	// y[t] = sum_j cw[j] x[t + (j - (k-1)) dil]: tap j reads the padded rows from j dil
	var y *mlpackage.Var
	for j := range k {
		tap := make([]float32, ch)
		for c := range tap {
			tap[c] = cw[c*k+j]
		}
		term := m.Op("mul", map[string]any{"x": m.slice(padded, 1, j*dil, j*dil+s), "y": m.F16s(fmt.Sprintf("%s.tap%d", weight, j), []int{1, 1, ch}, tap)}, 1, s, ch)
		if y == nil {
			y = term
		} else {
			y = m.Op("add", map[string]any{"x": y, "y": term}, 1, s, ch)
		}
	}
	return m.SiLU(y)
}

// slice is x[from:to] along axis, the other axes whole.
func (m *builder) slice(x *mlpackage.Var, axis, from, to int) *mlpackage.Var {
	r := len(x.Shape)
	begin, end := make([]int32, r), make([]int32, r)
	bm, em := make([]bool, r), make([]bool, r)
	for a := range r {
		bm[a], em[a] = a != axis, a != axis
	}
	begin[axis], end[axis] = int32(from), int32(to)
	shape := append([]int{}, x.Shape...)
	shape[axis] = to - from
	return m.Op("slice_by_index", map[string]any{"x": x, "begin": m.B.Ints(begin...), "end": m.B.Ints(end...),
		"begin_mask": m.Bools(bm...), "end_mask": m.Bools(em...)}, shape...)
}

func (m *builder) reshape(x *mlpackage.Var, shape ...int) *mlpackage.Var {
	s := make([]int32, len(shape))
	for i, v := range shape {
		s[i] = int32(v)
	}
	return m.Op("reshape", map[string]any{"x": x, "shape": m.B.Ints(s...)}, shape...)
}

// swap12 transposes axes 1 and 2 of a rank 4 tensor: (1, seq, heads, d) and (1, heads, seq, d).
func (m *builder) swap12(x *mlpackage.Var) *mlpackage.Var {
	s := x.Shape
	return m.Op("transpose", map[string]any{"x": x, "perm": m.B.Ints(0, 2, 1, 3)}, s[0], s[2], s[1], s[3])
}

// attention is Qwen4MoeTextAttention up to DenseContext tokens, where the indexer chooses every
// one: grouped query attention whose q_proj gives each head its queries and an output gate side
// by side, QK norms (zero centered) over each head, RoPE over the first RotaryDim of each head,
// causal softmax attention, and the output times sigmoid of the gate.
func (m *builder) attention(i int, h *mlpackage.Var) *mlpackage.Var {
	q, k, v, gate := m.qkvGate(i, h)
	nkv, hd := m.cfg.NumKVHeads, m.cfg.HeadDim
	s := m.seq
	var o *mlpackage.Var
	if m.opts.Cache > 0 {
		t := m.opts.Cache
		m.Output(k, fmt.Sprintf("kv_k_%d_new", i))
		m.Output(v, fmt.Sprintf("kv_v_%d_new", i))
		cat := func(name string, x *mlpackage.Var) *mlpackage.Var {
			c := m.Input(name, 1, nkv, t, hd)
			return m.Op("concat", map[string]any{"values": []*mlpackage.Var{c, x}, "axis": m.B.ScalarI32(2), "interleave": m.B.ScalarBool(false)}, 1, nkv, t+s, hd)
		}
		k, v = cat(fmt.Sprintf("kv_k_%d", i), k), cat(fmt.Sprintf("kv_v_%d", i), v)
		mask := m.Input("mask_full_attention", 1, 1, s, t+s)
		if m.sparse {
			mask = m.indexer(i, h)
		} else if !m.cfg.mtp {
			m.indexerKeys(i, h)
		}
		o = m.SDPAGrouped(q, k, v, 1/math.Sqrt(float64(hd)), func() *mlpackage.Var { return mask })
	} else if m.sparse {
		mask := m.indexer(i, h)
		o = m.SDPAGrouped(q, k, v, 1/math.Sqrt(float64(hd)), func() *mlpackage.Var { return mask })
	} else {
		o = m.Attention(q, k, v, "mask_full_attention", 0)
	}
	return m.attnOutput(i, o, gate)
}

// qkvGate is the attention's queries (1, heads, seq, head_dim), keys and values (1, kv_heads,
// seq, head_dim) with the QK norms and RoPE, and the output gate (1, seq, heads, head_dim).
func (m *builder) qkvGate(i int, h *mlpackage.Var) (q, k, v, gate *mlpackage.Var) {
	p := m.cfg.layer(i) + "self_attn."
	s, nh, nkv, hd := m.seq, m.cfg.NumHeads, m.cfg.NumKVHeads, m.cfg.HeadDim
	rot := m.cfg.RotaryDim()
	var cos, sin *mlpackage.Var
	if m.opts.Cache > 0 {
		cos, sin = m.Input("rope_cos_full_attention", 1, s, 1, rot), m.Input("rope_sin_full_attention", 1, s, 1, rot)
	} else {
		cos, sin = m.RopeTables("full_attention", m.cfg.RopeInvFreq(), s, rot)
	}
	rope := func(x *mlpackage.Var) *mlpackage.Var {
		if rot == hd {
			return m.ApplyRope(x, cos, sin)
		}
		r := m.ApplyRope(m.slice(x, 3, 0, rot), cos, sin)
		pass := m.slice(x, 3, rot, hd)
		return m.Op("concat", map[string]any{"values": []*mlpackage.Var{r, pass}, "axis": m.B.ScalarI32(3), "interleave": m.B.ScalarBool(false)}, x.Shape...)
	}
	qg := m.reshape(m.Linear(h, p+"q_proj.weight", "", 2*nh*hd), 1, s, nh, 2*hd)
	q = m.slice(qg, 3, 0, hd)
	gate = m.slice(qg, 3, hd, 2*hd)
	q = m.swap12(rope(m.norm(q, p+"q_norm.weight")))
	k = m.reshape(m.Linear(h, p+"k_proj.weight", "", nkv*hd), 1, s, nkv, hd)
	k = m.swap12(rope(m.norm(k, p+"k_norm.weight")))
	v = m.swap12(m.reshape(m.Linear(h, p+"v_proj.weight", "", nkv*hd), 1, s, nkv, hd))
	return q, k, v, gate
}

// attnOutput is the attention's output o (1, heads, seq, head_dim) times sigmoid of the gate,
// through o_proj.
func (m *builder) attnOutput(i int, o, gate *mlpackage.Var) *mlpackage.Var {
	p := m.cfg.layer(i) + "self_attn."
	s, nh, hd := m.seq, m.cfg.NumHeads, m.cfg.HeadDim
	o = m.reshape(m.swap12(o), 1, s, nh*hd)
	o = m.Op("mul", map[string]any{"x": o, "y": m.Sigmoid(m.reshape(gate, 1, s, nh*hd))}, o.Shape...)
	return m.Linear(o, p+"o_proj.weight", "", m.d)
}

// gatedDeltaNet is Qwen4MoeTextGatedDeltaNet, Qwen3.5's (internal/llm/qwen35's gatedDeltaNet,
// whose notes on the Neural Engine's numerics hold here) but for its gated norm's activation,
// output_gate_type's.
func (m *builder) gatedDeltaNet(i int, h *mlpackage.Var) *mlpackage.Var {
	p := m.cfg.layer(i) + "linear_attn."
	c := m.cfg
	s, hk, hv, dk, dv := m.seq, c.LinearKeyHeads, c.LinearValueHeads, c.LinearKeyDim, c.LinearValueDim
	kd, vd := c.keyDim(), c.valueDim()

	qkv := m.depthwise(fmt.Sprintf("win_conv_%d", i), "step_window", p+"conv1d.weight", m.Linear(h, p+"in_proj_qkv.weight", "", c.convDim()), s, c.convDim(), c.ConvKernel, 1)
	z := m.Linear(h, p+"in_proj_z.weight", "", vd)
	b := m.Linear(h, p+"in_proj_b.weight", "", hv)
	a := m.Linear(h, p+"in_proj_a.weight", "", hv)

	l2 := func(x *mlpackage.Var, name string, scale float64) *mlpackage.Var {
		n := x.Shape[len(x.Shape)-1]
		w := make([]float32, n)
		for j := range w {
			w[j] = float32(scale / math.Sqrt(float64(n)))
		}
		return m.RMSNormWith(x, name, w, 1e-6/float64(n), 1)
	}
	repeat := func(x *mlpackage.Var) *mlpackage.Var {
		if r := hv / hk; r > 1 {
			x = m.reshape(x, 1, s, hk, 1, dk)
			x = m.Op("tile", map[string]any{"x": x, "reps": m.B.Ints(1, 1, 1, int32(r), 1)}, 1, s, hk, r, dk)
			x = m.reshape(x, 1, s, hv, dk)
		}
		return x
	}
	q := l2(m.reshape(m.slice(qkv, 2, 0, kd), 1, s, hk, dk), p+"l2_q", oScale/math.Sqrt(float64(dk)))
	k := l2(m.reshape(m.slice(qkv, 2, kd, 2*kd), 1, s, hk, dk), p+"l2_k", 1)
	v := m.reshape(m.slice(qkv, 2, 2*kd, 2*kd+vd), 1, s, hv, dv)
	q, k, v = m.swap12(repeat(q)), m.swap12(repeat(k)), m.swap12(v)

	beta := m.WideAct(b, m.Sigmoid)
	alog, dt := m.Get(p+"A_log", hv), m.Get(p+"dt_bias", hv)
	negA := make([]float32, hv)
	for j, v := range alog {
		negA[j] = float32(-math.Exp(float64(v)))
	}
	g := m.Op("add", map[string]any{"x": a, "y": m.F16s(p+"dt_bias", []int{1, 1, hv}, dt)}, a.Shape...)
	g = m.WideAct(g, m.softplus)
	g = m.Op("mul", map[string]any{"x": g, "y": m.F16s(p+"A_log", []int{1, 1, hv}, negA)}, g.Shape...)
	if m.opts.Cache > 0 {
		valid := m.Input("step_valid", 1, s, 1)
		beta = m.Op("mul", map[string]any{"x": beta, "y": valid}, beta.Shape...)
		g = m.Op("mul", map[string]any{"x": g, "y": valid}, g.Shape...)
	}
	perHead := func(x *mlpackage.Var) *mlpackage.Var {
		x = m.Op("transpose", map[string]any{"x": x, "perm": m.B.Ints(0, 2, 1)}, 1, hv, s)
		return m.reshape(x, 1, hv, s, 1)
	}
	var state *mlpackage.Var
	if m.opts.Cache > 0 {
		state = m.Input(fmt.Sprintf("st_rec_%d", i), 1, hv, dk, dv)
	}
	o, state := m.deltaRuleChunks(q, k, v, perHead(g), perHead(beta), state)
	if m.opts.Cache > 0 {
		m.Output(state, fmt.Sprintf("st_rec_%d_new", i))
		if m.stateRows {
			// what each row adds to the state, for the host to bring the state before the step
			// to the one after a beginning of its rows (ReplayState): k, v, beta and the decay
			decay := m.Op("exp", map[string]any{"x": g}, g.Shape...)
			rows := m.Op("concat", map[string]any{"values": []*mlpackage.Var{k, v, perHead(beta), perHead(decay)}, "axis": m.B.ScalarI32(3), "interleave": m.B.ScalarBool(false)}, 1, hv, s, dk+dv+2)
			m.Output(rows, fmt.Sprintf("st_rec_%d_rows", i))
		}
	}
	// Qwen4MoeTextRMSNormGated over each head: norm(o) * w * act(z), o scaled as Qwen3.5's
	o = m.Op("mul", map[string]any{"x": m.swap12(o), "y": m.B.ScalarF16(1.0 / oNormIn)}, 1, s, hv, dv)
	r := float64(oScale / oNormIn)
	o = m.RMSNorm(o, p+"norm.weight", dv, c.NormEps*r*r, 1)
	act := m.SiLU
	if c.OutputGateType == "sigmoid" {
		act = m.Sigmoid
	}
	zg := m.reshape(act(z), 1, s, hv, dv)
	o = m.Op("mul", map[string]any{"x": o, "y": zg}, o.Shape...)
	return m.Linear(m.reshape(o, 1, s, vd), p+"out_proj.weight", "", m.d)
}

// oScale and oNormIn are Qwen3.5's (internal/llm/qwen35): the Gated DeltaNet's queries scaled up
// so that q S stays above fp16's normal values, and scaled down before its gated norm.
const (
	oScale  = 1024
	oNormIn = 64
)

// softplus is log(1 + exp(x)) as relu(x) + log(1 + exp(-|x|)) (Qwen3.5's).
func (m *builder) softplus(x *mlpackage.Var) *mlpackage.Var {
	pos := m.Op("relu", map[string]any{"x": x}, x.Shape...)
	neg := m.Op("mul", map[string]any{"x": m.Op("abs", map[string]any{"x": x}, x.Shape...), "y": m.B.ScalarF16(-1)}, x.Shape...)
	tail := m.Op("add", map[string]any{"x": m.Op("exp", map[string]any{"x": neg}, x.Shape...), "y": m.B.ScalarF16(1)}, x.Shape...)
	tail = m.Op("log", map[string]any{"x": tail, "epsilon": m.B.ScalarF16(0)}, x.Shape...)
	return m.Op("add", map[string]any{"x": pos, "y": tail}, x.Shape...)
}

// deltaChunk is the rows of a chunk of deltaRuleChunks.
const deltaChunk = 8

// deltaRuleChunks is the gated delta rule over chunks of deltaChunk rows (Qwen3.5's, whose
// derivation internal/llm/qwen35's deltaRuleChunks gives): q, k (1, heads, seq, dk), v (1, heads,
// seq, dv), the log of the decay g and beta (1, heads, seq, 1), from the state (1, heads, dk, dv),
// nil for zeros.
func (m *builder) deltaRuleChunks(q, k, v, g, beta, state *mlpackage.Var) (o, st *mlpackage.Var) {
	hv, s, dk, dv := q.Shape[1], q.Shape[2], q.Shape[3], v.Shape[3]
	mm := func(x, y *mlpackage.Var, tx, ty bool, shape ...int) *mlpackage.Var {
		return m.Op("matmul", map[string]any{"x": x, "y": y, "transpose_x": m.B.ScalarBool(tx), "transpose_y": m.B.ScalarBool(ty)}, shape...)
	}
	op := func(typ string, x, y *mlpackage.Var, shape ...int) *mlpackage.Var {
		return m.Op(typ, map[string]any{"x": x, "y": y}, shape...)
	}
	tri := func(c int, diag bool, name string) *mlpackage.Var {
		vals := make([]float32, c*c)
		for t := range c {
			for j := range c {
				if j < t || diag && j == t {
					vals[t*c+j] = 1
				}
			}
		}
		return m.F16s(fmt.Sprintf("delta_%s_%d", name, c), []int{1, 1, c, c}, vals)
	}
	var outs []*mlpackage.Var
	for a := 0; a < s; a += deltaChunk {
		c := min(deltaChunk, s-a)
		qc, kc, vc := m.slice(q, 2, a, a+c), m.slice(k, 2, a, a+c), m.slice(v, 2, a, a+c)
		gc, bc := m.slice(g, 2, a, a+c), m.slice(beta, 2, a, a+c)
		gRow := m.reshape(gc, 1, hv, 1, c)
		G := m.reshape(m.Op("linear", map[string]any{"x": gRow, "weight": m.prefixWeights(c, false)}, 1, hv, 1, c), 1, hv, c, 1)
		D := m.reshape(m.Op("linear", map[string]any{"x": gRow, "weight": m.prefixWeights(c, true)}, 1, hv, 1, c*c), 1, hv, c, c)
		D = op("minimum", D, m.B.ScalarF16(0), 1, hv, c, c)
		E := m.Op("exp", map[string]any{"x": D}, 1, hv, c, c)
		gamma := m.Op("exp", map[string]any{"x": G}, 1, hv, c, 1)
		n := op("mul", op("mul", mm(kc, kc, false, true, 1, hv, c, c), op("mul", E, tri(c, false, "strict"), 1, hv, c, c), 1, hv, c, c), bc, 1, hv, c, c)
		w := vc
		if state != nil {
			w = op("sub", vc, op("mul", gamma, mm(kc, state, false, false, 1, hv, c, dv), 1, hv, c, dv), 1, hv, c, dv)
		}
		bw := op("mul", w, bc, 1, hv, c, dv)
		u := bw
		for range c - 1 {
			u = op("sub", bw, mm(n, u, false, false, 1, hv, c, dv), 1, hv, c, dv)
		}
		qk := op("mul", mm(qc, kc, false, true, 1, hv, c, c), op("mul", E, tri(c, true, "incl"), 1, hv, c, c), 1, hv, c, c)
		var oc *mlpackage.Var
		if c == 1 {
			oc = op("mul", qk, u, 1, hv, c, dv) // the Neural Engine's matmul of an inner dimension of 1 is wrong
		} else {
			oc = mm(qk, u, false, false, 1, hv, c, dv)
		}
		if state != nil {
			oc = op("add", oc, op("mul", gamma, mm(qc, state, false, false, 1, hv, c, dv), 1, hv, c, dv), 1, hv, c, dv)
		}
		outs = append(outs, oc)
		var upd *mlpackage.Var
		if s > deltaChunk {
			eye := make([]float32, c*c)
			for t := range c {
				eye[t*c+t] = 1
			}
			dl := op("mul", m.slice(E, 2, c-1, c), m.F16s(fmt.Sprintf("delta_eye_%d", c), []int{1, 1, c, c}, eye), 1, hv, c, c)
			upd = mm(kc, mm(dl, u, false, false, 1, hv, c, dv), true, false, 1, hv, dk, dv)
		} else {
			last := m.reshape(m.slice(E, 2, c-1, c), 1, hv, c, 1)
			upd = mm(kc, op("mul", u, last, 1, hv, c, dv), true, false, 1, hv, dk, dv)
		}
		if state == nil {
			state = upd
		} else {
			state = op("add", op("mul", state, m.slice(gamma, 2, c-1, c), 1, hv, dk, dv), upd, 1, hv, dk, dv)
		}
	}
	if len(outs) == 1 {
		return outs[0], state
	}
	return m.Op("concat", map[string]any{"values": outs, "axis": m.B.ScalarI32(2), "interleave": m.B.ScalarBool(false)}, 1, hv, s, dv), state
}

// prefixWeights is the weight of a linear over a row of c values g: their prefix sums (c out), or
// with diff the differences G_t - G_j (c * c out, row t * c + j).
func (m *builder) prefixWeights(c int, diff bool) *mlpackage.Var {
	l := func(t, i int) float32 {
		if i <= t {
			return 1
		}
		return 0
	}
	if !diff {
		vals := make([]float32, c*c)
		for t := range c {
			for i := range c {
				vals[t*c+i] = l(t, i)
			}
		}
		return m.F16s(fmt.Sprintf("delta_prefix_%d", c), []int{c, c}, vals)
	}
	vals := make([]float32, c*c*c)
	for t := range c {
		for j := range c {
			for i := range c {
				vals[(t*c+j)*c+i] = l(t, i) - l(j, i)
			}
		}
	}
	return m.F16s(fmt.Sprintf("delta_prefix_diff_%d", c), []int{c * c, c}, vals)
}
