package nemotronh

import (
	"fmt"
	"math"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

type builder struct {
	*blocks.Graph
	cfg  *Config
	opts llm.Options
	seq  int
	d    int
}

// BuildCached writes a part of the model (llm.Cached, llm.Routed), as llm.PlanRouted cuts it at
// the E blocks:
//
//   - the first part (Start 0) runs the blocks before the first E block, then that block up to
//     its experts: its norm (moe_x_N), the router's logits (moe_logits_N) and the shared expert,
//     whose output plus the residual is y
//   - the part of E block N adds the routed experts' output (moe_o_N, from the host) to x and runs
//     the blocks after it up to the next E block's experts, or after the last block the final norm
//     and the output layer
//
// blocks.BuildRouted's parts, but that a part from an E block goes on through the Mamba2 and
// attention blocks after it (BuildRouted's from a routed layer hold that layer alone); written here
// rather than changed there, as internal/llm/blocks is in every export's code (model-recipes.yaml).
//
// With opts.Cache the state the host holds between steps: kv_k_N, kv_v_N of the attention blocks,
// win_conv_N (the convolution's window) and st_ssm_N (the scan's state, (1, heads, state,
// head_dim)) of the Mamba2 blocks; StepInputs gives the rest.
func (c *Config) BuildCached(b *mlpackage.Builder, w llm.Weights, opts llm.Options) (ins, outs []mlpackage.Feature, err error) {
	if opts.Paged > 0 {
		return nil, nil, fmt.Errorf("%s: a program split at its attention (Paged) is not supported", Arch.Name)
	}
	if opts.Layers == llm.SharedExpert {
		return nil, nil, fmt.Errorf("%s: a part of the shared expert alone is not supported", Arch.Name)
	}
	if _, chunked := llm.CacheChunks(opts.Cache); opts.Cache > 0 && chunked {
		return nil, nil, fmt.Errorf("%s: a KV cache of %d is over the Neural Engine's dimension limit", Arch.Name, opts.Cache)
	}
	routed := func(i int) bool { return c.Kind(i) == MoE }
	paged := func(int) bool { return false }
	first, _, err := blocks.NormalizeRoutedOptions(Arch.Name, &opts, c.NumLayers, Arch.Format, nil, routed, paged)
	if err != nil {
		return nil, nil, err
	}
	m := &builder{Graph: &blocks.Graph{Name: Arch.Name, B: b, W: w, Opts: opts}, cfg: c, opts: opts, seq: opts.Seq, d: c.HiddenSize}
	start, end := opts.Start, opts.Start+opts.Layers
	err = blocks.Run(func() {
		x := b.Input("x", mlpackage.Float16, 1, m.seq, m.d)
		h := x
		var y *mlpackage.Var
		if first {
			y = m.IdentityY(m.moeHead(0, h))
			ins, outs = m.Features(x, y)
			return
		}
		i := start
		if m.isRouted(start) {
			h = m.Op("add", map[string]any{"x": h, "y": m.Input(fmt.Sprintf("moe_o_%d", start), 1, m.seq, m.d)}, h.Shape...)
			i++
		}
		for ; i < end; i++ {
			if m.isRouted(i) {
				m.Fail("E block %d is inside the part of blocks %d to %d: a part ends where its experts begin (llm.PlanRouted)", i, start, end-1)
			}
			h = m.block(i, h)
		}
		switch {
		case end < c.NumLayers:
			if !m.isRouted(end) {
				m.Fail("the part of blocks %d to %d ends before block %d, not an E block", start, end-1, end)
			}
			y = m.IdentityY(m.moeHead(end, h))
		case opts.NoHead:
			y = m.IdentityY(h)
		default:
			if opts.LastRow {
				h = m.LastRow(h, m.Input("last", 1, 1, m.seq))
			}
			h = m.norm(h, prefix+"norm_f.weight")
			if opts.Hidden {
				y = m.IdentityY(h)
			} else {
				y = m.Linear(h, c.Head(), "y", c.VocabSize)
			}
		}
		ins, outs = m.Features(x, y)
	})
	return ins, outs, err
}

func (m *builder) isRouted(i int) bool { return m.cfg.Kind(i) == MoE }

// block is NemotronHBlock i, not an E block: x plus the block's mixer of norm(x).
func (m *builder) block(i int, h *mlpackage.Var) *mlpackage.Var {
	n := m.norm(h, m.cfg.layer(i)+"norm.weight")
	switch m.cfg.Kind(i) {
	case Mamba:
		n = m.mamba(i, n)
	case Attention:
		n = m.attention(i, n)
	case MLP:
		n = m.mlp(n, m.cfg.layer(i)+"mixer.", m.cfg.Intermediate)
	}
	return m.Op("add", map[string]any{"x": h, "y": n}, h.Shape...)
}

// moeHead is E block i on the residual h but for the routed experts: it outputs the block's norm
// moe_x_N and the router's logits moe_logits_N (its weight in fp16: the choice turns on small
// differences of the logits), and returns h plus the shared expert's output, to which the next
// part adds the routed experts' (moe_o_N).
func (m *builder) moeHead(i int, h *mlpackage.Var) *mlpackage.Var {
	p := m.cfg.layer(i)
	f := m.norm(h, p+"norm.weight")
	m.EmitMoERouter(i, f, p+"mixer.gate.weight", "", m.cfg.NumExperts)
	sh := m.mlp(f, p+"mixer.shared_experts.", m.cfg.SharedInter)
	return m.Op("add", map[string]any{"x": h, "y": sh}, h.Shape...)
}

// norm is NemotronHRMSNorm: x normalized times w.
func (m *builder) norm(x *mlpackage.Var, name string) *mlpackage.Var {
	return m.RMSNorm(x, name, x.Shape[len(x.Shape)-1], m.cfg.NormEps, 1)
}

// relu2Div divides the up projection's output before relu²: the square of an fp16 value of 256
// or more is past fp16's range. The down projection's weights are multiplied by its square.
const relu2Div = 8

// mlp is NemotronHMLP (the shared expert and the dense MLP) under p: down(relu(up x)²).
func (m *builder) mlp(x *mlpackage.Var, p string, inter int) *mlpackage.Var {
	u := m.Linear(x, p+"up_proj.weight", "", inter)
	u = m.Op("relu", map[string]any{"x": m.Op("mul", map[string]any{"x": u, "y": m.B.ScalarF16(1.0 / relu2Div)}, u.Shape...)}, u.Shape...)
	u = m.Op("mul", map[string]any{"x": u, "y": u}, u.Shape...)
	return m.LinearS(u, p+"down_proj.weight", "", m.d, relu2Div*relu2Div)
}

// attention is NemotronHAttention: grouped query attention with no position embedding and no
// norms, the scale 1/sqrt(head_dim), causal.
func (m *builder) attention(i int, h *mlpackage.Var) *mlpackage.Var {
	p := m.cfg.layer(i) + "mixer."
	s, nh, nkv, hd := m.seq, m.cfg.NumHeads, m.cfg.NumKVHeads, m.cfg.HeadDim
	heads := func(x *mlpackage.Var, n int) *mlpackage.Var { return m.swap12(m.reshape(x, 1, s, n, hd)) }
	q := heads(m.Linear(h, p+"q_proj.weight", "", nh*hd), nh)
	k := heads(m.Linear(h, p+"k_proj.weight", "", nkv*hd), nkv)
	v := heads(m.Linear(h, p+"v_proj.weight", "", nkv*hd), nkv)
	var mask func() *mlpackage.Var
	if t := m.opts.Cache; t > 0 {
		m.Output(k, fmt.Sprintf("kv_k_%d_new", i))
		m.Output(v, fmt.Sprintf("kv_v_%d_new", i))
		cat := func(name string, x *mlpackage.Var) *mlpackage.Var {
			c := m.Input(name, 1, nkv, t, hd)
			return m.Op("concat", map[string]any{"values": []*mlpackage.Var{c, x}, "axis": m.B.ScalarI32(2), "interleave": m.B.ScalarBool(false)}, 1, nkv, t+s, hd)
		}
		k, v = cat(fmt.Sprintf("kv_k_%d", i), k), cat(fmt.Sprintf("kv_v_%d", i), v)
		mask = func() *mlpackage.Var { return m.Input("mask_attention", 1, 1, s, t+s) }
	} else {
		mask = func() *mlpackage.Var { return m.CausalMask("mask_attention", s, 0) }
	}
	o := m.SDPAGrouped(q, k, v, 1/math.Sqrt(float64(hd)), mask)
	o = m.reshape(m.swap12(o), 1, s, nh*hd)
	return m.Linear(o, p+"o_proj.weight", "", m.d)
}

// mamba is NemotronHMamba2Mixer on h (1, seq, hidden): in_proj's z, xBC and dt; the depthwise
// causal convolution of xBC with its bias, then silu; dt softplus(dt + dt_bias) and the decay
// dt·A (A = -exp(A_log)); the scan of each head over x·dt with B and C of its group (ssdChunks);
// D·x added; the gated norm over groups of the values (norm(y silu(z)) times its weight); out_proj.
func (m *builder) mamba(i int, h *mlpackage.Var) *mlpackage.Var {
	c := m.cfg
	p := c.layer(i) + "mixer."
	s, nh, hd, n, g := m.seq, c.MambaHeads, c.MambaHeadDim, c.StateSize, c.Groups
	inner, cd := c.Inner(), c.ConvDim()

	z := m.LinearRows(h, p+"in_proj.weight", 0, inner)
	xbc := m.LinearRows(h, p+"in_proj.weight", inner, inner+cd)
	dt := m.LinearRows(h, p+"in_proj.weight", inner+cd, inner+cd+nh)
	xbc = m.convolve(i, xbc)

	x := m.reshape(m.slice(xbc, 2, 0, inner), 1, s, nh, hd)
	// B and C: (1, seq, groups, state), each group read by nh/g consecutive heads
	perHeadOf := func(v *mlpackage.Var) *mlpackage.Var {
		v = m.reshape(v, 1, s, g, 1, n)
		if r := nh / g; r > 1 {
			v = m.Op("tile", map[string]any{"x": v, "reps": m.B.Ints(1, 1, 1, int32(r), 1)}, 1, s, g, r, n)
		}
		return m.swap12(m.reshape(v, 1, s, nh, n))
	}
	bm := perHeadOf(m.slice(xbc, 2, inner, inner+g*n))
	cm := perHeadOf(m.slice(xbc, 2, inner+g*n, inner+2*g*n))

	dtb := m.Get(p+"dt_bias", nh)
	dt = m.Op("add", map[string]any{"x": dt, "y": m.F16s(p+"dt_bias", []int{1, 1, nh}, dtb)}, dt.Shape...)
	dt = m.WideAct(dt, m.softplus)
	if m.opts.Cache > 0 {
		dt = m.Op("mul", map[string]any{"x": dt, "y": m.Input("step_valid", 1, s, 1)}, dt.Shape...)
	}
	alog := m.Get(p+"A_log", nh)
	negA := make([]float32, nh)
	for j, v := range alog {
		negA[j] = float32(-math.Exp(float64(v)))
	}
	decay := m.Op("mul", map[string]any{"x": dt, "y": m.F16s(p+"A_log", []int{1, 1, nh}, negA)}, dt.Shape...)
	decay = m.reshape(m.Op("transpose", map[string]any{"x": decay, "perm": m.B.Ints(0, 2, 1)}, 1, nh, s), 1, nh, s, 1)

	xdt := m.Op("mul", map[string]any{"x": x, "y": m.reshape(dt, 1, s, nh, 1)}, x.Shape...)
	var state *mlpackage.Var
	if m.opts.Cache > 0 {
		state = m.Input(fmt.Sprintf("st_ssm_%d", i), 1, nh, n, hd)
	}
	y, state := m.ssdChunks(cm, bm, m.swap12(xdt), decay, state)
	if m.opts.Cache > 0 {
		m.Output(state, fmt.Sprintf("st_ssm_%d_new", i))
	}
	y = m.swap12(y) // (1, seq, heads, head_dim)
	dv := m.Get(p+"D", nh)
	y = m.Op("add", map[string]any{"x": y, "y": m.Op("mul", map[string]any{"x": x, "y": m.F16s(p+"D", []int{1, 1, nh, 1}, dv)}, x.Shape...)}, y.Shape...)
	y = m.reshape(y, 1, s, inner)
	y = m.Op("mul", map[string]any{"x": y, "y": m.SiLU(z)}, y.Shape...)
	y = m.groupNorm(y, p+"norm.weight", g)
	return m.Linear(y, p+"out_proj.weight", "", m.d)
}

// convolve is the Mamba2 depthwise causal convolution of x (1, seq, conv_dim) with its bias, then
// silu (causal_conv1d_fn): the sequence padded on the left by zeros, or with a cache by the
// kernel-1 rows before the step (win_conv_N, output as the window after the step's tokens).
func (m *builder) convolve(i int, x *mlpackage.Var) *mlpackage.Var {
	c := m.cfg
	p := c.layer(i) + "mixer."
	s, ch, k := m.seq, x.Shape[2], c.ConvKernel
	weight := p + "conv1d.weight"
	cw := m.Get(weight, ch, 1, k)
	w := k - 1
	padded := x
	if w > 0 {
		if m.opts.Cache > 0 {
			win := fmt.Sprintf("win_conv_%d", i)
			prev := m.Input(win, 1, w, ch)
			padded = m.Op("concat", map[string]any{"values": []*mlpackage.Var{prev, x}, "axis": m.B.ScalarI32(1), "interleave": m.B.ScalarBool(false)}, 1, s+w, ch)
			var next *mlpackage.Var
			if s == 1 {
				next = m.slice(padded, 1, 1, w+1) // after the token
			} else {
				pk := m.Input("step_window", 1, w, s+w)
				next = m.Op("matmul", map[string]any{"x": pk, "y": padded, "transpose_x": m.B.ScalarBool(false), "transpose_y": m.B.ScalarBool(false)}, 1, w, ch)
			}
			m.Output(next, win+"_new")
		} else {
			padded = m.Op("pad", map[string]any{"x": x, "pad": m.B.Ints(int32(w), 0, 0, 0), "mode": m.Str("constant"), "constant_val": m.B.ScalarF16(0)}, 1, s+w, ch)
		}
	}
	// y[t] = sum_j cw[j] x[t + j - (k-1)]: tap j reads the padded rows from j
	var y *mlpackage.Var
	for j := range k {
		tap := make([]float32, ch)
		for c := range tap {
			tap[c] = cw[c*k+j]
		}
		term := m.Op("mul", map[string]any{"x": m.slice(padded, 1, j, j+s), "y": m.F16s(fmt.Sprintf("%s.tap%d", weight, j), []int{1, 1, ch}, tap)}, 1, s, ch)
		if y == nil {
			y = term
		} else {
			y = m.Op("add", map[string]any{"x": y, "y": term}, 1, s, ch)
		}
	}
	if c.convBias() {
		y = m.Op("add", map[string]any{"x": y, "y": m.F16s(p+"conv1d.bias", []int{1, 1, ch}, m.Get(p+"conv1d.bias", ch))}, 1, s, ch)
	}
	return m.SiLU(y)
}

// groupNorm is MambaRMSNormGated's norm (norm_before_gate false: the gate is already applied)
// over x (1, seq, n) in g groups of n/g values, each normed alone, times the weight.
func (m *builder) groupNorm(x *mlpackage.Var, name string, g int) *mlpackage.Var {
	s, n := x.Shape[1], x.Shape[2]
	w := m.Get(name, n)
	x4 := m.reshape(x, 1, s, g, n/g)
	sq := m.Op("mul", map[string]any{"x": x4, "y": x4}, x4.Shape...)
	ms := m.Op("reduce_mean", map[string]any{"x": sq, "axes": m.B.Ints(-1), "keep_dims": m.B.ScalarBool(true)}, 1, s, g, 1)
	r := m.Op("rsqrt", map[string]any{"x": ms, "epsilon": m.B.ScalarF16(float32(m.cfg.NormEps))}, ms.Shape...)
	y := m.reshape(m.Op("mul", map[string]any{"x": x4, "y": r}, x4.Shape...), 1, s, n)
	return m.Op("mul", map[string]any{"x": y, "y": m.F16s(name, []int{1, 1, n}, w)}, y.Shape...)
}

// softplus is log(1 + exp(x)) as relu(x) + log(1 + exp(-|x|)) (Qwen3.5's).
func (m *builder) softplus(x *mlpackage.Var) *mlpackage.Var {
	pos := m.Op("relu", map[string]any{"x": x}, x.Shape...)
	neg := m.Op("mul", map[string]any{"x": m.Op("abs", map[string]any{"x": x}, x.Shape...), "y": m.B.ScalarF16(-1)}, x.Shape...)
	tail := m.Op("add", map[string]any{"x": m.Op("exp", map[string]any{"x": neg}, x.Shape...), "y": m.B.ScalarF16(1)}, x.Shape...)
	tail = m.Op("log", map[string]any{"x": tail, "epsilon": m.B.ScalarF16(0)}, x.Shape...)
	return m.Op("add", map[string]any{"x": pos, "y": tail}, x.Shape...)
}

// ssdChunk is the rows of a chunk of ssdChunks.
const ssdChunk = 16

// ssdChunks is the Mamba2 scan (state space duality) over chunks of ssdChunk rows: for each head
// the state S (state x head_dim) decays by exp(a_t) and takes b_t ⊗ v_t, and y_t = c_t S_t:
//
//	S_t = exp(a_t) S_{t-1} + b_tᵀ v_t,   y_t = c_t S_t
//
// the attention-like form of the Gated DeltaNet's chunks (internal/llm/qwen4's deltaRuleChunks)
// without the delta rule's correction: with G_t the sums of a over the chunk up to t,
//
//	y_t = Σ_{j≤t} exp(G_t - G_j) (c_t·b_j) v_j + exp(G_t) c_t S_0
//	S_c = exp(G_c) S_0 + Σ_j exp(G_c - G_j) b_jᵀ v_j
//
// c and b are (1, heads, seq, state), v (x·dt) (1, heads, seq, head_dim), the decay's log a (1,
// heads, seq, 1), the state (1, heads, state, head_dim) or nil for zeros.
func (m *builder) ssdChunks(cq, bk, v, a, state *mlpackage.Var) (o, st *mlpackage.Var) {
	nh, s, n, hd := cq.Shape[1], cq.Shape[2], cq.Shape[3], v.Shape[3]
	mm := func(x, y *mlpackage.Var, tx, ty bool, shape ...int) *mlpackage.Var {
		return m.Op("matmul", map[string]any{"x": x, "y": y, "transpose_x": m.B.ScalarBool(tx), "transpose_y": m.B.ScalarBool(ty)}, shape...)
	}
	op := func(typ string, x, y *mlpackage.Var, shape ...int) *mlpackage.Var {
		return m.Op(typ, map[string]any{"x": x, "y": y}, shape...)
	}
	var outs []*mlpackage.Var
	for at := 0; at < s; at += ssdChunk {
		c := min(ssdChunk, s-at)
		cc, bc, vc := m.slice(cq, 2, at, at+c), m.slice(bk, 2, at, at+c), m.slice(v, 2, at, at+c)
		aRow := m.reshape(m.slice(a, 2, at, at+c), 1, nh, 1, c)
		G := m.reshape(m.Op("linear", map[string]any{"x": aRow, "weight": m.prefixWeights(c, false)}, 1, nh, 1, c), 1, nh, c, 1)
		D := m.reshape(m.Op("linear", map[string]any{"x": aRow, "weight": m.prefixWeights(c, true)}, 1, nh, 1, c*c), 1, nh, c, c)
		D = op("minimum", D, m.B.ScalarF16(0), 1, nh, c, c)
		E := m.Op("exp", map[string]any{"x": D}, 1, nh, c, c)
		gamma := m.Op("exp", map[string]any{"x": G}, 1, nh, c, 1)
		// the step's last row of E: exp(G_c - G_j), the decay of row j's update to the chunk's end
		last := m.slice(E, 2, c-1, c)
		var oc, upd *mlpackage.Var
		if c == 1 {
			// the Neural Engine's matmul of an inner dimension of 1 is wrong: products of broadcasts
			cb := m.Op("reduce_sum", map[string]any{"x": op("mul", cc, bc, 1, nh, 1, n), "axes": m.B.Ints(-1), "keep_dims": m.B.ScalarBool(true)}, 1, nh, 1, 1)
			oc = op("mul", cb, vc, 1, nh, 1, hd)
			upd = op("mul", m.reshape(bc, 1, nh, n, 1), vc, 1, nh, n, hd)
		} else {
			tri := m.triangle(c)
			cb := op("mul", mm(cc, bc, false, true, 1, nh, c, c), op("mul", E, tri, 1, nh, c, c), 1, nh, c, c)
			oc = mm(cb, vc, false, false, 1, nh, c, hd)
			upd = mm(bc, op("mul", vc, m.reshape(last, 1, nh, c, 1), 1, nh, c, hd), true, false, 1, nh, n, hd)
		}
		if state != nil {
			oc = op("add", oc, op("mul", gamma, mm(cc, state, false, false, 1, nh, c, hd), 1, nh, c, hd), 1, nh, c, hd)
			state = op("add", op("mul", state, m.slice(gamma, 2, c-1, c), 1, nh, n, hd), upd, 1, nh, n, hd)
		} else {
			state = upd
		}
		outs = append(outs, oc)
	}
	if len(outs) == 1 {
		return outs[0], state
	}
	return m.Op("concat", map[string]any{"values": outs, "axis": m.B.ScalarI32(2), "interleave": m.B.ScalarBool(false)}, 1, nh, s, hd), state
}

// triangle is the causal mask of a chunk of c rows, its diagonal included (1, 1, c, c).
func (m *builder) triangle(c int) *mlpackage.Var {
	vals := make([]float32, c*c)
	for t := range c {
		for j := 0; j <= t; j++ {
			vals[t*c+j] = 1
		}
	}
	return m.F16s(fmt.Sprintf("ssd_tri_%d", c), []int{1, 1, c, c}, vals)
}

// prefixWeights is the weight of a linear over a row of c values a: their prefix sums (c out), or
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
		return m.F16s(fmt.Sprintf("ssd_prefix_%d", c), []int{c, c}, vals)
	}
	vals := make([]float32, c*c*c)
	for t := range c {
		for j := range c {
			for i := range c {
				vals[(t*c+j)*c+i] = l(t, i) - l(j, i)
			}
		}
	}
	return m.F16s(fmt.Sprintf("ssd_prefix_diff_%d", c), []int{c * c, c}, vals)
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
