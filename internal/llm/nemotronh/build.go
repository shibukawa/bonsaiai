package nemotronh

import (
	"fmt"
	"math"

	"github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// builder writes a part of the model (blocks.RoutedBuilder). Its inputs and outputs besides x and
// y, with opts.Cache (llm.Cached):
//
//   - kv_k_N, kv_v_N (1, kv heads, cache, head_dim) and outputs kv_k_N_new, kv_v_N_new: the KV
//     cache of attention layer N, with mask_attention (1, 1, seq, cache+seq); split at the
//     attention (opts.Paged) the host attends: a part ending where layer N begins outputs its
//     queries attn_q_N and the step's keys and values, the next takes attn_o_N (1, heads, seq,
//     head_dim)
//   - win_conv_N (1, ConvKernel-1, conv channels) and output win_conv_N_new: the last rows of
//     Mamba layer N's x, B and C before its convolution, the window after the step's valid tokens
//     (picked by step_window with more than a row a step)
//   - st_rec_N (1, Mamba heads, ssm_state_size, mamba_head_dim) and output st_rec_N_new: Mamba
//     layer N's state, the state after the step's valid tokens (step_valid)
//   - moe_x_N, moe_logits_N outputs and moe_o_N input around MoE layer N's routed experts
type builder struct {
	*blocks.Graph
	cfg  *Config
	opts llm.Options
	seq  int
	d    int
}

func (m *builder) IsRouted(i int) bool { return m.cfg.Kind(i) == MoELayer }

func (m *builder) IsPaged(i int) bool {
	return m.opts.Paged > 0 && m.opts.Cache > 0 && m.cfg.Kind(i) == Attention
}

// Mixer is layer i's token mixer (Mamba-2 or attention) after its norm, added to the residual h;
// an MoE or MLP layer is h as it is (its block is MoEHead's or DenseFFN's).
func (m *builder) Mixer(i int, h *mlpackage.Var) *mlpackage.Var {
	var o *mlpackage.Var
	switch m.cfg.Kind(i) {
	case Mamba:
		o = m.mamba(i, m.norm(h, layer(i)+"norm.weight"))
	case Attention:
		o = m.attention(i, m.norm(h, layer(i)+"norm.weight"))
	default:
		return h
	}
	return m.add(o, h)
}

// DenseFFN is an MLP layer's block added to h; any other layer is h as it is.
func (m *builder) DenseFFN(i int, h *mlpackage.Var) *mlpackage.Var {
	if m.cfg.Kind(i) != MLP {
		return h
	}
	p := layer(i) + "mixer."
	f := m.norm(h, layer(i)+"norm.weight")
	return m.add(m.relu2MLP(f, p+"up_proj.weight", p+"down_proj.weight", m.cfg.Intermediate), h)
}

func (m *builder) BeforeAttention(i int, h *mlpackage.Var) {
	q, k, v := m.qkv(i, m.norm(h, layer(i)+"norm.weight"))
	m.EmitPagedQKV(i, q, k, v)
}

func (m *builder) AfterAttention(i int) *mlpackage.Var {
	o := m.Input(fmt.Sprintf("attn_o_%d", i), 1, m.cfg.NumHeads, m.seq, m.cfg.HeadDim)
	return m.attnOutput(i, o)
}

// MoEHead is NemotronHMOE of layer i on the residual h, but for the routed experts: it outputs the
// norm's output moe_x_N and the router's logits moe_logits_N (in fp16: the choice turns on small
// differences of them), and returns h plus the shared expert's output, to which the host adds the
// routed experts' (moe_o_N).
func (m *builder) MoEHead(i int, h *mlpackage.Var) *mlpackage.Var {
	f := m.norm(h, layer(i)+"norm.weight")
	m.EmitMoERouter(i, f, layer(i)+"mixer.gate.weight", "", m.cfg.NumExperts)
	if dev.On("moe.parallel-shared") {
		return h
	}
	return m.add(h, m.SharedExpert(i, f))
}

// SharedExpert is layer i's shared expert on the normed f.
func (m *builder) SharedExpert(i int, f *mlpackage.Var) *mlpackage.Var {
	p := layer(i) + "mixer.shared_experts."
	return m.relu2MLP(f, p+"up_proj.weight", p+"down_proj.weight", m.cfg.SharedIntermediate)
}

func (m *builder) FinalNorm(h *mlpackage.Var) *mlpackage.Var { return m.norm(h, m.cfg.finalNorm()) }

// norm is NemotronHRMSNorm: x normalized times w.
func (m *builder) norm(x *mlpackage.Var, name string) *mlpackage.Var {
	return m.RMSNorm(x, name, x.Shape[len(x.Shape)-1], m.cfg.NormEps, 1)
}

func (m *builder) add(x, y *mlpackage.Var) *mlpackage.Var {
	return m.Op("add", map[string]any{"x": x, "y": y}, x.Shape...)
}

func (m *builder) mul(x, y *mlpackage.Var, shape ...int) *mlpackage.Var {
	if len(shape) == 0 {
		shape = x.Shape
	}
	return m.Op("mul", map[string]any{"x": x, "y": y}, shape...)
}

// relu2MLP is NemotronHMLP: down(relu(up(x))²).
func (m *builder) relu2MLP(x *mlpackage.Var, up, down string, inter int) *mlpackage.Var {
	u := m.Op("relu", map[string]any{"x": m.Linear(x, up, "", inter)}, x.Shape[0], x.Shape[1], inter)
	return m.Linear(m.mul(u, u), down, "", m.d)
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

func (m *builder) matmul(x, y *mlpackage.Var, tx, ty bool, shape ...int) *mlpackage.Var {
	return m.Op("matmul", map[string]any{"x": x, "y": y, "transpose_x": m.B.ScalarBool(tx), "transpose_y": m.B.ScalarBool(ty)}, shape...)
}

// attention is NemotronHAttention: grouped query attention with no positional encoding (the
// release's rope_theta is not read by its modeling code), causal, scaled by 1/sqrt(head_dim).
func (m *builder) attention(i int, h *mlpackage.Var) *mlpackage.Var {
	q, k, v := m.qkv(i, h)
	nkv, hd, s := m.cfg.NumKVHeads, m.cfg.HeadDim, m.seq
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
		mask := m.Input("mask_attention", 1, 1, s, t+s)
		o = m.SDPAGrouped(q, k, v, 1/math.Sqrt(float64(hd)), func() *mlpackage.Var { return mask })
	} else {
		o = m.Attention(q, k, v, "mask_attention", 0)
	}
	return m.attnOutput(i, o)
}

// qkv is the attention's queries (1, heads, seq, head_dim), keys and values (1, kv heads, seq,
// head_dim) from the normed hidden state.
func (m *builder) qkv(i int, h *mlpackage.Var) (q, k, v *mlpackage.Var) {
	p := layer(i) + "mixer."
	s, nh, nkv, hd := m.seq, m.cfg.NumHeads, m.cfg.NumKVHeads, m.cfg.HeadDim
	q = m.swap12(m.reshape(m.Linear(h, p+"q_proj.weight", "", nh*hd), 1, s, nh, hd))
	k = m.swap12(m.reshape(m.Linear(h, p+"k_proj.weight", "", nkv*hd), 1, s, nkv, hd))
	v = m.swap12(m.reshape(m.Linear(h, p+"v_proj.weight", "", nkv*hd), 1, s, nkv, hd))
	return q, k, v
}

// attnOutput is o (1, heads, seq, head_dim) through o_proj.
func (m *builder) attnOutput(i int, o *mlpackage.Var) *mlpackage.Var {
	nh, hd := m.cfg.NumHeads, m.cfg.HeadDim
	o = m.reshape(m.swap12(o), 1, m.seq, nh*hd)
	return m.Linear(o, layer(i)+"mixer.o_proj.weight", "", m.d)
}

// mamba is NemotronHMamba2Mixer (its torch_forward): in_proj gives the gate z, x, B, C and dt; a
// depthwise causal convolution and silu run over x, B and C; dt is softplus(dt + dt_bias) a head.
// Each head's state S (state size, head size) decays by exp(dt·A), A = -exp(A_log), and takes
// B^T (dt·x); the output is C S plus D·x, times silu(z), RMS normed in n_groups groups
// (MambaRMSNormGated with the gate before the norm) and through out_proj. B and C are shared by
// consecutive heads: head h reads group h / (heads / n_groups), as the CUDA kernels
// (mamba_chunk_scan_combined) and torch_forward's single token path have it (its path over a
// sequence repeats the groups the other way round, which the release was not trained with).
func (m *builder) mamba(i int, h *mlpackage.Var) *mlpackage.Var {
	p := layer(i) + "mixer."
	c := m.cfg
	s, I, G, N, H, P := m.seq, c.mambaInter(), c.NGroups, c.StateSize, c.MambaHeads, c.MambaHeadDim
	in := p + "in_proj.weight"
	z := m.LinearRows(h, in, 0, I)
	xbc := m.conv(i, m.LinearRows(h, in, I, I+c.convDim()))
	// dt in fp16: each head's decay over the whole sequence turns on it
	dtw := m.Get(in, c.inProj(), m.d)[(I+c.convDim())*m.d:]
	dt := m.Op("linear", map[string]any{"x": h, "weight": m.F16s(p+"dt_proj", []int{H, m.d}, dtw)}, 1, s, H)

	x := m.slice(xbc, 2, 0, I)
	b := m.slice(xbc, 2, I, I+G*N)
	cc := m.slice(xbc, 2, I+G*N, I+2*G*N)

	dt = m.add(dt, m.F16s(p+"dt_bias", []int{1, 1, H}, m.Get(p+"dt_bias", H)))
	dt = m.WideAct(dt, m.softplus)
	if !math.IsInf(c.mambaLimit, 1) {
		dt = m.Op("minimum", map[string]any{"x": dt, "y": m.B.ScalarF16(float32(c.mambaLimit))}, dt.Shape...)
	}
	if m.opts.Cache > 0 {
		// padding rows: dt 0 leaves the state as it is (no decay, nothing written)
		dt = m.mul(dt, m.Input("step_valid", 1, s, 1))
	}
	alog := m.Get(p+"A_log", H)
	negA := make([]float32, H)
	for j, v := range alog {
		negA[j] = float32(-math.Exp(float64(v)))
	}
	g := m.mul(dt, m.F16s(p+"A", []int{1, 1, H}, negA)) // the log of the decay, (1, s, H)

	xh := m.reshape(x, 1, s, H, P)
	v := m.swap12(m.mul(xh, m.reshape(dt, 1, s, H, 1)))
	repeat := func(y *mlpackage.Var) *mlpackage.Var { // (1, s, G*N) -> (1, H, s, N)
		y = m.reshape(y, 1, s, G, 1, N)
		if r := H / G; r > 1 {
			y = m.Op("tile", map[string]any{"x": y, "reps": m.B.Ints(1, 1, 1, int32(r), 1)}, 1, s, G, r, N)
		}
		return m.swap12(m.reshape(y, 1, s, H, N))
	}
	k, q := repeat(b), repeat(cc)
	perHead := m.reshape(m.Op("transpose", map[string]any{"x": g, "perm": m.B.Ints(0, 2, 1)}, 1, H, s), 1, H, s, 1)

	var state *mlpackage.Var
	if m.opts.Cache > 0 {
		state = m.Input(fmt.Sprintf("st_rec_%d", i), 1, H, N, P)
	}
	o, state := m.ssdChunks(q, k, v, perHead, state)
	if m.opts.Cache > 0 {
		m.Output(state, fmt.Sprintf("st_rec_%d_new", i))
	}

	// y = o + D x, times silu(z), normed over each group of I/G channels, times the norm's weight
	y := m.add(m.swap12(o), m.mul(xh, m.F16s(p+"D", []int{1, 1, H, 1}, m.Get(p+"D", H))))
	y = m.mul(m.reshape(y, 1, s, I), m.SiLU(z))
	ones := make([]float32, I/G)
	for j := range ones {
		ones[j] = 1
	}
	y = m.RMSNormWith(m.reshape(y, 1, s, G, I/G), p+"norm.group", ones, c.NormEps, 1)
	y = m.mul(m.reshape(y, 1, s, I), m.F16s(p+"norm.weight", []int{1, 1, I}, m.Get(p+"norm.weight", I)))
	return m.Linear(y, p+"out_proj.weight", "", m.d)
}

// softplus is log(1 + exp(x)) written as relu(x) + log(1 + exp(-|x|)), which neither overflows
// nor underflows in fp16 (the Neural Engine's own softplus gives 0 where it should not: qwen35's
// softplus).
func (m *builder) softplus(x *mlpackage.Var) *mlpackage.Var {
	pos := m.Op("relu", map[string]any{"x": x}, x.Shape...)
	neg := m.mul(m.Op("abs", map[string]any{"x": x}, x.Shape...), m.B.ScalarF16(-1))
	tail := m.Op("add", map[string]any{"x": m.Op("exp", map[string]any{"x": neg}, x.Shape...), "y": m.B.ScalarF16(1)}, x.Shape...)
	tail = m.Op("log", map[string]any{"x": tail, "epsilon": m.B.ScalarF16(0)}, x.Shape...)
	return m.add(pos, tail)
}

// conv is the Mamba mixer's depthwise causal convolution (conv1d, with its bias) over x, B and C
// (1, seq, channels), then silu: ConvKernel shifted multiply adds over the sequence padded on the
// left by zeros, or with a cache by the window before the step (win_conv_N).
func (m *builder) conv(i int, x *mlpackage.Var) *mlpackage.Var {
	p := layer(i) + "mixer."
	s, ch, k := m.seq, x.Shape[2], m.cfg.ConvKernel
	cw := m.Get(p+"conv1d.weight", ch, 1, k)
	padded := x
	if k > 1 {
		if m.opts.Cache > 0 {
			win := m.Input(fmt.Sprintf("win_conv_%d", i), 1, k-1, ch)
			padded = m.Op("concat", map[string]any{"values": []*mlpackage.Var{win, x}, "axis": m.B.ScalarI32(1), "interleave": m.B.ScalarBool(false)}, 1, s+k-1, ch)
			var next *mlpackage.Var
			if s == 1 {
				next = m.slice(padded, 1, 1, k)
			} else {
				// the k-1 rows ending at the step's last valid token (PagedStepInputs)
				pick := m.Input("step_window", 1, k-1, s+k-1)
				next = m.matmul(pick, padded, false, false, 1, k-1, ch)
			}
			m.Output(next, fmt.Sprintf("win_conv_%d_new", i))
		} else {
			padded = m.Op("pad", map[string]any{"x": x, "pad": m.B.Ints(int32(k-1), 0, 0, 0), "mode": m.Str("constant"), "constant_val": m.B.ScalarF16(0)}, 1, s+k-1, ch)
		}
	}
	// y[t] = bias + sum_j w[j] * x[t + j - (k-1)]
	var y *mlpackage.Var
	for j := range k {
		tap := make([]float32, ch)
		for c := range tap {
			tap[c] = cw[c*k+j]
		}
		term := m.mul(m.slice(padded, 1, j, j+s), m.F16s(fmt.Sprintf("%sconv1d.weight.tap%d", p, j), []int{1, 1, ch}, tap), 1, s, ch)
		if y == nil {
			y = term
		} else {
			y = m.add(y, term)
		}
	}
	if m.cfg.convBias() {
		y = m.add(y, m.F16s(p+"conv1d.bias", []int{1, 1, ch}, m.Get(p+"conv1d.bias", ch)))
	}
	return m.SiLU(y)
}

// ssdChunk is the rows of a chunk of ssdChunks.
const ssdChunk = 8

// ssdChunks is the Mamba-2 recurrence (state space duality) over q = C, k = B (1, heads, seq,
// state), v = dt·x (1, heads, seq, head size) and the log of the decay g = dt·A (1, heads, seq,
// 1), from the state S (1, heads, state, head size), nil for zeros, one row after the other:
//
//	S = S * exp(g_t) + k_t^T v_t;  o_t = q_t S
//
// It is computed over chunks of ssdChunk rows, with G_t = g_1 + ... + g_t within a chunk and
// Γ_t = exp(G_t) (the chunked form of the gated delta rule of qwen35 without the delta):
//
//	O = diag(Γ) Q S0 + (Q K^T .* exp(G_t - G_j) [j <= t]) V
//	S_c = Γ_c S0 + K^T (exp(G_c - G_j) v_j)
//
// exp(G_t - G_j) is at most 1 where it is used; above the diagonal it is masked, computed of
// min(G_t - G_j, 0) so that it does not overflow. Padding rows (g 0, v 0) leave the state as it is.
func (m *builder) ssdChunks(q, k, v, g, state *mlpackage.Var) (o, st *mlpackage.Var) {
	H, s, N, P := q.Shape[1], q.Shape[2], q.Shape[3], v.Shape[3]
	tri := func(c int) *mlpackage.Var { // ones on and below the diagonal
		vals := make([]float32, c*c)
		for t := range c {
			for j := range t + 1 {
				vals[t*c+j] = 1
			}
		}
		return m.F16s(fmt.Sprintf("ssd_incl_%d", c), []int{1, 1, c, c}, vals)
	}
	var outs []*mlpackage.Var
	for a := 0; a < s; a += ssdChunk {
		c := min(ssdChunk, s-a)
		qc, kc, vc, gc := m.slice(q, 2, a, a+c), m.slice(k, 2, a, a+c), m.slice(v, 2, a, a+c), m.slice(g, 2, a, a+c)
		// the prefix sums G and their differences D_tj = G_t - G_j as linears over the row of g
		gRow := m.reshape(gc, 1, H, 1, c)
		G := m.reshape(m.Op("linear", map[string]any{"x": gRow, "weight": m.prefixWeights(c, false)}, 1, H, 1, c), 1, H, c, 1)
		D := m.reshape(m.Op("linear", map[string]any{"x": gRow, "weight": m.prefixWeights(c, true)}, 1, H, 1, c*c), 1, H, c, c)
		D = m.Op("minimum", map[string]any{"x": D, "y": m.B.ScalarF16(0)}, 1, H, c, c)
		E := m.Op("exp", map[string]any{"x": D}, 1, H, c, c)
		gamma := m.Op("exp", map[string]any{"x": G}, 1, H, c, 1)
		qk := m.mul(m.matmul(qc, kc, false, true, 1, H, c, c), m.mul(E, tri(c), 1, H, c, c), 1, H, c, c)
		var oc *mlpackage.Var
		if c == 1 {
			// (1 x 1) times (1 x P) as a broadcast multiply: the Neural Engine gets the matmul of
			// an inner dimension of 1 wrong (qwen35's deltaRuleChunks)
			oc = m.mul(qk, vc, 1, H, c, P)
		} else {
			oc = m.matmul(qk, vc, false, false, 1, H, c, P)
		}
		if state != nil {
			oc = m.add(oc, m.mul(gamma, m.matmul(qc, state, false, false, 1, H, c, P), 1, H, c, P))
		}
		outs = append(outs, oc)
		last := m.reshape(m.slice(E, 2, c-1, c), 1, H, c, 1)
		upd := m.matmul(kc, m.mul(vc, last, 1, H, c, P), true, false, 1, H, N, P)
		if state == nil {
			state = upd
		} else {
			state = m.add(m.mul(state, m.slice(gamma, 2, c-1, c), 1, H, N, P), upd)
		}
	}
	if len(outs) == 1 {
		return outs[0], state
	}
	return m.Op("concat", map[string]any{"values": outs, "axis": m.B.ScalarI32(2), "interleave": m.B.ScalarBool(false)}, 1, H, s, P), state
}

// prefixWeights is the weight (out, c) of a linear over a row of c values g: their prefix sums
// G_t = g_1 + ... + g_t (c out), or with diff the differences G_t - G_j (c * c out, row t * c + j).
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
