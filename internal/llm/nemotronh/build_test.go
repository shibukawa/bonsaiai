package nemotronh

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// tinyJSON is a small Nemotron-H MoE as its checkpoint describes it (Cascade-3's config shrunk):
// every kind of block, Mamba2 first and an E block last as in the release; 8 Mamba2 heads of 4 over
// 2 groups of B and C of 8 states; attention of 4 heads over 2; 8 experts of 32 (2 a token) and a
// shared one of 16; a dense MLP of 24.
const tinyJSON = `{"architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h",
	"hidden_size": 32, "num_hidden_layers": 8, "hybrid_override_pattern": "MEM*EM-E",
	"vocab_size": 48, "layer_norm_epsilon": 1e-5, "norm_eps": 1e-5, "tie_word_embeddings": false,
	"residual_in_fp32": false, "eos_token_id": 11, "mlp_hidden_act": "relu2", "mlp_bias": false,
	"intermediate_size": 24, "attention_bias": false,
	"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
	"mamba_num_heads": 8, "mamba_head_dim": 4, "ssm_state_size": 8, "n_groups": 2, "conv_kernel": 4,
	"use_conv_bias": true, "use_bias": false, "mamba_hidden_act": "silu", "chunk_size": 128,
	"n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
	"moe_shared_expert_intermediate_size": 16, "n_shared_experts": 1, "norm_topk_prob": true,
	"routed_scaling_factor": 2.5, "n_group": 1, "topk_group": 1}`

func tiny(t *testing.T) (*Config, llm.Synthetic) {
	t.Helper()
	c, err := ParseConfig([]byte(tinyJSON))
	if err != nil {
		t.Fatal(err)
	}
	w := llm.NewSynthetic(c)
	// the experts and the bias of their choice, which the programs do not read: the reference and
	// the test's host run them in float64
	for _, l := range c.RoutedLayers() {
		n := c.ExpertNames(l)
		for e := range c.NumExperts {
			w[n.Up(e)] = []int{c.MoEIntermediate, c.HiddenSize}
			w[n.Down(e)] = []int{c.HiddenSize, c.MoEIntermediate}
		}
		w[n.Bias] = []int{c.NumExperts}
	}
	return c, w
}

func round16(v float64) float64 {
	return float64(mlpackage.Float16Value(mlpackage.Float16Bits(float32(v))))
}

func f16(t *testing.T, w llm.Weights, name string) []float64 {
	t.Helper()
	v, _, err := w.Get(name)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = round16(float64(x))
	}
	return out
}

func f64(t *testing.T, w llm.Weights, name string) []float64 {
	t.Helper()
	v, _, err := w.Get(name)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out
}

func sigmoid(x float64) float64  { return 1 / (1 + math.Exp(-x)) }
func silu(x float64) float64     { return x * sigmoid(x) }
func softplus(x float64) float64 { return math.Log1p(math.Exp(x)) }

func matvec(m []float64, rows int, v []float64) []float64 {
	cols := len(v)
	y := make([]float64, rows)
	for r := range y {
		for j := range cols {
			y[r] += m[r*cols+j] * v[j]
		}
	}
	return y
}

// rms is a row normalized times gamma, the epsilon an fp16 constant (NemotronHRMSNorm).
func rms(v, gamma []float64, eps float64) []float64 {
	var ms float64
	for _, a := range v {
		ms += a * a
	}
	k := 1 / math.Sqrt(ms/float64(len(v))+round16(eps))
	out := make([]float64, len(v))
	for i, a := range v {
		out[i] = a * k * gamma[i]
	}
	return out
}

// ref is NemotronHForCausalLM's forward pass written out in float64 from modeling_nemotron_h.py
// over a sequence from position 0: NemotronHBlock with NemotronHMamba2Mixer token by token (the
// recurrence of its cached step: dA = exp(dt A), state = state dA + dt x ⊗ B, y = state C + D x;
// head h reads group h / (heads / n_groups) of B and C, as the CUDA kernels do: torch_forward's
// B.repeat(1, 1, heads / n_groups, 1) tiles the groups instead, which its own cached step does
// not), MambaRMSNormGated (rmsnorm_fn, norm_before_gate false), NemotronHAttention (no RoPE),
// NemotronHMOE with NemotronHTopkRouter, NemotronHMLP (relu2). The weights the programs store in
// fp16 are rounded to fp16 (f16), and so are their constants (-exp(A_log), the epsilons); the
// routed experts are the host's, not rounded. It returns the hidden state after each block and
// the logits.
type ref struct {
	t *testing.T
	c *Config
	w llm.Weights
}

func (r ref) forward(x [][]float64) (hidden [][][]float64, logits [][]float64) {
	c := r.c
	h := x
	for i := range c.NumLayers {
		p := c.layer(i)
		g := f16(r.t, r.w, p+"norm.weight")
		n := make([][]float64, len(h))
		for t, row := range h {
			n[t] = rms(row, g, c.NormEps)
		}
		var o [][]float64
		switch c.Kind(i) {
		case Mamba:
			o = r.mamba(p+"mixer.", n)
		case Attention:
			o = r.attention(p+"mixer.", n)
		case MoE:
			o = make([][]float64, len(n))
			for t := range n {
				o[t] = r.moe(i, n[t])
			}
		case MLP:
			o = make([][]float64, len(n))
			for t := range n {
				o[t] = r.mlp(p+"mixer.", n[t], c.Intermediate)
			}
		}
		next := make([][]float64, len(h))
		for t := range h {
			next[t] = make([]float64, c.HiddenSize)
			for j := range next[t] {
				next[t][j] = h[t][j] + o[t][j]
			}
		}
		h = next
		hidden = append(hidden, h)
	}
	gf := f16(r.t, r.w, prefix+"norm_f.weight")
	head := f16(r.t, r.w, c.Head())
	for _, row := range h {
		logits = append(logits, matvec(head, c.VocabSize, rms(row, gf, c.NormEps)))
	}
	return hidden, logits
}

func (r ref) mamba(p string, n [][]float64) [][]float64 {
	c := r.c
	H, P, N, G, K := c.MambaHeads, c.MambaHeadDim, c.StateSize, c.Groups, c.ConvKernel
	inner, cd := c.Inner(), c.ConvDim()
	in := f16(r.t, r.w, p+"in_proj.weight")
	cw, cb := f16(r.t, r.w, p+"conv1d.weight"), f16(r.t, r.w, p+"conv1d.bias")
	dtb, alog, D := f16(r.t, r.w, p+"dt_bias"), f64(r.t, r.w, p+"A_log"), f16(r.t, r.w, p+"D")
	nw, out := f16(r.t, r.w, p+"norm.weight"), f16(r.t, r.w, p+"out_proj.weight")
	A := make([]float64, H)
	for h := range A {
		A[h] = round16(-math.Exp(alog[h]))
	}
	T := len(n)
	proj := make([][]float64, T)
	for t := range n {
		proj[t] = matvec(in, c.InProj(), n[t])
	}
	state := make([]float64, H*P*N)
	ys := make([][]float64, T)
	for t := range T {
		// the causal convolution of xBC over the rows up to t, its bias, silu
		xbc := make([]float64, cd)
		for ch := range cd {
			v := cb[ch]
			for j := range K {
				if s := t + j - (K - 1); s >= 0 {
					v += cw[ch*K+j] * proj[s][inner+ch]
				}
			}
			xbc[ch] = silu(v)
		}
		x, B, C := xbc[:inner], xbc[inner:inner+G*N], xbc[inner+G*N:]
		z, dt := proj[t][:inner], proj[t][inner+cd:]
		y := make([]float64, inner)
		for h := range H {
			g := h / (H / G)
			d := softplus(dt[h] + dtb[h])
			dA := math.Exp(d * A[h])
			for q := range P {
				xv := x[h*P+q]
				var acc float64
				for s := range N {
					k := (h*P+q)*N + s
					state[k] = state[k]*dA + d*xv*B[g*N+s]
					acc += state[k] * C[g*N+s]
				}
				y[h*P+q] = acc + D[h]*xv
			}
		}
		// rmsnorm_fn with z, norm_before_gate false: (y silu(z)) normed in groups of inner/G
		gs := inner / G
		for j := range y {
			y[j] *= silu(z[j])
		}
		for g := range G {
			part := rms(y[g*gs:(g+1)*gs], nw[g*gs:(g+1)*gs], c.NormEps)
			copy(y[g*gs:], part)
		}
		ys[t] = matvec(out, c.HiddenSize, y)
	}
	return ys
}

func (r ref) attention(p string, n [][]float64) [][]float64 {
	c := r.c
	nh, nkv, hd := c.NumHeads, c.NumKVHeads, c.HeadDim
	wq, wk, wv := f16(r.t, r.w, p+"q_proj.weight"), f16(r.t, r.w, p+"k_proj.weight"), f16(r.t, r.w, p+"v_proj.weight")
	wo := f16(r.t, r.w, p+"o_proj.weight")
	T := len(n)
	q, k, v := make([][]float64, T), make([][]float64, T), make([][]float64, T)
	for t := range n {
		q[t], k[t], v[t] = matvec(wq, nh*hd, n[t]), matvec(wk, nkv*hd, n[t]), matvec(wv, nkv*hd, n[t])
	}
	out := make([][]float64, T)
	for t := range T {
		o := make([]float64, nh*hd)
		for h := range nh {
			kh := h / (nh / nkv) // repeat_kv: each kv head read by consecutive heads
			sc := make([]float64, t+1)
			top := math.Inf(-1)
			for s := range t + 1 {
				var dot float64
				for j := range hd {
					dot += q[t][h*hd+j] * k[s][kh*hd+j]
				}
				sc[s] = dot / math.Sqrt(float64(hd))
				top = math.Max(top, sc[s])
			}
			var sum float64
			for s := range sc {
				sc[s] = math.Exp(sc[s] - top)
				sum += sc[s]
			}
			for s := range sc {
				for j := range hd {
					o[h*hd+j] += sc[s] / sum * v[s][kh*hd+j]
				}
			}
		}
		out[t] = matvec(wo, c.HiddenSize, o)
	}
	return out
}

// mlp is NemotronHMLP under p in fp16: down(relu(up x)²).
func (r ref) mlp(p string, f []float64, inter int) []float64 {
	u := matvec(f16(r.t, r.w, p+"up_proj.weight"), inter, f)
	for j, v := range u {
		v = math.Max(v, 0)
		u[j] = v * v
	}
	return matvec(f16(r.t, r.w, p+"down_proj.weight"), r.c.HiddenSize, u)
}

// moe is NemotronHMOE of E block l on a row f (normed).
func (r ref) moe(l int, f []float64) []float64 {
	c := r.c
	p := c.layer(l) + "mixer."
	E := c.NumExperts
	logits := matvec(f16(r.t, r.w, p+"gate.weight"), E, f)
	bias := f64(r.t, r.w, c.ExpertNames(l).Bias)
	score, key := make([]float64, E), make([]float64, E)
	order := make([]int, E)
	for e, v := range logits {
		score[e] = sigmoid(v)
		key[e] = score[e] + bias[e]
		order[e] = e
	}
	sort.SliceStable(order, func(a, b int) bool { return key[order[a]] > key[order[b]] })
	idx := order[:c.TopK]
	wt := make([]float64, c.TopK)
	var sum float64
	for k, e := range idx {
		wt[k] = score[e]
		sum += wt[k]
	}
	for k := range wt {
		wt[k] = wt[k] / (sum + 1e-20) * c.RoutedScale
	}
	out := r.experts(l, f, idx, wt)
	for j, v := range r.mlp(p+"shared_experts.", f, c.SharedInter) {
		out[j] += v
	}
	return out
}

// experts is the routed experts of E block l on a row f, in float64 from the checkpoint's weights.
func (r ref) experts(l int, f []float64, idx []int, wt []float64) []float64 {
	c := r.c
	n := c.ExpertNames(l)
	out := make([]float64, c.HiddenSize)
	for k, e := range idx {
		u := matvec(f64(r.t, r.w, n.Up(e)), c.MoEIntermediate, f)
		for j, v := range u {
			v = math.Max(v, 0)
			u[j] = v * v
		}
		for j, v := range matvec(f64(r.t, r.w, n.Down(e)), c.HiddenSize, u) {
			out[j] += wt[k] * v
		}
	}
	return out
}

// inputs16 is the tokens' embeddings rounded to fp16, as the programs take them.
func inputs16(t *testing.T, c *Config, w llm.Weights, ids []int32) []float32 {
	t.Helper()
	x, err := llm.Embed(w, c, ids)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range x {
		x[i] = mlpackage.Float16Value(mlpackage.Float16Bits(v))
	}
	return x
}

func rows64(v []float32, w int) [][]float64 {
	out := make([][]float64, len(v)/w)
	for i := range out {
		out[i] = make([]float64, w)
		for j := range w {
			out[i][j] = float64(v[i*w+j])
		}
	}
	return out
}

// buildProgram builds a part and loads it into the CPU interpreter.
func buildProgram(t *testing.T, c llm.Cached, w llm.Weights, opts llm.Options) (p *milcpu.Program, ins, outs []mlpackage.Feature) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "weight.bin")
	blobs, err := mlpackage.NewBlobWriter(path)
	if err != nil {
		t.Fatal(err)
	}
	b := mlpackage.NewBuilder("CoreML8", blobs)
	ins, outs, err = c.BuildCached(b, w, opts)
	if err != nil {
		t.Fatal(err)
	}
	var names []*mlpackage.Var
	for _, o := range outs {
		names = append(names, &mlpackage.Var{Name: o.Name})
	}
	prog := b.Finish(names...)
	if err := blobs.Close(); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	if p, err = milcpu.Load(prog, f); err != nil {
		t.Fatal(err)
	}
	return p, ins, outs
}

// host runs E block layer's experts for the test (as the reference's, in float64) on the parts'
// moe_x_N and moe_logits_N, the experts chosen by the host's routing (experts.Routing.Choose).
func host(t *testing.T, c *Config, w llm.Weights, layer int, xs, logits []float32, rows int) []float32 {
	H, E, K := c.HiddenSize, c.NumExperts, c.TopK
	r := ref{t, c, w}
	bias, _, err := w.Get(c.ExpertNames(layer).Bias)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, rows*H)
	for row := range rows {
		idx, wt := make([]int, K), make([]float32, K)
		c.Routing().Choose(logits[row*E:(row+1)*E], bias, idx, wt)
		f := make([]float64, H)
		for j := range f {
			f[j] = float64(xs[row*H+j])
		}
		w64 := make([]float64, K)
		for k := range wt {
			w64[k] = float64(wt[k])
		}
		for j, v := range r.experts(layer, f, idx, w64) {
			out[row*H+j] = float32(v)
		}
	}
	return out
}

type part struct {
	plan llm.Part
	p    *milcpu.Program
	ins  []mlpackage.Feature
	outs []mlpackage.Feature
}

// partsOf builds the parts llm.PlanRouted cuts for opts.
func partsOf(t *testing.T, c *Config, w llm.Weights, opts llm.Options) []part {
	t.Helper()
	plan, err := llm.PlanRouted(c, opts, 1<<40)
	if err != nil {
		t.Fatal(err)
	}
	var ps []part
	for _, pl := range plan {
		o := opts
		o.Start, o.Layers = pl.Start, pl.Layers
		p, ins, outs := buildProgram(t, c, w, o)
		ps = append(ps, part{pl, p, ins, outs})
	}
	return ps
}

// chain runs a step through the parts: x the step's embeddings, vals the other inputs (the step's
// inputs and the state, which it does not change), and the host's experts between the parts. It
// returns y of the last part, every output by name, and the hidden state after each E block (its
// part's x plus the experts' output, rows of the step), by block.
func chain(t *testing.T, c *Config, w llm.Weights, parts []part, x []float32, vals map[string][]float32, rows int) (y []float32, outs map[string][]float32, hidden map[int][]float32) {
	t.Helper()
	outs, hidden = map[string][]float32{}, map[int][]float32{}
	cur := x
	for _, pt := range parts {
		in := map[string]milcpu.Tensor{}
		for _, f := range pt.ins {
			v := cur
			if f.Name != "x" {
				var ok bool
				if v, ok = outs[f.Name]; !ok {
					if v, ok = vals[f.Name]; !ok {
						t.Fatalf("part %+v: no value for its input %s", pt.plan, f.Name)
					}
				}
			}
			in[f.Name] = milcpu.Tensor{Shape: f.Shape, Data: v}
		}
		if l := pt.plan.Start; pt.plan.Layers != llm.NoLayers && c.Kind(l) == MoE {
			moe := outs[fmt.Sprintf("moe_o_%d", l)]
			h := make([]float32, len(cur))
			for j := range h {
				h[j] = cur[j] + moe[j]
			}
			hidden[l] = h
		}
		res, err := pt.p.Run(in, milcpu.Options{})
		if err != nil {
			t.Fatalf("part %+v: %v", pt.plan, err)
		}
		for _, f := range pt.outs[1:] {
			outs[f.Name] = res[f.Name].Data
		}
		cur = res[pt.outs[0].Name].Data
		for _, f := range pt.outs {
			if n, ok := strings.CutPrefix(f.Name, "moe_logits_"); ok {
				var l int
				fmt.Sscan(n, &l)
				outs["moe_o_"+n] = host(t, c, w, l, outs["moe_x_"+n], outs[f.Name], rows)
			}
		}
	}
	return cur, outs, hidden
}

func relErr64(got []float32, ref [][]float64, w int) float64 {
	var se, sr float64
	for i, row := range ref {
		for j, r := range row {
			e := float64(got[i*w+j]) - r
			se += e * e
			sr += r * r
		}
	}
	return math.Sqrt(se / sr)
}

// ids is longer than a chunk of the scan (ssdChunk), so that a chunk starts from the state of
// the one before.
var ids = []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6}

// The parts, chained with the host's experts, compute the reference's hidden state after each E
// block and its logits.
func TestAgainstFP64(t *testing.T) {
	c, w := tiny(t)
	x := inputs16(t, c, w, ids)
	hidden, want := ref{t, c, w}.forward(rows64(x, c.HiddenSize))
	parts := partsOf(t, c, w, llm.Options{Seq: len(ids), Format: "fp16", FormatFor: []string{"lm_head=fp16"}})
	if len(parts) != len(c.RoutedLayers())+1 {
		t.Fatalf("%d parts, want one before each E block and one after the first", len(parts))
	}
	got, _, hs := chain(t, c, w, parts, x, nil, len(ids))
	for _, l := range c.RoutedLayers() {
		e := relErr64(hs[l], hidden[l], c.HiddenSize)
		if e > 1e-4 {
			t.Errorf("block %d: relative error %g against the reference", l, e)
		}
	}
	e := relErr64(got, want, c.VocabSize)
	if e > 1e-4 {
		t.Errorf("logits: relative error %g against the reference", e)
	}
	t.Logf("logits: relative error %.2g", e)
}

// The parts of one block after another: a part of NoHead after the last block gives the hidden
// state before the final norm, and the parts up to each E block the hidden state the reference
// has entering it plus the shared expert's output (moe_x_N is its norm).
func TestPartsOneByOne(t *testing.T) {
	c, w := tiny(t)
	x := inputs16(t, c, w, ids)
	hidden, _ := ref{t, c, w}.forward(rows64(x, c.HiddenSize))
	parts := partsOf(t, c, w, llm.Options{Seq: len(ids), Format: "fp16", NoHead: true})
	got, outs, _ := chain(t, c, w, parts, x, nil, len(ids))
	if e := relErr64(got, hidden[c.NumLayers-1], c.HiddenSize); e > 1e-4 {
		t.Errorf("after the last block: relative error %g against the reference", e)
	}
	for _, l := range c.RoutedLayers() {
		prev := rows64(x, c.HiddenSize)
		if l > 0 {
			prev = hidden[l-1]
		}
		g := f16(t, w, c.layer(l)+"norm.weight")
		var normed [][]float64
		for _, row := range prev {
			normed = append(normed, rms(row, g, c.NormEps))
		}
		if e := relErr64(outs[fmt.Sprintf("moe_x_%d", l)], normed, c.HiddenSize); e > 1e-4 {
			t.Errorf("moe_x_%d: relative error %g against the reference", l, e)
		}
	}
}

// Steps with the state the host keeps (the KV cache, the convolutions' windows, the scan's state)
// give the logits of the whole sequence at once: steps of 3 tokens, of 4 with padded steps in the
// middle (the padded rows leave the state as it is), and of a token.
func TestCachedSteps(t *testing.T) {
	for _, tc := range []struct {
		q     int
		valid []int // the tokens of each step, the rest of the step padded
	}{
		{3, nil},
		{4, []int{4, 2, 4, 1, 3, 4, 3}},
		{1, nil},
	} {
		t.Run(fmt.Sprint(tc.q), func(t *testing.T) { testCachedSteps(t, tc.q, 24, tc.valid) })
	}
}

func testCachedSteps(t *testing.T, q, cache int, steps []int) {
	c, w := tiny(t)
	x := inputs16(t, c, w, ids)
	_, want := ref{t, c, w}.forward(rows64(x, c.HiddenSize))
	parts := partsOf(t, c, w, llm.Options{Seq: q, Cache: cache, Format: "fp16", FormatFor: []string{"lm_head=fp16"}})
	d := c.HiddenSize
	state := map[string][]float32{}
	shapes := map[string][]int{}
	for _, pt := range parts {
		for _, f := range pt.ins {
			if llm.CacheInput(f.Name) {
				n := 1
				for _, s := range f.Shape {
					n *= s
				}
				state[f.Name], shapes[f.Name] = make([]float32, n), f.Shape
			}
		}
	}
	var got []float32
	for pos, step := 0, 0; pos < len(ids); step++ {
		valid := min(q, len(ids)-pos)
		if step < len(steps) {
			valid = min(steps[step], valid)
		}
		xs := make([]float32, q*d)
		copy(xs, x[pos*d:(pos+valid)*d])
		vals := c.StepInputs(pos, valid, q, cache)
		for k, v := range state {
			vals[k] = v
		}
		y, outs, _ := chain(t, c, w, parts, xs, vals, q)
		got = append(got, y[:valid*c.VocabSize]...)
		for name, v := range state {
			nv, ok := outs[name+"_new"]
			if !ok {
				t.Fatalf("no output %s_new", name)
			}
			if strings.HasPrefix(name, "kv_") {
				// (1, heads, cache, hd) written at the step's positions
				sh := shapes[name]
				heads, hd := sh[1], sh[3]
				for hh := range heads {
					for r := range valid {
						copy(v[(hh*cache+pos+r)*hd:(hh*cache+pos+r+1)*hd], nv[(hh*q+r)*hd:(hh*q+r+1)*hd])
					}
				}
			} else {
				copy(v, nv)
			}
		}
		pos += valid
	}
	e := relErr64(got, want, c.VocabSize)
	if e > 1e-4 {
		t.Errorf("logits of the steps: relative error %g against the reference", e)
	}
	t.Logf("relative error %.2g", e)
}

// ParseConfig rejects the settings the conversion does not handle.
func TestParseConfigRejects(t *testing.T) {
	for _, bad := range []struct{ key, val string }{
		{`"hybrid_override_pattern": "MEM*EM-E"`, `"hybrid_override_pattern": "MEM*EM-"`},
		{`"hybrid_override_pattern": "MEM*EM-E"`, `"hybrid_override_pattern": "MXM*EM-E"`},
		{`"hybrid_override_pattern": "MEM*EM-E"`, `"hybrid_override_pattern": "MMM*MM-M"`},
		{`"mlp_hidden_act": "relu2"`, `"mlp_hidden_act": "silu"`},
		{`"mamba_hidden_act": "silu"`, `"mamba_hidden_act": "gelu"`},
		{`"mlp_bias": false`, `"mlp_bias": true`},
		{`"attention_bias": false`, `"attention_bias": true`},
		{`"use_bias": false`, `"use_bias": true`},
		{`"residual_in_fp32": false`, `"residual_in_fp32": true`},
		{`"n_groups": 2`, `"n_groups": 3`},
		{`"num_key_value_heads": 2`, `"num_key_value_heads": 3`},
		{`"norm_topk_prob": true`, `"norm_topk_prob": false`},
		{`"n_group": 1`, `"n_group": 2`},
		{`"moe_intermediate_size": 32`, `"moe_intermediate_size": 24`},
		{`"n_shared_experts": 1`, `"n_shared_experts": 2`},
		{`"num_experts_per_tok": 2`, `"num_experts_per_tok": 9`},
		{`"chunk_size": 128`, `"chunk_size": 128, "time_step_limit": [0.001, 0.1]`},
		{`"model_type": "nemotron_h"`, `"model_type": "nemotron"`},
	} {
		raw := strings.Replace(tinyJSON, bad.key, bad.val, 1)
		if raw == tinyJSON {
			t.Fatalf("%s is not in the config", bad.key)
		}
		if _, err := ParseConfig([]byte(raw)); err == nil {
			t.Errorf("%s: accepted", bad.val)
		}
	}
	// the release's dt limit, (0, inf), clamps nothing
	ok := strings.Replace(tinyJSON, `"chunk_size": 128`, `"chunk_size": 128, "time_step_limit": [0.0, 1e300]`, 1)
	if _, err := ParseConfig([]byte(ok)); err != nil {
		t.Errorf("time_step_limit (0, inf): %v", err)
	}
}

// A part of several blocks that holds an E block's experts, and one split at the attention, are
// not built.
func TestBuildRejects(t *testing.T) {
	c, w := tiny(t)
	for _, opts := range []llm.Options{
		{Seq: 4, Start: 1, Layers: 4}, // E block 4 inside
		{Seq: 1, Cache: 16, Paged: 8, Start: 1, Layers: 3},
		{Seq: 4, Start: 2, Layers: 1}, // ends at a Mamba2 block
	} {
		b := mlpackage.NewBuilder("CoreML8", nil)
		if _, _, err := c.BuildCached(b, w, opts); err == nil {
			t.Errorf("%+v: built", opts)
		}
	}
}
