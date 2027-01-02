package nemotronh

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"google.golang.org/protobuf/proto"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// tinyJSON is a small Nemotron-H as its checkpoint describes it (Nemotron-Labs-Cascade-3-30B-A3B's
// config shrunk): every layer kind, an attention layer after a Mamba layer and before an MoE layer
// as the release has them, a Mamba layer right after an MoE one, an MLP layer, GQA (4 heads on 2),
// Mamba heads in two groups, 8 experts of which 2 a token and a shared expert.
const tinyJSON = `{"architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h",
	"hidden_size": 32, "num_hidden_layers": 8, "hybrid_override_pattern": "MEM*E-ME", "vocab_size": 48,
	"layer_norm_epsilon": 1e-5, "tie_word_embeddings": false, "max_position_embeddings": 4096,
	"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "attention_bias": false,
	"mamba_num_heads": 8, "mamba_head_dim": 4, "ssm_state_size": 16, "n_groups": 2, "conv_kernel": 4,
	"use_conv_bias": true, "mamba_hidden_act": "silu", "mamba_proj_bias": false, "use_bias": false, "chunk_size": 128,
	"residual_in_fp32": false, "mlp_hidden_act": "relu2", "mlp_bias": false, "intermediate_size": 16,
	"n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
	"moe_shared_expert_intermediate_size": 16, "n_shared_experts": 1, "norm_topk_prob": true,
	"routed_scaling_factor": 2.5, "n_group": 1, "topk_group": 1, "rope_theta": 10000}`

func tiny(t *testing.T) (*Config, llm.Synthetic) {
	t.Helper()
	c, err := ParseConfig([]byte(tinyJSON))
	if err != nil {
		t.Fatal(err)
	}
	w := llm.NewSynthetic(c)
	// the routed experts and the correction bias, which the programs do not read: the reference
	// and the test's host run them in float64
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

func get(t *testing.T, w llm.Weights, name string) []float64 {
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

// f16 is a tensor as the programs store it, rounded to fp16.
func f16(t *testing.T, w llm.Weights, name string) []float64 {
	v := get(t, w, name)
	for i := range v {
		v[i] = round16(v[i])
	}
	return v
}

func sigmoid(x float64) float64  { return 1 / (1 + math.Exp(-x)) }
func silu(x float64) float64     { return x * sigmoid(x) }
func softplus(x float64) float64 { return math.Log1p(math.Exp(x)) }
func relu2(x float64) float64    { return math.Pow(math.Max(x, 0), 2) }

// mv is the matrix m (rows, len(x)) times x.
func mv(m []float64, rows int, x []float64) []float64 {
	y := make([]float64, rows)
	for r := range y {
		for j, v := range x {
			y[r] += m[r*len(x)+j] * v
		}
	}
	return y
}

// rms is NemotronHRMSNorm over x with the weight w.
func rms(x, w []float64, eps float64) []float64 {
	var ss float64
	for _, v := range x {
		ss += v * v
	}
	r := 1 / math.Sqrt(ss/float64(len(x))+eps)
	y := make([]float64, len(x))
	for i, v := range x {
		y[i] = v * r * w[i]
	}
	return y
}

// reference is NemotronHForCausalLM's forward pass written out in float64 from
// modeling_nemotron_h.py (Nemotron-Labs-Cascade-3-30B-A3B's): every block the residual plus the
// block of the RMS normed hidden state; the hidden state after layer stop, or with stop < 0 the
// final norm's output. The weights the programs store in fp16 are rounded to fp16; the routed
// experts are the host's, not rounded.
func reference(t *testing.T, c *Config, w llm.Weights, x []float32, stop int) [][]float64 {
	d := c.HiddenSize
	h := make([][]float64, len(x)/d)
	for i := range h {
		h[i] = make([]float64, d)
		for j := range h[i] {
			h[i][j] = float64(x[i*d+j])
		}
	}
	for l := range c.NumLayers {
		p := layer(l)
		nw := f16(t, w, p+"norm.weight")
		n := make([][]float64, len(h))
		for i := range h {
			n[i] = rms(h[i], nw, c.NormEps)
		}
		var o [][]float64
		switch c.Kind(l) {
		case Mamba:
			o = refMamba(t, c, w, l, n)
		case Attention:
			o = refAttention(t, c, w, l, n)
		case MoELayer:
			for _, f := range n {
				o = append(o, refMoE(t, c, w, l, f))
			}
		case MLP:
			m := p + "mixer."
			for _, f := range n {
				o = append(o, refMLP(t, w, m+"up_proj.weight", m+"down_proj.weight", c.Intermediate, f, true))
			}
		}
		for i := range h {
			for j := range h[i] {
				h[i][j] += o[i][j]
			}
		}
		if l == stop {
			return h
		}
	}
	fw := f16(t, w, c.finalNorm())
	for i := range h {
		h[i] = rms(h[i], fw, c.NormEps)
	}
	return h
}

// refMLP is NemotronHMLP on f: down(relu(up f)²), its weights rounded to fp16 with round.
func refMLP(t *testing.T, w llm.Weights, up, down string, inter int, f []float64, round bool) []float64 {
	load := get
	if round {
		load = f16
	}
	u := mv(load(t, w, up), inter, f)
	for j := range u {
		u[j] = relu2(u[j])
	}
	return mv(load(t, w, down), len(f), u)
}

// refMoE is NemotronHMOE on a row f: NemotronHTopkRouter (the sigmoid of the logits, the top k of
// it plus e_score_correction_bias, renormalized, times routed_scaling_factor), the chosen experts
// and the shared expert.
func refMoE(t *testing.T, c *Config, w llm.Weights, l int, f []float64) []float64 {
	m := layer(l) + "mixer."
	E := c.NumExperts
	logits := mv(f16(t, w, m+"gate.weight"), E, f)
	bias := get(t, w, m+"gate.e_score_correction_bias")
	scores := make([]float64, E)
	order := make([]int, E)
	for e := range E {
		scores[e] = sigmoid(logits[e])
		order[e] = e
	}
	sort.SliceStable(order, func(a, b int) bool { return scores[order[a]]+bias[order[a]] > scores[order[b]]+bias[order[b]] })
	idx := order[:c.TopK]
	wt := make([]float64, c.TopK)
	var sum float64
	for k, e := range idx {
		wt[k] = scores[e]
		sum += wt[k]
	}
	for k := range wt {
		wt[k] = wt[k] / (sum + 1e-20) * c.RoutedScale
	}
	out := refExperts(t, c, w, l, f, idx, wt)
	sh := refMLP(t, w, m+"shared_experts.up_proj.weight", m+"shared_experts.down_proj.weight", c.SharedIntermediate, f, true)
	for j := range out {
		out[j] += sh[j]
	}
	return out
}

// refExperts is layer l's routed experts idx on f weighed by wt, in float64.
func refExperts(t *testing.T, c *Config, w llm.Weights, l int, f []float64, idx []int, wt []float64) []float64 {
	n := c.ExpertNames(l)
	out := make([]float64, len(f))
	for k, e := range idx {
		y := refMLP(t, w, n.Up(e), n.Down(e), c.MoEIntermediate, f, false)
		for j := range out {
			out[j] += wt[k] * y[j]
		}
	}
	return out
}

// refAttention is NemotronHAttention over the rows n: no positional encoding, causal, kv heads
// repeated (repeat_kv).
func refAttention(t *testing.T, c *Config, w llm.Weights, l int, n [][]float64) [][]float64 {
	m := layer(l) + "mixer."
	nh, nkv, hd := c.NumHeads, c.NumKVHeads, c.HeadDim
	wq, wk, wv, wo := f16(t, w, m+"q_proj.weight"), f16(t, w, m+"k_proj.weight"), f16(t, w, m+"v_proj.weight"), f16(t, w, m+"o_proj.weight")
	var q, k, v [][]float64
	for _, f := range n {
		q, k, v = append(q, mv(wq, nh*hd, f)), append(k, mv(wk, nkv*hd, f)), append(v, mv(wv, nkv*hd, f))
	}
	var out [][]float64
	for i := range n {
		o := make([]float64, nh*hd)
		for hh := range nh {
			g := hh / (nh / nkv)
			sc := make([]float64, i+1)
			top := math.Inf(-1)
			for j := range sc {
				for e := range hd {
					sc[j] += q[i][hh*hd+e] * k[j][g*hd+e]
				}
				sc[j] /= math.Sqrt(float64(hd))
				top = math.Max(top, sc[j])
			}
			var sum float64
			for j := range sc {
				sc[j] = math.Exp(sc[j] - top)
				sum += sc[j]
			}
			for j := range sc {
				for e := range hd {
					o[hh*hd+e] += sc[j] / sum * v[j][g*hd+e]
				}
			}
		}
		out = append(out, mv(wo, c.HiddenSize, o))
	}
	return out
}

// refMamba is NemotronHMamba2Mixer over the rows n, its recurrence a row at a time as
// torch_forward's single token path (cache_params with cache_position > 0) has it: the depthwise
// causal convolution with its bias and silu over x, B and C, dt = softplus(dt + dt_bias), each
// head's state decayed by exp(dt A) and added dt x B^T (head h reads group h / (heads /
// n_groups)), y = S C + D x, times silu(z), RMS normed in n_groups groups, through out_proj.
func refMamba(t *testing.T, c *Config, w llm.Weights, l int, n [][]float64) [][]float64 {
	m := layer(l) + "mixer."
	I, G, N, H, P, K := c.mambaInter(), c.NGroups, c.StateSize, c.MambaHeads, c.MambaHeadDim, c.ConvKernel
	cd := c.convDim()
	win := f16(t, w, m+"in_proj.weight")
	cw, cb := f16(t, w, m+"conv1d.weight"), f16(t, w, m+"conv1d.bias")
	dtb, alog, D := f16(t, w, m+"dt_bias"), get(t, w, m+"A_log"), f16(t, w, m+"D")
	nw, wo := f16(t, w, m+"norm.weight"), f16(t, w, m+"out_proj.weight")
	var proj [][]float64
	for _, f := range n {
		proj = append(proj, mv(win, c.inProj(), f))
	}
	S := make([][]float64, H) // (P, N) a head
	for h := range S {
		S[h] = make([]float64, P*N)
	}
	var out [][]float64
	for i := range n {
		xbc := make([]float64, cd)
		for ch := range cd {
			v := cb[ch]
			for j := range K {
				if r := i + j - (K - 1); r >= 0 {
					v += cw[ch*K+j] * proj[r][I+ch]
				}
			}
			xbc[ch] = silu(v)
		}
		x, B, C := xbc[:I], xbc[I:I+G*N], xbc[I+G*N:]
		y := make([]float64, I)
		for h := range H {
			g := h / (H / G)
			dt := softplus(proj[i][I+cd+h] + dtb[h])
			da := math.Exp(-math.Exp(alog[h]) * dt)
			for p := range P {
				xv := x[h*P+p]
				var acc float64
				for s := range N {
					S[h][p*N+s] = S[h][p*N+s]*da + dt*xv*B[g*N+s]
					acc += S[h][p*N+s] * C[g*N+s]
				}
				y[h*P+p] = acc + D[h]*xv
			}
		}
		for j := range y {
			y[j] *= silu(proj[i][j])
		}
		gs := I / G
		for g := range G {
			copy(y[g*gs:], rms(y[g*gs:(g+1)*gs], nw[g*gs:(g+1)*gs], c.NormEps))
		}
		out = append(out, mv(wo, c.HiddenSize, y))
	}
	return out
}

func embed16(t *testing.T, c *Config, w llm.Weights, ids []int32) []float32 {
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

func logits(t *testing.T, c *Config, w llm.Weights, h [][]float64) [][]float64 {
	head := f16(t, w, c.Head())
	var out [][]float64
	for _, x := range h {
		out = append(out, mv(head, c.VocabSize, x))
	}
	return out
}

func relErr64(got []float32, ref [][]float64, width int) float64 {
	var se, sr float64
	for i, row := range ref {
		for j, r := range row {
			e := float64(got[i*width+j]) - r
			se += e * e
			sr += r * r
		}
	}
	return math.Sqrt(se / sr)
}

func count(sh []int) int {
	n := 1
	for _, d := range sh {
		n *= d
	}
	return n
}

// buildProgram builds a part into a fresh weight file for the CPU interpreter.
func buildProgram(t *testing.T, c *Config, w llm.Weights, opts llm.Options) (p *milcpu.Program, ins, outs []mlpackage.Feature) {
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
	if _, err := (proto.MarshalOptions{Deterministic: true}).Marshal(prog); err != nil {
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

// host is the test's host for layer's experts: the program's moe_x_N and moe_logits_N (rows of
// rows) into moe_o_N, the experts chosen by the host's own routing (experts.Routing.Choose).
func host(t *testing.T, c *Config, w llm.Weights, l int, xs, lg []float32, rows int) []float32 {
	H, E, K := c.HiddenSize, c.NumExperts, c.TopK
	b, _, err := w.Get(c.ExpertNames(l).Bias)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, rows*H)
	for r := range rows {
		idx, wt := make([]int, K), make([]float32, K)
		c.Routing().Choose(lg[r*E:(r+1)*E], b, idx, wt)
		f := make([]float64, H)
		for j := range f {
			f[j] = float64(xs[r*H+j])
		}
		w64 := make([]float64, K)
		for k := range wt {
			w64[k] = float64(wt[k])
		}
		for j, v := range refExperts(t, c, w, l, f, idx, w64) {
			out[r*H+j] = float32(v)
		}
	}
	return out
}

// chain runs the parts PlanRouted cuts on the CPU interpreter over x (seq rows), the host's
// experts between them, and returns the logits and the hidden state after each MoE layer (the
// residual entering the next layer: y plus moe_o) by layer.
func chain(t *testing.T, c *Config, w llm.Weights, x []float32, seq int) (lg []float32, hidden map[int][]float32) {
	opts := llm.Options{Seq: seq, Format: "fp16", FormatFor: []string{"lm_head=fp16"}}
	parts, err := llm.PlanRouted(c, opts, 1<<40)
	if err != nil {
		t.Fatal(err)
	}
	hidden = map[int][]float32{}
	vals := map[string][]float32{}
	cur := x
	for _, part := range parts {
		o := opts
		o.Start, o.Layers = part.Start, part.Layers
		p, ins, outs := buildProgram(t, c, w, o)
		in := map[string]milcpu.Tensor{}
		for _, f := range ins {
			v := cur
			if f.Name != "x" {
				var ok bool
				if v, ok = vals[f.Name]; !ok {
					t.Fatalf("part %+v: no value for its input %s", part, f.Name)
				}
				if n, ok := strings.CutPrefix(f.Name, "moe_o_"); ok {
					var l int
					fmt.Sscan(n, &l)
					h := make([]float32, len(cur))
					for i := range h {
						h[i] = cur[i] + v[i]
					}
					hidden[l] = h
				}
			}
			in[f.Name] = milcpu.Tensor{Shape: f.Shape, Data: v}
		}
		res, err := p.Run(in, milcpu.Options{})
		if err != nil {
			t.Fatalf("part %+v: %v", part, err)
		}
		for _, f := range outs[1:] {
			vals[f.Name] = res[f.Name].Data
		}
		cur = res[outs[0].Name].Data
		for _, f := range outs {
			if n, ok := strings.CutPrefix(f.Name, "moe_logits_"); ok {
				var l int
				fmt.Sscan(n, &l)
				vals["moe_o_"+n] = host(t, c, w, l, vals["moe_x_"+n], vals[f.Name], seq)
			}
		}
	}
	return cur, hidden
}

// The parts, chained with the host's experts, compute the reference's logits; one part a layer
// or two (Start, Layers), each MoE layer's output on the way is the reference's.
func TestAgainstFP64(t *testing.T) {
	c, w := tiny(t)
	ids := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5} // over a chunk of the recurrence (ssdChunk)
	x := embed16(t, c, w, ids)
	got, hidden := chain(t, c, w, x, len(ids))
	if len(hidden) != len(c.RoutedLayers()) {
		t.Fatalf("%d MoE layers' outputs, want %d", len(hidden), len(c.RoutedLayers()))
	}
	for l, h := range hidden {
		if e := relErr64(h, reference(t, c, w, x, l), c.HiddenSize); e > 1e-4 {
			t.Errorf("layer %d: relative error %g against the reference", l, e)
		}
	}
	e := relErr64(got, logits(t, c, w, reference(t, c, w, x, -1)), c.VocabSize)
	if e > 1e-4 {
		t.Errorf("relative error %g against the reference", e)
	}
	t.Logf("relative error %.2g", e)
}

// Split at the attention (Paged) and run a token at a time with the states the host keeps (the
// Mamba layers' states and convolution windows, the attention's keys and values, over which the
// test attends), the parts give the whole sequence's logits.
func TestPagedSteps(t *testing.T) {
	c, w := tiny(t)
	ids := []int32{7, 2, 9, 4, 4, 1}
	x := embed16(t, c, w, ids)
	want := logits(t, c, w, reference(t, c, w, x, -1))
	steps(t, c, w, x, len(ids), 1, want)
}

// The same with steps of 4 rows, the last one padded: the padding leaves the states as they are
// (those after the last step are the ones of steps of a row), and the windows are the ones after
// the valid rows (step_window).
func TestPagedChunkedSteps(t *testing.T) {
	c, w := tiny(t)
	ids := []int32{7, 2, 9, 4, 4, 1, 8, 3, 0, 5}
	x := embed16(t, c, w, ids)
	want := logits(t, c, w, reference(t, c, w, x, -1))
	got := steps(t, c, w, x, len(ids), 4, want)
	rows := steps(t, c, w, x, len(ids), 1, want)
	for name, v := range rows {
		if e := relErr(got[name], v); e > 1e-3 {
			t.Errorf("%s after the padded step: relative error %g against steps of a row", name, e)
		}
	}
}

func relErr(got, ref []float32) float64 {
	var se, sr float64
	for i := range ref {
		d := float64(got[i] - ref[i])
		se += d * d
		sr += float64(ref[i]) * float64(ref[i])
	}
	return math.Sqrt(se / sr)
}

// steps runs the parts split at the attention over the n rows of x, q rows a step, compares
// every row's logits with want and returns the states the host holds after the last step.
func steps(t *testing.T, c *Config, w llm.Weights, x []float32, n, q int, want [][]float64) map[string][]float32 {
	const cache = 16
	opts := llm.Options{Seq: q, Format: "fp16", FormatFor: []string{"lm_head=fp16"}, Cache: cache, Paged: cache}
	parts, err := llm.PlanRouted(c, opts, 1<<40)
	if err != nil {
		t.Fatal(err)
	}
	type built struct {
		part      llm.Part
		p         *milcpu.Program
		ins, outs []string
		shapes    map[string][]int
	}
	var progs []built
	for _, part := range parts {
		o := opts
		o.Start, o.Layers = part.Start, part.Layers
		p, ins, outs := buildProgram(t, c, w, o)
		b := built{part: part, p: p, shapes: map[string][]int{}}
		for _, f := range ins {
			b.ins = append(b.ins, f.Name)
			b.shapes[f.Name] = f.Shape
		}
		for _, f := range outs {
			b.outs = append(b.outs, f.Name)
			b.shapes[f.Name] = f.Shape
		}
		progs = append(progs, b)
	}
	nh, nkv, hd, d, V := c.NumHeads, c.NumKVHeads, c.HeadDim, c.HiddenSize, c.VocabSize
	state := map[string][]float32{}
	keys, values := map[int][][]float32{}, map[int][][]float32{} // by layer: a row (nkv*hd) a position
	for pos := 0; pos < n; pos += q {
		valid := min(q, n-pos)
		step := c.PagedStepInputs(pos, valid, q, cache)
		vals := map[string][]float32{}
		cur := make([]float32, q*d)
		copy(cur, x[pos*d:(pos+valid)*d])
		for _, b := range progs {
			in := map[string]milcpu.Tensor{}
			for _, name := range b.ins {
				var v []float32
				switch {
				case name == "x":
					v = cur
				case strings.HasPrefix(name, "st_") || strings.HasPrefix(name, "win_"):
					if v = state[name]; v == nil {
						v = make([]float32, count(b.shapes[name]))
					}
				case step[name] != nil:
					v = step[name]
				default:
					var ok bool
					if v, ok = vals[name]; !ok {
						t.Fatalf("part %+v: no value for its input %s", b.part, name)
					}
				}
				in[name] = milcpu.Tensor{Shape: b.shapes[name], Data: v}
			}
			res, err := b.p.Run(in, milcpu.Options{})
			if err != nil {
				t.Fatalf("part %+v: %v", b.part, err)
			}
			cur = res["y"].Data
			for _, name := range b.outs[1:] {
				v := res[name].Data
				switch {
				case strings.HasPrefix(name, "st_") || strings.HasPrefix(name, "win_"):
					state[strings.TrimSuffix(name, "_new")] = v
				case strings.HasPrefix(name, "kv_k_") || strings.HasPrefix(name, "kv_v_"):
					var l int
					fmt.Sscanf(name[5:], "%d_new", &l)
					// (1, nkv, q, hd): the valid rows, a row (nkv*hd) a position
					for r := range valid {
						row := make([]float32, nkv*hd)
						for g := range nkv {
							copy(row[g*hd:], v[(g*q+r)*hd:(g*q+r+1)*hd])
						}
						if name[3] == 'k' {
							keys[l] = append(keys[l], row)
						} else {
							values[l] = append(values[l], row)
						}
					}
				default:
					vals[name] = v
				}
			}
			for _, name := range b.outs {
				if s, ok := strings.CutPrefix(name, "moe_logits_"); ok {
					var l int
					fmt.Sscan(s, &l)
					vals["moe_o_"+s] = host(t, c, w, l, vals["moe_x_"+s], vals[name], q)
				}
				if s, ok := strings.CutPrefix(name, "attn_q_"); ok {
					// the host's attention: causal over the positions so far, the queries (1, nh,
					// q, hd)
					var l int
					fmt.Sscan(s, &l)
					qv := vals[name]
					o := make([]float32, nh*q*hd)
					for r := range valid {
						seen := pos + r + 1
						for hh := range nh {
							g := hh / (nh / nkv)
							sc := make([]float64, seen)
							top := math.Inf(-1)
							for j := range seen {
								for e := range hd {
									sc[j] += float64(qv[(hh*q+r)*hd+e]) * float64(keys[l][j][g*hd+e])
								}
								sc[j] /= math.Sqrt(float64(hd))
								top = math.Max(top, sc[j])
							}
							var sum float64
							for j := range sc {
								sc[j] = math.Exp(sc[j] - top)
								sum += sc[j]
							}
							for j := range seen {
								for e := range hd {
									o[(hh*q+r)*hd+e] += float32(sc[j] / sum * float64(values[l][j][g*hd+e]))
								}
							}
						}
					}
					vals["attn_o_"+s] = o
				}
			}
		}
		if e := relErr64(cur, want[pos:pos+valid], V); e > 1e-3 {
			t.Errorf("position %d: relative error %g against the reference", pos, e)
		}
	}
	return state
}

func TestParseConfig(t *testing.T) {
	c, err := ParseConfig([]byte(tinyJSON))
	if err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprint(c.RoutedLayers(), c.PagedLayers(), c.LayersOf(Mamba)); got != "[1 4 7] [3] [0 2 6]" {
		t.Errorf("layers %s", got)
	}
	if c.inProj() != 32+(32+2*2*16)+8 {
		t.Errorf("in_proj rows %d", c.inProj())
	}
	a, err := llm.Detect([]byte(tinyJSON))
	if err != nil || a != Arch {
		t.Fatalf("detected %v, %v", a, err)
	}
	for _, tc := range []struct{ old, new, want string }{
		{`"model_type": "nemotron_h"`, `"model_type": "nemotron"`, "model_type"},
		{`"MEM*E-ME"`, `"MEM*E-M"`, "hybrid_override_pattern"},
		{`"MEM*E-ME"`, `"MEM*E-MX"`, "layer kind"},
		{`"MEM*E-ME"`, `"*EM*E-ME"`, "attention layer first"},
		{`"mlp_hidden_act": "relu2"`, `"mlp_hidden_act": "silu"`, "mlp_hidden_act"},
		{`"mamba_hidden_act": "silu"`, `"mamba_hidden_act": "gelu"`, "mamba_hidden_act"},
		{`"attention_bias": false`, `"attention_bias": true`, "attention_bias"},
		{`"mlp_bias": false`, `"mlp_bias": true`, "mlp_bias"},
		{`"mamba_proj_bias": false`, `"mamba_proj_bias": true`, "mamba_proj_bias"},
		{`"n_groups": 2`, `"n_groups": 3`, "groups"},
		{`"n_group": 1`, `"n_group": 4`, "grouped routing"},
		{`"norm_topk_prob": true`, `"norm_topk_prob": false`, "norm_topk_prob"},
		{`"n_shared_experts": 1`, `"n_shared_experts": 2`, "shared experts"},
		{`"moe_intermediate_size": 32`, `"moe_intermediate_size": 24`, "MXFP4"},
		{`"residual_in_fp32": false`, `"residual_in_fp32": true`, "residual_in_fp32"},
		{`"tie_word_embeddings": false`, `"tie_word_embeddings": true`, "tied"},
		{`"chunk_size": 128`, `"chunk_size": 128, "time_step_limit": [0.001, 0.1]`, "time_step_limit"},
	} {
		raw := strings.Replace(tinyJSON, tc.old, tc.new, 1)
		if raw == tinyJSON {
			t.Fatalf("%s is not in the config", tc.old)
		}
		if _, err := ParseConfig([]byte(raw)); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: %v, want an error about %s", tc.new, err, tc.want)
		}
	}
	// an upper limit of dt alone is supported
	c, err = ParseConfig([]byte(strings.Replace(tinyJSON, `"chunk_size": 128`, `"chunk_size": 128, "time_step_limit": [0.0, 0.5]`, 1)))
	if err != nil || c.mambaLimit != 0.5 {
		t.Errorf("time_step_limit [0, 0.5]: %v, limit %v", err, c)
	}
}
