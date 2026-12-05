package inkling2

import (
	"bytes"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// tinyJSON is a small Inkling 2 as its checkpoint describes it (Inkling-2-Mini's config shrunk):
// blocks of 2 layers, both layer types inside and outside the loop (layers 2 to 5, two blocks, so
// that the messages attend over a block and the pass's output; three passes), GQA, a window (4) and relative extents (4 and 6) shorter than the test's sequences,
// thresholds that clip some heads and not others, and a log scaling floor within the sequence.
const tinyJSON = `{"architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop",
	"text_config": {"model_type": "inkling2_loop_text", "hidden_size": 32, "num_hidden_layers": 8,
		"vocab_size": 48, "unpadded_vocab_size": 40, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
		"swa_num_attention_heads": 4, "swa_num_key_value_heads": 2, "swa_head_dim": 8, "sliding_window_size": 4,
		"d_rel": 3, "rel_extent": 6, "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
		"use_value_norm_no_gamma": true, "qk_l2_clip_threshold": 1.0, "rel_l2_clip_threshold": 0.5,
		"local_layer_ids": [0, 2, 4, 6], "sconv_kernel_size": 4, "final_logit_softcapping": 3.0,
		"n_layers_per_attn_res_block": 2, "attn_res_normalize_values": true, "n_routed_experts": 8,
		"num_experts_per_tok": 2, "n_shared_experts": 0, "intermediate_size": 16, "mlp_gate_softcap": 0.2,
		"mlp_up_softcap": 0.3, "route_scale": 8.0, "use_gate_bias": true, "q_bias": false, "o_bias": false,
		"layer_types": ["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
		"loop_config": {"core_start": 2, "core_end": 6, "num_passes": 3, "gate_rank": 4, "is_varloop": false}}}`

func tiny(t *testing.T) (*Config, *scaled) {
	t.Helper()
	c, err := ParseConfig([]byte(tinyJSON))
	if err != nil {
		t.Fatal(err)
	}
	w := llm.NewSynthetic(c)
	// the experts as transformers holds them after dequantizing (the gate the first half of
	// gate_up_proj's rows), which the programs do not read: the reference and the test's host
	// run them in float64
	for l := range c.NumLayers {
		p := layerPrefix(l) + "mlp.experts."
		w[p+"gate_up_proj"] = []int{c.NumExperts, 2 * c.Intermediate, c.HiddenSize}
		w[p+"down_proj"] = []int{c.NumExperts, c.HiddenSize, c.Intermediate}
	}
	// queries, keys and relative states large enough that the attention is not uniform and the
	// clips cut some heads and not others
	return c, &scaled{Synthetic: w, by: map[string]float32{"q_l2_clip.scale": 200, "wk_dv.weight": 20, "rel_l2_clip.scale": 100}}
}

// scaled is the synthetic checkpoint with the tensors whose names end in a key of by multiplied
// by its value.
type scaled struct {
	llm.Synthetic
	by map[string]float32
}

func (s *scaled) Get(name string) ([]float32, []int, error) {
	v, shape, err := s.Synthetic.Get(name)
	for suffix, f := range s.by {
		if strings.HasSuffix(name, suffix) {
			for i := range v {
				v[i] *= f
			}
		}
	}
	return v, shape, err
}

// round16 rounds v to fp16: the weights, and the constants the program holds in fp16 (the
// scales of the convolutions and the attention).
func round16(v float64) float64 {
	return float64(mlpackage.Float16Value(mlpackage.Float16Bits(float32(v))))
}

// f16 reads a tensor rounded to fp16, as the program stores it.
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

func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

// ref is the float64 forward of Inkling2LoopForCausalLM written from modeling_inkling2_loop.py,
// on the fp16 rounded weights. It records each layer's output (new_hidden_states, by layer of
// Layers), each layer's experts' input and the named values the programs pass on.
type ref struct {
	t      *testing.T
	c      *Config
	w      llm.Weights
	seq    int
	hidden [][][]float64          // by layer: the layer's output
	moeX   [][][]float64          // by layer: the experts' input
	named  map[string][][]float64 // blk_V and loop_P
	logits [][]float64
}

func (r *ref) get(name string) []float64 { return f16(r.t, r.w, name) }

type mat = [][]float64

func newMat(rows, cols int) mat {
	m := make(mat, rows)
	for i := range m {
		m[i] = make([]float64, cols)
	}
	return m
}

// linear is x (rows, in) times w (out, in) transposed.
func linear(x mat, w []float64, out int) mat {
	in := len(x[0])
	y := newMat(len(x), out)
	for i, row := range x {
		for o := 0; o < out; o++ {
			var s float64
			for j := 0; j < in; j++ {
				s += row[j] * w[o*in+j]
			}
			y[i][o] = s
		}
	}
	return y
}

func unitNorm(v []float64, eps float64) []float64 {
	var ms float64
	for _, x := range v {
		ms += x * x
	}
	ms /= float64(len(v))
	r := 1 / math.Sqrt(ms+eps)
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = x * r
	}
	return out
}

func (r *ref) rmsNorm(x mat, name string) mat {
	w := r.get(name)
	out := newMat(len(x), len(x[0]))
	for i, row := range x {
		n := unitNorm(row, r.c.NormEps)
		for j := range n {
			out[i][j] = n[j] * w[j]
		}
	}
	return out
}

func addMat(a, b mat) mat {
	out := newMat(len(a), len(a[0]))
	for i := range a {
		for j := range a[i] {
			out[i][j] = a[i][j] + b[i][j]
		}
	}
	return out
}

// attnRes is Inkling2LoopBlockAttentionResidual (and the message one) with queries q (n x d):
// over states and partial, normalized, softmax over the states of q · state / sqrt(d).
func (r *ref) attnRes(states []mat, partial mat, q []float64, n int) []mat {
	d := r.c.HiddenSize
	all := append(append([]mat(nil), states...), partial)
	out := make([]mat, n)
	for j := range out {
		out[j] = newMat(r.seq, d)
	}
	for t := 0; t < r.seq; t++ {
		normed := make([][]float64, len(all))
		for i, s := range all {
			normed[i] = unitNorm(s[t], 1e-6)
		}
		for j := 0; j < n; j++ {
			sc := make([]float64, len(all))
			mx := math.Inf(-1)
			for i := range all {
				var dot float64
				for k := 0; k < d; k++ {
					dot += q[j*d+k] * normed[i][k]
				}
				sc[i] = dot * round16(1/math.Sqrt(float64(d)))
				mx = math.Max(mx, sc[i])
			}
			var sum float64
			for i := range sc {
				sc[i] = math.Exp(sc[i] - mx)
				sum += sc[i]
			}
			for i := range all {
				for k := 0; k < d; k++ {
					out[j][t][k] += sc[i] / sum * normed[i][k]
				}
			}
		}
	}
	return out
}

// messageGate is Inkling2LoopMessageGate: (1 - tanh(forget)) h + tanh(gain) msg.
func (r *ref) messageGate(h, msg mat, p string) mat {
	c := r.c
	d := c.HiddenSize
	both := newMat(r.seq, 2*d)
	for t := range both {
		copy(both[t], unitNorm(h[t], c.NormEps))
		copy(both[t][d:], unitNorm(msg[t], c.NormEps))
	}
	g := linear(both, r.get(p+"down_weight"), c.GateRank)
	f := linear(g, r.get(p+"forget_weight"), d)
	a := linear(g, r.get(p+"gain_weight"), d)
	out := newMat(r.seq, d)
	for t := range out {
		for k := range out[t] {
			out[t][k] = (1-math.Tanh(f[t][k]))*h[t][k] + math.Tanh(a[t][k])*msg[t][k]
		}
	}
	return out
}

// shortConv is Inkling2LoopShortConvolution: weight (ch, 1, k), the last tap on the token.
func (r *ref) shortConv(x mat, name string) mat {
	k := r.c.ConvKernel
	ch := len(x[0])
	w := r.get(name)
	out := newMat(r.seq, ch)
	for t := range out {
		for c := 0; c < ch; c++ {
			s := x[t][c]
			for j := 0; j < k; j++ {
				if u := t - (k - 1) + j; u >= 0 {
					s += w[c*k+j] * x[u][c]
				}
			}
			out[t][c] = s * round16(1/math.Sqrt(float64(k+1)))
		}
	}
	return out
}

// dynConv is Inkling2LoopDynamicShortConvolution: static_weight[lag] plus weight_proj(in) for the
// token lag steps back, shared by a kv head's channels.
func (r *ref) dynConv(x, in mat, p string) mat {
	c := r.c
	k, nkv := c.ConvKernel, c.NumKVHeads
	ch := len(x[0])
	hd := ch / nkv
	static := r.get(p + "static_w")
	dw := linear(in, r.get(p+"weight_proj"), nkv*k)
	out := newMat(r.seq, ch)
	for t := range out {
		for ci := 0; ci < ch; ci++ {
			s := x[t][ci]
			for lag := 0; lag < k; lag++ {
				if t-lag >= 0 {
					s += x[t-lag][ci] * (static[lag*ch+ci] + dw[t][(ci/hd)*k+lag])
				}
			}
			out[t][ci] = s * round16(1/math.Sqrt(float64(2*k+1)))
		}
	}
	return out
}

func l2clip(v []float64, thr float64) {
	var n float64
	for _, x := range v {
		n += x * x
	}
	f := math.Min(thr/(math.Sqrt(n)+1e-6), 1)
	for i := range v {
		v[i] *= f
	}
}

// attention is Inkling2LoopSlidingAttention / Inkling2LoopFullAttention of decoder layer l.
func (r *ref) attention(l int, hq, hk, hv mat) mat {
	c := r.c
	a := layerPrefix(l) + "attn."
	nh, nkv, hd, dr := c.NumHeads, c.NumKVHeads, c.HeadDim, c.DRel
	full := !c.isSliding(l)
	extent := c.relExtent(l)
	q := linear(hq, r.get(a+"wq_du.weight"), nh*hd)
	qs := r.get(a + "q_l2_clip.scale")
	rs := linear(hq, r.get(a+"wr_du.weight"), nh*dr)
	rsc := r.get(a + "rel_l2_clip.scale")
	for t := 0; t < r.seq; t++ {
		tau := 1.0
		if full {
			tau = 1 + c.LogScaleAlpha*math.Log(math.Max(float64(t+1)/c.LogScaleFloor, 1))
		}
		for h := 0; h < nh; h++ {
			v := q[t][h*hd : (h+1)*hd]
			for i := range v {
				v[i] *= qs[h*hd+i]
			}
			l2clip(v, c.QKClip)
			for i := range v {
				v[i] *= tau
			}
			u := rs[t][h*dr : (h+1)*dr]
			for i := range u {
				u[i] *= rsc[h*dr+i]
			}
			l2clip(u, c.RelClip)
			for i := range u {
				u[i] *= tau
			}
		}
	}
	var k, v mat
	if full {
		k = r.dynConv(linear(hk, r.get(a+"wk_dv.weight"), nkv*hd), hk, a+"k_sconv.")
		v = r.dynConv(linear(hv, r.get(a+"wv_dv.weight"), nkv*hd), hv, a+"v_sconv.")
	} else {
		k = r.shortConv(linear(hk, r.get(a+"wk_dv.weight"), nkv*hd), a+"k_sconv.weight")
		v = r.shortConv(linear(hv, r.get(a+"wv_dv.weight"), nkv*hd), a+"v_sconv.weight")
	}
	for t := 0; t < r.seq; t++ {
		for h := 0; h < nkv; h++ {
			l2clip(k[t][h*hd:(h+1)*hd], c.QKClip)
			copy(v[t][h*hd:(h+1)*hd], unitNorm(v[t][h*hd:(h+1)*hd], c.NormEps))
		}
	}
	proj := r.get(a + "rel_logits_proj.proj") // (d_rel, extent)
	sinks := linear(hq, r.get(a+"attn_sink_proj.weight"), nh)
	o := newMat(r.seq, nh*hd)
	rep := nh / nkv
	for h := 0; h < nh; h++ {
		g := h / rep
		for t := 0; t < r.seq; t++ {
			var logits []float64
			var keys []int
			for j := 0; j <= t; j++ {
				if !full && t-j >= c.SlidingWindow {
					continue
				}
				var s float64
				for i := 0; i < hd; i++ {
					s += q[t][h*hd+i] * k[j][g*hd+i]
				}
				s *= round16(1 / math.Sqrt(float64(hd)))
				if dist := t - j; dist < extent {
					for i := 0; i < dr; i++ {
						s += rs[t][h*dr+i] * proj[i*extent+dist]
					}
				}
				logits = append(logits, s)
				keys = append(keys, j)
			}
			mx := sinks[t][h]
			for _, s := range logits {
				mx = math.Max(mx, s)
			}
			sum := math.Exp(sinks[t][h] - mx)
			for i := range logits {
				logits[i] = math.Exp(logits[i] - mx)
				sum += logits[i]
			}
			for i, j := range keys {
				for e := 0; e < hd; e++ {
					o[t][h*hd+e] += logits[i] / sum * v[j][g*hd+e]
				}
			}
		}
	}
	gate := linear(hq, r.get(a+"gate_attn.weight"), nh*hd)
	for t := range o {
		for i := range o[t] {
			o[t][i] *= sigmoid(gate[t][i])
		}
	}
	return linear(o, r.get(a+"wo_ud.weight"), c.HiddenSize)
}

// moe is Inkling2LoopSparseMoeBlock of decoder layer l on f.
func (r *ref) moe(l int, f mat) mat {
	c := r.c
	p := layerPrefix(l) + "mlp."
	logits := linear(f, r.get(p+"gate.weight"), c.NumExperts)
	out := newMat(r.seq, c.HiddenSize)
	for t := range f {
		idx, wt := route(c, logits[t], r.get(p+"gate.bias"))
		copy(out[t], runExperts(r.t, c, r.w, l, f[t], idx, wt))
	}
	return out
}

// route is Inkling2LoopTopKRouter: sigmoid scores, the top k of score + bias, normalized, times
// route_scale.
func route(c *Config, logits, bias []float64) ([]int, []float64) {
	type sc struct {
		e    int
		s, b float64
	}
	all := make([]sc, len(logits))
	for e, x := range logits {
		all[e] = sc{e, sigmoid(x), sigmoid(x) + bias[e]}
	}
	sort.SliceStable(all, func(i, j int) bool { return all[i].b > all[j].b })
	idx := make([]int, c.TopK)
	wt := make([]float64, c.TopK)
	var sum float64
	for i := range idx {
		idx[i], wt[i] = all[i].e, all[i].s
		sum += all[i].s
	}
	for i := range wt {
		wt[i] = wt[i] / (sum + 1e-20) * c.RouteScale
	}
	return idx, wt
}

// runExperts runs decoder layer l's experts idx on a row f, weighed by wt (Inkling2LoopExperts with
// Inkling2LoopSoftcappedSwiGLU).
func runExperts(t *testing.T, c *Config, w llm.Weights, l int, f []float64, idx []int, wt []float64) []float64 {
	H, I := c.HiddenSize, c.Intermediate
	p := layerPrefix(l) + "mlp.experts."
	gu, dn := f16(t, w, p+"gate_up_proj"), f16(t, w, p+"down_proj")
	out := make([]float64, H)
	for k, e := range idx {
		act := make([]float64, I)
		for i := 0; i < I; i++ {
			var g, u float64
			for j := 0; j < H; j++ {
				g += gu[(e*2*I+i)*H+j] * f[j]
				u += gu[(e*2*I+I+i)*H+j] * f[j]
			}
			act[i] = c.GateSoftcap * math.Tanh(g/c.GateSoftcap) * sigmoid(g) * c.UpSoftcap * math.Tanh(u/c.UpSoftcap)
		}
		for j := 0; j < H; j++ {
			var s float64
			for i := 0; i < I; i++ {
				s += dn[(e*H+j)*I+i] * act[i]
			}
			out[j] += wt[k] * s
		}
	}
	return out
}

// layer is the decoder layer of layer v (one of Layers) on h with the block states blocks and the
// messages msgs (nil in the first pass), Inkling2Loop{Sliding,Full}{,Loop}DecoderLayer.forward.
func (r *ref) layer(v int, h mat, blocks []mat, msgs []mat) mat {
	c := r.c
	l := c.WeightLayer(v)
	p := layerPrefix(l)
	var qIn, kIn, vIn mat
	if c.isSliding(l) {
		a := h
		if l > 0 {
			a = r.attnRes(blocks, h, r.get(c.attnQueryName(l)), 1)[0]
		}
		if msgs == nil {
			qIn = r.rmsNorm(a, p+"attn_norm.weight")
			kIn, vIn = qIn, qIn
		} else {
			qIn = r.rmsNorm(r.messageGate(a, msgs[0], p+"controllers.attn."), p+"attn_norm.weight")
			kIn = r.rmsNorm(r.messageGate(a, msgs[1], p+"controllers.k."), p+"attn_norm.weight")
			vIn = r.rmsNorm(r.messageGate(a, msgs[2], p+"controllers.v."), p+"attn_norm.weight")
		}
	} else {
		qa, ka, va := h, h, h
		if l > 0 {
			in := r.attnRes(blocks, h, r.get(c.attnQueryName(l)), 3)
			qa, ka, va = in[0], in[1], in[2]
		}
		if msgs != nil {
			qa = r.messageGate(qa, msgs[0], p+"controllers.attn.")
			ka = r.messageGate(ka, msgs[1], p+"controllers.k.")
			va = r.messageGate(va, msgs[2], p+"controllers.v.")
		}
		qIn, kIn, vIn = r.rmsNorm(qa, p+"q_input_norm.weight"), r.rmsNorm(ka, p+"k_input_norm.weight"), r.rmsNorm(va, p+"v_input_norm.weight")
	}
	a := r.shortConv(r.attention(l, qIn, kIn, vIn), p+"attn_sconv.weight")
	residual := a
	if c.startsBlock(v) {
		blocks = append(append([]mat(nil), blocks...), h)
	} else {
		residual = addMat(h, a)
	}
	f := r.attnRes(blocks, residual, r.get(fmt.Sprintf("%sattn_res.mlp_queries.%d", prefix, l)), 1)[0]
	if msgs != nil {
		f = r.messageGate(f, msgs[3], p+"controllers.mlp.")
	}
	f = r.rmsNorm(f, p+"mlp_norm.weight")
	r.moeX = append(r.moeX, f)
	return addMat(residual, r.shortConv(r.moe(l, f), p+"mlp_sconv.weight"))
}

// run is Inkling2LoopTextModel.forward and the output layer on the token embeddings x.
func (r *ref) run(x mat) {
	c := r.c
	r.named = map[string][][]float64{}
	h := r.rmsNorm(x, prefix+"embed_norm.weight")
	var blocks []mat
	v := 0
	step := func(msgs []mat) {
		out := r.layer(v, h, blocks, msgs)
		if c.startsBlock(v) {
			blocks = append(blocks, h)
			r.named[blockName(c.passInput(v))] = h
		}
		h = out
		r.hidden = append(r.hidden, out)
		v++
	}
	for v < c.LoopStart {
		step(nil)
	}
	preH, preBlocks := h, append([]mat(nil), blocks...)
	for range c.loopLayers() {
		step(nil)
	}
	qm := r.get(prefix + "middle_cycle_cross_pass_queries")
	kv := r.get(prefix + "middle_cycle_cross_pass_kv_queries")
	d := c.HiddenSize
	for p := 1; p < c.Passes; p++ {
		bank := blocks[len(preBlocks)+1:]
		bankOut := h
		r.named[loopName(p-1)] = h
		h, blocks = preH, append([]mat(nil), preBlocks...)
		for i := range c.loopLayers() {
			q := append(append(append(append([]float64(nil), qm[2*i*d:(2*i+1)*d]...), kv[2*i*d:(2*i+1)*d]...),
				kv[(2*i+1)*d:(2*i+2)*d]...), qm[(2*i+1)*d:(2*i+2)*d]...)
			step(r.attnRes(bank, bankOut, q, 4))
		}
	}
	for v < c.Layers() {
		step(nil)
	}
	h = r.attnRes(blocks, h, r.get(prefix+"attn_res.output_query"), 1)[0]
	h = r.rmsNorm(h, prefix+"norm.weight")
	r.logits = linear(h, r.get(prefix+"unembed.weight"), c.VocabSize)
	for t := range r.logits {
		r.logits[t] = r.logits[t][:c.UnpaddedVocab]
		for i, y := range r.logits[t] {
			r.logits[t][i] = c.LogitSoftcap * math.Tanh(y/c.LogitSoftcap) // the host's, in float32
		}
	}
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

func toMat(x []float32, rows, cols int) mat {
	m := newMat(rows, cols)
	for i := range m {
		for j := range m[i] {
			m[i][j] = float64(x[i*cols+j])
		}
	}
	return m
}

func relErr(got []float32, ref mat) float64 {
	var se, sr float64
	w := len(ref[0])
	for i, row := range ref {
		for j, r := range row {
			e := float64(got[i*w+j]) - r
			se += e * e
			sr += r * r
		}
	}
	return math.Sqrt(se / sr)
}

// buildProgram builds a part and loads it into the CPU interpreter.
func buildProgram(t *testing.T, c *Config, w llm.Weights, opts llm.Options) (*milcpu.Program, []mlpackage.Feature, []mlpackage.Feature) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "weight.bin")
	blobs, err := mlpackage.NewBlobWriter(path)
	if err != nil {
		t.Fatal(err)
	}
	b := mlpackage.NewBuilder("CoreML8", blobs)
	ins, outs, err := c.BuildCached(b, w, opts)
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
	p, err := milcpu.Load(prog, f)
	if err != nil {
		t.Fatal(err)
	}
	return p, ins, outs
}

// chainResult is what the parts chained with the test's host experts computed.
type chainResult struct {
	logits []float32
	vals   map[string][]float32 // every part's outputs by name
}

// runChain runs the parts of PlanRouted in order on the token embeddings x, the host's experts
// between them (in float64, from the parts' router logits and experts' inputs).
func runChain(t *testing.T, c *Config, w llm.Weights, x []float32, seq int) chainResult {
	t.Helper()
	opts := llm.Options{Seq: seq, Format: "fp16"}
	parts, err := llm.PlanRouted(c, opts, 1<<40)
	if err != nil {
		t.Fatal(err)
	}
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
				var v int
				fmt.Sscan(n, &v)
				vals["moe_o_"+n] = hostExperts(t, c, w, v, vals["moe_x_"+n], vals[f.Name], seq)
			}
		}
	}
	llm.Softcap(cur, c.LogitSoftcap) // the host's (HostSoftcap)
	return chainResult{logits: cur, vals: vals}
}

// hostExperts is what the host does between the parts: the experts of layer v chosen from the
// router's logits, on moe_x.
func hostExperts(t *testing.T, c *Config, w llm.Weights, v int, x, logits []float32, seq int) []float32 {
	l := c.WeightLayer(v)
	bias := f16(t, w, layerPrefix(l)+"mlp.gate.bias")
	d, e := c.HiddenSize, c.NumExperts
	out := make([]float32, seq*d)
	for s := 0; s < seq; s++ {
		lg := make([]float64, e)
		for i := range lg {
			lg[i] = float64(logits[s*e+i])
		}
		f := make([]float64, d)
		for i := range f {
			f[i] = float64(x[s*d+i])
		}
		idx, wt := route(c, lg, bias)
		for i, y := range runExperts(t, c, w, l, f, idx, wt) {
			out[s*d+i] = float32(y)
		}
	}
	return out
}

// The parts, chained with the host's experts, compute the reference's logits; the experts'
// inputs of every layer and the values passed between the parts are the reference's on the way.
func TestAgainstFP64(t *testing.T) {
	c, w := tiny(t)
	ids := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}
	seq := len(ids)
	x := embed16(t, c, w, ids)
	r := &ref{t: t, c: c, w: w, seq: seq}
	r.run(toMat(x, seq, c.HiddenSize))
	got := runChain(t, c, w, x, seq)
	for v := range c.Layers() {
		if e := relErr(got.vals[fmt.Sprintf("moe_x_%d", v)], r.moeX[v]); e > 1e-4 {
			t.Errorf("layer %d's experts' input: relative error %g against the reference", v, e)
		}
	}
	for name, want := range r.named {
		g, ok := got.vals[name]
		if !ok {
			continue // a value no later part takes
		}
		if e := relErr(g, want); e > 1e-4 {
			t.Errorf("%s: relative error %g against the reference", name, e)
		}
	}
	e := relErr(got.logits, r.logits)
	if e > 1e-4 {
		t.Errorf("logits: relative error %g against the reference", e)
	}
	t.Logf("logits' relative error %.2g", e)
}

// Run with a KV cache q tokens a step, the parts give the reference's logits of every token: the
// sliding window layers' caches are rings (a window of 4 in a cache of 16), each pass keeps its
// own caches and convolutions' windows, and the relative position bias of the cached keys comes
// from StepInputs' distances.
func TestCachedSteps(t *testing.T) {
	c, w := tiny(t)
	ids := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}
	x := embed16(t, c, w, ids)
	d := c.HiddenSize
	r := &ref{t: t, c: c, w: w, seq: len(ids)}
	r.run(toMat(x, len(ids), d))
	for _, tc := range []struct {
		q     int
		last  bool // the logits of the last valid token alone (llm.Options.LastRow)
		cache int  // 12: two blocks of the full layers' relative extent (6), the distances in blocks
		limit int  // skewLimit: 30 shifts the rows of 5 tokens in two groups
	}{{1, false, 16, 0}, {3, false, 16, 0}, {3, true, 16, 0}, {1, false, 12, 0}, {3, true, 12, 0}, {5, false, 16, 30}, {5, true, 12, 30}} {
		q, cache := tc.q, tc.cache
		if tc.limit > 0 {
			defer func(l int) { skewLimit = l }(skewLimit)
			skewLimit = tc.limit
		}
		opts := llm.Options{Seq: q, Cache: cache, Format: "fp16", LastRow: tc.last}
		parts, err := llm.PlanRouted(c, opts, 1<<40)
		if err != nil {
			t.Fatal(err)
		}
		type built struct {
			p         *milcpu.Program
			ins, outs []mlpackage.Feature
		}
		var progs []built
		for _, part := range parts {
			o := opts
			o.Start, o.Layers = part.Start, part.Layers
			p, ins, outs := buildProgram(t, c, w, o)
			progs = append(progs, built{p, ins, outs})
		}
		state := map[string][]float32{} // kv_ and win_ by name
		var got [][]float32
		var want mat
		for pos := 0; pos < len(ids); pos += q {
			valid := min(q, len(ids)-pos)
			step := c.StepInputs(pos, valid, q, cache)
			if tc.last {
				step["last"] = make([]float32, q)
				step["last"][valid-1] = 1
			}
			vals := map[string][]float32{}
			cur := make([]float32, q*d)
			copy(cur, x[pos*d:(pos+valid)*d])
			for _, b := range progs {
				in := map[string]milcpu.Tensor{}
				for _, f := range b.ins {
					n := 1
					for _, s := range f.Shape {
						n *= s
					}
					var v []float32
					switch {
					case f.Name == "x":
						v = cur
					case llm.CacheInput(f.Name):
						if state[f.Name] == nil {
							state[f.Name] = make([]float32, n)
						}
						v = state[f.Name]
					case step[f.Name] != nil:
						v = step[f.Name]
					default:
						var ok bool
						if v, ok = vals[f.Name]; !ok {
							t.Fatalf("q %d: no value for input %s", q, f.Name)
						}
					}
					if len(v) != n {
						t.Fatalf("q %d: input %s has %d values, takes %d", q, f.Name, len(v), n)
					}
					in[f.Name] = milcpu.Tensor{Shape: f.Shape, Data: v}
				}
				res, err := b.p.Run(in, milcpu.Options{})
				if err != nil {
					t.Fatal(err)
				}
				for _, f := range b.outs[1:] {
					name, val := f.Name, res[f.Name].Data
					switch {
					case strings.HasPrefix(name, "kv_") && strings.HasSuffix(name, "_new"):
						old := strings.TrimSuffix(name, "_new")
						shape := inputShape(b.ins, old) // (1, kv heads, slots, head_dim)
						nkv, slots, hd := shape[1], shape[2], shape[3]
						for h := range nkv {
							for s := range valid {
								slot := (pos + s) % slots
								copy(state[old][(h*slots+slot)*hd:(h*slots+slot+1)*hd], val[(h*q+s)*hd:(h*q+s+1)*hd])
							}
						}
					case strings.HasPrefix(name, "win_"):
						state[strings.TrimSuffix(name, "_new")] = val
					default:
						vals[name] = val
					}
				}
				cur = res[b.outs[0].Name].Data
				for _, f := range b.outs {
					if n, ok := strings.CutPrefix(f.Name, "moe_logits_"); ok {
						var v int
						fmt.Sscan(n, &v)
						vals["moe_o_"+n] = hostExperts(t, c, w, v, vals["moe_x_"+n], vals[f.Name], q)
					}
				}
			}
			llm.Softcap(cur, c.HostSoftcap(opts)) // the host's
			if tc.last {
				got = append(got, cur[:c.UnpaddedVocab])
				want = append(want, r.logits[pos+valid-1])
				continue
			}
			for s := range valid {
				got = append(got, cur[s*c.UnpaddedVocab:(s+1)*c.UnpaddedVocab])
				want = append(want, r.logits[pos+s])
			}
		}
		var flat []float32
		for _, g := range got {
			flat = append(flat, g...)
		}
		if e := relErr(flat, want); e > 1e-4 {
			t.Errorf("%d tokens a step (last row alone %v, cache %d): logits' relative error %g against the reference", q, tc.last, cache, e)
		} else {
			t.Logf("%d tokens a step (last row alone %v, cache %d): logits' relative error %.2g", q, tc.last, cache, e)
		}
	}
}

func inputShape(ins []mlpackage.Feature, name string) []int {
	for _, f := range ins {
		if f.Name == name {
			return f.Shape
		}
	}
	return nil
}

// The parts of the loop's passes with the same weights are functions of one Core AI program
// (llm.ConvertAI): the tiny model's 2 loop layers run 3 times write fewer programs than parts, the
// parts of a later pass named by their first layer, and those programs hold the weights once.
func TestLoopPartsShareAProgram(t *testing.T) {
	c, w := tiny(t)
	dir := t.TempDir()
	base := filepath.Join(dir, "tiny")
	opts := llm.Options{Seq: 1, Cache: 16, Format: "fp16"}
	// a checkpoint's path for the experts' record (the programs read the synthetic weights)
	cp := pathed{w, filepath.Join(dir, "model.safetensors.index.json")}
	paths, err := llm.ConvertAI(Arch, c, cp, base, "none", []llm.AIProgram{{Out: base + "-q1", Name: "q1", Options: opts}}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	man, err := llm.ReadManifest(paths[0])
	if err != nil {
		t.Fatal(err)
	}
	progs := map[string][]string{}
	for _, p := range man.Parts {
		path, name, _ := strings.Cut(p.Path, "#")
		progs[path] = append(progs[path], name)
	}
	shared := 0
	for path, names := range progs {
		if len(names) > 1 {
			shared++
			if len(names) != c.Passes && len(names) != c.Passes-1 {
				t.Errorf("%s: functions %v", filepath.Base(path), names)
			}
		}
	}
	loop := c.LoopEnd - c.LoopStart
	if want := len(man.Parts) - (c.Passes-1)*loop + 1; len(progs) != want || shared != loop {
		t.Errorf("%d parts in %d programs (%d of several functions), want %d programs and %d", len(man.Parts), len(progs), shared, want, loop)
	}
	t.Logf("%d parts in %d programs", len(man.Parts), len(progs))
}

// pathed is weights with a checkpoint's path (llm.CheckpointPath), not listing their tensors.
type pathed struct {
	llm.Weights
	path string
}

func (p pathed) Path() string { return p.path }

func TestWriteStepInputsMatchesStepInputs(t *testing.T) {
	c, err := ParseConfig([]byte(tinyJSON))
	if err != nil {
		t.Fatal(err)
	}
	for _, cache := range []int{4, 18, 24} {
		in := map[string][]byte{}
		for name, vals := range c.StepInputs(0, 1, 1, cache) {
			in[name] = make([]byte, 2*len(vals))
		}
		prevPos := -1
		// Sequential steps through ring wrap and blocked-distance transitions, plus non-sequential jumps.
		positions := make([]int, 0, cache+5)
		for p := range cache {
			positions = append(positions, p)
		}
		positions = append(positions, 5, 6, 0, cache-1)
		for _, pos := range positions {
			if err := c.WriteStepInputs(pos, 1, 1, cache, prevPos, in); err != nil {
				t.Fatalf("cache=%d pos=%d prev=%d: %v", cache, pos, prevPos, err)
			}
			prevPos = pos
			wantMap := c.StepInputs(pos, 1, 1, cache)
			for name, vals := range wantMap {
				want := make([]byte, 2*len(vals))
				vecops.F32ToF16(want, vals)
				if !bytes.Equal(in[name], want) {
					t.Fatalf("cache=%d pos=%d %s mismatch", cache, pos, name)
				}
			}
		}
	}
}

// A program written apart (llm.AIProgram.Apart) has Core AI programs of its own: none of its parts
// is a function of the other program's, which still share theirs among the loop's passes.
func TestProgramApart(t *testing.T) {
	c, w := tiny(t)
	dir := t.TempDir()
	base := filepath.Join(dir, "tiny")
	cp := pathed{w, filepath.Join(dir, "model.safetensors.index.json")}
	one := llm.Options{Seq: 1, Cache: 16, Format: "fp16"}
	four := one
	four.Seq, four.LastRow = 4, true
	paths, err := llm.ConvertAI(Arch, c, cp, base, "none", []llm.AIProgram{
		{Out: base + "-q1", Name: "q1", Options: one},
		{Out: base + "-q4", Name: "q4-last", Options: four, Apart: true},
	}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	files := make([]map[string]bool, 2)
	for i, path := range paths {
		man, err := llm.ReadManifest(path)
		if err != nil {
			t.Fatal(err)
		}
		files[i] = map[string]bool{}
		for _, p := range man.Parts {
			f, _, _ := strings.Cut(p.Path, "#")
			files[i][f] = true
		}
	}
	for f := range files[1] {
		if files[0][f] {
			t.Errorf("%s holds parts of both programs", filepath.Base(f))
		}
	}
	if len(files[0]) >= 17 || len(files[1]) >= 17 {
		t.Errorf("%d and %d Core AI programs for 17 parts each: the passes' parts not shared", len(files[0]), len(files[1]))
	}
}
