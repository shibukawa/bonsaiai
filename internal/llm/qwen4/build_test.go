package qwen4

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// tinyJSON is a small Qwen4-MoE as its checkpoint describes it (Qwen4-35B-A3B's config shrunk):
// 4 streams of 32, three Gated DeltaNet layers and an attention layer (GQA, partial RoPE), 8
// experts of 32 (2 a token) and a shared one of 16, the n-gram embedding at layer 1 (4 heads of
// 32, its convolution's taps 3 rows apart).
const tinyJSON = `{"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "tie_word_embeddings": false,
	"text_config": {"model_type": "qwen4_moe_text", "hidden_size": 32, "num_hidden_layers": 4,
		"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 48, "rms_norm_eps": 1e-6,
		"hidden_act": "silu", "output_gate_type": "sigmoid", "attention_bias": false, "max_position_embeddings": 4096,
		"eos_token_id": 0,
		"layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
		"linear_conv_kernel_dim": 4, "linear_key_head_dim": 4, "linear_num_key_heads": 8,
		"linear_num_value_heads": 16, "linear_value_head_dim": 4,
		"num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32, "shared_expert_intermediate_size": 16,
		"hc_count": 4, "hc_lowrank": 16,
		"ple_layer_ids": [2], "ple_embed_dim": 128, "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 2,
		"ngram_vocab_size_base": 50, "make_ngram_vocab_size_divisible_by": 8,
		"indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 16, "indexer_budget": 32, "indexer_compress_ratio": 4,
		"rope_parameters": {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.5,
			"mrope_interleaved": true, "mrope_section": [2, 1, 1]}}}`

func tiny(t *testing.T) (*Config, llm.Synthetic) {
	t.Helper()
	c, err := ParseConfig([]byte(tinyJSON))
	if err != nil {
		t.Fatal(err)
	}
	w := llm.NewSynthetic(c)
	// the experts as the release has them, which the programs do not read: the reference and the
	// test's host run them in float64
	E, H, I := c.NumExperts, c.HiddenSize, c.MoEIntermediate
	for l := range c.NumLayers {
		p := c.layer(l) + "mlp.experts."
		w[p+"gate_up_proj"] = []int{E, 2 * I, H}
		w[p+"down_proj"] = []int{E, H, I}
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

// ref is Qwen4MoeTextModel's forward pass written out in float64 from modeling_qwen4_moe.py
// (transformers 5.26.0) over a sequence from position 0, with the n-gram embedding's rows given
// (ngram, a row a token, as the host reads them): Qwen4MoeTextGatedResidual, Qwen4MoeTextPLELayer
// with causal_conv1d_fn, Qwen4MoeTextGatedDeltaNet with torch_recurrent_gated_delta_rule,
// Qwen4MoeTextAttention with every token chosen (the dense context), Qwen4MoeTextSparseMoeBlock.
// The weights the programs store in fp16 are rounded to fp16 (f16), and so are their constants
// (1 + w of the norms, the epsilons, the rotary tables); the experts are the host's, not rounded.
// It returns the streams after each layer and the logits.
type ref struct {
	t *testing.T
	c *Config
	w llm.Weights
}

func (r ref) onePlus(name string) []float64 {
	v := f64(r.t, r.w, name)
	for i := range v {
		v[i] = round16(1 + v[i])
	}
	return v
}

// rms is a row normalized times gamma, the epsilon an fp16 constant.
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

// groupRMS is Qwen4MoeTextRMSNorm with group_size d over a row of streams.
func (r ref) groupRMS(v []float64, name string) []float64 {
	g := r.onePlus(name)
	d := r.c.HiddenSize
	out := make([]float64, len(v))
	for k := 0; k < len(v); k += d {
		copy(out[k:k+d], rms(v[k:k+d], g[k:k+d], r.c.NormEps))
	}
	return out
}

// hyper is Qwen4MoeTextGatedResidual on a row of streams: the mix and the injection's weights.
func (r ref) hyper(h []float64, p string, combine bool) (mixed, inj []float64) {
	c := r.c
	hc, d := c.HCCount, c.HiddenSize
	hn := r.groupRMS(h, p+"hc_norm.weight")
	a := matvec(f16(r.t, r.w, p+"input_mix_weight_down.weight"), c.HCLowRank, hn)
	for i := range a {
		a[i] = silu(a[i] / float64(hc))
	}
	u := matvec(f16(r.t, r.w, p+"input_mix_weight_up.weight"), hc*d, a)
	mixed = make([]float64, d)
	for k := range hc {
		for j := range d {
			mixed[j] += sigmoid(u[k*d+j]) * hn[k*d+j] / float64(hc)
		}
	}
	if !combine {
		return mixed, nil
	}
	inj = matvec(f16(r.t, r.w, p+"block_inject_weight.weight"), hc, hn)
	for k := range inj {
		inj[k] = 2 * sigmoid(inj[k]/float64(hc))
	}
	return mixed, inj
}

func addInjected(h, inj, o []float64) {
	d := len(o)
	for k := range inj {
		for j := range d {
			h[k*d+j] += inj[k] * o[j]
		}
	}
}

func (r ref) forward(x [][]float64, ngram [][]float64) (streams [][][]float64, logits [][]float64) {
	h := make([][]float64, len(x))
	for i := range h {
		for range r.c.HCCount {
			h[i] = append(h[i], x[i]...)
		}
	}
	return r.layers(h, ngram)
}

// layers is the model's layers, its last mixer and its output layer on the streams h entering
// layer 0 (which it changes).
func (r ref) layers(h [][]float64, ngram [][]float64) (streams [][][]float64, logits [][]float64) {
	c, t, w := r.c, r.t, r.w
	s, d, hc := len(h), c.HiddenSize, c.HCCount
	inv := c.RopeInvFreq()
	rot := c.RotaryDim()
	ropeAt := func(v []float64, pos int) {
		half := rot / 2
		out := make([]float64, rot)
		for j := range rot {
			f := inv[j%half]
			cos, sin := round16(math.Cos(float64(pos)*f)), round16(math.Sin(float64(pos)*f))
			var rh float64
			if j < half {
				rh = -v[j+half]
			} else {
				rh = v[j-half]
			}
			out[j] = v[j]*cos + rh*sin
		}
		copy(v, out)
	}
	for l := range c.NumLayers {
		lp := c.layer(l)
		if l == c.NGramLayer() {
			p := lp + "ple."
			kp, vp := f16(t, w, p+"key_proj.weight"), f16(t, w, p+"value_proj.weight")
			cw := f64(t, w, p+"conv1d.weight")
			K, dil := c.PLEConvKernel, c.NGramSize
			gv, normed := make([][]float64, s), make([][]float64, s)
			for i := range s {
				key := r.groupRMS(matvec(kp, hc*d, ngram[i]), p+"norm_key.weight")
				val := matvec(vp, d, ngram[i])
				q := r.groupRMS(h[i], p+"norm_query.weight")
				gv[i] = make([]float64, hc*d)
				for k := range hc {
					var g float64
					for j := range d {
						g += key[k*d+j] * q[k*d+j]
					}
					g /= round16(math.Sqrt(float64(d))) // the program's sqrt(d), an fp16 constant
					sg := math.Copysign(math.Sqrt(math.Max(math.Abs(g), 1e-6)), g)
					for j := range d {
						gv[i][k*d+j] = sigmoid(sg) * val[j]
					}
				}
				normed[i] = r.groupRMS(gv[i], p+"norm_conv.weight")
			}
			for i := range s {
				for ch := range hc * d {
					var acc float64
					for j := range K {
						if src := i + (j-(K-1))*dil; src >= 0 {
							acc += round16(cw[ch*K+j]) * normed[src][ch]
						}
					}
					h[i][ch] += gv[i][ch] + silu(acc)
				}
			}
		}
		mixed, injA := make([][]float64, s), make([][]float64, s)
		for i := range s {
			mixed[i], injA[i] = r.hyper(h[i], lp+"attn_hyper_connection.", true)
		}
		var mix [][]float64
		if c.IsLinear(l) {
			mix = r.gatedDeltaNet(lp+"linear_attn.", mixed)
		} else {
			a := lp + "self_attn."
			nh, nkv, hd := c.NumHeads, c.NumKVHeads, c.HeadDim
			wq, wk, wv, wo := f16(t, w, a+"q_proj.weight"), f16(t, w, a+"k_proj.weight"), f16(t, w, a+"v_proj.weight"), f16(t, w, a+"o_proj.weight")
			qn, kn := r.onePlus(a+"q_norm.weight"), r.onePlus(a+"k_norm.weight")
			q, k, v := make([][][]float64, s), make([][][]float64, s), make([][][]float64, s)
			gate := make([][]float64, s)
			for i := range s {
				qg := matvec(wq, 2*nh*hd, mixed[i])
				kk, vv := matvec(wk, nkv*hd, mixed[i]), matvec(wv, nkv*hd, mixed[i])
				gate[i] = make([]float64, nh*hd)
				for hh := range nh {
					qh := rms(qg[hh*2*hd:hh*2*hd+hd], qn, c.NormEps)
					ropeAt(qh, i)
					q[i] = append(q[i], qh)
					copy(gate[i][hh*hd:], qg[hh*2*hd+hd:(hh+1)*2*hd])
				}
				for hh := range nkv {
					kh := rms(kk[hh*hd:(hh+1)*hd], kn, c.NormEps)
					ropeAt(kh, i)
					k[i] = append(k[i], kh)
					v[i] = append(v[i], vv[hh*hd:(hh+1)*hd])
				}
			}
			scale := 1 / math.Sqrt(float64(hd))
			var chosen [][]bool
			if c.mtp {
				// the multi-token prediction layer's attention has no indexer
				chosen = make([][]bool, s)
				for i := range chosen {
					chosen[i] = slices.Repeat([]bool{true}, s)
				}
			} else {
				chosen = r.indexer(a+"indexer.", mixed, ropeAt)
			}
			mix = make([][]float64, s)
			for i := range s {
				o := make([]float64, nh*hd)
				for hh := range nh {
					kvh := hh / (nh / nkv)
					sc := make([]float64, i+1)
					top := math.Inf(-1)
					for j := 0; j <= i; j++ {
						if !chosen[i][j] {
							sc[j] = math.Inf(-1)
							continue
						}
						for e := range hd {
							sc[j] += q[i][hh][e] * k[j][kvh][e]
						}
						sc[j] *= scale
						top = math.Max(top, sc[j])
					}
					var sum float64
					for j := range sc {
						sc[j] = math.Exp(sc[j] - top) // (0 for a token not chosen)
						sum += sc[j]
					}
					for j := range sc {
						for e := range hd {
							o[hh*hd+e] += sc[j] / sum * v[j][kvh][e]
						}
					}
				}
				for e := range o {
					o[e] *= sigmoid(gate[i][e])
				}
				mix[i] = matvec(wo, d, o)
			}
		}
		for i := range s {
			addInjected(h[i], injA[i], mix[i])
			f, inj := r.hyper(h[i], lp+"mlp_hyper_connection.", true)
			addInjected(h[i], inj, r.moe(lp+"mlp.", f))
		}
		snap := make([][]float64, s)
		for i := range h {
			snap[i] = append([]float64(nil), h[i]...)
		}
		streams = append(streams, snap)
	}
	head := f16(t, w, c.Head())
	for i := range s {
		f, _ := r.hyper(h[i], c.mixer(), false)
		logits = append(logits, matvec(head, c.VocabSize, f))
	}
	return streams, logits
}

// indexer is Qwen4MoeTextQSAIndexer with select_compression_indices over the rows hn from position
// 0: for each query, which keys it attends to. A group of compress tokens is complete for a query
// whose count (its position + 1) reaches its end; its key is the mean of its raw keys through
// k_layernorm, rotated at its first position; its score the heads' relu(q·k) summed over
// sqrt(D); the top budget/compress complete groups (and the groups tied with the last of them)
// and the unfinished group's tokens up to the query are chosen.
func (r ref) indexer(p string, hn [][]float64, ropeAt func([]float64, int)) [][]bool {
	c := r.c
	s, nh, D, g := len(hn), c.IndexerHeads, c.IndexerHeadDim, c.IndexerCompress
	w := f16(r.t, r.w, p+"index_qk_proj.weight")
	qn, kn := r.onePlus(p+"q_layernorm.weight"), r.onePlus(p+"k_layernorm.weight")
	q := make([][][]float64, s)
	raw := make([][]float64, s)
	for i := range s {
		qk := matvec(w, (nh+1)*D, hn[i])
		for h := range nh {
			v := rms(qk[h*D:(h+1)*D], qn, c.NormEps)
			ropeAt(v, i)
			q[i] = append(q[i], v)
		}
		raw[i] = qk[nh*D:]
	}
	keys := make([][]float64, s/g) // the groups' keys
	for k := range keys {
		mean := make([]float64, D)
		for j := range g {
			for e := range D {
				mean[e] += raw[k*g+j][e] / float64(g)
			}
		}
		keys[k] = rms(mean, kn, c.NormEps)
		ropeAt(keys[k], k*g)
	}
	out := make([][]bool, s)
	for i := range s {
		count := i + 1
		complete := count / g
		type gs struct {
			k int
			s float64
		}
		var scores []gs
		for k := range complete {
			var sum float64
			for h := range nh {
				var dot float64
				for e := range D {
					dot += q[i][h][e] * keys[k][e]
				}
				sum += math.Max(dot, 0)
			}
			scores = append(scores, gs{k, sum / math.Sqrt(float64(D))})
		}
		sort.SliceStable(scores, func(a, b int) bool { return scores[a].s > scores[b].s })
		out[i] = make([]bool, count)
		for n, x := range scores {
			// the budget's groups, and those tied with the last of them: the program takes every
			// group at the threshold (indexer.go), where torch.topk takes some of them
			if b := c.IndexerBudget / g; n >= b && x.s < scores[b-1].s {
				break
			}
			for j := range g {
				out[i][x.k*g+j] = true
			}
		}
		for j := complete * g; j < count; j++ {
			out[i][j] = true
		}
	}
	return out
}

// gatedDeltaNet is Qwen4MoeTextGatedDeltaNet over the rows hn from a zero state.
func (r ref) gatedDeltaNet(a string, hn [][]float64) [][]float64 {
	c, t, w := r.c, r.t, r.w
	s, d := len(hn), c.HiddenSize
	hk, hv, dk, dv, K := c.LinearKeyHeads, c.LinearValueHeads, c.LinearKeyDim, c.LinearValueDim, c.ConvKernel
	kd, vd, cd := c.keyDim(), c.valueDim(), c.convDim()
	wqkv, wz, wb, wa := f16(t, w, a+"in_proj_qkv.weight"), f16(t, w, a+"in_proj_z.weight"), f16(t, w, a+"in_proj_b.weight"), f16(t, w, a+"in_proj_a.weight")
	cw, wo, gn := f16(t, w, a+"conv1d.weight"), f16(t, w, a+"out_proj.weight"), f16(t, w, a+"norm.weight")
	alog, dt := f64(t, w, a+"A_log"), f16(t, w, a+"dt_bias")
	proj := make([][]float64, s)
	for i := range hn {
		proj[i] = matvec(wqkv, cd, hn[i])
	}
	conv := make([][]float64, s)
	for i := range conv {
		conv[i] = make([]float64, cd)
		for ch := range cd {
			var acc float64
			for j := range K {
				if src := i + j - (K - 1); src >= 0 {
					acc += cw[ch*K+j] * proj[src][ch]
				}
			}
			conv[i][ch] = silu(acc)
		}
	}
	l2 := func(v []float64) []float64 {
		var ss float64
		for _, a := range v {
			ss += a * a
		}
		n := float64(len(v))
		out := make([]float64, len(v))
		for i, a := range v {
			out[i] = a / math.Sqrt(ss+n*round16(1e-6/n))
		}
		return out
	}
	state := make([]float64, hv*dk*dv)
	out := make([][]float64, s)
	for i := range s {
		z, b, av := matvec(wz, vd, hn[i]), matvec(wb, hv, hn[i]), matvec(wa, hv, hn[i])
		o := make([]float64, vd)
		for j := range hv {
			g := j / (hv / hk)
			q := l2(conv[i][g*dk : (g+1)*dk])
			k := l2(conv[i][kd+g*dk : kd+(g+1)*dk])
			v := conv[i][2*kd+j*dv : 2*kd+(j+1)*dv]
			for e := range q {
				q[e] /= math.Sqrt(float64(dk))
			}
			beta := sigmoid(b[j])
			decay := math.Exp(round16(-math.Exp(alog[j])) * softplus(av[j]+dt[j]))
			S := state[j*dk*dv : (j+1)*dk*dv]
			for e := range S {
				S[e] *= decay
			}
			for e := range dv {
				var mem float64
				for x := range dk {
					mem += S[x*dv+e] * k[x]
				}
				delta := (v[e] - mem) * beta
				for x := range dk {
					S[x*dv+e] += k[x] * delta
				}
			}
			oh := make([]float64, dv)
			for e := range dv {
				for x := range dk {
					oh[e] += S[x*dv+e] * q[x]
				}
			}
			// Qwen4MoeTextRMSNormGated with output_gate_type's activation; the program's eps
			var ms float64
			for _, a := range oh {
				ms += a * a
			}
			r2 := float64(oScale/oNormIn) * float64(oScale/oNormIn)
			inv := 1 / math.Sqrt(ms/float64(dv)+round16(c.NormEps*r2)/r2)
			for e := range oh {
				act := sigmoid(z[j*dv+e])
				if c.OutputGateType == "silu" {
					act = silu(z[j*dv+e])
				}
				o[j*dv+e] = oh[e] * inv * gn[e] * act
			}
		}
		out[i] = matvec(wo, d, o)
	}
	return out
}

// moe is Qwen4MoeTextSparseMoeBlock on a row f: the router's softmax, its top k renormalized,
// the experts (not rounded), and the shared expert times the sigmoid of its gate.
func (r ref) moe(p string, f []float64) []float64 {
	c := r.c
	H, E, S := c.HiddenSize, c.NumExperts, c.SharedIntermediate
	logits := matvec(f16(r.t, r.w, p+"gate.weight"), E, f)
	top := math.Inf(-1)
	for _, v := range logits {
		top = math.Max(top, v)
	}
	probs := make([]float64, E)
	var sum float64
	for e, v := range logits {
		probs[e] = math.Exp(v - top)
		sum += probs[e]
	}
	order := make([]int, E)
	for e := range order {
		order[e] = e
		probs[e] /= sum
	}
	sort.SliceStable(order, func(a, b int) bool { return probs[order[a]] > probs[order[b]] })
	idx := order[:c.TopK]
	wt := make([]float64, c.TopK)
	var tsum float64
	for k, e := range idx {
		wt[k] = probs[e]
		tsum += wt[k]
	}
	for k := range wt {
		wt[k] /= tsum
	}
	out := r.experts(p, f, idx, wt)
	g, u := matvec(f16(r.t, r.w, p+"shared_expert.gate_proj.weight"), S, f), matvec(f16(r.t, r.w, p+"shared_expert.up_proj.weight"), S, f)
	for j := range g {
		g[j] = silu(g[j]) * u[j]
	}
	y := matvec(f16(r.t, r.w, p+"shared_expert.down_proj.weight"), H, g)
	gate := sigmoid(matvec(f16(r.t, r.w, p+"shared_expert_gate.weight"), 1, f)[0])
	for j := range out {
		out[j] += gate * y[j]
	}
	return out
}

// experts is Qwen4MoeTextExperts on a row f: the gate the first half of gate_up_proj's rows.
func (r ref) experts(p string, f []float64, idx []int, wt []float64) []float64 {
	H, I := r.c.HiddenSize, r.c.MoEIntermediate
	gu, dn := f64(r.t, r.w, p+"experts.gate_up_proj"), f64(r.t, r.w, p+"experts.down_proj")
	out := make([]float64, H)
	for k, e := range idx {
		act := make([]float64, I)
		for j := range I {
			var g, u float64
			for m := range H {
				g += gu[(e*2*I+j)*H+m] * f[m]
				u += gu[(e*2*I+I+j)*H+m] * f[m]
			}
			act[j] = silu(g) * u
		}
		for row := range H {
			var y float64
			for j := range I {
				y += dn[(e*H+row)*I+j] * act[j]
			}
			out[row] += wt[k] * y
		}
	}
	return out
}

// inputs16 is the tokens' embeddings and n-gram rows rounded to fp16, as the programs take them.
func inputs16(t *testing.T, c *Config, w llm.Weights, ids []int32) (x, ngram []float32) {
	t.Helper()
	x, err := llm.Embed(w, c, ids)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range x {
		x[i] = mlpackage.Float16Value(mlpackage.Float16Bits(v))
	}
	// pseudo random rows of the n-gram table, a token's own
	ngram = make([]float32, len(ids)*c.PLEEmbedDim)
	for i, id := range ids {
		for j := range c.PLEEmbedDim {
			v := 0.5 * math.Sin(float64(int(id)*131+j*7+i))
			ngram[i*c.PLEEmbedDim+j] = mlpackage.Float16Value(mlpackage.Float16Bits(float32(v)))
		}
	}
	return x, ngram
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

// host runs layer's experts for the test (as the reference's, in float64) on the parts' moe_x_N
// and moe_logits_N, the experts chosen by the host's routing (experts.Routing.Choose).
func host(t *testing.T, c *Config, w llm.Weights, layer int, xs, logits []float32, rows int) []float32 {
	H, E, K := c.HiddenSize, c.NumExperts, c.TopK
	r := ref{t, c, w}
	out := make([]float32, rows*H)
	for row := range rows {
		idx, wt := make([]int, K), make([]float32, K)
		c.Routing().Choose(logits[row*E:(row+1)*E], nil, idx, wt)
		f := make([]float64, H)
		for j := range f {
			f[j] = float64(xs[row*H+j])
		}
		w64 := make([]float64, K)
		for k := range wt {
			w64[k] = float64(wt[k])
		}
		for j, v := range r.experts(c.layer(layer)+"mlp.", f, idx, w64) {
			out[row*H+j] = float32(v)
		}
	}
	return out
}

// partsOf builds the parts llm.PlanRouted cuts for opts.
func partsOf(t *testing.T, c interface {
	llm.Model
	llm.Cached
}, w llm.Weights, opts llm.Options) []part {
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

type part struct {
	plan llm.Part
	p    *milcpu.Program
	ins  []mlpackage.Feature
	outs []mlpackage.Feature
}

// chain runs a step through the parts: x the step's embeddings, vals the other inputs (the
// n-gram rows, the step's inputs and the state, which it does not change), and the host's experts
// between the parts. It returns y of the last part, every output by name, and the streams after
// each layer (rows of the step).
func chain(t *testing.T, c *Config, w llm.Weights, parts []part, x []float32, vals map[string][]float32, rows int) (y []float32, outs map[string][]float32, streams [][]float32) {
	t.Helper()
	outs = map[string][]float32{}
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
		if pt.plan.Layers != llm.NoLayers {
			// the streams after layer Start, as the part computes them first
			l := pt.plan.Start
			o, res, inj := cur, outs[fmt.Sprintf("hc_res_%d", l)], outs[fmt.Sprintf("hc_inj_%d", l)]
			moe := outs[fmt.Sprintf("moe_o_%d", l)]
			d, hc := c.HiddenSize, c.HCCount
			h := make([]float32, len(res))
			for r := range len(res) / (hc * d) {
				for k := range hc {
					for j := range d {
						h[(r*hc+k)*d+j] = res[(r*hc+k)*d+j] + inj[r*hc+k]*(o[r*d+j]+moe[r*d+j])
					}
				}
			}
			streams = append(streams, h)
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
	return cur, outs, streams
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

// The parts, chained with the host's experts, compute the reference's streams after each layer
// and its logits.
func TestAgainstFP64(t *testing.T) {
	c, w := tiny(t)
	ids := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3}
	x, ngram := inputs16(t, c, w, ids)
	streams, want := ref{t, c, w}.forward(rows64(x, c.HiddenSize), rows64(ngram, c.PLEEmbedDim))
	parts := partsOf(t, c, w, llm.Options{Seq: len(ids), Format: "fp16", FormatFor: []string{"lm_head=fp16"}})
	got, _, hs := chain(t, c, w, parts, x, map[string][]float32{"ngram": ngram}, len(ids))
	if len(hs) != c.NumLayers {
		t.Fatalf("%d layers' streams, want %d", len(hs), c.NumLayers)
	}
	for l, h := range hs {
		if e := relErr64(h, streams[l], c.streams()); e > 1e-4 {
			t.Errorf("layer %d: relative error %g against the reference", l, e)
		}
	}
	e := relErr64(got, want, c.VocabSize)
	if e > 1e-4 {
		t.Errorf("logits: relative error %g against the reference", e)
	}
	t.Logf("logits: relative error %.2g", e)
}

// Steps of 3 tokens with the state the host keeps (the KV cache, the convolutions' windows, the
// Gated DeltaNet's state), the last step padded, and steps of a token, give the logits of the
// whole sequence at once.
func TestCachedSteps(t *testing.T) {
	// longer than the n-gram embedding's window (9 rows), so that every row of it is read
	ids := []int32{3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7}
	for _, q := range []int{3, 1} {
		t.Run(fmt.Sprint(q), func(t *testing.T) { testCachedSteps(t, ids, q, 16) })
	}
}

// longIDs are past the tiny model's dense context (35): its indexer chooses 8 groups of 4.
func longIDs() []int32 {
	ids := make([]int32, 48)
	for i := range ids {
		ids[i] = int32((i*7 + 3) % 47)
	}
	return ids
}

// Past the dense context the program's indexer chooses what the reference's does: a whole
// sequence at once, and steps with the indexer's keys in their cache (kv_idx_N).
func TestSparseAgainstFP64(t *testing.T) {
	c, w := tiny(t)
	ids := longIDs()
	x, ngram := inputs16(t, c, w, ids)
	_, want := ref{t, c, w}.forward(rows64(x, c.HiddenSize), rows64(ngram, c.PLEEmbedDim))
	parts := partsOf(t, c, w, llm.Options{Seq: len(ids), Format: "fp16", FormatFor: []string{"lm_head=fp16"}})
	got, _, _ := chain(t, c, w, parts, x, map[string][]float32{"ngram": ngram}, len(ids))
	e := relErr64(got, want, c.VocabSize)
	if e > 1e-4 {
		t.Errorf("logits: relative error %g against the reference", e)
	}
	t.Logf("logits: relative error %.2g", e)
}

func TestSparseCachedSteps(t *testing.T) {
	for _, q := range []int{3, 1} {
		t.Run(fmt.Sprint(q), func(t *testing.T) { testCachedSteps(t, longIDs(), q, 52) })
	}
}

func testCachedSteps(t *testing.T, ids []int32, q, cache int) {
	c, w := tiny(t)
	x, ngram := inputs16(t, c, w, ids)
	_, want := ref{t, c, w}.forward(rows64(x, c.HiddenSize), rows64(ngram, c.PLEEmbedDim))
	parts := partsOf(t, c, w, llm.Options{Seq: q, Cache: cache, Format: "fp16", FormatFor: []string{"lm_head=fp16"}})
	d, pe := c.HiddenSize, c.PLEEmbedDim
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
	for pos := 0; pos < len(ids); pos += q {
		valid := min(q, len(ids)-pos)
		xs, ng := make([]float32, q*d), make([]float32, q*pe)
		copy(xs, x[pos*d:(pos+valid)*d])
		copy(ng, ngram[pos*pe:(pos+valid)*pe])
		vals := map[string][]float32{"ngram": ng}
		for k, v := range c.StepInputs(pos, valid, q, cache) {
			vals[k] = v
		}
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
	}
	e := relErr64(got, want, c.VocabSize)
	if e > 1e-4 {
		t.Errorf("logits of the steps: relative error %g against the reference", e)
	}
	t.Logf("relative error %.2g", e)
}

// A program split at its attention is not built, nor one past the dense context whose cache is not
// of the indexer's whole groups.
func TestBuildRejects(t *testing.T) {
	c, w := tiny(t)
	for _, opts := range []llm.Options{
		{Seq: 1, Cache: c.DenseContext() + 2, Start: 1, Layers: 1},
		{Seq: 1, Cache: 16, Paged: 8, Start: 1, Layers: 1},
		{Seq: 4, Start: 1, Layers: 2},
	} {
		b := mlpackage.NewBuilder("CoreML8", nil)
		if _, _, err := c.BuildCached(b, w, opts); err == nil {
			t.Errorf("%+v: built", opts)
		}
	}
}

// A conversation that begins on a program within the dense context (no indexer, its cache of 32)
// and moves to one past it (a cache of 52, the indexer) with what the first wrote (a tier): the
// indexer's keys of the positions before are in the cache, as the attention's keys are.
func TestTierMove(t *testing.T) {
	c, w := tiny(t)
	ids := longIDs()
	x, ngram := inputs16(t, c, w, ids)
	_, want := ref{t, c, w}.forward(rows64(x, c.HiddenSize), rows64(ngram, c.PLEEmbedDim))
	d, pe := c.HiddenSize, c.PLEEmbedDim
	opts := func(cache int) llm.Options {
		return llm.Options{Seq: 1, Cache: cache, Format: "fp16", FormatFor: []string{"lm_head=fp16"}}
	}
	short, long := partsOf(t, c, w, opts(32)), partsOf(t, c, w, opts(52))
	state := func(parts []part) (map[string][]float32, map[string][]int) {
		st, sh := map[string][]float32{}, map[string][]int{}
		for _, pt := range parts {
			for _, f := range pt.ins {
				if llm.CacheInput(f.Name) {
					n := 1
					for _, v := range f.Shape {
						n *= v
					}
					st[f.Name], sh[f.Name] = make([]float32, n), f.Shape
				}
			}
		}
		return st, sh
	}
	st, sh := state(short)
	cache := 32
	parts := short
	var got []float32
	for pos := range len(ids) {
		if pos == 20 {
			// to the longer cache: the caches' rows at their positions, the rest as they are
			lst, lsh := state(long)
			for name, v := range lst {
				old, ok := st[name]
				if !ok {
					t.Fatalf("the short cache's programs have no %s", name)
				}
				if strings.HasPrefix(name, "kv_") {
					heads, hd := lsh[name][1], lsh[name][3]
					for hh := range heads {
						copy(v[hh*52*hd:(hh*52+pos)*hd], old[hh*32*hd:(hh*32+pos)*hd])
					}
				} else {
					copy(v, old)
				}
			}
			st, sh, cache, parts = lst, lsh, 52, long
		}
		vals := map[string][]float32{"ngram": ngram[pos*pe : (pos+1)*pe]}
		for k, v := range c.StepInputs(pos, 1, 1, cache) {
			vals[k] = v
		}
		for k, v := range st {
			vals[k] = v
		}
		y, outs, _ := chain(t, c, w, parts, x[pos*d:(pos+1)*d], vals, 1)
		got = append(got, y[:c.VocabSize]...)
		for name, v := range st {
			nv := outs[name+"_new"]
			if strings.HasPrefix(name, "kv_") {
				heads, hd := sh[name][1], sh[name][3]
				for hh := range heads {
					copy(v[(hh*cache+pos)*hd:(hh*cache+pos+1)*hd], nv[hh*hd:(hh+1)*hd])
				}
			} else {
				copy(v, nv)
			}
		}
	}
	e := relErr64(got, want, c.VocabSize)
	if e > 1e-4 {
		t.Errorf("relative error %g against the reference", e)
	}
	t.Logf("relative error %.2g", e)
}

// Split at the attention (llm.Paged), the parts with the test's host between them: the attention
// over its own caches of every position, narrowed past the dense context by the model's host
// indexers (llm.Indexed: hostIndexer, fed the parts' idx_k_N and asked with their idx_q_N), in
// steps of 3 and of 1 past the tiny model's dense context, give the reference's logits.
func TestPagedSteps(t *testing.T) {
	for _, q := range []int{3, 1} {
		t.Run(fmt.Sprint(q), func(t *testing.T) { testPagedSteps(t, q) })
	}
}

func testPagedSteps(t *testing.T, q int) {
	c, w := tiny(t)
	ids := longIDs()
	x, ngram := inputs16(t, c, w, ids)
	_, want := ref{t, c, w}.forward(rows64(x, c.HiddenSize), rows64(ngram, c.PLEEmbedDim))
	const cache = 52
	parts := partsOf(t, c, w, llm.Options{Seq: q, Cache: cache, Paged: 16, Format: "fp16", FormatFor: []string{"lm_head=fp16"}})
	idx, err := c.Indexers(w)
	if err != nil {
		t.Fatal(err)
	}
	d, pe := c.HiddenSize, c.PLEEmbedDim
	nh, nkv, hd := c.NumHeads, c.NumKVHeads, c.HeadDim
	D, ih := c.IndexerHeadDim, c.IndexerHeads
	state := map[string][]float32{}
	for _, pt := range parts {
		for _, f := range pt.ins {
			if llm.CacheInput(f.Name) {
				n := 1
				for _, v := range f.Shape {
					n *= v
				}
				state[f.Name] = make([]float32, n)
			}
		}
	}
	kc, vc := map[int][]float32{}, map[int][]float32{} // (nkv, cache, hd) by layer
	ic := map[int][]byte{}                             // the indexer's raw keys, fp16 (cache, D)
	for _, l := range c.FullLayers() {
		kc[l], vc[l] = make([]float32, nkv*cache*hd), make([]float32, nkv*cache*hd)
		ic[l] = make([]byte, 2*cache*D)
	}
	f16 := func(v []float32) []byte {
		b := make([]byte, 2*len(v))
		vecops.F32ToF16(b, v)
		return b
	}
	var got []float32
	for pos := 0; pos < len(ids); pos += q {
		valid := min(q, len(ids)-pos)
		xs, ng := make([]float32, q*d), make([]float32, q*pe)
		copy(xs, x[pos*d:(pos+valid)*d])
		copy(ng, ngram[pos*pe:(pos+valid)*pe])
		vals := map[string][]float32{"ngram": ng}
		for k, v := range c.PagedStepInputs(pos, valid, q, cache) {
			vals[k] = v
		}
		for k, v := range state {
			vals[k] = v
		}
		// the host's attention of layer l after the part that outputs its queries
		attend := func(l int, outs map[string][]float32) {
			kn, vn := outs[fmt.Sprintf("kv_k_%d_new", l)], outs[fmt.Sprintf("kv_v_%d_new", l)]
			for h := range nkv {
				for r := range valid {
					copy(kc[l][(h*cache+pos+r)*hd:(h*cache+pos+r+1)*hd], kn[(h*q+r)*hd:(h*q+r+1)*hd])
					copy(vc[l][(h*cache+pos+r)*hd:(h*cache+pos+r+1)*hd], vn[(h*q+r)*hd:(h*q+r+1)*hd])
				}
			}
			copy(ic[l][2*pos*D:], f16(outs[fmt.Sprintf("kv_idx_%d_new", l)][:valid*D]))
			idx[l].Update(func(p int) []byte { return ic[l][2*p*D : 2*(p+1)*D] }, pos, pos+valid)
			qa, iq := outs[fmt.Sprintf("attn_q_%d", l)], outs[fmt.Sprintf("idx_q_%d", l)]
			o := make([]float32, nh*q*hd)
			keep := make([]bool, pos+q)
			for r := range valid {
				count := pos + r + 1
				narrowed := idx[l].Choose(f16(iq[r*ih*D:(r+1)*ih*D]), count, keep)
				for hh := range nh {
					kvh := hh / (nh / nkv)
					sc := make([]float64, count)
					top := math.Inf(-1)
					for j := range count {
						if narrowed && !keep[j] {
							sc[j] = math.Inf(-1)
							continue
						}
						for e := range hd {
							sc[j] += float64(qa[(hh*q+r)*hd+e]) * float64(kc[l][(kvh*cache+j)*hd+e])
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
							o[(hh*q+r)*hd+e] += float32(sc[j] / sum * float64(vc[l][(kvh*cache+j)*hd+e]))
						}
					}
				}
			}
			outs[fmt.Sprintf("attn_o_%d", l)] = o
		}
		y, outs := chainHost(t, c, w, parts, xs, vals, q, attend)
		got = append(got, y[:valid*c.VocabSize]...)
		for name, v := range state {
			copy(v, outs[name+"_new"])
		}
	}
	e := relErr64(got, want, c.VocabSize)
	if e > 1e-4 {
		t.Errorf("relative error %g against the reference", e)
	}
	t.Logf("relative error %.2g", e)
}

// chainHost is chain with the host's attention: after a part that outputs attn_q_N, attend
// adds attn_o_N to the outputs.
func chainHost(t *testing.T, c *Config, w llm.Weights, parts []part, x []float32, vals map[string][]float32, rows int, attend func(int, map[string][]float32)) (y []float32, outs map[string][]float32) {
	t.Helper()
	outs = map[string][]float32{}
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
			if n, ok := strings.CutPrefix(f.Name, "attn_q_"); ok {
				var l int
				fmt.Sscan(n, &l)
				attend(l, outs)
			}
		}
	}
	return cur, outs
}
