package ggmldec

import (
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
)

// nhTiny is a small Nemotron-H MoE: Mamba, MoE, attention, MoE, Mamba, MoE blocks.
type nhTiny struct {
	kinds                    []int
	hidden, vocab            int
	inner, nh, ng, ds, convK int
	heads, kvHeads, hd       int
	experts, used, ff, shff  int
	scale, eps               float64
	w                        map[string][]float64 // row major, outermost first (the GGUF's Shape)
	shapes                   map[string][]int
}

// newNHTiny is the small model, or with wide one of the HTP's shapes (the rows of its kernels:
// the small one's 32 columns failed its matrix products).
func newNHTiny(seed uint64, wide bool) *nhTiny {
	m := &nhTiny{kinds: []int{nhMamba, nhMoE, nhAttention, nhMoE, nhMamba, nhMoE}, hidden: 32, vocab: 48,
		inner: 32, nh: 8, ng: 2, ds: 8, convK: 4, heads: 4, kvHeads: 2, hd: 8,
		experts: 8, used: 2, ff: 32, shff: 16, scale: 2.5, eps: 1e-5,
		w: map[string][]float64{}, shapes: map[string][]int{}}
	if k := os.Getenv("NEMOTRONH_TINY_KINDS"); k != "" { // a pattern of M, * and E (llama.cpp's hybrid_override_pattern)
		m.kinds = nil
		for _, r := range k {
			m.kinds = append(m.kinds, map[rune]int{'M': nhMamba, '*': nhAttention, 'E': nhMoE}[r])
		}
	}
	if wide {
		m.hidden, m.vocab, m.inner, m.nh, m.ng, m.ds = 256, 512, 512, 8, 2, 128
		m.heads, m.kvHeads, m.hd, m.experts, m.used, m.ff, m.shff = 4, 2, 128, 16, 4, 192, 256
	}
	r := rand.New(rand.NewPCG(seed, 7))
	add := func(name string, sd, mean float64, shape ...int) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		v := make([]float64, n)
		for i := range v {
			// rounded to f32, as the file holds them
			v[i] = float64(float32(mean + sd*r.NormFloat64()))
		}
		m.w[name], m.shapes[name] = v, shape
	}
	E, ch := m.hidden, m.inner+2*m.ng*m.ds
	add("token_embd.weight", 1, 0, m.vocab, E)
	add("output_norm.weight", 0.1, 1, E)
	add("output.weight", 1/math.Sqrt(float64(E)), 0, m.vocab, E)
	for il, k := range m.kinds {
		p := "blk." + strconv.Itoa(il) + "."
		add(p+"attn_norm.weight", 0.1, 1, E)
		switch k {
		case nhMamba:
			add(p+"ssm_in.weight", 1/math.Sqrt(float64(E)), 0, m.inner+ch+m.nh, E)
			add(p+"ssm_conv1d.weight", 0.4, 0, ch, m.convK)
			add(p+"ssm_conv1d.bias", 0.1, 0, ch)
			add(p+"ssm_dt.bias", 0.5, -1, m.nh)
			add(p+"ssm_a", 0.3, 0, m.nh, 1)
			for i, v := range m.w[p+"ssm_a"] {
				m.w[p+"ssm_a"][i] = float64(float32(-math.Exp(v))) // A = -exp(A_log), as llama.cpp's converter writes it
			}
			add(p+"ssm_d", 0.3, 1, m.nh, 1)
			add(p+"ssm_norm.weight", 0.1, 1, m.ng, m.inner/m.ng)
			add(p+"ssm_out.weight", 1/math.Sqrt(float64(m.inner)), 0, E, m.inner)
		case nhAttention:
			add(p+"attn_q.weight", 1/math.Sqrt(float64(E)), 0, m.heads*m.hd, E)
			add(p+"attn_k.weight", 1/math.Sqrt(float64(E)), 0, m.kvHeads*m.hd, E)
			add(p+"attn_v.weight", 1/math.Sqrt(float64(E)), 0, m.kvHeads*m.hd, E)
			add(p+"attn_output.weight", 1/math.Sqrt(float64(m.heads*m.hd)), 0, E, m.heads*m.hd)
		case nhMoE:
			add(p+"ffn_gate_inp.weight", 1/math.Sqrt(float64(E)), 0, m.experts, E)
			add(p+"exp_probs_b.bias", 0.3, 0, m.experts)
			add(p+"ffn_up_exps.weight", 1/math.Sqrt(float64(E)), 0, m.experts, m.ff, E)
			add(p+"ffn_down_exps.weight", 1/math.Sqrt(float64(m.ff)), 0, m.experts, E, m.ff)
			add(p+"ffn_up_shexp.weight", 1/math.Sqrt(float64(E)), 0, m.shff, E)
			add(p+"ffn_down_shexp.weight", 1/math.Sqrt(float64(m.shff)), 0, E, m.shff)
		}
	}
	return m
}

func (m *nhTiny) write(t *testing.T, path string) {
	t.Helper()
	var w gguf.Writer
	k := func(s string) string { return NemotronHArch + "." + s }
	w.KV("general.architecture", NemotronHArch)
	w.KV(k("embedding_length"), uint32(m.hidden))
	w.KV(k("block_count"), uint32(len(m.kinds)))
	w.KV(k("attention.key_length"), uint32(m.hd))
	w.KV(k("attention.value_length"), uint32(m.hd))
	w.KV(k("ssm.inner_size"), uint32(m.inner))
	w.KV(k("ssm.time_step_rank"), uint32(m.nh))
	w.KV(k("ssm.group_count"), uint32(m.ng))
	w.KV(k("ssm.state_size"), uint32(m.ds))
	w.KV(k("ssm.conv_kernel"), uint32(m.convK))
	w.KV(k("expert_count"), uint32(m.experts))
	w.KV(k("expert_used_count"), uint32(m.used))
	w.KV(k("expert_weights_scale"), float32(m.scale))
	w.KV(k("expert_weights_norm"), true)
	w.KV(k("attention.layer_norm_rms_epsilon"), float32(m.eps))
	names := []string{"token_embd.weight", "output_norm.weight", "output.weight"}
	for il := range m.kinds {
		for n := range m.w {
			if layerOf(n) == il {
				names = append(names, n)
			}
		}
	}
	for _, n := range names {
		v, shape := m.w[n], m.shapes[n]
		if err := w.Tensor(n, shape, gguf.F32, uint64(4*len(v)), func(o io.Writer) error {
			b := make([]byte, 4*len(v))
			for i, x := range v {
				binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(float32(x)))
			}
			_, err := o.Write(b)
			return err
		}); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Write(path); err != nil {
		t.Fatal(err)
	}
}

// ref is the model in fp64, a token at a time (HF's modeling_nemotron_h with the CUDA kernels'
// groups: head h reads group h/(nh/ng)): the logits after each of toks.
func (m *nhTiny) ref(toks []int32) [][]float64 {
	E, ch, hdS := m.hidden, m.inner+2*m.ng*m.ds, m.inner/m.nh
	mv := func(w []float64, rows, cols int, x []float64) []float64 {
		y := make([]float64, rows)
		for r := range rows {
			var s float64
			for c := range cols {
				s += w[r*cols+c] * x[c]
			}
			y[r] = s
		}
		return y
	}
	rms := func(x, w []float64) []float64 {
		var s float64
		for _, v := range x {
			s += v * v
		}
		f := 1 / math.Sqrt(s/float64(len(x))+m.eps)
		y := make([]float64, len(x))
		for i := range x {
			y[i] = x[i] * f * w[i]
		}
		return y
	}
	silu := func(x float64) float64 { return x / (1 + math.Exp(-x)) }
	relu2 := func(x []float64) []float64 {
		for i, v := range x {
			v = max(v, 0)
			x[i] = v * v
		}
		return x
	}
	type lstate struct {
		hist   [][]float64 // xBC rows
		s      []float64   // [nh][hd][ds]
		ks, vs [][]float64
	}
	st := make([]lstate, len(m.kinds))
	for il := range st {
		st[il].s = make([]float64, m.nh*hdS*m.ds)
	}
	var out [][]float64
	for _, tk := range toks {
		h := append([]float64(nil), m.w["token_embd.weight"][int(tk)*E:(int(tk)+1)*E]...)
		for il, kind := range m.kinds {
			p := "blk." + strconv.Itoa(il) + "."
			W := func(n string) []float64 { return m.w[p+n] }
			x := rms(h, W("attn_norm.weight"))
			var o []float64
			switch kind {
			case nhMamba:
				zx := mv(W("ssm_in.weight"), m.inner+ch+m.nh, E, x)
				z, xbc, dt := zx[:m.inner], zx[m.inner:m.inner+ch], zx[m.inner+ch:]
				ls := &st[il]
				ls.hist = append(ls.hist, xbc)
				conv := make([]float64, ch)
				cw, cb := W("ssm_conv1d.weight"), W("ssm_conv1d.bias")
				T := len(ls.hist) - 1
				for c := range ch {
					s := cb[c]
					for j := range m.convK {
						if t := T - (m.convK - 1) + j; t >= 0 {
							s += cw[c*m.convK+j] * ls.hist[t][c]
						}
					}
					conv[c] = silu(s)
				}
				xs, B, C := conv[:m.inner], conv[m.inner:m.inner+m.ng*m.ds], conv[m.inner+m.ng*m.ds:]
				y := make([]float64, m.inner)
				for hh := range m.nh {
					g := hh / (m.nh / m.ng)
					d := dt[hh] + W("ssm_dt.bias")[hh]
					d = math.Log1p(math.Exp(d))
					dA := math.Exp(d * W("ssm_a")[hh])
					for pp := range hdS {
						xi := xs[hh*hdS+pp]
						var acc float64
						for n := range m.ds {
							s := &ls.s[(hh*hdS+pp)*m.ds+n]
							*s = dA**s + d*xi*B[g*m.ds+n]
							acc += *s * C[g*m.ds+n]
						}
						y[hh*hdS+pp] = (acc + W("ssm_d")[hh]*xi) * silu(z[hh*hdS+pp])
					}
				}
				gs := m.inner / m.ng
				for g := range m.ng {
					copy(y[g*gs:], rms(y[g*gs:(g+1)*gs], W("ssm_norm.weight")[g*gs:(g+1)*gs]))
				}
				o = mv(W("ssm_out.weight"), E, m.inner, y)
			case nhAttention:
				q := mv(W("attn_q.weight"), m.heads*m.hd, E, x)
				ls := &st[il]
				ls.ks = append(ls.ks, mv(W("attn_k.weight"), m.kvHeads*m.hd, E, x))
				ls.vs = append(ls.vs, mv(W("attn_v.weight"), m.kvHeads*m.hd, E, x))
				att := make([]float64, m.heads*m.hd)
				for hh := range m.heads {
					kh := hh / (m.heads / m.kvHeads)
					sc := make([]float64, len(ls.ks))
					mx := math.Inf(-1)
					for t, kk := range ls.ks {
						var s float64
						for d := range m.hd {
							s += q[hh*m.hd+d] * kk[kh*m.hd+d]
						}
						sc[t] = s / math.Sqrt(float64(m.hd))
						mx = max(mx, sc[t])
					}
					var den float64
					for t := range sc {
						sc[t] = math.Exp(sc[t] - mx)
						den += sc[t]
					}
					for t, vv := range ls.vs {
						for d := range m.hd {
							att[hh*m.hd+d] += sc[t] / den * vv[kh*m.hd+d]
						}
					}
				}
				o = mv(W("attn_output.weight"), E, m.heads*m.hd, att)
			case nhMoE:
				lg := mv(W("ffn_gate_inp.weight"), m.experts, E, x)
				s := make([]float64, m.experts)
				for e := range s {
					s[e] = 1 / (1 + math.Exp(-lg[e]))
				}
				chosen := make([]bool, m.experts)
				var sel []int
				for range m.used {
					best := -1
					for e := range s {
						if !chosen[e] && (best < 0 || s[e]+W("exp_probs_b.bias")[e] > s[best]+W("exp_probs_b.bias")[best]) {
							best = e
						}
					}
					chosen[best] = true
					sel = append(sel, best)
				}
				var sum float64
				for _, e := range sel {
					sum += s[e]
				}
				o = relu2(mv(W("ffn_up_shexp.weight"), m.shff, E, x))
				o = mv(W("ffn_down_shexp.weight"), E, m.shff, o)
				for _, e := range sel {
					up := relu2(mv(W("ffn_up_exps.weight")[e*m.ff*E:], m.ff, E, x))
					dn := mv(W("ffn_down_exps.weight")[e*E*m.ff:], E, m.ff, up)
					for i := range o {
						o[i] += s[e] / sum * m.scale * dn[i]
					}
				}
			}
			for i := range h {
				h[i] += o[i]
			}
		}
		out = append(out, mv(m.w["output.weight"], m.vocab, E, rms(h, m.w["output_norm.weight"])))
	}
	return out
}

func nhRelErr(got []float32, want []float64) float64 {
	var num, den float64
	for i := range want {
		d := float64(got[i]) - want[i]
		num += d * d
		den += want[i] * want[i]
	}
	return math.Sqrt(num / den)
}

// TestNemotronHTiny runs a small synthetic nemotron_h_moe GGUF (f32) on the CPU device against
// the fp64 reference: whole, a token a step, and in calls of 3 tokens (the Mamba states and
// windows and the attention cache carried between calls).
func TestNemotronHTiny(t *testing.T) {
	if os.Getenv(ggml.EnvDir) == "" {
		t.Skip(ggml.EnvDir + " not set")
	}
	m := newNHTiny(1, os.Getenv("NEMOTRONH_TINY_WIDE") != "")
	path := filepath.Join(t.TempDir(), "tiny.gguf")
	m.write(t, path)
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	d, err := l.DeviceByName(cmpOr(os.Getenv("NEMOTRONH_TINY_DEVICE"), "CPU"))
	if err != nil {
		t.Fatal(err)
	}
	be, err := l.Open(d)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close(be)
	nm, err := OpenNemotronH(l, be, path, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer nm.Close()
	r := rand.New(rand.NewPCG(3, 3))
	toks := make([]int32, 21)
	for i := range toks {
		toks[i] = int32(r.IntN(m.vocab))
	}
	want := m.ref(toks)
	V := m.vocab
	tol := 1e-3 // the CPU: the attention's f16 cache (1.1e-4 seen)
	if l.BackendName(be) != "CPU" {
		tol = 5e-3 // HTP0: its f16 internals (3.0e-3 seen, 1.8e-3 wide)
	}
	check := func(what string, i int, got []float32) {
		t.Helper()
		if e := nhRelErr(got, want[i]); e > tol || math.IsNaN(e) {
			t.Errorf("%s: token %d: relative error %.2e", what, i, e)
		}
	}
	all, err := nm.Forward(toks, true)
	if err != nil {
		t.Fatal(err)
	}
	var worst float64
	for i := range toks {
		check("whole", i, all[i*V:(i+1)*V])
		worst = max(worst, nhRelErr(all[i*V:(i+1)*V], want[i]))
	}
	t.Logf("whole: worst relative error %.2e", worst)
	nm.Reset()
	for i, x := range toks {
		y, err := nm.Forward([]int32{x}, false)
		if err != nil {
			t.Fatal(err)
		}
		check("steps", i, y)
	}
	nm.Reset()
	for i := 0; i < len(toks); i += 3 {
		y, err := nm.Forward(toks[i:i+3], false)
		if err != nil {
			t.Fatal(err)
		}
		check("calls of 3", i+2, y)
	}
	// checks of drafts: each of 4 rows, the first k of them the sequence's (k 1 to 4 in turn, so
	// that most keep fewer rows than they ran and replay), the rest wrong tokens
	nm.Reset()
	rows := nm.CheckRows()
	for i, k := 0, 1; i < len(toks); i, k = i+k, k%rows+1 {
		k = min(k, len(toks)-i)
		in := append([]int32(nil), toks[i:i+k]...)
		for len(in) < rows {
			in = append(in, int32((int(toks[i])+len(in)*7+1)%V))
		}
		if err := nm.Check(context.Background(), in); err != nil {
			t.Fatal(err)
		}
		for j := range k {
			check(fmt.Sprintf("a check of %d keeping %d", rows, k), i+j, nm.CheckRow(j))
		}
		if err := nm.Commit(k); err != nil {
			t.Fatal(err)
		}
		if nm.Pos() != i+k {
			t.Fatalf("position %d after keeping %d at %d", nm.Pos(), k, i)
		}
	}
}
