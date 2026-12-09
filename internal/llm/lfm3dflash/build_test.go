package lfm3dflash

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// tinyJSON is a small drafter as its config.json says it (Lottolabs' for LFM3-1.7B, shrunk): 2
// layers of 32, GQA of 4 heads on 2, a block of 4, the taps of 2 target layers, a window of 6
// positions.
const tinyJSON = `{"hidden": 32, "target_hidden": 32, "heads": 4, "kv_heads": 2, "head_dim": 8, "ffn": 48,
	"layers": 2, "block": 4, "window": 6, "theta": 10000.0, "taps": [1, 3], "direct": true,
	"draft_vocab": 64, "step": 11000}`

func tiny(t *testing.T) (*Config, llm.Synthetic) {
	t.Helper()
	c, err := ParseConfig([]byte(tinyJSON))
	if err != nil {
		t.Fatal(err)
	}
	c.VocabSize = 64
	return c, llm.NewSynthetic(c)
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

// rms is RMSNorm; w nil for none.
func rms(v, w []float64, eps float64) []float64 {
	var s float64
	for _, x := range v {
		s += x * x
	}
	r := 1 / math.Sqrt(s/float64(len(v))+eps)
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = x * r
		if w != nil {
			out[i] *= w[i]
		}
	}
	return out
}

func silu(x float64) float64 { return x / (1 + math.Exp(-x)) }

// ref is drafter.py's Drafter.forward and logits written out in float64 for one anchor after
// every row of feats (its position len(feats)), its embedding x. Weights are rounded to fp16, as
// the program stores them, and so are the rotary tables.
type ref struct {
	t *testing.T
	c *Config
	w llm.Weights
}

func (r ref) forward(feats [][]float64, x []float64) (logits [][]float64) {
	c, t, w := r.c, r.t, r.w
	d, nh, nkv, hd, b := c.HiddenSize, c.NumHeads, c.NumKVHeads, c.HeadDim, c.Block()
	P, T := len(feats), c.TargetHidden
	inv := make([]float64, hd/2)
	for i := range inv {
		inv[i] = 1 / math.Pow(c.RopeTheta, float64(2*i)/float64(hd))
	}
	rope := func(v []float64, pos int) []float64 {
		out := make([]float64, hd)
		for j := range hd {
			a := float64(pos) * inv[j%(hd/2)]
			cos, sin := round16(math.Cos(a)), round16(math.Sin(a))
			rh := v[(j+hd/2)%hd]
			if j < hd/2 {
				rh = -rh
			}
			out[j] = v[j]*cos + rh*sin
		}
		return out
	}
	fc, hn := f16(t, w, "fc.weight"), f16(t, w, "hidden_norm.weight")
	ctx := make([][]float64, P)
	for p := range P {
		var normed []float64
		for k := range c.TargetLayers {
			normed = append(normed, rms(feats[p][k*T:(k+1)*T], nil, round16(TapEps))...)
		}
		ctx[p] = rms(matvec(fc, d, normed), hn, round16(NormEps))
	}
	gain, offs := f16(t, w, "ctx_gain"), f16(t, w, "mask")
	h := make([][]float64, b)
	for i := range b {
		h[i] = make([]float64, d)
		for j := range d {
			h[i][j] = x[j] + gain[j]*ctx[P-1][j] + offs[i*d+j]
		}
	}
	heads := func(v []float64, n int, norm []float64, pos int) [][]float64 {
		out := make([][]float64, n)
		for j := range n {
			hv := v[j*hd : (j+1)*hd]
			if norm != nil {
				hv = rope(rms(hv, norm, round16(NormEps)), pos)
			}
			out[j] = hv
		}
		return out
	}
	for l := range c.NumLayers {
		lp := c.layer(l)
		wq, wk, wv, wo := f16(t, w, lp+"q.weight"), f16(t, w, lp+"k.weight"), f16(t, w, lp+"v.weight"), f16(t, w, lp+"o.weight")
		qn, kn := f16(t, w, lp+"q_norm.weight"), f16(t, w, lp+"k_norm.weight")
		type kv struct{ k, v [][]float64 }
		var keys []kv
		for p := max(P-c.Window(), 0); p < P; p++ {
			keys = append(keys, kv{heads(matvec(wk, nkv*hd, ctx[p]), nkv, kn, p), heads(matvec(wv, nkv*hd, ctx[p]), nkv, nil, 0)})
		}
		in := make([][]float64, b)
		qs := make([][][]float64, b)
		for i := range b {
			in[i] = rms(h[i], f16(t, w, lp+"n1.weight"), round16(NormEps))
			qs[i] = heads(matvec(wq, nh*hd, in[i]), nh, qn, P+i)
			keys = append(keys, kv{heads(matvec(wk, nkv*hd, in[i]), nkv, kn, P+i), heads(matvec(wv, nkv*hd, in[i]), nkv, nil, 0)})
		}
		for i := range b {
			att := make([]float64, nh*hd)
			for hh := range nh {
				g := hh / (nh / nkv)
				scores := make([]float64, len(keys))
				mx := math.Inf(-1)
				for j, e := range keys {
					for dd := range hd {
						scores[j] += qs[i][hh][dd] * e.k[g][dd]
					}
					scores[j] /= math.Sqrt(float64(hd))
					mx = max(mx, scores[j])
				}
				var sum float64
				for j := range scores {
					scores[j] = math.Exp(scores[j] - mx)
					sum += scores[j]
				}
				for j, e := range keys {
					for dd := range hd {
						att[hh*hd+dd] += scores[j] / sum * e.v[g][dd]
					}
				}
			}
			o := matvec(wo, d, att)
			for j := range d {
				h[i][j] += o[j]
			}
		}
		gate, up, down := f16(t, w, lp+"gate.weight"), f16(t, w, lp+"up.weight"), f16(t, w, lp+"down.weight")
		for i := range b {
			f := rms(h[i], f16(t, w, lp+"n2.weight"), round16(NormEps))
			gv, uv := matvec(gate, c.IntermediateSize, f), matvec(up, c.IntermediateSize, f)
			for j := range gv {
				gv[j] = silu(gv[j]) * uv[j]
			}
			o := matvec(down, d, gv)
			for j := range d {
				h[i][j] += o[j]
			}
		}
	}
	head, fn := f16(t, w, c.Head), f16(t, w, "norm.weight")
	for i := 1; i < b; i++ {
		logits = append(logits, matvec(head, c.VocabSize, rms(h[i], fn, round16(NormEps))))
	}
	return logits
}

// buildProgram builds the drafter's call and loads it into the CPU interpreter.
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

// value is a deterministic test input in (-scale, scale), fp16 exact.
func value(i, j int, scale float64) float64 {
	return round16(scale * math.Sin(float64(i*131+j*17)*0.37+0.1))
}

func relErr(got []float32, want [][]float64, w int) float64 {
	var se, sr float64
	for i, row := range want {
		for j, r := range row {
			e := float64(got[i*w+j]) - r
			se += e * e
			sr += r * r
		}
	}
	return math.Sqrt(se / sr)
}

// drafter runs the program as the host does: calls of valid new context rows each (none: the
// last row again, not written), the ring written from kv_k_N_new and kv_v_N_new at position mod
// cache.
type drafter struct {
	t     *testing.T
	c     *Config
	p     *milcpu.Program
	ins   []mlpackage.Feature
	cache int
	ring  map[string][]float32
	pos   int
	last  []float64
}

func newDrafter(t *testing.T, c *Config, w llm.Weights, cache int, rows []int32) *drafter {
	p, ins, _ := buildProgram(t, c, w, llm.Options{Seq: c.Block(), Cache: cache, Format: "fp16", HeadRows: rows})
	dr := &drafter{t: t, c: c, p: p, ins: ins, cache: cache, ring: map[string][]float32{}}
	for _, f := range ins {
		if strings.HasPrefix(f.Name, "kv_") {
			dr.ring[f.Name] = make([]float32, f.Shape[1]*f.Shape[2]*f.Shape[3])
		}
	}
	return dr
}

// call adds feats to the context and drafts the block after them, x the anchor's embedding.
func (dr *drafter) call(feats [][]float64, x []float64) []float32 {
	c, b := dr.c, dr.c.Block()
	rows := feats
	if len(rows) == 0 {
		rows = [][]float64{dr.last}
	}
	// the rows after feats padded with them, as the host does (a norm of zeros is NaN in fp16)
	ctx := make([]float32, b*c.Features())
	for i := range b {
		for j, v := range rows[i%len(rows)] {
			ctx[i*c.Features()+j] = float32(v)
		}
	}
	xs := make([]float32, c.HiddenSize)
	for j := range xs {
		xs[j] = float32(x[j])
	}
	vals := c.StepInputs(dr.pos, len(feats), b, dr.cache)
	in := map[string]milcpu.Tensor{}
	for _, f := range dr.ins {
		var v []float32
		switch {
		case f.Name == "x":
			v = xs
		case f.Name == "ctx":
			v = ctx
		case dr.ring[f.Name] != nil:
			v = dr.ring[f.Name]
		default:
			v = vals[f.Name]
		}
		if v == nil {
			dr.t.Fatalf("no value for %s", f.Name)
		}
		in[f.Name] = milcpu.Tensor{Shape: f.Shape, Data: v}
	}
	out, err := dr.p.Run(in, milcpu.Options{})
	if err != nil {
		dr.t.Fatal(err)
	}
	hd := c.HeadDim
	for name, ring := range dr.ring {
		nw := out[name+"_new"].Data
		heads := len(ring) / (dr.cache * hd)
		for r := range feats {
			slot := (dr.pos + r) % dr.cache
			for h := range heads {
				copy(ring[(h*dr.cache+slot)*hd:(h*dr.cache+slot+1)*hd], nw[(h*b+r)*hd:(h*b+r+1)*hd])
			}
		}
	}
	dr.pos += len(feats)
	if len(feats) > 0 {
		dr.last = feats[len(feats)-1]
	}
	return out["y"].Data
}

// Calls of 0 to 4 new context rows, past the window and around the ring (of the window's length,
// and longer), give the reference's logits of each block, on a part of the vocabulary.
func TestAgainstFP64(t *testing.T) {
	c, w := tiny(t)
	rows := []int32{5, 0, 63, 17, 32, 9, 48, 2, 40, 11, 7, 60, 21, 3, 33, 50}
	for _, cache := range []int{6, 9} {
		t.Run(fmt.Sprint(cache), func(t *testing.T) {
			dr := newDrafter(t, c, w, cache, rows)
			var all [][]float64
			for step, n := range []int{3, 1, 4, 0, 2, 4, 1, 3} {
				var feats [][]float64
				for range n {
					row := make([]float64, c.Features())
					for j := range row {
						// the taps of different scales, as the residual stream's grow
						row[j] = value(len(all), j, 2+40*float64(j/c.TargetHidden))
					}
					feats = append(feats, row)
					all = append(all, row)
				}
				x := make([]float64, c.HiddenSize)
				for j := range x {
					x[j] = value(1000+step, j, 0.5)
				}
				y := dr.call(feats, x)
				full := ref{t, c, w}.forward(all, x)
				want := make([][]float64, len(full))
				for i, l := range full {
					for _, r := range rows {
						want[i] = append(want[i], l[r])
					}
				}
				if e := relErr(y, want, len(rows)); e > 1e-4 {
					t.Errorf("call %d (context %d): logits relative error %g", step, len(all), e)
				} else {
					t.Logf("call %d (context %d): logits %.2g", step, len(all), e)
				}
			}
		})
	}
}

func TestParseRejects(t *testing.T) {
	for _, change := range []struct{ old, new string }{
		{`"direct": true`, `"direct": false`},
		{`"taps": [1, 3]`, `"taps": [3, 1]`},
		{`"taps": [1, 3]`, `"taps": []`},
		{`"heads": 4`, `"heads": 3`},
		{`"block": 4`, `"block": 1`},
	} {
		raw := strings.Replace(tinyJSON, change.old, change.new, 1)
		if raw == tinyJSON {
			t.Fatalf("%q not in the config", change.old)
		}
		if _, err := ParseConfig([]byte(raw)); err == nil {
			t.Errorf("%s accepted", change.new)
		}
	}
}
