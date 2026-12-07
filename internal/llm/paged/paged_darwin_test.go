package paged_test

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/backend"
	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
	"github.com/shibukawa/bonsaiai/internal/llm/paged"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/types"
)

// On the Neural Engine, the attention over a chunk keeps the many lightly weighted keys when the
// values are small. The Neural Engine drops products under about 2^-16 inside a matrix product,
// and matmul(e, v) / l lost them (LFM3-1.7B's layer 18, |v| under 0.7: o off by up to 79 %);
// the weights e·(S/l) keep them (paged.Version). Scores spread as that layer's (largest about
// 4.5) with a few keys standing out, values of about 0.01, LFM3-1.7B's shape and chunk.
func TestSmallValuesOnNeuralEngine(t *testing.T) {
	ctx := context.Background()
	infos, err := coreai.Provider{}.Enumerate(ctx)
	if err != nil || len(infos) == 0 {
		t.Skip("no Core AI:", err)
	}
	if coreai.OnCPU() {
		t.Skip("on Core AI's CPU")
	}
	t.Setenv("BONSAIAI_CACHE", t.TempDir())
	dev, err := coreai.Provider{}.Open(ctx, types.DeviceInfo{}, backend.Options{CacheDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	sh := paged.Shape{Heads: 16, KVHeads: 4, HeadDim: 128}
	const rows, chunk = 8, 8192
	for _, form := range []string{paged.Heads, "grouped"} {
		t.Run(form, func(t *testing.T) {
			dir := filepath.Join(t.TempDir(), "attn.mlpackage")
			if _, _, err := paged.Write(dir, sh, form, rows, chunk, "test"); err != nil {
				t.Fatal(err)
			}
			g, err := dev.Compile(ctx, types.GraphSource{Path: dir})
			if err != nil {
				t.Fatal(err)
			}
			defer g.Close()
			req, err := g.NewRequest()
			if err != nil {
				t.Fatal(err)
			}
			rng := rand.New(rand.NewPCG(5, 6))
			d, nh, nkv := sh.HeadDim, sh.Heads, sh.KVHeads
			vals := map[string][]float32{}
			vals["q"] = make([]float32, nh*rows*d)
			for i := range vals["q"] {
				vals["q"][i] = float32(rng.NormFloat64() * 1.2)
			}
			vals["k"] = make([]float32, nkv*chunk*d)
			for i := range vals["k"] {
				vals["k"][i] = float32(rng.NormFloat64())
			}
			for g := range nkv { // a few keys standing out for the queries of their kv head
				for _, p := range []int{100, 4000, 7900} {
					for i := range d {
						vals["k"][(g*chunk+p)*d+i] = vals["q"][(g*(nh/nkv)*rows)*d+i] * 0.4
					}
				}
			}
			vals["v"] = make([]float32, nkv*chunk*d)
			for i := range vals["v"] {
				vals["v"][i] = float32(rng.NormFloat64() * 0.01)
			}
			vals["mask"] = make([]float32, rows*chunk)
			bufs := map[string]backend.Buffer{}
			for _, a := range g.Args() {
				buf, err := dev.AllocBuffer(a.Bytes, 0)
				if err != nil {
					t.Fatal(err)
				}
				defer buf.Close()
				req.Bind(a.Index, buf)
				bufs[a.Name] = buf
				if v, ok := vals[a.Name]; ok {
					for i := range v {
						h := mlpackage.Float16Bits(v[i])
						binary.LittleEndian.PutUint16(buf.Bytes()[2*i:], h)
						v[i] = mlpackage.Float16Value(h) // the values the device sees
					}
				}
			}
			f, err := req.Submit()
			if err == nil {
				err = f.Wait(ctx)
			}
			if err != nil {
				t.Fatal(err)
			}
			if !g.Placement().OnNPU() {
				t.Fatal("not all on the Neural Engine")
			}
			q, k, v := vals["q"], vals["k"], vals["v"]
			scale := 1 / math.Sqrt(float64(d))
			var worst float64
			for h := range nh {
				kh := h / (nh / nkv)
				for r := range rows {
					sc := make([]float64, chunk)
					top := math.Inf(-1)
					for p := range chunk {
						var dot float64
						for i := range d {
							dot += float64(q[(h*rows+r)*d+i]) * float64(k[(kh*chunk+p)*d+i])
						}
						sc[p] = dot * scale
						top = max(top, sc[p])
					}
					var sum float64
					want := make([]float64, d)
					for p := range chunk {
						e := math.Exp(sc[p] - top)
						sum += e
						for i := range d {
							want[i] += e * float64(v[(kh*chunk+p)*d+i])
						}
					}
					var num, den float64
					for i := range d {
						got := float64(mlpackage.Float16Value(binary.LittleEndian.Uint16(bufs["o"].Bytes()[2*((h*rows+r)*d+i):])))
						num += (got - want[i]/sum) * (got - want[i]/sum)
						den += (want[i] / sum) * (want[i] / sum)
					}
					worst = max(worst, math.Sqrt(num/den))
				}
			}
			t.Logf("o off by up to %.4f", worst)
			if worst > 0.01 {
				t.Errorf("o off by up to %.3f of its size, want under 0.01", worst)
			}
		})
	}
}

// The mass program stays on the Neural Engine whatever the rows its sum over a kv head's rows
// takes, and weighs the summaries as the softmax does there. With 8 rows (gpt-oss-20b's q1: 64
// query heads on 8 kv heads, one token) a matrix product with ones put the whole program on the
// GPU; fewer than 16 are summed with reduce_sum.
func TestMassOnNeuralEngine(t *testing.T) {
	ctx := context.Background()
	infos, err := coreai.Provider{}.Enumerate(ctx)
	if err != nil || len(infos) == 0 {
		t.Skip("no Core AI:", err)
	}
	if coreai.OnCPU() {
		t.Skip("on Core AI's CPU")
	}
	t.Setenv("BONSAIAI_CACHE", t.TempDir())
	dev, err := coreai.Provider{}.Open(ctx, types.DeviceInfo{}, backend.Options{CacheDir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	const chunk = 8192
	for _, c := range []struct {
		sh     paged.Shape
		tokens int
	}{
		{paged.Shape{Heads: 64, KVHeads: 8, HeadDim: 64}, 1},  // gpt-oss-20b's q1: 8 rows
		{paged.Shape{Heads: 16, KVHeads: 8, HeadDim: 128}, 1}, // 2 rows
		{paged.Shape{Heads: 64, KVHeads: 8, HeadDim: 64}, 2},  // 16 rows, the matrix product
	} {
		t.Run(fmt.Sprintf("%dx%d", c.sh.Heads/c.sh.KVHeads, c.tokens), func(t *testing.T) {
			nh, nkv, d, s := c.sh.Heads, c.sh.KVHeads, c.sh.HeadDim, c.tokens
			dir := filepath.Join(t.TempDir(), "mass.mlpackage")
			if _, _, err := paged.WriteMass(dir, c.sh, "grouped", s, chunk, "test"); err != nil {
				t.Fatal(err)
			}
			g, err := dev.Compile(ctx, types.GraphSource{Path: dir})
			if err != nil {
				t.Fatal(err)
			}
			defer g.Close()
			if !g.Placement().OnNPU() {
				t.Fatalf("not all on the Neural Engine: %+v", g.Placement().Ops)
			}
			req, err := g.NewRequest()
			if err != nil {
				t.Fatal(err)
			}
			rng := rand.New(rand.NewPCG(7, 8))
			scale := 1 / math.Sqrt(float64(d))
			vals := map[string][]float32{"q": make([]float32, nh*s*d), "k": make([]float32, nkv*chunk*d), "mask": make([]float32, s*chunk), "r": make([]float32, nh*s)}
			for _, n := range []string{"q", "k"} {
				for i := range vals[n] {
					vals[n][i] = float32(rng.NormFloat64())
				}
			}
			for i := range vals["mask"] {
				vals["mask"][i] = float32(math.Log(8))
			}
			round := func(v float32) float32 { return mlpackage.Float16Value(mlpackage.Float16Bits(v)) }
			for _, n := range []string{"q", "k", "mask"} {
				for i := range vals[n] {
					vals[n][i] = round(vals[n][i])
				}
			}
			// r: minus each row's log of its sum of exps over the chunk, so that each row's softmax sums to 1
			sc := make([]float64, nh*s*chunk)
			for h := range nh {
				kh := h / (nh / nkv)
				for r := range s {
					var sum float64
					for p := range chunk {
						var dot float64
						for i := range d {
							dot += float64(vals["q"][(h*s+r)*d+i]) * float64(vals["k"][(kh*chunk+p)*d+i])
						}
						x := dot*scale + float64(vals["mask"][r*chunk+p])
						sc[(h*s+r)*chunk+p] = x
						sum += math.Exp(x)
					}
					vals["r"][h*s+r] = round(float32(-math.Log(sum)))
				}
			}
			bufs := map[string]backend.Buffer{}
			for _, a := range g.Args() {
				buf, err := dev.AllocBuffer(a.Bytes, 0)
				if err != nil {
					t.Fatal(err)
				}
				defer buf.Close()
				req.Bind(a.Index, buf)
				bufs[a.Name] = buf
				for i, v := range vals[a.Name] {
					binary.LittleEndian.PutUint16(buf.Bytes()[2*i:], mlpackage.Float16Bits(v))
				}
			}
			f, err := req.Submit()
			if err == nil {
				err = f.Wait(ctx)
			}
			if err != nil {
				t.Fatal(err)
			}
			var num, den float64
			for kh := range nkv {
				for p := range chunk {
					var want float64
					for h := kh * (nh / nkv); h < (kh+1)*(nh/nkv); h++ {
						for r := range s {
							want += math.Exp(sc[(h*s+r)*chunk+p] + float64(vals["r"][h*s+r]))
						}
					}
					got := float64(mlpackage.Float16Value(binary.LittleEndian.Uint16(bufs["w"].Bytes()[2*(kh*chunk+p):])))
					num += (got - want) * (got - want)
					den += want * want
				}
			}
			rel := math.Sqrt(num / den)
			t.Logf("w off by %.4f", rel)
			if rel > 0.02 {
				t.Errorf("w off by %.4f", rel)
			}
		})
	}
}
