package qwen4

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/backend"
	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/types"
)

// TestBenchPiecesOnNeuralEngine times pieces of a decode step's part of Qwen4-35B-A3B (its
// config, synthetic weights in lut8) on the Neural Engine, one token a call
// (BONSAIAI_TEST_QWEN4_BENCH=1): which of them makes a part take 10 ms where Qwen3.6's takes 1.3.
func TestBenchPiecesOnNeuralEngine(t *testing.T) {
	if os.Getenv("BONSAIAI_TEST_QWEN4_BENCH") == "" {
		t.Skip("BONSAIAI_TEST_QWEN4_BENCH is not set")
	}
	ctx := context.Background()
	infos, err := (coreai.Provider{}).Enumerate(ctx)
	if err != nil || len(infos) == 0 {
		t.Skip("no Core AI")
	}
	dev, err := (coreai.Provider{}).Open(ctx, infos[0], backend.Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	raw, err := os.ReadFile("testdata/qwen4-35b-a3b-config.json")
	if err != nil {
		t.Fatal(err)
	}
	c, err := ParseConfig(raw)
	if err != nil {
		t.Fatal(err)
	}
	w := llm.NewSynthetic(c)
	gdn := slices.IndexFunc(make([]int, c.NumLayers), func(int) bool { return false })
	for l := 1; l < c.NumLayers; l++ {
		if c.IsLinear(l) && l != c.NGramLayer() {
			gdn = l
			break
		}
	}
	opts := llm.Options{Seq: 1, Cache: 2048, Format: "lut8", Start: gdn - 1, Layers: 1}
	if _, _, err := blocks.NormalizeRoutedOptions(Arch.Name, &opts, c.NumLayers, Arch.Format, nil, func(int) bool { return true }, func(int) bool { return false }); err != nil {
		t.Fatal(err)
	}
	n := c.HCCount * c.HiddenSize
	pieces := []struct {
		name string
		f    func(m *builder) (x, y *mlpackage.Var)
	}{
		{"groupNorm 8192", func(m *builder) (x, y *mlpackage.Var) {
			x = m.B.Input("x", mlpackage.Float16, 1, 1, n)
			return x, m.IdentityY(m.groupNorm(x, m.cfg.layer(gdn)+"attn_hyper_connection.hc_norm.weight"))
		}},
		{"hyper (one)", func(m *builder) (x, y *mlpackage.Var) {
			x = m.B.Input("x", mlpackage.Float16, 1, 1, n)
			mixed, _, inj := m.hyper(x, m.cfg.layer(gdn)+"attn_hyper_connection.", true)
			m.Output(inj, "inj")
			return x, m.IdentityY(mixed)
		}},
		{"inject", func(m *builder) (x, y *mlpackage.Var) {
			x = m.B.Input("x", mlpackage.Float16, 1, 1, c.HiddenSize)
			res := m.Input("res", 1, 1, n)
			inj := m.Input("inj", 1, 1, c.HCCount)
			return x, m.IdentityY(m.inject(res, inj, x))
		}},
		{"gatedDeltaNet", func(m *builder) (x, y *mlpackage.Var) {
			x = m.B.Input("x", mlpackage.Float16, 1, 1, c.HiddenSize)
			return x, m.IdentityY(m.gatedDeltaNet(gdn, x))
		}},
		{"moeHead", func(m *builder) (x, y *mlpackage.Var) {
			x = m.B.Input("x", mlpackage.Float16, 1, 1, c.HiddenSize)
			return x, m.IdentityY(m.moeHead(gdn, x))
		}},
		{"upToRouter (GDN layer)", func(m *builder) (x, y *mlpackage.Var) {
			x = m.B.Input("x", mlpackage.Float16, 1, 1, n)
			return x, m.upToRouter(gdn, x)
		}},
	}
	for _, p := range pieces {
		dir := filepath.Join(t.TempDir(), "m.mlpackage")
		pkg, err := mlpackage.Create(dir)
		if err != nil {
			t.Fatal(err)
		}
		b := mlpackage.NewBuilder("CoreML8", pkg.Blobs)
		m := &builder{Graph: &blocks.Graph{Name: Arch.Name, B: b, W: w, Opts: opts}, cfg: c, opts: opts, seq: 1, d: c.HiddenSize, hc: c.HCCount}
		var ins, outs []mlpackage.Feature
		err = blocks.Run(func() {
			x, y := p.f(m)
			ins, outs = m.Features(x, y)
		})
		if err != nil {
			t.Fatalf("%s: %v", p.name, err)
		}
		var names []*mlpackage.Var
		for _, o := range outs {
			names = append(names, &mlpackage.Var{Name: o.Name})
		}
		if err := pkg.Finish(b.Finish(names...), 9, ins, outs); err != nil {
			t.Fatal(err)
		}
		g, err := dev.Compile(ctx, types.GraphSource{Path: dir})
		if err != nil {
			t.Fatalf("%s: %v", p.name, err)
		}
		req, err := g.NewRequest()
		if err != nil {
			t.Fatal(err)
		}
		for _, a := range g.Args() {
			size := 2
			for _, d := range a.Dims {
				size *= d
			}
			buf, err := dev.AllocBuffer(size, types.BufferDefault)
			if err != nil {
				t.Fatal(err)
			}
			if err := req.Bind(a.Index, buf); err != nil {
				t.Fatal(err)
			}
		}
		run := func() time.Duration {
			t0 := time.Now()
			f, err := req.Submit()
			if err != nil {
				t.Fatal(err)
			}
			if err := f.Wait(ctx); err != nil {
				t.Fatal(err)
			}
			return time.Since(t0)
		}
		for range 5 {
			run()
		}
		var ds []time.Duration
		for range 40 {
			ds = append(ds, run())
		}
		slices.Sort(ds)
		on := "on the NPU"
		if pl := g.Placement(); pl.Verified && !pl.OnNPU() {
			on = "NOT all on the NPU"
		}
		fmt.Printf("%-26s median %7.3f ms  p90 %7.3f ms  (%s)\n", p.name, ms(ds[len(ds)/2]), ms(ds[len(ds)*9/10]), on)
		req.Close()
		g.Close()
	}
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

// TestBenchExportPartOnNeuralEngine times programs of an export as they are (BONSAIAI_TEST_QWEN4_PARTS:
// paths, PART.aimodel#FUNCTION, comma separated), each alone and then all loaded together.
func TestBenchExportPartOnNeuralEngine(t *testing.T) {
	paths := os.Getenv("BONSAIAI_TEST_QWEN4_PARTS")
	if paths == "" {
		t.Skip("BONSAIAI_TEST_QWEN4_PARTS is not set")
	}
	ctx := context.Background()
	infos, err := (coreai.Provider{}).Enumerate(ctx)
	if err != nil || len(infos) == 0 {
		t.Skip("no Core AI")
	}
	dev, err := (coreai.Provider{}).Open(ctx, infos[0], backend.Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	type loaded struct {
		name string
		req  backend.Request
	}
	var all []loaded
	time1 := func(req backend.Request, n int) (med, p90 float64) {
		var ds []time.Duration
		for i := range n + 5 {
			t0 := time.Now()
			f, err := req.Submit()
			if err != nil {
				t.Fatal(err)
			}
			if err := f.Wait(ctx); err != nil {
				t.Fatal(err)
			}
			if i >= 5 {
				ds = append(ds, time.Since(t0))
			}
		}
		slices.Sort(ds)
		return ms(ds[len(ds)/2]), ms(ds[len(ds)*9/10])
	}
	for _, p := range strings.Split(paths, ",") {
		g, err := dev.Compile(ctx, types.GraphSource{Path: p})
		if err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		req, err := g.NewRequest()
		if err != nil {
			t.Fatal(err)
		}
		for _, a := range g.Args() {
			size := 2
			for _, d := range a.Dims {
				size *= d
			}
			buf, err := dev.AllocBuffer(size, types.BufferDefault)
			if err != nil {
				t.Fatal(err)
			}
			if err := req.Bind(a.Index, buf); err != nil {
				t.Fatal(err)
			}
		}
		med, p90 := time1(req, 30)
		fmt.Printf("alone  %-60s median %7.3f ms  p90 %7.3f ms\n", filepath.Base(filepath.Dir(p))+"/"+filepath.Base(p), med, p90)
		all = append(all, loaded{filepath.Base(p), req})
	}
	// all loaded: one call of each of the first n in turn, as a step runs them
	for _, n := range []int{2, 4, 8, 12, 16, 20, 24, 28, 32, 36, len(all)} {
		if n > len(all) {
			continue
		}
		var ds []time.Duration
		for range 6 {
			for _, l := range all[:n] {
				t0 := time.Now()
				f, err := l.req.Submit()
				if err != nil {
					t.Fatal(err)
				}
				if err := f.Wait(ctx); err != nil {
					t.Fatal(err)
				}
				ds = append(ds, time.Since(t0))
			}
		}
		slices.Sort(ds)
		fmt.Printf("in turn, the first %2d: median %7.3f ms  p90 %7.3f ms\n", n, ms(ds[len(ds)/2]), ms(ds[len(ds)*9/10]))
	}
	var ds []time.Duration
	for range 10 {
		for _, l := range all {
			t0 := time.Now()
			f, err := l.req.Submit()
			if err != nil {
				t.Fatal(err)
			}
			if err := f.Wait(ctx); err != nil {
				t.Fatal(err)
			}
			ds = append(ds, time.Since(t0))
		}
	}
	slices.Sort(ds)
	fmt.Printf("in turn, %d programs loaded: median %7.3f ms  p90 %7.3f ms\n", len(all), ms(ds[len(ds)/2]), ms(ds[len(ds)*9/10]))
}

// TestBenchManyProgramsOnNeuralEngine: N small programs (a matmul of a 2048 x 2048 fp16 weight on
// one input row) each with K inputs and outputs of SIZE fp16 values, called in turn
// (BONSAIAI_TEST_QWEN4_MANY=1): does the time a call jump at a count of programs, of buffers, or of
// their bytes?
func TestBenchManyProgramsOnNeuralEngine(t *testing.T) {
	if os.Getenv("BONSAIAI_TEST_QWEN4_MANY") == "" {
		t.Skip("BONSAIAI_TEST_QWEN4_MANY is not set")
	}
	ctx := context.Background()
	infos, err := (coreai.Provider{}).Enumerate(ctx)
	if err != nil || len(infos) == 0 {
		t.Skip("no Core AI")
	}
	dev, err := (coreai.Provider{}).Open(ctx, infos[0], backend.Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	for _, cfg := range []struct{ k, size, n int }{
		{1, 2048, 48}, {6, 2048, 48}, {12, 2048, 48}, {6, 524288, 48}, {2, 1048576, 48},
	} {
		var reqs []backend.Request
		for p := range cfg.n {
			dir := filepath.Join(t.TempDir(), fmt.Sprintf("p%d.mlpackage", p))
			pkg, err := mlpackage.Create(dir)
			if err != nil {
				t.Fatal(err)
			}
			b := mlpackage.NewBuilder("CoreML8", pkg.Blobs)
			x := b.Input("x", mlpackage.Float16, 1, 1, 2048)
			vals := make([]float32, 2048*2048)
			for i := range vals {
				vals[i] = float32((i*7+p)%13-6) / 64
			}
			wv, err := b.F16s(fmt.Sprintf("w%d", p), []int{2048, 2048}, vals)
			if err != nil {
				t.Fatal(err)
			}
			y := b.Op("linear", map[string]any{"x": x, "weight": wv}, mlpackage.Float16, 1, 1, 2048)
			ins := []mlpackage.Feature{{Name: "x", DType: mlpackage.Float16, Shape: []int{1, 1, 2048}}}
			outs := []mlpackage.Feature{{Name: "y", DType: mlpackage.Float16, Shape: []int{1, 1, 2048}}}
			outVars := []*mlpackage.Var{b.NamedOp("identity", "y", map[string]any{"x": y}, mlpackage.Float16, 1, 1, 2048)}
			for k := range cfg.k {
				name := fmt.Sprintf("s%d", k)
				in := b.Input(name, mlpackage.Float16, 1, 1, cfg.size)
				ins = append(ins, mlpackage.Feature{Name: name, DType: mlpackage.Float16, Shape: []int{1, 1, cfg.size}})
				o := b.Op("mul", map[string]any{"x": in, "y": b.ScalarF16(0.5)}, mlpackage.Float16, 1, 1, cfg.size)
				outVars = append(outVars, b.NamedOp("identity", name+"_new", map[string]any{"x": o}, mlpackage.Float16, 1, 1, cfg.size))
				outs = append(outs, mlpackage.Feature{Name: name + "_new", DType: mlpackage.Float16, Shape: []int{1, 1, cfg.size}})
			}
			if err := pkg.Finish(b.Finish(outVars...), 9, ins, outs); err != nil {
				t.Fatal(err)
			}
			g, err := dev.Compile(ctx, types.GraphSource{Path: dir})
			if err != nil {
				t.Fatal(err)
			}
			req, err := g.NewRequest()
			if err != nil {
				t.Fatal(err)
			}
			for _, a := range g.Args() {
				size := 2
				for _, d := range a.Dims {
					size *= d
				}
				buf, err := dev.AllocBuffer(size, types.BufferDefault)
				if err != nil {
					t.Fatal(err)
				}
				if err := req.Bind(a.Index, buf); err != nil {
					t.Fatal(err)
				}
			}
			reqs = append(reqs, req)
		}
		for _, n := range []int{8, 16, 24, 32, 40, 48} {
			var ds []time.Duration
			for range 6 {
				for _, r := range reqs[:n] {
					t0 := time.Now()
					f, err := r.Submit()
					if err != nil {
						t.Fatal(err)
					}
					if err := f.Wait(ctx); err != nil {
						t.Fatal(err)
					}
					ds = append(ds, time.Since(t0))
				}
			}
			slices.Sort(ds)
			fmt.Printf("K %2d of %8d values, %2d programs in turn (%4d buffers, %6.1f MB of them): median %6.3f ms  p90 %6.3f ms\n",
				cfg.k, cfg.size, n, n*(2+2*cfg.k), float64(n*(2*2048+2*cfg.k*cfg.size)*2)/1e6, ms(ds[len(ds)/2]), ms(ds[len(ds)*9/10]))
		}
	}
}

// TestBenchOpCountOnNeuralEngine: N programs of a chain of K elementwise operations on (1, 1, 8192)
// with a small weight, called in turn (BONSAIAI_TEST_QWEN4_OPS=1): does the number of operations a
// program has (its tasks on the Neural Engine) set how many stay fast in turn?
func TestBenchOpCountOnNeuralEngine(t *testing.T) {
	if os.Getenv("BONSAIAI_TEST_QWEN4_OPS") == "" {
		t.Skip("BONSAIAI_TEST_QWEN4_OPS is not set")
	}
	ctx := context.Background()
	infos, err := (coreai.Provider{}).Enumerate(ctx)
	if err != nil || len(infos) == 0 {
		t.Skip("no Core AI")
	}
	dev, err := (coreai.Provider{}).Open(ctx, infos[0], backend.Options{})
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	for _, k := range []int{50, 200, 500} {
		var reqs []backend.Request
		for p := range 64 {
			dir := filepath.Join(t.TempDir(), fmt.Sprintf("p%d.mlpackage", p))
			pkg, err := mlpackage.Create(dir)
			if err != nil {
				t.Fatal(err)
			}
			b := mlpackage.NewBuilder("CoreML8", pkg.Blobs)
			x := b.Input("x", mlpackage.Float16, 1, 1, 8192)
			h := x
			for i := range k {
				vals := make([]float32, 8192)
				for j := range vals {
					vals[j] = 1 + float32((i+j+p)%5)/1024
				}
				c, err := b.F16s(fmt.Sprintf("c%d_%d", p, i), []int{1, 1, 8192}, vals)
				if err != nil {
					t.Fatal(err)
				}
				typ := "mul"
				if i%2 == 1 {
					typ = "add"
				}
				h = b.Op(typ, map[string]any{"x": h, "y": c}, mlpackage.Float16, 1, 1, 8192)
				if i%3 == 2 {
					h = b.Op("reshape", map[string]any{"x": b.Op("reshape", map[string]any{"x": h, "shape": b.Ints(1, 1, 4, 2048)}, mlpackage.Float16, 1, 1, 4, 2048), "shape": b.Ints(1, 1, 8192)}, mlpackage.Float16, 1, 1, 8192)
				}
			}
			y := b.NamedOp("identity", "y", map[string]any{"x": h}, mlpackage.Float16, 1, 1, 8192)
			if err := pkg.Finish(b.Finish(y), 9, []mlpackage.Feature{{Name: "x", DType: mlpackage.Float16, Shape: []int{1, 1, 8192}}},
				[]mlpackage.Feature{{Name: "y", DType: mlpackage.Float16, Shape: []int{1, 1, 8192}}}); err != nil {
				t.Fatal(err)
			}
			g, err := dev.Compile(ctx, types.GraphSource{Path: dir})
			if err != nil {
				t.Fatal(err)
			}
			req, err := g.NewRequest()
			if err != nil {
				t.Fatal(err)
			}
			for _, a := range g.Args() {
				buf, err := dev.AllocBuffer(2*8192, types.BufferDefault)
				if err != nil {
					t.Fatal(err)
				}
				if err := req.Bind(a.Index, buf); err != nil {
					t.Fatal(err)
				}
			}
			reqs = append(reqs, req)
		}
		for _, n := range []int{8, 16, 24, 32, 40, 48, 56, 64} {
			var ds []time.Duration
			for range 6 {
				for _, r := range reqs[:n] {
					t0 := time.Now()
					f, err := r.Submit()
					if err != nil {
						t.Fatal(err)
					}
					if err := f.Wait(ctx); err != nil {
						t.Fatal(err)
					}
					ds = append(ds, time.Since(t0))
				}
			}
			slices.Sort(ds)
			fmt.Printf("ops %3d, %2d programs in turn: median %6.3f ms  p90 %6.3f ms\n", k, n, ms(ds[len(ds)/2]), ms(ds[len(ds)*9/10]))
		}
	}
}
