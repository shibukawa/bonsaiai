package gemma4

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/backend"
	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/types"
)

// TestBenchAssistant times a step of the MTP assistant of BONSAIAI_TEST_ASSIST_BENCH (its
// config.json) on the Neural Engine, its weights synthetic in lut8, over target caches of 2048,
// 8192 and 16384 positions (the full layer's; the sliding layers' the window's).
func TestBenchAssistant(t *testing.T) {
	path := os.Getenv("BONSAIAI_TEST_ASSIST_BENCH")
	if path == "" {
		t.Skip("BONSAIAI_TEST_ASSIST_BENCH is not set")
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
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	a, err := ParseAssistant(raw)
	if err != nil {
		t.Fatal(err)
	}
	w := llm.NewSynthetic(a)
	for _, cache := range []int{2048, 8192, 16384} {
		dir := filepath.Join(t.TempDir(), "m.mlpackage")
		pkg, err := mlpackage.Create(dir)
		if err != nil {
			t.Fatal(err)
		}
		b := mlpackage.NewBuilder("CoreML8", pkg.Blobs)
		ins, outs, err := a.BuildCached(b, w, llm.Options{Seq: 1, Cache: cache, Format: "lut8", Group: 16, Quant: "kmeans-minmax"})
		if err != nil {
			t.Fatal(err)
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
			t.Fatal(err)
		}
		req, err := g.NewRequest()
		if err != nil {
			t.Fatal(err)
		}
		for _, arg := range g.Args() {
			size := 2
			for _, d := range arg.Dims {
				size *= d
			}
			buf, err := dev.AllocBuffer(size, types.BufferDefault)
			if err != nil {
				t.Fatal(err)
			}
			if err := req.Bind(arg.Index, buf); err != nil {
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
		for range 60 {
			ds = append(ds, run())
		}
		slices.Sort(ds)
		on := "on the NPU"
		if pl := g.Placement(); pl.Verified && !pl.OnNPU() {
			on = "NOT all on the NPU"
		}
		fmt.Printf("assistant step, cache %5d: median %6.3f ms  p90 %6.3f ms  (%s)\n", cache, float64(ds[len(ds)/2].Microseconds())/1000, float64(ds[len(ds)*9/10].Microseconds())/1000, on)
		req.Close()
		g.Close()
	}
}
