//go:build arm64

package qnnlower_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/imagegen/milpart"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
)

// TestStreamsInject: Qwen4-MoE's gated residual adds a block's output o (1, rows, d) to each of
// its 4 streams with a weight of the stream's (w (1, rows, 4)): o copied 4 times, (1, rows, 4, d),
// times w as (1, rows, 4, 1). On HNRD 2.41 that product's compile crashed (an access violation in
// QnnGraph_finalize) at 128 rows, at 1 row not. BONSAIAI_TEST_QNN_INJECT picks the form (a crash
// ends the process): copies (as the program builds it), rows (the streams as rows: (1, rows·4, d)
// times (1, rows·4, 1)), tile (w tiled to the copies' shape, no broadcast), broadcast (o as (1,
// rows, 1, d) times w as (1, rows, 4, 1)). BONSAIAI_TEST_QNN_INJECT_ROWS: 128.
func TestStreamsInject(t *testing.T) {
	form := os.Getenv("BONSAIAI_TEST_QNN_INJECT")
	if form == "" {
		t.Skip("BONSAIAI_TEST_QNN_INJECT not set")
	}
	b := backend(t)
	rows := 128
	if v := os.Getenv("BONSAIAI_TEST_QNN_INJECT_ROWS"); v != "" {
		var n int
		if _, err := fmt.Sscan(v, &n); err == nil {
			rows = n
		}
	}
	const hc, d = 4, 2048
	// BONSAIAI_TEST_QNN_INJECT_LINEAR: o is a linear's output, from 4096 (the attention's o_proj)
	linear := os.Getenv("BONSAIAI_TEST_QNN_INJECT_LINEAR") != ""
	rng := rand.New(rand.NewPCG(5, 6))
	wl := make([]float32, d*4096)
	for i := range wl {
		wl[i] = float32(rng.NormFloat64() / 64)
	}
	part := &milpart.Part{Name: "inject", Model: "test", Body: func(g *milpart.Graph) {
		var o *mlpackage.Var
		if linear {
			o = g.LinearConst(g.Input("o", 1, rows, 4096), "wo", wl, d, nil)
		} else {
			o = g.Input("o", 1, rows, d)
		}
		w := g.Input("w", 1, rows, hc)
		var y *mlpackage.Var
		switch form {
		case "copies":
			c := g.Op("concat", map[string]any{"values": []*mlpackage.Var{o, o, o, o}, "axis": g.B.ScalarI32(2), "interleave": g.B.ScalarBool(false)}, 1, rows, hc*d)
			c = g.Op("reshape", map[string]any{"x": c, "shape": g.B.Ints(1, int32(rows), hc, d)}, 1, rows, hc, d)
			w4 := g.Op("reshape", map[string]any{"x": w, "shape": g.B.Ints(1, int32(rows), hc, 1)}, 1, rows, hc, 1)
			y = g.Op("mul", map[string]any{"x": c, "y": w4}, 1, rows, hc, d)
		case "rows":
			c := g.Op("concat", map[string]any{"values": []*mlpackage.Var{o, o, o, o}, "axis": g.B.ScalarI32(2), "interleave": g.B.ScalarBool(false)}, 1, rows, hc*d)
			c = g.Op("reshape", map[string]any{"x": c, "shape": g.B.Ints(1, int32(rows*hc), d)}, 1, rows*hc, d)
			w4 := g.Op("reshape", map[string]any{"x": w, "shape": g.B.Ints(1, int32(rows*hc), 1)}, 1, rows*hc, 1)
			y = g.Op("mul", map[string]any{"x": c, "y": w4}, 1, rows*hc, d)
		case "tile":
			c := g.Op("concat", map[string]any{"values": []*mlpackage.Var{o, o, o, o}, "axis": g.B.ScalarI32(2), "interleave": g.B.ScalarBool(false)}, 1, rows, hc*d)
			c = g.Op("reshape", map[string]any{"x": c, "shape": g.B.Ints(1, int32(rows), hc, d)}, 1, rows, hc, d)
			w4 := g.Op("reshape", map[string]any{"x": w, "shape": g.B.Ints(1, int32(rows), hc, 1)}, 1, rows, hc, 1)
			w4 = g.Op("tile", map[string]any{"x": w4, "reps": g.B.Ints(1, 1, 1, d)}, 1, rows, hc, d)
			y = g.Op("mul", map[string]any{"x": c, "y": w4}, 1, rows, hc, d)
		case "broadcast":
			o4 := g.Op("reshape", map[string]any{"x": o, "shape": g.B.Ints(1, int32(rows), 1, d)}, 1, rows, 1, d)
			w4 := g.Op("reshape", map[string]any{"x": w, "shape": g.B.Ints(1, int32(rows), hc, 1)}, 1, rows, hc, 1)
			y = g.Op("mul", map[string]any{"x": o4, "y": w4}, 1, rows, hc, d)
		default:
			t.Fatalf("BONSAIAI_TEST_QNN_INJECT=%q", form)
		}
		g.Output(g.Op("reshape", map[string]any{"x": y, "shape": g.B.Ints(1, int32(rows), hc*d)}, 1, rows, hc*d))
	}}
	path := filepath.Join(t.TempDir(), "inject.mlpackage")
	if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
		t.Fatal(err)
	}
	od := d
	if linear {
		od = 4096
	}
	in := map[string][]float32{"o": make([]float32, rows*od), "w": make([]float32, rows*hc)}
	for _, v := range in {
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
	}
	want := runCPU(t, path, in)
	m, err := qnnlower.OpenPackage(b, path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	got := runHTP(t, m, in)
	worst := 0.0
	for i := range got {
		worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
	}
	t.Logf("%s, %d rows: off the CPU's by up to %g", form, rows, worst)
	if worst > 1e-2 {
		t.Errorf("off the CPU's by up to %g", worst)
	}
}
