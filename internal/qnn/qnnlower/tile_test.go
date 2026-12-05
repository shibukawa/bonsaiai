//go:build arm64

package qnnlower_test

import (
	"math"
	"math/rand/v2"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/imagegen/milpart"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
)

// TestTileFiveAxes: values repeated for the query heads as PlamoBiModel repeats them (a linear's
// output (1, s, 1, d) turned to (1, 1, s, d), reshaped to five axes, a Tile of the third and back
// to four), which as a Tile of five axes crashed the HTP at run time (QnnGraph_execute 1003, then
// 1007 for every call: PLaMo-Embedding-1B's search), run on four axes and give the CPU
// interpreter's values.
func TestTileFiveAxes(t *testing.T) {
	b := backend(t)
	const h, s, d, k = 16, 128, 128, 2048
	rng := rand.New(rand.NewPCG(2, 2))
	w := make([]float32, d*k)
	for i := range w {
		w[i] = float32(rng.NormFloat64() / 45)
	}
	part := &milpart.Part{Name: "tile5", Model: "test", Body: func(g *milpart.Graph) {
		v := g.LinearConst(g.Input("x", 1, s, k), "wv", w, d, nil)
		v = g.Op("reshape", map[string]any{"x": v, "shape": g.B.Ints(1, s, 1, d)}, 1, s, 1, d)
		v = g.Op("transpose", map[string]any{"x": v, "perm": g.B.Ints(0, 2, 1, 3)}, 1, 1, s, d)
		v = g.Op("reshape", map[string]any{"x": v, "shape": g.B.Ints(1, 1, 1, s, d)}, 1, 1, 1, s, d)
		v = g.Op("tile", map[string]any{"x": v, "reps": g.B.Ints(1, 1, h, 1, 1)}, 1, 1, h, s, d)
		g.Output(g.Op("reshape", map[string]any{"x": v, "shape": g.B.Ints(1, h, s, d)}, 1, h, s, d))
	}}
	path := filepath.Join(t.TempDir(), "tile5.mlpackage")
	if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
		t.Fatal(err)
	}
	x := make([]float32, s*k)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	want := runCPU(t, path, map[string][]float32{"x": x})
	m, err := qnnlower.OpenPackage(b, path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	got := runHTP(t, m, map[string][]float32{"x": x})
	worst := 0.0
	for i := range got {
		worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
	}
	if worst > 2e-3 {
		t.Errorf("off the CPU's by up to %g", worst)
	}
	if !qnnlower.Tiles5(path) {
		t.Error("the program's Tile of five axes does not key its compile cache apart")
	}
}
