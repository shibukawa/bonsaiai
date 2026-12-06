//go:build arm64

package qnnlower_test

import (
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/imagegen/milpart"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
)

// TestPad: MIL's constant pad (the short convolutions of LFM3's models in one program: d1's
// padding the sequence before its taps, the amounts of the last two axes alone) lowered to QNN's
// Pad gives the CPU interpreter's values, for paddings before and after an axis and a constant
// other than 0.
func TestPad(t *testing.T) {
	b := backend(t)
	const rows, width = 6, 16
	rng := rand.New(rand.NewPCG(7, 8))
	x := make([]float32, rows*width)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	for _, c := range []struct {
		pad []int32
		val float32
	}{{[]int32{0, 0, 3, 0, 0, 0}, 0}, {[]int32{0, 0, 2, 1, 0, 0}, 0}, {[]int32{0, 0, 0, 0, 1, 2}, 1.5}, {[]int32{3, 0, 0, 0}, 0}} {
		t.Run(fmt.Sprint(c.pad, c.val), func(t *testing.T) {
			full := append(make([]int32, 6-len(c.pad)), c.pad...) // the amounts are of the last axes
			shape := []int{1, rows + int(full[2]+full[3]), width + int(full[4]+full[5])}
			part := &milpart.Part{Name: "pad", Model: "test", Body: func(g *milpart.Graph) {
				in := g.Input("x", 1, rows, width)
				g.Output(g.Op("pad", map[string]any{"x": in, "pad": g.B.Ints(c.pad...), "mode": g.B.Str("c", "constant"), "constant_val": g.B.ScalarF16(c.val)}, shape...))
			}}
			path := filepath.Join(t.TempDir(), "pad.mlpackage")
			if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
				t.Fatal(err)
			}
			want := runCPU(t, path, map[string][]float32{"x": x})
			m, err := qnnlower.OpenPackage(b, path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			got := runHTP(t, m, map[string][]float32{"x": x})
			if len(got) != len(want) {
				t.Fatalf("%d values, want %d", len(got), len(want))
			}
			worst := 0.0
			for i := range got {
				worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
			}
			if worst > 1e-3 {
				t.Errorf("off the CPU's by up to %g", worst)
			}
		})
	}
}
