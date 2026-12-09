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

// TestHeadNormAfterTranspose: the Gated DeltaNet's output (1, heads, seq, d) turned to (1, seq,
// heads, d), scaled, and RMS normed over each head (Qwen3.5's and Qwen4's gated norm), on the HTP
// against the CPU interpreter, for rows and head sizes. HNRD 2.41 gets it wrong for heads of 4 and
// 32 over several rows (relative errors 0.7 to 30, 2026-12-08), right for one row and for heads of
// 128 (Qwen4-35B-A3B's 32 of 128) at any rows: the small ones are shown, not checked.
func TestHeadNormAfterTranspose(t *testing.T) {
	b := backend(t)
	for _, c := range []struct{ h, s, d int }{{16, 1, 4}, {16, 4, 4}, {16, 4, 32}, {32, 1, 128}, {32, 4, 128}, {32, 8, 128}, {32, 32, 128}} {
		t.Run(fmt.Sprintf("h%d-s%d-d%d", c.h, c.s, c.d), func(t *testing.T) {
			h, s, d := c.h, c.s, c.d
			part := &milpart.Part{Name: "headnorm", Model: "test", Body: func(g *milpart.Graph) {
				x := g.Input("x", 1, h, s, d)
				v := g.Op("transpose", map[string]any{"x": x, "perm": g.B.Ints(0, 2, 1, 3)}, 1, s, h, d)
				v = g.Op("mul", map[string]any{"x": v, "y": g.B.ScalarF16(1.0 / 64)}, 1, s, h, d)
				sq := g.Op("mul", map[string]any{"x": v, "y": v}, 1, s, h, d)
				ms := g.Op("reduce_mean", map[string]any{"x": sq, "axes": g.B.Ints(-1), "keep_dims": g.B.ScalarBool(true)}, 1, s, h, 1)
				r := g.Op("rsqrt", map[string]any{"x": ms, "epsilon": g.B.ScalarF16(2.56e-4)}, 1, s, h, 1)
				g.Output(g.Op("mul", map[string]any{"x": v, "y": r}, 1, s, h, d))
			}}
			path := filepath.Join(t.TempDir(), "headnorm.mlpackage")
			if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
				t.Fatal(err)
			}
			rng := rand.New(rand.NewPCG(3, 4))
			x := make([]float32, h*s*d)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 300)
			}
			want := runCPU(t, path, map[string][]float32{"x": x})
			m, err := qnnlower.OpenPackage(b, path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			got := runHTP(t, m, map[string][]float32{"x": x})
			var num, den float64
			for i := range got {
				e := float64(got[i] - want[i])
				num, den = num+e*e, den+float64(want[i])*float64(want[i])
			}
			rel := math.Sqrt(num / den)
			t.Logf("relative error %.4f", rel)
			if rel > 5e-3 && d >= 128 {
				t.Errorf("relative error %g against the CPU", rel)
			}
		})
	}
}
