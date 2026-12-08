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

// TestPreciseActivations: a SiLU (x · sigmoid(x)) and an exact GELU of an encoder's spread of
// values on the HTP, against the CPU interpreter: with PreciseActivations' rules (the sigmoid
// through Tanh, the GELU in the tanh form) much nearer than with the HTP's Sigmoid and Gelu, which
// took LFM3-Audio's and LFM3-VL's encoders far past fp16's own error.
func TestPreciseActivations(t *testing.T) {
	b := backend(t)
	const rows, width = 24000, 256 // LFM3-Audio's downsampler's (1, 750, 32, 256)
	rng := rand.New(rand.NewPCG(4, 4))
	x := make([]float32, rows*width)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	w := make([]float32, width*width)
	for i := range w {
		w[i] = float32(rng.NormFloat64() / 8)
	}
	for _, act := range []string{"silu", "gelu"} {
		part := &milpart.Part{Name: act, Model: "test", Body: func(g *milpart.Graph) {
			// a linear first, as in the encoders, whose outputs the image rules lay out as rows
			in := g.LinearConst(g.Input("x", 1, rows, width), "w", w, width, nil)
			if act == "silu" {
				g.Output(g.Activation(in, "silu")) // blocks.SiLU: x / (1 + exp(-x)), folded
				return
			}
			g.Output(g.Op("gelu", map[string]any{"x": in, "mode": g.B.Str("c", "EXACT")}, 1, rows, width))
		}}
		path := filepath.Join(t.TempDir(), act+".mlpackage")
		if _, err := llm.WritePart(path, part, llm.Synthetic{}, llm.Options{Backend: llm.BackendQNN, Format: "fp16"}, nil); err != nil {
			t.Fatal(err)
		}
		want := runCPU(t, path, map[string][]float32{"x": x})
		rel := func(precise bool) float64 {
			if precise {
				defer qnnlower.SetPrecise()()
			}
			m, err := qnnlower.OpenPackage(b, path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			got := runHTP(t, m, map[string][]float32{"x": x})
			var num, den float64
			for i := range got {
				d := float64(got[i] - want[i])
				num += d * d
				den += float64(want[i]) * float64(want[i])
			}
			return math.Sqrt(num / den)
		}
		plain, precise := rel(false), rel(true)
		t.Logf("%s: the HTP's %.4f, precise %.4f", act, plain, precise)
		if !(precise < 2e-3 && precise < plain/2) {
			t.Errorf("%s: precise %.4f against the HTP's %.4f", act, precise, plain)
		}
	}
}
