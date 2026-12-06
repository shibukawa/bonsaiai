package music

import (
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/onnx"
	"github.com/shibukawa/bonsaiai/internal/tflite"
)

// TestHostPart checks that MusicCoCa's TensorFlow Lite models converted into part files
// (writeHostPart) compute what the files do, on random inputs: the mapper, the quantizer and the
// audio preprocessor of BONSAIAI_TEST_MUSICCOCA (the repository's resources/musiccoca).
func TestHostPart(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_MUSICCOCA")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_MUSICCOCA names no folder of MusicCoCa's TensorFlow Lite models")
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for _, name := range []string{"mapper.tflite", "pretrained_vector_quantizer.tflite", "audio_preprocessor.tflite"} {
		t.Run(name, func(t *testing.T) {
			src := filepath.Join(dir, name)
			part := hostPart(t.TempDir(), name)
			if err := writeHostPart(src, part); err != nil {
				t.Fatal(err)
			}
			want, err := tflite.LoadLazy(src)
			if err != nil {
				t.Fatal(err)
			}
			got, err := loadHost(part)
			if err != nil {
				t.Fatal(err)
			}
			in := map[string]*onnx.Tensor{}
			for _, v := range want.InputValues {
				var shape []int
				for _, vi := range want.Graph.Inputs {
					if vi.Name == v {
						shape = vi.Shape
					}
				}
				n := 1
				for i, d := range shape {
					if d <= 0 {
						shape[i] = 1
						d = 1
					}
					n *= d
				}
				f := make([]float64, n)
				for i := range f {
					f[i] = float64(float32(rng.NormFloat64()))
				}
				in[v] = &onnx.Tensor{Shape: shape, Type: onnx.Float, F: f}
			}
			w, err := evalOne(want, in)
			if err != nil {
				t.Fatal(err)
			}
			g, err := evalOne(got, in)
			if err != nil {
				t.Fatal(err)
			}
			if len(w.F) != len(g.F) {
				t.Fatalf("%d values, want %d", len(g.F), len(w.F))
			}
			for i := range w.F {
				if math.Abs(w.F[i]-g.F[i]) > 1e-9*math.Max(1, math.Abs(w.F[i])) {
					t.Fatalf("value %d: %v, want %v", i, g.F[i], w.F[i])
				}
			}
			if got.InputValues[0] != want.InputValues[0] || got.OutputValues[0] != want.OutputValues[0] {
				t.Errorf("names %v %v, want %v %v", got.InputValues, got.OutputValues, want.InputValues, want.OutputValues)
			}
		})
	}
}
