package vecops

import (
	"math"
	"math/rand"
	"testing"
)

// TestDecaySubAddScaled: the kernels give the loops' values (within a rounding: the kernels fuse
// the multiply and the add), the tail past a multiple of 16 included.
func TestDecaySubAddScaled(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, n := range []int{1, 15, 16, 128, 133} {
		s, d := make([]float32, n), make([]float32, n)
		for i := range s {
			s[i], d[i] = float32(r.NormFloat64()), float32(r.NormFloat64())
		}
		ws, wd := append([]float32{}, s...), append([]float32{}, d...)
		decay, ka := float32(0.93), float32(-0.41)
		for e := range ws {
			ws[e] *= decay
			wd[e] -= ka * ws[e]
		}
		for e := range ws {
			ws[e] += 0.7 * wd[e]
		}
		DecaySub(s, d, decay, ka)
		AddScaled(s, d, 0.7)
		for i := range s {
			if math.Abs(float64(s[i]-ws[i])) > 1e-5 || math.Abs(float64(d[i]-wd[i])) > 1e-5 {
				t.Fatalf("n %d, %d: %v %v, want %v %v", n, i, s[i], d[i], ws[i], wd[i])
			}
		}
	}
}

func BenchmarkDecaySubAddScaled(b *testing.B) {
	s, d := make([]float32, 128), make([]float32, 128)
	for i := 0; i < b.N; i++ {
		DecaySub(s, d, 0.9, 0.1)
		AddScaled(s, d, 0.1)
	}
}
