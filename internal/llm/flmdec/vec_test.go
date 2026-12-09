package flmdec

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestPackBF16 checks the vector rounding against bf16 value by value: random values, the ties,
// zeros, infinities, the largest finite values.
func TestPackBF16(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	src := []float32{0, float32(math.Copysign(0, -1)), 1, -1, float32(math.Inf(1)), float32(math.Inf(-1)), math.MaxFloat32, -math.MaxFloat32,
		math.SmallestNonzeroFloat32}
	for _, base := range []uint32{0x3F800000, 0x3F810000, 0xBF7F0000, 0x00010000} { // ties: the low half exactly 0x8000
		src = append(src, math.Float32frombits(base|0x8000), math.Float32frombits(base|0x7FFF), math.Float32frombits(base|0x8001))
	}
	for len(src) < 1000 {
		src = append(src, float32(rng.NormFloat64())*float32(math.Exp(rng.NormFloat64()*8)))
	}
	for _, n := range []int{len(src), 16, 15, 33, 1} {
		got, want := make([]uint16, n), make([]uint16, n)
		PackBF16(got, src[:n])
		PackBF16Go(want, src[:n])
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("n %d: value %d (%g): %04x, want %04x", n, i, src[i], got[i], want[i])
			}
		}
	}
}

func TestMulAdd(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	for _, n := range []int{1, 7, 8, 9, 64, 1001} {
		a, b, d, w := make([]float32, n), make([]float32, n), make([]float32, n), make([]float32, n)
		for i := range a {
			a[i], b[i], d[i] = float32(rng.NormFloat64()), float32(rng.NormFloat64()), float32(rng.NormFloat64())
			w[i] = d[i]
		}
		mulAdd(d, a, b)
		for i := range w {
			if want := w[i] + a[i]*b[i]; math.Abs(float64(d[i]-want)) > 1e-5*math.Abs(float64(want))+1e-6 {
				t.Fatalf("n %d: value %d: %g, want %g", n, i, d[i], want)
			}
		}
	}
}

func TestDotMulScale(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	for _, n := range []int{1, 31, 32, 33, 64, 2048, 2051} {
		a, b := make([]float32, n), make([]float32, n)
		var want float64
		for i := range a {
			a[i], b[i] = float32(rng.NormFloat64()), float32(rng.NormFloat64())
			want += float64(a[i]) * float64(b[i])
		}
		if got := float64(Dot(a, b)); math.Abs(got-want) > 1e-4*math.Sqrt(float64(n)) {
			t.Fatalf("n %d: dot %g, want %g", n, got, want)
		}
		d := make([]float32, n)
		mulScale(d, a, b, 0.5)
		for i := range d {
			if want := a[i] * b[i] * 0.5; math.Abs(float64(d[i]-want)) > 1e-6*math.Abs(float64(want))+1e-7 {
				t.Fatalf("n %d: value %d: %g, want %g", n, i, d[i], want)
			}
		}
	}
}
