package deltarule

import (
	"math"
	"math/rand/v2"
	"testing"
)

func randVec(r *rand.Rand, n int, s float64) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(r.NormFloat64() * s)
	}
	return x
}

// TestRun checks a pass of tokens in one sweep each (RunGo, Run) against BlockGo a token at a time.
func TestRun(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	const dk, T, stride = 128, 37, 48
	blk0 := randVec(r, dk*Slice, 0.1)
	k, q := randVec(r, (T+1)*dk, 1/math.Sqrt(dk)), randVec(r, (T+1)*dk, 1/math.Sqrt(dk))
	clear(k[T*dk:])
	clear(q[T*dk:])
	v := randVec(r, T*stride, 1)
	alpha, beta, kq := make([]float32, T), make([]float32, T), make([]float32, T)
	for i := 0; i < T; i++ {
		alpha[i], beta[i] = float32(0.5+0.5*r.Float64()), float32(r.Float64())
		for j := 0; j < dk; j++ {
			kq[i] += k[i*dk+j] * q[i*dk+j]
		}
	}
	want := append([]float32(nil), blk0...)
	wy := make([]float32, T*Slice)
	for i := 0; i < T; i++ {
		BlockGo(want, k[i*dk:(i+1)*dk], q[i*dk:(i+1)*dk], v[i*stride:i*stride+Slice], alpha[i], beta[i], wy[i*Slice:(i+1)*Slice])
	}
	type run func(blk []float32, dk int, k, q, v []float32, vStride int, alpha, beta, kq []float32, ab *[2 * Slice]float32, y []float32, yStride, T int)
	type dots func(blk, k, q []float32, ab *[2 * Slice]float32)
	for name, f := range map[string]struct {
		d dots
		r run
	}{"go": {DotsGo, RunGo}, "cpu": {Dots, Run}} {
		blk := append([]float32(nil), blk0...)
		y := make([]float32, T*stride)
		var ab [2 * Slice]float32
		// in two parts: the sums of the next token's go with the state between them
		f.d(blk, k[:dk], q[:dk], &ab)
		const T1 = 20
		k1, q1 := append([]float32(nil), k[:(T1+1)*dk]...), append([]float32(nil), q[:(T1+1)*dk]...)
		f.r(blk, dk, k1, q1, v, stride, alpha, beta, kq, &ab, y, stride, T1)
		f.r(blk, dk, k[T1*dk:], q[T1*dk:], v[T1*stride:], stride, alpha[T1:], beta[T1:], kq[T1:], &ab, y[T1*stride:], stride, T-T1)
		for i := range blk {
			if d := math.Abs(float64(blk[i] - want[i])); d > 1e-4*(1+math.Abs(float64(want[i]))) {
				t.Fatalf("%s: state %d: %g, want %g", name, i, blk[i], want[i])
			}
		}
		for i := 0; i < T; i++ {
			for l := 0; l < Slice; l++ {
				g, w := y[i*stride+l], wy[i*Slice+l]
				if d := math.Abs(float64(g - w)); d > 1e-3*(1+math.Abs(float64(w))) {
					t.Fatalf("%s: y of token %d, %d: %g, want %g", name, i, l, g, w)
				}
			}
		}
	}
}

func BenchmarkRun(b *testing.B) {
	r := rand.New(rand.NewPCG(3, 4))
	const dk, T = 128, 128
	blk := randVec(r, dk*Slice, 0.1)
	k, q := randVec(r, (T+1)*dk, 0.05), randVec(r, (T+1)*dk, 0.05)
	v, y := randVec(r, T*Slice, 1), make([]float32, T*Slice)
	alpha, beta, kq := make([]float32, T), make([]float32, T), make([]float32, T)
	for i := range alpha {
		alpha[i], beta[i] = 0.9, 0.3
	}
	var ab [2 * Slice]float32
	b.Run("sweep", func(b *testing.B) {
		for b.Loop() {
			Run(blk, dk, k, q, v, Slice, alpha, beta, kq, &ab, y, Slice, T)
		}
	})
	b.Run("block", func(b *testing.B) {
		for b.Loop() {
			for i := 0; i < T; i++ {
				Block(blk, k[i*dk:(i+1)*dk], q[i*dk:(i+1)*dk], v[i*Slice:(i+1)*Slice], 0.9, 0.3, y[i*Slice:(i+1)*Slice])
			}
		}
	})
}
