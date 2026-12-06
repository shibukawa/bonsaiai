package qwen4

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// The NEON scores are Go's (to float32's rounding), and nthLargest a sort's.
func TestScoresAndSelect(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	const n, d, heads = 37, 128, 4
	keys, q := make([]float32, n*d), make([]float32, heads*d)
	for i := range keys {
		keys[i] = float32(r.NormFloat64())
	}
	for i := range q {
		q[i] = float32(r.NormFloat64())
	}
	got := make([]float32, n)
	if !scoreKernel(got, keys, q, heads, d, 0.25) {
		t.Skip("no kernel here")
	}
	for k := range n {
		var want float32
		for h := range heads {
			if v := dot(q[h*d:(h+1)*d], keys[k*d:(k+1)*d]); v > 0 {
				want += v
			}
		}
		want *= 0.25
		if math.Abs(float64(got[k]-want)) > 1e-4*math.Abs(float64(want))+1e-5 {
			t.Errorf("group %d: %v, want %v", k, got[k], want)
		}
	}
	for _, size := range []int{1, 2, 7, 100, 1000} {
		v := make([]float32, size)
		for i := range v {
			v[i] = float32(r.IntN(50)) // ties
		}
		s := slices.Clone(v)
		slices.Sort(s)
		slices.Reverse(s)
		for _, k := range []int{0, size / 2, size - 1} {
			if got := nthLargest(slices.Clone(v), k); got != s[k] {
				t.Errorf("%d values, k %d: %v, want %v", size, k, got, s[k])
			}
		}
	}
}
