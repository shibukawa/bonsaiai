package hostmath

import (
	"math"
	"testing"
)

// TestSinusoid compares with diffusers' Timesteps(2048, flip_sin_to_cos=True) at 0.7.
func TestSinusoid(t *testing.T) {
	e := Sinusoid(0.7, 2048)
	want := map[int]float64{0: 0.7648421872844885, 1: 0.7688650293233295, 500: 0.9999695971789181, 1023: 0.9999999975055283,
		1024: 0.644217687237691, 1500: 0.009676454577983338, 2047: 7.063245308017101e-05}
	for i, w := range want {
		if math.Abs(float64(e[i])-w) > 1e-6 {
			t.Errorf("element %d: %v, want %v", i, e[i], w)
		}
	}
}

func TestBF16(t *testing.T) {
	if r := RoundBF16(0.9904717); r != 0.9921875 { // bf16's step is 1/256 below 1
		t.Errorf("%v, want 0.9921875", r)
	}
	if r := RoundBF16(1 + 1.0/256); r != 1 { // a tie: to the even
		t.Errorf("tie: %v, want 1", r)
	}
	if r := RoundBF16(float32(math.NaN())); !math.IsNaN(float64(r)) {
		t.Errorf("NaN: %v", r)
	}
	xs := []float32{1, -2.5, 0.15625, 3e-5}
	got := FromBF16s(ToBF16(xs))
	for i, x := range xs {
		if got[i] != RoundBF16(x) {
			t.Errorf("%d: %v, want %v", i, got[i], RoundBF16(x))
		}
	}
}

// TestLinear: Linear and LinearBF16 of the same bf16 weights agree to the bit, with and without
// a bias.
func TestLinear(t *testing.T) {
	const in, out = 7, 37
	w := make([]float32, in*out)
	for i := range w {
		w[i] = RoundBF16(float32(math.Sin(float64(i))))
	}
	b := make([]float32, out)
	for i := range b {
		b[i] = float32(i) / 8
	}
	x := []float32{1, -1, 0.5, 2, -0.25, 3, 0.125}
	for _, bias := range [][]float32{nil, b} {
		f, h := Linear(w, bias, x), LinearBF16(ToBF16(w), bias, x)
		for o := range out {
			s := 0.0
			if bias != nil {
				s = float64(bias[o])
			}
			for i, v := range x {
				s += float64(w[o*in+i]) * float64(v)
			}
			if f[o] != float32(s) || h[o] != f[o] {
				t.Errorf("row %d (bias %v): %v and %v, want %v", o, bias != nil, f[o], h[o], float32(s))
			}
		}
	}
	if s := SiLU([]float32{0, 1}); s[0] != 0 || math.Abs(float64(s[1])-0.7310585786) > 1e-7 {
		t.Errorf("SiLU %v", s)
	}
}
