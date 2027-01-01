package flmdec

import (
	"math"
	"testing"
)

// TestScanRow checks the AVX2 state row against the loop.
func TestScanRow(t *testing.T) {
	n := 136
	S, S2, B, C := make([]float32, n), make([]float32, n), make([]float32, n), make([]float32, n)
	for i := range S {
		S[i] = float32(math.Sin(float64(i)))
		S2[i] = S[i]
		B[i] = float32(math.Cos(float64(3 * i)))
		C[i] = float32(math.Sin(float64(7*i + 1)))
	}
	got := scanRow(S, B, C, 0.9, 0.3)
	var want float32
	for i := range S2 {
		S2[i] = S2[i]*0.9 + 0.3*B[i]
		want += S2[i] * C[i]
		if math.Abs(float64(S[i]-S2[i])) > 1e-6 {
			t.Fatalf("S[%d] %v, want %v", i, S[i], S2[i])
		}
	}
	if math.Abs(float64(got-want)) > 1e-4 {
		t.Fatalf("sum %v, want %v", got, want)
	}
}
