//go:build amd64

package flmdec

import (
	"math"
	"math/rand"
	"testing"
)

// TestFoldHead checks the AVX-512 replay against the scalar one.
func TestFoldHead(t *testing.T) {
	if !havePackAVX512 {
		t.Skip("no AVX-512")
	}
	rng := rand.New(rand.NewSource(1))
	const block = 390
	for _, n := range []int{1, 3, 8} {
		arena := make([]uint16, 8*block)
		for i := range arena {
			arena[i] = bf16(float32(rng.NormFloat64() * 0.1))
		}
		for tk := 0; tk < 8; tk++ {
			a := math.Float32bits(0.9 + 0.1*rng.Float32())
			b := math.Float32bits(rng.Float32())
			arena[tk*block+128], arena[tk*block+129] = uint16(a), uint16(a>>16)
			arena[tk*block+130+128], arena[tk*block+130+129] = uint16(b), uint16(b>>16)
		}
		S0 := make([]float32, 128*128)
		for i := range S0 {
			S0[i] = float32(rng.NormFloat64())
		}
		got := append([]float32(nil), S0...)
		want := append([]float32(nil), S0...)
		sc := make([]float32, 128*128+256)
		foldHead(got, arena, n, block, sc)
		havePackAVX512 = false
		foldHead(want, arena, n, block, sc)
		havePackAVX512 = true
		var md float64
		for i := range got {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
		}
		if md > 1e-4 {
			t.Errorf("n %d: max diff %g", n, md)
		}
	}
}
