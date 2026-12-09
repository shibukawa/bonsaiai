package iron

import (
	"math"

	"github.com/shibukawa/bonsaiai/internal/llm/deltarule"
	"math/rand/v2"
	"testing"
)

// TestGDNBlock checks gdnBlock (AVX2 where the CPU has it) against gdnBlockGo.
func TestGDNBlock(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	const dk = 128
	vec := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		return x
	}
	blk, k, q, v := vec(dk*gdnSlice), vec(dk), vec(dk), vec(gdnSlice)
	want := append([]float32(nil), blk...)
	wy, gy := make([]float32, gdnSlice), make([]float32, gdnSlice)
	deltarule.BlockGo(want, k, q, v, 0.9, 0.3, wy)
	deltarule.Block(blk, k, q, v, 0.9, 0.3, gy)
	for i := range blk {
		if d := math.Abs(float64(blk[i] - want[i])); d > 1e-4*(1+math.Abs(float64(want[i]))) {
			t.Fatalf("state %d: %g, want %g", i, blk[i], want[i])
		}
	}
	for i := range gy {
		if d := math.Abs(float64(gy[i] - wy[i])); d > 1e-3*(1+math.Abs(float64(wy[i]))) {
			t.Fatalf("y %d: %g, want %g", i, gy[i], wy[i])
		}
	}
}

func BenchmarkGDNRow(b *testing.B) {
	g := &GDN{Heads: 32, KeyHeads: 16, KeyDim: 128, ValueDim: 128, Columns: 8, Conv: 4, Eps: 1e-6, Gate: "sigmoid",
		DtBias: make([]float32, 32), A: make([]float32, 32)}
	if err := g.check(); err != nil {
		b.Fatal(err)
	}
	n, seg := g.Columns, g.seg()
	st := make([]float32, n*g.run())
	c := &gdnCall{p: make([]byte, n*seg*2), z: make([]byte, 32*128*2), taps: make([]float32, 4*n*seg),
		in: st, out: st, y: make([]byte, 32*128*2)}
	for b.Loop() {
		g.runRow(c)
	}
}
