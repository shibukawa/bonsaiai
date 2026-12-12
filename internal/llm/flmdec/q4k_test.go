package flmdec

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/mxfp4"
)

// TestQuantizeQ4KUnit puts MXFP4 weights (a Qwen4 expert's kind) through a Q4_K unit and back
// (Q4KWeight): the error is the 4-bit grid's.
func TestQuantizeQ4KUnit(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	w := make([]float32, 32*256)
	for i := range w {
		v := mxfp4.Values[r.IntN(16)] * float32(math.Ldexp(1, -6+r.IntN(2)))
		w[i] = v
	}
	u := make([]byte, Unit)
	QuantizeQ4KUnit(u, w, 256)
	var e2, r2 float64
	for row := 0; row < 32; row++ {
		for col := 0; col < 256; col++ {
			d := float64(Q4KWeight(u, row, col) - w[row*256+col])
			e2 += d * d
			r2 += float64(w[row*256+col]) * float64(w[row*256+col])
		}
	}
	if rel := math.Sqrt(e2 / r2); rel > 0.12 {
		t.Fatalf("relative error %.3f", rel)
	} else {
		t.Logf("relative error %.3f", rel)
	}
}
