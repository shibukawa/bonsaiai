package flmdec

import (
	"math"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/f32"
)

// TestBF16Tables checks the tables against f32's functions on rows as a pass gives them (whole
// vectors of the unit), every bf16 value.
func TestBF16Tables(t *testing.T) {
	const n = 1 << 16
	bits, x := make([]uint16, n), make([]float32, n)
	for i := range x {
		// in another order than the table's: a value's result does not depend on its place
		bits[i] = uint16(i*40503 + 7)
		x[i] = math.Float32frombits(uint32(bits[i]) << 16)
	}
	same := func(name string, got, want []float32) {
		t.Helper()
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) && !(got[i] != got[i] && want[i] != want[i]) {
				t.Fatalf("%s of %g (%#04x): %g, want %g", name, x[i], bits[i], got[i], want[i])
			}
		}
	}
	got, want := make([]float32, n), make([]float32, n)
	SigmoidBF16(got, bits)
	f32.Sigmoid(want, x)
	same("sigmoid", got, want)
	SiLUBF16(got, bits)
	f32.SiLU(want, x)
	same("silu", got, want)
	SiLURoundBF16(got, bits)
	r := make([]uint16, n)
	PackBF16(r, want)
	for i := range want {
		want[i] = math.Float32frombits(uint32(r[i]) << 16)
	}
	same("rounded silu", got, want)
	b := make([]uint16, n)
	SiLUBits(b, bits)
	for i := range b {
		if b[i] != r[i] && want[i] == want[i] {
			t.Fatalf("silu bits of %#04x: %#04x, want %#04x", bits[i], b[i], r[i])
		}
	}
}
