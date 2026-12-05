package lowbit

import (
	"math/rand/v2"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/mxfp4"
)

// An expert's gate and up products of Qwen4-35B-A3B (1024 rows of 2048) in each format.
func BenchmarkRows(b *testing.B) {
	const rows, cols = 1024, 2048
	r := rand.New(rand.NewPCG(1, 2))
	x := make([]float32, cols)
	for i := range x {
		x[i] = float32(r.NormFloat64())
	}
	v := mxfp4.NewVec(cols)
	v.Quantize(x)
	out := make([]float32, rows)
	for _, f := range []Format{Q2, Q3} {
		w := make([]byte, rows*f.RowBytes(cols))
		for i := range w {
			w[i] = byte(r.IntN(256))
		}
		b.Run(f.Name, func(b *testing.B) {
			for b.Loop() {
				f.Rows(out, w, v)
			}
		})
	}
	w, s := make([]byte, rows*cols/2), make([]byte, rows*cols/32)
	for i := range s {
		s[i] = 120
	}
	b.Run("mxfp4", func(b *testing.B) {
		for b.Loop() {
			mxfp4.Rows(out, w, s, v)
		}
	})
}
