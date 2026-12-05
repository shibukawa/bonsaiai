package lowbit

import (
	"math"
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
	for _, f := range []Format{Q2, Q3, Q2I} {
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

// Four vectors: Rows4 against Rows four times.
func BenchmarkRows4(b *testing.B) {
	const rows, cols = 1024, 2048
	r := rand.New(rand.NewPCG(3, 4))
	var vs [4]*mxfp4.Vec
	var out [4][]float32
	for i := range vs {
		x := make([]float32, cols)
		for j := range x {
			x[j] = float32(r.NormFloat64())
		}
		vs[i] = mxfp4.NewVec(cols)
		vs[i].Quantize(x)
		out[i] = make([]float32, rows)
	}
	for _, f := range []Format{Q2, Q3, Q2I} {
		w := make([]byte, rows*f.RowBytes(cols))
		for i := range w {
			w[i] = byte(r.IntN(256))
		}
		b.Run(f.Name+"/rows4", func(b *testing.B) {
			for b.Loop() {
				f.Rows4(&out, w, &vs)
			}
		})
		b.Run(f.Name+"/rows-x4", func(b *testing.B) {
			for b.Loop() {
				for i := range 4 {
					f.Rows(out[i], w, vs[i])
				}
			}
		})
	}
}

// Encoding an expert's rows of gate and up (64 of 2048 here) in q2i, its weighted error reported.
func BenchmarkEncodeQ2I(b *testing.B) {
	rows := testRows(64, 2048)
	r := rand.New(rand.NewPCG(13, 14))
	w := make([]float32, 2048)
	for i := range w {
		w[i] = float32(math.Exp(r.NormFloat64()))
	}
	buf := make([]byte, Q2I.RowBytes(2048))
	back := make([]float32, 2048)
	grid()
	var e, n float64
	for b.Loop() {
		e, n = 0, 0
		for _, x := range rows {
			Q2I.Encode(buf, x, w)
			Q2I.Dequantize(back, buf)
			for i := range x {
				d := float64(x[i] - back[i])
				e += float64(w[i]) * d * d
				n += float64(w[i]) * float64(x[i]) * float64(x[i])
			}
		}
	}
	b.ReportMetric(e/n, "werr")
}
