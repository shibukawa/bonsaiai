package lowbit

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/mxfp4"
)

// DecodeI8 gives dotGo's values, and the products of the decoded rows by SMMLA (mxfp4.RowsI8)
// give Rows' for 1 to 19 vectors (the groups of 8 and the padding).
func TestDecodeI8(t *testing.T) {
	const rows, cols = 6, 512
	r := rand.New(rand.NewPCG(3, 4))
	for _, f := range []Format{Q2, Q3} {
		w := make([]byte, rows*f.RowBytes(cols))
		for i := range w {
			w[i] = byte(r.IntN(256))
		}
		// d in fp16 that stays finite
		bb := f.blockBytes()
		for b := 0; b+bb <= len(w); b += bb {
			w[b+bb-2], w[b+bb-1] = byte(r.IntN(256)), 0x1c+byte(r.IntN(8))
		}
		want, wantS := make([]int8, rows*cols), make([]float32, rows*cols/mxfp4.Block)
		f.decodeGo(want, wantS, w, cols)
		got, gotS := make([]int8, rows*cols), make([]float32, rows*cols/mxfp4.Block)
		if !f.DecodeI8(got, gotS, w, cols) {
			t.Skipf("%s: no kernel", f.Name)
		}
		if !slices.Equal(got, want) || !slices.Equal(gotS, wantS) {
			t.Fatalf("%s: the kernel's decoding is not dotGo's", f.Name)
		}
		for _, nv := range []int{1, 7, 8, 13, 19} {
			vs := make([]*mxfp4.Vec, nv)
			for i := range vs {
				x := make([]float32, cols)
				for j := range x {
					x[j] = float32(r.NormFloat64())
				}
				vs[i] = mxfp4.NewVec(cols)
				vs[i].Quantize(x)
			}
			out := make([][]float32, nv)
			for i := range out {
				out[i] = make([]float32, rows)
			}
			if !mxfp4.RowsI8(out, 0, rows, got, gotS, cols, mxfp4.PairUp(vs)) {
				t.Skip("no SMMLA")
			}
			for i, v := range vs {
				ref := make([]float32, rows)
				f.Rows(ref, w, v)
				for j := range ref {
					if d := math.Abs(float64(out[i][j] - ref[j])); d > 1e-3*(1+math.Abs(float64(ref[j]))) {
						t.Fatalf("%s, %d vectors: vector %d row %d %g, Rows %g", f.Name, nv, i, j, out[i][j], ref[j])
					}
				}
			}
		}
	}
}

// Products of an expert's gate and up rows (1024 of 2048) with 16 vectors: Rows4 four times as
// the host runs them, against decoding once and SMMLA.
func BenchmarkRows16(b *testing.B) {
	const rows, cols, nv = 1024, 2048, 16
	r := rand.New(rand.NewPCG(1, 2))
	vs := make([]*mxfp4.Vec, nv)
	for i := range vs {
		x := make([]float32, cols)
		for j := range x {
			x[j] = float32(r.NormFloat64())
		}
		vs[i] = mxfp4.NewVec(cols)
		vs[i].Quantize(x)
	}
	out := make([][]float32, nv)
	for i := range out {
		out[i] = make([]float32, rows)
	}
	for _, f := range []Format{Q2, Q3} {
		w := make([]byte, rows*f.RowBytes(cols))
		for i := range w {
			w[i] = byte(r.IntN(256))
		}
		b.Run(f.Name+"/rows4", func(b *testing.B) {
			for b.Loop() {
				for k := 0; k < nv; k += 4 {
					o := [4][]float32{out[k], out[k+1], out[k+2], out[k+3]}
					f.Rows4(&o, w, (*[4]*mxfp4.Vec)(vs[k:k+4]))
				}
			}
		})
		dst, ws := make([]int8, rows*cols), make([]float32, rows*cols/mxfp4.Block)
		b.Run(f.Name+"/i8mm", func(b *testing.B) {
			for b.Loop() {
				f.DecodeI8(dst, ws, w, cols)
				mxfp4.RowsI8(out, 0, rows, dst, ws, cols, mxfp4.PairUp(vs))
			}
		})
	}
}
