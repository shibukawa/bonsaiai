package lowbit

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/mxfp4"
)

// rows of weights like an expert's: mostly normal, a few large
func testRows(n, cols int) [][]float32 {
	rng := rand.New(rand.NewPCG(5, 6))
	rows := make([][]float32, n)
	for r := range rows {
		rows[r] = make([]float32, cols)
		for i := range rows[r] {
			v := rng.NormFloat64() * 0.02
			if rng.IntN(200) == 0 {
				v *= 6
			}
			rows[r][i] = float32(v)
		}
	}
	return rows
}

func TestBits(t *testing.T) {
	for _, n := range []int{2, 3, 4, 6} {
		vals := make([]byte, 64)
		for i := range vals {
			vals[i] = byte(i*7) & byte(1<<n-1)
		}
		buf := make([]byte, 64*n/8)
		putBits(buf, vals, n)
		got := make([]byte, 64)
		getBits(got, buf, n)
		for i := range vals {
			if got[i] != vals[i] {
				t.Fatalf("%d bits: value %d is %d, want %d", n, i, got[i], vals[i])
			}
		}
	}
}

// Written and read back, the rows are near what they were, Q3 nearer than Q2, and a row's dot
// product with a vector is its values' with the vector's.
func TestEncodeDot(t *testing.T) {
	rows := testRows(32, 512)
	rng := rand.New(rand.NewPCG(7, 8))
	x := make([]float32, 512)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	v := mxfp4.NewVec(512)
	v.Quantize(x)
	// the vector as Dot reads it
	xq := make([]float64, 512)
	for b := range 512 / mxfp4.Block {
		for i := range mxfp4.Block {
			q := v.Q[b*mxfp4.Block+i/2]
			if i%2 == 1 {
				q = v.Q[b*mxfp4.Block+mxfp4.Block/2+i/2]
			}
			xq[b*mxfp4.Block+i] = float64(q) * float64(v.S[b])
		}
	}
	errs := map[string]float64{}
	for _, f := range []Format{Q2, Q3, Q2I} {
		var se, sr float64
		for _, r := range rows {
			buf := make([]byte, f.RowBytes(len(r)))
			f.Encode(buf, r, nil)
			back := make([]float32, len(r))
			f.Dequantize(back, buf)
			var want float64
			for i := range r {
				d := float64(r[i] - back[i])
				se += d * d
				sr += float64(r[i]) * float64(r[i])
				want += float64(back[i]) * xq[i]
			}
			if got := f.Dot(buf, v); math.Abs(float64(got)-want) > 1e-4*math.Max(1, math.Abs(want)) {
				t.Fatalf("%s: dot %g, want %g", f.Name, got, want)
			}
		}
		errs[f.Name] = math.Sqrt(se / sr)
		t.Logf("%s (%.2f bits): relative error %.3f", f.Name, f.BitsPerValue(), errs[f.Name])
	}
	if !(errs["q3k"] < 0.2 && errs["q2k"] < 0.4 && errs["q3k"] < errs["q2k"]) {
		t.Errorf("errors %v", errs)
	}
}

// With weights, the weighted error is less than without them.
func TestWeighted(t *testing.T) {
	rows := testRows(16, 512)
	rng := rand.New(rand.NewPCG(9, 10))
	w := make([]float32, 512)
	for i := range w {
		w[i] = float32(math.Exp(2 * rng.NormFloat64())) // a few columns matter far more
	}
	for _, f := range []Format{Q2, Q3, Q2I} {
		werr := func(useW bool) float64 {
			var e float64
			for _, r := range rows {
				buf := make([]byte, f.RowBytes(len(r)))
				if useW {
					f.Encode(buf, r, w)
				} else {
					f.Encode(buf, r, nil)
				}
				back := make([]float32, len(r))
				f.Dequantize(back, buf)
				for i := range r {
					d := float64(r[i] - back[i])
					e += float64(w[i]) * d * d
				}
			}
			return e
		}
		plain, weighted := werr(false), werr(true)
		t.Logf("%s: weighted error %.3g without the weights, %.3g with", f.Name, plain, weighted)
		if weighted >= plain {
			t.Errorf("%s: the weights did not lower the weighted error", f.Name)
		}
	}
}

// The NEON kernel is the Go dot product (to float32's rounding), on random bytes.
func TestDotKernel(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 10))
	for _, cols := range []int{256, 512, 2048} {
		x := make([]float32, cols)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		v := mxfp4.NewVec(cols)
		v.Quantize(x)
		for _, f := range []Format{Q2, Q3, Q2I} {
			row := make([]byte, f.RowBytes(cols))
			for i := range row {
				row[i] = byte(rng.IntN(256))
			}
			for b := range cols / super { // d of a sane size
				row[(b+1)*f.blockBytes()-1] = byte(0x20 + rng.IntN(8))
			}
			// three rows: the kernel's loop over them
			rows := append(append(append([]byte(nil), row...), row...), row...)
			for i := range f.RowBytes(cols) / 2 {
				rows[f.RowBytes(cols)+i] ^= 0x5a
			}
			got := make([]float32, 3)
			if !f.rowsKernel(got, rows, v) {
				t.Skip("no kernel here")
			}
			for r := range got {
				want := f.dotGo(rows[r*f.RowBytes(cols):(r+1)*f.RowBytes(cols)], v)
				if math.Abs(float64(got[r]-want)) > 1e-4*math.Abs(float64(want))+1e-6 {
					t.Errorf("%s, %d values, row %d: %v, want %v", f.Name, cols, r, got[r], want)
				}
			}
		}
	}
}

// Rows4 is Rows of each vector.
func TestRows4(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 12))
	const cols, n = 512, 5
	var vs [4]*mxfp4.Vec
	for i := range vs {
		x := make([]float32, cols)
		for j := range x {
			x[j] = float32(rng.NormFloat64())
		}
		vs[i] = mxfp4.NewVec(cols)
		vs[i].Quantize(x)
	}
	for _, f := range []Format{Q2, Q3, Q2I} {
		rows := make([]byte, n*f.RowBytes(cols))
		for i := range rows {
			rows[i] = byte(rng.IntN(256))
		}
		for r := range n {
			for b := range cols / super {
				rows[r*f.RowBytes(cols)+(b+1)*f.blockBytes()-1] = byte(0x20 + rng.IntN(8))
			}
		}
		var out [4][]float32
		for i := range out {
			out[i] = make([]float32, n)
		}
		f.Rows4(&out, rows, &vs)
		for i := range 4 {
			for r := range n {
				want := f.dotGo(rows[r*f.RowBytes(cols):(r+1)*f.RowBytes(cols)], vs[i])
				if math.Abs(float64(out[i][r]-want)) > 1e-4*math.Abs(float64(want))+1e-6 {
					t.Errorf("%s: vector %d, row %d: %v, want %v", f.Name, i, r, out[i][r], want)
				}
			}
		}
	}
}
