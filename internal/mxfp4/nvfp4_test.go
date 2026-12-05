package mxfp4

import (
	"math"
	"math/rand/v2"
	"testing"
)

// FP8 is OCP's E4M3 for every byte: (1 + m/8) 2^(e-7), subnormals m/8 2^-6, the sign.
func TestFP8(t *testing.T) {
	for b := range 256 {
		if b&0x7f == 0x7f {
			continue // NaN
		}
		e, m := (b>>3)&15, b&7
		want := math.Ldexp(1+float64(m)/8, e-7)
		if e == 0 {
			want = float64(m) / 8 * math.Ldexp(1, -6)
		}
		if b&0x80 != 0 {
			want = -want
		}
		if got := FP8(byte(b)); float64(got) != want {
			t.Errorf("FP8(%#02x) = %g, want %g", b, got, want)
		}
	}
}

// vecValues are the values a Vec holds, in the vector's order.
func vecValues(v *Vec) []float64 {
	out := make([]float64, len(v.Q))
	for b, s := range v.S {
		for j := range Block / 2 {
			out[b*Block+2*j] = float64(v.Q[b*Block+j]) * float64(s)
			out[b*Block+2*j+1] = float64(v.Q[b*Block+Block/2+j]) * float64(s)
		}
	}
	return out
}

func randRow(r *rand.Rand, n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(r.NormFloat64())
	}
	return x
}

// RowsNV is the dot product of the dequantized rows (DequantizeNV) with the vector's values, the
// scales spanning normal and subnormal FP8 values, with rows of an odd number of blocks too.
func TestRowsNV(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for _, cols := range []int{64, 96, 2304, 1152} {
		rows, nb := 37, cols/Block
		w := make([]byte, rows*nb*16)
		s := make([]byte, rows*nb*2)
		for i := range w {
			w[i] = byte(r.IntN(256))
		}
		for i := range s {
			s[i] = byte(r.IntN(0x7e)) // positive, not NaN: subnormals and normals
		}
		const g = 0.0123
		v := NewVec(cols)
		v.Quantize(randRow(r, cols))
		x := vecValues(v)
		out := make([]float32, rows)
		RowsNV(out, w, s, g, v)
		row := make([]float32, cols)
		for i := range rows {
			DequantizeNV(row, w[i*nb*16:(i+1)*nb*16], s[i*nb*2:(i+1)*nb*2], g)
			var want float64
			for j, y := range row {
				want += float64(y) * x[j]
			}
			if d := math.Abs(float64(out[i]) - want); d > 1e-4*math.Max(math.Abs(want), 1e-3) {
				t.Fatalf("%d columns, row %d: %g, want %g", cols, i, out[i], want)
			}
		}
	}
}

// RowsQ8 is the dot product of the dequantized rows with the vector's values, and a row made Q8
// is within half a step of each block of the row.
func TestRowsQ8(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	for _, cols := range []int{64, 96, 2304} {
		rows, nb := 29, cols/Block
		w := make([]byte, rows*cols)
		s := make([]byte, rows*nb*2)
		src := make([][]float32, rows)
		for i := range rows {
			src[i] = randRow(r, cols)
			QuantizeQ8(w[i*cols:(i+1)*cols], s[i*nb*2:(i+1)*nb*2], src[i])
		}
		v := NewVec(cols)
		v.Quantize(randRow(r, cols))
		x := vecValues(v)
		out := make([]float32, rows)
		RowsQ8(out, w, s, v)
		row := make([]float32, cols)
		for i := range rows {
			DequantizeQ8(row, w[i*cols:(i+1)*cols], s[i*nb*2:(i+1)*nb*2])
			var want float64
			for j, y := range row {
				want += float64(y) * x[j]
				blk := src[i][j/Block*Block : (j/Block+1)*Block]
				var m float64
				for _, z := range blk {
					m = math.Max(m, math.Abs(float64(z)))
				}
				if d := math.Abs(float64(y - src[i][j])); d > m/127*0.51+m*1e-3 {
					t.Fatalf("row %d value %d: %g made Q8 is %g", i, j, src[i][j], y)
				}
			}
			if d := math.Abs(float64(out[i]) - want); d > 1e-4*math.Max(math.Abs(want), 1e-3) {
				t.Fatalf("%d columns, row %d: %g, want %g", cols, i, out[i], want)
			}
		}
	}
}

// The kernels give the Go paths' values (to float32 rounding) where they run.
func TestNVQ8Kernels(t *testing.T) {
	if !haveKernel {
		t.Skip("no kernel")
	}
	r := rand.New(rand.NewPCG(5, 6))
	cols, rows := 2304, 16
	nb := cols / Block
	w := make([]byte, rows*cols)
	s := make([]byte, rows*nb*2)
	for i := range w {
		w[i] = byte(r.IntN(256))
	}
	for i := range s {
		s[i] = byte(r.IntN(0x7e))
	}
	v := NewVec(cols)
	v.Quantize(randRow(r, cols))
	out := make([]float32, rows)
	if !rowsNVKernel(out, w[:rows*nb*16], s, v) {
		t.Fatal("the NVFP4 kernel did not run")
	}
	for i := range rows {
		want := dotNVGo(w[i*nb*16:(i+1)*nb*16], s[i*nb*2:(i+1)*nb*2], v)
		if math.Abs(float64(out[i]-want)) > 1e-5*math.Max(math.Abs(float64(want)), 1) {
			t.Errorf("NVFP4 row %d: kernel %g, Go %g", i, out[i], want)
		}
	}
	for i := range s {
		s[i] = byte(r.IntN(0x7c)) // fp16 scales: low byte anything, high byte under infinity
	}
	if !rowsQ8Kernel(out, w, s, v) {
		t.Fatal("the Q8 kernel did not run")
	}
	for i := range rows {
		want := dotQ8Go(w[i*cols:(i+1)*cols], s[i*nb*2:(i+1)*nb*2], v)
		if math.Abs(float64(out[i]-want)) > 1e-5*math.Max(math.Abs(float64(want)), 1) {
			t.Errorf("Q8 row %d: kernel %g, Go %g", i, out[i], want)
		}
	}
}

// An expert's gate and up projection of Inkling 2 (2304 rows of 2304), one core.
func BenchmarkRowsNV(b *testing.B) {
	cols, rows := 2304, 2304
	w := make([]byte, rows*cols/2)
	s := make([]byte, rows*cols/16)
	for i := range s {
		s[i] = 0x38
	}
	v := NewVec(cols)
	v.Quantize(randRow(rand.New(rand.NewPCG(1, 1)), cols))
	out := make([]float32, rows)
	b.SetBytes(int64(len(w) + len(s)))
	for b.Loop() {
		RowsNV(out, w, s, 1, v)
	}
}

func BenchmarkRowsMXFP4(b *testing.B) {
	cols, rows := 2304, 2304
	w := make([]byte, rows*cols/2)
	e := make([]byte, rows*cols/32)
	for i := range e {
		e[i] = 127
	}
	v := NewVec(cols)
	v.Quantize(randRow(rand.New(rand.NewPCG(1, 1)), cols))
	out := make([]float32, rows)
	b.SetBytes(int64(len(w) + len(e)))
	for b.Loop() {
		Rows(out, w, e, v)
	}
}

func BenchmarkRowsQ8(b *testing.B) {
	cols, rows := 2304, 2304
	w := make([]byte, rows*cols)
	s := make([]byte, rows*cols/16)
	v := NewVec(cols)
	v.Quantize(randRow(rand.New(rand.NewPCG(1, 1)), cols))
	out := make([]float32, rows)
	b.SetBytes(int64(len(w) + len(s)))
	for b.Loop() {
		RowsQ8(out, w, s, v)
	}
}

// RunNV gives each vector's products as RowsNV does a vector at a time (to float32's rounding of
// the sums' order): rows of Inkling-2-Mini's widths, odd and even counts of them, and 1 to 20
// vectors (SMMLA's groups of 8, the padded group from padFrom, those left a vector at a time).
func TestRunNV(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	for _, cols := range []int{2304, 1152} {
		for _, rows := range []int{37, 64} {
			nb := cols / Block
			w, s := make([]byte, rows*nb*16), make([]byte, rows*nb*2)
			for i := range w {
				w[i] = byte(r.IntN(256))
			}
			for i := range s {
				s[i] = byte(0x18 + r.IntN(24)) // 2^-4 to 2^-1
			}
			const g = 0.37
			for _, n := range []int{1, 3, 6, 8, 13, 16, 20} {
				vs := make([]*Vec, n)
				outs := make([][]float32, n)
				for k := range n {
					vs[k] = NewVec(cols)
					vs[k].Quantize(randRow(r, cols))
					outs[k] = make([]float32, rows)
				}
				RunNV(Job{Out: outs, W: w, E: s, V: vs, G: g})
				want := make([]float32, rows)
				for k := range n {
					RowsNV(want, w, s, g, vs[k])
					for i := range rows {
						if d := math.Abs(float64(outs[k][i] - want[i])); d > 1e-4*(1+math.Abs(float64(want[i]))) {
							t.Fatalf("cols %d, rows %d, %d vectors: vector %d row %d %g, a vector at a time %g", cols, rows, n, k, i, outs[k][i], want[i])
						}
					}
				}
			}
		}
	}
}

// QuantizeNV's values dequantize (DequantizeNV) to within half an e2m1 step of each scaled value,
// the largest magnitude of a block of 16 to within the FP8 scale's rounding, and an FP8 byte is
// the nearest to its value.
func TestQuantizeNV(t *testing.T) {
	for b := range 0x7f {
		if got := fp8Byte(FP8(byte(b))); got != byte(b) {
			t.Errorf("fp8Byte(FP8(%#02x)) = %#02x", b, got)
		}
	}
	r := rand.New(rand.NewPCG(3, 4))
	x := randRow(r, 2304)
	for i := range x {
		x[i] *= float32(math.Exp(r.NormFloat64())) // magnitudes over several powers of two
	}
	var amax float32
	for _, v := range x {
		amax = max(amax, float32(math.Abs(float64(v))))
	}
	g := NVFactor(amax)
	w, s := make([]byte, len(x)/2), make([]byte, len(x)/16)
	QuantizeNV(w, s, x, g)
	got := make([]float32, len(x))
	DequantizeNV(got, w, s, g)
	var se, sx float64
	for i, v := range x {
		sc := float64(FP8(s[i/16]) * g)
		if d := math.Abs(float64(got[i] - v)); d > sc*1.01+1e-6 && math.Abs(float64(v)) < 6*sc && math.Abs(float64(v)) < float64(FP8(0x7e)*g)*6 {
			t.Fatalf("value %d: %g for %g, the block's scale %g", i, got[i], v, sc)
		}
		se += float64((got[i] - v) * (got[i] - v))
		sx += float64(v * v)
	}
	if rel := math.Sqrt(se / sx); rel > 0.085 {
		t.Errorf("relative error %.3f", rel)
	} else {
		t.Logf("relative error %.3f", rel)
	}
}

// Q2: the codes laid out as the dot product reads them (DequantizeQ2's values times the vector's
// are RowsQ2's), each block's error weighed by the importance (a column of 100 times the others'
// importance comes out closer), and the error of a normal row at 2 bits.
func TestQ2(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 8))
	const cols, rows = 2304, 9
	x := make([]float32, rows*cols)
	for i := range x {
		x[i] = float32(r.NormFloat64())
	}
	nb := cols / Block
	w, s := make([]byte, rows*nb*8), make([]byte, rows*nb*2)
	for i := range rows {
		QuantizeQ2(w[i*nb*8:(i+1)*nb*8], s[i*nb*2:(i+1)*nb*2], x[i*cols:(i+1)*cols], nil)
	}
	v := NewVec(cols)
	v.Quantize(randRow(r, cols))
	got := make([]float32, rows)
	RowsQ2(got, w, s, v)
	vals := vecValues(v)
	deq := make([]float32, cols)
	var se, sx float64
	for i := range rows {
		DequantizeQ2(deq, w[i*nb*8:(i+1)*nb*8], s[i*nb*2:(i+1)*nb*2])
		var want float64
		for j := range cols {
			want += float64(deq[j]) * vals[j]
			d := float64(deq[j] - x[i*cols+j])
			se, sx = se+d*d, sx+float64(x[i*cols+j]*x[i*cols+j])
		}
		if math.Abs(float64(got[i])-want) > 1e-3*(1+math.Abs(want)) {
			t.Fatalf("row %d: RowsQ2 %g, the dequantized values' %g", i, got[i], want)
		}
	}
	rel := math.Sqrt(se / sx)
	t.Logf("relative error %.3f", rel)
	if rel > 0.40 {
		t.Errorf("relative error %.3f", rel)
	}
	// a column weighed 100 times comes out closer than unweighed
	imp := make([]float32, cols)
	for j := range imp {
		imp[j] = 1
		if j%32 == 5 {
			imp[j] = 100
		}
	}
	var e0, e1 float64
	w2, s2 := make([]byte, nb*8), make([]byte, nb*2)
	for i := range rows {
		row := x[i*cols : (i+1)*cols]
		for k, im := range [][]float32{nil, imp} {
			QuantizeQ2(w2, s2, row, im)
			DequantizeQ2(deq, w2, s2)
			for j := 5; j < cols; j += 32 {
				d := float64(deq[j] - row[j])
				if k == 0 {
					e0 += d * d
				} else {
					e1 += d * d
				}
			}
		}
	}
	if e1 >= e0 {
		t.Errorf("the important columns' error %.3g with their importance, %.3g without", e1, e0)
	}
	t.Logf("important columns' squared error %.3g, unweighed %.3g", e1, e0)
}

// Q3: RowsQ3 is the dot product of DequantizeQ3's values, and a normal row's error is about half
// Q2's.
func TestQ3(t *testing.T) {
	r := rand.New(rand.NewPCG(9, 10))
	const cols, rows = 2304, 5
	x := make([]float32, rows*cols)
	for i := range x {
		x[i] = float32(r.NormFloat64())
	}
	nb := cols / Block
	w, s := make([]byte, rows*nb*12), make([]byte, rows*nb*2)
	for i := range rows {
		QuantizeQ3(w[i*nb*12:(i+1)*nb*12], s[i*nb*2:(i+1)*nb*2], x[i*cols:(i+1)*cols], nil)
	}
	v := NewVec(cols)
	v.Quantize(randRow(r, cols))
	got := make([]float32, rows)
	RowsQ3(got, w, s, v)
	vals := vecValues(v)
	deq := make([]float32, cols)
	var se, sx float64
	for i := range rows {
		DequantizeQ3(deq, w[i*nb*12:(i+1)*nb*12], s[i*nb*2:(i+1)*nb*2])
		var want float64
		for j := range cols {
			want += float64(deq[j]) * vals[j]
			d := float64(deq[j] - x[i*cols+j])
			se, sx = se+d*d, sx+float64(x[i*cols+j]*x[i*cols+j])
		}
		if math.Abs(float64(got[i])-want) > 1e-3*(1+math.Abs(want)) {
			t.Fatalf("row %d: RowsQ3 %g, the dequantized values' %g", i, got[i], want)
		}
	}
	rel := math.Sqrt(se / sx)
	t.Logf("relative error %.3f", rel)
	if rel > 0.20 {
		t.Errorf("relative error %.3f", rel)
	}
}
