package milcpu

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// linear of a weight kept as its table (lutWeight) or in fp16 (f16Weight) is linear of the same
// weight in float32, to the bit: the packing differs, not the products.
func TestLinearKeptWeights(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for _, c := range []keptCase{
		{1, 300, 520, 300, 1},   // a table a row, k past one block of sgemm's
		{3, 64, 96, 8, 4},       // a grid of blocks of rows and columns
		{7, 33, 17, 1, 1},       // one table, n not a multiple of the panel
		{1, 3000, 300, 3000, 1}, // rows over several goroutines
		{2, 40, 600, 5, 3},      // blocks of columns across sgemm's blocks
		{12, 50, 70, 10, 2},     // more rows of x than lutRowsMax: sgemm packs the table
		{1, 9, 3, 1, 1},         // k under 4
	} {
		const size = 256
		idx := make([]byte, c.n*c.k)
		for i := range idx {
			idx[i] = byte(r.IntN(size))
		}
		lut := make([]float32, c.gn*c.gk*size)
		for i := range lut {
			lut[i] = r.Float32()*2 - 1
		}
		for _, half := range []bool{false, true} {
			if half {
				// a palette's values, fp16: kept as fp16 panels where the CPU has the kernel
				h := make([]byte, 2*len(lut))
				vecops.F32ToF16(h, lut)
				vecops.F16ToF32(lut, h)
			}
			testLinearKept(t, r, c, size, idx, lut, half)
		}
	}
}

type keptCase struct{ m, n, k, gn, gk int }

// testLinearKept is TestLinearKeptWeights's case c: its weights' indices idx and tables lut
// (half: every value an fp16).
func testLinearKept(t *testing.T, r *rand.Rand, c keptCase, size int, idx []byte, lut []float32, half bool) {
	t.Helper()
	x := &value{shape: []int{c.m, c.k}, f: make([]float32, c.m*c.k)}
	for i := range x.f {
		x.f[i] = r.Float32()*2 - 1
	}
	dense, err := lutToDense(&value{shape: []int{c.n, c.k}, q: idx}, &value{shape: []int{c.gn, c.gk, size, 1}, f: lut})
	if err != nil {
		t.Fatal(err)
	}
	bias := &value{shape: []int{c.n}, f: make([]float32, c.n)}
	for i := range bias.f {
		bias.f[i] = r.Float32()*2 - 1
	}
	want, err := linear(x, dense, bias)
	if err != nil {
		t.Fatal(err)
	}
	w, err := newLUTWeight(&value{shape: []int{c.n, c.k}, q: slices.Clone(idx)}, &value{shape: []int{c.gn, c.gk, size, 1}, f: slices.Clone(lut)})
	if err != nil {
		t.Fatal(err)
	}
	if panels := w.lut.panels != nil; panels != (half && vecops.HaveF16Panel) {
		t.Fatalf("%+v (fp16 table %v): panels %v", c, half, panels)
	}
	got, err := linear(x, w, bias)
	if err != nil || !slices.Equal(got.f, want.f) {
		t.Fatalf("%+v (fp16 table %v): the table's linear differs (%v)", c, half, err)
	}
	// fp16: the dense weight rounded to fp16, then the same products
	h := make([]byte, 2*len(dense.f))
	vecops.F32ToF16(h, dense.f)
	vecops.F16ToF32(dense.f, h)
	want, _ = linear(x, dense, nil)
	got, err = linear(x, &value{shape: []int{c.n, c.k}, f16: &f16Weight{n: c.n, k: c.k, h: h}}, nil)
	if err != nil || !slices.Equal(got.f, want.f) {
		t.Fatalf("%+v: the fp16 linear differs (%v)", c, err)
	}
}

// matmul by a constant y of fp16 values through its panels (constMatmul) is matmul, to the bit.
func TestConstMatmul(t *testing.T) {
	if !vecops.HaveF16Panel {
		t.Skip("no AVX2, F16C and FMA")
	}
	r := rand.New(rand.NewPCG(3, 4))
	for _, c := range []struct {
		xs, ys []int
	}{
		{[]int{1, 12, 1, 600}, []int{12, 600, 70}}, // a head per batch element, k past sgemm's KC
		{[]int{3, 5, 33}, []int{33, 31}},           // y unbatched, n under a panel
		{[]int{2, 32, 9}, []int{2, 9, 100}},        // panelRowsMax rows
	} {
		rnd := func(shape []int, half bool) *value {
			v := &value{shape: shape, f: make([]float32, numel(shape))}
			for i := range v.f {
				v.f[i] = r.Float32()*2 - 1
			}
			if half {
				h := make([]byte, 2*len(v.f))
				vecops.F32ToF16(h, v.f)
				vecops.F16ToF32(v.f, h)
			}
			return v
		}
		x, y := rnd(c.xs, false), rnd(c.ys, true)
		want, err := matmul(x, y, false, false)
		if err != nil {
			t.Fatal(err)
		}
		var p Program
		got, ok := p.constMatmul(x, y)
		if !ok {
			t.Fatalf("%v x %v: not taken", c.xs, c.ys)
		}
		if !slices.Equal(got.shape, want.shape) || !slices.Equal(got.f, want.f) {
			t.Fatalf("%v x %v: differs from matmul", c.xs, c.ys)
		}
	}
}
