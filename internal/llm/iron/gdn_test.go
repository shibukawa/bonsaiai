package iron

import (
	"math"

	"github.com/shibukawa/bonsaiai/internal/llm/deltarule"
	"math/rand/v2"
	"testing"
	"unsafe"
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

// TestGDNRows checks a pass's rows (rowsRun: tiles, a sweep of a block a token) against the same
// rows a decode step at a time (runRow), over a part's end where the state changes slots.
func TestGDNRows(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	g := &GDN{Heads: 32, KeyHeads: 16, KeyDim: 128, ValueDim: 128, Columns: 8, Conv: 4, Eps: 1e-6, Gate: "sigmoid",
		DtBias: make([]float32, 32), A: make([]float32, 32)}
	for h := range g.A {
		g.A[h], g.DtBias[h] = -float32(0.05+0.5*r.Float64()), float32(r.NormFloat64())
	}
	if err := g.check(); err != nil {
		t.Fatal(err)
	}
	n, seg, H, dv := g.Columns, g.seg(), g.Heads, g.ValueDim
	np := n * seg
	const T, zPitch = 300, 32*128 + 64
	bf := func(n int, s float64) []byte {
		b := make([]byte, 2*n)
		for i := 0; i < n; i++ {
			putBF16(b, i, float32(r.NormFloat64()*s))
		}
		return b
	}
	p, z := bf(T*np, 0.5), bf(T*zPitch, 1)
	taps := make([]float32, g.Conv*np)
	for i := range taps {
		taps[i] = float32(r.NormFloat64() * 0.5)
	}
	st0 := make([]float32, n*g.run())
	for i := range st0 {
		st0[i] = float32(r.NormFloat64() * 0.05)
	}
	// the convolution's rows before: bf16 in each column's pair
	for col := 0; col < n; col++ {
		h := bf(g.pair()*2, 0.5)
		copy(unsafe.Slice((*byte)(unsafe.Pointer(&st0[col*g.run()])), g.pair()*4), h)
	}
	want := append([]float32(nil), st0...)
	wy := make([]byte, 2*T*H*dv)
	for i := 0; i < T; i++ {
		zr := make([]byte, 2*H*dv)
		copy(zr, z[2*i*zPitch:])
		g.runRow(&gdnCall{p: p[2*i*np : 2*(i+1)*np], z: zr, taps: taps, in: want, out: want, y: wy[2*i*H*dv : 2*(i+1)*H*dv]})
	}
	// in two parts: 2 rows into another state (shorter than the window), the rest in place
	var ps gdnPass
	got := make([]float32, len(st0))
	gy := make([]byte, 2*T*H*dv)
	const T1 = 2
	g.rowsRun(&ps, T1, p, z, zPitch, taps, st0, got, gy)
	g.rowsRun(&ps, T-T1, p[2*T1*np:], z[2*T1*zPitch:], zPitch, taps, got, got, gy[2*T1*H*dv:])
	f16 := func(b []byte, i int) float64 {
		return float64(math.Float32frombits((uint32(b[2*i]) | uint32(b[2*i+1])<<8) << 16))
	}
	var worst float64
	differ := 0
	for i := 0; i < T*H*dv; i++ {
		a, b := f16(gy, i), f16(wy, i)
		if a != b {
			differ++
		}
		if d := math.Abs(a - b); d > 2e-2*(1+math.Abs(b)) {
			t.Fatalf("y of row %d, value %d: %g, want %g", i/(H*dv), i%(H*dv), a, b)
		} else if d > worst {
			worst = d
		}
	}
	t.Logf("%d of %d values of y differ", differ, T*H*dv)
	var worstS float64
	for i := range got {
		if i%g.run() >= g.pair() {
			worstS = max(worstS, math.Abs(float64(got[i]-want[i]))/(1e-3+math.Abs(float64(want[i]))))
		}
	}
	t.Logf("worst relative state difference %g", worstS)
	pairF := g.pair()
	for col := 0; col < n; col++ {
		a, b := got[col*g.run():(col+1)*g.run()], want[col*g.run():(col+1)*g.run()]
		ab := unsafe.Slice((*byte)(unsafe.Pointer(&a[0])), pairF*4)
		bb := unsafe.Slice((*byte)(unsafe.Pointer(&b[0])), pairF*4)
		for i := range ab {
			if ab[i] != bb[i] {
				t.Fatalf("column %d: the convolution's rows differ at byte %d", col, i)
			}
		}
		for i := pairF; i < len(a); i++ {
			if d := math.Abs(float64(a[i] - b[i])); d > 1e-3*(1+math.Abs(float64(b[i]))) {
				t.Fatalf("column %d state %d: %g, want %g", col, i, a[i], b[i])
			}
		}
	}
	t.Logf("worst y difference %g", worst)
}

func BenchmarkGDNRowSerial(b *testing.B) {
	g := &GDN{Heads: 32, KeyHeads: 16, KeyDim: 128, ValueDim: 128, Columns: 8, Conv: 4, Eps: 1e-6, Gate: "sigmoid",
		DtBias: make([]float32, 32), A: make([]float32, 32)}
	n, seg := g.Columns, g.seg()
	st := make([]float32, n*g.run())
	c := &gdnCall{p: make([]byte, n*seg*2), z: make([]byte, 32*128*2), taps: make([]float32, 4*n*seg),
		in: st, out: st, y: make([]byte, 32*128*2)}
	for b.Loop() {
		for col := 0; col < n; col++ {
			g.column(c, col)
		}
	}
}
