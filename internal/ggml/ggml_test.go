package ggml

import (
	"math"
	"math/rand/v2"
	"os"
	"testing"
	"time"
)

func TestF16RoundTrip(t *testing.T) {
	for _, f := range []float32{0, 1, -2.5, 65504, 6.1035156e-05, 5.9604645e-08, 0.1, -1234.5} {
		if g := F16ToF32(F32ToF16(f)); math.Abs(float64(g-f)) > math.Abs(float64(f))*1e-3 {
			t.Errorf("%v -> %v", f, g)
		}
	}
}

func TestQuantizeQ4_0(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	x := make([]float32, 32*64)
	for i := range x {
		x[i] = float32(r.NormFloat64())
	}
	y := DequantizeQ4_0(QuantizeQ4_0(x))
	if e := relErr(y, x); e > 0.12 {
		t.Fatalf("Q4_0 relative error %.3f", e)
	}
}

// TestQuantizeQ4_0Grid: blocks of values on q4_0's grid, half of them with their largest at 7*d
// (which ggml's reference puts on another grid), come back exactly; others no worse than it.
func TestQuantizeQ4_0Grid(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	x := make([]float32, 32*256)
	for b := range len(x) / 32 {
		d := F16ToF32(F32ToF16(float32(r.Float64()*0.05 + 0.001)))
		for j := range 32 {
			x[b*32+j] = float32(r.IntN(16)-8) * d
		}
		top := float32(-8)
		if b%2 == 1 {
			top = 7
		}
		x[b*32+r.IntN(32)] = top * d
		if b%2 == 1 {
			for j := range 32 { // no -8 where 7 is the largest
				if x[b*32+j] == -8*d {
					x[b*32+j] = -7 * d
				}
			}
		}
	}
	q := make([]byte, len(x)/32*BlockQ4_0)
	if e := QuantizeQ4_0Grid(x, q); e != 0 {
		t.Errorf("squared error %g on the grid", e)
	}
	if y := DequantizeQ4_0(q); relErr(y, x) != 0 {
		t.Errorf("relative error %g", relErr(y, x))
	}
	if relErr(DequantizeQ4_0(QuantizeQ4_0(x)), x) == 0 {
		t.Errorf("ggml's reference came back exactly too: the test's 7*d blocks are not")
	}
	for i := range x {
		x[i] = float32(r.NormFloat64())
	}
	QuantizeQ4_0Grid(x, q)
	if g, ref := relErr(DequantizeQ4_0(q), x), relErr(DequantizeQ4_0(QuantizeQ4_0(x)), x); g > ref*1.0001 {
		t.Errorf("off the grid: %.4f against the reference's %.4f", g, ref)
	}
}

// hexagon opens the first device of the Hexagon backend, or skips without the libraries:
// EnvDir's, or with BONSAIAI_TEST_GGML_BUNDLE=1 those appended to the test's binary
// (go test -c, then go run ./tools/ggml/bundle -append on it).
func hexagon(t *testing.T) (*Lib, Backend) {
	t.Helper()
	if os.Getenv(EnvDir) == "" && os.Getenv("BONSAIAI_TEST_GGML_BUNDLE") == "" {
		t.Skipf("%s not set", EnvDir)
	}
	l, err := Load("")
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range l.Devices() {
		t.Logf("device %s: %s", l.DeviceName(d), l.DeviceDescription(d))
	}
	d, err := l.DeviceByName("HTP0")
	if err != nil {
		t.Fatal(err)
	}
	b, err := l.Open(d)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { l.Close(b) })
	t.Logf("backend %s", l.BackendName(b))
	return l, b
}

// mulMat runs W (Q4_0, n rows of k) times X (m rows of k) on the backend, reps times, and
// returns the result (m rows of n) and the best time.
func mulMat(t *testing.T, l *Lib, b Backend, wq []byte, x []float32, k, n, m, reps int) ([]float32, time.Duration) {
	t.Helper()
	c, err := l.NewContext(8, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Free(c)
	w := l.NewTensor2D(c, Q4_0, int64(k), int64(n))
	xt := l.NewTensor2D(c, F32, int64(k), int64(m))
	y := l.MulMat(c, w, xt)
	g := l.NewGraph(c, y)
	buf, err := l.Alloc(c, b)
	if err != nil {
		t.Fatal(err)
	}
	defer l.FreeBuffer(buf)
	Set(l, w, wq)
	Set(l, xt, x)
	// the mean time to the result read back, over reps after one warm-up: the Hexagon backend's
	// compute and synchronize return before the DSP is done (reading the output waits for it),
	// and Go's clock on Windows moves at the timer's tick, so single calls read as 0
	out := make([]float32, n*m)
	run := func() {
		if err := l.Compute(b, g); err != nil {
			t.Fatal(err)
		}
		Get(l, y, out)
	}
	run()
	t0 := time.Now()
	for range reps {
		run()
	}
	best := time.Since(t0) / time.Duration(reps)
	return out, best
}

func TestMulMatQ4_0Hexagon(t *testing.T) {
	l, b := hexagon(t)
	const k, n = 2560, 512
	r := rand.New(rand.NewPCG(3, 4))
	wf := make([]float32, k*n)
	for i := range wf {
		wf[i] = float32(r.NormFloat64()) * 0.02
	}
	wq := QuantizeQ4_0(wf)
	wd := DequantizeQ4_0(wq)
	for _, m := range []int{1, 4, 64, 512} {
		x := make([]float32, k*m)
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		got, dt := mulMat(t, l, b, wq, x, k, n, m, 20)
		ref := make([]float32, n*m)
		for i := range m {
			for j := range n {
				var s float64
				for p := range k {
					s += float64(wd[j*k+p]) * float64(x[i*k+p])
				}
				ref[i*n+j] = float32(s)
			}
		}
		e := relErr(got, ref)
		t.Logf("m=%d: relative error %.4f, %v", m, e, dt)
		if e > 0.02 {
			t.Errorf("m=%d: relative error %.4f", m, e)
		}
	}
}

// TestMulMatQ4_0Speed times one of FrogNano's MLP matrices (2560 -> 9216) over a prompt's rows.
func TestMulMatQ4_0Speed(t *testing.T) {
	l, b := hexagon(t)
	const k, n = 2560, 9216
	r := rand.New(rand.NewPCG(5, 6))
	wf := make([]float32, k*n)
	for i := range wf {
		wf[i] = float32(r.NormFloat64()) * 0.02
	}
	wq := QuantizeQ4_0(wf)
	for _, m := range []int{1, 1024, 2048} {
		x := make([]float32, k*m)
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		_, dt := mulMat(t, l, b, wq, x, k, n, m, 50)
		ops := 2 * float64(k) * float64(n) * float64(m)
		t.Logf("m=%d: %v, %.2f TOPS, weights %.1f GB/s", m, dt, ops/dt.Seconds()/1e12, float64(len(wq))/dt.Seconds()/1e9)
	}
}

func relErr(got, ref []float32) float64 {
	var d, s float64
	for i := range ref {
		e := float64(got[i] - ref[i])
		d += e * e
		s += float64(ref[i]) * float64(ref[i])
	}
	return math.Sqrt(d / s)
}
