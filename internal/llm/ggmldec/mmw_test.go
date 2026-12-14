package ggmldec

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
)

// TestLFM3MatMuls multiplies each of the file's matrices of a distinct shape and type by a row
// (and 8 rows) of random activations on HTP0 and on the CPU device.
func TestLFM3MatMuls(t *testing.T) {
	path := os.Getenv("BONSAIAI_TEST_LFM3_GGUF")
	if path == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("no model")
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	seen := map[string]bool{}
	var names []string
	for _, n := range f.Names() {
		tt, _ := f.Lookup(n)
		if len(tt.Shape) != 2 || tt.Shape[1] < 32 {
			continue
		}
		key := fmt.Sprint(tt.Type, tt.Shape)
		if !seen[key] {
			seen[key] = true
			names = append(names, n)
		}
	}
	run := func(dev string, n string, m int, x []float32) []float32 {
		d, _ := l.DeviceByName(dev)
		be, err := l.Open(d)
		if err != nil {
			t.Fatal(err)
		}
		defer l.Close(be)
		wc, wb, w, err := loadTensors(l, be, f, []string{n})
		if err != nil {
			t.Fatal(err)
		}
		defer wc.Free()
		defer l.FreeBuffer(wb)
		c, _ := l.NewCtx(8, 8)
		defer c.Free()
		wt := w[n]
		xt := c.Input(c.New2D(ggml.F32, wt.Ne[0], int64(m)))
		y := c.Output(c.MulMat(wt, xt))
		g := c.Graph(8, y)
		buf, err := c.Alloc(be)
		if err != nil {
			t.Fatal(err)
		}
		defer l.FreeBuffer(buf)
		ggml.Set(l, xt, x)
		if err := l.Compute(be, g); err != nil {
			t.Fatal(err)
		}
		out := make([]float32, wt.Ne[1]*int64(m))
		ggml.Get(l, y, out)
		return out
	}
	r := rand.New(rand.NewPCG(5, 6))
	for _, n := range names {
		tt, _ := f.Lookup(n)
		if os.Getenv("MM_NAME") != "" && n != os.Getenv("MM_NAME") {
			continue
		}
		for _, sc := range []float64{1, 1e-2, 3e-3, 1e-3} {
			for _, m := range []int{1, 8} {
				x := make([]float32, tt.Shape[1]*m)
				for i := range x {
					x[i] = float32(r.NormFloat64() * sc)
				}
				h, c := run("HTP0", n, m, x), run("CPU", n, m, x)
				var num, den float64
				for i := range h {
					d := float64(h[i] - c[i])
					num += d * d
					den += float64(c[i]) * float64(c[i])
				}
				t.Logf("%s %v %v, scale %g, %d rows: relative error %.4f", n, tt.Type, tt.Shape, sc, m, math.Sqrt(num/den))
			}
		}
	}
}
