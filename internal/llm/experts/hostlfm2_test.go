package experts

import (
	"math/rand/v2"
	"testing"
	"time"
)

// TestHostTimeLFM2 times the host's experts of LFM2-8B-A1B's shape (22 layers of 32 experts of
// 2048 x 1792, 4 a row, SwiGLU) in MXFP4 on random weights in the heap: a generated token (one
// row) and a prompt's call of 128 rows, every layer. On a Snapdragon X2 Plus (2026-12-03) a token
// took 8.2-8.7 ms (0.37-0.39 ms a layer), 128 rows 21-27 ms a layer (docs/design/qualcomm.md).
func TestHostTimeLFM2(t *testing.T) {
	if testing.Short() {
		t.Skip("about 8 GB of random experts")
	}
	sh := Shape{Hidden: 2048, Inter: 1792, Experts: 32, TopK: 4}
	E, H, I := sh.Experts, sh.Hidden, sh.Inter
	r := rand.New(rand.NewPCG(11, 12))
	const L = 22
	fill := func(n int, scales bool) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(r.Uint32())
			if scales {
				b[i] = 118 + b[i]%8
			}
		}
		return b
	}
	h := &Host{shape: sh, act: Act{Kind: ActSiLU}, layers: map[int]*hostLayer{}}
	for l := 0; l < L; l++ {
		h.layers[l] = &hostLayer{gw: fill(E*2*I*H/2, false), ge: fill(E*2*I*H/32, true), dw: fill(E*H*I/2, false), de: fill(E*H*I/32, true),
			gb: make([]float32, E*2*I), db: make([]float32, E*H)}
	}
	for _, rows := range []int{1, 128} {
		x := make([][]float32, rows)
		out := make([][]float32, rows)
		w := make([][]float32, rows)
		for i := range x {
			x[i] = make([]float32, H)
			for j := range x[i] {
				x[i][j] = float32(r.NormFloat64())
			}
			out[i] = make([]float32, H)
			w[i] = []float32{0.4, 0.3, 0.2, 0.1}
		}
		for pass := 0; pass < 3; pass++ {
			start := time.Now()
			const tokens = 10
			for range tokens {
				for l := 0; l < L; l++ {
					idx := make([][]int, rows)
					for i := range idx {
						idx[i] = r.Perm(32)[:4]
					}
					if err := h.Run(l, x, idx, w, out); err != nil {
						t.Fatal(err)
					}
				}
			}
			per := time.Since(start) / tokens
			t.Logf("rows %d pass %d: %v a call of all %d layers, %v a layer", rows, pass, per, L, per/L)
		}
	}
}
