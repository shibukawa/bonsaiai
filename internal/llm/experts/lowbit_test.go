package experts

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/lowbit"
)

// A layer of internal/lowbit's formats (q2k gate and up, q3k down) against its weights
// dequantized in float64, SiLU's gated unit.
func TestHostRunLowbit(t *testing.T) {
	const E, K = 4, 2
	h := fakeHost(1, E)
	h.act = Act{Kind: ActSiLU}
	H, I := h.shape.Hidden, h.shape.Inter
	r := rand.New(rand.NewPCG(31, 32))
	gf, df := lowbit.Q2, lowbit.Q3
	hl := &hostLayer{gf: &gf, df: &df}
	hl.sz = [4]int{2 * I * gf.RowBytes(H), 0, H * df.RowBytes(I), 0}
	hl.gw, hl.dw = make([]byte, E*hl.sz[0]), make([]byte, E*hl.sz[2])
	enc := func(f lowbit.Format, dst []byte, rows, n int) {
		x := make([]float32, n)
		for i := range rows {
			for j := range x {
				x[j] = float32(r.NormFloat64()) * 0.05
			}
			f.Encode(dst[i*f.RowBytes(n):(i+1)*f.RowBytes(n)], x, nil)
		}
	}
	enc(gf, hl.gw, E*2*I, H)
	enc(df, hl.dw, E*H, I)
	h.layers[0] = hl
	row := make([]float32, max(H, I))
	for _, n := range []int{1, 5, 17} {
		rows, idx, w, out := make([][]float32, n), make([][]int, n), make([][]float32, n), make([][]float32, n)
		for i := range rows {
			rows[i], out[i] = make([]float32, H), make([]float32, H)
			for j := range rows[i] {
				rows[i][j] = float32(r.NormFloat64())
			}
			idx[i], w[i] = r.Perm(E)[:K], []float32{0.6, 0.4}
		}
		if err := h.Run(0, rows, idx, w, out); err != nil {
			t.Fatal(err)
		}
		for i, x := range rows {
			want := make([]float64, H)
			for k, e := range idx[i] {
				act := make([]float64, I)
				for j := range I {
					var gu [2]float64
					for c := range gu {
						rr := e*2*I + 2*j + c
						gf.Dequantize(row[:H], hl.gw[rr*gf.RowBytes(H):(rr+1)*gf.RowBytes(H)])
						for m := range H {
							gu[c] += float64(row[m]) * float64(x[m])
						}
					}
					act[j] = gu[0] / (1 + math.Exp(-gu[0])) * gu[1]
				}
				for c := range H {
					rr := e*H + c
					df.Dequantize(row[:I], hl.dw[rr*df.RowBytes(I):(rr+1)*df.RowBytes(I)])
					var y float64
					for m := range I {
						y += float64(row[m]) * act[m]
					}
					want[c] += float64(w[i][k]) * y
				}
			}
			var dot, na, nb float64
			for c := range H {
				dot += want[c] * float64(out[i][c])
				na += want[c] * want[c]
				nb += float64(out[i][c]) * float64(out[i][c])
			}
			if cos := dot / math.Sqrt(na*nb); cos < 0.999 || math.Abs(math.Sqrt(nb/na)-1) > 0.02 {
				t.Errorf("%d rows, row %d: cos %.6f, norms %.4f %.4f", n, i, cos, math.Sqrt(na), math.Sqrt(nb))
			}
		}
	}
}
