package flmdec

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestMulBF16 checks the bf16 product (the kernel and its Go form) against float64 sums of the
// same bf16-rounded values: the queries by keys' form (PanelsOfRowsT) and the weights by values'
// (PanelsOfRows), odd sizes included.
func TestMulBF16(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for _, sz := range [][3]int{{16, 128, 100}, {13, 37, 45}, {64, 600, 128}, {8, 2, 32}} {
		m, k, n := sz[0], sz[1], sz[2]
		a, x := make([]float32, m*k), make([]float32, n*k)
		for i := range a {
			a[i] = float32(r.NormFloat64())
		}
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		want := func(bt bool) []float64 {
			w := make([]float64, m*n)
			for i := 0; i < m; i++ {
				for j := 0; j < n; j++ {
					var s float64
					for p := 0; p < k; p++ {
						bv := x[j*k+p] // Xᵀ: B[p][j] = X[j][p]
						if !bt {
							bv = x[p*n+j]
						}
						s += float64(roundBF16(a[i*k+p])) * float64(roundBF16(bv))
					}
					w[i*n+j] = s
				}
			}
			return w
		}
		ldc := (n + 31) / 32 * 32
		for _, bt := range []bool{true, false} {
			var b *BF16Panels
			if bt {
				b = PanelsOfRowsT(x, n, k, k, 0)
			} else {
				b = PanelsOfRows(x, k, n, n, 0)
			}
			c := make([]float32, m*ldc)
			MulBF16(m, k, a, k, b, c, ldc)
			w := want(bt)
			for i := 0; i < m; i++ {
				for j := 0; j < n; j++ {
					if d := math.Abs(float64(c[i*ldc+j]) - w[i*n+j]); d > 1e-3*math.Sqrt(float64(k)) {
						t.Fatalf("%v transposed %v: C[%d][%d] %v, want %v", sz, bt, i, j, c[i*ldc+j], w[i*n+j])
					}
				}
			}
		}
	}
}

func BenchmarkMulBF16(b *testing.B) {
	m, k, n := 1024, 128, 4096
	a, x := make([]float32, m*k), make([]float32, n*k)
	for i := range a {
		a[i] = float32(i%13) / 13
	}
	for i := range x {
		x[i] = float32(i%7) / 7
	}
	p := PanelsOfRowsT(x, n, k, k, 0)
	c := make([]float32, m*n)
	b.SetBytes(int64(2 * m * k * n)) // flops ("MB/s": MFLOP/s)
	for i := 0; i < b.N; i++ {
		MulBF16(m, k, a, k, p, c, n)
	}
}
