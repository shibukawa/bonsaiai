package experts

import (
	"fmt"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/mxfp4"
)

// BenchmarkHostPrefillCPU is a prompt's experts of a layer of gpt-oss-20b's shape on the CPU
// (Host.Run of many rows, no Neural Engine): about rows/8 rows an expert, on NEON and on SME
// (mxfp4.SetSME: every matrix of the experts on ZA's tiles; where the CPU has it, M4 and later):
// go test ./internal/llm/experts -run '^$' -bench HostPrefillCPU.
func BenchmarkHostPrefillCPU(b *testing.B) {
	h, r := syntheticHost(b)
	H, E, K := h.shape.Hidden, h.shape.Experts, h.shape.TopK
	for _, n := range []int{64, 128, 512} {
		x, idx, w, out := make([][]float32, n), make([][]int, n), make([][]float32, n), make([][]float32, n)
		for i := range n {
			x[i], out[i] = make([]float32, H), make([]float32, H)
			for j := range x[i] {
				x[i][j] = float32(r.NormFloat64())
			}
			idx[i], w[i] = r.Perm(E)[:K], []float32{0.4, 0.3, 0.2, 0.1}
		}
		for _, path := range []string{"neon", "sme"} {
			b.Run(fmt.Sprintf("rows=%d/%s", n, path), func(b *testing.B) {
				if path == "sme" && !mxfp4.HaveSME() {
					b.Skip("the CPU has no SME (M4 and later)")
				}
				defer mxfp4.SetSME(mxfp4.SetSME(map[string]int{"neon": 0, "sme": 1}[path]))
				for b.Loop() {
					if err := h.Run(0, x, idx, w, out); err != nil {
						b.Fatal(err)
					}
				}
				b.ReportMetric(float64(n)/(b.Elapsed().Seconds()/float64(b.N)), "rows/s")
			})
		}
	}
}
