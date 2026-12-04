package mxfp4

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// The SME path gives Dot's values (but for the order of the float32 sums): the packing with the
// Go tile on any CPU, the ZA kernel where the CPU has SME.
func TestRunSME(t *testing.T) {
	kernels := map[string]smeKernel{"go": smeTileGo}
	if haveSME {
		kernels["sme"] = smeTileKernel
	}
	r := rand.New(rand.NewPCG(5, 6))
	for name, kern := range kernels {
		for _, tc := range []struct{ rows, nb, vecs int }{{70, 90, 1}, {32, 2, 5}, {71, 90, 33}, {5, 3, 40}, {96, 90, 64}} {
			w, e := randomRow(r, tc.rows*tc.nb)
			vs := make([]*Vec, tc.vecs)
			out := make([][]float32, tc.vecs)
			x := make([]float32, tc.nb*Block)
			for k := range vs {
				for i := range x {
					x[i] = float32(r.NormFloat64())
				}
				vs[k] = NewVec(len(x))
				vs[k].Quantize(x)
				out[k] = make([]float32, tc.rows)
			}
			if rest := splitSME([]Job{{Out: out, W: w, E: e, V: vs}}, 1, kern); len(rest) != 0 {
				t.Fatalf("%s: %d jobs left", name, len(rest))
			}
			row := make([]float32, tc.nb*Block)
			for rr := range tc.rows {
				rw, re := w[rr*tc.nb*16:(rr+1)*tc.nb*16], e[rr*tc.nb:(rr+1)*tc.nb]
				Dequantize(row, rw, re)
				for k, v := range vs {
					var abs float64 // the size of the sum's terms, for the float32 rounding
					for b := range tc.nb {
						for j := range Block / 2 {
							abs += math.Abs(float64(row[b*Block+2*j]) * float64(v.Q[b*Block+j]) * float64(v.S[b]))
							abs += math.Abs(float64(row[b*Block+2*j+1]) * float64(v.Q[b*Block+16+j]) * float64(v.S[b]))
						}
					}
					want := dotGo(rw, re, v)
					if got := out[k][rr]; math.Abs(float64(got-want)) > 1e-5*abs+1e-6 {
						t.Fatalf("%s %+v: row %d vector %d: %g, want %g", name, tc, rr, k, got, want)
					}
				}
			}
		}
	}
}

// BenchmarkRunPrompt is a prompt's products with an expert's gate_up of gpt-oss-20b (5760 rows of
// 2880) for vectors (rows of the prompt that chose it) on NEON and on SME (where the CPU has it):
// go test ./internal/mxfp4 -run '^$' -bench RunPrompt.
func BenchmarkRunPrompt(b *testing.B) {
	const rows, nb = 5760, 2880 / Block
	r := rand.New(rand.NewPCG(7, 8))
	w, e := randomRow(r, rows*nb)
	for _, vecs := range []int{8, 16, 32, 64, 128} {
		vs := make([]*Vec, vecs)
		out := make([][]float32, vecs)
		x := make([]float32, nb*Block)
		for k := range vs {
			for i := range x {
				x[i] = float32(r.NormFloat64())
			}
			vs[k] = NewVec(len(x))
			vs[k].Quantize(x)
			out[k] = make([]float32, rows)
		}
		for _, path := range []string{"neon", "sme"} {
			b.Run(fmt.Sprintf("vecs=%d/%s", vecs, path), func(b *testing.B) {
				if path == "sme" && !haveSME {
					b.Skip("the CPU has no SME (M4 and later)")
				}
				defer SetSME(SetSME(map[string]int{"neon": 0, "sme": 1}[path]))
				b.SetBytes(int64(rows * nb * 17))
				for b.Loop() {
					Run(Job{Out: out, W: w, E: e, V: vs})
				}
				b.ReportMetric(float64(rows)*float64(nb*Block)*float64(vecs)*2/(b.Elapsed().Seconds()/float64(b.N))/1e9, "GFLOP/s")
			})
		}
	}
}

// BenchmarkPackRows is the SME path's work besides the tiles: decoding a tile's 32 rows of 2880 to
// float32 in the order of k (on one core; a gate_up of 5760 rows takes 180 of them).
func BenchmarkPackRows(b *testing.B) {
	const nb = 2880 / Block
	w, e := randomRow(rand.New(rand.NewPCG(9, 10)), smeTile*nb)
	a := make([]float32, nb*Block*smeTile)
	b.SetBytes(int64(smeTile * nb * 17))
	for b.Loop() {
		packRows(a, w, e, nb, smeTile)
	}
}
