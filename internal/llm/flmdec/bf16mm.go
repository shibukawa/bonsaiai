package flmdec

import (
	"math"
	"runtime"
	"sync"
	"unsafe"
)

// A product of bf16 matrices into float32 (the prompt's attention): C (m x n) += A B, A m rows of
// k bf16 values, B given as panels of 32 columns (BF16Panels), the products in float32. On
// AVX512-BF16 the kernel is 8 rows x 32 columns of VDPBF16PS (kernelBF16), else the same sums in Go.

// bfMR and bfNR are the kernel's rows and columns.
const bfMR, bfNR = 8, 32

// BF16Panels is B (k x n) packed for the kernel: panel q holds columns 32 q .. 32 q + 31 as
// [pair p][column j] uint32, the low half B[2p][j], the high B[2p+1][j] (zeros past n and k).
type BF16Panels struct {
	K, N, KP int // k's pairs: KP = ceil(K / 2)
	P        []uint32
}

func (b *BF16Panels) panels() int { return (b.N + bfNR - 1) / bfNR }

// panel is panel q's pairs p0 ..
func (b *BF16Panels) panel(q, p0 int) []uint32 { return b.P[(q*b.KP+p0)*bfNR:] }

func newPanels(k, n int) *BF16Panels {
	b := &BF16Panels{K: k, N: n, KP: (k + 1) / 2}
	b.P = make([]uint32, b.panels()*b.KP*bfNR)
	return b
}

// PanelsOfRowsT packs B = Xᵀ, X n rows of k values at x[j*ld + off ..] (float32, rounded to bf16):
// the keys of a product of queries by keys.
func PanelsOfRowsT(x []float32, n, k, ld, off int) *BF16Panels {
	b := newPanels(k, n)
	parallelRows(b.panels(), 0, func(q int, _ []float32) {
		for j := 0; j < bfNR && 32*q+j < n; j++ {
			row := x[(32*q+j)*ld+off:]
			for p := 0; p < b.KP; p++ {
				lo := uint32(bf16(row[2*p]))
				var hi uint32
				if 2*p+1 < k {
					hi = uint32(bf16(row[2*p+1]))
				}
				b.P[(q*b.KP+p)*bfNR+j] = lo | hi<<16
			}
		}
	})
	return b
}

// PanelsOfRows packs B itself, k rows of n values at x[r*ld + off ..] (float32, rounded to bf16):
// the values of a product of weights by values.
func PanelsOfRows(x []float32, k, n, ld, off int) *BF16Panels {
	b := newPanels(k, n)
	parallelRows(b.KP, 0, func(p int, _ []float32) {
		r0 := x[(2*p)*ld+off:]
		var r1 []float32
		if 2*p+1 < k {
			r1 = x[(2*p+1)*ld+off:]
		}
		for j := 0; j < n; j++ {
			v := uint32(bf16(r0[j]))
			if r1 != nil {
				v |= uint32(bf16(r1[j])) << 16
			}
			b.P[((j/bfNR)*b.KP+p)*bfNR+j%bfNR] = v
		}
	})
	return b
}

// MulBF16 adds A B to C: A m rows of k (float32, lda, rounded to bf16 here: k at most b.K), C m
// rows of b.N (ldc; ldc >= the panels' columns, 32 a panel: C's padding columns are written).
// Over the CPUs by blocks of 8 rows.
func MulBF16(m, k int, a []float32, lda int, b *BF16Panels, c []float32, ldc int) {
	MulBF16Cols(m, k, a, lda, b, b.N, c, ldc)
}

// MulBF16Cols is MulBF16 over B's first cols columns alone (the panels that hold them).
func MulBF16Cols(m, k int, a []float32, lda int, b *BF16Panels, cols int, c []float32, ldc int) {
	np := min(b.panels(), (cols+bfNR-1)/bfNR)
	kp := (k + 1) / 2
	blocks := (m + bfMR - 1) / bfMR
	const kc = 256 // pairs a chunk of B: a chunk of the 4 value panels stays in the L2
	workers := min(runtime.NumCPU(), blocks)
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			pa := make([]uint32, kp*bfMR)
			rb := make([]uint16, 2*kp) // a row in bf16 (its pairs as uint32)
			tile := make([]float32, bfMR*bfNR)
			for blk := w; blk < blocks; blk += workers {
				r0 := blk * bfMR
				rows := min(bfMR, m-r0)
				if rows < bfMR {
					clear(pa)
				}
				for i := 0; i < rows; i++ {
					PackBF16(rb[:k], a[(r0+i)*lda:(r0+i)*lda+k])
					if k%2 == 1 {
						rb[k] = 0
					}
					pr := u32s(rb)
					for p, v := range pr {
						pa[p*bfMR+i] = v
					}
				}
				for p0 := 0; p0 < kp; p0 += kc {
					n := min(kc, kp-p0)
					for q := 0; q < np; q++ {
						if rows == bfMR {
							bfKernel(pa[p0*bfMR:], b.panel(q, p0), c[r0*ldc+q*bfNR:], n, ldc)
							continue
						}
						clear(tile)
						bfKernel(pa[p0*bfMR:], b.panel(q, p0), tile, n, bfNR)
						for i := 0; i < rows; i++ {
							for j := 0; j < bfNR; j++ {
								c[(r0+i)*ldc+q*bfNR+j] += tile[i*bfNR+j]
							}
						}
					}
				}
			}
		}(w)
	}
	wg.Wait()
}

// u32s is b's pairs as uint32 (little endian: the low half the even value).
func u32s(b []uint16) []uint32 { return unsafe.Slice((*uint32)(unsafe.Pointer(&b[0])), len(b)/2) }

// bfKernelGo is kernelBF16 in Go.
func bfKernelGo(a, b []uint32, c []float32, kp, ldc int) {
	f := func(u uint32) float32 { return math.Float32frombits(u << 16) }
	for i := 0; i < bfMR; i++ {
		for j := 0; j < bfNR; j++ {
			var s float32
			for p := 0; p < kp; p++ {
				x, y := a[p*bfMR+i], b[p*bfNR+j]
				s += f(x&0xFFFF)*f(y&0xFFFF) + f(x>>16)*f(y>>16)
			}
			c[i*ldc+j] += s
		}
	}
}
