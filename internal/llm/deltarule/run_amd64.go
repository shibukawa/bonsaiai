package deltarule

import "golang.org/x/sys/cpu"

var haveAVX512 = cpu.X86.HasAVX512F

//go:noescape
func runAVX512(blk, k, q, v *float32, vBytes int, alpha, beta, kq, ab, y *float32, yBytes, T, dk int)

//go:noescape
func dotsAVX512(blk, k, q, ab *float32, dk int)

// Dots is DotsGo, on AVX-512 where the CPU has it (rows in fours).
func Dots(blk, k, q []float32, ab *[2 * Slice]float32) {
	dk := len(k)
	if !haveAVX512 || dk == 0 || dk%4 != 0 {
		DotsGo(blk, k, q, ab)
		return
	}
	_, _ = blk[dk*Slice-1], q[dk-1]
	dotsAVX512(&blk[0], &k[0], &q[0], &ab[0], dk)
}

// Run is RunGo, on AVX-512 where the CPU has it (rows in fours): a register a row, four rows a
// step with sums of their own.
func Run(blk []float32, dk int, k, q, v []float32, vStride int, alpha, beta, kq []float32, ab *[2 * Slice]float32, y []float32, yStride, T int) {
	if !haveAVX512 || T <= 0 || dk == 0 || dk%4 != 0 {
		RunGo(blk, dk, k, q, v, vStride, alpha, beta, kq, ab, y, yStride, T)
		return
	}
	_, _, _ = blk[dk*Slice-1], k[(T+1)*dk-1], q[(T+1)*dk-1]
	_, _ = v[(T-1)*vStride+Slice-1], y[(T-1)*yStride+Slice-1]
	_, _, _ = alpha[T-1], beta[T-1], kq[T-1]
	runAVX512(&blk[0], &k[0], &q[0], &v[0], 4*vStride, &alpha[0], &beta[0], &kq[0], &ab[0], &y[0], 4*yStride, T, dk)
}
