package flmdec

import "golang.org/x/sys/cpu"

var haveAVX2 = cpu.X86.HasAVX2 && cpu.X86.HasFMA

//go:noescape
func packBF16AVX2(dst *uint16, src *float32, n int)

//go:noescape
func mulAddAVX2(dst, a, b *float32, n int)

// PackBF16 is PackBF16Go, on AVX2 where the CPU has it: a prompt's pass rounds every row it
// gives the NPU (2 M values a gated residual of 256 tokens).
func PackBF16(dst []uint16, src []float32) {
	n := 0
	if haveAVX2 {
		if n = len(src) &^ 15; n > 0 {
			_ = dst[n-1]
			packBF16AVX2(&dst[0], &src[0], n)
		}
	}
	PackBF16Go(dst[n:len(src)], src[n:])
}

// MulAdd adds a b (by element) to dst, on AVX2 and FMA where the CPU has them.
func MulAdd(dst, a, b []float32) { mulAdd(dst, a, b) }

func mulAdd(dst, a, b []float32) {
	n := 0
	if haveAVX2 {
		if n = len(dst) &^ 7; n > 0 {
			_, _ = a[n-1], b[n-1]
			mulAddAVX2(&dst[0], &a[0], &b[0], n)
		}
	}
	mulAddGo(dst[n:], a[n:len(dst)], b[n:len(dst)])
}

//go:noescape
func dotAVX2(a, b *float32, n int) float32

//go:noescape
func mulScaleAVX2(dst, a, b *float32, r float32, n int)

// Dot is the sum of a b, on AVX2 and FMA where the CPU has them (in another order than a loop's).
func Dot(a, b []float32) float32 {
	n := 0
	var s float32
	if haveAVX2 {
		if n = len(a) &^ 31; n > 0 {
			_ = b[n-1]
			s = dotAVX2(&a[0], &b[0], n)
		}
	}
	for i := n; i < len(a); i++ {
		s += a[i] * b[i]
	}
	return s
}

// mulScale writes a b r (by element) into dst.
func mulScale(dst, a, b []float32, r float32) {
	n := 0
	if haveAVX2 {
		if n = len(dst) &^ 7; n > 0 {
			_, _ = a[n-1], b[n-1]
			mulScaleAVX2(&dst[0], &a[0], &b[0], r, n)
		}
	}
	for i := n; i < len(dst); i++ {
		dst[i] = a[i] * b[i] * r
	}
}

var haveBF16 = cpu.X86.HasAVX512F && cpu.X86.HasAVX512BF16

//go:noescape
func dotBF16AVX512(a, b *uint16, n int) float32

//go:noescape
func axpyBF16AVX2(dst *float32, a float32, x *uint16, n int)

// DotBF16 is the sum of a b of bf16 values, by the CPU's bf16 products where it has them
// (AVX512-BF16: the rows are read as they are kept, half a float32 row's memory).
func DotBF16(a, b []uint16) float32 {
	n := 0
	var s float32
	if haveBF16 {
		if n = len(a) &^ 63; n > 0 {
			_ = b[n-1]
			s = dotBF16AVX512(&a[0], &b[0], n)
		}
	}
	return s + dotBF16Go(a[n:], b[n:len(a)])
}

// AxpyBF16 adds a x to dst, x bf16 values.
func AxpyBF16(dst []float32, a float32, x []uint16) {
	n := 0
	if haveAVX2 {
		if n = len(dst) &^ 15; n > 0 {
			_ = x[n-1]
			axpyBF16AVX2(&dst[0], a, &x[0], n)
		}
	}
	axpyBF16Go(dst[n:], a, x[n:len(dst)])
}

//go:noescape
func scanRowAVX2(S, B, C *float32, n int, dA, dx float32) float32

// scanRow is a Mamba-2 state row's step: S = S dA + dx B; the sum of S C.
func scanRow(S, B, C []float32, dA, dx float32) float32 {
	n := 0
	var acc float32
	if haveAVX2 {
		if n = len(S) &^ 15; n > 0 {
			_, _ = B[n-1], C[n-1]
			acc = scanRowAVX2(&S[0], &B[0], &C[0], n, dA, dx)
		}
	}
	for i := n; i < len(S); i++ {
		S[i] = S[i]*dA + dx*B[i]
		acc += S[i] * C[i]
	}
	return acc
}
