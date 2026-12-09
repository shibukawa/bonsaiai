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

// mulAdd is mulAddGo, on AVX2 and FMA where the CPU has them.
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
