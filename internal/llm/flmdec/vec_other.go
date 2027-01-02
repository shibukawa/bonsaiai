//go:build !amd64

package flmdec

func PackBF16(dst []uint16, src []float32) { PackBF16Go(dst, src) }

func mulAdd(dst, a, b []float32) { mulAddGo(dst, a, b) }

func Dot(a, b []float32) float32 { return dot(a, b) }

func mulScale(dst, a, b []float32, r float32) {
	for i := range dst {
		dst[i] = a[i] * b[i] * r
	}
}

func MulAdd(dst, a, b []float32) { mulAddGo(dst, a, b) }

func DotBF16(a, b []uint16) float32 { return dotBF16Go(a, b[:len(a)]) }

func AxpyBF16(dst []float32, a float32, x []uint16) { axpyBF16Go(dst, a, x[:len(dst)]) }

func scanRow(S, B, C []float32, dA, dx float32) float32 {
	var acc float32
	for i := range S {
		S[i] = S[i]*dA + dx*B[i]
		acc += S[i] * C[i]
	}
	return acc
}
