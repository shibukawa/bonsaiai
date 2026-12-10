package flmdec

import "math"

// PackBF16Go writes src rounded to bf16 (to nearest, ties to even: bf16's) into dst.
func PackBF16Go(dst []uint16, src []float32) {
	for i, v := range src {
		dst[i] = bf16(v)
	}
}

// mulAddGo adds a b (by element) to dst.
func mulAddGo(dst, a, b []float32) {
	for i := range dst {
		dst[i] += a[i] * b[i]
	}
}

func bf16Float(b uint16) float32 { return math.Float32frombits(uint32(b) << 16) }

// dotBF16Go is the sum of a b of bf16 values.
func dotBF16Go(a, b []uint16) float32 {
	var s float32
	for i := range a {
		s += bf16Float(a[i]) * bf16Float(b[i])
	}
	return s
}

// axpyBF16Go adds a x to dst, x bf16 values.
func axpyBF16Go(dst []float32, a float32, x []uint16) {
	for i := range dst {
		dst[i] += a * bf16Float(x[i])
	}
}
