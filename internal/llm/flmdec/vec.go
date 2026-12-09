package flmdec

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
