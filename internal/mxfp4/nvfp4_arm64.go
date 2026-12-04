package mxfp4

//go:noescape
func mvNVNEON(w, s *byte, q *int8, vs *float32, nb, rows int, lut *int8, out *float32)

// rowsNVKernel is RowsNV's rows before the tensor's factor, in one call: false when a row's blocks
// are not a multiple of 4 (the kernel takes them by 4).
func rowsNVKernel(out []float32, w, s []byte, v *Vec) bool {
	nb := len(s) / 2 / len(out)
	if nb == 0 || nb%4 != 0 {
		return false
	}
	// the vector's scales each twice, as the rows' scales (a block's halves'): read as they are
	var buf [256]float32
	vs := buf[:]
	if 2*nb > len(buf) {
		vs = make([]float32, 2*nb)
	}
	for b, x := range v.S[:nb] {
		vs[2*b], vs[2*b+1] = x, x
	}
	mvNVNEON(&w[0], &s[0], &v.Q[0], &vs[0], nb, len(out), &doubled[0], &out[0])
	for r := range out {
		out[r] *= 128 // the scales were over 256, the values doubled
	}
	return true
}

//go:noescape
func mvQ8NEON(w, s *byte, q *int8, vs *float32, nb, rows int, out *float32)

// rowsQ8Kernel is RowsQ8 in one call: false when a row's blocks are not a multiple of 4.
func rowsQ8Kernel(out []float32, w, s []byte, v *Vec) bool {
	nb := len(s) / 2 / len(out)
	if nb == 0 || nb%4 != 0 {
		return false
	}
	mvQ8NEON(&w[0], &s[0], &v.Q[0], &v.S[0], nb, len(out), &out[0])
	return true
}
