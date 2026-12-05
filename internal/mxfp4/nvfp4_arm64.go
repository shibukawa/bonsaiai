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

//go:noescape
func mmNV28NEON(w0, w1, s0, s1 *byte, q *[4]*int8, sv *[4]*float32, nb int, lut *int8, out *[16]float32)

// mmNV28Kernel is mm28Kernel for NVFP4 (RunNV): two rows w (the second after the first) and their
// scales s with four pairs of vectors, times the tensor's factor g. False when a row's blocks are
// odd (the kernel takes them in pairs).
func mmNV28Kernel(w, s []byte, p *[4]pairVec, g float32, out *[16]float32) bool {
	nb := len(s) / 4
	if nb == 0 || nb%2 != 0 {
		return false
	}
	q := [4]*int8{&p[0].Q[0], &p[1].Q[0], &p[2].Q[0], &p[3].Q[0]}
	sv := [4]*float32{&p[0].S[0], &p[1].S[0], &p[2].S[0], &p[3].S[0]}
	mmNV28NEON(&w[0], &w[16*nb], &s[0], &s[2*nb], &q, &sv, nb, &doubled[0], out)
	g *= 128 // the scales were over 256, the values doubled
	for i := range out {
		out[i] *= g
	}
	return true
}

//go:noescape
func mvQ2NEON(w, s *byte, q *int8, vs *float32, nb, rows int, lut *int8, out *float32)

// q2Lut are the Q2 codes' values for TBL.
var q2Lut = [16]int8{-3, -1, 1, 3}

// rowsQ2Kernel is RowsQ2 in one call: false when a row's blocks are not a multiple of 4.
func rowsQ2Kernel(out []float32, w, s []byte, v *Vec) bool {
	nb := len(s) / 2 / len(out)
	if nb == 0 || nb%4 != 0 {
		return false
	}
	mvQ2NEON(&w[0], &s[0], &v.Q[0], &v.S[0], nb, len(out), &q2Lut[0], &out[0])
	return true
}
