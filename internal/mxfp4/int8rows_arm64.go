package mxfp4

//go:noescape
func mmI8NEON(w0, w1 *int8, ws0, ws1 *float32, q *[4]*int8, s *[4]*float32, nb int, out *[16]float32)

// mmI8Kernel is mm28Kernel of two rows of int8 weights with a scale a block (RowsI8).
func mmI8Kernel(w0, w1 []int8, ws0, ws1 []float32, p *[4]pairVec, nb int, out *[16]float32) {
	q := [4]*int8{&p[0].Q[0], &p[1].Q[0], &p[2].Q[0], &p[3].Q[0]}
	s := [4]*float32{&p[0].S[0], &p[1].S[0], &p[2].S[0], &p[3].S[0]}
	mmI8NEON(&w0[0], &w1[0], &ws0[0], &ws1[0], &q, &s, nb, out)
}
