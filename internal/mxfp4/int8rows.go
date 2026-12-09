package mxfp4

// Pairs is vectors interleaved two by two for the products of rows of int8 weights by SMMLA
// (RowsI8), in groups of 8: the vectors past the last 8 padded with zeros.
type Pairs struct {
	p []pairVec
	n int // the vectors
}

// HaveI8MM is whether RowsI8 runs on SMMLA (FEAT_I8MM), not a slower path.
func HaveI8MM() bool { return haveI8MM }

// PairUp interleaves vs (all of one length) for RowsI8.
func PairUp(vs []*Vec) Pairs {
	n := (len(vs) + 7) / 8 * 8
	var zero *Vec
	vec := func(k int) *Vec {
		if k < len(vs) {
			return vs[k]
		}
		if zero == nil {
			zero = NewVec(len(vs[0].Q))
		}
		return zero
	}
	ps := Pairs{n: len(vs)}
	for k := 0; k < n; k += 2 {
		ps.p = append(ps.p, interleave(vec(k), vec(k+1)))
	}
	return ps
}

// RowsI8 writes into out[v][lo+r] the dot products of rows lo+r of w (int8, cols a row in a
// Vec's order) with the scale ws[row·cols/Block + block] a block, with the vectors of ps, for
// r of 0 to n-1, n even. False where there is no SMMLA kernel (the caller runs its own path).
func RowsI8(out [][]float32, lo, n int, w []int8, ws []float32, cols int, ps Pairs) bool {
	nb := cols / Block
	if !haveI8MM || n%2 != 0 || nb%2 != 0 || len(out) < ps.n {
		return false
	}
	var sixteen [16]float32
	for r := 0; r < n; r += 2 {
		w0, w1 := w[r*cols:(r+1)*cols], w[(r+1)*cols:(r+2)*cols]
		s0, s1 := ws[r*nb:(r+1)*nb], ws[(r+1)*nb:(r+2)*nb]
		for g := 0; g < len(ps.p); g += 4 {
			mmI8Kernel(w0, w1, s0, s1, (*[4]pairVec)(ps.p[g:g+4]), nb, &sixteen)
			for p := range 4 {
				if a := 2 * (g + p); a < ps.n {
					out[a][lo+r], out[a][lo+r+1] = sixteen[4*p], sixteen[4*p+2]
				}
				if b := 2*(g+p) + 1; b < ps.n {
					out[b][lo+r], out[b][lo+r+1] = sixteen[4*p+1], sixteen[4*p+3]
				}
			}
		}
	}
	return true
}
