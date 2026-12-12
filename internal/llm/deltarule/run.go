package deltarule

// A pass of T tokens on one block, in one sweep a token (a prompt's pass, where the tokens after
// are known). BlockGo sweeps a block twice a token: the keys' product with the decayed state for
// the update, then the update and the query's read of the new state. With S the state before token
// t, a = S^T k_t and b = S^T q_t:
//
//	d   = beta (v - alpha a)
//	S'  = alpha S + k_t d^T
//	y_t = S'^T q_t = alpha b + (k_t . q_t) d
//
// so the sweep that writes S' can sum the next token's a and b from the rows as it writes them:
// half the loads and stores of two sweeps, and the block (dk rows of 16, 8 KB) stays in the
// core's first cache through the pass. Each of the 16 value columns is a recurrence of its own, so
// the blocks of a head are independent: a pass goes block by block.

// DotsGo writes a = S^T k and b = S^T q of blk (len(k) rows of Slice) into ab (a, then b).
func DotsGo(blk, k, q []float32, ab *[2 * Slice]float32) {
	*ab = [2 * Slice]float32{}
	for r := range k {
		row := blk[r*Slice : (r+1)*Slice]
		for l, x := range row {
			ab[l] += k[r] * x
			ab[Slice+l] += q[r] * x
		}
	}
}

// RunGo runs T tokens on blk (dk rows of Slice): k and q hold T + 1 rows of dk (the keys and
// queries as BlockGo takes them; the row after the last token's the next token's, or zeros), v and
// y a token's Slice values every vStride and yStride floats, alpha, beta and kq (k . q) a value a
// token. ab is S^T k and S^T q for the first token before (DotsGo) and for row T after.
func RunGo(blk []float32, dk int, k, q, v []float32, vStride int, alpha, beta, kq []float32, ab *[2 * Slice]float32, y []float32, yStride, T int) {
	var a, b [Slice]float32
	copy(a[:], ab[:Slice])
	copy(b[:], ab[Slice:])
	for t := 0; t < T; t++ {
		kt, kn, qn := k[t*dk:(t+1)*dk], k[(t+1)*dk:(t+2)*dk], q[(t+1)*dk:(t+2)*dk]
		al, be, kqt := alpha[t], beta[t], kq[t]
		vt, yt := v[t*vStride:t*vStride+Slice], y[t*yStride:t*yStride+Slice]
		var d [Slice]float32
		for l := range d {
			d[l] = be * (vt[l] - al*a[l])
			yt[l] = al*b[l] + kqt*d[l]
		}
		var na, nb [Slice]float32
		for r := 0; r < dk; r++ {
			row := blk[r*Slice : (r+1)*Slice]
			for l := range row {
				row[l] = al*row[l] + kt[r]*d[l]
				na[l] += kn[r] * row[l]
				nb[l] += qn[r] * row[l]
			}
		}
		a, b = na, nb
	}
	copy(ab[:Slice], a[:])
	copy(ab[Slice:], b[:])
}
