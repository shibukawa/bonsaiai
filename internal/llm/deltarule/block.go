// Package deltarule is Gated DeltaNet's recurrence on one block of a head's state: dk rows of 16
// value columns, decayed, given the rank-one update of the delta rule and read by the query
// (bonsaiai's host decode steps: internal/llm/iron's gdn step, internal/llm/flmdec).
package deltarule

// Slice is the value columns of a block.
const Slice = 16

// BlockGo is Block in Go: blk (dk rows of 16 value columns) decayed, then given
// outer(k, beta (v - k blk)), and y = q blk.
func BlockGo(blk, k, q, v []float32, decay, beta float32, y []float32) {
	var kv [Slice]float32
	for r := range k {
		row := blk[r*Slice : (r+1)*Slice]
		for l := range row {
			row[l] *= decay
			kv[l] += k[r] * row[l]
		}
	}
	var d [Slice]float32
	for l := range d {
		d[l] = beta * (v[l] - kv[l])
	}
	var acc [Slice]float32
	for r := range k {
		row := blk[r*Slice : (r+1)*Slice]
		for l := range row {
			row[l] += k[r] * d[l]
			acc[l] += q[r] * row[l]
		}
	}
	copy(y, acc[:])
}
