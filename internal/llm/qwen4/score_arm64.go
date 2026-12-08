package qwen4

//go:noescape
func scores4x128(dst, keys, q *float32, n int, scale float32)

// scoreKernel writes the groups' scores by NEON where the indexer is 4 heads of 128 (Qwen4's).
func scoreKernel(dst, keys, q []float32, heads, d int, scale float32) bool {
	if heads != 4 || d != 128 || len(dst) == 0 || len(keys) < len(dst)*d || len(q) < heads*d {
		return false
	}
	scores4x128(&dst[0], &keys[0], &q[0], len(dst), scale)
	return true
}
