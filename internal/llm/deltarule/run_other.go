//go:build !amd64

package deltarule

// Dots is DotsGo.
func Dots(blk, k, q []float32, ab *[2 * Slice]float32) { DotsGo(blk, k, q, ab) }

// Run is RunGo.
func Run(blk []float32, dk int, k, q, v []float32, vStride int, alpha, beta, kq []float32, ab *[2 * Slice]float32, y []float32, yStride, T int) {
	RunGo(blk, dk, k, q, v, vStride, alpha, beta, kq, ab, y, yStride, T)
}
