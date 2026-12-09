//go:build !amd64

package iron

func gdnBlock(blk, k, q, v []float32, decay, beta float32, y []float32) {
	gdnBlockGo(blk, k, q, v, decay, beta, y)
}
