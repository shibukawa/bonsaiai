//go:build !amd64

package deltarule

func Block(blk, k, q, v []float32, decay, beta float32, y []float32) {
	BlockGo(blk, k, q, v, decay, beta, y)
}
