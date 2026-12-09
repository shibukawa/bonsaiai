package iron

import "golang.org/x/sys/cpu"

var gdnAVX2 = cpu.X86.HasAVX2 && cpu.X86.HasFMA

//go:noescape
func gdnBlockAVX2(blk, k, q, v *float32, rows int, decay, beta float32, y *float32)

// gdnBlock is gdnBlockGo, on AVX2 and FMA where the CPU has them.
func gdnBlock(blk, k, q, v []float32, decay, beta float32, y []float32) {
	if !gdnAVX2 || len(k) == 0 {
		gdnBlockGo(blk, k, q, v, decay, beta, y)
		return
	}
	_ = blk[len(k)*gdnSlice-1]
	_ = q[len(k)-1]
	_ = v[gdnSlice-1]
	_ = y[gdnSlice-1]
	gdnBlockAVX2(&blk[0], &k[0], &q[0], &v[0], len(k), decay, beta, &y[0])
}
