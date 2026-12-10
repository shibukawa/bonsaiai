package deltarule

import "golang.org/x/sys/cpu"

var haveAVX2 = cpu.X86.HasAVX2 && cpu.X86.HasFMA

//go:noescape
func blockAVX2(blk, k, q, v *float32, rows int, decay, beta float32, y *float32)

// Block is BlockGo, on AVX2 and FMA where the CPU has them.
func Block(blk, k, q, v []float32, decay, beta float32, y []float32) {
	if !haveAVX2 || len(k) == 0 {
		BlockGo(blk, k, q, v, decay, beta, y)
		return
	}
	_ = blk[len(k)*Slice-1]
	_ = q[len(k)-1]
	_ = v[Slice-1]
	_ = y[Slice-1]
	blockAVX2(&blk[0], &k[0], &q[0], &v[0], len(k), decay, beta, &y[0])
}
