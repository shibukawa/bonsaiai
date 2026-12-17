package iron

import "golang.org/x/sys/cpu"

// the int8 attention's kernels (gptossattn_amd64.s) where the CPU has AVX-512F, else the Go ones
var gptossAVX512 = cpu.X86.HasAVX512F

//go:noescape
func gptossScoresI8(q *float32, k *int8, out *float32)

//go:noescape
func gptossValuesI8(acc, w *float32, v *int8, n, stride int)

func scoresI8(q []float32, k []int8, out []float32) {
	if gptossAVX512 {
		_, _, _ = q[8*64-1], k[64*16-1], out[8*16-1]
		gptossScoresI8(&q[0], &k[0], &out[0])
		return
	}
	scoresI8Go(q, k, out)
}

func valuesI8(acc, w []float32, v []int8, n, stride int) {
	if n == 0 {
		return
	}
	if gptossAVX512 {
		_, _, _ = acc[4*64-1], w[3*stride+n-1], v[n*64-1]
		gptossValuesI8(&acc[0], &w[0], &v[0], n, stride)
		return
	}
	valuesI8Go(acc, w, v, n, stride)
}
