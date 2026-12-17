package iron

import "golang.org/x/sys/cpu"

// the host attention's kernels (gptossattn_amd64.s) where the CPU has AVX-512F (the scores'
// AVX512_BF16 too), else the Go ones
var (
	gptossAVX512 = cpu.X86.HasAVX512F
	gptossBF16   = cpu.X86.HasAVX512F && cpu.X86.HasAVX512BF16
)

//go:noescape
func gptossScoresBF16(q, k *uint16, out *float32, stride int)

//go:noescape
func gptossMax(w *float32, n int) float32

//go:noescape
func gptossShift(w *float32, n int, m float32)

//go:noescape
func gptossSumScale(w, vs *float32, n int) float32

//go:noescape
func gptossValuesI8(acc, w *float32, v *int8, n, stride int)

func scoresBF16(q, k []uint16, out []float32, stride int) {
	if gptossBF16 {
		_, _, _ = q[8*64-1], k[64*16-1], out[7*stride+15]
		gptossScoresBF16(&q[0], &k[0], &out[0], stride)
		return
	}
	scoresBF16Go(q, k, out, stride)
}

// rowMax is the largest of w (len(w) a multiple of 16, more than 0).
func rowMax(w []float32) float32 {
	if gptossAVX512 {
		return gptossMax(&w[0], len(w))
	}
	return rowMaxGo(w)
}

// rowShift is w[i] = max(w[i]-m, -80) (len(w) a multiple of 16).
func rowShift(w []float32, m float32) {
	if gptossAVX512 && len(w) > 0 {
		gptossShift(&w[0], len(w), m)
		return
	}
	rowShiftGo(w, m)
}

// rowSumScale is the sum of w, w[i] *= vs[i] after (len(w) a multiple of 16).
func rowSumScale(w, vs []float32) float32 {
	if gptossAVX512 && len(w) > 0 {
		_ = vs[len(w)-1]
		return gptossSumScale(&w[0], &vs[0], len(w))
	}
	return rowSumScaleGo(w, vs)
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
