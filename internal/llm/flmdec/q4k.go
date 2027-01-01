package flmdec

import (
	"encoding/binary"
	"math"
)

// QuantizeQ4KUnit writes 32 rows x 256 in-features of w (row r at w[r*stride:]) as one Q4_K unit
// in the overlay's order (the engine's q4k_to_npu applied to a q4nx Q4_K block): each 32
// in-features of a row on 16 levels, w = q (S sc) + M mn, with S and M (bf16, M <= 0) a row's and
// sc, mn (u8) a group's. A group's levels span [min(lo, 0), hi]: the offset M mn is never above 0
// (Q4_K's minimum). The codes are rounded against the scale and offset the kernel will use.
func QuantizeQ4KUnit(dst []byte, w []float32, stride int) { QuantizeQ4KUnitImp(dst, w, stride, nil) }

// QuantizeQ4KUnitImp is QuantizeQ4KUnit with each in-feature's importance imp (256 values: an
// importance matrix's mean square input there; nil: none): a group's fit weighs a weight's error by
// imp sqrt(sigma² + w²) (llama.cpp's quantize_row_q4_K with quant weights; sigma² twice the row's
// mean square).
func QuantizeQ4KUnitImp(dst []byte, w []float32, stride int, imp []float32) {
	clear(dst[:Unit])
	var wt [32]float32
	for row := 0; row < 32; row++ {
		H, r, par := row/16, (row%16)/2, row%2
		hp := 2*H + par
		src := w[row*stride : row*stride+256]
		var sigma2 float32
		if imp != nil {
			for _, v := range src {
				sigma2 += v * v
			}
			sigma2 = 2 * sigma2 / 256
		}
		var step, off [8]float32
		var maxStep, maxOff float32
		for g := 0; g < 8; g++ {
			lo, hi := float32(0), float32(math.Inf(-1))
			for _, v := range src[32*g : 32*g+32] {
				lo = min(lo, v)
				hi = max(hi, v)
			}
			hi = max(hi, lo)
			var wg []float32
			if imp != nil {
				for k, v := range src[32*g : 32*g+32] {
					wt[k] = imp[32*g+k] * float32(math.Sqrt(float64(sigma2+v*v)))
				}
				wg = wt[:]
			}
			step[g], off[g] = fitGroupW(src[32*g:32*g+32], wg, lo, hi)
			maxStep, maxOff = max(maxStep, step[g]), max(maxOff, off[g])
		}
		S := roundBF16(maxStep / 255)
		M := roundBF16(maxOff / 255)
		binary.LittleEndian.PutUint16(dst[4608+16*hp+2*r:], bf16(S))
		binary.LittleEndian.PutUint16(dst[4672+16*hp+2*r:], bf16(-M))
		for g := 0; g < 8; g++ {
			sc, mn := 0, 0
			if S > 0 {
				sc = min(255, int(math.Round(float64(step[g]/S))))
			}
			if M > 0 {
				mn = min(255, int(math.Round(float64(off[g]/M))))
			}
			dst[64*hp+8*g+r] = byte(sc)
			dst[256+64*hp+8*g+r] = byte(mn)
			a, b := S*float32(sc), -M*float32(mn) // w = q a + b
			for k := 0; k < 32; k++ {
				col := 32*g + k
				q := 0
				if a > 0 {
					q = max(0, min(15, int(math.Round(float64((src[col]-b)/a)))))
				}
				kt, kk := col/8, col%8
				i := 8*r + kk
				p := 512 + 2048*H + 1024*par + 32*kt + i/2
				if i&1 == 0 {
					dst[p] |= byte(q)
				} else {
					dst[p] |= byte(q) << 4
				}
			}
		}
	}
}

func roundBF16(f float32) float32 { return math.Float32frombits(uint32(bf16(f)) << 16) }

// fitGroup is a group's step and offset (w = q step - off, q on 0..15, off >= 0): of a few
// candidates around the min-max fit (the step shrunk, the offset moved by part of a step), the one
// of the least squared error.
func fitGroup(v []float32, lo, hi float32) (step, off float32) { return fitGroupW(v, nil, lo, hi) }

// fitGroupW is fitGroup with each weight's error weighed by wt (nil: alike).
func fitGroupW(v, wt []float32, lo, hi float32) (step, off float32) {
	step, off = (hi-lo)/15, -lo
	if step == 0 {
		return
	}
	best := float32(math.Inf(1))
	bs, bo := step, off
	for _, f := range [...]float32{1, 0.96, 0.92, 0.88, 0.84, 0.8} {
		for _, sh := range [...]float32{0, 0.25, 0.5} {
			s := step * f
			o := max(0, off-sh*s)
			var e float32
			for k, x := range v {
				q := max(0, min(15, float32(math.Round(float64((x+o)/s)))))
				d := q*s - o - x
				if wt != nil {
					e += wt[k] * d * d
				} else {
					e += d * d
				}
			}
			if e < best {
				best, bs, bo = e, s, o
			}
		}
	}
	return bs, bo
}
