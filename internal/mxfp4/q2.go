package mxfp4

import "math"

// Q2 is 2 bits a weight by blocks of 32 with an fp16 scale d a block: 2.5 bits a weight, the
// weights d·{-3, -1, 1, 3}. A block is 8 bytes of codes and the scale's 2: byte j's bits 0-1 are
// the code of the value 2j, bits 2-3 of 2(j+8), bits 4-5 of 2j+1, bits 6-7 of 2(j+8)+1, so that
// the codes of a byte's low bits are a Vec's 16 even values and its high bits the 16 odd ones
// (Vec's order). The host's experts of a model that does not fit in memory: Inkling-2-Mini's in
// 7.6 GB, not 13.8 in NVFP4, where a 16 GB Mac reads them from the disk (QuantizeQ2 rounds with
// the inputs' importance, an imatrix).

// q2Values are the values of the 4 codes.
var q2Values = [4]float32{-3, -1, 1, 3}

// q2Code is the code of value v of a block (0 to 31) in its byte (v's byte, the shift of its bits).
func q2Code(v int) (byte int, shift uint) {
	j := v / 2
	if v%2 == 1 {
		shift = 4
	}
	if j >= 8 {
		j -= 8
		shift += 2
	}
	return j, shift
}

// dotQ2Go is a row's dot product with v: the row's blocks w (8 bytes a block) and their scales s
// (2 bytes a block, fp16).
func dotQ2Go(w, s []byte, v *Vec) float32 {
	var sum float32
	for b := range len(s) / 2 {
		blk, q := w[8*b:8*(b+1)], v.Q[b*Block:(b+1)*Block]
		var acc int32
		for j, by := range blk {
			acc += int32(q2Int[by&3])*int32(q[j]) + int32(q2Int[by>>2&3])*int32(q[j+8]) +
				int32(q2Int[by>>4&3])*int32(q[16+j]) + int32(q2Int[by>>6])*int32(q[16+j+8])
		}
		sum += float32(acc) * halfToF32(uint16(s[2*b])|uint16(s[2*b+1])<<8) * v.S[b]
	}
	return sum
}

var q2Int = [4]int8{-3, -1, 1, 3}

// RowsQ2 writes into out each row's dot product with v: the rows' Q2 codes w (8 bytes a block of
// 32) and scales s (2 bytes a block), one row after another.
func RowsQ2(out []float32, w, s []byte, v *Vec) {
	if len(out) == 0 {
		return
	}
	if haveKernel && rowsQ2Kernel(out, w, s, v) {
		return
	}
	nb := len(s) / 2 / len(out)
	for r := range out {
		out[r] = dotQ2Go(w[r*nb*8:(r+1)*nb*8], s[r*nb*2:(r+1)*nb*2], v)
	}
}

// DequantizeQ2 writes a row's values: its Q2 codes w and scales s (2 bytes a block of 32).
func DequantizeQ2(dst []float32, w, s []byte) {
	for b := range len(s) / 2 {
		d := halfToF32(uint16(s[2*b]) | uint16(s[2*b+1])<<8)
		for v := range Block {
			j, sh := q2Code(v)
			dst[b*Block+v] = q2Values[w[8*b+j]>>sh&3] * d
		}
	}
}

// QuantizeQ2 writes a row's Q2 codes w and scales s of x, the squared error of each block of 32
// weighed by the importance imp of its columns (an imatrix's mean squared inputs; nil for all
// alike): the scale of the least weighed error among steps around the largest magnitude over 3,
// fitted again by least squares to its codes (twice). Each value's code is the nearest of
// d·{-3, -1, 1, 3}.
func QuantizeQ2(w, s []byte, x, imp []float32) {
	var codes [Block]byte
	for b := range len(x) / Block {
		blk := x[b*Block : (b+1)*Block]
		var ib []float32
		if imp != nil {
			ib = imp[b*Block : (b+1)*Block]
		}
		weight := func(i int) float64 {
			if ib == nil {
				return 1
			}
			return float64(ib[i]) + 1e-10
		}
		var m float32
		for _, v := range blk {
			m = max(m, float32(math.Abs(float64(v))))
		}
		code := func(v, d float32) byte {
			switch {
			case v < -2*d:
				return 0
			case v < 0:
				return 1
			case v < 2*d:
				return 2
			}
			return 3
		}
		errOf := func(d float32) float64 {
			var e float64
			for i, v := range blk {
				r := float64(v - q2Values[code(v, d)]*d)
				e += weight(i) * r * r
			}
			return e
		}
		best, bestErr := float32(0), math.Inf(1)
		if m > 0 {
			for k := range 12 {
				d := m / 3 * (0.45 + 0.05*float32(k)) // 0.45 to 1.0 of the largest over 3
				if e := errOf(d); e < bestErr {
					best, bestErr = d, e
				}
			}
			for range 2 { // least squares for the codes of best
				var num, den float64
				for i, v := range blk {
					c := float64(q2Values[code(v, best)])
					num += weight(i) * float64(v) * c
					den += weight(i) * c * c
				}
				if den == 0 {
					break
				}
				if d := float32(num / den); d > 0 {
					if e := errOf(d); e < bestErr {
						best, bestErr = d, e
					}
				}
			}
		}
		h := f32ToF16Bits(best)
		s[2*b], s[2*b+1] = byte(h), byte(h>>8)
		d := halfToF32(h) // the codes for the scale as stored
		for i, v := range blk {
			codes[i] = code(v, d)
		}
		for j := range 8 {
			w[8*b+j] = codes[2*j] | codes[2*(j+8)]<<2 | codes[2*j+1]<<4 | codes[2*(j+8)+1]<<6
		}
	}
}
