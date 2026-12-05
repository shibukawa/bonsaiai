package mxfp4

import "math"

// Q3 is 3 bits a weight by blocks of 32 with an fp16 scale d a block: 3.5 bits a weight, the
// weights d·{-7, -5, ..., 7}. A block is 12 bytes: Q2's 8 bytes of the codes' low 2 bits (byte j's
// four fields: the values 2j, 2(j+8), 2j+1, 2(j+8)+1), then 4 bytes of their high bits, byte f
// the high bits of the values of field f, bit j byte j's. Between Q2 (half the error of its 2
// bits away) and NVFP4 in size: Inkling-2-Mini's experts in 10.7 GB.

// q3Code is the code of value v of a block: its byte and shift in the low bits (q2Code), and its
// field (the byte of the high bits, 8 to 11 of the block).
func q3Code(v int) (byte int, shift uint, field int) {
	byte, shift = q2Code(v)
	return byte, shift, int(shift / 2)
}

func q3Value(code byte) float32 { return float32(2*int(code) - 7) }

// dotQ3Go is a row's dot product with v: its blocks w (12 bytes a block) and scales s (fp16).
func dotQ3Go(w, s []byte, v *Vec) float32 {
	var sum float32
	for b := range len(s) / 2 {
		blk, q := w[12*b:12*(b+1)], v.Q[b*Block:(b+1)*Block]
		hi := blk[8:12]
		var acc int32
		for j := range 8 {
			by := blk[j]
			c := func(f int, lo byte) int32 { return int32(2*int(lo|(hi[f]>>j&1)<<2) - 7) }
			acc += c(0, by&3)*int32(q[j]) + c(1, by>>2&3)*int32(q[j+8]) +
				c(2, by>>4&3)*int32(q[16+j]) + c(3, by>>6)*int32(q[16+j+8])
		}
		sum += float32(acc) * halfToF32(uint16(s[2*b])|uint16(s[2*b+1])<<8) * v.S[b]
	}
	return sum
}

// RowsQ3 writes into out each row's dot product with v: the rows' Q3 blocks w (12 bytes a block
// of 32) and scales s (2 bytes a block), one row after another.
func RowsQ3(out []float32, w, s []byte, v *Vec) {
	if len(out) == 0 {
		return
	}
	nb := len(s) / 2 / len(out)
	for r := range out {
		out[r] = dotQ3Go(w[r*nb*12:(r+1)*nb*12], s[r*nb*2:(r+1)*nb*2], v)
	}
}

// DequantizeQ3 writes a row's values: its Q3 blocks w and scales s (2 bytes a block of 32).
func DequantizeQ3(dst []float32, w, s []byte) {
	for b := range len(s) / 2 {
		d := halfToF32(uint16(s[2*b]) | uint16(s[2*b+1])<<8)
		blk := w[12*b : 12*(b+1)]
		for v := range Block {
			j, sh, f := q3Code(v)
			code := blk[j]>>sh&3 | (blk[8+f]>>j&1)<<2
			dst[b*Block+v] = q3Value(code) * d
		}
	}
}

// QuantizeQ3 is QuantizeQ2 with 8 levels: each block's scale of the least squared error weighed
// by imp among steps around the largest magnitude over 7, fitted again by least squares (twice);
// each value's code the nearest level.
func QuantizeQ3(w, s []byte, x, imp []float32) {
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
			c := int(math.Floor(float64((v/d+7)/2) + 0.5)) // the nearest of 2c-7
			return byte(min(max(c, 0), 7))
		}
		errOf := func(d float32) float64 {
			var e float64
			for i, v := range blk {
				r := float64(v - q3Value(code(v, d))*d)
				e += weight(i) * r * r
			}
			return e
		}
		best, bestErr := float32(0), math.Inf(1)
		if m > 0 {
			for k := range 12 {
				d := m / 7 * (0.55 + 0.04*float32(k)) // 0.55 to 0.99 of the largest over 7
				if e := errOf(d); e < bestErr {
					best, bestErr = d, e
				}
			}
			for range 2 {
				var num, den float64
				for i, v := range blk {
					c := float64(q3Value(code(v, best)))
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
		d := halfToF32(h)
		for i, v := range blk {
			codes[i] = 0
			if d > 0 {
				codes[i] = code(v, d)
			}
		}
		o := w[12*b : 12*(b+1)]
		clear(o)
		for v := range Block {
			j, sh, f := q3Code(v)
			o[j] |= (codes[v] & 3) << sh
			o[8+f] |= (codes[v] >> 2 & 1) << j
		}
	}
}
