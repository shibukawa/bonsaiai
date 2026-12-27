package ggml

import (
	"encoding/binary"
	"math"
)

// BlockQ4_0 is the size of a Q4_0 block: a float16 scale and 32 weights of 4 bits.
const BlockQ4_0 = 2 + 16

// QuantizeQ4_0 quantizes values (rows of a multiple of 32) the way ggml's reference does
// (quantize_row_q4_0_ref): the scale is the value of largest magnitude over -8, the low nibbles
// hold the block's first 16 values, the high ones the last 16.
func QuantizeQ4_0(x []float32) []byte {
	out := make([]byte, len(x)/32*BlockQ4_0)
	for b := 0; b < len(x)/32; b++ {
		blk := x[b*32 : b*32+32]
		var amax, max float32
		for _, v := range blk {
			if a := float32(math.Abs(float64(v))); a > amax {
				amax, max = a, v
			}
		}
		d := max / -8
		var id float32
		if d != 0 {
			id = 1 / d
		}
		o := out[b*BlockQ4_0:]
		binary.LittleEndian.PutUint16(o, F32ToF16(d))
		for j := range 16 {
			q0 := min(15, int8(blk[j]*id+8.5))
			q1 := min(15, int8(blk[j+16]*id+8.5))
			o[2+j] = byte(q0) | byte(q1)<<4
		}
	}
	return out
}

// QuantizeQ4_0Grid quantizes x (a multiple of 32 values) into out's Q4_0 blocks for weights
// trained on q4_0's grid (Google's quantization-aware Gemma 4 releases): a block's values are
// q*d, q in -8..7, its value of largest magnitude -8*d or 7*d. ggml's reference takes -8 always,
// so a block whose largest is 7*d (about 4 in 10 of Gemma 4 E4B's) is put on another grid; each
// block here takes the scale of the two (rounded to fp16) whose values are nearer (least squares).
// It returns the blocks' squared error.
func QuantizeQ4_0Grid(x []float32, out []byte) float64 {
	var sum float64
	var q, bq [32]int8
	for b := 0; b < len(x)/32; b++ {
		blk := x[b*32 : b*32+32]
		var amax, max float32
		for _, v := range blk {
			if a := float32(math.Abs(float64(v))); a > amax {
				amax, max = a, v
			}
		}
		be, bd := math.Inf(1), uint16(0)
		for _, den := range [2]float32{-8, 7} {
			h := F32ToF16(max / den)
			d := F16ToF32(h)
			var id float32
			if d != 0 {
				id = 1 / d
			}
			var e float64
			for j, v := range blk {
				q[j] = int8(max32(-8, min(7, float32(math.RoundToEven(float64(v*id))))))
				r := float64(float32(q[j])*d - v)
				e += r * r
			}
			if e < be {
				be, bd, bq = e, h, q
			}
		}
		sum += be
		o := out[b*BlockQ4_0:]
		binary.LittleEndian.PutUint16(o, bd)
		for j := range 16 {
			o[2+j] = byte(bq[j]+8) | byte(bq[j+16]+8)<<4
		}
	}
	return sum
}

func max32(a, b float32) float32 {
	if a > b {
		return a
	}
	return b
}

// DequantizeQ4_0 is QuantizeQ4_0's inverse.
func DequantizeQ4_0(q []byte) []float32 {
	out := make([]float32, len(q)/BlockQ4_0*32)
	for b := 0; b < len(q)/BlockQ4_0; b++ {
		o := q[b*BlockQ4_0:]
		d := F16ToF32(binary.LittleEndian.Uint16(o))
		for j := range 16 {
			out[b*32+j] = float32(int(o[2+j]&15)-8) * d
			out[b*32+j+16] = float32(int(o[2+j]>>4)-8) * d
		}
	}
	return out
}

// F32ToF16 rounds to the nearest float16, ties to even.
func F32ToF16(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int(b>>23&0xff) - 127 + 15
	man := b & 0x7fffff
	switch {
	case b&0x7fffffff == 0:
		return sign
	case b>>23&0xff == 0xff:
		if man != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	case exp >= 31:
		return sign | 0x7c00
	case exp <= 0:
		if exp < -10 {
			return sign
		}
		man |= 0x800000
		shift := uint(14 - exp)
		h := man >> shift
		rem := man & (1<<shift - 1)
		half := uint32(1) << (shift - 1)
		if rem > half || (rem == half && h&1 == 1) {
			h++
		}
		return sign | uint16(h)
	}
	h := uint32(exp)<<10 | man>>13
	rem := man & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && h&1 == 1) {
		h++
	}
	return sign | uint16(h)
}

// F16ToF32 widens a float16.
func F16ToF32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h >> 10 & 0x1f)
	man := uint32(h & 0x3ff)
	switch {
	case exp == 0 && man == 0:
		return math.Float32frombits(sign)
	case exp == 0:
		for man&0x400 == 0 {
			man <<= 1
			exp--
		}
		exp++
		man &= 0x3ff
	case exp == 31:
		return math.Float32frombits(sign | 0x7f800000 | man<<13)
	}
	return math.Float32frombits(sign | (exp+127-15)<<23 | man<<13)
}

// QuantizeQ8_0 packs x (a multiple of 32 values) into Q8_0 blocks: an fp16 scale (the block's
// largest magnitude / 127) and 32 int8 values, as ggml's quantize_row_q8_0_ref.
func QuantizeQ8_0(x []float32) []byte {
	out := make([]byte, len(x)/32*34)
	for b := 0; b < len(x)/32; b++ {
		blk := x[b*32 : b*32+32]
		var amax float32
		for _, v := range blk {
			if v < 0 {
				v = -v
			}
			amax = max(amax, v)
		}
		d := amax / 127
		id := float32(0)
		if d != 0 {
			id = 1 / d
		}
		o := out[b*34:]
		h := F32ToF16(d)
		o[0], o[1] = byte(h), byte(h>>8)
		for i, v := range blk {
			q := v * id
			if q >= 0 {
				q += 0.5
			} else {
				q -= 0.5
			}
			o[2+i] = byte(int8(q))
		}
	}
	return out
}
