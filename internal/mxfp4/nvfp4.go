package mxfp4

import "math"

// NVIDIA's NVFP4 (Inkling 2's experts, ModelOpt's quantization): the e2m1 values of MXFP4 packed
// the same way, two a byte, the even value in the low nibble, but a scale every 16 values, an
// FP8 E4M3 one, and a factor of the whole tensor (each expert's: amax / outer_scale_denominator).
// The 16 bytes of 32 values are an MXFP4 block's, so a row is taken by the blocks of 32 of Vec:
// a block's first 8 bytes are its first 16 values, scaled by the first of its two scales.

// FP8 is the value of an FP8 E4M3 byte (OCP's float8_e4m3fn: no infinities; 0x7f and 0xff, NaN,
// are not scales of NVFP4 and come out 480).
func FP8(b byte) float32 {
	// b's exponent and mantissa shifted into fp16's are the value over 256, subnormals included
	return halfToF32(uint16(b&0x80)<<8|uint16(b&0x7f)<<7) * 256
}

func halfToF32(h uint16) float32 {
	sign := uint32(h&0x8000) << 16
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h & 0x3ff)
	switch {
	case exp == 0 && mant == 0:
		return math.Float32frombits(sign)
	case exp == 0:
		v := float32(mant) * (1.0 / (1 << 24))
		if sign != 0 {
			v = -v
		}
		return v
	case exp == 31:
		return math.Float32frombits(sign | 0x7f800000 | mant<<13)
	}
	return math.Float32frombits(sign | (exp+112)<<23 | mant<<13)
}

// dotNVGo is a row's dot product with v: the row's blocks w (16 bytes a block of 32) and their
// scales s (2 FP8 bytes a block), before the tensor's factor.
func dotNVGo(w, s []byte, v *Vec) float32 {
	var sum float32
	for b := range len(s) / 2 {
		var acc [2]int32
		blk, q := w[16*b:16*(b+1)], v.Q[b*Block:(b+1)*Block]
		for j, by := range blk {
			acc[j/8] += int32(doubled[by&15])*int32(q[j]) + int32(doubled[by>>4])*int32(q[16+j])
		}
		sum += (float32(acc[0])*FP8(s[2*b]) + float32(acc[1])*FP8(s[2*b+1])) * v.S[b]
	}
	return sum / 2
}

// RowsNV writes into out each row's dot product with v times g, on the caller's core: the rows'
// NVFP4 values w (16 bytes a block of 32 values) and scales s (2 FP8 bytes a block), one row
// after another, and the tensor's factor g.
func RowsNV(out []float32, w, s []byte, g float32, v *Vec) {
	if len(out) == 0 {
		return
	}
	if haveKernel && rowsNVKernel(out, w, s, v) {
		for r := range out {
			out[r] *= g
		}
		return
	}
	nb := len(s) / 2 / len(out)
	for r := range out {
		out[r] = dotNVGo(w[r*nb*16:(r+1)*nb*16], s[r*nb*2:(r+1)*nb*2], v) * g
	}
}

// DequantizeNV writes a row's values: its NVFP4 values w and scales s (2 a block of 32), times g.
func DequantizeNV(dst []float32, w, s []byte, g float32) {
	for b := range len(s) / 2 {
		for j, by := range w[16*b : 16*(b+1)] {
			sc := FP8(s[2*b+j/8]) * g
			dst[b*Block+2*j] = Values[by&15] * sc
			dst[b*Block+2*j+1] = Values[by>>4] * sc
		}
	}
}
