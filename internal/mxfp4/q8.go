package mxfp4

// Q8 is int8 values by blocks of 32 with an fp16 scale a block, the values of a block in Vec's
// order (its 16 even values, then its 16 odd ones), the scales little endian: the host's form of
// weights of 8 bits (Inkling 2's MXFP8 experts, made Q8 by QuantizeQ8).

// dotQ8Go is a row's dot product with v: the row's blocks w (32 bytes a block) and their scales s
// (2 bytes a block).
func dotQ8Go(w, s []byte, v *Vec) float32 {
	var sum float32
	for b := range len(s) / 2 {
		var acc int32
		blk, q := w[Block*b:Block*(b+1)], v.Q[b*Block:(b+1)*Block]
		for j, by := range blk {
			acc += int32(int8(by)) * int32(q[j])
		}
		sum += float32(acc) * halfToF32(uint16(s[2*b])|uint16(s[2*b+1])<<8) * v.S[b]
	}
	return sum
}

// RowsQ8 writes into out each row's dot product with v, on the caller's core: the rows' Q8 values
// w (32 bytes a block) and scales s (2 bytes a block), one row after another.
func RowsQ8(out []float32, w, s []byte, v *Vec) {
	if len(out) == 0 {
		return
	}
	if haveKernel && rowsQ8Kernel(out, w, s, v) {
		return
	}
	nb := len(s) / 2 / len(out)
	for r := range out {
		out[r] = dotQ8Go(w[r*nb*Block:(r+1)*nb*Block], s[r*nb*2:(r+1)*nb*2], v)
	}
}

// QuantizeQ8 writes a row's values x (a multiple of Block) as Q8: each block over its largest
// magnitude times 127, in Vec's order, into w (len(x) bytes) and s (2 bytes a block).
func QuantizeQ8(w, s []byte, x []float32) {
	v := NewVec(len(x))
	v.Quantize(x)
	for i, q := range v.Q {
		w[i] = byte(q)
	}
	for b, sc := range v.S {
		h := f32ToF16Bits(sc)
		s[2*b], s[2*b+1] = byte(h), byte(h>>8)
	}
}

// DequantizeQ8 writes a row's values from its Q8 blocks w and scales s.
func DequantizeQ8(dst []float32, w, s []byte) {
	for b := range len(s) / 2 {
		sc := halfToF32(uint16(s[2*b]) | uint16(s[2*b+1])<<8)
		for j := range Block / 2 {
			dst[b*Block+2*j] = float32(int8(w[b*Block+j])) * sc
			dst[b*Block+2*j+1] = float32(int8(w[b*Block+Block/2+j])) * sc
		}
	}
}
