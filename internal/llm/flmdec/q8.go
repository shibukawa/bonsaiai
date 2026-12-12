package flmdec

import (
	"encoding/binary"
	"math"
)

// QuantizeQ8 is tools/amd's iron_q4.quantize8 of w (N x K, row-major): each 32 in-features of an
// out-feature scaled by its largest magnitude / 127 (bf16), codes rounded, in pack8's blocks.
func QuantizeQ8(w []float32, N, K int) []byte {
	q := make([]byte, N/32*(K/256)*q8Block)
	for rb := 0; rb < N/32; rb++ {
		for cb := 0; cb < K/256; cb++ {
			blk := q8BlockAt(q, N, K, rb, cb)
			for row := 0; row < 32; row++ {
				for g := 0; g < 8; g++ {
					src := w[(32*rb+row)*K+256*cb+32*g:][:32]
					var m float32
					for _, v := range src {
						m = max(m, float32(math.Abs(float64(v))))
					}
					sb := bf16(m / 127)
					s := math.Float32frombits(uint32(sb) << 16)
					binary.LittleEndian.PutUint16(blk[2*(32*g+row):], sb)
					for k, v := range src {
						c := 0.0
						if s > 0 {
							c = math.Max(-127, math.Min(127, math.RoundToEven(float64(v/s))))
						}
						col := 32*g + k
						blk[512+(row/16)*4096+col*16+row%16] = byte(int8(c))
					}
				}
			}
		}
	}
	return q
}

// DequantQ8 is the N x K float32 weights of QuantizeQ8's blocks.
func DequantQ8(q []byte, N, K int) []float32 {
	w := make([]float32, N*K)
	for rb := 0; rb < N/32; rb++ {
		for cb := 0; cb < K/256; cb++ {
			blk := q8BlockAt(q, N, K, rb, cb)
			for row := 0; row < 32; row++ {
				for col := 0; col < 256; col++ {
					s := math.Float32frombits(uint32(binary.LittleEndian.Uint16(blk[2*(32*(col/32)+row):])) << 16)
					w[(32*rb+row)*K+256*cb+col] = float32(int8(blk[512+(row/16)*4096+col*16+row%16])) * s
				}
			}
		}
	}
	return w
}
