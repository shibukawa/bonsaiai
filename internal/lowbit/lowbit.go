// Package lowbit multiplies by weights of 2 and 3 bits on the CPU, for a mixture of experts whose
// experts in MXFP4 (4.25 bits) do not fit in memory (Qwen4-35B-A3B's 17.5 GB on 16 GB): the
// formats of llama.cpp's K quants in their shape, super blocks of 256 values of a row with an fp16
// scale d, each sub block of 16 values its own scale d·k (k of a few bits), each value an odd
// level q·d·k (q ±1, ±3 of 2 bits, ±1 … ±7 of 3), rounded with weights (an importance a column,
// llama.cpp's imatrix) where given.
//
// A row's bytes, by super block (laid out for NEON's dot products of bytes, 16 values at a time
// in the order of internal/mxfp4's vector): the codes' low 2 bits, 64 bytes; Q3's high bits, 32
// (at tells where a value's are); the sub blocks' k, 4 bits each (k of sub block 2j in the low
// bits of byte j); then d (fp16). k·level is at most 15·7, a byte. Measured on
// Qwen4-35B-A3B's experts (layer 20, relative RMS error without weights, k of 6 bits then):
// MXFP4 0.113, Q3 0.156, Q2 0.316.
//
// The dot products take the vector as internal/mxfp4 quantizes it (int8 by blocks of 32, a
// block's even values then its odd ones), so that the host's experts quantize their input once
// whatever the formats of their matrices.
package lowbit

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// Format is a weight format of this package.
type Format struct {
	Name string
	Bits int  // a value's
	Sub  int  // a sub block's k
	Grid bool // a value of a group of 8 from a table of patterns (q2i.go), not its own level
}

// The formats.
var (
	Q2 = Format{Name: "q2k", Bits: 2, Sub: 4} // 2.31 bits a value
	Q3 = Format{Name: "q3k", Bits: 3, Sub: 4} // 3.31
	// Q2I is Q2's size with a value of a group of 8 a pattern of a table (q2i.go)
	Q2I = Format{Name: "q2i", Bits: 2, Sub: 4, Grid: true}
)

// ByName is a format by its name.
func ByName(name string) (Format, error) {
	for _, f := range []Format{Q2, Q3, Q2I} {
		if f.Name == name {
			return f, nil
		}
	}
	return Format{}, fmt.Errorf("lowbit: no format %q", name)
}

// ByRowBytes is the format whose rows of n values take rb bytes, of Q2 and Q3 (Q2I's rows are
// Q2's size: a pack of it names its formats).
func ByRowBytes(n, rb int) (Format, error) {
	for _, f := range []Format{Q2, Q3} {
		if n%super == 0 && f.RowBytes(n) == rb {
			return f, nil
		}
	}
	return Format{}, fmt.Errorf("lowbit: no format of rows of %d values in %d bytes", n, rb)
}

const (
	super = 256 // values of a super block
	sub   = 16  // values of a sub block
)

// blockBytes is a super block's bytes.
func (f Format) blockBytes() int { return super*f.Bits/8 + super/sub*f.Sub/8 + 2 }

// RowBytes is the bytes of a row of n values (a multiple of 256).
func (f Format) RowBytes(n int) int { return n / super * f.blockBytes() }

// BitsPerValue is the bits a value takes, its scales' share with it.
func (f Format) BitsPerValue() float64 { return float64(8*f.blockBytes()) / super }

func (f Format) top() float32 { return float32(int(1)<<f.Bits - 1) }

// Encode writes row (a multiple of 256 values) into dst (RowBytes), weighing each column's error
// by w (nil: all the same): each sub block's scale the one of the grid around its largest value
// with the least weighted squared error, then d the largest scale over the sub blocks' code's
// range, and each sub block's code the best of those around its scale.
func (f Format) Encode(dst []byte, row, w []float32) {
	if f.Grid {
		f.encodeGrid(dst, row, w)
		return
	}
	bb := f.blockBytes()
	maxk := float32(int(1)<<f.Sub - 1)
	codes := make([]byte, super)
	for b := 0; b < len(row)/super; b++ {
		x := row[b*super : (b+1)*super]
		var ws []float32
		if w != nil {
			ws = w[b*super : (b+1)*super]
		}
		var scales [super / sub]float32
		var smax float32
		for j := range super / sub {
			scales[j] = f.bestScale(x[j*sub:(j+1)*sub], weights(ws, j))
			smax = max(smax, scales[j])
		}
		d := f16(smax / maxk)
		out := dst[b*bb : (b+1)*bb]
		clear(out)
		var ks [super / sub]byte
		for j := range super / sub {
			xs, wj := x[j*sub:(j+1)*sub], weights(ws, j)
			if d == 0 {
				for i := range sub {
					codes[j*sub+i] = byte(f.code(0, 1))
				}
				continue
			}
			k0 := int(math.Round(float64(scales[j] / d)))
			best, bestE := max(k0, 1), math.Inf(1)
			for k := max(1, k0-2); k <= min(int(maxk), k0+2); k++ {
				if e := f.err(xs, wj, d*float32(k)); e < bestE {
					best, bestE = k, e
				}
			}
			ks[j] = byte(best)
			s := d * float32(best)
			for i, v := range xs {
				codes[j*sub+i] = byte(f.code(v, s))
			}
		}
		f.pack(out, codes)
		for j := range super / sub / 2 {
			out[super*f.Bits/8+j] = ks[2*j] | ks[2*j+1]<<4
		}
		binary.LittleEndian.PutUint16(out[bb-2:], vecops.F16Bits(d))
	}
}

// weights is sub block j's of w, nil for none.
func weights(w []float32, j int) []float32 {
	if w == nil {
		return nil
	}
	return w[j*sub : (j+1)*sub]
}

// code is the code of v at the scale s: its odd level (2c - top) nearest v/s.
func (f Format) code(v, s float32) int {
	top := f.top()
	c := int(math.Round(float64((v/s + top) / 2)))
	return max(0, min(int(top+1)/2*2-1, c))
}

// level is a code's value in units of the scale.
func (f Format) level(c int) float32 { return float32(2*c) - f.top() }

// err is the weighted squared error of x at the scale s.
func (f Format) err(x, w []float32, s float32) float64 {
	var e float64
	for i, v := range x {
		d := float64(v - f.level(f.code(v, s))*s)
		if w != nil {
			d *= math.Sqrt(float64(w[i]))
		}
		e += d * d
	}
	return e
}

// bestScale is the scale of the least weighted error over a grid around the largest magnitude.
func (f Format) bestScale(x, w []float32) float32 {
	var m float32
	for _, v := range x {
		m = max(m, float32(math.Abs(float64(v))))
	}
	if m == 0 {
		return 0
	}
	best, bestE := m/f.top(), math.Inf(1)
	for g := 40; g <= 120; g += 2 {
		s := m / f.top() * float32(g) / 100
		if e := f.err(x, w, s); e < bestE {
			best, bestE = s, e
		}
	}
	return best
}

// putBits packs vals of n bits each into dst, the first value in the lowest bits.
func putBits(dst []byte, vals []byte, n int) {
	var acc uint32
	var have, o int
	for _, v := range vals {
		acc |= uint32(v) << have
		have += n
		for have >= 8 {
			dst[o] = byte(acc)
			o, acc, have = o+1, acc>>8, have-8
		}
	}
}

// getBits unpacks len(dst) values of n bits from src.
func getBits(dst []byte, src []byte, n int) {
	var acc uint32
	var have, o int
	mask := uint32(1)<<n - 1
	for i := range dst {
		for have < n {
			acc |= uint32(src[o]) << have
			o, have = o+1, have+8
		}
		dst[i] = byte(acc & mask)
		acc, have = acc>>n, have-n
	}
}

// Block is the order of a block of 32 values in the vector and in the codes: position p holds
// value Block[p] of the block (the even values, then the odd ones).
var Block = func() (o [mxfp4.Block]int) {
	for p := range o {
		if p < mxfp4.Block/2 {
			o[p] = 2 * p
		} else {
			o[p] = 2*(p-mxfp4.Block/2) + 1
		}
	}
	return o
}()

// at is where value p (in the vector's order) of block q of a super block has its low bits (byte
// lo, shift sh) and its high bit (byte hi, bit hb, Q3's): blocks 2i and 2i+1 share 16 bytes, byte j
// holding positions j and 16+j of the first then of the second (2 bits each), so that a byte's
// four fields each read 16 positions in the vector's order; the high bits, after the low ones,
// 16 bytes a pair of pairs, bit (2+v+4(i%2))%8 of byte j that of field v of pair i's byte j (a
// shift puts it at bit 2, where NEON's BIT inserts it into the field's code).
func at(q, p int) (lo, sh, hi, hb int) {
	pair, v, j := q/2, 2*(q%2)+p/16, p%16
	return pair*16 + j, 2 * v, super/4 + pair/2*16 + j, (2 + v + 4*(pair%2)) % 8
}

// pack writes a super block's codes (in the values' order) into its bytes' codes.
func (f Format) pack(out []byte, codes []byte) {
	for q := range super / mxfp4.Block {
		for p, i := range Block {
			c := codes[q*mxfp4.Block+i]
			lo, sh, hi, hb := at(q, p)
			out[lo] |= (c & 3) << sh
			if f.Bits == 3 {
				out[hi] |= (c >> 2) << hb
			}
		}
	}
}

// unpack writes the levels (2c - top) of block q's 32 values, in the vector's order, from a
// super block's bytes.
func (f Format) unpack(lv *[mxfp4.Block]int32, blk []byte, q int) {
	top := int32(f.top())
	for p := range lv {
		lo, sh, hi, hb := at(q, p)
		c := int32(blk[lo]>>sh) & 3
		if f.Bits == 3 {
			c |= int32(blk[hi]>>hb&1) << 2
		}
		lv[p] = 2*c - top
	}
}

// k is sub block j's k of a super block's bytes.
func (f Format) k(blk []byte, j int) float32 {
	b := blk[super*f.Bits/8+j/2]
	if j%2 == 1 {
		b >>= 4
	}
	return float32(b & 15)
}

// Dequantize writes a row's values (len(dst) of them) from its bytes.
func (f Format) Dequantize(dst []float32, row []byte) {
	if f.Grid {
		f.dequantizeGrid(dst, row)
		return
	}
	bb := f.blockBytes()
	var lv [mxfp4.Block]int32
	for b := 0; b < len(dst)/super; b++ {
		blk := row[b*bb : (b+1)*bb]
		d := vecops.F16Value(binary.LittleEndian.Uint16(blk[bb-2:]))
		for q := range super / mxfp4.Block {
			f.unpack(&lv, blk, q)
			for p, i := range Block {
				dst[b*super+q*mxfp4.Block+i] = float32(lv[p]) * d * f.k(blk, 2*q+i/sub)
			}
		}
	}
}

// Dot is a row's dot product with v (internal/mxfp4's vector: by blocks of 32, the even values
// then the odd ones, each block's scale).
func (f Format) Dot(row []byte, v *mxfp4.Vec) float32 {
	var out [1]float32
	if f.rowsKernel(out[:], row, v) {
		return out[0]
	}
	return f.dotGo(row, v)
}

// dotGo is Dot in Go.
func (f Format) dotGo(row []byte, v *mxfp4.Vec) float32 {
	if f.Grid {
		return f.dotGrid(row, v)
	}
	bb := f.blockBytes()
	var lv [mxfp4.Block]int32
	var sum float32
	for b := 0; b < len(v.Q)/super; b++ {
		blk := row[b*bb : (b+1)*bb]
		d := vecops.F16Value(binary.LittleEndian.Uint16(blk[bb-2:]))
		for q := range super / mxfp4.Block {
			f.unpack(&lv, blk, q)
			blkv := b*super/mxfp4.Block + q
			qs := v.Q[blkv*mxfp4.Block : (blkv+1)*mxfp4.Block]
			// positions 0-7 and 16-23 are the block's first sub block, 8-15 and 24-31 its second
			var a0, a1 int32
			for j := range 8 {
				a0 += lv[j]*int32(qs[j]) + lv[16+j]*int32(qs[16+j])
				a1 += lv[8+j]*int32(qs[8+j]) + lv[24+j]*int32(qs[24+j])
			}
			sum += v.S[blkv] * d * (f.k(blk, 2*q)*float32(a0) + f.k(blk, 2*q+1)*float32(a1))
		}
	}
	return sum
}

// Rows writes the dot products of rows (each RowBytes(n) of rows) with v into out.
func (f Format) Rows(out []float32, rows []byte, v *mxfp4.Vec) {
	if f.rowsKernel(out, rows, v) {
		return
	}
	rb := f.RowBytes(len(v.Q))
	for r := range out {
		out[r] = f.Dot(rows[r*rb:(r+1)*rb], v)
	}
}

// Rows4 is Rows of four vectors at once, the rows read once: out[i] (each of the rows' number)
// the products with v[i].
func (f Format) Rows4(out *[4][]float32, rows []byte, v *[4]*mxfp4.Vec) {
	if f.rows4Kernel(out, rows, v) {
		return
	}
	for i := range 4 {
		f.Rows(out[i], rows, v[i])
	}
}

func f16(v float32) float32 { return vecops.F16Value(vecops.F16Bits(v)) }
