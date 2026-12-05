package mxfp4

import (
	"math"
	"sync"
	"sync/atomic"
)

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

// RunNV is Run for NVFP4 matrices (Job.G their factors, Job.E their FP8 scales): with SMMLA the
// vectors in groups of 8 for 2 rows at a time (mmNV28Kernel), each row's blocks decoded once for
// them, the others a vector at a time (RowsNV). A prompt's 256 rows over Inkling-2-Mini's NVFP4
// experts took 150.6 ms a layer a vector at a time, against MXFP4's 71.4 by SMMLA (an M3).
func RunNV(jobs ...Job) {
	type span struct{ job, lo int }
	var spans []span
	for j, jb := range jobs {
		for lo := 0; lo < jb.Rows(); lo += chunk {
			spans = append(spans, span{j, lo})
		}
	}
	pairs := make([][]pairVec, len(jobs))
	if haveI8MM {
		for j, jb := range jobs {
			if nb := len(jb.E) / 2 / max(jb.Rows(), 1); nb == 0 || nb%2 != 0 {
				continue
			}
			n := len(jb.V) / 8 * 8
			if len(jb.V)-n >= padFrom {
				n += 8
			}
			if n == 0 {
				continue
			}
			var zero *Vec
			vec := func(k int) *Vec {
				if k < len(jb.V) {
					return jb.V[k]
				}
				if zero == nil {
					zero = NewVec(len(jb.V[0].Q))
				}
				return zero
			}
			for k := 0; k < n; k += 2 {
				pairs[j] = append(pairs[j], interleave(vec(k), vec(k+1)))
			}
		}
	}
	var next atomic.Int64
	work := func() {
		var sixteen [16]float32
		for {
			i := int(next.Add(1)) - 1
			if i >= len(spans) {
				return
			}
			jb := jobs[spans[i].job]
			rows := jb.Rows()
			nb := len(jb.E) / 2 / rows // blocks of 32 a row
			ps := pairs[spans[i].job]
			lo, hi := spans[i].lo, min(spans[i].lo+chunk, rows)
			k := 0 // the vectors from k on a vector at a time over the span's rows
			if len(ps) > 0 {
				r := lo
				for ; r+1 < hi; r += 2 {
					w2, s2 := jb.W[r*nb*16:(r+2)*nb*16], jb.E[r*nb*2:(r+2)*nb*2]
					ok := true
					for g := 0; g < len(ps); g += 4 {
						if ok = mmNV28Kernel(w2, s2, (*[4]pairVec)(ps[g:g+4]), jb.G, &sixteen); !ok {
							break
						}
						for p := range 4 {
							if a := 2 * (g + p); a < len(jb.Out) {
								jb.Out[a][r], jb.Out[a][r+1] = sixteen[4*p], sixteen[4*p+2]
							}
							if b := 2*(g+p) + 1; b < len(jb.Out) {
								jb.Out[b][r], jb.Out[b][r+1] = sixteen[4*p+1], sixteen[4*p+3]
							}
						}
					}
					if !ok {
						break // no kernel: every vector a vector at a time
					}
				}
				if r+1 >= hi {
					k = min(2*len(ps), len(jb.V))
					if r < hi { // an odd row left for the vectors of the pairs
						for v := range k {
							RowsNV(jb.Out[v][r:r+1], jb.W[r*nb*16:(r+1)*nb*16], jb.E[r*nb*2:(r+1)*nb*2], jb.G, jb.V[v])
						}
					}
				}
			}
			for ; k < len(jb.V); k++ {
				RowsNV(jb.Out[k][lo:hi], jb.W[lo*nb*16:hi*nb*16], jb.E[lo*nb*2:hi*nb*2], jb.G, jb.V[k])
			}
		}
	}
	workers := min(maxWorkers(), len(spans))
	if workers > 1 && pool.TryLock() {
		pool.run(work, workers-1)
		pool.Unlock()
		return
	}
	var wg sync.WaitGroup
	for range workers - 1 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			work()
		}()
	}
	work()
	wg.Wait()
}

// fp8Max is FP8 E4M3's largest value (0x7e).
const fp8Max = 448

// fp8Byte is the FP8 E4M3 byte nearest a value x ≥ 0 (at most fp8Max): the bytes 0 to 0x7e are
// the values in order.
func fp8Byte(x float32) byte {
	lo, hi := 0, 0x7e
	for lo < hi { // the least byte at x or above
		m := (lo + hi) / 2
		if FP8(byte(m)) < x {
			lo = m + 1
		} else {
			hi = m
		}
	}
	if lo > 0 && x-FP8(byte(lo-1)) <= FP8(byte(lo))-x {
		lo--
	}
	return byte(lo)
}

// NVFactor is the factor of a tensor (an expert) whose largest magnitude is amax, for
// QuantizeNV: its blocks' FP8 scales up to fp8Max.
func NVFactor(amax float32) float32 {
	if amax == 0 {
		return 1
	}
	return amax / (6 * fp8Max)
}

// QuantizeNV writes a row's NVFP4 values w (16 bytes a block of 32: the values 2j and 2j+1 in
// byte j's low and high nibbles) and scales s (an FP8 byte each 16 values) of x with the tensor's
// factor g (NVFactor), as DequantizeNV reads them: each 16 values' scale is the FP8 value, from
// three below to one above the one nearest their largest magnitude over 6g, whose rounding has
// the least squared error (a smaller scale rounds the small values finer and clips the largest
// to 6), each value the e2m1 value nearest it over the scale.
func QuantizeNV(w, s []byte, x []float32, g float32) {
	var codes [16]byte
	for k := range len(x) / 16 {
		blk := x[16*k : 16*(k+1)]
		var m float32
		for _, v := range blk {
			m = max(m, float32(math.Abs(float64(v))))
		}
		near := int(fp8Byte(min(m/(6*g), fp8Max)))
		best, bestErr := byte(near), math.Inf(1)
		for b := max(near-3, 0); b <= min(near+1, 0x7e); b++ {
			sc := float64(FP8(byte(b)) * g)
			if sc == 0 {
				continue
			}
			var se float64
			for _, v := range blk {
				d := float64(v) - float64(Values[nearest(float64(v)/sc)])*sc
				se += d * d
			}
			if se < bestErr {
				best, bestErr = byte(b), se
			}
		}
		s[k] = best
		sc := float64(FP8(best) * g)
		for j, v := range blk {
			codes[j] = 0
			if sc > 0 {
				codes[j] = nearest(float64(v) / sc)
			}
		}
		for j := 0; j < 16; j += 2 {
			w[8*k+j/2] = codes[j] | codes[j+1]<<4
		}
	}
}
