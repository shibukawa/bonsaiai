package lowbit

import (
	"encoding/binary"
	"math"
	"sort"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// Q2I (after llama.cpp's IQ2_XS): a super block of 256 values in the vector's order (Block), in
// groups of 8, each a pattern of 8 magnitudes (1, 3 or 5) of a table of 512 (q2iGrid, the ones
// Qwen4-35B-A3B's experts' rows most often round to) with its signs, times the sub block's d·k (a
// sub block 16 positions: two groups). A group is 16 bits, little endian: the pattern's index (9
// bits) and the signs of its first 7 values (bit set: negative); the 8th's makes the negatives
// even. The super block's bytes: its 32 groups (64 bytes: block q's groups 4q … 4q+3, of its
// positions 0-7, 8-15, 16-23, 24-31), the 16 sub blocks' k (4 bits each, sub block 2j in the low
// bits of byte j: block q's positions 0-15 sub block 2q, 16-31 2q+1), d (fp16): Q2's 74 bytes.
// On Qwen4-35B-A3B's experts' gate and up (layers 5 and 20, weighted by the importance of their
// columns) the error was 14-19 % less than Q2's.

var (
	gridOnce sync.Once
	gridMag  [512][8]int8 // the patterns' magnitudes
	gridNear [6561][]uint16
	signTab  [128][8]int8 // a group's signs (±1) by its 7 bits
	signMask [128][8]int8 // the same as masks (-1: negative, 0: positive), for the kernel
)

// grid makes the tables: the patterns' magnitudes, the signs, and for each of the 3^8 patterns
// of magnitudes the 8 of the table nearest it.
func grid() {
	gridOnce.Do(func() {
		for i, g := range q2iGrid {
			n := int(g)
			for k := range 8 {
				gridMag[i][k] = int8(2*(n%3) + 1)
				n /= 3
			}
		}
		for s := range 128 {
			neg := 0
			for k := range 7 {
				signTab[s][k] = 1
				if s>>k&1 == 1 {
					signTab[s][k] = -1
					neg++
				}
			}
			signTab[s][7] = 1
			if neg%2 == 1 {
				signTab[s][7] = -1
			}
			for k := range 8 {
				if signTab[s][k] < 0 {
					signMask[s][k] = -1
				}
			}
		}
		type cand struct {
			i uint16
			d int
		}
		cs := make([]cand, 512)
		for p := range 6561 {
			var m [8]int
			n := p
			for k := range 8 {
				m[k] = 2*(n%3) + 1
				n /= 3
			}
			for i := range 512 {
				d := 0
				for k := range 8 {
					e := m[k] - int(gridMag[i][k])
					d += e * e
				}
				cs[i] = cand{uint16(i), d}
			}
			sort.Slice(cs, func(a, b int) bool { return cs[a].d < cs[b].d || cs[a].d == cs[b].d && cs[a].i < cs[b].i })
			near := make([]uint16, 8)
			for k := range near {
				near[k] = cs[k].i
			}
			gridNear[p] = near
		}
	})
}

// encodeGroup is the code of a group of 8 values x (weights w, nil: all 1) at the scale s and its
// weighted squared error: the pattern of the least error among those nearest the values' own
// magnitudes, the signs the values', the cheapest flipped where the negatives are odd.
func encodeGroup(x, w []float32, s float32) (uint16, float64) {
	var wv [8]float32
	for i := range wv {
		wv[i] = 1
		if w != nil {
			wv[i] = w[i]
		}
	}
	var ax [8]float32
	for i, v := range x[:8] {
		if v < 0 {
			v = -v
		}
		ax[i] = v
	}
	if s == 0 {
		var e float32
		for i := range 8 {
			e += wv[i] * ax[i] * ax[i]
		}
		return 0, float64(e)
	}
	inv := 1 / s
	p := 0
	for i := 7; i >= 0; i-- {
		c := int((ax[i]*inv-1)*0.5 + 0.5) // the nearest of 1, 3, 5 (0, 1, 2)
		p = p*3 + max(0, min(2, c))
	}
	best, bestE := uint16(0), float32(math.MaxFloat32)
	for _, gi := range gridNear[p] {
		m := &gridMag[gi]
		var e float32
		for i := range 8 {
			d := ax[i] - s*float32(m[i])
			e += wv[i] * d * d
		}
		if e < bestE {
			best, bestE = gi, e
		}
	}
	var signs uint16
	neg := 0
	for i := range 7 {
		if x[i] < 0 {
			signs |= 1 << i
			neg++
		}
	}
	if x[7] < 0 {
		neg++
	}
	if neg%2 == 1 {
		// one sign flipped: the value whose flip costs least (its error grows by 4|x|·s·m)
		flip, cost := -1, float32(math.MaxFloat32)
		m := &gridMag[best]
		for i := range 8 {
			if c := wv[i] * 4 * ax[i] * s * float32(m[i]); c < cost {
				flip, cost = i, c
			}
		}
		bestE += cost
		if flip < 7 {
			signs ^= 1 << flip
		} // the 8th's is the parity of the 7: flipping one of the 7 flips it too, so flipping
		// the 8th alone is flipping none of the 7 (its sign then the parity's, not x's)
	}
	return best | signs<<9, float64(bestE)
}

func wt(w []float32, i int) float64 {
	if w == nil {
		return 1
	}
	return float64(w[i])
}

// subError is the error of a sub block of 16 (two groups) at the scale s.
func subError(x, w []float32, s float32) float64 {
	_, e0 := encodeGroup(x[:8], sub8(w, 0), s)
	_, e1 := encodeGroup(x[8:], sub8(w, 8), s)
	return e0 + e1
}

func sub8(w []float32, at int) []float32 {
	if w == nil {
		return nil
	}
	return w[at : at+8]
}

// encodeGrid is Encode of Q2I.
func (f Format) encodeGrid(dst []byte, row, w []float32) {
	grid()
	bb := f.blockBytes()
	maxk := 15
	var x, ws [super]float32 // a super block in the vector's order
	for b := 0; b < len(row)/super; b++ {
		for q := range super / mxfp4.Block {
			for p, i := range Block {
				x[q*mxfp4.Block+p] = row[b*super+q*mxfp4.Block+i]
				if w != nil {
					ws[q*mxfp4.Block+p] = w[b*super+q*mxfp4.Block+i]
				}
			}
		}
		var wv []float32
		if w != nil {
			wv = ws[:]
		}
		// each sub block's scale: the least error over a grid around its largest value's
		var scales [super / sub]float32
		var smax float32
		for j := range super / sub {
			xs := x[j*sub : (j+1)*sub]
			var m float32
			for _, v := range xs {
				m = max(m, float32(math.Abs(float64(v))))
			}
			if m == 0 {
				continue
			}
			// a coarse grid, then around its best
			bestE, bestG := math.Inf(1), 0
			try := func(g int) {
				s := m / 5 * float32(g) / 100
				if e := subError(xs, sub16(wv, j), s); e < bestE {
					scales[j], bestE, bestG = s, e, g
				}
			}
			for g := 30; g <= 110; g += 16 {
				try(g)
			}
			c := bestG
			for g := max(30, c-12); g <= min(110, c+12); g += 4 {
				if g != c {
					try(g)
				}
			}
			smax = max(smax, scales[j])
		}
		d := f16(smax / float32(maxk))
		out := dst[b*bb : (b+1)*bb]
		clear(out)
		for j := range super / sub {
			xs, wj := x[j*sub:(j+1)*sub], sub16(wv, j)
			k := 0
			if d > 0 {
				k0 := int(math.Round(float64(scales[j] / d)))
				bestE := math.Inf(1)
				for kc := max(1, k0-1); kc <= min(maxk, k0+1); kc++ {
					if e := subError(xs, wj, d*float32(kc)); e < bestE {
						k, bestE = kc, e
					}
				}
			}
			s := d * float32(k)
			for g := range 2 {
				c, _ := encodeGroup(xs[g*8:(g+1)*8], sub8(wj, g*8), s)
				binary.LittleEndian.PutUint16(out[(2*j+g)*2:], c)
			}
			out[super/4+j/2] |= byte(k) << (4 * (j % 2))
		}
		binary.LittleEndian.PutUint16(out[bb-2:], vecops.F16Bits(d))
	}
}

func sub16(w []float32, j int) []float32 {
	if w == nil {
		return nil
	}
	return w[j*sub : (j+1)*sub]
}

// gridValues writes block q's 32 values in the vector's order, in units of d (pattern × sign × k).
func gridValues(lv *[mxfp4.Block]int32, blk []byte, q int) {
	for g := range 4 {
		c := binary.LittleEndian.Uint16(blk[(4*q+g)*2:])
		j := 2*q + g/2 // the sub block
		k := int32(blk[super/4+j/2]>>(4*(j%2))) & 15
		m, sg := &gridMag[c&511], &signTab[c>>9]
		for i := range 8 {
			lv[g*8+i] = int32(m[i]) * int32(sg[i]) * k
		}
	}
}

func (f Format) dequantizeGrid(dst []float32, row []byte) {
	grid()
	bb := f.blockBytes()
	var lv [mxfp4.Block]int32
	for b := 0; b < len(dst)/super; b++ {
		blk := row[b*bb : (b+1)*bb]
		d := vecops.F16Value(binary.LittleEndian.Uint16(blk[bb-2:]))
		for q := range super / mxfp4.Block {
			gridValues(&lv, blk, q)
			for p, i := range Block {
				dst[b*super+q*mxfp4.Block+i] = float32(lv[p]) * d
			}
		}
	}
}

func (f Format) dotGrid(row []byte, v *mxfp4.Vec) float32 {
	grid()
	bb := f.blockBytes()
	var lv [mxfp4.Block]int32
	var sum float32
	for b := 0; b < len(v.Q)/super; b++ {
		blk := row[b*bb : (b+1)*bb]
		d := vecops.F16Value(binary.LittleEndian.Uint16(blk[bb-2:]))
		for q := range super / mxfp4.Block {
			gridValues(&lv, blk, q)
			blkv := b*super/mxfp4.Block + q
			qs := v.Q[blkv*mxfp4.Block : (blkv+1)*mxfp4.Block]
			var a int32
			for p := range lv {
				a += lv[p] * int32(qs[p])
			}
			sum += v.S[blkv] * d * float32(a)
		}
	}
	return sum
}
