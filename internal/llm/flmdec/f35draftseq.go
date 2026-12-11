package flmdec

import (
	"encoding/binary"
	"math"

	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// The DFlash2 drafter's matrix products and context attention on the verify overlay's draft app
// (AMD FastFlowLM's dev kit, MIT: FLM_Xclbin/Qwen3_5/dflash2_layer inside verify_switches; the engine's
// FLM_DLL/detail/qwen3_5vl_npu/speculate/dflash2_matmul.cpp): its matrices' geometry (add), the
// sequences of a Q4_K product (OP_PROJ8), a bfp16 one (OP_GEMMB) and the context attention (OP_ATTN),
// checked word for word against that code's (testdata/q35_gold.bin.gz), and the weights' transforms
// (q4k_to_npu, to_blocks). A run binds argument 0 the io buffer (y units, then the tasks' header and x
// from xBase) and 1 the weights (at the matrix's offset) or the attention's ring (at the layer's).

const (
	dfUnit  = 4736
	dfXOff  = 128
	dfYU    = 96
	dfNCh   = 16
	dfKMax  = 3072
	dfProj8 = 8
	dfGEMMB = 11
	dfAttn  = 13
	dfARing = 2048
	dfAHdrU = 2
	dfAKU   = 64 + 4*32
	dfALU   = 16*dfAHdrU + 8*dfAKU
	dfAYU   = 65
)

func dfAKVUnit(layer, kv, u int) int { return layer*dfALU + 16*dfAHdrU + kv*dfAKU + u }
func dfAHdrUnit(layer, c int) int    { return layer*dfALU + c*dfAHdrU }

// dfMatrix is one of the drafter's matrices on the cores (add's geometry): N x K, Q4_K (OP_PROJ8, K in
// nsl slices, each channel its groups of 3 row blocks) or bfp16 (OP_GEMMB, 16-row pairs).
type dfMatrix struct {
	N, K, nsl, ks, ncb, npc, hdr int
	off, chBytes, yUnits         int
	q4k                          bool
	G                            int
	k0, kc, cs, g0, ng, hdru     []int
	woff, wlen, xoff             []int
	xv                           [][3]int // header variants: slice, groups, io offset
}

// dfGeo is the drafter's matrices in add order and the buffers' sizes.
type dfGeo struct {
	m                               []*dfMatrix
	wtBytes, ioBytes, xBytes, xBase int
}

func (s *dfGeo) add(N, K int, q4k bool) int {
	mx := &dfMatrix{N: N, K: K}
	if q4k {
		mx.q4k = true
		ncbt := K / 256
		mx.nsl = 1
		for (ncbt+mx.nsl-1)/mx.nsl > dfKMax/256 {
			mx.nsl *= 2
		}
		for sl, c0 := 0, 0; sl < mx.nsl; sl++ {
			n := ncbt / mx.nsl
			if sl < ncbt%mx.nsl {
				n++
			}
			mx.k0 = append(mx.k0, 256*c0)
			mx.kc = append(mx.kc, 256*n)
			mx.hdru = append(mx.hdru, (dfXOff+256*n*16+dfUnit-1)/dfUnit)
			c0 += n
		}
		mx.G = (N/32 + 2) / 3
		cps := dfNCh / mx.nsl
		w, ymax := 0, 0
		for c := 0; c < dfNCh; c++ {
			sl, i := c/cps, c%cps
			a, b := mx.G*i/cps, mx.G*(i+1)/cps
			mx.cs = append(mx.cs, sl)
			mx.g0 = append(mx.g0, a)
			mx.ng = append(mx.ng, b-a)
			mx.woff = append(mx.woff, w)
			mx.wlen = append(mx.wlen, (b-a)*(mx.kc[sl]/256)*3*dfUnit)
			w += mx.wlen[c]
			ymax = max(ymax, (b-a)*8)
		}
		xo := 0
		for c := 0; c < dfNCh; c++ {
			j := -1
			for k, v := range mx.xv {
				if v[0] == mx.cs[c] && v[1] == mx.ng[c] {
					j = k
					break
				}
			}
			if j < 0 {
				mx.xv = append(mx.xv, [3]int{mx.cs[c], mx.ng[c], xo})
				xo += mx.hdru[mx.cs[c]] * dfUnit
				j = len(mx.xv) - 1
			}
			mx.xoff = append(mx.xoff, mx.xv[j][2])
		}
		mx.yUnits = ymax
		mx.off = s.wtBytes
		s.wtBytes += (w + 4095) / 4096 * 4096
		s.ioBytes = max(s.ioBytes, mx.yUnits*dfYU*4*dfNCh)
		s.xBytes = max(s.xBytes, xo)
	} else {
		mx.nsl = (K + dfKMax - 1) / dfKMax
		mx.ks = K / mx.nsl
		mx.ncb = mx.ks / 256
		mx.hdr = (dfXOff + mx.ks*16 + dfUnit - 1) / dfUnit
		pairs := (N + 15) / 16
		mx.npc = (pairs + dfNCh - 1) / dfNCh
		mx.chBytes = mx.nsl * (mx.hdr + mx.npc*mx.ncb) * dfUnit
		mx.yUnits = mx.nsl * mx.npc * 2
		mx.off = s.wtBytes
		s.wtBytes += mx.chBytes * dfNCh
		s.ioBytes = max(s.ioBytes, mx.yUnits*dfYU*4*dfNCh)
		if mx.nsl == 1 {
			s.xBytes = max(s.xBytes, mx.hdr*dfUnit)
		}
	}
	s.m = append(s.m, mx)
	return len(s.m) - 1
}

func (s *dfGeo) commit() { s.xBase = (s.ioBytes + 4095) / 4096 * 4096 }

func dfCh(r int) uint32 { return uint32(r) }

// dmc is npu_dma_memcpy_nd with its defaults (no packet, no token, normal cache): elem bytes.
func dmc(q *npuseq.Seq, elem int, arg uint32, d npuseq.Dir, t npuseq.Tile, bd, ch uint32, off, n int) {
	q.Memcpy(elem, arg, d, t, bd, ch, at(off), lin(n), one4, -1, 0, false, npuseq.NormalCache, 15, true)
}

func dfIT(col int) npuseq.Tile { return npuseq.Tile{Col: uint32(col)} }

// genDraftGEMMB is run()'s sequence of a bfp16 matrix.
func genDraftGEMMB(q *npuseq.Seq, s *dfGeo, mx *dfMatrix) {
	shared := mx.nsl == 1
	for c := 0; c < dfNCh; c++ {
		col, r := c%8, c/8
		dmc(q, 4, 0, npuseq.S2MM, dfIT(col), uint32(4+r), dfCh(r), c*mx.yUnits*dfYU, mx.yUnits*dfYU)
		if shared {
			hb := mx.hdr * dfUnit
			dmc(q, 4, 0, npuseq.MM2S, dfIT(col), uint32(2*r), dfCh(r), s.xBase/4, hb/4)
			dmc(q, 1, 1, npuseq.MM2S, dfIT(col), uint32(2*r+1), dfCh(r), c*mx.chBytes+hb, mx.chBytes-hb)
		} else {
			dmc(q, 1, 1, npuseq.MM2S, dfIT(col), uint32(2*r), dfCh(r), c*mx.chBytes, mx.chBytes)
		}
	}
	for c := 0; c < dfNCh; c++ {
		q.Wait(dfIT(c%8), npuseq.S2MM, dfCh(c/8))
	}
}

// genDraftQ4K is run_q4k()'s sequence.
func genDraftQ4K(q *npuseq.Seq, s *dfGeo, mx *dfMatrix) {
	for c := 0; c < dfNCh; c++ {
		col, r := c%8, c/8
		dmc(q, 4, 0, npuseq.S2MM, dfIT(col), uint32(4+r), dfCh(r), c*mx.yUnits*dfYU, mx.ng[c]*8*dfYU)
		dmc(q, 4, 0, npuseq.MM2S, dfIT(col), uint32(2*r), dfCh(r), (s.xBase+mx.xoff[c])/4, mx.hdru[mx.cs[c]]*dfUnit/4)
		dmc(q, 1, 1, npuseq.MM2S, dfIT(col), uint32(2*r+1), dfCh(r), mx.woff[c], mx.wlen[c])
	}
	for c := 0; c < dfNCh; c++ {
		q.Wait(dfIT(c%8), npuseq.S2MM, dfCh(c/8))
	}
}

// genDraftAttn is attn_ctx()'s sequence for the ring blocks b0 .. b0 + nbk - 1 of each half.
func genDraftAttn(q *npuseq.Seq, b0, nbk [2]int) {
	yc := dfAYU * dfYU
	for c := 0; c < dfNCh; c++ {
		col, r := c%8, c/8
		dmc(q, 4, 0, npuseq.S2MM, dfIT(col), uint32(4+r), dfCh(r), c*yc, yc)
		sl := c % 2
		kv := 2*(c/4) + sl
		bb, nb := b0[sl], nbk[sl]
		hb, kb := dfAHdrUnit(0, c)*dfUnit, dfAKVUnit(0, kv, 0)*dfUnit
		dmc(q, 1, 1, npuseq.MM2S, dfIT(col), uint32(8+3*r), dfCh(r), hb, dfAHdrU*dfUnit)
		dmc(q, 1, 1, npuseq.MM2S, dfIT(col), uint32(9+3*r), dfCh(r), kb+16*bb*dfUnit, 16*nb*dfUnit)
		dmc(q, 1, 1, npuseq.MM2S, dfIT(col), uint32(10+3*r), dfCh(r), kb+(64+32*bb)*dfUnit, 32*nb*dfUnit)
	}
	for c := 0; c < dfNCh; c++ {
		q.Wait(dfIT(c%8), npuseq.S2MM, dfCh(c/8))
	}
}

// q4kToNPU is q4k_to_npu: a q4_k chunk (scales [8 g][32 row], mins, codes [256 col][16 B], S, M) into
// the drafter kernel's order (the two cores of a row pair: rows 16 H + 2 r + par).
func q4kToNPU(dst, src []byte) {
	for H := 0; H < 2; H++ {
		for par := 0; par < 2; par++ {
			hp := 2*H + par
			for r := 0; r < 8; r++ {
				row := 16*H + 2*r + par
				for g := 0; g < 8; g++ {
					dst[hp*64+g*8+r] = src[g*32+row]
					dst[256+hp*64+g*8+r] = src[256+g*32+row]
				}
				copy(dst[4608+hp*16+2*r:4608+hp*16+2*r+2], src[4608+2*row:])
				copy(dst[4672+hp*16+2*r:4672+hp*16+2*r+2], src[4672+2*row:])
			}
		}
	}
	for H := 0; H < 2; H++ {
		for kt := 0; kt < 32; kt++ {
			d0 := dst[512+2048*H+32*kt:]
			d1 := d0[1024:]
			for r := 0; r < 8; r++ {
				for k := 0; k < 8; k += 2 {
					a := src[512+(8*kt+k)*16+8*H+r]
					b := src[512+(8*kt+k+1)*16+8*H+r]
					d0[(r*8+k)/2] = a&0x0F | b<<4
					d1[(r*8+k)/2] = a>>4 | b&0xF0
				}
			}
		}
	}
}

// enc8 is dflash2's bfp16ebs8 block of 8 values: the largest magnitude's biased exponent e, then
// round(v 2^(133 - e)) to even clamped to ±127; e < 6 (or all zero) is a zero block.
func enc8(dst []byte, v []float32) {
	var mx float32
	for _, x := range v[:8] {
		mx = max(mx, float32(math.Abs(float64(x))))
	}
	e := int(math.Float32bits(mx)>>23) & 0xFF
	if mx == 0 || e < 6 {
		clear(dst[:9])
		return
	}
	dst[0] = byte(e)
	inv := float32(math.Ldexp(1, 133-e))
	for i := 0; i < 8; i++ {
		q := int(math.RoundToEven(float64(v[i] * inv)))
		dst[1+i] = byte(int8(max(-127, min(127, q))))
	}
}

// toBlocks is to_blocks: n values as bfp16ebs8 blocks.
func toBlocks(w []float32) []byte {
	o := make([]byte, len(w)/8*9)
	for b := 0; b < len(w)/8; b++ {
		enc8(o[b*9:], w[b*8:])
	}
	return o
}

func putI32s(b []byte, v ...int32) {
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], uint32(x))
	}
}
