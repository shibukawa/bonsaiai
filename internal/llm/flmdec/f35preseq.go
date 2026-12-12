package flmdec

import (
	"math"

	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// The instruction sequences of AMD FastFlowLM's Qwen3.5-4B prompt path (its dev kit, MIT): the acc16
// matmul (FLM_Xclbin/dequant_mm_bfp16_acc16_512x1024, the engine's qwen3_5vl_acc16::gen_mm), the
// prompt's short convolution (gen_seq_conv1d), Gated DeltaNet (generate_gate_delta_net_prefill_sequence)
// and attention (gen_mha_engine_seq), and the matmul's bfp16 x (pack_x): checked word for word against
// that code's (testdata/q35_gold.bin.gz).

func coreTile35(row, col int) npuseq.Tile { return npuseq.Tile{Col: uint32(col), Row: uint32(row)} }

func shim35(col int) npuseq.Tile { return npuseq.Tile{Col: uint32(col)} }

// mmSeg is an output segment of an acc16 matmul: cols columns at element base of y, rows pitch apart
// (0: cols).
type mmSeg struct {
	cols  int
	base  int
	pitch int
}

const (
	acc16KDivK   = 5376
	acc16Act     = 5440
	acc16RoundM  = 512
	acc16RoundN  = 1024
	acc16Tile    = 72
	acc16Region  = 128 * 1024 // a 128-row, 256-channel region of a GLU output (act 5)
	acc16QWWords = f35Q4K / 4
)

// genMM is qwen3_5vl_acc16::gen_mm: rows x Din through the q4_k weights at wOff (bytes) of argument
// 2, x (argument 1: bfp16 rows, or with xHid a GLU output's regions) at xOff bytes, y into argument 0 by
// segs; act 0 none, 1 silu, 5 the GLU into bfp16 regions.
func genMM(q *npuseq.Seq, rows, din int, segs []mmSeg, wOff, act int, xOff int, xHid bool) {
	dout := 0
	for i := range segs {
		if segs[i].pitch == 0 {
			segs[i].pitch = segs[i].cols
		}
		dout += segs[i].cols
	}
	glu := act == 3 || act == 5
	half := dout%acc16RoundN == 512
	segOf := func(col int) (mmSeg, int) {
		c0 := 0
		for i := 0; i+1 < len(segs); i++ {
			if col < c0+segs[i].cols {
				return segs[i], c0
			}
			c0 += segs[i].cols
		}
		return segs[len(segs)-1], c0
	}
	slices := din / 256
	pairWords := 2 * acc16QWWords
	pairAllK := slices * pairWords
	xRow8Words := din / 8 * acc16Tile / 4
	for row := 2; row < 6; row++ {
		for col := 0; col < 8; col++ {
			q.Write32(coreTile35(row, col), acc16KDivK, uint32(slices))
			q.Write32(coreTile35(row, col), acc16Act, uint32(act))
		}
	}
	round := 0
	emit := func(rm int, pair func(c int) int, pairStep int, col func(c int) int) {
		bo := uint32(round%2) * 8
		yBD, xBD, wBD := 0+bo, 1+bo, 2+bo
		for c := 0; c < 8; c++ {
			w := wOff/4 + pair(c)*pairAllK
			q.Memcpy(4, 2, npuseq.MM2S, shim35(c), wBD, 1, [4]uint32{0, 0, 0, uint32(w)},
				[4]uint32{uint32(slices), 2, 4, uint32(pairWords / 4)},
				[4]uint32{uint32(pairWords), uint32(pairStep * pairAllK), uint32(pairWords / 4), 1}, -1, 0, false, npuseq.AggressiveCache, 15, true)
			if act == 5 {
				region := (4*rm+c%4)*(dout/512) + col(c)/512
				y := segs[0].base/2 + region*(acc16Region/4)
				q.Memcpy(4, 0, npuseq.S2MM, shim35(c), yBD, 0, [4]uint32{0, 0, 0, uint32(y)},
					[4]uint32{1, 128, 4, 64}, [4]uint32{0, 64, 8192, 1}, -1, 0, true, npuseq.NormalCache, 15, true)
			} else {
				r := acc16RoundM*rm + 128*(c%4)
				cc := col(c)
				s, c0 := segOf(cc)
				q.Memcpy(2, 0, npuseq.S2MM, shim35(c), yBD, 0, [4]uint32{0, 0, 0, uint32(s.base + r*s.pitch + (cc - c0))},
					[4]uint32{1, 1, 128, 512}, [4]uint32{0, 0, uint32(s.pitch), 1}, -1, 0, true, npuseq.NormalCache, 15, true)
			}
		}
		for i := 0; i < 4; i++ {
			if xHid {
				x := xOff/4 + (4*rm+i)*slices*(acc16Region/4)
				q.Memcpy(4, 1, npuseq.MM2S, shim35(2*i), xBD, 0, [4]uint32{0, 0, 0, uint32(x)},
					[4]uint32{uint32(slices), 16, 4, 8 * acc16Tile / 4}, [4]uint32{acc16Region / 4, 512, 8192, 1}, -1, 0, false, npuseq.NormalCache, 15, true)
			} else {
				x := xOff/4 + (64*rm+16*i)*xRow8Words
				q.Memcpy(4, 1, npuseq.MM2S, shim35(2*i), xBD, 0, [4]uint32{0, 0, 0, uint32(x)},
					[4]uint32{1, uint32(slices), 16, 32 * acc16Tile / 4}, [4]uint32{0, 32 * acc16Tile / 4, uint32(xRow8Words), 1}, -1, 0, false, npuseq.NormalCache, 15, true)
			}
		}
		if round > 0 {
			for c := 0; c < 8; c++ {
				q.Wait(shim35(c), npuseq.S2MM, 0)
			}
		}
		round++
	}
	roundsM, roundsN := rows/acc16RoundM, dout/acc16RoundN
	col0, pair0 := 0, 0
	if half {
		col0, pair0 = 512, 8
	}
	for rm := 0; rm < roundsM; rm++ {
		if half {
			emit(rm, func(c int) int { return 2 * (c % 4) }, 1, func(c int) int {
				if c < 4 {
					return 0
				}
				return 1024
			})
		}
		for rn := 0; rn < roundsN; rn++ {
			if glu {
				emit(rm, func(c int) int { return 16*rn + c }, 8, func(c int) int { return acc16RoundN*rn + 512*(c/4) })
			} else {
				emit(rm, func(c int) int { return pair0 + 16*rn + 2*c }, 1, func(c int) int { return col0 + acc16RoundN*rn + 512*(c/4) })
			}
		}
	}
	for c := 0; c < 8; c++ {
		q.Wait(shim35(c), npuseq.S2MM, 0)
	}
}

// genConv is gen_seq_conv1d(lPadded, D, lOut, wOff): the prompt's short convolution (4 taps) over
// lPadded rows of D channels (argument 1, the conv rows before first), its taps at wOff elements of
// argument 2, lOut rows out to argument 0.
func genConv(q *npuseq.Seq, lPadded, D, lOut, wOff int) {
	const lAddr, window, perCol = 49664, 4, 1024
	nCol := D / perCol
	rounds := (nCol + 7) / 8
	nblk, rem := lPadded/256, lPadded%256
	for r := 0; r < rounds; r++ {
		valid := min(8, nCol-r*8)
		for row := 2; row < 6; row++ {
			for c := 0; c < valid; c++ {
				q.Write32(coreTile35(row, c), lAddr, uint32(lOut))
			}
		}
		for c := 0; c < valid; c++ {
			w := (r*8+c)*perCol + wOff
			q.Memcpy(2, 2, npuseq.MM2S, shim35(c), 2, 1, [4]uint32{0, 0, 0, uint32(w)}, [4]uint32{1, 1, window, perCol},
				[4]uint32{0, 0, uint32(D), 1}, -1, 0, false, npuseq.NormalCache, 15, true)
		}
		for c := 0; c < valid; c++ {
			x := (r*8 + c) * perCol
			if nblk > 0 {
				q.Memcpy(2, 1, npuseq.MM2S, shim35(c), 3, 0, [4]uint32{0, 0, 0, uint32(x)}, [4]uint32{1, uint32(nblk), 256, perCol},
					[4]uint32{0, uint32(256 * D), uint32(D), 1}, -1, 0, false, npuseq.NormalCache, 15, true)
				q.Memcpy(2, 1, npuseq.MM2S, shim35(c), 3+8, 0, [4]uint32{0, 0, 0, uint32(x + 256*D*nblk)}, [4]uint32{1, 1, uint32(rem), perCol},
					[4]uint32{0, 0, uint32(D), 1}, -1, 0, false, npuseq.NormalCache, 15, true)
			} else {
				q.Memcpy(2, 1, npuseq.MM2S, shim35(c), 3, 0, [4]uint32{0, 0, 0, uint32(x)}, [4]uint32{1, 1, uint32(lPadded), perCol},
					[4]uint32{0, 0, uint32(D), 1}, -1, 0, false, npuseq.NormalCache, 15, true)
			}
		}
		recv := (lOut + 1023) / 1024
		for rr := 0; rr < recv; rr++ {
			bo := uint32(rr%2) * 8
			for c := 0; c < valid; c++ {
				o := (c+r*8)*perCol + rr*1024*D
				n := 1024
				if rr+1 == recv && lOut%1024 != 0 {
					n = lOut % 1024
				}
				q.Memcpy(2, 0, npuseq.S2MM, shim35(c), bo, 0, [4]uint32{0, 0, 0, uint32(o)}, [4]uint32{1, 1, uint32(n), perCol},
					[4]uint32{0, 0, uint32(D), 1}, -1, 0, true, npuseq.NormalCache, 15, true)
			}
			if rr > 0 {
				for c := 0; c < valid; c++ {
					q.Wait(shim35(c), npuseq.S2MM, 0)
				}
			}
		}
		for c := 0; c < valid; c++ {
			q.Wait(shim35(c), npuseq.S2MM, 0)
		}
	}
}

// genMHA is gen_mha_engine_seq(lBegin, lWanted): the prompt's attention for lWanted query rows (a
// multiple of 128) from position lBegin, its heads (16 of hd 256) over the 4 kv heads of the cache of
// maxL positions (argument 2: K rows, V rows from maxL), q from argument 1, y into argument 0.
func genMHA(q *npuseq.Seq, lBegin, lWanted, heads, kvHeads, hd, maxL int) {
	const lc, lBeginAddr, lEndAddr, windowAddr = 16, 61568, 11904, 61600
	qChunks := lWanted / (lc * 8)
	for row := 2; row < 6; row++ {
		for col := 0; col < 8; col++ {
			q.Write32(coreTile35(row, col), lBeginAddr, uint32(lBegin))
			q.Write32(coreTile35(row, col), lEndAddr, uint32(qChunks))
			q.Write32(coreTile35(row, col), windowAddr, uint32(maxL))
		}
	}
	it := func(cu, col int) npuseq.Tile { return shim35(2*cu + col) }
	per := lc * 8
	kvSize := maxL * hd * kvHeads * 2 // K and V
	for head := 0; head < heads/4; head++ {
		for round := 0; round < qChunks; round++ {
			lq := lBegin + round*per
			kvBegin := max(lq-maxL, 0)
			kvEnd := (lq + 2*per - 1) / per * per
			kvLen := kvEnd - kvBegin
			bo := uint32(round%2) * 8
			for cu := 0; cu < 4; cu++ {
				ho := head*4 + cu
				for col := 0; col < 2; col++ {
					y := ho*hd + (round*per+col*lc*4)*hd*heads
					q.Memcpy(2, 0, npuseq.S2MM, it(cu, col), bo, 0, [4]uint32{0, 0, 0, uint32(y)}, [4]uint32{1, 1, 4 * lc, uint32(hd)},
						[4]uint32{0, 0, uint32(hd * heads), 1}, -1, 0, true, npuseq.NormalCache, 15, true)
				}
				qo := ho*hd + round*per*hd*heads
				q.Memcpy(2, 1, npuseq.MM2S, it(cu, 0), bo+1, 0, [4]uint32{0, 0, 0, uint32(qo)}, [4]uint32{1, 1, 4 * lc, uint32(hd)},
					[4]uint32{0, 0, uint32(hd * heads), 1}, -1, 0, false, npuseq.NormalCache, 15, true)
				q.Memcpy(2, 1, npuseq.MM2S, it(cu, 0), bo+2, 1, [4]uint32{0, 0, 0, uint32(qo + lc*4*hd*heads)}, [4]uint32{1, 1, 4 * lc, uint32(hd)},
					[4]uint32{0, 0, uint32(hd * heads), 1}, -1, 0, false, npuseq.NormalCache, 15, true)
			}
			chunk, inChunk := head/kvHeads, head%kvHeads
			k := chunk*maxL*hd*kvHeads + inChunk*hd + kvBegin*hd*kvHeads
			v := k + kvSize/2
			for i, o := range []int{k, v} {
				q.Memcpy(2, 2, npuseq.MM2S, it(1, 1), bo+3+uint32(i), uint32(i), [4]uint32{0, 0, 0, uint32(o)},
					[4]uint32{1, uint32(kvLen / 128), 128, uint32(hd)}, [4]uint32{0, uint32(128 * hd * kvHeads), uint32(hd * kvHeads), 1},
					-1, 0, false, npuseq.NormalCache, 15, true)
			}
			if round > 0 {
				for cu := 0; cu < 4; cu++ {
					for col := 0; col < 2; col++ {
						q.Wait(it(cu, col), npuseq.S2MM, 0)
					}
				}
			}
		}
		for cu := 0; cu < 4; cu++ {
			for col := 0; col < 2; col++ {
				q.Wait(it(cu, col), npuseq.S2MM, 0)
			}
		}
	}
}

// genGDN is generate_gate_delta_net_prefill_sequence(8, 4, 2, 32, 128, L, ceil128 L, 128, 128, 128, 0,
// sOff, betaOff): the prompt's Gated DeltaNet over L rows; argument 0 the state (float32 at sOff
// floats), 1 the convolution's rows (q | k | v), 2 alpha then beta (float32, beta at betaOff floats), 3
// the output.
func genGDN(q *npuseq.Seq, L, sOff, betaOff int) {
	const cols, cts, group, heads, mt, dq, dk, dv = 8, 4, 2, 32, 128, 128, 128, 128
	const rtp, lockBase, lockID = 48128, 0x1F000, 12
	lPad := (L + 127) / 128 * 128
	qkHeads := heads / group
	oStride, abStride := heads*dv, heads
	var sPP, abPP, oPP, sQ, abQ, oQ [cols]int
	waitFull := func(c int, cnt *[cols]int, d npuseq.Dir, ch uint32) {
		if cnt[c] == 2 {
			q.Wait(shim35(c), d, ch)
			cnt[c]--
		}
	}
	pp := func(f *int, a, b uint32) uint32 {
		v := a
		if *f != 0 {
			v = b
		}
		*f ^= 1
		return v
	}
	for r := 0; r < cts; r++ {
		for c := 0; c < cols; c++ {
			t := coreTile35(r+2, c)
			q.Write32(t, rtp, heads/cols)
			q.Write32(t, rtp+4, uint32(L))
			q.Write32(t, lockBase+16*lockID, 1)
		}
	}
	dvCT := dv / cts
	mtOut := mt * dv
	nS := dk * dv * 4 / (mtOut * 2)
	rowStride := qkHeads*dq + qkHeads*dk + heads*dv
	for t := 0; t < heads/cols; t++ {
		for c := 0; c < cols; c++ {
			h := t*cols + c
			waitFull(c, &sQ, npuseq.MM2S, 0)
			q.Memcpy(4, 0, npuseq.MM2S, shim35(c), pp(&sPP[c], 0, 8), 0, [4]uint32{0, 0, 0, uint32(h*dk*dv + sOff)},
				[4]uint32{1, 1, 1, dk * dv}, [4]uint32{0, 0, 0, 1}, -1, 0, true, npuseq.NormalCache, 15, true)
			sQ[c]++
		}
		for cl := 0; cl < lPad; cl += mt {
			for c := 0; c < cols; c++ {
				h := t*cols + c
				g := h / group
				f := abPP[c]
				aBD, qkBD, vBD := uint32(1), uint32(3), uint32(5)
				if f != 0 {
					aBD, qkBD, vBD = 9, 11, 13
				}
				waitFull(c, &abQ, npuseq.MM2S, 1)
				q.Memcpy(4, 2, npuseq.MM2S, shim35(c), aBD, 1, [4]uint32{0, 0, 0, uint32(cl*abStride + h)},
					[4]uint32{1, 2, mt, 1}, [4]uint32{0, uint32(betaOff), uint32(abStride), 1}, -1, 0, false, npuseq.NormalCache, 15, true)
				qo := g*dq + cl*rowStride
				vo := h*dv + qkHeads*dq + qkHeads*dk + cl*rowStride
				q.Memcpy(2, 1, npuseq.MM2S, shim35(c), qkBD, 1, [4]uint32{0, 0, 0, uint32(qo)},
					[4]uint32{1, 2, mt, dq}, [4]uint32{0, uint32(qkHeads * dq), uint32(rowStride), 1}, -1, 0, false, npuseq.NormalCache, 15, true)
				q.Memcpy(2, 1, npuseq.MM2S, shim35(c), vBD, 1, [4]uint32{0, 0, 0, uint32(vo)},
					[4]uint32{1, 1, mt, dv}, [4]uint32{0, 0, uint32(rowStride), 1}, -1, 0, true, npuseq.NormalCache, 15, true)
				abPP[c] ^= 1
				abQ[c]++
				waitFull(c, &oQ, npuseq.S2MM, 0)
				q.Memcpy(2, 3, npuseq.S2MM, shim35(c), pp(&oPP[c], 6, 14), 0, [4]uint32{0, 0, 0, uint32(h*dv + cl*oStride)},
					[4]uint32{1, cts, mt, uint32(dvCT)}, [4]uint32{0, uint32(dvCT), uint32(oStride), 1}, -1, 0, true, npuseq.NormalCache, 15, true)
				oQ[c]++
			}
		}
		for s := 0; s < nS; s++ {
			for c := 0; c < cols; c++ {
				h := t*cols + c
				perCT := mtOut / cts
				dkS := (perCT / 2) / dvCT
				waitFull(c, &oQ, npuseq.S2MM, 0)
				q.Memcpy(4, 0, npuseq.S2MM, shim35(c), pp(&oPP[c], 6, 14), 0, [4]uint32{0, 0, 0, uint32(h*dk*dv + sOff + dkS*dv*s)},
					[4]uint32{1, cts, uint32(dkS), uint32(dvCT)}, [4]uint32{0, uint32(dvCT), dv, 1}, -1, 0, true, npuseq.NormalCache, 15, true)
				oQ[c]++
			}
		}
	}
	most := -1
	for c := 0; c < cols; c++ {
		most = max(most, sQ[c], abQ[c], oQ[c])
	}
	for i := 0; i < most; i++ {
		for c := 0; c < cols; c++ {
			for _, w := range []struct {
				cnt *[cols]int
				d   npuseq.Dir
				ch  uint32
			}{{&sQ, npuseq.MM2S, 0}, {&abQ, npuseq.MM2S, 1}, {&oQ, npuseq.S2MM, 0}} {
				if w.cnt[c] > 0 {
					q.Wait(shim35(c), w.d, w.ch)
					w.cnt[c]--
				}
			}
		}
	}
}

// packX is pack_x: rows (a multiple of 8) of x (bf16 bits, rows of din) as the acc16 matmul's bfp16 x:
// 8 rows a group (din 9 bytes), per 8 columns a 72-byte tile, per row in it 9 bytes: the largest
// biased exponent e of the 8 values, then their mantissas round(v 2^(133 - e)) (to even, saturated to
// int8); a block of e < 6 all zeros.
func packX(dst []byte, x []uint16, rows, din int) {
	parallel(rows/8, func(g int) {
		for r := 0; r < 8; r++ {
			src := x[(8*g+r)*din : (8*g+r+1)*din]
			base := g*din*9 + r*9
			if havePackAVX512 && din%16 == 0 && din > 0 {
				_ = dst[base+(din/8-1)*acc16Tile+8]
				packRowAVX512(&dst[base], &src[0], din/16)
				continue
			}
			for kt := 0; kt < din/8; kt++ {
				v := src[8*kt : 8*kt+8 : 8*kt+8]
				d := dst[base+kt*acc16Tile : base+kt*acc16Tile+9 : base+kt*acc16Tile+9]
				e := uint32(0)
				for _, u := range v {
					e = max(e, uint32(u)>>7&0xFF)
				}
				if e < 6 {
					clear(d)
					continue
				}
				d[0] = byte(e)
				scale := math.Float32frombits((260 - e) << 23)
				for j, u := range v {
					// round to nearest even by adding 1.5 2^23 (|v scale| < 2^8 here): the low bits are q
					f := math.Float32frombits(uint32(u)<<16)*scale + 12582912
					q := int32(math.Float32bits(f)) - 0x4B400000
					d[1+j] = byte(int8(max(-128, min(127, q))))
				}
			}
		}
	})
}
