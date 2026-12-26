package flmdec

import (
	"math"

	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// AMD FastFlowLM's 8-column Q4_1 prefill GEMM (its dev kit's FLM_Xclbin/dequant_mm_Q4_1_bfp16,
// MIT, built for GEMMA4_E4B): Y (L x Dout bf16) = act(X W^T), the weights the decode layers'
// Q4_1 images as they are (64-row slabs), X as bfp16ebs8 tiles the host packs (packXBFP), each
// weight tile dequantized once into block float. Its sequence and the packing are checked word
// for word against its host code (testdata/g4mm_gold.bin.gz, tools/amd/flm/gemma4-mm-gold.cpp).
// Powered by FastFlowLM (https://github.com/ROCm/FastFlowLM).

const (
	g4fKEven, g4fActEven = 53760, 53824
	g4fKOdd, g4fActOdd   = 61952, 62016
)

// G4FastMMSeq is gen_dequant_mm_512(L, Din, Dout, weight_offset, out_offset, act): y (argument
// 0, from element yOff, rows of Dout) = act(x W^T), x (argument 1) the packXBFP of L x Din, W
// (argument 2) Q4_1 rows from byte wOff, 512 output rows a round (8 slabs of 64, one a column
// pair's half); slabs, where not nil, is the byte offset in W of round j's 8 slabs (in place of
// wOff + j's). L a multiple of 512, Din of 512, Dout of 512.
func G4FastMMSeq(q *npuseq.Seq, L, Din, Dout, wOff, yOff, act int, slabs func(j int) int) {
	const dm, dk, dn, cols = 128, 512, 64, 8
	q41 := func(n int) int { return n * 5 / 8 }
	kDiv := Din / dk
	for row := 2; row < 6; row += 2 {
		for c := 0; c < cols; c++ {
			t := npuseq.Tile{Col: uint32(c), Row: uint32(row)}
			q.Write32(t, g4fKEven, uint32(kDiv))
			q.Write32(t, g4fActEven, uint32(act))
		}
	}
	for row := 3; row < 6; row += 2 {
		for c := 0; c < cols; c++ {
			t := npuseq.Tile{Col: uint32(c), Row: uint32(row)}
			q.Write32(t, g4fKOdd, uint32(kDiv))
			q.Write32(t, g4fActOdd, uint32(act))
		}
	}
	const xSlab = dm * dk * 9 / 8
	xBlock := kDiv * xSlab
	mDiv, nDiv := L/(dm*4), Dout/dn/cols
	IT := func(c int) npuseq.Tile { return npuseq.Tile{Col: uint32(c)} }
	for i := 0; i < mDiv; i++ {
		for j := 0; j < nDiv; j++ {
			round := i*nDiv + j
			bo := uint32(round%2) * 8
			yo := i*dm*4*Dout + j*dn*cols
			wo := q41(j*dn*Din*cols) + wOff
			if slabs != nil {
				wo = slabs(j)
			}
			for c := 0; c < 4; c++ {
				q.Memcpy(1, 2, npuseq.MM2S, IT(c), 2+bo, 1, at(wo+q41(c*dn*Din)), lin(q41(dn*Din)), one4, -1, 0, false, npuseq.AggressiveCache, 15, true)
				q.Memcpy(1, 2, npuseq.MM2S, IT(c+4), 4+bo, 1, at(wo+q41(c*dn*Din)+q41(4*dn*Din)), lin(q41(dn*Din)), one4, -1, 0, false, npuseq.AggressiveCache, 15, true)
				q.Memcpy(2, 0, npuseq.S2MM, IT(c), bo, 0, at(yo+c*dm*Dout+yOff), [4]uint32{1, 1, dm, dn * 4},
					[4]uint32{0, 0, uint32(Dout), 1}, -1, 0, true, npuseq.NormalCache, 15, true)
				q.Memcpy(2, 0, npuseq.S2MM, IT(c+4), 3+bo, 0, at(yo+c*dm*Dout+4*dn+yOff), [4]uint32{1, 1, dm, dn * 4},
					[4]uint32{0, 0, uint32(Dout), 1}, -1, 0, true, npuseq.NormalCache, 15, true)
				q.Memcpy(1, 1, npuseq.MM2S, IT(2*c), 1+bo, 0, at((i*4+c)*xBlock), lin(xBlock), one4, -1, 0, false, npuseq.NormalCache, 15, true)
			}
			if round > 0 {
				for r := 0; r < 4; r++ {
					q.Wait(IT(r), npuseq.S2MM, 0)
					q.Wait(IT(r+4), npuseq.S2MM, 0)
				}
			}
		}
	}
	for r := 0; r < 4; r++ {
		q.Wait(IT(r), npuseq.S2MM, 0)
		q.Wait(IT(r+4), npuseq.S2MM, 0)
	}
}

// g4XBFPBytes is packXBFP's bytes for rows (a multiple of 128) of K.
func g4XBFPBytes(rows, K int) int { return rows * K * 9 / 8 }

// bfpBlock8 is bfp16_block8: 8 values as a shared exponent byte and 8 two's complement mantissa
// bytes, truncated (the core's conversion's arithmetic).
func bfpBlock8(v *[8]float32, out []byte) {
	_ = out[8]
	var b [8]uint32
	maxExp := uint32(0)
	for e, x := range v {
		b[e] = math.Float32bits(x)
		maxExp = max(maxExp, b[e]>>23&0xFF)
	}
	out[0] = byte(maxExp)
	for e, u := range b {
		exp := u >> 23 & 0xFF
		m := int32(u&0x007FFFFF | b2u(exp != 0)<<23)
		sg := int32(u) >> 31 // 0, or -1 for a negative value: the mantissa's two's complement
		m = (m ^ sg) - sg
		q := int32(int8(m >> 17))
		out[1+e] = byte(q >> min(maxExp-exp, 31))
	}
}

// packXBFP is pack_x_bfp: x (rows x K f32, the first valid rows, the rest zero) as the GEMM eats
// it: each 128-row block's K / 512 slabs of 1024 tiles of 8 rows x 8 k (72 bytes), ordered
// [k slice of 256][16-row group][k half of 128][k tile][8-row half of the group]. With AVX-512 a
// tile's 8 rows at once (bfpBlocksAVX512).
func packXBFP(out []byte, x []float32, valid, rows, K int) {
	if !havePackAVX512 {
		packXBFPFn(out, valid, rows, K, func(r, k0 int, v *[8]float32) { copy(v[:], x[r*K+k0:r*K+k0+8]) })
		return
	}
	const slab = 128 * 512 * 9 / 8
	ks := K / 512
	if valid > 0 {
		_ = x[valid*K-1]
	}
	g4Parallel(rows/128*ks, func(n int) {
		blk, sl := n/ks, n%ks
		p := out[n*slab : (n+1)*slab]
		o := 0
		for j := 0; j < 2; j++ {
			for i := 0; i < 8; i++ {
				for v := 0; v < 2; v++ {
					for kt := 0; kt < 16; kt++ {
						k0 := sl*512 + j*256 + v*128 + kt*8
						for z := 0; z < 2; z++ {
							r0 := blk*128 + i*16 + z*8
							switch {
							case r0+8 <= valid:
								bfpBlocksAVX512(&p[o], &x[r0*K+k0], K, 8)
							case r0 >= valid:
								clear(p[o : o+72])
							default:
								var vals [8]float32
								for r := 0; r < 8; r++ {
									if r0+r < valid {
										copy(vals[:], x[(r0+r)*K+k0:])
										bfpBlock8(&vals, p[o+9*r:o+9*r+9])
									} else {
										clear(p[o+9*r : o+9*r+9])
									}
								}
							}
							o += 72
						}
					}
				}
			}
		}
	})
}

// packXBFPFn is packXBFP of the values get gives: row r's 8 from column k0 (valid rows only).
func packXBFPFn(out []byte, valid, rows, K int, get func(r, k0 int, v *[8]float32)) {
	const slab = 128 * 512 * 9 / 8
	ks := K / 512
	g4Parallel(rows/128*ks, func(n int) {
		blk, sl := n/ks, n%ks
		p := out[n*slab : (n+1)*slab]
		var vals [8]float32
		o := 0
		for j := 0; j < 2; j++ {
			for i := 0; i < 8; i++ {
				for v := 0; v < 2; v++ {
					for kt := 0; kt < 16; kt++ {
						k0 := sl*512 + j*256 + v*128 + kt*8
						for z := 0; z < 2; z++ {
							r0 := blk*128 + i*16 + z*8
							for r := 0; r < 8; r++ {
								if r0+r < valid {
									get(r0+r, k0, &vals)
									bfpBlock8(&vals, p[o:o+9])
								} else {
									clear(p[o : o+9])
									p[o] = 0
								}
								o += 9
							}
						}
					}
				}
			}
		}
	})
}

// packXBFP16 is packXBFP of bf16 rows a (rows x K, the first valid rows), or with b not nil the
// products of a's and b's.
func packXBFP16(out []byte, a, b []uint16, valid, rows, K int) {
	if !havePackAVX512 {
		packXBFPFn(out, valid, rows, K, func(r, k0 int, v *[8]float32) {
			for e := range v {
				v[e] = bf16f(a[r*K+k0+e])
				if b != nil {
					v[e] *= bf16f(b[r*K+k0+e])
				}
			}
		})
		return
	}
	const slab = 128 * 512 * 9 / 8
	ks := K / 512
	if valid > 0 {
		_ = a[valid*K-1]
		if b != nil {
			_ = b[valid*K-1]
		}
	}
	g4Parallel(rows/128*ks, func(n int) {
		blk, sl := n/ks, n%ks
		p := out[n*slab : (n+1)*slab]
		o := 0
		var vals [8]float32
		for j := 0; j < 2; j++ {
			for i := 0; i < 8; i++ {
				for v := 0; v < 2; v++ {
					for kt := 0; kt < 16; kt++ {
						k0 := sl*512 + j*256 + v*128 + kt*8
						for z := 0; z < 2; z++ {
							r0 := blk*128 + i*16 + z*8
							switch {
							case r0+8 <= valid:
								var bp *uint16
								if b != nil {
									bp = &b[r0*K+k0]
								}
								bfpBlocksBF16AVX512(&p[o], &a[r0*K+k0], bp, K, 8)
							case r0 >= valid:
								clear(p[o : o+72])
							default:
								for r := 0; r < 8; r++ {
									if r0+r < valid {
										for e := range vals {
											vals[e] = bf16f(a[(r0+r)*K+k0+e])
											if b != nil {
												vals[e] *= bf16f(b[(r0+r)*K+k0+e])
											}
										}
										bfpBlock8(&vals, p[o+9*r:o+9*r+9])
									} else {
										clear(p[o+9*r : o+9*r+9])
									}
								}
							}
							o += 72
						}
					}
				}
			}
		}
	})
}
