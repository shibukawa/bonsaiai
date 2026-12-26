package flmdec

import "github.com/shibukawa/bonsaiai/internal/xdna/npuseq"

// The instruction sequences of AMD FastFlowLM's fused Gemma 4 prefill overlay (its dev kit's
// FLM_Xclbin/Gemma4/fused_prefill, MIT: one xclbin, three regions: the Q4_1 dequant + matmul on
// columns 1-6, the full attention (head dim 512) on column 0, the sliding attention (head dim 256,
// a window) on column 7), as its generators write them (host/seq_gen.hpp gen_dequant_mm_512,
// gen_attn_column), and its bf16 weights' packing (host/bf16_pack.hpp): checked word for word
// against them (testdata/g4pre_gold.bin.gz, tools/amd/flm/gemma4-pre-gold.cpp; the matmul's and
// the packing's: the attention's host code predates the design's k and v on channels of their own,
// G4AttnSeq). The attention is generalized to grouped heads: a q head h reads kv head kv(h).
// Powered by FastFlowLM (https://github.com/ROCm/FastFlowLM).

// the fused overlay's RTP addresses (its build's rtp_addresses.txt): the mm cores of the even and
// odd rows, the attention cores
const (
	g4pKEven, g4pActEven, g4pQTEven = 53248, 21632, 38016
	g4pKOdd, g4pActOdd, g4pQTOdd    = 8192, 41088, 53376
)

var g4pXCols = [4]uint32{1, 2, 4, 5}

// g4wStream is the bytes a weight tile of elems costs on the wire: q4_1's, or bf16's four times it.
func g4wStream(elems int, bf bool) int {
	n := elems * 5 / 8
	if bf {
		return 4 * n
	}
	return n
}

// G4MMSeq is gen_dequant_mm_512(L, Din, Dout, weight_offset, out_offset, act, bf16): y (argument 0,
// L x Dout bf16 from out element yOff) = x (argument 1, L x Din bf16) times the weights (argument
// 2: Q4_1 rows as the decode layer's, reorder_cpy's pairs, from byte wOff; or bf16 packed by
// packBF16MM), act 0 none, 1 SiLU, 2 GELU. L a multiple of 128, Din of 256, Dout of 128 (at
// least 384). slab, where not nil, is the weights' 64-row slab that output slab s reads (a
// call over every other 512 rows of the MLP's up | gate phases).
func G4MMSeq(q *npuseq.Seq, L, Din, Dout, wOff, yOff, act int, bf bool, slab func(s int) int) {
	const dm, dk, dn, columns, perRound = 32, 256, 64, 6, 3
	IT := func(c int) npuseq.Tile { return npuseq.Tile{Col: uint32(1 + c)} }
	kDiv := Din / dk
	pairs := Dout / (dn * 2)
	qt := uint32(0)
	if bf {
		qt = 1
	}
	for row := 2; row < 6; row += 2 {
		for c := 0; c < columns; c++ {
			t := npuseq.Tile{Col: uint32(1 + c), Row: uint32(row)}
			q.Write32(t, g4pKEven, uint32(kDiv))
			q.Write32(t, g4pActEven, uint32(act))
			q.Write32(t, g4pQTEven, qt)
		}
	}
	for row := 3; row < 6; row += 2 {
		for c := 0; c < columns; c++ {
			t := npuseq.Tile{Col: uint32(1 + c), Row: uint32(row)}
			q.Write32(t, g4pKOdd, uint32(kDiv))
			q.Write32(t, g4pActOdd, uint32(act))
			q.Write32(t, g4pQTOdd, qt)
		}
	}
	mDiv := L / (dm * 4)
	roundsN := (pairs + perRound - 1) / perRound
	round := 0
	for i := 0; i < mDiv; i++ {
		xOff := i * dm * 4 * Din
		mOff := i * dm * 4 * Dout
		for r := 0; r < roundsN; r++ {
			base := min(r*perRound, pairs-perRound)
			bo := uint32(round%2) * 8
			for c := 0; c < columns; c++ {
				sl := base*2 + c
				if slab != nil {
					sl = slab(sl)
				}
				q.Memcpy(1, 2, npuseq.MM2S, IT(c), 2+bo, 1, at(wOff+g4wStream(sl*dn*Din, bf)), lin(g4wStream(dn*Din, bf)), one4, -1, 0, false, npuseq.AggressiveCache, 15, true)
			}
			for rb := 0; rb < 4; rb++ {
				q.Memcpy(2, 1, npuseq.MM2S, npuseq.Tile{Col: g4pXCols[rb]}, 1+bo, 0, at(xOff+rb*dm*Din),
					[4]uint32{1, uint32(kDiv), dm, dk}, [4]uint32{0, dk, uint32(Din), 1}, -1, 0, false, npuseq.NormalCache, 15, true)
			}
			for a := 0; a < 2; a++ {
				for b := 0; b < perRound; b++ {
					g := a*perRound + b
					off := yOff + mOff + 2*a*dm*Dout + (base+b)*2*dn
					q.Memcpy(2, 0, npuseq.S2MM, IT(g), 0+bo, 0, at(off), [4]uint32{1, 2, dm, 2 * dn},
						[4]uint32{0, uint32(dm * Dout), uint32(Dout), 1}, -1, 0, true, npuseq.NormalCache, 15, true)
				}
			}
			if round > 0 {
				for g := 0; g < columns; g++ {
					q.Wait(IT(g), npuseq.S2MM, 0)
				}
			}
			round++
		}
	}
	for g := 0; g < columns; g++ {
		q.Wait(IT(g), npuseq.S2MM, 0)
	}
}

// G4AttnCol is an attention column of the fused overlay (seq_gen.hpp attn_col_cfg) and the mm
// column whose shim and memtile carry its q (iron/fused_prefill_aie.py Q_COLS).
type G4AttnCol struct {
	Col, QCol, LQ, LK, DH    int
	LBegin, LEnd, WindowAddr uint32
}

var (
	G4AttnFull = G4AttnCol{0, 3, 8, 64, 512, 57472, 11392, 42112}
	G4AttnSWA  = G4AttnCol{7, 6, 16, 128, 256, 57856, 11392, 45184}
)

func (c G4AttnCol) kvBegin(Lq, win int) int { return max(Lq-win, 0) / c.LK * c.LK }

func (c G4AttnCol) kvBlocks(Lq, win int) int {
	return (Lq + 4*c.LQ - c.kvBegin(Lq, win) + c.LK - 1) / c.LK
}

// G4AttnSeq drives an attention column of the dev kit's fused overlay as its IRON design
// (iron/attn_tile.py at c8106a2) wires it, which its host seq_gen.hpp predates: q in from the
// shim of c.QCol (MM2S 0, relayed by that column's memtile to the four cores), k and v on the
// attention column's shim MM2S 0 and 1 (the memtile pairs a block of each), o out on its S2MM 0.
// The outputs o (argument 0) of the q heads heads (each q head h at h DH of a row of rowHeads
// heads; argument 1) for the positions [lb, le) (multiples of 4 LQ; q's and o's rows from 0),
// over the keys and values (argument 2: a position's key row of nd heads every kvRow elements,
// its value row kvGap after it) of kv(h), within a window of win (>= le: causal only); the core
// takes the blocks of keys from kvBegin, kvBlocks of them.
func G4AttnSeq(q *npuseq.Seq, c G4AttnCol, lb, le, win int, heads []int, rowHeads, nd int, kv func(h int) int, kvRow, kvGap int, base ...int) {
	IT, QT := npuseq.Tile{Col: uint32(c.Col)}, npuseq.Tile{Col: uint32(c.QCol)}
	qb, DH := 4*c.LQ, c.DH
	for row := 2; row < 6; row++ {
		t := npuseq.Tile{Col: uint32(c.Col), Row: uint32(row)}
		q.Write32(t, c.LBegin, uint32(lb))
		q.Write32(t, c.LEnd, uint32(le))
		q.Write32(t, c.WindowAddr, uint32(win))
	}
	rounds := (le - lb) / qb
	r := 0
	for _, h := range heads {
		for rr := 0; rr < rounds; rr, r = rr+1, r+1 {
			Lq := lb + rr*qb
			kb, nb := c.kvBegin(Lq, win), c.kvBlocks(Lq, win)
			bo := uint32(r%2) * 8
			qo := h*DH + rr*qb*DH*rowHeads
			q.Memcpy(2, 0, npuseq.S2MM, IT, bo, 0, at(qo), [4]uint32{1, 1, uint32(qb), uint32(DH)},
				[4]uint32{0, 0, uint32(DH * rowHeads), 1}, -1, 0, true, npuseq.NormalCache, 15, true)
			q.Memcpy(2, 1, npuseq.MM2S, QT, bo+1, 0, at(qo), [4]uint32{1, 1, uint32(qb), uint32(DH)},
				[4]uint32{0, 0, uint32(DH * rowHeads), 1}, -1, 0, false, npuseq.NormalCache, 15, true)
			ko := kv(h)*DH + kb*kvRow
			if len(base) > 0 {
				ko -= base[0] * kvRow
			}
			sz := [4]uint32{1, uint32(nb), uint32(c.LK), uint32(DH)}
			st := [4]uint32{0, uint32(c.LK * kvRow), uint32(kvRow), 1}
			q.Memcpy(2, 2, npuseq.MM2S, IT, bo+2, 0, at(ko), sz, st, -1, 0, false, npuseq.NormalCache, 15, true)
			q.Memcpy(2, 2, npuseq.MM2S, IT, bo+3, 1, at(ko+kvGap), sz, st, -1, 0, false, npuseq.NormalCache, 15, true)
			if r > 0 {
				q.Wait(IT, npuseq.S2MM, 0)
			}
		}
	}
	q.Wait(IT, npuseq.S2MM, 0)
}

// G4PromptMaxL is the positions the prompt path reaches (the caches' longest).
const G4PromptMaxL = 1 << 17

// packBF16MM is bf16_pack::pack: w (Dout x Din, Dout a multiple of 64, Din of 256) as the fused
// mm's bf16 mode streams it: by 64-row slab, k slice, 32-row half, a tile in mmul B order
// ([n/8][k/8][k%8][n%8]) cut in four packets of 5120 bytes (the even core's 2048, the odd's
// 2048, 1024 of padding). dst holds Dout Din 5/2 bytes.
func packBF16MM(dst []byte, w []float32, Dout, Din int) {
	const tile, plane, packet = 32 * 256, 1024, 2560
	var t [tile]uint16
	p := 0
	for s := 0; s < Dout/64; s++ {
		for ks := 0; ks < Din/256; ks++ {
			for sub := 0; sub < 2; sub++ {
				n0 := s*64 + sub*32
				for n := 0; n < 32; n++ {
					src := w[(n0+n)*Din+ks*256:]
					for k := 0; k < 256; k++ {
						t[(n/8)*(256/8)*64+(k/8)*64+(k%8)*8+n%8] = bf16(src[k])
					}
				}
				for qq := 0; qq < 4; qq++ {
					pk := dst[2*p : 2*(p+packet)]
					clear(pk)
					for i := 0; i < plane; i++ {
						pk[2*i], pk[2*i+1] = byte(t[qq*plane+i]), byte(t[qq*plane+i]>>8)
						v := t[tile/2+qq*plane+i]
						pk[2*(plane+i)], pk[2*(plane+i)+1] = byte(v), byte(v>>8)
					}
					p += packet
				}
			}
		}
	}
}
