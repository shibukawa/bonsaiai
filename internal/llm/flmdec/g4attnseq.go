package flmdec

import "github.com/shibukawa/bonsaiai/internal/xdna/npuseq"

// AMD FastFlowLM's standalone Gemma 4 prefill attention overlays (its dev kit's
// FLM_Xclbin/Gemma4/attention_DH_512_prefill and attention_DH_256_prefill, MIT, built for
// GEMMA4_E4B): the whole array, units of 4 columns (head dim 512, 2 units) or 2 (256, 4 units),
// each on its own q head, 128 positions a round; the units of a round read the same kv head. Their
// sequences (host/seq_gen.hpp gen_seq_1_4) are checked word for word (testdata/g4attn_gold.bin.gz,
// tools/amd/flm/gemma4-attn-gold.cpp). Powered by FastFlowLM (https://github.com/ROCm/FastFlowLM).

// G4Attn is one of the two overlays' geometry.
type G4Attn struct {
	DH, LC, Units, Cols      int
	LBegin, LEnd, WindowAddr uint32
	KVTile                   npuseq.Tile // the shim the keys and values come in on
	KBD, VBD                 uint32
	QOuter                   bool // q's second pair of slices on the unit's last column (DH 512)
}

var (
	G4Attn512 = G4Attn{512, 8, 2, 4, 59520, 11520, 59552, npuseq.Tile{Col: 2}, 5, 6, true}
	G4Attn256 = G4Attn{256, 16, 4, 2, 61568, 11904, 61600, npuseq.Tile{Col: 3}, 3, 4, false}
)

// G4Attn2Seq is gen_seq_1_4(L_begin, L_end, ..., window, lc, DH, Heads, GQA, ...): o (argument 0)
// = the attention of q (argument 1; rows of heads heads of DH) for the positions [lb, le)
// (multiples of 128) over the keys and values (argument 2: a position's key row every kvRow
// elements, of its kv heads side by side; its value row kvGap after it), q head h reading kv head
// h / grp, within a window of win (0: causal only); base, where given, the position of the buffer's
// first row.
func G4Attn2Seq(q *npuseq.Seq, a G4Attn, lb, le, win, heads, grp, kvRow, kvGap int, base ...int) {
	use := le
	if win > 0 {
		use = win
	}
	for row := 2; row < 6; row++ {
		for col := 0; col < 8; col++ {
			t := npuseq.Tile{Col: uint32(col), Row: uint32(row)}
			q.Write32(t, a.LBegin, uint32(lb))
			q.Write32(t, a.LEnd, uint32(le))
			q.Write32(t, a.WindowAddr, uint32(use))
		}
	}
	DH, lc := a.DH, a.LC
	per := lc * 128 / lc // 128 positions a round (lc 16 x 8, lc 8 x 16)
	rounds := (le - lb + per - 1) / per
	IT := func(u, c int) npuseq.Tile { return npuseq.Tile{Col: uint32(u*a.Cols + c)} }
	for h := 0; h < heads/a.Units; h++ {
		for r := 0; r < rounds; r++ {
			Lq := lb + r*per
			kb := max(Lq-use, 0)
			kl := Lq - kb + per
			bo := uint32(r%2) * 8
			for u := 0; u < a.Units; u++ {
				ho := h*a.Units + u
				for c := 0; c < a.Cols; c++ {
					yo := ho*DH + (r*per+c*lc*4)*DH*heads
					q.Memcpy(2, 0, npuseq.S2MM, IT(u, c), bo, 0, at(yo), [4]uint32{1, 1, uint32(4 * lc), uint32(DH)},
						[4]uint32{0, 0, uint32(DH * heads), 1}, -1, 0, true, npuseq.NormalCache, 15, true)
				}
				qo := ho*DH + r*per*DH*heads
				sz, st := [4]uint32{1, 1, uint32(lc * 4), uint32(DH)}, [4]uint32{0, 0, uint32(DH * heads), 1}
				q.Memcpy(2, 1, npuseq.MM2S, IT(u, 0), bo+1, 0, at(qo), sz, st, -1, 0, false, npuseq.NormalCache, 15, true)
				q.Memcpy(2, 1, npuseq.MM2S, IT(u, 0), bo+2, 1, at(qo+lc*4*DH*heads), sz, st, -1, 0, false, npuseq.NormalCache, 15, true)
				if a.QOuter {
					q.Memcpy(2, 1, npuseq.MM2S, IT(u, 3), bo+3, 0, at(qo+lc*8*DH*heads), sz, st, -1, 0, false, npuseq.NormalCache, 15, true)
					q.Memcpy(2, 1, npuseq.MM2S, IT(u, 3), bo+4, 1, at(qo+lc*12*DH*heads), sz, st, -1, 0, false, npuseq.NormalCache, 15, true)
				}
			}
			kvh := h / (grp / a.Units)
			ko := kvh*DH + kb*kvRow
			if len(base) > 0 { // the buffer's first row is position base[0]
				ko -= base[0] * kvRow
			}
			sz := [4]uint32{1, uint32(kl / 128), 128, uint32(DH)}
			st := [4]uint32{0, uint32(128 * kvRow), uint32(kvRow), 1}
			q.Memcpy(2, 2, npuseq.MM2S, a.KVTile, bo+a.KBD, 0, at(ko), sz, st, -1, 0, false, npuseq.NormalCache, 15, true)
			q.Memcpy(2, 2, npuseq.MM2S, a.KVTile, bo+a.VBD, 1, at(ko+kvGap), sz, st, -1, 0, false, npuseq.NormalCache, 15, true)
			if r > 0 {
				for u := 0; u < a.Units; u++ {
					for c := 0; c < a.Cols; c++ {
						q.Wait(IT(u, c), npuseq.S2MM, 0)
					}
				}
			}
		}
		for u := 0; u < a.Units; u++ {
			for c := 0; c < a.Cols; c++ {
				q.Wait(IT(u, c), npuseq.S2MM, 0)
			}
		}
	}
}
