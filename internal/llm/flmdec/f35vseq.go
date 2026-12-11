package flmdec

import "github.com/shibukawa/bonsaiai/internal/xdna/npuseq"

// The instruction sequences of AMD FastFlowLM's Qwen3.5-4B verify overlay (its dev kit's
// FLM_Xclbin/Qwen3_5/verify_switches, MIT: the Gated DeltaNet and attention layers over 8 rows and the
// 8-row q4_k LM head, one hardware context switched between them), as its engine writes them
// (FLM_DLL/detail/qwen3_5vl_npu/verify: gen_gdn_seq, gen_attn_seq, lm8's), checked word for word
// against that code's (testdata/q35_gold.bin.gz). The layers' runs bind the decode's own buffers:
// argument 1 the projections, 2 the norms, 4 the state (Gated DeltaNet) or the keys and values
// (attention); argument 0 is the verify's rows (f35VRows slots of 8 x D), 3 a Gated DeltaNet layer's
// verify buffer (f35VAux) or an attention layer's rope rows.

const (
	f35VL     = 8 // rows a verify pass checks: the anchor and 7 drafts
	f35VG     = 2 // the attention's rows a replayed chunk scores (ATTN_G)
	f35VChunk = 16
	f35VQK    = 57344 // the attention cores' key count (RTP)
	f35VKV    = 36864
)

var (
	f35VXYRg = npuseq.Tile{Col: 3}                                                                    // the Gated DeltaNet's
	f35VXYRa = npuseq.Tile{Col: 2}                                                                    // the attention's
	f35VQKc  = [4]npuseq.Tile{{Col: 4, Row: 2}, {Col: 4, Row: 4}, {Col: 5, Row: 2}, {Col: 5, Row: 4}} // CT04 CT24 CT05 CT25
	f35VKVc  = [4]npuseq.Tile{{Col: 4, Row: 3}, {Col: 4, Row: 5}, {Col: 5, Row: 3}, {Col: 5, Row: 5}} // CT14 CT34 CT15 CT35
)

// f35VAux is a Gated DeltaNet layer's verify buffer (gdn_layout, in bf16 elements): its conv taps
// and gated norm, the bias block (A and dt as f32) and the alpha | beta q8_0 chunks, then what the pass
// writes: every accept length's convolution rows and the arena, per (head, row) k | alpha | v | beta
// | q.
type f35VAux struct {
	convW, abBias, abAlpha, abBeta int
	convOut, convOutN              int
	arena, arenaN, words           int
	triplet, block                 int
	conv, sOff, sWords             int // the state buffer's: its convolution rows, S
}

func (s F35Shape) vaux() f35VAux {
	var a f35VAux
	lq, lv := s.LinKH*s.LinQK, s.LinVH*s.LinV
	qkv := 2*lq + lv
	vhp := s.LinVH // v heads padded (32 already)
	line := func(w int) int { return (w + 31) / 32 * 32 }
	a.convW = s.Conv*qkv + s.LinV
	a.abBias = a.convW
	a.abAlpha = a.abBias + f35Q8/2
	a.abBeta = a.abAlpha + q8Bytes(vhp, s.D)/2
	a.convOut = line(a.abBeta + q8Bytes(vhp, s.D)/2)
	a.convOutN = (f35VL + s.Conv - 2) * qkv
	a.triplet = s.LinV + 2
	a.block = 3 * a.triplet
	a.arena = line(a.convOut + a.convOutN)
	a.arenaN = vhp * f35VL * a.block
	a.words = line(a.arena + a.arenaN)
	a.conv = (s.Conv - 1) * qkv
	a.sOff = a.conv
	a.sWords = s.LinVH * s.LinV * s.LinQK * 2
	return a
}

// vMoveWeights is the verify's _move_weights: 512 rows a round, its BDs' parity from 0 in every
// projection, drained at its end.
func vMoveWeights(q *npuseq.Seq, dout, din, wOff int) {
	block := f35Q4K / 2
	bpr := din / 256
	rounds := dout / 32 / 16
	base := wOff / 2
	wait := func() {
		for col := 0; col < 4; col++ {
			q.Wait(f35MVM[col], npuseq.MM2S, 0)
			q.Wait(f35MVM[col], npuseq.MM2S, 1)
		}
	}
	for r := 0; r < rounds; r++ {
		bd := uint32(r%2) * 8
		for col := 0; col < 4; col++ {
			mc(q, f35ArgW, npuseq.MM2S, f35MVM[col], 1+bd, 0, (r*16+col*4)*block*bpr+base, 2*bpr*block, -1, true, npuseq.AggressiveCache)
			mc(q, f35ArgW, npuseq.MM2S, f35MVM[col], 2+bd, 1, (r*16+col*4+2)*block*bpr+base, 2*bpr*block, -1, true, npuseq.AggressiveCache)
		}
		if r > 0 {
			wait()
		}
	}
	wait()
}

// VerifyGDN is gen_gdn_seq: a Gated DeltaNet layer over the 8 rows at element xIn of argument 0, its
// output to xOut.
func (f *f35Seq) VerifyGDN(q *npuseq.Seq, xIn, xOut int) {
	s, l := f.s, f.l
	a := s.vaux()
	L, D := f35VL, s.D
	lv := s.LinVH * s.LinV
	q.Memcpy(2, f35ArgX, npuseq.MM2S, f35VXYRg, 0, 0, at(xIn), lin(L*D), one4, 0, 0, false, npuseq.AggressiveCache, 15, true)
	q.Memcpy(2, f35ArgRMS, npuseq.MM2S, f35VXYRg, 1, 1, at(0), lin(2*D), one4, 0, 0, false, npuseq.AggressiveCache, 15, true)
	heads := s.LinVH
	q.Memcpy(2, f35ArgRope, npuseq.S2MM, f35IT5, 11, 1, at(a.arena+s.LinV),
		[4]uint32{uint32(L), 2, uint32(heads), 2}, [4]uint32{uint32(a.block), uint32(a.triplet), uint32(L * a.block), 1},
		-1, 0, true, npuseq.NormalCache, 15, true)
	it6 := npuseq.Tile{Col: 6}
	q.Memcpy(2, f35ArgRope, npuseq.S2MM, it6, 4, 0, at(a.arena),
		[4]uint32{uint32(L), uint32(s.LinVH), 3, uint32(s.LinV)}, [4]uint32{uint32(a.block), uint32(L * a.block), uint32(a.triplet), 1},
		-1, 0, true, npuseq.NormalCache, 15, true)
	split := 512
	if D%1024 == 0 {
		split = 1024
	}
	q.Memcpy(2, f35ArgX, npuseq.S2MM, f35VXYRg, 9, 1, at(xOut),
		[4]uint32{uint32(L), 1, uint32(D / split), uint32(split)}, [4]uint32{uint32(D), 0, uint32(split), 1},
		-1, 0, true, npuseq.NormalCache, 15, true)
	mc(q, f35ArgRope, npuseq.S2MM, f35IT5, 14, 0, a.convOut, a.convOutN, -1, true, npuseq.NoCache)
	mc(q, f35ArgKV, npuseq.MM2S, f35IT4, 2, 0, a.sOff, a.sWords, -1, false, npuseq.NoCache)
	mc(q, f35ArgRope, npuseq.MM2S, f35IT5, 2, 1, 0, a.convW, -1, true, npuseq.NoCache)
	q.Wait(f35IT5, npuseq.MM2S, 1)
	mc(q, f35ArgKV, npuseq.MM2S, f35IT5, 2, 1, 0, a.conv, -1, true, npuseq.NoCache)
	q.Wait(f35IT5, npuseq.MM2S, 1)
	blocks := 1 + (2*s.LinVH/32)*(D/256)
	for t := 0; t < L; t++ {
		mc(q, f35ArgRope, npuseq.MM2S, f35IT5, 13, 0, a.abBias, f35Q8/2*blocks, -1, true, npuseq.AggressiveCache)
		q.Wait(f35IT5, npuseq.MM2S, 0)
	}
	lq := s.LinKH * s.LinQK
	vMoveWeights(q, 2*lq+lv, D, l.qkv)
	vMoveWeights(q, lv, D, l.z)
	q.Wait(it6, npuseq.S2MM, 0)
	q.Wait(f35IT5, npuseq.S2MM, 1)
	mc(q, f35ArgRope, npuseq.MM2S, f35IT4, 4, 1, a.arena, s.LinVH*L*a.block, -1, false, npuseq.NoCache)
	vMoveWeights(q, D, lv, l.out)
	q.Wait(f35IT5, npuseq.S2MM, 0)
	vMoveWeights(q, 2*s.Inter, D, l.up)
	vMoveWeights(q, D, s.Inter, l.down)
	q.Wait(f35VXYRg, npuseq.S2MM, 1)
}

// VerifyAttention is gen_attn_seq: an attention layer over the 8 rows at element xIn, ctx positions
// before them (their keys and values written at ctx..ctx+7), its output to xOut.
func (f *f35Seq) VerifyAttention(q *npuseq.Seq, ctx, xIn, xOut int) {
	s, l := f.s, f.l
	L, D := f35VL, s.D
	for c := 0; c < 4; c++ {
		q.Write32(f35VQKc[c], f35VQK, uint32(ctx+L))
		q.Write32(f35VKVc[c], f35VKV, uint32(ctx+L))
	}
	q.Memcpy(2, f35ArgX, npuseq.MM2S, f35VXYRa, 0, 0, at(xIn), lin(L*D), one4, 0, 0, false, npuseq.AggressiveCache, 15, true)
	q.Memcpy(2, f35ArgRMS, npuseq.MM2S, f35VXYRa, 1, 1, at(0), lin(2*D), one4, 0, 0, false, npuseq.AggressiveCache, 15, true)
	rot := s.DH / 4 // the rotary dims (a quarter of the head)
	mc(q, f35ArgRope, npuseq.MM2S, f35Attn, 3, 0, 0, L*rot+2*s.DH, -1, false, npuseq.NoCache)
	dk := s.KVHeads * s.DH
	width := 2 * s.DH
	cols := [2]npuseq.Tile{f35IT4, f35IT5}
	for c := 0; c < 2; c++ {
		h := c * width
		q.Memcpy(2, f35ArgKV, npuseq.S2MM, cols[c], 3, 0, at(ctx*dk+h), [4]uint32{1, 1, uint32(L), uint32(width)},
			[4]uint32{0, 0, uint32(dk), 1}, -1, 0, true, npuseq.NormalCache, 15, true)
		q.Memcpy(2, f35ArgKV, npuseq.S2MM, cols[c], 4, 1, at(s.MaxL*dk+ctx*dk+h), [4]uint32{1, 1, uint32(L), uint32(width)},
			[4]uint32{0, 0, uint32(dk), 1}, -1, 0, true, npuseq.NormalCache, 15, true)
	}
	in := D / 4
	q.Memcpy(2, f35ArgX, npuseq.S2MM, f35VXYRa, 6, 1, at(xOut), [4]uint32{1, uint32(L), 4, uint32(in)},
		[4]uint32{0, uint32(D), uint32(in), 1}, -1, 0, true, npuseq.NormalCache, 15, true)
	DQ := s.Heads * s.DH
	vMoveWeights(q, DQ+2*dk, D, l.q)
	vMoveWeights(q, DQ, D, l.gate)
	for c := 0; c < 2; c++ {
		q.Wait(cols[c], npuseq.S2MM, 0)
		q.Wait(cols[c], npuseq.S2MM, 1)
	}
	chunks := (ctx + L + f35VChunk - 1) / f35VChunk
	for c := 0; c < 2; c++ {
		h := c * width
		sz := [4]uint32{uint32(L / f35VG), uint32(chunks), f35VChunk, uint32(width)}
		st := [4]uint32{0, uint32(f35VChunk * dk), uint32(dk), 1}
		q.Memcpy(2, f35ArgKV, npuseq.MM2S, cols[c], 0, 0, at(h), sz, st, -1, 0, false, npuseq.NoCache, 15, true)
		q.Memcpy(2, f35ArgKV, npuseq.MM2S, cols[c], 1, 1, at(s.MaxL*dk+h), sz, st, -1, 0, false, npuseq.NoCache, 15, true)
	}
	vMoveWeights(q, D, DQ, l.o)
	vMoveWeights(q, 2*s.Inter, D, l.up)
	vMoveWeights(q, D, s.Inter, l.down)
	q.Wait(f35VXYRa, npuseq.S2MM, 1)
}

// f35VFits is attn_layout::fits: whether a verify pass at ctx positions fits the caches (and the
// replay's 10-bit chunk count).
func f35VFits(ctx, maxL int) bool {
	if ctx < 0 || ctx+f35VL > maxL {
		return false
	}
	rows := (ctx + f35VL + f35VChunk - 1) / f35VChunk * f35VChunk
	return rows <= maxL && rows/f35VChunk <= 1024
}

// The 8-row LM head's x (lm8: [hi tiles][lo tiles][group-sum hi][group-sum lo], a tile [row 8][exponent
// + 8 int8]) and y (bf16 [round][col][core][row tile 4][row 8][vocab row 8]).
const (
	f35L8XT    = 2560 / 8 * 72
	f35L8XST   = 2560 / 256 * 72
	f35L8X     = (2*f35L8XT + 2*f35L8XST + 63) / 64 * 64
	f35L8Round = 8192
)

// VerifyLMHead is lm8's sequence: arguments 0 y, 1 the decode's q4_k head (rounds of 1024 rows), 2 x.
func (f *f35Seq) VerifyLMHead(q *npuseq.Seq, rounds int) {
	const look = 3
	D := f.s.D
	perCol := 4 * (D / 256) * f35Q4K / 2
	perRound, half := perCol*8, perCol/2
	q.Memcpy(1, 2, npuseq.MM2S, npuseq.Tile{Col: 0}, 0, 0, at(0), lin(f35L8X), one4, 0, 0, false, npuseq.AggressiveCache, 15, true)
	for r := 0; r < rounds; r++ {
		bo := uint32(r%(look+1)) * 3
		for col := 0; col < 8; col++ {
			t := npuseq.Tile{Col: uint32(col)}
			w := r*perRound + col*perCol
			mc(q, 0, npuseq.S2MM, t, 1+bo, 0, r*f35L8Round+col*1024, 1024, -1, true, npuseq.AggressiveCache)
			mc(q, 1, npuseq.MM2S, t, 2+bo, 1, w, half, -1, false, npuseq.AggressiveCache)
			pkt := -1
			if col == 0 {
				pkt = 1
			}
			mc(q, 1, npuseq.MM2S, t, 3+bo, 0, w+half, half, pkt, false, npuseq.AggressiveCache)
			if r > look-1 {
				q.Wait(t, npuseq.S2MM, 0)
			}
		}
	}
	for col := 0; col < 8; col++ {
		for i := 0; i < min(look, rounds); i++ {
			q.Wait(npuseq.Tile{Col: uint32(col)}, npuseq.S2MM, 0)
		}
	}
}
