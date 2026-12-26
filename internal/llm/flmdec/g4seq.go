package flmdec

import (
	"math"

	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// The instruction sequences of AMD FastFlowLM's Gemma 4 decode layer (its dev kit's
// FLM_Xclbin/Gemma4/decoding, built for GEMMA4_E2B or GEMMA4_E4B: a whole layer on the NPU, the
// norms, the projections, rope, the q/k norms, the attention over the layer's keys and values, the
// GELU MLP, the per-layer input's gate and projection, the layer scale) and its LM head
// (Gemma4/lm_head_npu_bin: the final norm, the head, the logits' softcap), as the dev kit's host code
// writes them (decoding/host/decoding_layer.cpp _gen_sequence, lm_head_npu_bin/host/host.cpp
// generate_seq; MIT): checked word for word against that code's (testdata/g4_gold.bin.gz,
// tools/amd/flm/gemma4-gold.cpp). A layer's run has the arguments 0 x (D: the hidden state in and
// out, D scratch, D the token's embedding), 1 its projections, 2 its four norms, 3 its rope, q and
// k norms, per-layer input, its norm, the post norm and the layer scale, 4 its keys and values (a
// layer that shares another's is given that layer's). Offsets and lengths are in bf16 elements, as
// FastFlowLM's. Powered by FastFlowLM (https://github.com/ROCm/FastFlowLM).

// G4Shape is a Gemma 4 E2B's or E4B's shapes as the sequences read them.
type G4Shape struct {
	D, Heads, KVHeads int
	DHLocal, DHGlobal int // the sliding layers' head dim, the full layers'
	Inter, PLI        int // the MLP's, the per-layer input's
	Layers, Shared    int // the layers, the last ones that read another's keys and values
	Period            int // a full layer every Period (its last)
	DoubleWide        bool
	Vocab, Window     int
	Softcap           float32
}

// G4Layer is one layer's geometry.
type G4Layer struct {
	Idx         int
	Local, Skip bool // sliding window; reads the keys and values of another layer
	DH, DQ, DK  int
	Inter       int
	MaxL        int // the positions of its keys and values (the V half at MaxL DK)
	// KVInter lays a position's key row and value row side by side ([K | V], 2 DK a position)
	// in place of FastFlowLM's halves (K by position, V from MaxL DK): the prompt's attention
	// steps from a key to its value in one stride, whose BD field (20 bits of words) the halves'
	// distance overflows past 2048 positions of a full layer
	KVInter bool
	// Base is the position of the keys' and values' first row: 0, or a sliding layer's window
	// buffer's (G4.slideTo moves its rows to the front as the sequence goes on)
	Base           int
	wO, wUp, wDown int // bf16 elements
	wPLIProj       int
	wInpGate       int
	wInpUp         int
	WBytes         int // its projections' buffer
}

// KVOff is the element of position pos's key row (v: its value row) in the layer's keys and values.
func (l G4Layer) KVOff(pos int, v bool) int {
	pos -= l.Base
	if l.KVInter {
		o := pos * 2 * l.DK
		if v {
			o += l.DK
		}
		return o
	}
	o := pos * l.DK
	if v {
		o += l.MaxL * l.DK
	}
	return o
}

// KVGap is the elements from a position's key row to its value row.
func (l G4Layer) KVGap() int { return l.KVOff(l.Base, true) - l.KVOff(l.Base, false) }

// KVRowStride is the elements from a position's key row to the next's.
func (l G4Layer) KVRowStride() int {
	if l.KVInter {
		return 2 * l.DK
	}
	return l.DK
}

// IsLocal is whether layer i is a sliding window layer.
func (s G4Shape) IsLocal(i int) bool { return i%s.Period < s.Period-1 }

// IsSkip is whether layer i reads the keys and values of an earlier layer (the last of its kind
// that has its own).
func (s G4Shape) IsSkip(i int) bool { return i >= s.Layers-s.Shared }

// KVSource is the layer whose keys and values layer i reads: itself, or the last layer below the
// shared ones of the same kind.
func (s G4Shape) KVSource(i int) int {
	if !s.IsSkip(i) {
		return i
	}
	for j := s.Layers - s.Shared - 1; j >= 0; j-- {
		if s.IsLocal(j) == s.IsLocal(i) {
			return j
		}
	}
	return 0
}

// Layer is layer i's geometry with maxL positions of keys and values.
func (s G4Shape) Layer(i, maxL int) G4Layer {
	l := G4Layer{Idx: i, Local: s.IsLocal(i), Skip: s.IsSkip(i), Inter: s.Inter, MaxL: maxL}
	l.DH = s.DHGlobal
	if l.Local {
		l.DH = s.DHLocal
	}
	l.DQ, l.DK = l.DH*s.Heads, l.DH*s.KVHeads
	if l.Skip && s.DoubleWide {
		l.Inter *= 2
	}
	D := s.D
	qkv := l.DQ + 2*l.DK
	if l.Skip {
		qkv = l.DQ
	}
	l.wO = qkv * D * 5 / 8 / 2
	l.wUp = l.wO + D*l.DQ*5/8/2
	l.wDown = l.wUp + 2*l.Inter*D*5/8/2
	l.wPLIProj = l.wDown + l.Inter*D*5/8/2
	l.wInpGate = l.wPLIProj + s.PLI*D
	l.wInpUp = l.wInpGate + s.PLI*D
	l.WBytes = (qkv*D+D*l.DQ+3*D*l.Inter)*5/8 + 3*s.PLI*D*2
	return l
}

// g4Addr is the layer overlay's RTP addresses (decoding_layer's constructor), by model width.
type g4Addr struct {
	lQK, lKV, swaLQK, swaLKV       uint32
	projSWA, projSkip              uint32
	rmsSWA, rmsSkip                uint32
	ropeSkipKV, swaRopeSkipKV, glu uint32
}

func g4AddrOf(D int) g4Addr {
	if D == 1536 { // E2B
		return g4Addr{57344, 14976, 9216, 40960, 33280, 49664, 52224, 25600, 33792, 33280, 34816}
	}
	return g4Addr{57344, 14976, 53248, 57664, 33280, 49664, 55328, 55392, 34816, 33792, 30720}
}

// the cores of decoding_layer.hpp: CTab is row 2+a, column b
func ct(a, b uint32) npuseq.Tile { return npuseq.Tile{Col: b, Row: 2 + a} }

var (
	g4XYR     = npuseq.Tile{Col: 3}
	g4Attn    = npuseq.Tile{Col: 2}
	g4IT4     = npuseq.Tile{Col: 4}
	g4IT5     = npuseq.Tile{Col: 5}
	g4MVM     = [4]npuseq.Tile{{Col: 0}, {Col: 1}, {Col: 6}, {Col: 7}}
	g4Rope    = ct(2, 3)
	g4SWARope = ct(3, 3)
	g4QK      = ct(0, 2)
	g4KV      = ct(1, 2)
	g4SWAQK   = ct(2, 2)
	g4SWAKV   = ct(3, 2)
	g4RMS     = ct(0, 3)
	g4GLU     = ct(1, 3)
	g4Proj    = [16]npuseq.Tile{ct(0, 0), ct(1, 0), ct(2, 0), ct(3, 0), ct(0, 1), ct(1, 1), ct(2, 1), ct(3, 1),
		ct(0, 6), ct(1, 6), ct(2, 6), ct(3, 6), ct(0, 7), ct(1, 7), ct(2, 7), ct(3, 7)}
)

const g4LockBase = 0x1F000

func b2u(b bool) uint32 {
	if b {
		return 1
	}
	return 0
}

// G4LayerSeq is _gen_sequence(L): layer l's run attending to L rows of its keys and values from row
// from (0 in FastFlowLM's; a sliding layer's window, the last Window positions, from the
// position + 1 - L), its new key and value written at row wrow (L - 1 in FastFlowLM's: the
// position). The rows past L the transfer reads (to a multiple of 16) are masked by the kernel.
func G4LayerSeq(q *npuseq.Seq, s G4Shape, l G4Layer, L, wrow, from int) {
	a := g4AddrOf(s.D)
	D := s.D
	for _, t := range g4Proj {
		q.Write32(t, a.projSWA, b2u(l.Local))
		q.Write32(t, a.projSkip, b2u(l.Skip))
		q.Write32(t, g4LockBase+16*6, 1)
	}
	q.Write32(g4QK, a.lQK, uint32(L))
	q.Write32(g4KV, a.lKV, uint32(L))
	q.Write32(g4SWAQK, a.swaLQK, uint32(L))
	q.Write32(g4SWAKV, a.swaLKV, uint32(L))
	q.Write32(g4RMS, a.rmsSWA, b2u(l.Local))
	q.Write32(g4RMS, a.rmsSkip, b2u(l.Skip))
	q.Write32(g4Rope, a.ropeSkipKV, b2u(l.Skip))
	q.Write32(g4SWARope, a.swaRopeSkipKV, b2u(l.Skip))
	q.Write32(g4GLU, a.glu, b2u(l.Skip && s.DoubleWide))
	q.Write32(g4RMS, g4LockBase+16*6, 1)
	q.Write32(g4GLU, g4LockBase+16*6, 1)

	// x, the norms, rope and the q/k norms
	mc(q, 0, npuseq.MM2S, g4XYR, 0, 0, 0, D, 0, true, npuseq.AggressiveCache)
	q.Wait(g4XYR, npuseq.MM2S, 0)
	mc(q, 2, npuseq.MM2S, g4XYR, 1, 1, 0, 4*D, 0, true, npuseq.AggressiveCache)
	q.Wait(g4XYR, npuseq.MM2S, 1)
	rch := uint32(0)
	if l.Local {
		rch = 1
	}
	mc(q, 3, npuseq.MM2S, g4XYR, 4, rch, 0, 3*l.DH, 1, true, npuseq.NoCache)
	q.Wait(g4XYR, npuseq.MM2S, rch)
	// y back
	mc(q, 0, npuseq.S2MM, g4XYR, 10, 0, 0, D, -1, true, npuseq.NormalCache)
	if l.Skip {
		g4MoveWeights(q, l.DQ, D, 0)
	} else {
		g4MoveWeights(q, l.DQ+2*l.DK, D, 0)
	}
	row := s.KVHeads * l.DH
	if !l.Skip {
		ch := uint32(0)
		if l.Local {
			ch = 1
		}
		mc(q, 4, npuseq.S2MM, g4Attn, 0, ch, l.KVOff(wrow, false), row, -1, true, npuseq.NormalCache)
		q.Wait(g4Attn, npuseq.S2MM, ch)
		mc(q, 4, npuseq.S2MM, g4Attn, 1, ch, l.KVOff(wrow, true), row, -1, true, npuseq.NormalCache)
		q.Wait(g4Attn, npuseq.S2MM, ch)
	}
	// the per-layer input path: its embedding, norm, the post norm and scale; the token's
	// embedding; the per-layer model projection
	mc(q, 3, npuseq.MM2S, g4IT4, 11, 0, 3*l.DH, 2*s.PLI+D+32, -1, true, npuseq.NoCache)
	q.Wait(g4IT4, npuseq.MM2S, 0)
	mc(q, 0, npuseq.MM2S, g4IT4, 12, 0, 2*D, D, -1, false, npuseq.AggressiveCache)
	mc(q, 1, npuseq.MM2S, g4IT4, 13, 1, l.wPLIProj, s.PLI*D, -1, true, npuseq.AggressiveCache)
	q.Wait(g4IT4, npuseq.MM2S, 1)
	// the keys and values
	Lp := (L + 15) / 16 * 16
	pkt := 12
	if l.Local {
		pkt = 13
	}
	if l.KVInter {
		// Lp rows of row elements, every 2 row: 16 rows a step (D0 and D1), Lp / 16 steps (D2)
		sz := [4]uint32{1, uint32(Lp / 16), 16, uint32(row)}
		st := [4]uint32{0, uint32(16 * 2 * row), uint32(2 * row), 1}
		q.Memcpy(2, 4, npuseq.MM2S, g4Attn, 8, 0, at(l.KVOff(from, false)), sz, st, pkt, 0, true, npuseq.AggressiveCache, 15, true)
		q.Memcpy(2, 4, npuseq.MM2S, g4Attn, 9, 1, at(l.KVOff(from, true)), sz, st, pkt, 0, true, npuseq.AggressiveCache, 15, true)
	} else {
		mc(q, 4, npuseq.MM2S, g4Attn, 8, 0, l.KVOff(from, false), Lp*row, pkt, true, npuseq.AggressiveCache)
		mc(q, 4, npuseq.MM2S, g4Attn, 9, 1, l.KVOff(from, true), Lp*row, pkt, true, npuseq.AggressiveCache)
	}
	q.Wait(g4Attn, npuseq.MM2S, 0)
	q.Wait(g4Attn, npuseq.MM2S, 1)
	g4MoveWeights(q, D, l.DQ, l.wO)
	g4MoveWeights(q, 2*l.Inter, D, l.wUp)
	g4MoveWeights(q, D, l.Inter, l.wDown)
	mc(q, 1, npuseq.MM2S, g4IT5, 14, 0, l.wInpGate, s.PLI*D, -1, true, npuseq.AggressiveCache)
	q.Wait(g4IT5, npuseq.MM2S, 0)
	mc(q, 1, npuseq.MM2S, g4IT5, 15, 1, l.wInpUp, s.PLI*D, -1, true, npuseq.AggressiveCache)
	q.Wait(g4IT5, npuseq.MM2S, 1)
	q.Wait(g4XYR, npuseq.S2MM, 0)
}

// g4MoveWeights is _move_weights: dout x din q4_1 rows streamed to the 16 projection cores, 32
// rows a core a round, two BD sets in turn.
func g4MoveWeights(q *npuseq.Seq, dout, din, wOff int) {
	const block = 32 * 256 * 5 / 8 / 2
	bpr := din / 256
	rounds := dout / 32 / 16
	for round := 0; round < rounds; round++ {
		bd := uint32(round%2) * 8
		for col := 0; col < 4; col++ {
			mc(q, 1, npuseq.MM2S, g4MVM[col], 1+bd, 0, (round*16+col*4)*block*bpr+wOff, 2*bpr*block, -1, true, npuseq.AggressiveCache)
			mc(q, 1, npuseq.MM2S, g4MVM[col], 2+bd, 1, (round*16+col*4+2)*block*bpr+wOff, 2*bpr*block, -1, true, npuseq.AggressiveCache)
		}
		if round > 0 {
			for col := 0; col < 4; col++ {
				q.Wait(g4MVM[col], npuseq.MM2S, 0)
				q.Wait(g4MVM[col], npuseq.MM2S, 1)
			}
		}
	}
	for col := 0; col < 4; col++ {
		q.Wait(g4MVM[col], npuseq.MM2S, 0)
		q.Wait(g4MVM[col], npuseq.MM2S, 1)
	}
}

// G4VocabPad is the head's rows: the vocabulary to a multiple of 1024.
func G4VocabPad(v int) int { return (v + 1023) / 1024 * 1024 }

// G4LMHeadRTP is the LM head's RTP buffer (the softcap) in the E4B build of its overlay (its
// lm_head.mlir's rtp_R_C, every core's at 10240). The dev kit's host test writes 49152, its E2B
// build's place: written there, the E4B head reads a softcap of 0 and its logits are all 0.
const G4LMHeadRTP = 10240

// G4LMHeadSeq is generate_seq(vocab, D, softcap) with the softcap's RTP at rtp: arguments 0 the
// logits, 1 the head's q4_1 rows (four row blocks interleaved), 2 x (the hidden state, then the
// final norm's weight).
func G4LMHeadSeq(q *npuseq.Seq, D, vocabPad int, softcap float32, rtp uint32) {
	const mPerRound, mPerCol = 1024, 128
	rounds := vocabPad / mPerRound
	wPerCol := mPerCol * D * 5 / 8 / 2
	wPerRound := wPerCol * 8
	sc := math.Float32bits(softcap)
	for row := 0; row < 4; row++ {
		for col := 0; col < 8; col++ {
			q.Write32(npuseq.Tile{Col: uint32(col), Row: uint32(row + 2)}, rtp, sc)
		}
	}
	mc(q, 2, npuseq.MM2S, npuseq.Tile{Col: 0}, 0, 0, 0, 2*D, -1, false, npuseq.AggressiveCache)
	for r := 0; r < rounds; r++ {
		bo := uint32(r%2) * 8
		for col := 0; col < 8; col++ {
			t := npuseq.Tile{Col: uint32(col)}
			mc(q, 0, npuseq.S2MM, t, 1+bo, 0, r*mPerRound+col*mPerCol, mPerCol, -1, true, npuseq.AggressiveCache)
			mc(q, 1, npuseq.MM2S, t, 2+bo, 1, r*wPerRound+col*wPerCol, wPerCol, -1, false, npuseq.AggressiveCache)
			if r > 0 {
				q.Wait(t, npuseq.S2MM, 0)
			}
		}
	}
	for col := 0; col < 8; col++ {
		q.Wait(npuseq.Tile{Col: uint32(col)}, npuseq.S2MM, 0)
	}
}
