package flmdec

import "github.com/shibukawa/bonsaiai/internal/xdna/npuseq"

// The instruction sequences of AMD FastFlowLM's Qwen3.5-4B decode overlay (its dev kit's
// FLM_Xclbin/Qwen3_5/qwen3_5_decoding, the layer, and Qwen3_5/lm_head_npu_bin built for q4_k, the
// LM head; MIT), as its engine writes them (FLM_DLL/detail/qwen3_5vl_npu/qwen3_5vl_npu_sequence.cpp,
// the default order: the weights streamed across a layer's projections): checked word for word
// against that code's (testdata/q35_gold.bin, tools/amd/flm/qwen35-gold.cpp). A run is one layer: its
// arguments 0 x, 1 the layer's projections, 2 its norms, 3 its rope and q/k norms (attention) or its
// convolution, gated norm, decay and alpha | beta (Gated DeltaNet), 4 its keys and values or its
// convolution rows and state. Offsets and lengths are in bf16 elements, as FastFlowLM's.

// F35Shape is a Qwen3.5's shapes as the sequences read them.
type F35Shape struct {
	D, DH, Heads, KVHeads     int
	LinQK, LinV, LinKH, LinVH int // the Gated DeltaNet's head dims and heads
	Conv                      int // its convolution's taps
	Inter                     int
	MaxL                      int // the keys' and values' positions (the V half at MaxL KV)
}

// F35ShapeOf is c's shapes with MaxL positions.
func F35ShapeOf(c *Q35Config, maxL int) F35Shape {
	return F35Shape{D: c.HiddenSize, DH: c.HeadDim, Heads: c.NumHeads, KVHeads: c.NumKVHeads,
		LinQK: c.LinearKeyDim, LinV: c.LinearValueDim, LinKH: c.LinearKeyHeads, LinVH: c.LinearValueHeads,
		Conv: c.ConvKernel, Inter: c.Intermediate, MaxL: maxL}
}

const (
	f35ArgX, f35ArgW, f35ArgRMS, f35ArgRope, f35ArgKV = 0, 1, 2, 3, 4
	f35QKAddr, f35KVAddr                              = 53248, 53536
	f35Q4K                                            = 4736 // a q4_k chunk (32 x 256)
	f35Q8                                             = 8704 // a q8_0 chunk
)

var (
	f35XYR  = npuseq.Tile{Col: 2}
	f35Attn = npuseq.Tile{Col: 3}
	f35MVM  = [4]npuseq.Tile{{Col: 0}, {Col: 1}, {Col: 6}, {Col: 7}}
	f35QK   = [2]npuseq.Tile{{Col: 3, Row: 2}, {Col: 3, Row: 4}}
	f35KVc  = [2]npuseq.Tile{{Col: 3, Row: 3}, {Col: 3, Row: 5}}
	f35IT4  = npuseq.Tile{Col: 4}
	f35IT5  = npuseq.Tile{Col: 5}
)

// f35Layout is the byte offsets of a layer's projections in its buffer (the engine's
// weight_container order) and their sizes.
type f35Layout struct {
	up, down                  int // both kinds: the up | gate fused rows, the down
	q, k, gate, o             int // attention (v right after k)
	qkv, z, out               int // Gated DeltaNet
	attnBytes, linBytes       int
	rmsBytes, ropeBytes       int
	ssmConv, ssmNorm, ssmA    int // the Gated DeltaNet's other buffer: conv taps, gated norm, A, dt, alpha | beta
	ssmDt, ssmAlpha, ssmBytes int
}

func q4kBytes(rows, cols int) int { return rows / 32 * (cols / 256) * f35Q4K }
func q8Bytes(rows, cols int) int  { return rows / 32 * (cols / 256) * f35Q8 }

func (s F35Shape) layout() f35Layout {
	D, I := s.D, s.Inter
	var l f35Layout
	l.up = 0
	l.down = l.up + q4kBytes(2*I, D)
	end := l.down + q4kBytes(D, I)
	DQ, DKV := s.Heads*s.DH, s.KVHeads*s.DH
	l.q = end
	l.k = l.q + q4kBytes(DQ, D)
	l.gate = l.k + 2*q4kBytes(DKV, D)
	l.o = l.gate + q4kBytes(DQ, D)
	l.attnBytes = l.o + q4kBytes(D, DQ)
	lq, lv := s.LinKH*s.LinQK, s.LinVH*s.LinV
	l.qkv = end
	l.z = l.qkv + q4kBytes(2*lq+lv, D)
	l.out = l.z + q4kBytes(lv, D)
	l.linBytes = l.out + q4kBytes(D, lv)
	l.rmsBytes = 2 * D * 2
	l.ropeBytes = (s.DH/4 + 2*s.DH) * 2 * 2 // cos | sin of the rotary half, q norm, k norm (bf16)
	l.ssmConv = 0
	l.ssmNorm = s.Conv * (2*lq + lv) * 2
	l.ssmA = l.ssmNorm + s.LinV*2
	l.ssmDt = l.ssmA + s.LinVH*4
	l.ssmAlpha = l.ssmDt + s.LinVH*4
	l.ssmBytes = l.ssmAlpha + 2*q8Bytes(s.LinVH, D)
	return l
}

// f35Seq writes the sequences of one model (its weight streaming's round counters).
type f35Seq struct {
	s       F35Shape
	l       f35Layout
	wRound  int
	pending int
}

func lin(n int) [4]uint32  { return [4]uint32{1, 1, 1, uint32(n)} }
func at(off int) [4]uint32 { return [4]uint32{0, 0, 0, uint32(off)} }

var one4 = [4]uint32{0, 0, 0, 1}

// mc is npu_dma_memcpy_nd of bf16 elements, a linear transfer.
func mc(q *npuseq.Seq, arg uint32, d npuseq.Dir, t npuseq.Tile, bd, ch uint32, off, n int, pkt int, token bool, cache npuseq.Cache) {
	q.Memcpy(2, arg, d, t, bd, ch, at(off), lin(n), one4, pkt, 0, token, cache, 15, true)
}

// SetContext is gen_set_context: L into the attention cores' RTPs.
func (f *f35Seq) SetContext(q *npuseq.Seq, L int) {
	for i := 0; i < 2; i++ {
		q.Write32(f35QK[i], f35QKAddr, uint32(L))
		q.Write32(f35KVc[i], f35KVAddr, uint32(L))
	}
}

func (f *f35Seq) moveWeights(q *npuseq.Seq, dout, din, wOff int) {
	block := f35Q4K / 2 // bf16 elements a chunk
	bpr := din / 256
	for round := 0; round < dout/32/16; round++ {
		g := f.wRound
		f.wRound++
		bd := uint32(g%2) * 8
		for col := 0; col < 4; col++ {
			base := wOff / 2
			mc(q, f35ArgW, npuseq.MM2S, f35MVM[col], 1+bd, 0, (round*16+col*4)*block*bpr+base, 2*bpr*block, -1, true, npuseq.AggressiveCache)
			mc(q, f35ArgW, npuseq.MM2S, f35MVM[col], 2+bd, 1, (round*16+col*4+2)*block*bpr+base, 2*bpr*block, -1, true, npuseq.AggressiveCache)
		}
		f.pending++
		if f.pending > 1 {
			f.pending--
			for col := 0; col < 4; col++ {
				q.Wait(f35MVM[col], npuseq.MM2S, 0)
				q.Wait(f35MVM[col], npuseq.MM2S, 1)
			}
		}
	}
}

func (f *f35Seq) drain(q *npuseq.Seq) {
	for ; f.pending > 0; f.pending-- {
		for col := 0; col < 4; col++ {
			q.Wait(f35MVM[col], npuseq.MM2S, 0)
			q.Wait(f35MVM[col], npuseq.MM2S, 1)
		}
	}
	f.wRound = 0
}

func (f *f35Seq) sendRMS(q *npuseq.Seq) {
	mc(q, f35ArgRMS, npuseq.MM2S, f35XYR, 1, 1, 0, 2*f.s.D, 0, false, npuseq.AggressiveCache)
}

// Attention is _gen_sequence(L): an attention layer at length L (its new key and value at row
// L - 1).
func (f *f35Seq) Attention(q *npuseq.Seq, L int) {
	s, l := f.s, f.l
	f.sendRMS(q)
	mc(q, f35ArgRope, npuseq.MM2S, f35XYR, 2, 0, 0, s.DH/4+2*s.DH, 1, true, npuseq.NoCache)
	mc(q, f35ArgX, npuseq.S2MM, f35XYR, 10, 1, 0, s.D, -1, true, npuseq.NormalCache)
	row := s.KVHeads * s.DH
	vOff := s.MaxL * row
	mc(q, f35ArgKV, npuseq.S2MM, f35Attn, 0, 0, (L-1)*row, row, -1, true, npuseq.NormalCache)
	mc(q, f35ArgKV, npuseq.S2MM, f35Attn, 1, 0, (L-1)*row+vOff, row, -1, true, npuseq.NormalCache)
	DQ, DKV := s.Heads*s.DH, s.KVHeads*s.DH
	f.moveWeights(q, 2*DKV, s.D, l.k)
	f.moveWeights(q, DQ, s.D, l.q)
	Lp := (L + 15) / 16 * 16
	q.Wait(f35Attn, npuseq.S2MM, 0)
	mc(q, f35ArgKV, npuseq.MM2S, f35Attn, 0, 0, 0, Lp*row, -1, false, npuseq.AggressiveCache)
	q.Wait(f35Attn, npuseq.S2MM, 0)
	mc(q, f35ArgKV, npuseq.MM2S, f35Attn, 1, 1, vOff, Lp*row, -1, false, npuseq.AggressiveCache)
	f.moveWeights(q, DQ, s.D, l.gate)
	f.moveWeights(q, s.D, DQ, l.o)
	f.moveWeights(q, 2*s.Inter, s.D, l.up)
	f.moveWeights(q, s.D, s.Inter, l.down)
	f.drain(q)
	q.Wait(f35XYR, npuseq.MM2S, 0)
	q.Wait(f35XYR, npuseq.S2MM, 1)
}

// Linear is _gen_linear_sequence(first): a Gated DeltaNet layer, the one of a 4-layer period
// that reads x (first) or not.
func (f *f35Seq) Linear(q *npuseq.Seq, first bool) {
	s, l := f.s, f.l
	if first {
		mc(q, f35ArgX, npuseq.MM2S, f35XYR, 0, 0, 0, s.D, 0, false, npuseq.AggressiveCache)
	}
	f.sendRMS(q)
	lq, lv := s.LinKH*s.LinQK, s.LinVH*s.LinV
	conv := (s.Conv - 1) * (2*lq + lv) // the convolution's rows (elements)
	state := s.LinVH * s.LinV * s.LinQK * 2
	mc(q, f35ArgKV, npuseq.MM2S, f35IT4, 2, 0, conv, state, -1, false, npuseq.AggressiveCache)
	mc(q, f35ArgKV, npuseq.S2MM, f35IT4, 3, 0, conv, state, -1, true, npuseq.NoCache)
	mc(q, f35ArgRope, npuseq.MM2S, f35IT5, 2, 1, 0, s.Conv*(2*lq+lv)+s.LinV+s.LinVH*2*2, -1, true, npuseq.NoCache)
	mc(q, f35ArgKV, npuseq.MM2S, f35IT5, 4, 1, 0, conv, -1, true, npuseq.NoCache)
	ab := (2 * s.LinVH / 32) * (s.D / 256) * f35Q8 / 2
	mc(q, f35ArgRope, npuseq.MM2S, f35IT5, 13, 0, l.ssmAlpha/2, ab, -1, true, npuseq.AggressiveCache)
	f.moveWeights(q, 2*lq+lv, s.D, l.qkv)
	q.Wait(f35IT5, npuseq.MM2S, 0)
	mc(q, f35ArgKV, npuseq.S2MM, f35IT5, 5, 1, 0, conv, -1, true, npuseq.NoCache)
	f.moveWeights(q, lv, s.D, l.z)
	q.Wait(f35IT5, npuseq.S2MM, 1)
	f.moveWeights(q, s.D, lv, l.out)
	f.moveWeights(q, 2*s.Inter, s.D, l.up)
	f.moveWeights(q, s.D, s.Inter, l.down)
	f.drain(q)
	q.Wait(f35IT5, npuseq.MM2S, 1)
	q.Wait(f35IT5, npuseq.MM2S, 1)
	q.Wait(f35IT4, npuseq.S2MM, 0)
}

// LMHead is gen_lm_head_seq(vocab, D, q4_k): arguments 0 the logits, 1 the head's chunks, 2 x
// (the hidden state, then the final norm's weight).
func (f *f35Seq) LMHead(q *npuseq.Seq, vocab int) {
	const look = 3
	D := f.s.D
	rounds := vocab / 1024
	perCol := 128 * D / 256 * f35Q4K / 2 / 32 // elements of a column's 128 rows: 4 bands
	perRound := perCol * 8
	half := perCol / 2
	mc(q, 2, npuseq.MM2S, npuseq.Tile{Col: 0}, 0, 0, 0, 2*D, 0, false, npuseq.AggressiveCache)
	for r := 0; r < rounds; r++ {
		bo := uint32(r%(look+1)) * 3
		for col := 0; col < 8; col++ {
			t := npuseq.Tile{Col: uint32(col)}
			w := r*perRound + col*perCol
			mc(q, 0, npuseq.S2MM, t, 1+bo, 0, r*1024+col*128, 128, -1, true, npuseq.AggressiveCache)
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
		for i := 0; i < look; i++ {
			q.Wait(npuseq.Tile{Col: uint32(col)}, npuseq.S2MM, 0)
		}
	}
}
