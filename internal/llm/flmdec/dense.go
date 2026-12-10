// Package flmdec runs Qwen4's decode step on AMD FastFlowLM's decode overlay
// (flm-dev-kit/FLM_Xclbin/Qwen4/decode_layer, MIT; its engine flm-dev-kit/FLM_DLL/detail/
// qwen4_moe_npu): 16 stream cores, each fed directly by one of the 16 shim MM2S channels, one
// 4736-byte unit at a time, a task a header unit (op, arguments, x) and its weight units; y
// comes back as 96-float units on the shim's S2MM channels. The host lays the weights out in
// the cores' units once and writes the control sequences (internal/xdna/npuseq).
//
// This file: the dense products (OP_GEMV_Q8) of q8 matrices, as the engine's plan, pack,
// write_headers, gather and seq_round (qwen4_moe_decode.cpp) do them.
package flmdec

import (
	"encoding/binary"
	"fmt"
	"math"
	"unsafe"

	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

const (
	Unit     = 4736 // bytes: a stream unit
	XOff     = 128  // bytes: x's place in a header unit
	YUnit    = 96   // floats: a y unit
	Channels = 16   // shim MM2S channels: channel c is column c % 8, channel c / 8
	PkSlack  = 2 * Unit

	opGEMVQ8 = 8
	opYX     = 9
	packed   = 0x100
	halfQ8   = 4352 // bytes of a Q8_0 half block without its padding
)

// Round is a dense product's plan (the engine's plan(N, K, w_off, force_nb)).
type Round struct {
	N, K    int // out- and in-features
	U       int // 16-row units
	S       int // column splits
	NC      int // column blocks (256 in-features) a task
	CPS     int // channels a split
	NB, G   int // units a group, groups a channel
	XU      int // header units a split
	WCh     int // weight bytes a channel
	WOff    int // the round's place in its weight buffer
	Packed  bool
	PkWords uint32 // the packed BD's length in words
}

// Plan plans an N x K product (N a multiple of 32, K of 256) at w_off of its buffer; forceNB > 0
// fixes the units a group.
func Plan(N, K, wOff, forceNB int, pk bool) (*Round, error) {
	if N%32 != 0 || K%256 != 0 {
		return nil, fmt.Errorf("flmdec: %d x %d is not 32 x 256 blocks", N, K)
	}
	r := &Round{N: N, K: K, U: N / 16, WOff: wOff, Packed: pk}
	cols := K / 256
	r.S = (cols + 15) / 16
	for cols%r.S != 0 || 16%r.S != 0 {
		r.S++
	}
	r.NC, r.CPS = cols/r.S, 16/r.S
	per := (r.U + r.CPS - 1) / r.CPS
	best := -1
	for nb := 1; nb <= 6; nb++ {
		g := (per + nb - 1) / nb
		if c := g * (nb + 1); best < 0 || c <= best {
			best, r.NB, r.G = c, nb, g
		}
	}
	if forceNB > 0 {
		r.NB, r.G = forceNB, (per+forceNB-1)/forceNB
	}
	r.XU = (XOff + r.NC*512 + Unit - 1) / Unit
	r.WCh = r.G * r.NC * r.NB * Unit
	words := (r.G*r.NC*r.NB*halfQ8/4 + Unit/4 - 1) / (Unit / 4) * (Unit / 4)
	r.PkWords = uint32(words)
	return r, nil
}

// Bytes is the round's weights' bytes (16 channels).
func (r *Round) Bytes() int { return Channels * r.WCh }

// q8Block is a q8 block of tools/amd's iron_q4.pack8: 32 out-features x 256 in-features, bf16
// scales [group 8][row 32] then int8 codes [half 2][col 256][row 16]; blocks [N/64][K/256][2].
const q8Block = 8704

func q8BlockAt(q []byte, N, K, rb, cb int) []byte {
	i := ((rb/2)*(K/256)+cb)*2 + rb%2
	return q[i*q8Block : (i+1)*q8Block]
}

// unitOf writes half h (rows 16 h ..) of a q8 block as a kernel unit (the engine's q8_to_npu):
// bf16 d [g 8][row 16] times ds (a power of two), int8 [hp 2][kt 32][r 8][k 8], zeros after.
func unitOf(dst, blk []byte, h int, ds float32) {
	for g := 0; g < 8; g++ {
		for i := 0; i < 16; i++ {
			d := binary.LittleEndian.Uint16(blk[2*(32*g+16*h+i):])
			if ds != 1 {
				f := math.Float32frombits(uint32(d)<<16) * ds
				d = uint16(math.Float32bits(f) >> 16) // ds a power of two: exact
			}
			binary.LittleEndian.PutUint16(dst[2*(16*g+i):], d)
		}
	}
	for hp := 0; hp < 2; hp++ {
		for kt := 0; kt < 32; kt++ {
			for r := 0; r < 8; r++ {
				for k := 0; k < 8; k++ {
					dst[256+2048*hp+64*kt+8*r+k] = blk[512+h*4096+(8*kt+k)*16+8*hp+r]
				}
			}
		}
	}
	clear(dst[halfQ8:Unit])
}

// Part is one matrix of a stacked round: its q8 blocks (iron_q4.pack8's) and rows.
type Part struct {
	Q  []byte
	N  int
	DS float32 // the scales times this (a power of two; 0: 1)
}

// Pack lays parts, stacked by rows, out in buf at the round's place (the engine's pack).
func (r *Round) Pack(buf []byte, parts ...Part) error {
	total := 0
	for _, p := range parts {
		if p.N%32 != 0 || len(p.Q) != p.N/32*(r.K/256)*q8Block {
			return fmt.Errorf("flmdec: a part of %d rows and %d bytes for K %d", p.N, len(p.Q), r.K)
		}
		total += p.N
	}
	if total > r.N {
		return fmt.Errorf("flmdec: %d stacked rows past the round's %d", total, r.N)
	}
	for c := 0; c < Channels; c++ {
		s := c / r.CPS
		for g := 0; g < r.G; g++ {
			for cb := 0; cb < r.NC; cb++ {
				for b := 0; b < r.NB; b++ {
					u := ((c%r.CPS)*r.G+g)*r.NB + b
					dst := buf[r.WOff+c*r.WCh+((g*r.NC+cb)*r.NB+b)*Unit:][:Unit]
					if 16*u >= total {
						clear(dst)
						continue
					}
					row := 16 * u
					for _, p := range parts {
						if row < p.N {
							ds := p.DS
							if ds == 0 {
								ds = 1
							}
							unitOf(dst, q8BlockAt(p.Q, p.N, r.K, row/32, s*r.NC+cb), (row/16)%2, ds)
							break
						}
						row -= p.N
					}
				}
			}
		}
	}
	return nil
}

// WriteHeaders writes the round's headers at io[hdr:]: split s's at s xu units, x its in-features
// in bf16.
func (r *Round) WriteHeaders(io []byte, hdr int, x []float32) {
	for s := 0; s < r.S; s++ {
		h := io[hdr+s*r.XU*Unit:]
		clear(h[:r.XU*Unit])
		w0 := uint32(opGEMVQ8)
		if r.Packed {
			w0 |= packed
		}
		for i, w := range []uint32{w0, uint32(r.G), uint32(r.NC), uint32(r.NB)} {
			binary.LittleEndian.PutUint32(h[4*i:], w)
		}
		xs := x[s*r.NC*256 : (s+1)*r.NC*256]
		dst := unsafe.Slice((*uint16)(unsafe.Pointer(&h[XOff])), len(xs)) // io is page aligned
		for i, v := range xs {
			dst[i] = bf16(v)
		}
	}
}

func bf16(f float32) uint16 {
	u := math.Float32bits(f)
	u += 0x7FFF + (u>>16)&1
	return uint16(u >> 16)
}

// Gather sums the channels' y units (io[yOff:], cu units a channel) into y (N), the splits added.
func (r *Round) Gather(io []byte, yOff, cu int, y []float32) {
	clear(y[:r.N])
	for c := 0; c < Channels; c++ {
		for g := 0; g < r.G; g++ {
			for b := 0; b < r.NB; b++ {
				u := ((c%r.CPS)*r.G+g)*r.NB + b
				if 16*u >= r.N {
					continue
				}
				base := yOff + ((c*cu+g)*YUnit+16*b)*4
				src := unsafe.Slice((*float32)(unsafe.Pointer(&io[base])), 16)
				dst := y[16*u : 16*u+16]
				for i := range dst {
					dst[i] += src[i]
				}
			}
		}
	}
}

func shim(col int) npuseq.Tile { return npuseq.Tile{Col: uint32(col)} }

// WriteYXHeader writes at io[at:] the OP_YX header of r chained after first (the engine's
// yx_header): no x; each core sums first's splits from the y units that follow the header and
// makes its x as bf16(silu(v)) (glu false, rows first.N) or bf16(silu(v[:N/2]) v[N/2:]) (glu).
func (r *Round) WriteYXHeader(io []byte, at int, first *Round, glu bool) {
	h := io[at : at+Unit]
	clear(h)
	w0 := uint32(opYX)
	if r.Packed {
		w0 |= packed
	}
	g := uint32(0)
	if glu {
		g = 1
	}
	for i, w := range []uint32{w0, uint32(r.G), uint32(r.NC), uint32(r.NB), uint32(first.S), uint32(first.G),
		uint32(first.NB), uint32(first.YBytes()), uint32(first.N), g} {
		binary.LittleEndian.PutUint32(h[4*i:], w)
	}
}

// YBytes is the round's y units' bytes (16 channels).
func (r *Round) YBytes() int { return Channels * r.G * YUnit * 4 }

// Seq appends the round's commands (the engine's seq_round, unchained): io is run argument 0
// (headers at hdr, y at yOff), the weights argument 1; then waits for every channel's y.
func (r *Round) Seq(s *npuseq.Seq, hdr, yOff int) { r.seq(s, hdr, yOff, 0, 0) }

// SeqChained appends r chained after the round whose y is at io[yh:] (yx units of it): each
// channel's header is the one unit at yxHdr (WriteYXHeader's), then those y units.
func (r *Round) SeqChained(s *npuseq.Seq, yxHdr, yh, yx, yOff int) { r.seq(s, yxHdr, yOff, yx, yh) }

func (r *Round) seq(s *npuseq.Seq, hdr, yOff, yx, yh int) {
	for c := 0; c < Channels; c++ {
		col, rr := c%8, uint32(c/8)
		sp := c / r.CPS
		s.Memcpy(4, 0, npuseq.S2MM, shim(col), 8+rr, rr, [4]uint32{0, 0, 0, uint32(yOff/4 + c*r.G*YUnit)},
			[4]uint32{1, 1, 1, uint32(r.G * YUnit)}, [4]uint32{0, 0, 0, 1}, -1, 0, false, npuseq.NormalCache, 15, true)
		if yx > 0 {
			s.Memcpy(1, 0, npuseq.MM2S, shim(col), 2*rr, rr, [4]uint32{0, 0, 0, uint32(hdr)},
				[4]uint32{1, 1, 1, Unit}, [4]uint32{0, 0, 0, 1}, -1, 0, false, npuseq.NormalCache, 15, true)
			s.Memcpy(1, 0, npuseq.MM2S, shim(col), 4+rr, rr, [4]uint32{0, 0, 0, uint32(yh)},
				[4]uint32{1, 1, 1, uint32(yx * Unit)}, [4]uint32{0, 0, 0, 1}, -1, 0, false, npuseq.NormalCache, 15, true)
		} else {
			s.Memcpy(1, 0, npuseq.MM2S, shim(col), 2*rr, rr, [4]uint32{0, 0, 0, uint32(hdr + sp*r.XU*Unit)},
				[4]uint32{1, 1, 1, uint32(r.XU * Unit)}, [4]uint32{0, 0, 0, 1}, -1, 0, false, npuseq.NormalCache, 15, true)
		}
		off := uint32(r.WOff + c*r.WCh)
		if !r.Packed {
			s.Memcpy(1, 1, npuseq.MM2S, shim(col), 2*rr+1, rr, [4]uint32{0, 0, 0, off},
				[4]uint32{1, 1, 1, uint32(r.WCh)}, [4]uint32{0, 0, 0, 1}, -1, 0, false, npuseq.NormalCache, 15, true)
			continue
		}
		bd := 2*rr + 1
		s.Memcpy(1, 1, npuseq.MM2S, shim(col), bd, rr, [4]uint32{0, 0, 0, off},
			[4]uint32{1, 2, 2, 2176}, [4]uint32{0, Unit, 2176, 1}, -1, 0, false, npuseq.NormalCache, 15, false)
		s.MaskWrite(shim(col), 0x1D000+0x20*bd, r.PkWords, 0xFFFFFFFF)
		q := uint32(0x1D214)
		if rr == 1 {
			q = 0x1D21C
		}
		s.MaskWrite(shim(col), q, bd, 0xFFFFFFFF)
	}
	for c := 0; c < Channels; c++ {
		s.Wait(shim(c%8), npuseq.S2MM, uint32(c/8))
	}
}
