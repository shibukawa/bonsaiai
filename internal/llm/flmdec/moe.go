package flmdec

import (
	"encoding/binary"
	"math"

	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// The MoE run (the engine's moe_app(fused), qwen4_moe_decode.cpp): the shared expert's gate | up
// round, the router (OP_DOT on 16 channels, 16 experts each), the top-k on core (0, 4) with the hub
// (tile (0, 5)) choosing 8 experts and pointing each column's spare shim BDs 12-15 at their
// weights, the 16 cores running the 8 experts' halves (OP_EXPERT), then the shared expert's down
// chained on its gate | up (OP_YX, glu). Run arguments: 0 the io buffer, 1 the layer's buffer
// (shared rounds and the router), 2 and 3 the layer's experts' gate | up and down buffers.

const (
	Experts = 256 // routed experts (NE)
	Top     = 8
	Hidden  = 2048 // the model's width (D)
	Inter   = 512  // an expert's intermediate width

	GUHalf = 8 * 8 * 2 * Unit // an expert half's gate | up units
	DNHalf = 16 * 2 * 2 * Unit

	opExpert = 3
	opDot    = 4
	opTopK   = 5

	hubArgs      = 0x8200
	hubStartLock = 0x1F000 + 16*10
)

// The io buffer's places (the engine's, qwen4_moe_decode.cpp).
const (
	IoHDR  = 0
	IoRHDR = 18944
	IoTHDR = 28416
	IoEHDR = 33152
	IoRY   = 37888
	IoTY   = 47360
	IoEY   = 47744
	IoUHDR = 146048
	IoVHDR = 150784
	IoYD   = 155520
	IoYH   = 204672
	IoSize = 1287808
)

var hub = npuseq.Tile{Col: 0, Row: 5}

// MoE is a layer's MoE run's shape: its shared rounds and the router's place in the layer's buffer.
type MoE struct {
	SHGU, SHD *Round
	RouterOff int // 256 units: unit e expert e's router row (bf16, Hidden)
}

// WriteRouter writes the router (Experts x Hidden, row e expert e's) into buf at its place.
func (m *MoE) WriteRouter(buf []byte, router []float32) {
	for e := 0; e < Experts; e++ {
		u := buf[m.RouterOff+e*Unit:][:Unit]
		clear(u)
		for k := 0; k < Hidden; k++ {
			binary.LittleEndian.PutUint16(u[2*k:], bf16(router[e*Hidden+k]))
		}
	}
}

// WriteStatic writes the run's headers that do not change (the top-k's, the chained down's).
func (m *MoE) WriteStatic(io []byte) {
	t := io[IoTHDR : IoTHDR+Unit]
	clear(t)
	binary.LittleEndian.PutUint32(t[0:], opTopK)
	binary.LittleEndian.PutUint32(t[4:], 16)
	m.SHD.WriteYXHeader(io, IoVHDR, m.SHGU, true)
}

// WriteX writes a call's x (Hidden): the router's (bf16 hi and lo), the experts' and the shared
// gate | up's.
func (m *MoE) WriteX(io []byte, x []float32) {
	r := io[IoRHDR : IoRHDR+2*Unit]
	clear(r)
	for i, w := range []uint32{opDot, 16, Hidden, 1} {
		binary.LittleEndian.PutUint32(r[4*i:], w)
	}
	e := io[IoEHDR : IoEHDR+Unit]
	clear(e)
	binary.LittleEndian.PutUint32(e[0:], opExpert)
	for i, v := range x {
		hi := bf16(v)
		lo := bf16(v - math.Float32frombits(uint32(hi)<<16))
		binary.LittleEndian.PutUint16(r[XOff+2*i:], hi)
		binary.LittleEndian.PutUint16(r[XOff+2*Hidden+2*i:], lo)
		binary.LittleEndian.PutUint16(e[XOff+2*i:], hi)
	}
	m.SHGU.WriteHeaders(io, IoHDR, x)
}

// Seq appends the run's commands.
func (m *MoE) Seq(s *npuseq.Seq) {
	yx := (m.SHGU.YBytes() + Unit - 1) / Unit
	m.SHGU.Seq(s, IoHDR, IoYH)
	for col := 0; col < 8; col++ {
		for b := uint32(12); b < 16; b++ {
			arg := uint32(0)
			if col == 0 && b == 12 {
				arg = 2
			} else if col == 0 && b == 14 {
				arg = 3
			}
			s.Memcpy(1, arg, npuseq.MM2S, shim(col), b, b&1, [4]uint32{}, [4]uint32{1, 1, 1, Unit}, [4]uint32{0, 0, 0, 1},
				-1, 0, false, npuseq.NormalCache, 15, false)
		}
	}
	s.MaskWrite(hub, 0x32038, 1, 1)
	s.Write32(hub, hubArgs+4*4, 0)
	s.Write32(hub, hubArgs+4*15, 1)
	s.Write32(hub, hubStartLock, 1)
	lin := func(n int) [4]uint32 { return [4]uint32{1, 1, 1, uint32(n)} }
	one := [4]uint32{0, 0, 0, 1}
	at := func(off int) [4]uint32 { return [4]uint32{0, 0, 0, uint32(off)} }
	for c := 0; c < Channels; c++ {
		col, r := c%8, uint32(c/8)
		s.Memcpy(4, 0, npuseq.S2MM, shim(col), 8+r, r, at((IoRY+c*YUnit*4)/4), lin(YUnit), one, -1, 0, false, npuseq.NormalCache, 15, true)
		s.Memcpy(1, 0, npuseq.MM2S, shim(col), 2*r, r, at(IoRHDR), lin(2*Unit), one, -1, 0, false, npuseq.NormalCache, 15, true)
		s.Memcpy(1, 1, npuseq.MM2S, shim(col), 2*r+1, r, at(m.RouterOff+c*16*Unit), lin(16*Unit), one, -1, 0, false, npuseq.NormalCache, 15, true)
	}
	for c := 0; c < Channels; c++ {
		s.Wait(shim(c%8), npuseq.S2MM, uint32(c/8))
	}
	s.Memcpy(4, 0, npuseq.S2MM, shim(0), 10, 1, at(IoTY/4), lin(YUnit), one, -1, 0, false, npuseq.NormalCache, 15, true)
	s.Memcpy(1, 0, npuseq.MM2S, shim(0), 6, 1, at(IoTHDR), lin(Unit), one, -1, 0, false, npuseq.NormalCache, 15, true)
	s.Memcpy(1, 0, npuseq.MM2S, shim(0), 7, 1, at(IoRY), lin(2*Unit), one, -1, 0, false, npuseq.NormalCache, 15, true)
	for c := 0; c < Channels; c++ {
		col, r := c%8, uint32(c/8)
		s.Memcpy(4, 0, npuseq.S2MM, shim(col), 8+r, r, at((IoEY+c*16*YUnit*4)/4), lin(16*YUnit), one, -1, 0, false, npuseq.NormalCache, 15, true)
		s.Memcpy(1, 0, npuseq.MM2S, shim(col), 4+r, r, at(IoEHDR), lin(Unit), one, -1, 0, false, npuseq.NormalCache, 15, true)
	}
	s.Wait(shim(0), npuseq.S2MM, 1)
	for c := 0; c < Channels; c++ {
		s.Wait(shim(c%8), npuseq.S2MM, uint32(c/8))
	}
	m.SHD.SeqChained(s, IoVHDR, IoYH, yx, IoYD)
}

// Result reads a run's top-k (ids, weights) and the experts' output: out (Hidden) = the 8 experts'
// rows weighted, plus sg times the shared expert's down (sg its gate, the host's).
func (m *MoE) Result(io []byte, sg float32, out []float32) (ids [Top]int32, w [Top]float32) {
	for k := 0; k < Top; k++ {
		ids[k] = int32(binary.LittleEndian.Uint32(io[IoTY+4*k:]))
		w[k] = math.Float32frombits(binary.LittleEndian.Uint32(io[IoTY+4*(Top+k):]))
	}
	m.SHD.Gather(io, IoYD, m.SHD.G, out)
	for d := range out[:Hidden] {
		out[d] *= sg
	}
	for k := 0; k < Top; k++ {
		for r := 0; r < 2; r++ {
			y := io[IoEY+(k+8*r)*16*YUnit*4:]
			for g := 0; g < 16; g++ {
				for i := 0; i < 64; i++ {
					out[1024*r+64*g+i] += w[k] * math.Float32frombits(binary.LittleEndian.Uint32(y[(g*YUnit+i)*4:]))
				}
			}
		}
	}
	return ids, w
}

// Q4KWeight is w[row][col] of a Q4_K unit in the kernel's order (q4k_to_npu's; the test host's
// ref_block): q (S sc) + M mn.
func Q4KWeight(b []byte, row, col int) float32 {
	H, r, par := row/16, (row%16)/2, row%2
	hp := 2*H + par
	S := math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[4608+hp*16+2*r:])) << 16)
	M := math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[4672+hp*16+2*r:])) << 16)
	kt, k := col/8, col%8
	g, i := kt/4, r*8+k
	by := b[512+2048*H+1024*par+32*kt+i/2]
	q := by & 15
	if i&1 == 1 {
		q = by >> 4
	}
	return float32(q)*(S*float32(b[hp*64+g*8+r])) + M*float32(b[256+hp*64+g*8+r])
}

func f32At(b []byte, off int) float32 {
	return math.Float32frombits(binary.LittleEndian.Uint32(b[off:]))
}

// GUUnit is the unit of expert id's gate | up table holding half h's 32-row block g (rows 256 h + 32 g ..)
// of the gate (t 0) or the up (t 1) over in-features 256 cb ..: bonsaiai's layout of a half,
// [pair 4][cb 8][block 2][gate, up] (g = 2 pair + block), which the overlay's OP_EXPERT reads as 4
// groups of 4 units (decode_core.cc, patched) and the prompt chunk's experts a k-block of both
// blocks at a time (tools/amd/iron_moep.py's q4kf).
func GUUnit(id, h, g, cb, t int) int {
	return ((id*2+h)*64+(g/2)*16+cb*2+g%2)*2 + t
}
