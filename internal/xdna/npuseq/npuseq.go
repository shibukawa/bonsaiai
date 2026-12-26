// Package npuseq writes NPU control sequences (the instruction stream an xclbin kernel's run
// takes as its opcode-3 argument) for AIE2P (Strix Point and later), word for word as AMD
// FastFlowLM's npu_sequence (flm-dev-kit/FLM_Xclbin/host_common/npu_utils/npu_instr_utils.hpp and
// instr_utils/npu_cmd_*.hpp, MIT) writes them: register writes, mask writes, shim DMA buffer
// descriptors with their DDR patches (an argument's address plus an offset, which the firmware
// adds), task tokens, pushes onto a channel's task queue and waits for a channel's tokens.
//
// It exists to drive hand-written overlays (FastFlowLM's Qwen4 decode overlay) whose runs are
// sequences the host builds, not ones aiecc wrote.
package npuseq

import "fmt"

// The transaction opcodes (aie-rt's XAie_TxnOpcode).
const (
	opWrite      = 0
	opBlockWrite = 1
	opMaskWrite  = 3
	opTCT        = 0x80 // a wait for a channel's task completion tokens
	opDDRPatch   = 0x81 // a BD's address: an argument's address plus an offset
)

// Dir is a DMA channel's direction.
type Dir uint32

const (
	S2MM Dir = 0 // stream to memory (into DDR from the array)
	MM2S Dir = 1 // memory to stream (from DDR into the array)
)

// Tile is a tile by column and row (row 0 the shim, 1 the memory tile, 2 and up the cores).
type Tile struct{ Col, Row uint32 }

// Cache is a BD's AXI cache flag.
type Cache uint32

const (
	NoCache         Cache = 0x0
	NormalCache     Cache = 0x2
	AggressiveCache Cache = 0xe
)

// Seq is a control sequence being written.
type Seq struct {
	words []uint32 // the commands, without the header
	n     int      // commands
	err   error    // the first BD whose fields overflow (Err)
}

// Err is the first BD written whose sizes or strides do not fit its fields (sizes of dimensions 0
// and 1 at most 1023 words, strides at most 2^20 words, repeats at most 64): the device reads such
// a BD's bits as other fields, and a wrong transfer can hang the NPU.
func (s *Seq) Err() error { return s.err }

func (s *Seq) add(w ...uint32) {
	s.words = append(s.words, w...)
	s.n++
}

func loc(t Tile) uint32 { return t.Row<<20 | t.Col<<25 }

// Write32 writes value to the register (or core data memory word) at addr of tile t.
func (s *Seq) Write32(t Tile, addr, value uint32) {
	s.add(opWrite, 0, loc(t)|addr&0xFFFFF, 0, value, 6<<2)
}

// MaskWrite writes value under mask to the register at addr of tile t.
func (s *Seq) MaskWrite(t Tile, addr, value, mask uint32) {
	s.add(opMaskWrite, 0, loc(t)|addr&0xFFFFF, 0, value, mask, 7<<2)
}

// Wait waits for the task completion token of channel ch (direction d) of shim tile t.
func (s *Seq) Wait(t Tile, d Dir, ch uint32) {
	s.add(opTCT, 4<<2, t.Row<<8|t.Col<<16|uint32(d), ch<<24|0x10100)
}

// BD is a shim DMA buffer descriptor (npu_dma_block_cmd): sizes and strides in 32-bit words,
// dimension 0 the innermost.
type BD struct {
	Length                uint32 // words in all
	PacketEnable          bool
	PacketID, PacketType  uint32
	D0Size, D0Stride      uint32 // 0 and 1: linear
	D1Size, D1Stride      uint32
	D2Stride              uint32
	Cache                 Cache
	IterSize, IterStride  uint32 // 1, 1: no repeat
	NextBD                uint32
	Valid                 bool
	LockRelVal, LockRelID uint32
	LockAcqEnable         bool
	LockAcqVal, LockAcqID uint32
}

// WriteBD writes BD id of shim tile t.
func (s *Seq) WriteBD(t Tile, id uint32, b BD) {
	if s.err == nil {
		switch {
		case b.D0Size > 1023 || b.D1Size > 1023:
			s.err = fmt.Errorf("npuseq: BD %d of tile %v: sizes %d, %d words (at most 1023)", id, t, b.D0Size, b.D1Size)
		case max(b.D0Stride, b.D1Stride, b.D2Stride, b.IterStride) > 1<<20:
			s.err = fmt.Errorf("npuseq: BD %d of tile %v: strides %d, %d, %d, %d words (at most 2^20)", id, t, b.D0Stride, b.D1Stride, b.D2Stride, b.IterStride)
		case b.IterSize > 64:
			s.err = fmt.Errorf("npuseq: BD %d of tile %v: %d repeats (at most 64)", id, t, b.IterSize)
		}
	}
	pe := uint32(0)
	if b.PacketEnable {
		pe = 1
	}
	v := uint32(0)
	if b.Valid {
		v = 1
	}
	ae := uint32(0)
	if b.LockAcqEnable {
		ae = 1
	}
	s.add(opBlockWrite, 0, loc(t)|id<<5|0x1D000, 12*4,
		b.Length, 0,
		pe<<30|b.PacketID<<19|b.PacketType<<16,
		b.D0Size<<20|(b.D0Stride-1),
		0xc0000000|b.D1Size<<20|(b.D1Stride-1),
		uint32(b.Cache)<<24|(b.D2Stride-1),
		(b.IterSize-1)<<20|(b.IterStride-1),
		b.NextBD<<27|v<<25|b.LockRelVal<<18|b.LockRelID<<13|ae<<12|b.LockAcqVal<<5|b.LockAcqID)
}

// Patch points BD id of shim tile t at argument arg's address plus off bytes.
func (s *Seq) Patch(t Tile, id, arg, off uint32) {
	s.add(opDDRPatch, 12<<2, 0, 0, 0, 0, loc(t)|id<<5|0x1D004, 0, arg, 0, off, 0)
}

// Token makes channel ch (direction d) of shim tile t send its task completion tokens to the
// controller (packet id pkt; FastFlowLM's default 15).
func (s *Seq) Token(t Tile, d Dir, ch, pkt uint32) {
	s.add(opMaskWrite, 0, 0x1D200+ch*0x08+0x10*uint32(d)+loc(t), 0, pkt<<8, 0x00001f00, 7<<2)
}

// Push puts BD id on the task queue of channel ch (direction d) of shim tile t, repeated
// repeat + 1 times, with a completion token where token is set.
func (s *Seq) Push(t Tile, d Dir, ch, id, repeat uint32, token bool) {
	addr := uint32(0x1d204)
	if d == MM2S {
		addr |= 0x10
	}
	if ch == 1 {
		addr += 0x8
	}
	tk := uint32(0)
	if token {
		tk = 1
	}
	s.add(opWrite, 0, loc(t)+addr, 0, id&0xF|(repeat&0xFF)<<16|tk<<31, 6<<2)
}

// Memcpy is npu_dma_memcpy_nd: a BD of shim tile t over argument arg (elements of elem bytes,
// 1, 2 or 4) at offset, sizes and strides given outermost first (4 each, as aiex's dma_memcpy_nd:
// size[0] the repeat count), patched to the argument, a token where d is S2MM (or token), and the
// BD pushed on channel ch unless push is false.
func (s *Seq) Memcpy(elem int, arg uint32, d Dir, t Tile, id, ch uint32, offset, size, stride [4]uint32,
	packetID int, packetType uint32, token bool, cache Cache, ctrlPacket uint32, push bool) {
	if d == S2MM {
		token = true
	}
	switch elem {
	case 1:
		size[3] >>= 2
		offset[3] >>= 2
		for i := 2; i >= 0; i-- {
			stride[i] >>= 2
		}
	case 2:
		size[3] >>= 1
		offset[3] >>= 1
		for i := 2; i >= 0; i-- {
			stride[i] >>= 1
		}
	}
	b := BD{Valid: true, Cache: cache, LockRelVal: 128}
	linear := size[1] == 1 && size[2] == 1
	b.Length = size[3] * size[2] * size[1]
	if packetID != -1 {
		b.PacketEnable, b.PacketID, b.PacketType = true, uint32(packetID), packetType
	}
	str := func(sz, st uint32) uint32 {
		if sz != 1 {
			return st
		}
		return 1
	}
	if linear {
		b.D0Stride, b.D1Stride, b.D2Stride = 1, 1, 1
		b.IterSize, b.IterStride = 1, 1
	} else {
		b.D0Size, b.D0Stride = size[3], str(size[3], stride[3])
		b.D1Size, b.D1Stride = size[2], str(size[2], stride[2])
		b.D2Stride = str(size[1], stride[1])
		b.IterSize, b.IterStride = size[0], 1
		if size[0] > 1 && stride[0] != 0 {
			b.IterStride = stride[0]
		} else if size[0] > 1 {
			b.IterSize = 1
		}
	}
	s.WriteBD(t, id, b)
	off := offset[3]
	for i := 2; i >= 0; i-- {
		off += offset[i] * stride[i]
	}
	s.Patch(t, id, arg, off*4)
	if token {
		s.Token(t, d, ch, ctrlPacket)
	}
	if push {
		s.Push(t, d, ch, id, size[0]-1, token)
	}
}

// Words is the sequence with its header (an NPU2 of 6 rows and 8 columns, one memory tile row).
func (s *Seq) Words() []uint32 {
	lines := 4 + len(s.words)
	out := make([]uint32, 0, lines)
	out = append(out, 0<<0|1<<8|4<<16|6<<24, 8|1<<8, uint32(s.n), uint32(lines)<<2)
	return append(out, s.words...)
}

// Raw appends n commands already encoded (the words of another sequence without its header).
func (s *Seq) Raw(words []uint32, n int) {
	s.words = append(s.words, words...)
	s.n += n
}

// Reset empties the sequence.
func (s *Seq) Reset() { s.words, s.n, s.err = s.words[:0], 0, nil }
