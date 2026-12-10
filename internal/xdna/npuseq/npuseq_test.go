package npuseq

import (
	"encoding/binary"
	"os"
	"testing"
)

// TestFLMGold checks the words against FastFlowLM's npu_sequence for the same commands
// (testdata/flm_gold.bin, written by its npu_instr_utils.hpp: rtp_write, npu_maskwrite, four
// npu_dma_memcpy_nd and npu_dma_wait, in that order).
func TestFLMGold(t *testing.T) {
	b, err := os.ReadFile("testdata/flm_gold.bin")
	if err != nil {
		t.Fatal(err)
	}
	want := make([]uint32, len(b)/4)
	for i := range want {
		want[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	var s Seq
	s.Write32(Tile{0, 5}, 0x8200+20, 16)
	s.MaskWrite(Tile{3, 2}, 0x1234, 0xabcd, 0xff00)
	s.Memcpy(4, 0, MM2S, Tile{3, 0}, 5, 1, [4]uint32{0, 0, 0, 64}, [4]uint32{1, 1, 1, 1184}, [4]uint32{0, 0, 0, 1}, -1, 0, false, NormalCache, 15, true)
	s.Memcpy(1, 1, MM2S, Tile{2, 0}, 7, 0, [4]uint32{0, 0, 0, 0}, [4]uint32{2, 3, 4, 4736}, [4]uint32{9472, 1000, 20000, 1}, -1, 0, false, NormalCache, 15, true)
	s.Memcpy(4, 2, S2MM, Tile{0, 0}, 1, 0, [4]uint32{0, 0, 0, 96}, [4]uint32{1, 1, 1, 96}, [4]uint32{0, 0, 0, 1}, -1, 0, false, NormalCache, 15, true)
	s.Wait(Tile{0, 0}, S2MM, 0)
	s.Memcpy(2, 1, MM2S, Tile{6, 0}, 2, 1, [4]uint32{0, 0, 2, 8}, [4]uint32{1, 1, 4, 256}, [4]uint32{0, 0, 512, 1}, 3, 0, false, NoCache, 15, false)
	got := s.Words()
	if len(got) != len(want) {
		t.Fatalf("%d words, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("word %d: %08x, want %08x", i, got[i], want[i])
		}
	}
}
