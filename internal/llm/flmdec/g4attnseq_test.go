package flmdec

import (
	"fmt"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// TestG4Attn2Gold checks the standalone attention overlays' sequences against FastFlowLM's
// (testdata/g4attn_gold.bin.gz: tools/amd/flm/gemma4-attn-gold.cpp, FastFlowLM's halves of the
// keys and values) and that ours ([K | V] rows, 32768 positions) fit their BDs.
func TestG4Attn2Gold(t *testing.T) {
	gold := readGold(t, "testdata/g4attn_gold.bin.gz")
	for _, c := range [][5]int{{512, 0, 256, 4096, 0}, {512, 384, 1536, 4096, 0}, {256, 0, 256, 4096, 512}, {256, 640, 2048, 8192, 512}} {
		a := G4Attn512
		if c[0] == 256 {
			a = G4Attn256
		}
		name := fmt.Sprintf("attn %d %d %d %d", c[0], c[1], c[2], c[3])
		want, ok := gold[name]
		if !ok {
			t.Fatalf("no gold %q", name)
		}
		var q npuseq.Seq
		G4Attn2Seq(&q, a, c[1], c[2], c[4], 8, 4, 2*c[0], c[3]*c[0]*2)
		got := q.Words()
		if len(got) != len(want) {
			t.Errorf("%s: %d words, gold %d", name, len(got), len(want))
		}
		for i := range min(len(got), len(want)) {
			if got[i] != want[i] {
				t.Errorf("%s: word %d %#x, gold %#x", name, i, got[i], want[i])
				break
			}
		}
	}
	for _, li := range []int{0, 5} {
		l := g4E4B.Layer(li, 32768+128)
		l.KVInter = true
		a, win := G4Attn512, 0
		if l.Local {
			a, win = G4Attn256, 512
		}
		var q npuseq.Seq
		G4Attn2Seq(&q, a, 30720, 32768, win, 8, 4, l.KVRowStride(), l.KVOff(0, true))
		if err := q.Err(); err != nil {
			t.Errorf("layer %d: %v", li, err)
		}
	}
}
