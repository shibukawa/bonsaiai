package flmdec

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// g4E4B is Gemma 4 E4B's shapes (google/gemma-4-E4B-it's config.json).
var g4E4B = G4Shape{D: 2560, Heads: 8, KVHeads: 2, DHLocal: 256, DHGlobal: 512, Inter: 10240, PLI: 256,
	Layers: 42, Shared: 18, Period: 6, Vocab: 262144, Window: 512, Softcap: 30}

func readGold(t *testing.T, path string) map[string][]uint32 {
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	raw, err := io.ReadAll(zr)
	if err != nil {
		t.Fatal(err)
	}
	gold := map[string][]uint32{}
	for r := bytes.NewReader(raw); r.Len() > 0; {
		var n uint32
		binary.Read(r, binary.LittleEndian, &n)
		name := make([]byte, n)
		r.Read(name)
		binary.Read(r, binary.LittleEndian, &n)
		w := make([]uint32, n)
		binary.Read(r, binary.LittleEndian, w)
		gold[string(name)] = w
	}
	return gold
}

// TestG4SeqGold checks the Gemma 4 decode layer's and LM head's sequences against those
// FastFlowLM's host code writes (testdata/g4_gold.bin.gz: tools/amd/flm/gemma4-gold.cpp on
// Gemma 4 E4B's config, MAX_L 4096).
func TestG4SeqGold(t *testing.T) {
	gold := readGold(t, "testdata/g4_gold.bin.gz")
	s := g4E4B
	cases := map[string]func(q *npuseq.Seq){
		"lm_head": func(q *npuseq.Seq) { G4LMHeadSeq(q, s.D, G4VocabPad(s.Vocab), s.Softcap, 49152) },
	}
	for _, li := range []int{0, 5, 24, 29} {
		for _, L := range []int{1, 2, 17, 100, 512, 600} {
			cases[fmt.Sprintf("layer %d L %d", li, L)] = func(q *npuseq.Seq) { G4LayerSeq(q, s, s.Layer(li, 4096), L, L-1, 0) }
		}
	}
	if len(gold) != len(cases) {
		t.Errorf("%d gold cases, %d here", len(gold), len(cases))
	}
	for name, mk := range cases {
		want, ok := gold[name]
		if !ok {
			t.Fatalf("no gold %q", name)
		}
		var q npuseq.Seq
		mk(&q)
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
}
