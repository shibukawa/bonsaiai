package flmdec

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// TestG4PreSeqGold checks the fused prefill overlay's sequences and its bf16 packing against
// FastFlowLM's (testdata/g4pre_gold.bin.gz: tools/amd/flm/gemma4-pre-gold.cpp).
func TestG4PreSeqGold(t *testing.T) {
	gold := readGold(t, "testdata/g4pre_gold.bin.gz")
	cases := map[string]func(q *npuseq.Seq){}
	type mm struct {
		L, Din, Dout, w, y, act int
		bf                      bool
	}
	for _, m := range []mm{
		{128, 2560, 3072, 0, 0, 0, false}, {256, 2560, 6144, 5120, 0, 0, false}, {512, 2048, 2560, 40960, 2560 * 512, 0, false},
		{128, 4096, 2560, 0, 0, 0, false}, {256, 2560, 20480, 0, 0, 0, false}, {128, 10240, 2560, 1024, 0, 0, false},
		{128, 2560, 512, 0, 0, 2, false}, {256, 2560, 10752, 0, 0, 0, true}, {128, 256, 2560, 4096, 0, 0, true},
		{128, 2560, 384, 0, 0, 2, true},
	} {
		b := 0
		if m.bf {
			b = 1
		}
		cases[fmt.Sprintf("mm %d %d %d %d %d %d %d", m.L, m.Din, m.Dout, m.w, m.y, m.act, b)] = func(q *npuseq.Seq) {
			G4MMSeq(q, m.L, m.Din, m.Dout, m.w, m.y, m.act, m.bf, nil)
		}
	}
	for name, mk := range cases {
		if !strings.HasPrefix(name, "mm ") {
			continue
		}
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
	pk := gold["bf16_pack 128 512"]
	raw := make([]byte, 4*len(pk))
	for i, v := range pk {
		binary.LittleEndian.PutUint32(raw[4*i:], v)
	}
	const N, K = 128, 512
	w := make([]float32, N*K)
	for i := range w {
		w[i] = bf16f(binary.LittleEndian.Uint16(raw[2*i:]))
	}
	got := make([]byte, N*K*5/2)
	packBF16MM(got, w, N, K)
	if want := raw[2*N*K:]; !bytes.Equal(got, want[:len(got)]) {
		t.Error("bf16_pack differs")
	}
}

// TestG4SeqFields checks that no BD of G4's sequences overflows its fields at the longest
// context and pass (npuseq.Seq.Err).
func TestG4SeqFields(t *testing.T) {
	s := g4E4B
	const maxL, rows = 32768, 2048
	for _, li := range []int{0, 5, 24, 29} {
		l := s.Layer(li, maxL+128)
		l.KVInter = true
		for _, pos := range []int{0, 511, 4095, maxL - 1} {
			var q npuseq.Seq
			L, from := pos+1, 0
			if l.Local {
				L = min(pos+1, s.Window)
				from = pos + 1 - L
			}
			G4LayerSeq(&q, s, l, L, pos, from)
			if err := q.Err(); err != nil {
				t.Errorf("layer %d at %d: %v", li, pos, err)
			}
		}
		col, win := G4AttnFull, maxL
		if l.Local {
			col, win = G4AttnSWA, s.Window
		}
		heads := []int{0, 1, 2, 3, 4, 5, 6, 7}
		for _, a0 := range []int{0, 4096, maxL - rows} {
			var q npuseq.Seq
			G4AttnSeq(&q, col, a0, a0+rows, win, heads, 8, 2, func(h int) int { return h / 4 }, l.KVRowStride(), l.KVOff(0, true))
			if err := q.Err(); err != nil {
				t.Errorf("layer %d attention from %d: %v", li, a0, err)
			}
		}
	}
	for _, mm := range [][2]int{{2560, 20480}, {10240, 2560}, {2560, 10752}, {4096, 2560}} {
		var q npuseq.Seq
		G4MMSeq(&q, rows, mm[0], mm[1], 0, 0, 0, false, nil)
		if err := q.Err(); err != nil {
			t.Errorf("mm %v: %v", mm, err)
		}
	}
}

// TestGeluTanh checks the fast GELU against math.Tanh's.
func TestGeluTanh(t *testing.T) {
	for x := float32(-12); x < 12; x += 0.0137 {
		want := 0.5 * float64(x) * (1 + math.Tanh(0.7978845608028654*float64(x+0.044715*x*x*x)))
		if d := math.Abs(float64(geluTanh(x)) - want); d > 1e-6+1e-5*math.Abs(want) {
			t.Fatalf("gelu(%g) %g, want %g", x, geluTanh(x), want)
		}
	}
}
