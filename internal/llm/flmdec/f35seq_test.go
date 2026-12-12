package flmdec

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// TestF35SeqGold checks the Qwen3.5-4B decode overlay's sequences against those FastFlowLM's engine
// writes (testdata/q35_gold.bin.gz: tools/amd/flm/qwen35-gold.cpp on Qwen3.5-4B's config, MAX_L 32768).
func TestF35SeqGold(t *testing.T) {
	f, err := os.Open("testdata/q35_gold.bin.gz")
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
	s := F35Shape{D: 2560, DH: 256, Heads: 16, KVHeads: 4, LinQK: 128, LinV: 128, LinKH: 16, LinVH: 32, Conv: 4, Inter: 9216, MaxL: 32768}
	gen := &f35Seq{s: s, l: s.layout()}
	cases := map[string]func(q *npuseq.Seq){
		"linear first": func(q *npuseq.Seq) { gen.Linear(q, true) },
		"linear":       func(q *npuseq.Seq) { gen.Linear(q, false) },
		"lm_head q4k":  func(q *npuseq.Seq) { gen.LMHead(q, 248832) },
	}
	for _, L := range []int{1, 2, 17, 100} {
		cases[fmt.Sprintf("set_context %d", L)] = func(q *npuseq.Seq) { gen.SetContext(q, L) }
		cases[fmt.Sprintf("attention %d", L)] = func(q *npuseq.Seq) { gen.Attention(q, L) }
	}
	for _, P := range []int{512, 1024, 2048} {
		p := fmt.Sprintf(" %d", P)
		mm := func(din int, segs []mmSeg, w, act int, hid bool) func(q *npuseq.Seq) {
			return func(q *npuseq.Seq) { genMM(q, P, din, segs, w, act, 0, hid) }
		}
		cases["mm gdn qkv"+p] = mm(2560, []mmSeg{{8192, 3 * 8192, 0}}, 40919040, 0, false)
		cases["mm gdn z"+p] = mm(2560, []mmSeg{{4096, 0, 0}}, 53043200, 1, false)
		cases["mm gdn out"+p] = mm(4096, []mmSeg{{2560, 0, 0}}, 59105280, 0, false)
		cases["mm attn qkv"+p] = mm(2560, []mmSeg{{4096, 0, 0}, {1024, 4096 * P, 0}, {1024, 5120 * P, 0}}, 40919040, 0, false)
		cases["mm attn gate"+p] = mm(2560, []mmSeg{{4096, 0, 0}}, 50012160, 0, false)
		cases["mm attn o"+p] = mm(4096, []mmSeg{{2560, 0, 0}}, 56074240, 0, false)
		cases["mm upgate"+p] = mm(2560, []mmSeg{{18432, 0, 0}}, 0, 5, false)
		cases["mm down"+p] = mm(9216, []mmSeg{{2560, 0, 0}}, 27279360, 0, true)
		cases["conv"+p] = func(q *npuseq.Seq) { genConv(q, P+3, 8192, P, 0) }
		for _, P0 := range []int{0, 7, 600} {
			cases[fmt.Sprintf("mha %d%s", P0, p)] = func(q *npuseq.Seq) { genMHA(q, P0, P, 16, 4, 256, 32768) }
		}
	}
	for _, T := range []int{1, 100, 128, 513} {
		P := (T + 511) / 512 * 512
		cases[fmt.Sprintf("gdn %d", T)] = func(q *npuseq.Seq) { genGDN(q, T, 3*8192/2, P*32) }
	}
	for _, pr := range [][2]int{{0, 1}, {1, 3}, {3, 0}, {1, 0}, {0, 4}, {4, 0}, {1, 5}, {5, 1}, {0, 2}, {2, 1}, {2, 0}, {1, 6}, {6, 1}} {
		cases[fmt.Sprintf("verify gdn %d %d", pr[0], pr[1])] = func(q *npuseq.Seq) { gen.VerifyGDN(q, pr[0]*8*2560, pr[1]*8*2560) }
	}
	for _, ctx := range []int{1, 7, 600, 16376} {
		cases[fmt.Sprintf("verify attn %d", ctx)] = func(q *npuseq.Seq) { gen.VerifyAttention(q, ctx, 0, 8*2560) }
	}
	cases["verify lm8"] = func(q *npuseq.Seq) { gen.VerifyLMHead(q, 243) }
	dg := &dfGeo{}
	var did [8]int
	for l := 0; l < 5; l++ {
		a, b, c, d := dg.add(6144, 2560, true), dg.add(2560, 4096, true), dg.add(18432, 2560, true), dg.add(2560, 9216, true)
		e := dg.add(640, 2560, false)
		dg.add(640, 2560, false)
		if l == 0 {
			did = [8]int{a, b, c, d, e}
		}
	}
	did[5], did[6], did[7] = dg.add(2560, 12800, true), dg.add(10240, 2560, true), dg.add(65536, 2560, true)
	dg.commit()
	for i, n := range []string{"qkv", "o", "gu", "down", "dyn", "fc", "kv", "vocab"} {
		mx := dg.m[did[i]]
		cases["draft "+n] = func(q *npuseq.Seq) {
			if mx.q4k {
				genDraftQ4K(q, dg, mx)
			} else {
				genDraftGEMMB(q, dg, mx)
			}
		}
	}
	for _, k := range [][4]int{{0, 1, 0, 1}, {2, 2, 0, 1}, {0, 4, 0, 4}} {
		cases[fmt.Sprintf("draft attn %d %d %d %d", k[0], k[1], k[2], k[3])] = func(q *npuseq.Seq) { genDraftAttn(q, [2]int{k[0], k[2]}, [2]int{k[1], k[3]}) }
	}
	if tr, ok := gold["draft transforms"]; ok {
		raw := make([]byte, 4*len(tr))
		for i, w := range tr {
			binary.LittleEndian.PutUint32(raw[4*i:], w)
		}
		src, want := raw[:4*4736], raw[4*4736:8*4736]
		got := make([]byte, 4*4736)
		for i := 0; i < 4; i++ {
			q4kToNPU(got[i*4736:], src[i*4736:])
		}
		if !bytes.Equal(got, want) {
			t.Error("draft transforms: q4k_to_npu differs")
		}
		f := make([]float32, 4096)
		for i := range f {
			f[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[8*4736+4*i:]))
		}
		blk := raw[8*4736+4*4096 : 8*4736+4*4096+4096/8*9]
		if got := toBlocks(f); !bytes.Equal(got, blk) {
			for i := range got {
				if got[i] != blk[i] {
					t.Errorf("draft transforms: to_blocks byte %d %#x, gold %#x", i, got[i], blk[i])
					break
				}
			}
		}
	} else {
		t.Error("no gold draft transforms")
	}
	if pk, ok := gold["pack"]; ok {
		raw := make([]byte, 4*len(pk))
		for i, w := range pk {
			binary.LittleEndian.PutUint32(raw[4*i:], w)
		}
		x := make([]uint16, 16*512)
		for i := range x {
			x[i] = binary.LittleEndian.Uint16(raw[2*i:])
		}
		got := make([]byte, 16*512/8*9)
		packX(got, x, 16, 512)
		if want := raw[2*len(x) : 2*len(x)+len(got)]; !bytes.Equal(got, want) {
			for i := range got {
				if got[i] != want[i] {
					t.Errorf("pack: byte %d %#x, gold %#x", i, got[i], want[i])
					break
				}
			}
		}
	} else {
		t.Error("no gold pack")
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
