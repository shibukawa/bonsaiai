package qwen4

import (
	"math/rand/v2"
	"slices"
	"testing"
)

// The buffers of Qwen4-35B-A3B's checkpoint (model.language_model.layers.1.ple.ple_embedding.*,
// read from model-00033-of-00033.safetensors), which NGram computes from the config.
var (
	releaseMultipliers = []int64{23703573157769, 20109073645365, 8052911324071}
	releaseOffsets     = []int64{0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747}
	releaseSizes       = []int64{10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339}
)

func releaseNGram(t *testing.T) *NGram {
	t.Helper()
	c, err := ParseConfig(releaseConfig(t))
	if err != nil {
		t.Fatal(err)
	}
	g, err := c.NGram()
	if err != nil {
		t.Fatal(err)
	}
	return g
}

func TestNGramBuffers(t *testing.T) {
	g := releaseNGram(t)
	if !slices.Equal(g.Multipliers, releaseMultipliers) {
		t.Errorf("multipliers %v, the checkpoint's %v", g.Multipliers, releaseMultipliers)
	}
	if !slices.Equal(g.Sizes, releaseSizes) || !slices.Equal(g.Offsets, releaseOffsets) {
		t.Errorf("sizes %v offsets %v", g.Sizes, g.Offsets)
	}
	// 128 shards of 1,250,028 rows in the checkpoint
	if g.TableRows != 128*1250028 || g.EOS != 248044 {
		t.Errorf("%d rows, eos %d", g.TableRows, g.EOS)
	}
}

// refRows is Qwen4MoeTextNGramEmbedding.forward's ngram_ids over a whole text at once, without
// a cache: the history is the end of text token twice, then the text; a shift's token is the
// end of text token where the position is less than the shift into its segment, a segment
// beginning after each end of text token (_shift_right_ignore_eos).
func refRows(g *NGram, text []int64) [][]int64 {
	ctxLen := g.Size - 1
	hist := make([]int64, 0, ctxLen+len(text))
	for range ctxLen {
		hist = append(hist, g.EOS)
	}
	hist = append(hist, text...)
	shifted := make([][]int64, g.Size)
	for s := range g.Size {
		shifted[s] = make([]int64, len(hist))
		prevEOS := -1 // the last end of text position before pos
		for pos := range hist {
			segStart := prevEOS + 1
			if pos-segStart >= s && pos-s >= 0 {
				shifted[s][pos] = hist[pos-s]
			} else {
				shifted[s][pos] = g.EOS
			}
			if hist[pos] == g.EOS {
				prevEOS = pos
			}
		}
	}
	var out [][]int64
	for pos := ctxLen; pos < len(hist); pos++ {
		var ids []int64
		h := 0
		for n := 2; n <= g.Size; n++ {
			mixed := shifted[0][pos] * g.Multipliers[0]
			for k := 1; k < n; k++ {
				mixed ^= shifted[k][pos] * g.Multipliers[k]
			}
			for range g.PerN {
				r := ((mixed % g.Sizes[h]) + g.Sizes[h]) % g.Sizes[h]
				ids = append(ids, r+g.Offsets[h])
				h++
			}
		}
		out = append(out, ids)
	}
	return out
}

func TestNGramRows(t *testing.T) {
	g := releaseNGram(t)
	// the release's products stay under 2^63; multipliers that wrap make negative hashes, which
	// torch.remainder takes to the divisor's sign
	wrap := *g
	wrap.Multipliers = []int64{1<<62 + 3, 1<<61 + 5, 1<<60 + 7}
	for _, g := range []*NGram{g, &wrap} {
		testNGramRows(t, g)
	}
}

func testNGramRows(t *testing.T, g *NGram) {
	rng := rand.New(rand.NewPCG(1, 2))
	for trial := range 20 {
		text := make([]int64, 1+rng.IntN(40))
		for i := range text {
			text[i] = rng.Int64N(248320)
			if rng.IntN(6) == 0 {
				text[i] = g.EOS
			}
		}
		if trial == 0 {
			text = []int64{g.EOS, g.EOS, 5, g.EOS, 7, 8, 9}
		}
		want := refRows(g, text)
		ctx := g.NewContext()
		rows := make([]int64, g.Heads())
		for i, tok := range text {
			g.Rows(ctx, tok, rows)
			if !slices.Equal(rows, want[i]) {
				t.Fatalf("text %v, token %d: rows %v, want %v", text, i, rows, want[i])
			}
			for h, r := range rows {
				if r < g.Offsets[h] || r >= g.Offsets[h]+g.Sizes[h] {
					t.Fatalf("head %d's row %d outside its part", h, r)
				}
			}
		}
	}
}
