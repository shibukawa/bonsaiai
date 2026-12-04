package qwen4

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// tinyNGramCheckpoint writes a checkpoint of the release config with a small n-gram table (4
// heads of 32 values, the primes from 50 on: 240 rows) in three shards over two files, bf16, with
// the hashing buffers, and returns its directory, config and table.
func tinyNGramCheckpoint(t *testing.T) (string, *Config, [][]float32) {
	t.Helper()
	var top map[string]any
	if err := json.Unmarshal(releaseConfig(t), &top); err != nil {
		t.Fatal(err)
	}
	tc := top["text_config"].(map[string]any)
	tc["ngram_vocab_size_base"] = 50
	tc["heads_per_ngram"] = 2
	tc["ple_embed_dim"] = 128
	tc["make_ngram_vocab_size_divisible_by"] = 8
	raw, _ := json.Marshal(top)
	c, err := ParseConfig(raw)
	if err != nil {
		t.Fatal(err)
	}
	g, err := c.NGram()
	if err != nil {
		t.Fatal(err)
	}
	if g.TableRows != 240 {
		t.Fatalf("%d rows", g.TableRows)
	}
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), raw, 0o644); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(3, 4))
	table := make([][]float32, g.TableRows)
	for r := range table {
		table[r] = make([]float32, 32)
		for i := range table[r] {
			// bf16 values, a few large
			v := float32(rng.NormFloat64() * 0.02)
			if rng.IntN(50) == 0 {
				v *= 40
			}
			table[r][i] = math.Float32frombits(math.Float32bits(v) &^ 0xffff)
		}
	}
	bf16 := func(rows [][]float32) []byte {
		var b []byte
		for _, row := range rows {
			for _, v := range row {
				b = binary.LittleEndian.AppendUint16(b, uint16(math.Float32bits(v)>>16))
			}
		}
		return b
	}
	i64 := func(v []int64) []byte {
		var b []byte
		for _, x := range v {
			b = binary.LittleEndian.AppendUint64(b, uint64(x))
		}
		return b
	}
	p := "model.language_model.layers.1.ple.ple_embedding."
	out := func(name, dtype string, shape []int, b []byte) safetensors.Out {
		return safetensors.Out{Name: name, DType: dtype, Shape: shape, Size: int64(len(b)), Data: bytes.NewReader(b)}
	}
	files := map[string][]safetensors.Out{
		"model-1.safetensors": {
			out(p+"ngram_embedding.shard_0.weight", "BF16", []int{100, 32}, bf16(table[:100])),
			out(p+"ngram_embedding.shard_1.weight", "BF16", []int{90, 32}, bf16(table[100:190])),
		},
		"model-2.safetensors": {
			out(p+"ngram_embedding.shard_2.weight", "BF16", []int{50, 32}, bf16(table[190:])),
			out(p+"layer_multipliers", "I64", []int{3}, i64(g.Multipliers)),
			out(p+"ngram_heads_vocab_sizes", "I64", []int{4}, i64(g.Sizes)),
			out(p+"ngram_heads_offsets", "I64", []int{4}, i64(g.Offsets)),
		},
	}
	wm := map[string]string{}
	for f, ts := range files {
		for _, o := range ts {
			wm[o.Name] = f
		}
		if err := safetensors.Write(filepath.Join(dir, f), ts, nil); err != nil {
			t.Fatal(err)
		}
	}
	idx, _ := json.Marshal(map[string]any{"weight_map": wm})
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), idx, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir, c, table
}

func TestNGramTable(t *testing.T) {
	old := ngramPieceRows
	ngramPieceRows = 7 // pieces across the shards' ends
	defer func() { ngramPieceRows = old }()
	dir, c, table := tinyNGramCheckpoint(t)
	path := filepath.Join(t.TempDir(), NGramFile)
	if err := WriteNGramTable(qwen35.DirSource(dir), path, nil); err != nil {
		t.Fatal(err)
	}
	tab, err := OpenNGramTable(path, c)
	if err != nil {
		t.Fatal(err)
	}
	defer tab.Close()
	g := tab.NGram
	text := []int64{11, 12, 13, g.EOS, 14, 15, 11, 12, 13}
	want := refRows(g, text)
	ctx, ctx16 := g.NewContext(), g.NewContext()
	rows := make([]int64, g.Heads())
	emb := make([]float32, g.Heads()*32)
	emb16 := make([]byte, 2*len(emb))
	w, e := make([]byte, 16), make([]byte, 1)
	q := make([]float32, 32)
	hist := make([]int32, 0, len(text))
	for i, tok := range text {
		tab.Embed(emb, ctx, tok, rows)
		tab.EmbedF16(emb16, ctx16, tok, rows)
		// the same from the tokens up to it, as the chat engine asks (llm.ContextRows)
		hist = append(hist, int32(tok))
		if row := tab.Row([]float32{7}, hist); len(row) != 1+len(emb) || row[0] != 7 || !slices.Equal(row[1:], emb) {
			t.Fatalf("token %d: Row of the history differs from Embed", i)
		}
		for h, r := range want[i] {
			// the head's row as MXFP4 holds it, encoded a block at a time here
			for b := range 1 {
				mxfp4.Encode(w, e, table[r][32*b:32*(b+1)])
				mxfp4.Dequantize(q, w, e)
			}
			var peak float64 // the block's largest magnitude, which its scale follows
			for _, v := range table[r] {
				peak = max(peak, math.Abs(float64(v)))
			}
			for j := range 32 {
				got := emb[h*32+j]
				if got != q[j] {
					t.Fatalf("token %d head %d (row %d) value %d: %g, want %g", i, h, r, j, got, q[j])
				}
				if f16 := f16ToF32(binary.LittleEndian.Uint16(emb16[2*(h*32+j):])); f16 != got {
					t.Fatalf("token %d head %d value %d: fp16 %g, fp32 %g", i, h, j, f16, got)
				}
				if d := math.Abs(float64(got - table[r][j])); d > 0.2*peak {
					t.Fatalf("token %d head %d value %d: %g of %g", i, h, j, got, table[r][j])
				}
			}
		}
	}
}

func TestNGramTableChecks(t *testing.T) {
	dir, c, _ := tinyNGramCheckpoint(t)
	path := filepath.Join(t.TempDir(), NGramFile)
	if err := WriteNGramTable(qwen35.DirSource(dir), path, nil); err != nil {
		t.Fatal(err)
	}
	// a table of another seed is not this config's
	other := *c
	seed := int64(99)
	other.Seed = &seed
	if _, err := OpenNGramTable(path, &other); err == nil || !strings.Contains(err.Error(), "multipliers") {
		t.Errorf("another seed's config: %v", err)
	}
	// a checkpoint whose buffers are not the config's
	raw, _ := os.ReadFile(filepath.Join(dir, "config.json"))
	var top map[string]any
	json.Unmarshal(raw, &top)
	top["text_config"].(map[string]any)["seed"] = 99
	raw, _ = json.Marshal(top)
	os.WriteFile(filepath.Join(dir, "config.json"), raw, 0o644)
	if err := WriteNGramTable(qwen35.DirSource(dir), filepath.Join(t.TempDir(), NGramFile), nil); err == nil || !strings.Contains(err.Error(), "layer_multipliers") {
		t.Errorf("buffers of another seed: %v", err)
	}
}

func f16ToF32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := int(h>>10) & 31
	mant := uint32(h & 0x3ff)
	switch {
	case exp == 0 && mant == 0:
		return math.Float32frombits(sign)
	case exp == 0:
		return float32(math.Copysign(float64(mant)/1024*math.Pow(2, -14), float64(int(h>>15)*-2+1)))
	case exp == 31:
		return math.Float32frombits(sign | 0x7f800000 | mant<<13)
	}
	return math.Float32frombits(sign | uint32(exp-15+127)<<23 | mant<<13)
}

// failingSource fails the reads of tensors after the first ok of them.
type failingSource struct {
	qwen35.DirSource
	mu sync.Mutex
	ok int
}

func (s *failingSource) ReadRange(name string, off, n int64) ([]byte, error) {
	if off > 8 { // not a header
		s.mu.Lock()
		s.ok--
		fail := s.ok < 0
		s.mu.Unlock()
		if fail {
			return nil, errors.New("cut off")
		}
	}
	return s.DirSource.ReadRange(name, off, n)
}

func TestNGramTableResumes(t *testing.T) {
	oldRows, oldSave := ngramPieceRows, ngramSaveEvery
	ngramPieceRows, ngramSaveEvery = 7, 0
	defer func() { ngramPieceRows, ngramSaveEvery = oldRows, oldSave }()
	dir, _, _ := tinyNGramCheckpoint(t)
	whole := filepath.Join(t.TempDir(), NGramFile)
	if err := WriteNGramTable(qwen35.DirSource(dir), whole, nil); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), NGramFile)
	if err := WriteNGramTable(&failingSource{DirSource: qwen35.DirSource(dir), ok: 15}, path, nil); err == nil {
		t.Fatal("a run cut off did not fail")
	}
	var log bytes.Buffer
	if err := WriteNGramTable(qwen35.DirSource(dir), path, &log); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(log.String(), "going on from piece") {
		t.Errorf("the second run began again: %s", log.String())
	}
	a, _ := os.ReadFile(whole)
	b, _ := os.ReadFile(path)
	if !bytes.Equal(a, b) {
		t.Errorf("the file written in two runs differs from the one of one run")
	}
	if _, err := os.Stat(path + ".progress"); err == nil {
		t.Errorf("the progress file is left")
	}
}
