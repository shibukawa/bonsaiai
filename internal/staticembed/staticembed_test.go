package staticembed

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chatwire"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// tiny writes a model of 8 tokens and 40 dimensions (row r, column j: r+j/64, exact in F16) with
// a tokenizer truncating at 4 tokens.
func tiny(t *testing.T) (tokPath, wPath string) {
	t.Helper()
	dir := t.TempDir()
	vocab := map[string]int32{"[UNK]": 0, "a": 1, "b": 2, "c": 3, "##d": 4, "!": 5, "e": 6, "f": 7}
	tj, _ := json.Marshal(map[string]any{
		"added_tokens":  []any{},
		"normalizer":    map[string]any{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": true},
		"pre_tokenizer": map[string]any{"type": "BertPreTokenizer"},
		"truncation":    map[string]any{"max_length": 4},
		"model":         map[string]any{"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100, "vocab": vocab},
	})
	tokPath = filepath.Join(dir, "tokenizer.json")
	if err := os.WriteFile(tokPath, tj, 0o644); err != nil {
		t.Fatal(err)
	}
	const rows, width = 8, 40
	raw := make([]byte, 2*rows*width)
	for r := range rows {
		vals := make([]float32, width)
		for j := range vals {
			vals[j] = float32(r) + float32(j)/64
		}
		vecops.F32ToF16(raw[2*r*width:], vals)
	}
	wPath = filepath.Join(dir, "model.safetensors")
	err := safetensors.Write(wPath, []safetensors.Out{{Name: TableName, DType: "F16", Shape: []int{rows, width}, Size: int64(len(raw)), Data: bytes.NewReader(raw)}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	return tokPath, wPath
}

func TestTiny(t *testing.T) {
	tokPath, wPath := tiny(t)
	m, err := Load(tokPath, wPath, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.Dim() != 40 || m.MaxTokens() != 4 {
		t.Fatalf("dim %d, max tokens %d", m.Dim(), m.MaxTokens())
	}
	// "A cd" is a, c, ##d: rows 1, 3 and 4, a mean of 8/3 + j/64
	mean, err := m.Mean(m.Tok.Encode("A cd"))
	if err != nil {
		t.Fatal(err)
	}
	for j, v := range mean {
		if want := float32(8)/3 + float32(j)/64; math.Abs(float64(v-want)) > 1e-5 {
			t.Fatalf("mean[%d] = %v, want %v", j, v, want)
		}
	}
	e, err := m.Embed("A cd", false)
	if err != nil || e.Tokens != 3 || e.Truncated || len(e.Vector) != 40 {
		t.Fatalf("%+v %v", e, err)
	}
	if n := norm(e.Vector); math.Abs(n-1) > 1e-6 {
		t.Errorf("length %v", n)
	}
	if _, err := m.Embed("a b c e f", false); !errors.Is(err, chatwire.ErrTooLong) {
		t.Errorf("5 tokens: %v", err)
	}
	if e, err := m.Embed("a b c e f", true); err != nil || e.Tokens != 4 || !e.Truncated {
		t.Errorf("5 tokens truncated: %+v %v", e, err)
	}
	if _, err := m.Embed(" ​ ", false); !errors.Is(err, chatwire.ErrEmpty) {
		t.Errorf("no tokens: %v", err)
	}

	// the first 16 dimensions, scaled again
	m16, err := Load(tokPath, wPath, 16)
	if err != nil {
		t.Fatal(err)
	}
	e16, err := m16.Embed("A cd", false)
	m16.Close()
	if err != nil || len(e16.Vector) != 16 {
		t.Fatalf("%+v %v", e16, err)
	}
	cut := slices.Clone(mean[:16])
	normalize(cut)
	for j := range cut {
		if math.Abs(float64(cut[j]-e16.Vector[j])) > 1e-6 {
			t.Fatalf("[%d] %v, want %v", j, e16.Vector[j], cut[j])
		}
	}
	if _, err := Load(tokPath, wPath, 41); err == nil {
		t.Error("41 dimensions of 40 loaded")
	}

	m.Close()
	if _, err := m.Embed("a", false); !errors.Is(err, chatwire.ErrClosed) {
		t.Errorf("after Close: %v", err)
	}
}

func norm(v []float32) float64 {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	return math.Sqrt(s)
}

// TestBekkoGolden compares the embeddings with Sentence Transformers' (testdata/golden.json, from
// tools/ref/static_embed_golden.py) for bekko-static-embedding-v1 in BONSAIAI_TEST_BEKKO_DIR, at
// the full width and cut to 512 and 128: the same tokens, and a cosine of 0.99999 or more.
func TestBekkoGolden(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_BEKKO_DIR")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_BEKKO_DIR not set")
	}
	raw, err := os.ReadFile("testdata/golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Text      string
		Dim       int
		IDs       []int32
		Embedding []float32
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	models := map[int]*Model{}
	for _, c := range cases {
		m := models[c.Dim]
		if m == nil {
			if m, err = Load(filepath.Join(dir, "tokenizer.json"), filepath.Join(dir, "model.safetensors"), c.Dim); err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			models[c.Dim] = m
		}
		if ids := m.Tok.Encode(c.Text); !slices.Equal(ids, c.IDs) {
			t.Errorf("%q: tokens %v, want %v", c.Text, ids, c.IDs)
			continue
		}
		e, err := m.Embed(c.Text, false)
		if err != nil {
			t.Fatal(err)
		}
		if cos := chatwire.Cosine(e.Vector, c.Embedding); cos < 0.99999 {
			t.Errorf("%q (%d): cosine %.7f", c.Text, c.Dim, cos)
		}
	}
	if len(models) != 3 {
		t.Errorf("widths %d", len(models))
	}
}

func BenchmarkBekko(b *testing.B) {
	dir := os.Getenv("BONSAIAI_TEST_BEKKO_DIR")
	if dir == "" {
		b.Skip("BONSAIAI_TEST_BEKKO_DIR not set")
	}
	m, err := Load(filepath.Join(dir, "tokenizer.json"), filepath.Join(dir, "model.safetensors"), 0)
	if err != nil {
		b.Fatal(err)
	}
	defer m.Close()
	text := "寿司はとても美味しいです。東京の築地で食べました！ Sushi is delicious, and the fish market in Tsukiji is famous for it."
	b.ReportMetric(float64(len(m.Tok.Encode(text))), "tokens")
	for b.Loop() {
		if _, err := m.Embed(text, false); err != nil {
			b.Fatal(err)
		}
	}
}
