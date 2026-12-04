package tokenizer

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// TestWordPieceBekko compares WordPiece, read from the JSON and mapped from its binary file, with
// the tokenizers library (testdata/
// bekko-static-embedding-v1.json, from tools/ref/static_embed_golden.py: texts of many languages,
// controls, long words and random strings) on bekko-static-embedding-v1's tokenizer.json, in
// BONSAIAI_TEST_BEKKO_DIR; skipped without it. Every code point alone ("a"+c+"b") was compared
// too when wpOverrides was made.
func TestWordPieceBekko(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_BEKKO_DIR")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_BEKKO_DIR not set")
	}
	src := filepath.Join(dir, "tokenizer.json")
	text, err := LoadWordPiece(src) // CacheDir is "" in a test: the JSON itself
	if err != nil {
		t.Fatal(err)
	}
	if text.file != nil {
		t.Fatal("the text was not read")
	}
	// the binary file as an export's finish and chat.PrepareTokenizer write it (WriteBinary),
	// which LoadWordPiece takes for the tokenizer.json beside it
	tmp := t.TempDir()
	bin := filepath.Join(tmp, "tokenizer.tok")
	if err := WriteBinary(src, bin); err != nil {
		t.Fatal(err)
	}
	mapped, err := LoadWordPiece(filepath.Join(tmp, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	if mapped.file == nil {
		t.Fatal("the binary file was not mapped")
	}
	raw, err := os.ReadFile("testdata/bekko-static-embedding-v1.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Text string
		IDs  []int32
	}
	var rows [][2]json.RawMessage
	if err := json.Unmarshal(raw, &rows); err != nil {
		t.Fatal(err)
	}
	for _, r := range rows {
		var c struct {
			Text string
			IDs  []int32
		}
		if err := json.Unmarshal(r[0], &c.Text); err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(r[1], &c.IDs); err != nil {
			t.Fatal(err)
		}
		cases = append(cases, c)
	}
	if len(cases) < 300 {
		t.Fatalf("%d cases", len(cases))
	}
	for _, tok := range []*WordPiece{text, mapped} {
		for _, c := range cases {
			if got := tok.Encode(c.Text); !slices.Equal(got, c.IDs) && !(len(got) == 0 && len(c.IDs) == 0) {
				t.Errorf("%q (binary %v):\n got %v\nwant %v", c.Text, tok.file != nil, got, c.IDs)
			}
		}
	}
}

// TestWordPieceRules checks the normalizer and the pre-tokenizer on a small vocabulary: controls
// dropped, CJK ideographs apart, accents (and kana's voicing marks) stripped, lowercase,
// punctuation apart, the longest pieces first, a word with no pieces and one too long [UNK],
// and the classes the tokenizers library's older tables give (wpOverrides).
func TestWordPieceRules(t *testing.T) {
	vocab := map[string]int32{"[UNK]": 0, "un": 1, "##aff": 2, "##able": 3, "!": 4, "日": 5, "本": 6,
		"かき": 7, "cafe": 8, "a": 9, "##b": 10, "i": 11, "##stanbul": 12, "##\u0890": 13, "\u166d": 14}
	text := newWordPiece(vocab, wordPieceMeta{Unk: 0, Prefix: "##", MaxChar: 10, Clean: true, Chinese: true, Strip: true, Lower: true})
	// the same from its binary file, mapped
	bin := filepath.Join(t.TempDir(), "tokenizer.tok")
	if err := text.WriteBinary(bin); err != nil {
		t.Fatal(err)
	}
	mapped, err := loadWordPieceBinary(bin)
	if err != nil {
		t.Fatal(err)
	}
	if mapped.VocabSize() != len(vocab) || mapped.wordPieceMeta != text.wordPieceMeta {
		t.Fatalf("binary: %d tokens, %+v", mapped.VocabSize(), mapped.wordPieceMeta)
	}
	for _, tok := range []*WordPiece{text, mapped} {
		testWordPieceRules(t, tok)
	}
}

func testWordPieceRules(t *testing.T, tok *WordPiece) {
	t.Helper()
	for _, c := range []struct {
		text string
		want []int32
	}{
		{"UnAffable!", []int32{1, 2, 3, 4}},
		{"日本", []int32{5, 6}},
		{"がき", []int32{7}},             // が is か and a voicing mark (NFD), which is dropped
		{"Café\u200b\x00", []int32{8}}, // a format and a control character dropped
		{"İstanbul", []int32{11, 12}},
		{"unknown", []int32{0}},
		{"unaffableaff", []int32{0}}, // over 10 characters
		{"\tun\u3000aff", []int32{1, 0}},
		{"a\u0890", []int32{9, 13}},     // a format character in Go's tables, a letter in the library's
		{"a\u166da", []int32{9, 14, 9}}, // punctuation in the library's tables, So in Go's
	} {
		if got := tok.Encode(c.text); !slices.Equal(got, c.want) {
			t.Errorf("%q: got %v, want %v", c.text, got, c.want)
		}
	}
}
