package tokenizer

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// Tekken's pattern against the pieces Hugging Face's tokenizers gave for the same text
// (pre_tokenizer.pre_tokenize_str of Nemotron-Labs-Cascade-3-30B-A3B's tokenizer.json, its bytes
// shown as text): o200k's splits, but a contraction is a piece of its own and every digit too.
func TestSplitTekken(t *testing.T) {
	for _, c := range []struct {
		in   string
		want []string
	}{
		{"Hello world", []string{"Hello", " world"}},
		{"HELLOworld isn't", []string{"HELLOworld", " isn", "'t"}},
		{"I'M here, they'LL go", []string{"I", "'M", " here", ",", " they", "'LL", " go"}},
		{"abc1234567", []string{"abc", "1", "2", "3", "4", "5", "6", "7"}},
		{"日本語のテキスト。次", []string{"日本語のテキスト", "。次"}},
		{"a/b//c\n/x", []string{"a", "/b", "//", "c", "\n", "/x"}},
		{"CamelCaseWORDSHere", []string{"Camel", "Case", "WORDSHere"}},
		{"x  \n  y", []string{"x", "  \n", " ", " y"}},
		{"end   ", []string{"end", "   "}},
		{"ʰa ʰA aʰB", []string{"ʰa", " ʰ", "A", " aʰ", "B"}},
		{"ﬁ ①②③ Ａ", []string{"ﬁ", " ", "①", "②", "③", " Ａ"}},
	} {
		if got := splitStyle(c.in, nemotron); !slices.Equal(got, c.want) {
			t.Errorf("splitStyle(%q, nemotron) = %q, want %q", c.in, got, c.want)
		}
	}
}

// TestNemotronCascade checks Nemotron-Labs-Cascade-3-30B-A3B's tokenizer (Tekken's pattern)
// against the ids Hugging Face's tokenizers gave (testdata/Nemotron-Labs-Cascade-3-30B-A3B.json,
// from tools/ref/tokenizer_golden.py --tokenizers). It needs BONSAIAI_TEST_NEMOTRONH_TOKENIZER (the
// release's tokenizer.json); BONSAIAI_TEST_NEMOTRONH_TOKENS_REF names another golden file (one with
// --random cases).
func TestNemotronCascade(t *testing.T) {
	path := os.Getenv("BONSAIAI_TEST_NEMOTRONH_TOKENIZER")
	if path == "" {
		t.Skip("BONSAIAI_TEST_NEMOTRONH_TOKENIZER not set")
	}
	tk, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	golden := "testdata/Nemotron-Labs-Cascade-3-30B-A3B.json"
	if g := os.Getenv("BONSAIAI_TEST_NEMOTRONH_TOKENS_REF"); g != "" {
		golden = g
	}
	raw, err := os.ReadFile(golden)
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Cases []struct {
			Text string  `json:"text"`
			IDs  []int32 `json:"ids"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	for tok, want := range map[string]int32{"<s>": 1, "</s>": 2, "<|im_start|>": 10, "<|im_end|>": 11, "<think>": 12, "</think>": 13} {
		if id, ok := tk.ID(tok); !ok || id != want {
			t.Errorf("%s = %d %v, want %d", tok, id, ok, want)
		}
	}
	bad := 0
	for _, c := range g.Cases {
		got := tk.Encode(c.Text)
		if !slices.Equal(got, c.IDs) {
			if bad++; bad <= 20 {
				t.Errorf("Encode(%q)\n = %v\nwant %v", c.Text, got, c.IDs)
			}
		}
		if back := tk.Decode(got, false); back != c.Text {
			t.Errorf("round trip %q -> %q", c.Text, back)
		}
	}
	t.Logf("%d cases, %d wrong", len(g.Cases), bad)
	// the binary file keeps the style
	bin := filepath.Join(t.TempDir(), "tokenizer"+BinaryExt)
	if err := tk.WriteBinary(bin); err != nil {
		t.Fatal(err)
	}
	b, err := loadBinary(bin)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range g.Cases {
		if got := b.Encode(c.Text); !slices.Equal(got, c.IDs) {
			t.Errorf("binary: Encode(%q) = %v, want %v", c.Text, got, c.IDs)
		}
	}
}
