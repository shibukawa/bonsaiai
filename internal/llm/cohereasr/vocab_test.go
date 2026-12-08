package cohereasr

import (
	"os"
	"path/filepath"
	"testing"
)

// The vocabulary decodes as tokenizers' decoder of the checkpoints: ▁ to a space, byte tokens
// joined into UTF-8, the special tokens left out, and the one leading space stripped.
func TestVocabDecode(t *testing.T) {
	const js = `{"model": {"type": "BPE", "byte_fallback": true, "vocab": {"<unk>": 0, "▁": 1, "▁社会": 2, "化": 3, "<0xE3>": 4, "<0x81>": 5, "<0xAE>": 6, "▁Die": 7, "▁Stadt": 8, ".": 9}},
		"added_tokens": [{"id": 10, "content": "<|endoftext|>", "special": true}, {"id": 11, "content": "<|ja|>", "special": true}],
		"decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 1, "stop": 0}]}}`
	path := filepath.Join(t.TempDir(), "tokenizer.json")
	if err := os.WriteFile(path, []byte(js), 0o644); err != nil {
		t.Fatal(err)
	}
	v, err := LoadVocab(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		ids  []int32
		skip bool
		want string
	}{
		{[]int32{2, 3, 4, 5, 6, 10}, true, "社会化の"},
		{[]int32{7, 8, 9}, true, "Die Stadt."},
		{[]int32{11, 7, 10}, false, "<|ja|> Die<|endoftext|>"},
	} {
		if got := v.Decode(c.ids, c.skip); got != c.want {
			t.Errorf("%v: %q, want %q", c.ids, got, c.want)
		}
	}
	if id, ok := v.ID("<|ja|>"); !ok || id != 11 {
		t.Errorf("<|ja|>: %d %v", id, ok)
	}
	bad := []byte(`{"model": {"type": "BPE", "byte_fallback": true, "vocab": {}}, "decoder": {"type": "ByteLevel"}}`)
	if err := os.WriteFile(path, bad, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadVocab(path); err == nil {
		t.Error("a ByteLevel decoder accepted")
	}
}
