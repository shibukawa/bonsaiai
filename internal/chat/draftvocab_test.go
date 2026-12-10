package chat

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// A token is kept for its kana, as one or two kanji, or as ASCII symbols and spaces; longer kanji
// words, Hangul and Latin text are left to the low IDs.
func TestDraftToken(t *testing.T) {
	for s, want := range map[string]bool{"の": true, "カタ": true, "漢": true, "東京": true, "東京都": false, "다": false, "the": false, "": false, "すごい!": true, "```": true, "**:": true, " \n": true, "a1": false} {
		if got := draftToken(s); got != want {
			t.Errorf("draftToken(%q) = %v, want %v", s, got, want)
		}
	}
}

// The drafter turns the largest logit's index into its token through the rows of its vocabulary,
// or keeps it as the token without them; the rows written into an export are read back.
func TestDraftVocabRoundTrip(t *testing.T) {
	dir := t.TempDir()
	ids := []int32{0, 1, 2, 40000, 40002, 40100}
	if err := writeDraftVocab(dir, ids); err != nil {
		t.Fatal(err)
	}
	got, err := readDraftVocab(filepath.Join(dir, "model.parts.json"))
	if err != nil || !slices.Equal(got, ids) {
		t.Fatalf("read %v (%v), want %v", got, err, ids)
	}
	if none, err := readDraftVocab(filepath.Join(t.TempDir(), "model.aimodel")); none != nil || err != nil {
		t.Errorf("an export without rows: %v (%v)", none, err)
	}
	m := &mtpDrafter{ids: ids}
	if tok := m.token([]float32{0, 1, 0, 0, 5, 2}); tok != 40002 {
		t.Errorf("token %d, want 40002", tok)
	}
	m.ids = nil
	if tok := m.token([]float32{0, 1, 0, 0, 5, 2}); tok != 4 {
		t.Errorf("token %d without rows, want 4", tok)
	}
}

// Qwen3.5's vocabulary (when its tokenizer is downloaded): the rows are increasing, a multiple of
// 16, the low IDs and Japanese tokens among them, and cover most of a Japanese sentence.
func TestDraftVocabQwen35(t *testing.T) {
	path := filepath.Join(ModelsDir(), "Qwen3.5-4B", "tokenizer.json")
	if _, err := os.Stat(path); err != nil {
		t.Skip("Qwen3.5-4B's tokenizer is not downloaded")
	}
	tok, err := tokenizer.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	ids := draftVocab(tok)
	if len(ids) == 0 || len(ids)%16 != 0 || !slices.IsSorted(ids) || ids[draftVocabLow-1] != draftVocabLow-1 {
		t.Fatalf("%d rows", len(ids))
	}
	text := tok.Encode("日本の首都は東京です。ひらがなとカタカナと漢字で書いた文を下書きする。")
	in := 0
	for _, id := range text {
		if _, ok := slices.BinarySearch(ids, id); ok {
			in++
		}
	}
	if in*10 < len(text)*8 {
		t.Errorf("%d of %d tokens of a Japanese sentence in the %d rows", in, len(text), len(ids))
	}
	t.Logf("%d rows of %d; %d of %d tokens of the sentence", len(ids), tok.VocabSize(), in, len(text))
}

// The index of a part of the output layer's rows written into an export (writeDraftScan) is read
// back from the export alone, reads every cluster, and gives the tokens of its rows: the drafter
// maps a row to its token (Qwen4's multi-token prediction layer, whose program ends at its hidden
// state).
func TestWriteDraftScan(t *testing.T) {
	cfg, err := qwen35.ParseConfig([]byte(tinyQwen35))
	if err != nil {
		t.Fatal(err)
	}
	w := llm.NewSynthetic(cfg)
	vocab, _ := cfg.Output()
	var rows []int32
	for id := 1; id < vocab; id += 3 {
		rows = append(rows, int32(id))
	}
	dir := t.TempDir()
	if err := writeDraftScan(dir, cfg, w, rows); err != nil {
		t.Fatal(err)
	}
	ids, err := readDraftVocab(filepath.Join(dir, "model.parts.json"))
	if err != nil || !slices.Equal(ids, rows) {
		t.Fatalf("the rows listed: %v, %v", ids, err)
	}
	ds, err := LoadDraftScan(filepath.Join(dir, draftScanFile), len(rows), cfg.Hidden(), 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if ds.TopClusters != ds.C {
		t.Errorf("the scan reads %d of %d clusters, want every one", ds.TopClusters, ds.C)
	}
	if _, err := LoadDraftScan(filepath.Join(dir, draftScanFile), vocab, cfg.Hidden(), 0, 0); err == nil {
		t.Error("the index of a part of the rows was taken for the whole vocabulary's")
	}
	m := &mtpDrafter{ids: ids, scan: ds}
	for _, id := range []int32{rows[0], rows[len(rows)/2], rows[len(rows)-1]} {
		// a hidden state along a row's own weights scores that row highest
		h, err := w.Rows(cfg.Head(), int(id), int(id)+1)
		if err != nil {
			t.Fatal(err)
		}
		if got := m.token(h); got != id {
			t.Errorf("the token of row %d's own direction is %d", id, got)
		}
	}
}
