package calib

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	_ "github.com/shibukawa/bonsaiai/internal/llm/archs"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

func TestRound(t *testing.T) {
	for _, c := range []struct{ in, want float32 }{{1, 1}, {1.1, 1.25}, {3, 3}, {3.1, 3.5}, {100, 112}, {0.3, 0.3125}} {
		if got := Round(c.in); got != c.want {
			t.Errorf("Round(%v) = %v, want %v", c.in, got, c.want)
		}
	}
}

// TestMeasure calibrates a checkpoint (BONSAIAI_TEST_CALIB_DIR; BONSAIAI_TEST_CALIB_FORMAT, int8)
// and shows its ranges.
func TestMeasure(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_CALIB_DIR")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_CALIB_DIR not set")
	}
	a, mdl, err := llm.LoadConfig(filepath.Join(dir, "config.json"), "")
	if err != nil {
		t.Fatal(err)
	}
	w, err := llm.OpenWeights(filepath.Join(dir, "model.safetensors"), a)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	seqs, err := Seqs(tok, 256)
	if err != nil {
		t.Fatal(err)
	}
	format := os.Getenv("BONSAIAI_TEST_CALIB_FORMAT")
	if format == "" {
		format = "int8"
	}
	r, err := Measure(context.Background(), mdl, w, llm.Options{Format: format, Params: map[string]string{}}, seqs, 2, os.Stderr)
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range r.Names() {
		l := r.Linears[n]
		t.Logf("%-60s in %9.3f (rms %7.3f, %6.0fx) out %9.3f", n, l.In, l.InRMS, l.In/l.InRMS, l.Out)
	}
}
