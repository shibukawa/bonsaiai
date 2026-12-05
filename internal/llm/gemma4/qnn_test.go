//go:build windows && arm64

package gemma4

import (
	"context"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"

	_ "github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/chain"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
)

// TestQNNPaged on the Hexagon NPU (BONSAIAI_TEST_NPU): the parts and the attention programs of
// the model split at its attention, converted for qnn as bonsaiai-chat converts them (one program
// of 4 tokens per call and one of 1 sharing the host's cache) and lowered to QNN's graphs, give
// the logits of the MIL program without a cache on the CPU: the per-layer inputs, the keys and
// values shared between layers and the sliding layers' rings through internal/llm/chain.
func TestQNNPaged(t *testing.T) {
	if os.Getenv("BONSAIAI_TEST_NPU") == "" {
		t.Skip("BONSAIAI_TEST_NPU not set")
	}
	ctx := context.Background()
	dev, _, err := llm.OpenDevice(ctx, llm.BackendQNN, "")
	if err != nil {
		t.Skip(err)
	}
	defer dev.Close()
	c := tinyConfig(t)
	w := newWeights(c)
	n := len(tokens)
	feed := map[string][]float32{"x": rows(t, w, c.Embedding(), tokens), "ple": rows(t, w, c.perLayerTable(), tokens)}
	full := build(t, c, w, Options{Options: llm.Options{Seq: n, Format: "fp16"}}).run(t, feed)["y"]
	dir := t.TempDir()
	if d := os.Getenv("BONSAIAI_TEST_QNN_KEEP"); d != "" { // the programs kept, for TestProgramParts
		dir = d
	}
	var paths []string
	for _, q := range []int{4, 1} {
		opts := llm.Options{Seq: q, Cache: 13, Paged: 4, Format: "fp16", Backend: llm.BackendQNN}
		path, err := llm.Convert(Arch, c, w, filepath.Join(dir, fmt.Sprintf("m-q%d.mlpackage", q)), "none", 0, opts, io.Discard)
		if err != nil {
			t.Fatal(err)
		}
		paths = append(paths, path)
	}
	ch, err := chain.Open(ctx, dev, paths[0])
	if err != nil {
		t.Fatal(err)
	}
	defer ch.Close()
	if ch.Paged() != 4 {
		t.Fatalf("chunks of %d, want 4", ch.Paged())
	}
	s, err := decode.New(ch.Program(ctx), c)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	g, err := ch.Share(ctx, dev, paths[1])
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	if err := s.Add(g.Program(ctx)); err != nil {
		t.Fatal(err)
	}
	argmax := func(v []float32) int {
		best := 0
		for i, x := range v {
			if x > v[best] {
				best = i
			}
		}
		return best
	}
	worst := 0.0
	for pos := 0; pos < n; {
		v := min(4, n-pos)
		if pos >= 4 {
			v = 1
		}
		var step [][]float32
		for i := 0; i < v; i++ {
			row, err := llm.TokenRow(w, c, tokens[pos+i])
			if err != nil {
				t.Fatal(err)
			}
			step = append(step, row)
		}
		logits, err := s.Step(step)
		if err != nil {
			t.Fatal(err)
		}
		pos += v
		want := full[(pos-1)*c.VocabSize : pos*c.VocabSize]
		e := relErr32(logits, want)
		t.Logf("position %d: relative error %.2g", pos, e)
		if a, b := argmax(logits), argmax(want); a != b {
			t.Errorf("position %d: next token %d, %d without a cache", pos, a, b)
		}
		worst = math.Max(worst, e)
	}
	// the HTP's fp16 is looser than the CPU interpreter's: 0.026 at most (2026-12-04, a
	// Snapdragon X2 Plus), NaN before qnnlower.ExpFloor took Gemma 4
	if !(worst <= 4e-2) {
		t.Errorf("relative error %g against the program without a cache", worst)
	}
	t.Logf("worst relative error %.2g", worst)
}
