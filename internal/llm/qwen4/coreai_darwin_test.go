package qwen4

import (
	"context"
	"encoding/json"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
)

// Qwen4-35B-A3B's sizes but for 4 layers (3 Gated DeltaNet and an attention layer), 8 experts and
// a vocabulary of 4096, converted for Core AI as bonsaiai-chat does (lut8, a program of a token
// and one of 128 reading prompts with the last row alone) with a cache of 8192, whose attention
// has the indexer, and with one of 2048, which has not; on the Neural Engine with the host's
// experts in MXFP4 from a derived checkpoint and the n-gram rows from its table. Up to 2051
// positions the indexer chooses every token: the two give the same logits; past them the sparse
// one goes on, and the time of its steps is logged. About 2 GB of files and some minutes:
// BONSAIAI_QWEN4_ANE=1 runs it.
func TestFullSizeOnNeuralEngine(t *testing.T) {
	if os.Getenv("BONSAIAI_QWEN4_ANE") == "" {
		t.Skip("BONSAIAI_QWEN4_ANE=1 runs it")
	}
	ctx := context.Background()
	if infos, err := (coreai.Provider{}).Enumerate(ctx); err != nil || len(infos) == 0 {
		t.Skip("no Core AI")
	}
	var top map[string]any
	if err := json.Unmarshal(releaseConfig(t), &top); err != nil {
		t.Fatal(err)
	}
	tc := top["text_config"].(map[string]any)
	tc["num_hidden_layers"] = 4
	tc["layer_types"] = []string{"linear_attention", "linear_attention", "linear_attention", "full_attention"}
	tc["num_experts"], tc["num_experts_per_tok"] = 8, 2
	tc["vocab_size"], tc["eos_token_id"] = 4096, 4095
	tc["ngram_vocab_size_base"], tc["make_ngram_vocab_size_divisible_by"] = 50, 8
	raw, _ := json.Marshal(top)
	src, _ := writeRelease(t, raw)
	dir := filepath.Join(t.TempDir(), "derived")
	if err := DeriveMXFP4(qwen35.DirSource(src), "test", dir, io.Discard); err != nil {
		t.Fatal(err)
	}
	a, model, err := llm.LoadConfig(filepath.Join(dir, "config.json"), "")
	if err != nil {
		t.Fatal(err)
	}
	c := model.(*Config)
	w, err := llm.OpenWeights(filepath.Join(dir, "model.safetensors.index.json"), a)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	convert := func(cache int) []string {
		gen := llm.Options{Seq: 1, Cache: cache, Format: "lut8", Params: map[string]string{}}
		pre := gen
		pre.Seq, pre.LastRow = 128, true
		base := filepath.Join(t.TempDir(), "m")
		t0 := time.Now()
		paths, err := llm.ConvertAI(a, c, w, base+"-q1-q128", "none", []llm.AIProgram{
			{Out: base + "-q1", Name: "q1", Options: gen},
			{Out: base + "-q128-last", Name: "q128-last", Options: pre},
		}, io.Discard)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("cache %d: converted in %s", cache, time.Since(t0).Round(time.Second))
		return paths
	}
	sparse, dense := convert(8192), convert(2048)

	dev, err := bonsaiai.Open(ctx, bonsaiai.WithBackend("coreai"), bonsaiai.WithPlacement(bonsaiai.PlacementPrefer), bonsaiai.WithCacheDir(filepath.Join(t.TempDir(), "cache")))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { dev.Close() })
	open := func(paths []string) *decode.Session {
		t0 := time.Now()
		s, cl, err := runner.OpenSession(ctx, dev, paths, c)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { cl.Close() })
		t.Logf("loaded in %s", time.Since(t0).Round(time.Second))
		return s
	}
	rowsOf, err := c.OpenContextRows(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer rowsOf.Close()
	ids := make([]int32, 2400)
	for i := range ids {
		ids[i] = int32((i*2654435761)%4093) + 1
	}
	rows := func(from, to int) [][]float32 {
		var rs [][]float32
		for i := from; i < to; i++ {
			r, err := llm.TokenRow(w, c, ids[i])
			if err != nil {
				t.Fatal(err)
			}
			rs = append(rs, rowsOf.Row(append([]float32(nil), r...), ids[:i+1]))
		}
		return rs
	}
	finite := func(v []float32) bool {
		for _, x := range v {
			if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
				return false
			}
		}
		return len(v) > 0
	}
	run := func(s *decode.Session, from, to int) (last []float32, perStep time.Duration, steps int) {
		var total time.Duration
		for pos := from; pos < to; {
			n := min(128, to-pos)
			if to-pos < 128 && to-pos > 1 {
				n = 1 // the end a token at a time, as generating
			}
			t0 := time.Now()
			lg, err := s.Step(rows(pos, pos+n))
			if err != nil {
				t.Fatalf("step at %d: %v", pos, err)
			}
			total += time.Since(t0)
			steps++
			last = lg
			pos += n
		}
		return last, total / time.Duration(steps), steps
	}
	ss, ds := open(sparse), open(dense)
	const n = 2000
	ls, _, _ := run(ss, 0, n)
	ld, _, _ := run(ds, 0, n)
	if !finite(ls) || !finite(ld) {
		t.Fatal("logits not finite")
	}
	var se, sr float64
	for i := range ld {
		d := float64(ls[i] - ld[i])
		se += d * d
		sr += float64(ld[i]) * float64(ld[i])
	}
	e := math.Sqrt(se / sr)
	t.Logf("after %d tokens: the sparse program's logits against the dense one's, relative error %.3g", n, e)
	if e > 2e-2 {
		t.Errorf("relative error %g", e)
	}
	// past the dense context: 128 at a time, then tokens one by one
	_, per, steps := run(ss, n, 2304)
	t.Logf("2000 to 2304: %d steps (two of 128 tokens, then a token each), %s each", steps, per.Round(time.Millisecond))
	lg, per, steps := run(ss, 2304, 2400)
	t.Logf("2304 to 2400: %d steps, %s each (a token at a time past the dense context)", steps, per.Round(time.Millisecond))
	if !finite(lg) {
		t.Fatal("logits past the dense context not finite")
	}
}
