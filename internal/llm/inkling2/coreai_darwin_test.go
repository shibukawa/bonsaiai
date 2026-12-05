package inkling2

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/backend/coreai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/check"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
)

// TestReferenceOnNeuralEngine converts the derived checkpoint BONSAIAI_TEST_INKLING2_DIR for Core
// AI (one token a step, a cache of 256; BONSAIAI_TEST_INKLING2_FORMAT, fp16 by default, into
// BONSAIAI_TEST_INKLING2_EXPORT or a temporary directory) and runs the reference's tokens
// (BONSAIAI_TEST_INKLING2_REF) through it a token at a time on the Neural Engine, the host running
// the experts: its logits against the reference's, and the time a step takes.
func TestReferenceOnNeuralEngine(t *testing.T) {
	dir, prefix := os.Getenv("BONSAIAI_TEST_INKLING2_DIR"), os.Getenv("BONSAIAI_TEST_INKLING2_REF")
	if dir == "" || prefix == "" {
		t.Skip("BONSAIAI_TEST_INKLING2_DIR and BONSAIAI_TEST_INKLING2_REF")
	}
	ctx := context.Background()
	if infos, err := (coreai.Provider{}).Enumerate(ctx); err != nil || len(infos) == 0 {
		t.Skip("no Core AI")
	}
	c, err := LoadConfig(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	w, err := llm.OpenWeights(filepath.Join(dir, "model.safetensors.index.json"), Arch)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	ref, err := check.LoadRef(prefix)
	if err != nil {
		t.Fatal(err)
	}
	format := os.Getenv("BONSAIAI_TEST_INKLING2_FORMAT")
	if format == "" {
		format = "fp16"
	}
	cache := 256
	if v, err := strconv.Atoi(os.Getenv("BONSAIAI_TEST_INKLING2_CACHE")); err == nil {
		cache = v
	}
	export := os.Getenv("BONSAIAI_TEST_INKLING2_EXPORT")
	if export == "" {
		export = t.TempDir()
	}
	base := filepath.Join(export, "inkling2-"+format)
	opts := llm.Options{Seq: 1, Cache: cache, Format: format, Params: map[string]string{}}
	if format != "fp16" {
		opts.Quant = "kmeans-minmax"
	}
	// BONSAIAI_TEST_INKLING2_FORMAT_FOR: other formats for some tensors (SUBSTRING=FORMAT,...)
	if v := os.Getenv("BONSAIAI_TEST_INKLING2_FORMAT_FOR"); v != "" {
		opts.FormatFor = strings.Split(v, ",")
	}
	// BONSAIAI_TEST_INKLING2_PROMPT=N: also the program of N tokens a call (the last row's
	// logits; 1: 128), which reads the reference's tokens as a prompt first (N at most a call)
	preSeq, _ := strconv.Atoi(os.Getenv("BONSAIAI_TEST_INKLING2_PROMPT"))
	if preSeq == 1 {
		preSeq = 128
	}
	prompt := preSeq > 1
	progs := []llm.AIProgram{{Out: base + "-q1", Name: "q1", Options: opts}}
	paths := []string{base + "-q1.parts.json"}
	if prompt {
		pre := opts
		pre.Seq, pre.LastRow = preSeq, true
		name := fmt.Sprintf("q%d-last", preSeq)
		progs = append(progs, llm.AIProgram{Out: base + "-" + name, Name: name, Options: pre})
		paths = append(paths, base+"-"+name+".parts.json")
	}
	if _, err := os.Stat(paths[len(paths)-1]); err != nil {
		start := time.Now()
		if paths, err = llm.ConvertAI(Arch, c, w, base, "any", progs, os.Stderr); err != nil {
			t.Fatal(err)
		}
		t.Logf("converted in %.0f s", time.Since(start).Seconds())
	}
	dev, err := bonsaiai.Open(ctx, bonsaiai.WithBackend("coreai"), bonsaiai.WithPlacement(bonsaiai.PlacementPrefer), bonsaiai.WithCacheDir(filepath.Join(export, "cache")))
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	start := time.Now()
	sess, closer, err := runner.OpenSession(ctx, dev, paths, c)
	if err != nil {
		t.Fatal(err)
	}
	defer closer.Close()
	t.Logf("loaded in %.1f s", time.Since(start).Seconds())
	vocab := c.UnpaddedVocab
	if prompt {
		// BONSAIAI_TEST_INKLING2_PROMPT_REPEAT=N: the reference's tokens N times, a longer prompt
		// for the time (its logits compared with the reference's for N 1 alone)
		repeat := 1
		if v, err := strconv.Atoi(os.Getenv("BONSAIAI_TEST_INKLING2_PROMPT_REPEAT")); err == nil && v > 1 {
			repeat = v
		}
		var ids []int32
		for range repeat {
			ids = append(ids, ref.IDs...)
		}
		var embs [][]float32
		for _, id := range ids {
			x, err := llm.Embed(w, c, []int32{id})
			if err != nil {
				t.Fatal(err)
			}
			embs = append(embs, x)
		}
		t0 := time.Now()
		var y []float32
		for i := 0; i < len(embs); i += preSeq {
			if y, err = sess.Step(embs[i:min(i+preSeq, len(embs))]); err != nil {
				t.Fatal(err)
			}
		}
		d := time.Since(t0)
		if repeat > 1 {
			t.Logf("the prompt of %d tokens (the reference's %d times) %d a call: %.2f s", len(ids), repeat, preSeq, d.Seconds())
		} else {
			ls, err := check.CompareLogits(y[len(y)-vocab:], ref.Logits[(len(ref.IDs)-1)*vocab:], vocab)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("the prompt of %d tokens %d a call: %.2f s; its last token's logits: %v", len(ref.IDs), preSeq, d.Seconds(), ls)
		}
		generate(t, w, c, sess, y[len(y)-vocab:])
		return
	}
	var got []float32
	var steps []time.Duration
	for _, id := range ref.IDs {
		x, err := llm.Embed(w, c, []int32{id})
		if err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		y, err := sess.Step([][]float32{x})
		if err != nil {
			t.Fatal(err)
		}
		steps = append(steps, time.Since(t0))
		got = append(got, y[len(y)-vocab:]...)
	}
	ls, err := check.CompareLogits(got, ref.Logits, vocab)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("format %s, %d tokens a step at a time: %v", format, len(ref.IDs), ls)
	var late time.Duration
	for _, d := range steps[len(steps)/2:] {
		late += d
	}
	n := len(steps) - len(steps)/2
	t.Logf("a step: first %.0f ms, the last %d %.0f ms each (%.1f tokens/s)", float64(steps[0].Milliseconds()), n, float64(late.Milliseconds())/float64(n), float64(n)/late.Seconds())
	if ls.KL > 0.05 {
		t.Errorf("mean KL %.4f against the reference", ls.KL)
	}
	generate(t, w, c, sess, got[len(got)-vocab:])
}

// generate runs BONSAIAI_TEST_INKLING2_GEN=N tokens more after the logits last, each the last
// one's argmax, and logs the time they take.
func generate(t *testing.T, w llm.Weights, c *Config, sess *decode.Session, last []float32) {
	gen, _ := strconv.Atoi(os.Getenv("BONSAIAI_TEST_INKLING2_GEN"))
	if gen <= 0 {
		return
	}
	var ids []int32
	t0 := time.Now()
	for range gen {
		best := 0
		for i, v := range last {
			if v > last[best] {
				best = i
			}
		}
		ids = append(ids, int32(best))
		x, err := llm.Embed(w, c, []int32{int32(best)})
		if err != nil {
			t.Fatal(err)
		}
		y, err := sess.Step([][]float32{x})
		if err != nil {
			t.Fatal(err)
		}
		last = y[len(y)-c.UnpaddedVocab:]
	}
	d := time.Since(t0)
	t.Logf("%d tokens generated in %.1f s (%.1f tokens/s): %v", gen, d.Seconds(), float64(gen)/d.Seconds(), ids)
}
