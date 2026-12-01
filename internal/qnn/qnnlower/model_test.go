//go:build arm64

package qnnlower_test

import (
	"context"
	"github.com/shibukawa/bonsaiai/internal/qnn/qnnlower"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/llm"
	_ "github.com/shibukawa/bonsaiai/internal/llm/archs"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// Any whitelisted causal model (BONSAIAI_TEST_QNN_DIR: config.json, tokenizer.json, the
// safetensors) with a KV cache, in fp16, one token per call on the HTP: the logits of the first
// BONSAIAI_TEST_QNN_CHECK (4) positions of a text against the CPU interpreter, then greedy
// generation, timed. BONSAIAI_TEST_QNN_LAYERS builds the first layers only.
func TestModel(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_QNN_DIR")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_QNN_DIR not set")
	}
	envInt := func(name string, def int) int {
		if v, err := strconv.Atoi(os.Getenv(name)); err == nil {
			return v
		}
		return def
	}
	cache, check, gen, layers := envInt("BONSAIAI_TEST_QNN_CACHE", 256), envInt("BONSAIAI_TEST_QNN_CHECK", 4), envInt("BONSAIAI_TEST_QNN_TOKENS", 32), envInt("BONSAIAI_TEST_QNN_LAYERS", 0)
	b := backend(t)
	a, mdl, err := llm.LoadConfig(filepath.Join(dir, "config.json"), "")
	if err != nil {
		t.Fatal(err)
	}
	cfg, ok := mdl.(llm.Cached)
	if !ok {
		t.Fatalf("%s has no KV cache build", a.Name)
	}
	wpath := filepath.Join(dir, "model.safetensors")
	w, err := llm.OpenWeights(wpath, a)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	path, err := llm.Convert(a, mdl, w, filepath.Join(t.TempDir(), "m.mlpackage"), "none", 0,
		llm.Options{Seq: 1, Cache: cache, Format: "fp16", Layers: layers}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	m, err := qnnlower.OpenPackage(b, path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	t.Logf("%s: lower and finalize %v (finalize %v), ops %v", a.Name, time.Since(start), m.Finalize, m.Program.Ops)
	s, err := decode.New(decodeProgram(m), cfg)
	if err != nil {
		t.Fatal(err)
	}
	var cpu *decode.Session
	if check > 0 {
		sc, cl, err := runner.OpenSession(context.Background(), nil, []string{path}, cfg)
		if err != nil {
			t.Fatal(err)
		}
		defer cl.Close()
		cpu = sc
	}
	row := func(id int32) []float32 {
		r, err := llm.TokenRow(w, mdl, id)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	prompt := tok.Encode("The capital of Japan is")
	var logits []float32
	for i, id := range prompt {
		if logits, err = s.Step([][]float32{row(id)}); err != nil {
			t.Fatal(err)
		}
		if i < check {
			want, err := cpu.Step([][]float32{row(id)})
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("position %d: relative error %.3g, next token %d (CPU %d)", i, relErr(logits, want), argmax(logits), argmax(want))
		}
	}
	out := []int32{argmax(logits)}
	start = time.Now()
	for len(out) < gen {
		if logits, err = s.Step([][]float32{row(out[len(out)-1])}); err != nil {
			t.Fatal(err)
		}
		out = append(out, argmax(logits))
	}
	el := time.Since(start)
	t.Logf("generation %d tokens: %.1f tokens/s", len(out)-1, float64(len(out)-1)/el.Seconds())
	t.Logf("text: %q", tok.Decode(out, true))
}
