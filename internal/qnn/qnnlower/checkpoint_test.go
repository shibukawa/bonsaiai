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
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen3"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

func argmax(v []float32) int32 {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return int32(best)
}

// A real Qwen3 (BONSAIAI_TEST_QWEN3_DIR: config.json, tokenizer.json, model.safetensors) in fp16
// with a KV cache of BONSAIAI_TEST_QWEN3_CACHE (512) positions, one token per call on the HTP:
// the first BONSAIAI_TEST_QWEN3_CHECK (4) prompt positions against the CPU interpreter, then the
// prompt and greedy generation of BONSAIAI_TEST_QWEN3_TOKENS (64) tokens, timed.
func TestQwen3Checkpoint(t *testing.T) {
	dir := os.Getenv("BONSAIAI_TEST_QWEN3_DIR")
	if dir == "" {
		t.Skip("BONSAIAI_TEST_QWEN3_DIR not set")
	}
	envInt := func(name string, def int) int {
		if v, err := strconv.Atoi(os.Getenv(name)); err == nil {
			return v
		}
		return def
	}
	cache, check, gen := envInt("BONSAIAI_TEST_QWEN3_CACHE", 512), envInt("BONSAIAI_TEST_QWEN3_CHECK", 4), envInt("BONSAIAI_TEST_QWEN3_TOKENS", 64)
	layers := envInt("BONSAIAI_TEST_QWEN3_LAYERS", 0) // 0: all
	b := backend(t)
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := qwen3.ParseConfig(raw)
	if err != nil {
		t.Fatal(err)
	}
	w, err := llm.OpenWeights(filepath.Join(dir, "model.safetensors"), qwen3.Arch)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	path, err := llm.Convert(qwen3.Arch, cfg, w, filepath.Join(t.TempDir(), "m.mlpackage"), "none", 0,
		llm.Options{Seq: 1, Cache: cache, Format: "fp16", Layers: layers}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("convert to MIL %v", time.Since(start))
	start = time.Now()
	m, err := qnnlower.OpenPackage(b, path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	t.Logf("lower and finalize %v (finalize %v), ops %v", time.Since(start), m.Finalize, m.Program.Ops)
	s, err := decode.New(decodeProgram(m), cfg)
	if err != nil {
		t.Fatal(err)
	}
	prompt := tok.Encode("<|im_start|>user\nWhat is the capital of Japan? Answer in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
	row := func(id int32) []float32 {
		r, err := llm.TokenRow(w, cfg, id)
		if err != nil {
			t.Fatal(err)
		}
		return r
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
	var logits []float32
	start = time.Now()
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
			if i == check-1 {
				start = time.Now() // the CPU's steps are not the prompt's time
			}
		}
	}
	pre := time.Since(start)
	timed := len(prompt) - min(check, len(prompt))
	out := []int32{argmax(logits)}
	start = time.Now()
	for len(out) < gen {
		if logits, err = s.Step([][]float32{row(out[len(out)-1])}); err != nil {
			t.Fatal(err)
		}
		out = append(out, argmax(logits))
	}
	el := time.Since(start)
	t.Logf("prompt %d tokens (%d timed) %v: %.1f tokens/s", len(prompt), timed, pre, float64(timed)/pre.Seconds())
	t.Logf("generation %d tokens %v: %.1f tokens/s, %.1f ms a token", len(out)-1, el, float64(len(out)-1)/el.Seconds(), el.Seconds()*1000/float64(len(out)-1))
	t.Logf("text: %q", tok.Decode(out, true))
	start = time.Now()
	for i := 0; i < 20; i++ {
		if err := m.Run(); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("QnnGraph_execute alone: %.1f ms (inputs and outputs %.1f MB a call)", time.Since(start).Seconds()*1000/20, float64(m.IOBytes())/1e6)
}
