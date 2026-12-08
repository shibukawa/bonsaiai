//go:build windows && arm64

package qnnlower_test

import (
	"cmp"
	"context"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	_ "github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// TestChainKL runs a model's programs as bonsaiai-chat converted them (BONSAIAI_TEST_QNN_MANIFEST:
// the parts.json of its program of one token a call, in a model's qnn/ folder) on the HTP
// through internal/llm/chain and on the CPU interpreter, over the first BONSAIAI_TEST_QNN_N (64)
// tokens of a text (BONSAIAI_TEST_QNN_TEXTS: its first; testdata/texts/readme.md), the checkpoint
// in BONSAIAI_TEST_QNN_DIR (config.json, the safetensors, tokenizer.json or .jsonl, else
// BONSAIAI_TEST_QNN_TOKENIZER): KL(CPU ‖
// HTP) and the top-1 agreement. BONSAIAI_TEST_QNN_REF_MANIFEST runs another program on the CPU
// instead (the model's fp16 programs, to measure a weight format on the HTP against fp16). Where TestModel builds the whole model as one graph, which a model of more
// weights than the HTP maps at once cannot be (Gemma 4 E2B: MEM_ALLOC), this takes its parts.
func TestChainKL(t *testing.T) {
	manifest, dir := os.Getenv("BONSAIAI_TEST_QNN_MANIFEST"), os.Getenv("BONSAIAI_TEST_QNN_DIR")
	if manifest == "" || dir == "" {
		t.Skip("BONSAIAI_TEST_QNN_MANIFEST and BONSAIAI_TEST_QNN_DIR not set")
	}
	backend(t) // BONSAIAI_TEST_NPU
	ctx := context.Background()
	n, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_N"), "64"))
	a, mdl, err := llm.LoadConfig(filepath.Join(dir, "config.json"), "")
	if err != nil {
		t.Fatal(err)
	}
	cfg := mdl.(llm.Cached)
	w, err := llm.OpenWeights(filepath.Join(dir, "model.safetensors"), a)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	tp := filepath.Join(dir, "tokenizer.json")
	if _, err := os.Stat(tp); err != nil {
		tp += "l" // PLaMo's tokenizer.jsonl
	}
	tp = cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_TOKENIZER"), tp) // the cache's tokenizer.tok
	tok, err := tokenizer.Load(tp)
	if err != nil {
		t.Fatal(err)
	}
	text := cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_TEXTS"), filepath.Join("..", "..", "..", "testdata", "texts", "readme.md"))
	raw, err := os.ReadFile(text)
	if err != nil {
		t.Fatal(err)
	}
	ids := tok.Encode(string(raw))
	ids = ids[:min(n, len(ids))]
	dev, _, err := llm.OpenDevice(ctx, llm.BackendQNN, "")
	if err != nil {
		t.Skip(err)
	}
	defer dev.Close()
	htp, closeHTP, err := runner.OpenSession(ctx, dev, []string{manifest}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer closeHTP.Close()
	cpu, closeCPU, err := runner.OpenSession(ctx, nil, []string{cmp.Or(os.Getenv("BONSAIAI_TEST_QNN_REF_MANIFEST"), manifest)}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer closeCPU.Close()
	var st klStats
	for i, id := range ids {
		row, err := llm.TokenRow(w, mdl, id)
		if err != nil {
			t.Fatal(err)
		}
		got, err := htp.Step([][]float32{row})
		if err != nil {
			t.Fatal(err)
		}
		want, err := cpu.Step([][]float32{row})
		if err != nil {
			t.Fatal(err)
		}
		k := kl(want, got)
		st.kl = append(st.kl, k)
		if argmax(want) == argmax(got) {
			st.top++
		}
		if i < 4 || k > 0.1 {
			t.Logf("position %d: KL %.4f, next token %d (CPU %d)", i, k, argmax(got), argmax(want))
		}
	}
	t.Logf("%s, %d tokens of %s: %v", a.Name, len(ids), filepath.Base(text), st)
}
