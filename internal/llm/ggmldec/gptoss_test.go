package ggmldec

import (
	"os"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// The test model: BONSAIAI_TEST_GPTOSS_GGUF (a gpt-oss GGUF: ggml-org's MXFP4, or the
// ggml-hexagon package's model.gguf) and BONSAIAI_TEST_GPTOSS_TOKENIZER (its tokenizer.json).
func openGptOss(l *ggml.Lib, be ggml.Backend, path string, ctx int) (testLM, error) {
	return OpenGptOss(l, be, path, ctx)
}

func gptOss(t *testing.T, device string, ctx int) (testLM, *tokenizer.Tokenizer) {
	t.Helper()
	return openKind(t, "GPTOSS", device, "", ctx, openGptOss)
}

// gptOssPrompt is the harmony prompt of a user's message, low reasoning, the final channel next.
func gptOssPrompt(msg string) string {
	return "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\n\nReasoning: low\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>" +
		"<|start|>user<|message|>" + msg + "<|end|><|start|>assistant"
}

func TestGptOssGenerate(t *testing.T) {
	m, tok := gptOss(t, "", 4096)
	// the analysis channel ends with <|end|> and the model starts the final one itself
	stop := func(x int32) bool { return tok.Decode([]int32{x}, false) == "<|return|>" }
	for _, q := range []string{"What is the capital of Japan? Answer in one sentence.", "日本で一番高い山は？"} {
		m.Reset()
		gen, tps := greedy(t, m, tok.Encode(gptOssPrompt(q)), 120, stop)
		t.Logf("%q -> %q (%.1f tokens/s)", q, strings.ReplaceAll(tok.Decode(gen, false), "\n", " "), tps)
	}
}

// TestGptOssAgainstCPU reads a prompt a token a step (the decode's matrix products) and whole
// (the prompt's) on HTP0, then on the CPU device (one at a time: the model twice does not fit
// beside the rest of a 32 GB machine): the mean KL and the top-1 agreement of each.
func TestGptOssAgainstCPU(t *testing.T) {
	if os.Getenv("BONSAIAI_TEST_GPTOSS_GGUF") == "" || os.Getenv("BONSAIAI_TEST_GPTOSS_TOKENIZER") == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_GPTOSS_GGUF, BONSAIAI_TEST_GPTOSS_TOKENIZER or " + ggml.EnvDir + " not set")
	}
	n := envInt("GPTOSS_STEPS", 160)
	type run struct{ steps, whole [][]float32 }
	do := func(dev string) run {
		var r run
		t.Run(dev, func(t *testing.T) {
			m, tok := gptOss(t, dev, 1024)
			prompt := tok.Encode(gptOssPrompt(lfm3Text))[:n]
			for _, x := range prompt {
				y, err := m.Forward([]int32{x}, false)
				if err != nil {
					t.Fatal(err)
				}
				r.steps = append(r.steps, y)
			}
			m.Reset()
			y, err := m.Forward(prompt, true)
			if err != nil {
				t.Fatal(err)
			}
			v := m.VocabSize()
			for i := range n {
				r.whole = append(r.whole, y[i*v:(i+1)*v])
			}
		})
		return r
	}
	h := do("HTP0")
	c := do("CPU")
	if len(h.steps) != n || len(c.steps) != n {
		t.Fatal("a run failed")
	}
	for _, w := range []struct {
		what string
		a, b [][]float32
	}{{"steps", h.steps, c.steps}, {"whole", h.whole, c.whole}} {
		var kl float64
		agree := 0
		for i := range n {
			kl += klDiv(w.b[i], w.a[i])
			if argmax(w.a[i]) == argmax(w.b[i]) {
				agree++
			}
		}
		kl /= float64(n)
		t.Logf("%s: mean KL(CPU || HTP0) %.4f, top-1 agree %d/%d", w.what, kl, agree, n)
		if kl > 0.1 {
			t.Errorf("%s: mean KL %.4f", w.what, kl)
		}
	}
}

func TestGptOssSpeed(t *testing.T) {
	m, _ := gptOss(t, "", 8192)
	speed(t, m, envInt("GPTOSS_PROMPT", 2048), 128, 2)
}
