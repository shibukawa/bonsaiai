package ggmldec

import (
	"os"
	"strings"
	"testing"
	"time"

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

// TestGptOssLongContext loads the model with a cache of GPTOSS_CTX positions (the HTP session's
// room for it: docs/design/qualcomm-hexagon.md; GPTOSS_RINGS=0 without rings) and, with GPTOSS_PROMPT_FILE, reads that text as a
// user's message in calls of 4096 tokens and answers it greedily: the times of the prompt and of
// the answer at that depth.
func TestGptOssLongContext(t *testing.T) {
	ctx := envInt("GPTOSS_CTX", 131072)
	if os.Getenv("GPTOSS_RINGS") == "0" { // the sliding window layers' caches a row a position (A/B)
		swaRings = false
		defer func() { swaRings = true }()
	}
	m, tok := gptOss(t, "", ctx)
	file := os.Getenv("GPTOSS_PROMPT_FILE")
	if file == "" {
		return // loading alone
	}
	raw, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	prompt := tok.Encode(gptOssPrompt(string(raw)))
	if len(prompt)+64 > ctx {
		t.Fatalf("%d tokens of prompt in a cache of %d", len(prompt), ctx)
	}
	t0 := time.Now()
	var logits []float32
	for i := 0; i < len(prompt); i += 4096 {
		if logits, err = m.Forward(prompt[i:min(i+4096, len(prompt))], false); err != nil {
			t.Fatalf("at %d: %v", i, err)
		}
	}
	pt := time.Since(t0)
	t.Logf("prompt: %d tokens in %v (%.0f tokens/s)", len(prompt), pt.Round(time.Millisecond), float64(len(prompt))/pt.Seconds())
	stop := func(x int32) bool { return tok.Decode([]int32{x}, false) == "<|return|>" }
	var gen []int32
	next := argmax(logits)
	t1 := time.Now()
	for range envInt("GPTOSS_ANSWER", 200) {
		gen = append(gen, next)
		if stop(next) {
			break
		}
		if logits, err = m.Forward([]int32{next}, false); err != nil {
			t.Fatal(err)
		}
		next = argmax(logits)
	}
	t.Logf("answer: %d tokens, %.1f tokens/s: %q", len(gen), float64(len(gen))/time.Since(t1).Seconds(),
		strings.ReplaceAll(tok.Decode(gen, false), "\n", " "))
}

// TestGptOssRing runs the same sequence (the same tokens fed to both, the prompt's own after it) with the sliding window layers' caches in rings and with
// a row a position (swaRings off), one after the other: a prompt past a ring's rows, steps, a
// check of 4 rows of which Commit keeps 2, and a going back to a mark (State, ExportRows; then
// ImportRows, SetState) to read the same steps again. Each logits' KL against the other's, and
// the steps after the mark against the first reading of them.
func TestGptOssRing(t *testing.T) {
	if os.Getenv("BONSAIAI_TEST_GPTOSS_GGUF") == "" || os.Getenv("BONSAIAI_TEST_GPTOSS_TOKENIZER") == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_GPTOSS_GGUF, BONSAIAI_TEST_GPTOSS_TOKENIZER or " + ggml.EnvDir + " not set")
	}
	type out struct{ logits, again [][]float32 }
	do := func(name string, ring, views bool) out {
		var o out
		t.Run(name, func(t *testing.T) {
			swaRings, swaViews = ring, views
			defer func() { swaRings, swaViews = true, true }()
			lm, tok := gptOss(t, "", 8192)
			m := lm.(*GptOss)
			if got := m.ring > 0; got != ring {
				t.Fatalf("rings %v", got)
			}
			prompt := tok.Encode(gptOssPrompt(strings.Repeat(lfm3Text, 12)))
			for len(prompt) < 3*ringRows(m.Cfg.Window) {
				prompt = append(prompt, prompt...)
			}
			prompt = prompt[:min(len(prompt), envInt("GPTOSS_RING_PROMPT", 4000))]
			t.Logf("%d tokens of prompt", len(prompt))
			feed := prompt[100:]
			add := func(lg []float32, err error) {
				if err != nil {
					t.Fatal(err)
				}
				o.logits = append(o.logits, lg)
			}
			add(m.Forward(prompt, false))
			for i := range 8 {
				add(m.Forward(feed[i:i+1], false))
			}
			// a check: the next token and 3 drafts, 2 kept
			if err := m.Check(t.Context(), []int32{feed[8], feed[9], 1, 2}); err != nil {
				t.Fatal(err)
			}
			add(m.CheckRow(0), nil)
			add(m.CheckRow(1), nil)
			if err := m.Commit(2); err != nil {
				t.Fatal(err)
			}
			// a mark
			pos := m.Pos()
			st, err := m.State()
			if err != nil {
				t.Fatal(err)
			}
			rows, err := m.ExportRows(0, pos)
			if err != nil {
				t.Fatal(err)
			}
			steps := feed[10:22]
			for _, x := range steps {
				add(m.Forward([]int32{x}, false))
			}
			// back to the mark, past a ring's rows of other tokens first
			junk := make([]int32, 1500)
			for i := range junk {
				junk[i] = int32(1000 + i)
			}
			if _, err := m.Forward(junk, false); err != nil {
				t.Fatal(err)
			}
			if err := m.ImportRows(0, rows); err != nil {
				t.Fatal(err)
			}
			if err := m.SetState(pos, st); err != nil {
				t.Fatal(err)
			}
			for _, x := range steps {
				lg, err := m.Forward([]int32{x}, false)
				if err != nil {
					t.Fatal(err)
				}
				o.again = append(o.again, lg)
			}
		})
		return o
	}
	r := do("ring", true, true)
	f := do("rows", false, true)
	w := do("rows-whole", false, false) // the window over the whole cache: the kernels' own differences
	if len(r.logits) == 0 || len(r.logits) != len(f.logits) || len(w.logits) != len(f.logits) || len(r.again) != 12 || len(f.again) != 12 {
		t.Fatal("a run failed")
	}
	cmp := func(what string, a, b [][]float32, most float64) float64 {
		var kl, worst float64
		agree := 0
		for i := range a {
			k := klDiv(b[i], a[i])
			if testing.Verbose() {
				t.Logf("%s %d: KL %.5f, %d %d", what, i, k, argmax(a[i]), argmax(b[i]))
			}
			kl += k
			worst = max(worst, k)
			if argmax(a[i]) == argmax(b[i]) {
				agree++
			}
		}
		kl /= float64(len(a))
		t.Logf("%s: mean KL %.5f (most %.5f), top-1 agree %d/%d", what, kl, worst, agree, len(a))
		if kl > most {
			t.Errorf("%s: mean KL %.5f", what, kl)
		}
		return kl
	}
	// the decode steps' attention over another length of rows sums in another order (the CPU's
	// f16 sums of values, the HTP's), which flips a router's top 4 now and then: rings are held to
	// what reading the whole cache does to the rows' views
	floor := cmp("the whole cache against rows", w.logits, f.logits, 1)
	cmp("rings against rows", r.logits, f.logits, max(0.02, 3*floor))
	cmp("rings, again after the mark", r.again, r.logits[len(r.logits)-12:], 0.01)
	cmp("rows, again after the mark", f.again, f.logits[len(f.logits)-12:], 0.01)
}
