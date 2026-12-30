package ggmldec

import (
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/energymeter"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// The test model: BONSAIAI_TEST_QWEN4_GGUF (a qwen4exp GGUF whose experts the HTP runs: the
// ggml-hexagon package's model.gguf) and BONSAIAI_TEST_QWEN4_TOKENIZER (its tokenizer.json).
func openQwen4Test(l *ggml.Lib, be ggml.Backend, path string, ctx int) (testLM, error) {
	return OpenQwen4(l, be, path, ctx)
}

func qwen4(t *testing.T, device string, ctx int) (testLM, *tokenizer.Tokenizer) {
	t.Helper()
	if v := envInt("QWEN4_HTP_MB", 0); v > 0 {
		Qwen4HTPBytes = int64(v) << 20
	}
	Qwen4CPUThreads = envInt("QWEN4_THREADS", 0)
	return openKind(t, "QWEN4", device, "", ctx, openQwen4Test)
}

// qwen4Prompt is the chat template's prompt of a user's message, reasoning off.
func qwen4Prompt(msg string) string {
	return "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n" + msg +
		"<|im_end|>\n<|im_start|>assistant\n<think></think>"
}

func TestQwen4Generate(t *testing.T) {
	m, tok := qwen4(t, "", 4096)
	if q, ok := m.(*Qwen4); ok {
		t.Logf("%s; %d layers on the CPU (%s)", q.Placement, q.CPULayers, q.CPUBufferType)
	}
	stop := func(x int32) bool { return tok.Decode([]int32{x}, false) == "<|im_end|>" }
	for _, q := range []string{"What is the capital of Japan? Answer in one sentence.", "日本で一番高い山は？"} {
		m.Reset()
		gen, tps := greedy(t, m, tok.Encode(qwen4Prompt(q)), 80, stop)
		t.Logf("%q -> %q (%.1f tokens/s)", q, strings.ReplaceAll(tok.Decode(gen, false), "\n", " "), tps)
		if q, ok := m.(*Qwen4); ok {
			st := q.Stats
			t.Logf("calls %d, splits %d, nodes %d; embed %v build %v alloc %v set %v compute %v fetch %v", st.Calls, st.Splits, st.Nodes,
				st.Embed, st.Build, st.Alloc, st.Set, st.Compute, st.Fetch)
			q.Stats = Stats{}
		}
	}
}

func TestQwen4Speed(t *testing.T) {
	m, _ := qwen4(t, "", 8192)
	if q, ok := m.(*Qwen4); ok {
		t.Logf("%s; %d layers on the CPU (%s)", q.Placement, q.CPULayers, q.CPUBufferType)
	}
	speed(t, m, envInt("QWEN4_PROMPT", 2048), 128, 2)
}

// TestQwen4Shapes times calls of new shapes (a prompt's length, the cache's next 256 positions)
// against the same shape again.
func TestQwen4Shapes(t *testing.T) {
	m, _ := qwen4(t, "", 8192)
	q := m.(*Qwen4)
	for _, n := range []int{42, 37, 42, 1, 1} {
		q.Stats = Stats{}
		t0 := time.Now()
		if _, err := q.Forward(make([]int32, n), false); err != nil {
			t.Fatal(err)
		}
		st := q.Stats
		t.Logf("%d rows at %d: %v (build %v alloc %v compute %v)", n, q.Pos()-n, time.Since(t0).Round(time.Millisecond), st.Build, st.Alloc, st.Compute)
	}
}

// TestQwen4Check checks the next token and three drafts (the third wrong) in one call, keeps
// two, and steps once: the rows and the step after against stepping one by one.
func TestQwen4Check(t *testing.T) {
	m, tok := qwen4(t, "", 1024)
	q := m.(*Qwen4)
	prompt := tok.Encode(qwen4Prompt("What is the capital of France? Answer in one sentence."))
	var ref [][]float32
	var toks []int32
	lg, err := q.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	next := argmax(lg)
	for range 4 {
		toks = append(toks, next)
		l, err := q.Forward([]int32{next}, false)
		if err != nil {
			t.Fatal(err)
		}
		ref = append(ref, l)
		next = argmax(l)
	}
	q.Reset()
	if _, err := q.Forward(prompt, false); err != nil {
		t.Fatal(err)
	}
	if err := q.Check(nil, []int32{toks[0], toks[1], 0, toks[3]}); err != nil {
		t.Fatal(err)
	}
	for i := range 2 {
		k := klDiv(ref[i], q.CheckRow(i))
		t.Logf("check row %d: KL against stepping %.5f, argmax %d / %d", i, k, argmax(q.CheckRow(i)), argmax(ref[i]))
		if argmax(q.CheckRow(i)) != argmax(ref[i]) || k > 0.05 {
			t.Errorf("check row %d differs from stepping (KL %.4f)", i, k)
		}
	}
	if err := q.Commit(2); err != nil {
		t.Fatal(err)
	}
	l, err := q.Forward([]int32{toks[2]}, false)
	if err != nil {
		t.Fatal(err)
	}
	k := klDiv(ref[2], l)
	t.Logf("the step after the commit: KL against stepping %.6f, argmax %d / %d", k, argmax(l), argmax(ref[2]))
	if argmax(l) != argmax(ref[2]) || k > 0.01 {
		t.Errorf("the step after a commit of 2 differs (KL %.5f)", k)
	}
}

// TestQwen4MTP decodes greedily and compares each step's drafts of the multi-token prediction
// layer with the tokens that follow.
func TestQwen4MTP(t *testing.T) {
	m, tok := qwen4(t, "", 2048)
	q := m.(*Qwen4)
	if err := q.UseMTP(); err != nil {
		t.Fatal(err)
	}
	q.SetMTPDrafts(envInt("QWEN4_DRAFTS", 2))
	lg, err := q.Forward(tok.Encode(qwen4Prompt("Write a Go function that returns the n-th Fibonacci number, iteratively.")), false)
	if err != nil {
		t.Fatal(err)
	}
	const steps = 64
	var gen []int32
	var drafts [][]int32
	next := argmax(lg)
	for range steps {
		d, err := q.Draft(nil, next)
		if err != nil {
			t.Fatal(err)
		}
		drafts = append(drafts, d)
		gen = append(gen, next)
		if lg, err = q.Forward([]int32{next}, false); err != nil {
			t.Fatal(err)
		}
		next = argmax(lg)
	}
	gen = append(gen, next)
	accepted, proposed, first := 0, 0, 0
	for i, d := range drafts {
		for j, x := range d {
			proposed++
			if i+1+j >= len(gen) || gen[i+1+j] != x {
				break
			}
			accepted++
			if j == 0 {
				first++
			}
		}
	}
	t.Logf("text: %q", tok.Decode(gen, false))
	t.Logf("%d steps: first drafts right %d (%.0f%%), %d of %d drafts accepted in a row (%.2f a step)",
		steps, first, 100*float64(first)/steps, accepted, proposed, float64(accepted)/steps)
	if first < steps/3 {
		t.Errorf("first drafts right %d of %d", first, steps)
	}
}

// TestQwen4DraftCost times a step, checks of 2 and 4 rows, a commit of 2 of 4 (replayed) and a
// draft of the MTP layer, each the mean of 16.
func TestQwen4DraftCost(t *testing.T) {
	m, _ := qwen4(t, "", 2048)
	q := m.(*Qwen4)
	if err := q.UseMTP(); err != nil {
		t.Fatal(err)
	}
	if _, err := q.Forward(make([]int32, 64), false); err != nil {
		t.Fatal(err)
	}
	const n = 16
	timeIt := func(what string, f func() error) {
		f() // the graph made
		t0 := time.Now()
		for range n {
			if err := f(); err != nil {
				t.Fatal(err)
			}
		}
		t.Logf("%s: %v", what, (time.Since(t0) / n).Round(100*time.Microsecond))
	}
	timeIt("step", func() error { _, err := q.Forward([]int32{1}, false); return err })
	timeIt("check of 2, all kept", func() error {
		if err := q.Check(nil, []int32{1, 2}); err != nil {
			return err
		}
		return q.Commit(2)
	})
	timeIt("check of 4, all kept", func() error {
		if err := q.Check(nil, []int32{1, 2, 3, 4}); err != nil {
			return err
		}
		return q.Commit(4)
	})
	timeIt("check of 4, 2 kept", func() error {
		if err := q.Check(nil, []int32{1, 2, 3, 4}); err != nil {
			return err
		}
		return q.Commit(2)
	})
	timeIt("a draft", func() error { _, err := q.Draft(nil, 1); return err })
}

// qwen4Long is a prompt of about n tokens: a fact, then filler, then the question about it.
func qwen4Long(tok *tokenizer.Tokenizer, n int) []int32 {
	fact := "Remember this: the password of the blue door is PELICAN-7342. "
	filler := "The quick brown fox jumps over the lazy dog while the river flows past the old mill. "
	body := fact
	for len(tok.Encode(body)) < n-60 {
		body += filler
	}
	return tok.Encode(qwen4Prompt(body + "\nWhat is the password of the blue door? Answer with the password alone."))
}

// TestQwen4SparseDense reads a prompt within the dense context with the indexer forced on and
// off: it keeps every key, so the logits are the same.
func TestQwen4SparseDense(t *testing.T) {
	m, tok := qwen4(t, "", 4096)
	q := m.(*Qwen4)
	prompt := qwen4Long(tok, 1900)
	dense, err := q.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	q.Reset()
	qwen4ForceSparse = true
	defer func() { qwen4ForceSparse = false }()
	q.last = nil
	sparse, err := q.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	k := klDiv(dense, sparse)
	t.Logf("%d tokens: KL(dense || indexer) %.6f, argmax %d / %d", len(prompt), k, argmax(dense), argmax(sparse))
	if argmax(dense) != argmax(sparse) || k > 1e-3 {
		t.Errorf("the indexer within the dense context differs (KL %.5f)", k)
	}
}

// TestQwen4Long reads a prompt past the dense context (QWEN4_LONG tokens) and asks for a fact
// from its start: the answer, and the speed.
func TestQwen4Long(t *testing.T) {
	m, tok := qwen4(t, "", envInt("QWEN4_CTX", 32768))
	q := m.(*Qwen4)
	t.Logf("%s; %d layers on the CPU", q.Placement, q.CPULayers)
	prompt := qwen4Long(tok, envInt("QWEN4_LONG", 8000))
	stop := func(x int32) bool { return tok.Decode([]int32{x}, false) == "<|im_end|>" }
	t0 := time.Now()
	lg, err := q.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	took := time.Since(t0)
	var gen []int32
	next := argmax(lg)
	t1 := time.Now()
	for len(gen) < 24 && !stop(next) {
		gen = append(gen, next)
		if lg, err = q.Forward([]int32{next}, false); err != nil {
			t.Fatal(err)
		}
		next = argmax(lg)
	}
	ans := tok.Decode(gen, false)
	t.Logf("%d tokens in %v (%.0f tokens/s); %q at %.1f tokens/s", len(prompt), took.Round(time.Millisecond),
		float64(len(prompt))/took.Seconds(), ans, float64(len(gen))/time.Since(t1).Seconds())
	if !strings.Contains(ans, "PELICAN-7342") {
		t.Errorf("the answer %q has not the password", ans)
	}
}

// TestQwen4Power: the energy of QWEN4_GEN (200) greedy tokens after a short prompt, by rail
// (internal/energymeter), for A/B runs of the process's settings (GGML_HEXAGON_OPPOLL).
func TestQwen4Power(t *testing.T) {
	m, tok := qwen4(t, "", 4096)
	em, err := energymeter.Open()
	if err != nil {
		t.Skip(err)
	}
	defer em.Close()
	n := envInt("QWEN4_GEN", 200)
	logits, err := m.Forward(tok.Encode(qwen4Prompt("Goで、ファイルを1行ずつ読んで単語の数を数えるプログラムを書いてください。")), false)
	if err != nil {
		t.Fatal(err)
	}
	sp, err := em.Measure(func() error {
		for range n {
			if logits, err = m.Forward([]int32{argmax(logits)}, false); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d tokens at %.1f tokens/s: %s", n, float64(n)/sp.Time.Seconds(), sp.PerItem(n))
}
