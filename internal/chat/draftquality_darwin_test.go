package chat

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"os"
	"strconv"
	"testing"
	"time"
)

// TestDraftCheckOnQwen4 compares the logits Qwen4-35B-A3B gives when it checks drafts (its
// program of 2 tokens a call, a row's logits at a time: decode.Program.RunTail) with those of
// its program of a token a call, as the 16 GB machine runs it: a text read by the prompt's
// program but for its last tokens, those one at a time (the reference), then again two at a time
// as a kept draft is (both rows read), every third call keeping its first token alone as a
// refused draft does (the state brought back to the kept row, llm.StateReplayer). After each
// token: how often the most likely token is the reference's, the KL divergence, the perplexity.
// The Neural Engine's own noise between two programs of the same weights is what the caches'
// formats were measured against (TestKVFormatsOnQwen4: KL 0.019 between two fp16 layouts).
//
// BONSAIAI_TEST_QWEN4_DRAFT=1 runs it; _TOKENS (1024) and _TAIL (256) the text's length and the
// tokens compared; BONSAIAI_TEST_QWEN4_KV_CACHE the cache to take the model from, as
// TestKVFormatsOnQwen4's (with both kinds of exports made: BONSAIAI_DEV=routed.draft=1 and 2, or
// the recipe's routed_draft).
func TestDraftCheckOnQwen4(t *testing.T) {
	if os.Getenv("BONSAIAI_TEST_QWEN4_DRAFT") == "" {
		t.Skip("BONSAIAI_TEST_QWEN4_DRAFT=1 runs it")
	}
	if dir := os.Getenv("BONSAIAI_TEST_QWEN4_KV_CACHE"); dir != "" {
		t.Setenv("BONSAIAI_CACHE", dir)
		clearCommits()
	}
	n, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QWEN4_DRAFT_TOKENS"), "1024"))
	tail, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QWEN4_DRAFT_TAIL"), "256"))
	ctx := context.Background()
	m, ok := Lookup("Qwen4-35B-A3B")
	if !ok {
		t.Fatal("no Qwen4-35B-A3B")
	}
	m = m.On(16)
	text := longText(t)
	load := func(draft string) *Engine {
		t.Setenv("BONSAIAI_DEV", "recipes,routed.draft="+draft)
		s, err := formSetup(m, m.Run)
		if err != nil {
			t.Fatal(err)
		}
		s.Experts, s.Log = m.Run.Experts, os.Stderr
		c, err := Prepare(ctx, s)
		if err != nil {
			t.Fatal(err)
		}
		c.PromptDir, c.Log = "", os.Stderr
		e, err := Load(ctx, c)
		if err != nil {
			t.Fatal(err)
		}
		return e
	}
	read := func(e *Engine, toks []int32) {
		q := e.sess.Q()
		for at := 0; at < len(toks); {
			k := min(q, len(toks)-at)
			if _, err := e.step(toks[at : at+k]); err != nil {
				t.Fatalf("at %d: %v", at, err)
			}
			at += k
		}
	}

	// the reference: a token a call
	e := load("1")
	if d := e.Draft(); d != 0 {
		t.Fatalf("the reference checks %d drafts a call", d)
	}
	toks := e.Tok.Encode(text)
	if len(toks) < n {
		t.Fatalf("the text is %d tokens, not %d", len(toks), n)
	}
	toks = toks[:n]
	read(e, toks[:n-tail])
	var ref [][]float32 // the log-softmax after each of the tail's tokens
	t0 := time.Now()
	for i := n - tail; i < n; i++ {
		logits, err := e.step(toks[i : i+1])
		if err != nil {
			t.Fatal(err)
		}
		ref = append(ref, logSoftmax(logits))
	}
	refTime := time.Since(t0)
	e.Close()

	// two a call
	e = load("2")
	defer e.Close()
	if d := e.Draft(); d != 1 {
		t.Fatalf("the program that generates checks %d drafts a call, want 1", d)
	}
	read(e, toks[:n-tail])
	type cmpd struct {
		same, count int
		kl, worst   float64
	}
	var first, second, after cmpd // a call's first row, its second, the first row after a refused draft
	var nllRef, nll float64
	add := func(c *cmpd, j int, logits []float32) {
		ls := logSoftmax(logits)
		r := ref[j]
		if argmaxOf(r) == argmaxOf(ls) {
			c.same++
		}
		var d float64
		for v := range r {
			if p := math.Exp(float64(r[v])); p > 0 {
				d += p * (float64(r[v]) - float64(ls[v]))
			}
		}
		c.kl += d
		c.worst = max(c.worst, d)
		c.count++
		if at := n - tail + j + 1; at < n {
			nll -= float64(ls[toks[at]])
			nllRef -= float64(r[toks[at]])
		}
	}
	t0 = time.Now()
	calls, refused := 0, false
	for i := n - tail; i+1 < n; calls++ {
		j := i - (n - tail)
		keep := 2
		if calls%3 == 2 {
			keep = 1 // a refused draft: the first token alone is kept
		}
		wasRefused := refused
		kept, err := e.speculate(toks[i:i+2], func(row func(int) []float32) int {
			c := &first
			if wasRefused {
				c = &after
			}
			add(c, j, row(0))
			if keep == 2 {
				add(&second, j+1, row(1))
			}
			return keep
		})
		if err != nil {
			t.Fatalf("at %d: %v", i, err)
		}
		if kept != keep {
			t.Fatalf("at %d: %d tokens kept, want %d", i, kept, keep)
		}
		refused = keep == 1
		i += kept
	}
	took := time.Since(t0)
	line := func(name string, c cmpd) string {
		if c.count == 0 {
			return name + ": none"
		}
		return fmt.Sprintf("%s: the same top token %d of %d, KL mean %.4f, worst %.4f", name, c.same, c.count, c.kl/float64(c.count), c.worst)
	}
	total := first.count + second.count + after.count
	msg := fmt.Sprintf("%d tokens two at a time in %d calls (%.0f ms a call; one at a time %.0f ms a token); perplexity %.3f, the reference's %.3f\n  %s\n  %s\n  %s",
		total, calls, took.Seconds()*1e3/float64(calls), refTime.Seconds()*1e3/float64(tail), math.Exp(nll/float64(total)), math.Exp(nllRef/float64(total)),
		line("a call's first row", first), line("its second row (a kept draft)", second), line("the first row after a refused draft", after))
	t.Log(msg)
	fmt.Fprintln(os.Stderr, msg)
	for _, c := range []cmpd{first, second, after} {
		if c.count > 0 && (c.kl/float64(c.count) > 0.1 || float64(c.same) < 0.9*float64(c.count)) {
			t.Errorf("the logits of the calls of two tokens are not those of one token a call")
		}
	}
}

// TestDraftFormOnQwen4 runs Qwen4-35B-A3B as a machine of BONSAIAI_TEST_QWEN4_DRAFT_FORM GB runs
// it (24: its exports with a tier of 2048, the experts in 3bit), from the exports models.yaml
// pins: a text of _TOKENS tokens (1900, so that the answer passes the tier's 2048) continued by
// _TAIL tokens (300), with the multi-token prediction layer's drafts. It reports the speed and
// the drafts kept, and fails when none was. BONSAIAI_TEST_QWEN4_KV_CACHE as TestKVFormatsOnQwen4's.
func TestDraftFormOnQwen4(t *testing.T) {
	gb, _ := strconv.Atoi(os.Getenv("BONSAIAI_TEST_QWEN4_DRAFT_FORM"))
	if gb == 0 {
		t.Skip("BONSAIAI_TEST_QWEN4_DRAFT_FORM=24 runs it")
	}
	if dir := os.Getenv("BONSAIAI_TEST_QWEN4_KV_CACHE"); dir != "" {
		t.Setenv("BONSAIAI_CACHE", dir)
		clearCommits()
	}
	n, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QWEN4_DRAFT_TOKENS"), "1900"))
	tail, _ := strconv.Atoi(cmp.Or(os.Getenv("BONSAIAI_TEST_QWEN4_DRAFT_TAIL"), "300"))
	ctx := context.Background()
	m, ok := Lookup("Qwen4-35B-A3B")
	if !ok {
		t.Fatal("no Qwen4-35B-A3B")
	}
	m = m.On(gb)
	s, err := formSetup(m, m.Run)
	if err != nil {
		t.Fatal(err)
	}
	s.Experts, s.Log = m.Run.Experts, os.Stderr
	c, err := Prepare(ctx, s)
	if err != nil {
		t.Fatal(err)
	}
	c.PromptDir, c.Log = "", os.Stderr
	e, err := Load(ctx, c)
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	if e.mtp == nil || e.Draft() != 1 {
		t.Fatalf("the engine checks %d drafts a call, the multi-token prediction layer loaded: %v", e.Draft(), e.mtp != nil)
	}
	toks := e.Tok.Encode(longText(t))
	if len(toks) < n {
		t.Fatalf("the text is %d tokens, not %d", len(toks), n)
	}
	var got []int32
	t0 := time.Now()
	st, err := e.Generate(ctx, Request{Prompt: toks[:n], MaxTokens: tail}, func(gen []int32) (bool, error) {
		got = gen
		return false, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	msg := fmt.Sprintf("as on %d GB: %d tokens after a prompt of %d in %.1f s; %d of %d drafts kept in %d calls; tiers %v\n%s",
		gb, st.Generated, n, time.Since(t0).Seconds(), st.Accepted, st.Drafted, st.Calls, c.Tiers != nil, e.Tok.Decode(got, false))
	t.Log(msg)
	fmt.Fprintln(os.Stderr, msg)
	if st.Accepted == 0 || st.Generated < tail/2 {
		t.Errorf("%d tokens generated, %d drafts kept", st.Generated, st.Accepted)
	}
}
