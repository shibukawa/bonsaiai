package ggmldec

import (
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/energymeter"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// The test model: BONSAIAI_TEST_Q35_GGUF (a qwen35 GGUF converted with the merges off) and
// BONSAIAI_TEST_Q35_TOKENIZER (its tokenizer.json), on BONSAIAI_TEST_Q35_DEVICE (HTP0 by default).
func openTest(t *testing.T, ctx int) (*Q35, *tokenizer.Tokenizer) {
	t.Helper()
	return openOn(t, os.Getenv("BONSAIAI_TEST_Q35_DEVICE"), ctx)
}

func openOn(t *testing.T, name string, ctx int) (*Q35, *tokenizer.Tokenizer) {
	t.Helper()
	path, tokPath := os.Getenv("BONSAIAI_TEST_Q35_GGUF"), os.Getenv("BONSAIAI_TEST_Q35_TOKENIZER")
	if path == "" || tokPath == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_Q35_GGUF, BONSAIAI_TEST_Q35_TOKENIZER or " + ggml.EnvDir + " not set")
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	if name == "" {
		name = "HTP0"
	}
	d, err := l.DeviceByName(name)
	if err != nil {
		t.Fatal(err)
	}
	be, err := l.Open(d)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { l.Close(be) })
	t0 := time.Now()
	m, err := OpenQ35(l, be, path, ctx)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(m.Close)
	t.Logf("loaded on %s in %v: %+v", name, time.Since(t0), m.Cfg)
	tok, err := tokenizer.Load(tokPath)
	if err != nil {
		t.Fatal(err)
	}
	return m, tok
}

func argmax(x []float32) int32 {
	best := 0
	for i, v := range x {
		if v > x[best] {
			best = i
		}
	}
	return int32(best)
}

func TestQ35Greedy(t *testing.T) {
	m, tok := openTest(t, 4096)
	prompt := tok.Encode("The capital of Japan is Tokyo. The capital of France is")
	t.Logf("prompt %d tokens: %v", len(prompt), prompt)
	logits, err := m.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	var gen []int32
	next := argmax(logits)
	t0 := time.Now()
	for range 24 {
		gen = append(gen, next)
		if logits, err = m.Forward([]int32{next}, false); err != nil {
			t.Fatal(err)
		}
		next = argmax(logits)
	}
	dt := time.Since(t0)
	t.Logf("greedy: %v", gen)
	t.Logf("text: %q", tok.Decode(gen, false))
	t.Logf("decode %.1f tokens/s", float64(len(gen))/dt.Seconds())
}

// TestQ35Speed reads a prompt of Q35_PROMPT random tokens (2048) in one call and generates
// Q35_GEN tokens (128), Q35_REPS times (1).
func TestQ35Speed(t *testing.T) {
	envInt := func(k string, d int) int {
		if v, err := strconv.Atoi(os.Getenv(k)); err == nil {
			return v
		}
		return d
	}
	p, gen, reps := envInt("Q35_PROMPT", 2048), envInt("Q35_GEN", 128), envInt("Q35_REPS", 1)
	m, _ := openTest(t, p+gen+8)
	r := rand.New(rand.NewPCG(1, 1))
	prompt := make([]int32, p)
	for i := range prompt {
		prompt[i] = int32(r.IntN(m.Cfg.Vocab))
	}
	em, err := energymeter.Open()
	if err != nil {
		t.Logf("no energy: %v", err)
	}
	measure := func(f func() error) (energymeter.Span, error) {
		if em == nil {
			t0 := time.Now()
			err := f()
			return energymeter.Span{Time: time.Since(t0)}, err
		}
		return em.Measure(f)
	}
	for rep := range reps {
		m.Reset()
		m.Stats = Stats{}
		var logits []float32
		ps, err := measure(func() (err error) {
			logits, err = m.Forward(prompt, false)
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
		if st := m.Stats; st.Calls > 0 {
			t.Logf("run %d: the prompt's host phases: embed %v, build %v, alloc %v, set %v, compute %v, fetch %v (%d graphs)",
				rep, st.Embed, st.Build, st.Alloc, st.Set, st.Compute, st.Fetch, st.Calls)
		}
		m.Stats = Stats{}
		ds, err := measure(func() (err error) {
			for range gen {
				if logits, err = m.Forward([]int32{argmax(logits)}, false); err != nil {
					return err
				}
			}
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("run %d: prompt %d in %v (%.0f tokens/s): %s", rep, p, ps.Time, float64(p)/ps.Time.Seconds(), ps.PerItem(p))
		t.Logf("run %d: %d generated at %.1f tokens/s: %s", rep, gen, float64(gen)/ds.Time.Seconds(), ds.PerItem(gen))
		if st := m.Stats; st.Calls > 0 {
			per := func(d time.Duration) string { return (d / time.Duration(st.Calls)).String() }
			t.Logf("run %d: a step: embed %s, build %s, alloc %s, set %s, compute %s, fetch %s", rep,
				per(st.Embed), per(st.Build), per(st.Alloc), per(st.Set), per(st.Compute), per(st.Fetch))
			t.Logf("splits %d, nodes %d", st.Splits, st.Nodes)
		}
	}
}

// TestQ35AgainstCPU compares every row's logits of a prompt on HTP0 with the same graph on
// ggml's CPU device: the mean KL(CPU || HTP0) and how often the top tokens agree.
func TestQ35AgainstCPU(t *testing.T) {
	text := "Go is a statically typed, compiled programming language designed at Google by Robert Griesemer, " +
		"Rob Pike, and Ken Thompson. It is syntactically similar to C, but also has memory safety, garbage " +
		"collection, structural typing, and CSP-style concurrency. func main() { fmt.Println(\"hello\") }\n" +
		"東京は日本の首都であり、世界でも有数の大都市である。"
	if v, err := strconv.Atoi(os.Getenv("Q35_KVPAD")); err == nil {
		kvPad = v
	}
	h, tok := openOn(t, "HTP0", 512)
	c, _ := openOn(t, "CPU", 512)
	prompt := tok.Encode(text)
	lh, err := h.Forward(prompt, true)
	if err != nil {
		t.Fatal(err)
	}
	lc, err := c.Forward(prompt, true)
	if err != nil {
		t.Fatal(err)
	}
	v := h.Cfg.Vocab
	var kl, worst float64
	agree := 0
	for i := range prompt {
		k := klDiv(lc[i*v:(i+1)*v], lh[i*v:(i+1)*v])
		kl += k
		worst = max(worst, k)
		if argmax(lc[i*v:(i+1)*v]) == argmax(lh[i*v:(i+1)*v]) {
			agree++
		}
	}
	kl /= float64(len(prompt))
	t.Logf("%d rows: mean KL(CPU || HTP0) %.4f (worst %.4f), top-1 agree %d/%d", len(prompt), kl, worst, agree, len(prompt))
	if kl > 0.05 {
		t.Errorf("mean KL %.4f", kl)
	}
}

func logSoftmax(x []float32) []float64 {
	m := float64(x[0])
	for _, v := range x {
		m = math.Max(m, float64(v))
	}
	var s float64
	for _, v := range x {
		s += math.Exp(float64(v) - m)
	}
	ls := math.Log(s) + m
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = float64(v) - ls
	}
	return out
}

func klDiv(p, q []float32) float64 {
	lp, lq := logSoftmax(p), logSoftmax(q)
	var k float64
	for i := range lp {
		k += math.Exp(lp[i]) * (lp[i] - lq[i])
	}
	return k
}

// TestQ35Check checks drafts: after a check of 4 rows kept in part, the sequence goes on as
// if the kept tokens had been stepped; the check's rows agree with stepping.
func TestQ35Check(t *testing.T) {
	m, tok := openTest(t, 1024)
	prompt := tok.Encode("The capital of Japan is Tokyo. The capital of France is")
	if _, err := m.Forward(prompt, false); err != nil {
		t.Fatal(err)
	}
	// the reference: the greedy tokens stepped one by one
	var ref [][]float32
	var toks []int32
	m.Reset()
	if lg, err := m.Forward(prompt, false); err != nil {
		t.Fatal(err)
	} else {
		next := argmax(lg)
		for range 5 {
			toks = append(toks, next)
			l, err := m.Forward([]int32{next}, false)
			if err != nil {
				t.Fatal(err)
			}
			ref = append(ref, l)
			next = argmax(l)
		}
	}
	m.Reset()
	if _, err := m.Forward(prompt, false); err != nil {
		t.Fatal(err)
	}
	// a check of the first token and three drafts, the second of them wrong
	drafts := []int32{toks[0], toks[1], 0, toks[3]}
	if err := m.Check(nil, drafts); err != nil {
		t.Fatal(err)
	}
	for i := range 2 {
		k := klDiv(ref[i], m.CheckRow(i))
		t.Logf("check row %d: KL against stepping %.5f, argmax %d / %d", i, k, argmax(m.CheckRow(i)), argmax(ref[i]))
		if argmax(m.CheckRow(i)) != argmax(ref[i]) || k > 0.05 {
			t.Errorf("check row %d differs from stepping (KL %.4f)", i, k)
		}
	}
	if err := m.Commit(2); err != nil {
		t.Fatal(err)
	}
	if m.Pos() != len(prompt)+2 {
		t.Fatalf("position %d after keeping 2", m.Pos())
	}
	l, err := m.Forward([]int32{toks[2]}, false)
	if err != nil {
		t.Fatal(err)
	}
	k := klDiv(ref[2], l)
	t.Logf("the step after the commit: KL against stepping %.6f", k)
	if argmax(l) != argmax(ref[2]) || k > 1e-3 {
		t.Errorf("the step after a commit of 2 differs (KL %.5f)", k)
	}
}

// TestQ35MTP decodes greedily and, at each step, compares the multi-token prediction layer's
// drafts with the tokens that follow: how many of each step's drafts would be accepted.
func TestQ35MTP(t *testing.T) {
	m, tok := openTest(t, 2048)
	if err := m.UseMTP(); err != nil {
		t.Fatal(err)
	}
	prompt := tok.Encode("<|im_start|>user\nWrite a Go function that returns the n-th Fibonacci number, iteratively.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
	lg, err := m.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	const steps = 96
	var gen []int32
	var drafts [][]int32
	next := argmax(lg)
	for range steps {
		d, err := m.Draft(nil, next)
		if err != nil {
			t.Fatal(err)
		}
		drafts = append(drafts, d)
		gen = append(gen, next)
		if lg, err = m.Forward([]int32{next}, false); err != nil {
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

// TestQ35DraftCost times a decode step, a check of CheckRowsN rows, a commit of 2 (replayed) and
// the MTP layer's drafts, each the mean of 32.
func TestQ35DraftCost(t *testing.T) {
	m, tok := openTest(t, 4096)
	if err := m.UseMTP(); err != nil {
		t.Fatal(err)
	}
	prompt := tok.Encode("func main() {\n\tfor i := 0; i < 10; i++ {\n\t\tfmt.Println(i)\n\t}\n}\n")
	lg, err := m.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	next := argmax(lg)
	const n = 32
	mean := func(f func()) time.Duration {
		t0 := time.Now()
		for range n {
			f()
		}
		return time.Since(t0) / n
	}
	step := mean(func() {
		if lg, err = m.Forward([]int32{next}, false); err != nil {
			t.Fatal(err)
		}
		next = argmax(lg)
	})
	var d []int32
	draft := mean(func() {
		if d, err = m.Draft(nil, next); err != nil {
			t.Fatal(err)
		}
	})
	check := mean(func() {
		if err := m.Check(nil, append([]int32{next}, d...)); err != nil {
			t.Fatal(err)
		}
		if err := m.Commit(len(d) + 1); err != nil {
			t.Fatal(err)
		}
	})
	partial := mean(func() {
		if err := m.Check(nil, append([]int32{next}, d...)); err != nil {
			t.Fatal(err)
		}
		if err := m.Commit(2); err != nil {
			t.Fatal(err)
		}
	})
	t.Logf("step %v, MTP drafts of %d %v, check of %d kept whole %v, kept 2 %v", step, len(d), draft, len(d)+1, check, partial)
}

// TestQ35RowsCost times a call of n rows with every row's logits (a check's), n = 1 to 8.
func TestQ35RowsCost(t *testing.T) {
	m, tok := openTest(t, 4096)
	prompt := tok.Encode("func main() {\n\tfor i := 0; i < 10; i++ {\n\t\tfmt.Println(i)\n\t}\n}\n")
	if _, err := m.Forward(prompt, false); err != nil {
		t.Fatal(err)
	}
	base := m.Pos()
	for _, all := range []bool{false, true} {
		for n := 1; n <= 8; n++ {
			toks := make([]int32, n)
			const reps = 16
			var total time.Duration
			for r := range reps + 1 {
				if err := m.SetState(base, mustState(t, m)); err != nil {
					t.Fatal(err)
				}
				t0 := time.Now()
				if _, err := m.Forward(toks, all); err != nil {
					t.Fatal(err)
				}
				if r > 0 {
					total += time.Since(t0)
				}
			}
			t.Logf("all=%v rows %d: %v", all, n, total/reps)
		}
	}
}

func mustState(t *testing.T, m *Q35) []byte {
	t.Helper()
	st, err := m.State()
	if err != nil {
		t.Fatal(err)
	}
	return st
}

// TestQ35Chunks reads a prompt of 2450 random tokens in pieces of 512 as the chat engine does
// between its marks, taking a mark's state after each piece or not, twice in one process.
func TestQ35Chunks(t *testing.T) {
	m, _ := openTest(t, 8192)
	r := rand.New(rand.NewPCG(3, 3))
	prompt := make([]int32, 2450)
	for i := range prompt {
		prompt[i] = int32(r.IntN(m.Cfg.Vocab))
	}
	for _, marks := range []bool{true, false, true} {
		m.Reset()
		var stateT time.Duration
		t0 := time.Now()
		for p := 0; p < len(prompt); p += 512 {
			if _, err := m.Forward(prompt[p:min(p+512, len(prompt))], false); err != nil {
				t.Fatal(err)
			}
			if marks {
				t1 := time.Now()
				mustState(t, m)
				stateT += time.Since(t1)
			}
		}
		t.Logf("marks %v: %v (states %v)", marks, time.Since(t0), stateT)
	}
}
