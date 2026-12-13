package ggmldec

import (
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
	path, tokPath := os.Getenv("BONSAIAI_TEST_Q35_GGUF"), os.Getenv("BONSAIAI_TEST_Q35_TOKENIZER")
	if path == "" || tokPath == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_Q35_GGUF, BONSAIAI_TEST_Q35_TOKENIZER or " + ggml.EnvDir + " not set")
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	name := os.Getenv("BONSAIAI_TEST_Q35_DEVICE")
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
		var logits []float32
		ps, err := measure(func() (err error) {
			logits, err = m.Forward(prompt, false)
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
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
	}
}
