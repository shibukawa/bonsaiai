package ggmldec

import (
	"fmt"
	"math/rand/v2"
	"os"
	"strconv"
	"testing"
	"time"
	"unsafe"

	"github.com/shibukawa/bonsaiai/internal/energymeter"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// testLM is what the tests of a decoder's model read.
type testLM interface {
	Forward(toks []int32, all bool) ([]float32, error)
	Reset()
	VocabSize() int
	Close()
}

// opener opens the test model of a kind (its GGUF at path) on a device.
type opener func(l *ggml.Lib, be ggml.Backend, path string, ctx int) (testLM, error)

// openKind opens the model of BONSAIAI_TEST_<KIND>_GGUF (or path when given) with
// BONSAIAI_TEST_<KIND>_TOKENIZER on device (BONSAIAI_TEST_<KIND>_DEVICE, else HTP0).
func openKind(t *testing.T, kind, device, path string, ctx int, open opener) (testLM, *tokenizer.Tokenizer) {
	t.Helper()
	if path == "" {
		path = os.Getenv("BONSAIAI_TEST_" + kind + "_GGUF")
	}
	tokPath := os.Getenv("BONSAIAI_TEST_" + kind + "_TOKENIZER")
	if path == "" || tokPath == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_" + kind + "_GGUF, BONSAIAI_TEST_" + kind + "_TOKENIZER or " + ggml.EnvDir + " not set")
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	if device == "" {
		device = cmpOr(os.Getenv("BONSAIAI_TEST_"+kind+"_DEVICE"), "HTP0")
	}
	d, err := l.DeviceByName(device)
	if err != nil {
		t.Fatal(err)
	}
	be, err := l.Open(d)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { l.Close(be) })
	t0 := time.Now()
	m, err := open(l, be, path, ctx)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(m.Close)
	t.Logf("loaded %s on %s in %v", path, device, time.Since(t0))
	tok, err := tokenizer.Load(tokPath)
	if err != nil {
		t.Fatal(err)
	}
	return m, tok
}

// greedy reads prompt and generates n tokens greedily; it returns them and the tokens a second.
func greedy(t *testing.T, m testLM, prompt []int32, n int, stop func(int32) bool) ([]int32, float64) {
	t.Helper()
	logits, err := m.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	var gen []int32
	next := argmax(logits)
	t0 := time.Now()
	for range n {
		gen = append(gen, next)
		if stop != nil && stop(next) {
			break
		}
		if logits, err = m.Forward([]int32{next}, false); err != nil {
			t.Fatal(err)
		}
		next = argmax(logits)
	}
	return gen, float64(len(gen)) / time.Since(t0).Seconds()
}

// stepsAgainstCPU steps prompt a token a call on HTP0 and on the CPU device: the mean KL of the
// rows.
func stepsAgainstCPU(t *testing.T, h, c testLM, prompt []int32) {
	t.Helper()
	var kl float64
	agree := 0
	for _, x := range prompt {
		a, err := h.Forward([]int32{x}, false)
		if err != nil {
			t.Fatal(err)
		}
		b, err := c.Forward([]int32{x}, false)
		if err != nil {
			t.Fatal(err)
		}
		kl += klDiv(b, a)
		if argmax(a) == argmax(b) {
			agree++
		}
	}
	kl /= float64(len(prompt))
	t.Logf("%d steps: mean KL(CPU || HTP0) %.4f, top-1 agree %d", len(prompt), kl, agree)
	if kl > 0.1 {
		t.Errorf("mean KL of the steps %.4f", kl)
	}
}

// quality compares m with the reference GGUF ref (on the CPU device, its logits cached beside
// it) over prompt: the mean KL and the top-1 agreement, read whole and a token a step.
func quality(t *testing.T, kind string, m testLM, ref string, prompt []int32, open opener) {
	t.Helper()
	v := m.VocabSize()
	cache := fmt.Sprintf("%s.logits-%d", ref, len(prompt))
	var lr []float32
	if b, err := os.ReadFile(cache); err == nil && len(b) == 4*len(prompt)*v {
		lr = unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)
	} else {
		r, _ := openKind(t, kind, "CPU", ref, len(prompt)+8, open)
		if lr, err = r.Forward(prompt, true); err != nil {
			t.Fatal(err)
		}
		os.WriteFile(cache, unsafe.Slice((*byte)(unsafe.Pointer(&lr[0])), 4*len(lr)), 0o644)
	}
	report := func(what string, rows func(i int) []float32) {
		var kl float64
		agree := 0
		for i := range prompt {
			r, x := lr[i*v:(i+1)*v], rows(i)
			kl += klDiv(r, x)
			if argmax(r) == argmax(x) {
				agree++
			}
		}
		t.Logf("%s: mean KL against the reference %.4f, top-1 agree %d/%d", what, kl/float64(len(prompt)), agree, len(prompt))
	}
	lw, err := m.Forward(prompt, true)
	if err != nil {
		t.Fatal(err)
	}
	report("whole", func(i int) []float32 { return lw[i*v : (i+1)*v] })
	m.Reset()
	steps := make([][]float32, len(prompt))
	for i, x := range prompt {
		if steps[i], err = m.Forward([]int32{x}, false); err != nil {
			t.Fatal(err)
		}
	}
	report("steps", func(i int) []float32 { return steps[i] })
}

// speed reads a prompt of random tokens and generates gen tokens, reps times, with the energy
// of each phase.
func speed(t *testing.T, m testLM, p, gen, reps int) {
	t.Helper()
	r := rand.New(rand.NewPCG(1, 1))
	prompt := make([]int32, p)
	for i := range prompt {
		prompt[i] = int32(r.IntN(m.VocabSize()))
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
	st, _ := m.(interface{ stats() Stats })
	for rep := range reps {
		m.Reset()
		var logits []float32
		if st != nil {
			*st.(interface{ statsRef() *Stats }).statsRef() = Stats{}
		}
		ps, err := measure(func() (err error) {
			logits, err = m.Forward(prompt, false)
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
		if st != nil {
			s := st.stats()
			t.Logf("run %d: the prompt's host phases: embed %v, build %v, alloc %v, set %v, compute %v, fetch %v (%d graphs)",
				rep, s.Embed, s.Build, s.Alloc, s.Set, s.Compute, s.Fetch, s.Calls)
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
		if s, ok := m.(interface{ stats() Stats }); ok {
			st := s.stats()
			t.Logf("run %d: splits %d, nodes %d", rep, st.Splits, st.Nodes)
		}
	}
}

func envInt(k string, d int) int {
	if v, err := strconv.Atoi(os.Getenv(k)); err == nil {
		return v
	}
	return d
}
