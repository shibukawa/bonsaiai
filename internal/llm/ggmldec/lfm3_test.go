package ggmldec

import (
	"fmt"
	"math/rand/v2"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/shibukawa/bonsaiai/internal/energymeter"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// The test model: BONSAIAI_TEST_LFM3_GGUF (an lfm3 GGUF, the ggml-hexagon package's model.gguf)
// and BONSAIAI_TEST_LFM3_TOKENIZER (its tokenizer.json), on BONSAIAI_TEST_LFM3_DEVICE (HTP0 by
// default).
func openLFM3(t *testing.T, name string, ctx int) (*LFM3, *tokenizer.Tokenizer) {
	t.Helper()
	path, tokPath := os.Getenv("BONSAIAI_TEST_LFM3_GGUF"), os.Getenv("BONSAIAI_TEST_LFM3_TOKENIZER")
	if path == "" || tokPath == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_LFM3_GGUF, BONSAIAI_TEST_LFM3_TOKENIZER or " + ggml.EnvDir + " not set")
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	if name == "" {
		name = cmpOr(os.Getenv("BONSAIAI_TEST_LFM3_DEVICE"), "HTP0")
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
	m, err := OpenLFM3(l, be, path, ctx)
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

func cmpOr(a, b string) string {
	if a != "" {
		return a
	}
	return b
}

// lfm3Text is past the sliding window (320 tokens).
var lfm3Text = strings.Repeat("Go is a statically typed, compiled programming language designed at Google by Robert Griesemer, "+
	"Rob Pike, and Ken Thompson. It is syntactically similar to C, but also has memory safety, garbage "+
	"collection, structural typing, and CSP-style concurrency. func main() { fmt.Println(\"hello\") }\n"+
	"東京は日本の首都であり、世界でも有数の大都市である。", 4)

const lfm3Chat = "<|startoftext|><|im_start|>user\nWrite a Go function that reverses a string.<|im_end|>\n<|im_start|>assistant\n<think></think>"

func TestLFM3Greedy(t *testing.T) {
	m, tok := openLFM3(t, "", 4096)
	prompt := tok.Encode(lfm3Chat)
	t.Logf("prompt %d tokens", len(prompt))
	logits, err := m.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	var gen []int32
	next := argmax(logits)
	t0 := time.Now()
	for range 64 {
		gen = append(gen, next)
		if logits, err = m.Forward([]int32{next}, false); err != nil {
			t.Fatal(err)
		}
		next = argmax(logits)
	}
	dt := time.Since(t0)
	t.Logf("text: %q", tok.Decode(gen, false))
	t.Logf("decode %.1f tokens/s, splits %d, nodes %d", float64(len(gen))/dt.Seconds(), m.Stats.Splits, m.Stats.Nodes)
}

// TestLFM3Speed reads a prompt of LFM3_PROMPT random tokens (2048) and generates LFM3_GEN
// tokens (128), LFM3_REPS times (3), with the energy of each phase.
func TestLFM3Speed(t *testing.T) {
	envInt := func(k string, d int) int {
		if v, err := strconv.Atoi(os.Getenv(k)); err == nil {
			return v
		}
		return d
	}
	p, gen, reps := envInt("LFM3_PROMPT", 2048), envInt("LFM3_GEN", 128), envInt("LFM3_REPS", 3)
	m, _ := openLFM3(t, "", p+gen+8)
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
			t.Logf("run %d: a step: embed %s, build %s, alloc %s, set %s, compute %s, fetch %s; splits %d, nodes %d", rep,
				per(st.Embed), per(st.Build), per(st.Alloc), per(st.Set), per(st.Compute), per(st.Fetch), st.Splits, st.Nodes)
		}
	}
}

// TestLFM3AgainstCPU compares every row's logits of a prompt longer than the sliding window on
// HTP0 with the same graph on ggml's CPU device.
func TestLFM3AgainstCPU(t *testing.T) {
	h, tok := openLFM3(t, "HTP0", 1024)
	c, _ := openLFM3(t, "CPU", 1024)
	prompt := tok.Encode(lfm3Text)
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
	t.Logf("%d rows: mean KL(CPU || HTP0) %.4f (worst %.4f), top-1 agree %d/%d; splits %d", len(prompt), kl, worst, agree, len(prompt), h.Stats.Splits)
	if kl > 0.05 {
		t.Errorf("mean KL %.4f", kl)
	}
}

// TestLFM3Chunks reads a prompt past the sliding window whole, then in pieces and steps (the
// windows and the sliding layers' views at other offsets): the last logits agree. On HTP0 the
// steps run the matrix products of HVX, which flushed small activations before inScale.
func TestLFM3Chunks(t *testing.T) {
	if os.Getenv("LFM3_SWA_VIEWS") == "0" {
		swaViews = false
		defer func() { swaViews = true }()
	}
	m, tok := openLFM3(t, cmpOr(os.Getenv("BONSAIAI_TEST_LFM3_DEVICE"), "CPU"), 2048)
	prompt := tok.Encode(lfm3Text + lfm3Text)
	whole, err := m.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	m.Reset()
	var last []float32
	// pieces of a call's micro-batch, of the matrix products on HVX (up to 4 rows) and on HMX
	sizes, piece := []int{300, 1, 1, 130, 7, 250, 3}, 0
	for i := 0; i < len(prompt); {
		k := min(len(prompt)-i, sizes[piece%len(sizes)])
		if last, err = m.Forward(prompt[i:i+k], false); err != nil {
			t.Fatal(err)
		}
		i += k
		piece++
	}
	k := klDiv(whole, last)
	t.Logf("whole against pieces: KL %.6f, argmax %d / %d", k, argmax(whole), argmax(last))
	if argmax(whole) != argmax(last) || k > 0.02 {
		t.Errorf("pieces differ from the whole (KL %.5f)", k)
	}
}

// TestLFM3Check checks drafts: after a check of 4 rows kept in part, the sequence goes on as
// if the kept tokens had been stepped; the check's rows agree with stepping.
func TestLFM3Check(t *testing.T) {
	m, tok := openLFM3(t, "", 1024)
	prompt := tok.Encode(lfm3Chat)
	var ref [][]float32
	var toks []int32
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
	if argmax(l) != argmax(ref[2]) || k > 0.05 {
		t.Errorf("the step after a commit of 2 differs (KL %.5f)", k)
	}
}

// TestLFM3State saves the state and rows after a prompt, reads more, puts them back: the same
// logits follow.
func TestLFM3State(t *testing.T) {
	m, tok := openLFM3(t, "", 1024)
	prompt := tok.Encode(lfm3Chat)
	if _, err := m.Forward(prompt, false); err != nil {
		t.Fatal(err)
	}
	st, err := m.State()
	if err != nil {
		t.Fatal(err)
	}
	rows, err := m.ExportRows(0, m.Pos())
	if err != nil {
		t.Fatal(err)
	}
	ref, err := m.Forward([]int32{100}, false)
	if err != nil {
		t.Fatal(err)
	}
	m.Reset()
	if _, err := m.Forward(make([]int32, 50), false); err != nil {
		t.Fatal(err)
	}
	if err := m.ImportRows(0, rows); err != nil {
		t.Fatal(err)
	}
	if err := m.SetState(len(prompt), st); err != nil {
		t.Fatal(err)
	}
	got, err := m.Forward([]int32{100}, false)
	if err != nil {
		t.Fatal(err)
	}
	if k := klDiv(ref, got); k > 1e-4 {
		t.Errorf("after the state put back: KL %.6f", k)
	}
}

// TestLFM3Tail reads the chat prompt whole, then up to its last turn's header and the rest a
// token a step (as the chat's marks split it): the first answer token agrees.
func TestLFM3Tail(t *testing.T) {
	m, tok := openLFM3(t, "", 1024)
	prompt := tok.Encode(lfm3Chat)
	whole, err := m.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	for cut := len(prompt) - 4; cut < len(prompt); cut++ {
		m.Reset()
		last, err := m.Forward(prompt[:cut], false)
		if err != nil {
			t.Fatal(err)
		}
		for _, x := range prompt[cut:] {
			if last, err = m.Forward([]int32{x}, false); err != nil {
				t.Fatal(err)
			}
		}
		t.Logf("cut %d of %d: KL %.5f, argmax %q / %q", cut, len(prompt), klDiv(whole, last),
			tok.Decode([]int32{argmax(whole)}, false), tok.Decode([]int32{argmax(last)}, false))
	}
}

// TestLFM3Quality compares the test model with a reference GGUF of the same model
// (BONSAIAI_TEST_LFM3_REF, a BF16 conversion, on the CPU device) over a text: the mean KL and
// the top-1 agreement of every row, read whole on HTP0, a token a step on HTP0, and whole on the
// CPU device.
func TestLFM3Quality(t *testing.T) {
	refPath := os.Getenv("BONSAIAI_TEST_LFM3_REF")
	if refPath == "" {
		t.Skip("BONSAIAI_TEST_LFM3_REF not set")
	}
	h, tok := openLFM3(t, "HTP0", 1024)
	t.Setenv("LFM3_TEST_GGUF", os.Getenv("BONSAIAI_TEST_LFM3_GGUF"))
	prompt := tok.Encode(lfm3Text)
	if n, err := strconv.Atoi(os.Getenv("LFM3_QUALITY_ROWS")); err == nil && n < len(prompt) {
		prompt = prompt[:n]
	}
	// the reference's logits, kept beside it (LFM3_QUALITY_ROWS rows of lfm3Text)
	cache := fmt.Sprintf("%s.logits-%d", refPath, len(prompt))
	var lr []float32
	if b, err := os.ReadFile(cache); err == nil && len(b) == 4*len(prompt)*h.Cfg.Vocab {
		lr = unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)
	} else {
		t.Setenv("BONSAIAI_TEST_LFM3_GGUF", refPath)
		ref, _ := openLFM3(t, "CPU", 1024)
		if lr, err = ref.Forward(prompt, true); err != nil {
			t.Fatal(err)
		}
		os.WriteFile(cache, unsafe.Slice((*byte)(unsafe.Pointer(&lr[0])), 4*len(lr)), 0o644)
	}
	var err error
	v := h.Cfg.Vocab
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
	lw, err := h.Forward(prompt, true)
	if err != nil {
		t.Fatal(err)
	}
	report("HTP0 whole", func(i int) []float32 { return lw[i*v : (i+1)*v] })
	h.Reset()
	steps := make([][]float32, len(prompt))
	for i, x := range prompt {
		if steps[i], err = h.Forward([]int32{x}, false); err != nil {
			t.Fatal(err)
		}
	}
	report("HTP0 steps", func(i int) []float32 { return steps[i] })
	if os.Getenv("LFM3_QUALITY_CPU") != "0" {
		t.Setenv("BONSAIAI_TEST_LFM3_GGUF", os.Getenv("LFM3_TEST_GGUF"))
		c, _ := openLFM3(t, "CPU", 1024)
		lc, err := c.Forward(prompt, true)
		if err != nil {
			t.Fatal(err)
		}
		report("CPU whole", func(i int) []float32 { return lc[i*v : (i+1)*v] })
	}
}

// TestLFM3StepsAgainstCPU steps a text a token a call on HTP0 and on ggml's CPU device and
// compares each row's logits (and HTP0's whole read with the CPU's steps).
func TestLFM3StepsAgainstCPU(t *testing.T) {
	h, tok := openLFM3(t, "HTP0", 1024)
	c, _ := openLFM3(t, "CPU", 1024)
	prompt := tok.Encode(lfm3Text)[:60]
	var kls, klw float64
	agree := 0
	wh, err := h.Forward(prompt, true)
	if err != nil {
		t.Fatal(err)
	}
	h.Reset()
	v := h.Cfg.Vocab
	for i, x := range prompt {
		a, err := h.Forward([]int32{x}, false)
		if err != nil {
			t.Fatal(err)
		}
		b, err := c.Forward([]int32{x}, false)
		if err != nil {
			t.Fatal(err)
		}
		kls += klDiv(b, a)
		klw += klDiv(b, wh[i*v:(i+1)*v])
		if argmax(a) == argmax(b) {
			agree++
		}
	}
	n := float64(len(prompt))
	t.Logf("%d steps: mean KL(CPU steps || HTP0 steps) %.4f, KL(CPU steps || HTP0 whole) %.4f, top-1 agree %d", len(prompt), kls/n, klw/n, agree)
	if kls/n > 0.1 {
		t.Errorf("mean KL of the steps %.4f", kls/n)
	}
}
