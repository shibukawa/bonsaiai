package ggmldec

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// The test model: BONSAIAI_TEST_NEMOTRONH_GGUF (WriteNemotronHGGUF's, or any nemotron_h_moe GGUF of
// Q8_0 and Q4_0 tensors) and BONSAIAI_TEST_NEMOTRONH_TOKENIZER (the checkpoint's tokenizer.json).
func openNemotronH(l *ggml.Lib, be ggml.Backend, path string, ctx int) (testLM, error) {
	m, err := OpenNemotronH(l, be, path, ctx)
	if err != nil {
		return nil, err
	}
	return m, nil
}

func nemotronH(t *testing.T, device string, ctx int) (testLM, *tokenizer.Tokenizer) {
	t.Helper()
	if n := envInt("NEMOTRONH_THREADS", -1); n >= 0 { // NemotronHCPUThreads for this test
		old := NemotronHCPUThreads
		NemotronHCPUThreads = n
		t.Cleanup(func() { NemotronHCPUThreads = old })
	}
	if mb := envInt("NEMOTRONH_HTP_MB", 0); mb > 0 { // NemotronHTPBytes for this test
		old := NemotronHTPBytes
		NemotronHTPBytes = int64(mb) << 20
		t.Cleanup(func() { NemotronHTPBytes = old })
	}
	if v := os.Getenv("NEMOTRONH_SCALE"); v != "" { // nhScale for this test: one, or four by site
		old := nhScale
		fs := strings.Split(v, ",")
		for i := range nhScale {
			f, err := strconv.ParseFloat(fs[min(i, len(fs)-1)], 32)
			if err != nil {
				t.Fatal(err)
			}
			nhScale[i] = float32(f)
		}
		t.Cleanup(func() { nhScale = old })
	}
	m, tok := openKind(t, "NEMOTRONH", device, "", ctx, openNemotronH)
	if nm, ok := m.(*NemotronH); ok {
		t.Logf("placement: %s (CPU matrices in %s)", nm.Placement, nm.CPUBufferType)
	}
	return m, tok
}

// nemotronHEnd is <|im_end|>, the end of a turn.
const nemotronHEnd = 11

// nemotronHPrompt is the chat template's prompt of a user's message, the thinking off (no BOS:
// the checkpoint's tokenizer adds none).
func nemotronHPrompt(msg string) string {
	return "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n" + msg + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
}

// TestWriteNemotronHGGUF writes NEMOTRONH_WRITE (the HTP's GGUF) from NEMOTRONH_Q8 (bartowski's
// Q8_0 GGUF) and NEMOTRONH_IMATRIX, the experts in NEMOTRONH_WRITE_EXPERTS (q4_0, iq4_nl; Q4_0 by default) and the layers' other
// matrices NEMOTRONH_WRITE_DENSE (a regular expression) matches in NEMOTRONH_WRITE_DENSE_TYPE, the
// output layer in NEMOTRONH_WRITE_OUTPUT (Q8_0 as it is by default).
func TestWriteNemotronHGGUF(t *testing.T) {
	out, src := os.Getenv("NEMOTRONH_WRITE"), os.Getenv("NEMOTRONH_Q8")
	if out == "" || src == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("NEMOTRONH_WRITE, NEMOTRONH_Q8 or " + ggml.EnvDir + " not set")
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	types := map[string]ggml.Type{"": ggml.Q4_0, "q4_0": ggml.Q4_0, "iq4_nl": ggml.IQ4_NL, "q5_0": ggml.Q5_0, "mxfp4": ggml.MXFP4}
	q := NemotronHQuant{Experts: types[os.Getenv("NEMOTRONH_WRITE_EXPERTS")], DenseType: types[os.Getenv("NEMOTRONH_WRITE_DENSE_TYPE")]}
	if o := os.Getenv("NEMOTRONH_WRITE_OUTPUT"); o != "" {
		q.Output = types[o]
	}
	if d := os.Getenv("NEMOTRONH_WRITE_DENSE"); d != "" {
		q.Dense = regexp.MustCompile(d)
	}
	if q.Experts == 0 || q.DenseType == 0 {
		t.Fatal("NEMOTRONH_WRITE_EXPERTS and NEMOTRONH_WRITE_DENSE_TYPE: q4_0 or iq4_nl")
	}
	if err := WriteNemotronHGGUF(l, src, os.Getenv("NEMOTRONH_IMATRIX"), out, q); err != nil {
		t.Fatal(err)
	}
}

func TestNemotronHGenerate(t *testing.T) {
	m, tok := nemotronH(t, "", 4096)
	stop := func(x int32) bool { return x == nemotronHEnd }
	for _, q := range []string{"What is the capital of Japan? Answer in one sentence.", "日本で一番高い山は？",
		"Write a Go function that reverses a string."} {
		m.Reset()
		gen, tps := greedy(t, m, tok.Encode(nemotronHPrompt(q)), 120, stop)
		t.Logf("%q -> %q (%.1f tokens/s)", q, strings.ReplaceAll(tok.Decode(gen, false), "\n", " "), tps)
	}
}

// TestNemotronHAgainstCPU reads a prompt a token a step and whole on HTP0, then on the CPU device
// (one at a time: the model twice does not fit in 32 GB): the mean KL and the top-1 agreement.
func TestNemotronHAgainstCPU(t *testing.T) {
	if os.Getenv("BONSAIAI_TEST_NEMOTRONH_GGUF") == "" || os.Getenv("BONSAIAI_TEST_NEMOTRONH_TOKENIZER") == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_NEMOTRONH_GGUF, BONSAIAI_TEST_NEMOTRONH_TOKENIZER or " + ggml.EnvDir + " not set")
	}
	n := envInt("NEMOTRONH_STEPS", 160)
	type run struct{ steps, whole [][]float32 }
	do := func(dev string) run {
		var r run
		t.Run(dev, func(t *testing.T) {
			m, tok := nemotronH(t, dev, 1024)
			prompt := tok.Encode(nemotronHPrompt(lfm3Text))[:n]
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
	h := do(cmpOr(os.Getenv("NEMOTRONH_DEVICE"), "HTP0"))
	c := do("CPU")
	if len(h.steps) != n || len(c.steps) != n {
		t.Fatal("a run failed")
	}
	// the CPU's own steps against its whole prompt: the recurrences' state carried between calls
	var self float64
	for i := range n {
		self += klDiv(c.whole[i], c.steps[i])
	}
	t.Logf("CPU: steps against whole: mean KL %.5f", self/float64(n))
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
		if !(kl <= 0.1) { // NaN too
			t.Errorf("%s: mean KL %.4f", w.what, kl)
		}
	}
}

// TestNemotronHQuality compares the test model with NEMOTRONH_REF (a GGUF of the same model at
// more bits, run on the CPU device, its logits cached beside it).
func TestNemotronHQuality(t *testing.T) {
	ref := os.Getenv("NEMOTRONH_REF")
	if ref == "" {
		t.Skip("NEMOTRONH_REF not set")
	}
	m, tok := nemotronH(t, "", 1024)
	prompt := tok.Encode(nemotronHPrompt(lfm3Text))[:envInt("NEMOTRONH_STEPS", 160)]
	quality(t, "NEMOTRONH", m, ref, prompt, openNemotronH)
}

func TestNemotronHSpeed(t *testing.T) {
	m, _ := nemotronH(t, "", envInt("NEMOTRONH_CTX", 8192))
	speed(t, m, envInt("NEMOTRONH_PROMPT", 2048), envInt("NEMOTRONH_GEN", 128), 2)
}

// TestNemotronHCheckCost times, after a prompt of 512 random tokens, a decode step, a check of
// CheckRows rows that keeps them all, and one that keeps 1 (the states put back and replayed).
func TestNemotronHCheckCost(t *testing.T) {
	m, _ := nemotronH(t, "", 8192)
	nm := m.(*NemotronH)
	toks := make([]int32, 512)
	for i := range toks {
		toks[i] = int32(1000 + (i*7919)%60000)
	}
	if _, err := nm.Forward(toks, false); err != nil {
		t.Fatal(err)
	}
	rows := nm.CheckRows()
	in := toks[:rows]
	const n = 16
	timeIt := func(what string, f func() error) time.Duration {
		if err := f(); err != nil { // the graph's first build
			t.Fatal(err)
		}
		t0 := time.Now()
		for range n {
			if err := f(); err != nil {
				t.Fatal(err)
			}
		}
		d := time.Since(t0) / n
		t.Logf("%s: %.1f ms", what, float64(d.Microseconds())/1000)
		return d
	}
	ctx := context.Background()
	step := timeIt("a step", func() error { _, err := nm.Step(ctx, 1000); return err })
	all := timeIt(fmt.Sprintf("a check of %d keeping all", rows), func() error {
		if err := nm.Check(ctx, in); err != nil {
			return err
		}
		return nm.Commit(rows)
	})
	one := timeIt(fmt.Sprintf("a check of %d keeping 1", rows), func() error {
		if err := nm.Check(ctx, in); err != nil {
			return err
		}
		return nm.Commit(1)
	})
	// a check keeping 1 in its parts, as it runs (each part after the others)
	var parts [3]time.Duration
	for range n {
		t0 := time.Now()
		for _, il := range sortedKeys(nm.conv) {
			nm.l.Copy(nm.conv[il], nm.bconv[il])
			nm.l.Copy(nm.ssm[il], nm.bssm[il])
		}
		t1 := time.Now()
		pos := nm.pos
		if _, err := nm.Forward(in, true); err != nil {
			t.Fatal(err)
		}
		t2 := time.Now()
		if err := nm.replay(1); err != nil {
			t.Fatal(err)
		}
		nm.pos = pos + 1
		t3 := time.Now()
		for i, d := range []time.Duration{t1.Sub(t0), t2.Sub(t1), t3.Sub(t2)} {
			parts[i] += d
		}
	}
	t.Logf("a check keeping 1 in its parts: the copy %.1f ms, the call %.1f, the replay %.1f (from the copy)",
		ms(parts[0]/n), ms(parts[1]/n), ms(parts[2]/n))
	fwd := timeIt(fmt.Sprintf("a call of %d rows, every row's logits (no copies)", rows), func() error { _, err := nm.Forward(in, true); return err })
	cp := timeIt("the states copied aside", func() error {
		for _, il := range sortedKeys(nm.conv) {
			nm.l.Copy(nm.conv[il], nm.bconv[il])
			nm.l.Copy(nm.ssm[il], nm.bssm[il])
		}
		return nil
	})
	rp := timeIt("the replay of 1 row", func() error { return nm.replay(1) })
	t.Logf("a check keeping all: the call %.1f + the copy %.1f ms; keeping 1: + the replay %.1f", ms(fwd), ms(cp), ms(rp))
	t.Logf("in steps: keeping all %.2f, keeping 1 %.2f (the replay %.1f ms)", float64(all)/float64(step), float64(one)/float64(step),
		float64((one-all).Microseconds())/1000)
	// as the chat runs them: a step, then a check, in turn (each a graph of its own shape)
	before := nm.Stats
	turn := timeIt("a step and a check of "+strconv.Itoa(rows)+" keeping 1, in turn", func() error {
		if _, err := nm.Step(ctx, 1000); err != nil {
			return err
		}
		if err := nm.Check(ctx, in); err != nil {
			return err
		}
		return nm.Commit(1)
	})
	d := nm.Stats
	per := func(a, b time.Duration) float64 { return float64((a - b).Microseconds()) / 1000 / float64(2*(n+1)) }
	t.Logf("in turn: %.2f of a step and a check apart; a call's build %.1f ms, alloc %.1f, set %.1f, compute %.1f, fetch %.1f",
		float64(turn)/float64(step+one), per(d.Build, before.Build), per(d.Alloc, before.Alloc), per(d.Set, before.Set),
		per(d.Compute, before.Compute), per(d.Fetch, before.Fetch))
}

// TestNemotronHCheckReplay compares, after the test prompt, 24 tokens read a step each with the
// same read by checks of CheckRows rows keeping 1, 2 or all (the rest wrong tokens): each kept
// row's logits against the step's (the largest difference over the logits' range, and the top-1).
func TestNemotronHCheckReplay(t *testing.T) {
	m, tok := nemotronH(t, "", 4096)
	nm := m.(*NemotronH)
	prompt := tok.Encode(nemotronHPrompt("Explain in about 150 words why the sky is blue."))
	ctx := context.Background()
	var toks []int32
	var ref [][]float32
	nm.Reset()
	lg, err := nm.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	for range envInt("NEMOTRONH_CHECK_TOKENS", 24) {
		next := argmax(lg)
		toks = append(toks, next)
		if lg, err = nm.Step(ctx, next); err != nil {
			t.Fatal(err)
		}
		ref = append(ref, lg)
	}
	nm.Reset()
	if _, err := nm.Forward(prompt, false); err != nil {
		t.Fatal(err)
	}
	rows := nm.CheckRows()
	diff := func(a, b []float32) (float64, bool) {
		var d, lo, hi float64 = 0, math.Inf(1), math.Inf(-1)
		for i := range a {
			d = max(d, math.Abs(float64(a[i]-b[i])))
			lo, hi = min(lo, float64(b[i])), max(hi, float64(b[i]))
		}
		return d / (hi - lo), argmax(a) == argmax(b)
	}
	// HTP0's checks and steps differ by their products' rounding (rows of Q8_0 activations a
	// step, a check's in another path): 0.01 to 0.14 of the range, 0.03 on average over 90
	// tokens. States not replayed right drift instead (0.1 to 0.35 after a few checks).
	var worst, sum float64
	flips := 0
	defer func() {
		mean := sum / float64(len(toks))
		t.Logf("%d tokens: the difference %.3f of the range on average, at most %.3f; %d top-1 not the step's", len(toks), mean, worst, flips)
		if mean > 0.05 {
			t.Errorf("the difference %.3f of the range on average", mean)
		}
	}()
	for i, k, keep := 0, 0, 0; i < len(toks); i, k = i+keep, (k+1)%3 {
		keep = min([]int{1, 2, rows}[k], len(toks)-i)
		in := append([]int32(nil), toks[i:i+keep]...)
		for len(in) < rows {
			in = append(in, 1000+int32(len(in)))
		}
		if err := nm.Check(ctx, in); err != nil {
			t.Fatal(err)
		}
		for j := range keep {
			d, same := diff(nm.CheckRow(j), ref[i+j])
			if !same || testing.Verbose() && os.Getenv("NEMOTRONH_CHECK_ALL") != "" {
				r := ref[i+j]
				a, b := argmax(r), argmax(nm.CheckRow(j))
				t.Logf("token %d %q (a check keeping %d, row %d): difference %.3f of the range, top-1 %q (step) %q (check), the step's margin %.3f",
					i+j, tok.Decode([]int32{toks[i+j]}, false), keep, j, d, tok.Decode([]int32{a}, false), tok.Decode([]int32{b}, false), r[a]-r[b])
			}
			worst, flips, sum = max(worst, d), flips+boolInt(!same), sum+d
		}
		if err := nm.Commit(keep); err != nil {
			t.Fatal(err)
		}
	}
}

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

// TestNemotronHDump writes the test model's logits over the test prompt (read whole, or a token a
// call with NEMOTRONH_DUMP_STEPS; float32 rows) to NEMOTRONH_DUMP and the prompt's tokens to NEMOTRONH_DUMP.ids, for a comparison with
// llama.cpp's.
func TestNemotronHDump(t *testing.T) {
	out := os.Getenv("NEMOTRONH_DUMP")
	if out == "" {
		t.Skip("NEMOTRONH_DUMP not set")
	}
	m, tok := nemotronH(t, "", 1024)
	prompt := tok.Encode(nemotronHPrompt(lfm3Text))[:envInt("NEMOTRONH_STEPS", 160)]
	var y []float32
	if os.Getenv("NEMOTRONH_DUMP_STEPS") != "" { // a token a call, as llama-server's prefixes are
		for _, x := range prompt {
			r, err := m.Forward([]int32{x}, false)
			if err != nil {
				t.Fatal(err)
			}
			y = append(y, r...)
		}
	} else {
		var err error
		if y, err = m.Forward(prompt, true); err != nil {
			t.Fatal(err)
		}
	}
	b := make([]byte, 4*len(y))
	for i, v := range y {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
	}
	if err := os.WriteFile(out, b, 0o644); err != nil {
		t.Fatal(err)
	}
	var ids strings.Builder
	for _, x := range prompt {
		fmt.Fprintf(&ids, "%d\n", x)
	}
	if err := os.WriteFile(out+".ids", []byte(ids.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}
