package ggmldec

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// TestQwen4Slots runs Qwen4 with its experts held (OpenQwen4: the first layers on the CPU) and
// with QWEN4_SLOTS (128) slots a layer on the HTP (OpenQwen4Slots, every layer there), one after
// the other in this process: the held model generates QWEN4_GEN (128) tokens greedily after a
// prompt, then the slots' model reads the same tokens a step at a time, its logits against the
// held one's (mean KL, top-1 agreement), and the two models' tokens a second. The repacked
// experts: QWEN4_SLOTS_FILE (default model.gguf's folder's model.slots, made when missing or
// stale, about 16 GB). QWEN4_SLOTS_ONLY=1 skips the held model. QWEN4_SLOTS_FUSED=1: a token
// one graph (the experts not in a slot left out), QWEN4_SLOTS_ASYNC=1 its reads beside the next
// token, QWEN4_SLOTS_EXACT_PROMPT=1 its prompt as segments, QWEN4_SLOTS_CHUNK=1 in one call;
// QWEN4_SLOTS_SEGMENTS=1 times each segment.
func TestQwen4Slots(t *testing.T) {
	path, tokPath := os.Getenv("BONSAIAI_TEST_QWEN4_GGUF"), os.Getenv("BONSAIAI_TEST_QWEN4_TOKENIZER")
	if path == "" || tokPath == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_QWEN4_GGUF, BONSAIAI_TEST_QWEN4_TOKENIZER or " + ggml.EnvDir + " not set")
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.Load(tokPath)
	if err != nil {
		t.Fatal(err)
	}
	d, err := l.DeviceByName("HTP0")
	if err != nil {
		t.Fatal(err)
	}
	be, err := l.Open(d)
	if err != nil {
		t.Fatal(err)
	}
	defer l.Close(be)
	ctx, gen, slots := envInt("QWEN4_CTX", 8192), envInt("QWEN4_GEN", 128), envInt("QWEN4_SLOTS", 128)
	msg := cmpOr(os.Getenv("QWEN4_PROMPT_TEXT"), "特殊相対性理論の時間の遅れを、光時計の思考実験で説明してください。")
	prompt := tok.Encode(qwen4Prompt(msg))

	// the held model: its tokens and logits
	var seq []int32
	var ref [][]float32
	if os.Getenv("QWEN4_SLOTS_ONLY") == "" {
		t0 := time.Now()
		m, err := OpenQwen4(l, be, path, ctx)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("held: loaded in %v: %s; %d layers on the CPU", time.Since(t0).Round(time.Second), m.Placement, m.CPULayers)
		lg, err := m.Forward(prompt, false)
		if err != nil {
			t.Fatal(err)
		}
		ref = append(ref, lg)
		t1 := time.Now()
		for range gen {
			next := argmax(lg)
			seq = append(seq, next)
			if lg, err = m.Forward([]int32{next}, false); err != nil {
				t.Fatal(err)
			}
			ref = append(ref, lg)
		}
		tps := float64(gen) / time.Since(t1).Seconds()
		t.Logf("held: %d tokens at %.1f tokens/s: %q", gen, tps, strings.ReplaceAll(tok.Decode(seq, false), "\n", " "))
		m.Close()
	}

	// the slots' model
	out := cmpOr(os.Getenv("QWEN4_SLOTS_FILE"), filepath.Join(filepath.Dir(path), "model.slots"))
	t0 := time.Now()
	if err := BuildQwen4Slots(l, be, path, out); err != nil {
		t.Fatal(err)
	}
	t.Logf("repacked experts %s ready in %v", out, time.Since(t0).Round(time.Second))
	t0 = time.Now()
	fused := os.Getenv("QWEN4_SLOTS_FUSED") != ""
	m, err := OpenQwen4Slots(l, be, path, out, slots, ctx, fused)
	if err != nil {
		t.Fatal(err)
	}
	m.sl.async = os.Getenv("QWEN4_SLOTS_ASYNC") != ""
	defer m.Close()
	t.Logf("slots: %d a layer (%.1f GB), loaded in %v: %s", slots, float64(m.slotBytes(slots))/1e9, time.Since(t0).Round(time.Second), m.Placement)
	t1 := time.Now()
	var lg []float32
	if fused && os.Getenv("QWEN4_SLOTS_CHUNK") != "" {
		lg, err = m.Forward(prompt, false) // the prompt in one call
	} else if fused && os.Getenv("QWEN4_SLOTS_EXACT_PROMPT") != "" {
		lg, err = m.slotsForward(prompt, false) // the prompt as segments, exact
	} else {
		lg, err = m.SlotsForward(prompt)
	}
	if err != nil {
		t.Fatal(err)
	}
	st := m.SlotStats()
	t.Logf("slots: a prompt of %d tokens a step at a time in %v (%.1f tokens/s), %.1f%% missed", len(prompt), time.Since(t1).Round(time.Millisecond),
		float64(len(prompt))/time.Since(t1).Seconds(), 100*float64(st.Misses)/float64(max(st.Runs, 1)))
	m.ResetSlotStats()
	m.Stats = Stats{}
	var kl float64
	agree := 0
	var mine []int32
	t1 = time.Now()
	for i := range gen {
		if ref != nil {
			kl += klDiv(ref[i], lg)
			if argmax(ref[i]) == argmax(lg) {
				agree++
			}
		}
		next := argmax(lg)
		if seq != nil {
			next = seq[i] // the held model's tokens, so that the rows compare
		}
		mine = append(mine, argmax(lg))
		if lg, err = m.SlotsForward([]int32{next}); err != nil {
			t.Fatal(err)
		}
	}
	el := time.Since(t1)
	st = m.SlotStats()
	n := time.Duration(st.Tokens)
	if fused {
		st.Compute = m.Stats.Compute
	}
	t.Logf("slots (fused %v, async %v): %d tokens at %.1f tokens/s (%v a token: compute %v, host %v of which waits %v; reads %v, writes %v); %.1f%% of %d runs missed, %.1f a token, %d loaded",
		fused, m.sl.async, gen, float64(gen)/el.Seconds(), el/time.Duration(gen), st.Compute/n, st.Host/n, st.Wait/n, st.Read/n, st.Write/n,
		100*float64(st.Misses)/float64(max(st.Runs, 1)), st.Runs, float64(st.Misses)/float64(st.Tokens), st.Loads)
	if os.Getenv("QWEN4_SLOTS_SEGMENTS") != "" {
		for _, line := range m.SlotSegments() {
			t.Log(line)
		}
	}
	if ref != nil {
		kl /= float64(gen)
		t.Logf("slots against held: mean KL %.4f, top-1 agree %d of %d", kl, agree, gen)
		// the segments are exact (the KL is the CPU's 6 layers against the HTP's); the fused
		// graph leaves out the experts not in a slot (0.1-0.2 measured), told alone
		if !fused && kl > 0.1 {
			t.Errorf("mean KL %.4f against the held experts", kl)
		}
	} else {
		t.Logf("slots: %q", strings.ReplaceAll(tok.Decode(mine, false), "\n", " "))
	}
}
