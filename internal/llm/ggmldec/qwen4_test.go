package ggmldec

import (
	"strings"
	"time"
	"testing"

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
