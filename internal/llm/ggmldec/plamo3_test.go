package ggmldec

import (
	"os"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// The test model: BONSAIAI_TEST_PLAMO3_GGUF (a plamo3 GGUF, the ggml-hexagon package's
// model.gguf) and BONSAIAI_TEST_PLAMO3_TOKENIZER (its tokenizer.jsonl, with the
// tokenizer_config.json beside it).
func openPLaMo3(l *ggml.Lib, be ggml.Backend, path string, ctx int) (testLM, error) {
	return OpenPLaMo3(l, be, path, ctx)
}

func plamo3(t *testing.T, device string, ctx int) (testLM, *tokenizer.Tokenizer) {
	t.Helper()
	return openKind(t, "PLAMO3", device, "", ctx, openPLaMo3)
}

// plamo3Prompt is chat.Plamo3's prompt of a translation of text into lang.
func plamo3Prompt(text, lang string) string {
	return "<|plamo:bos|><|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input<|plamo:msg|>" + text +
		"<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>" + lang + "<|plamo:msg|>"
}

// plamo3Text is a text past the sliding window of the 0.8B (2048) in its tokens.
var plamo3Text = strings.Repeat(lfm3Text, 7)

func TestPLaMo3Translate(t *testing.T) {
	m, tok := plamo3(t, "", 4096)
	stop := func(x int32) bool { return strings.HasPrefix(tok.Decode([]int32{x}, false), "<|plamo:") }
	for _, c := range [][2]string{
		{"The quick brown fox jumps over the lazy dog. It was a sunny day in Tokyo.", "ja"},
		{"東京は日本の首都であり、世界でも有数の大都市である。", "en"},
	} {
		m.Reset()
		gen, tps := greedy(t, m, tok.Encode(plamo3Prompt(c[0], c[1])), 64, stop)
		t.Logf("%q -> %q (%.1f tokens/s)", c[0], tok.Decode(gen, false), tps)
	}
}

func TestPLaMo3StepsAgainstCPU(t *testing.T) {
	h, tok := plamo3(t, "HTP0", 1024)
	c, _ := plamo3(t, "CPU", 1024)
	stepsAgainstCPU(t, h, c, tok.Encode(lfm3Text)[:60])
}

// TestPLaMo3Quality: against BONSAIAI_TEST_PLAMO3_REF (a BF16 GGUF of the same model), the
// LFM3 text's tokens (PLAMO3_QUALITY_ROWS, 320).
func TestPLaMo3Quality(t *testing.T) {
	ref := os.Getenv("BONSAIAI_TEST_PLAMO3_REF")
	if ref == "" {
		t.Skip("BONSAIAI_TEST_PLAMO3_REF not set")
	}
	m, tok := plamo3(t, "HTP0", 4096)
	prompt := tok.Encode(plamo3Text)
	prompt = prompt[:min(len(prompt), envInt("PLAMO3_QUALITY_ROWS", 320))]
	quality(t, "PLAMO3", m, ref, prompt, openPLaMo3)
}

func TestPLaMo3Speed(t *testing.T) {
	p, gen := envInt("PLAMO3_PROMPT", 2048), envInt("PLAMO3_GEN", 128)
	m, _ := plamo3(t, "", p+gen+8)
	speed(t, m, p, gen, envInt("PLAMO3_REPS", 3))
}
