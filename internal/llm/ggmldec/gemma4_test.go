package ggmldec

import (
	"os"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// The test model: BONSAIAI_TEST_GEMMA4_GGUF (a gemma4 GGUF, the ggml-hexagon package's
// model.gguf) and BONSAIAI_TEST_GEMMA4_TOKENIZER (its tokenizer.json).
func openGemma4(l *ggml.Lib, be ggml.Backend, path string, ctx int) (testLM, error) {
	return OpenGemma4(l, be, path, ctx)
}

func gemma4(t *testing.T, device string, ctx int) (testLM, *tokenizer.Tokenizer) {
	t.Helper()
	return openKind(t, "GEMMA4", device, "", ctx, openGemma4)
}

// gemma4Chat is chat.Gemma4's prompt of a question, no thinking.
const gemma4Chat = "<bos><|turn>user\nWrite a Go function that reverses a string.<turn|>\n<|turn>model\n"

// gemma4Text is past the sliding window (512) in Gemma 4's tokens.
var gemma4Text = strings.Repeat(lfm3Text, 3)

func TestGemma4Greedy(t *testing.T) {
	m, tok := gemma4(t, "", 4096)
	gen, tps := greedy(t, m, tok.Encode(gemma4Chat), 64, nil)
	t.Logf("%q (%.1f tokens/s)", tok.Decode(gen, false), tps)
}

func TestGemma4StepsAgainstCPU(t *testing.T) {
	h, tok := gemma4(t, "HTP0", 1024)
	c, _ := gemma4(t, "CPU", 1024)
	stepsAgainstCPU(t, h, c, tok.Encode(lfm3Text)[:60])
}

// TestGemma4Chunks reads a prompt past the sliding window whole, then in pieces and steps (the
// shared layers' last rows alone): the last logits agree.
func TestGemma4Chunks(t *testing.T) {
	m, tok := gemma4(t, "", 2048)
	prompt := tok.Encode(gemma4Text)[:700]
	whole, err := m.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	m.Reset()
	var last []float32
	sizes, piece := []int{300, 1, 1, 130, 7, 250, 3}, 0
	for i := 0; i < len(prompt); piece++ {
		k := min(len(prompt)-i, sizes[piece%len(sizes)])
		if last, err = m.Forward(prompt[i:i+k], false); err != nil {
			t.Fatal(err)
		}
		i += k
	}
	k := klDiv(whole, last)
	t.Logf("whole against pieces: KL %.6f, argmax %d / %d", k, argmax(whole), argmax(last))
	if argmax(whole) != argmax(last) || k > 0.02 {
		t.Errorf("pieces differ from the whole (KL %.5f)", k)
	}
}

// TestGemma4Quality: against BONSAIAI_TEST_GEMMA4_REF (a BF16 GGUF of the same model).
func TestGemma4Quality(t *testing.T) {
	ref := os.Getenv("BONSAIAI_TEST_GEMMA4_REF")
	if ref == "" {
		t.Skip("BONSAIAI_TEST_GEMMA4_REF not set")
	}
	m, tok := gemma4(t, "", 4096)
	prompt := tok.Encode(gemma4Text)
	prompt = prompt[:min(len(prompt), envInt("GEMMA4_QUALITY_ROWS", 320))]
	quality(t, "GEMMA4", m, ref, prompt, openGemma4)
}

// TestGemma4Speed: GEMMA4_CTX a cache larger than the prompt and answer (a chat's 32768).
func TestGemma4Speed(t *testing.T) {
	p, gen := envInt("GEMMA4_PROMPT", 2048), envInt("GEMMA4_GEN", 128)
	m, _ := gemma4(t, "", max(p+gen+8, envInt("GEMMA4_CTX", 0)))
	speed(t, m, p, gen, envInt("GEMMA4_REPS", 3))
}

// TestGemma4Reserve: a prompt deep into a chat's cache fits the buffers the warm-up reserved
// (decoder.reserve): each growth of them cost about 2.5 s on the HTP.
func TestGemma4Reserve(t *testing.T) {
	m, _ := gemma4(t, "", 8192)
	g := m.(*Gemma4)
	before := g.sched.BufferSize(g.be)
	if _, err := g.Forward(make([]int32, 7000), false); err != nil {
		t.Fatal(err)
	}
	if after := g.sched.BufferSize(g.be); after != before {
		t.Errorf("the HTP's buffer grew from %d to %d bytes", before, after)
	}
}
