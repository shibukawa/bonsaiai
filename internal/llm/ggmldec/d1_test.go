package ggmldec

import (
	"math"
	"os"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// The test model: BONSAIAI_TEST_D1_GGUF (a d1 GGUF, lfm3 with attention.causal false) and
// BONSAIAI_TEST_D1_TOKENIZER (its tokenizer.json).
func openD1(l *ggml.Lib, be ggml.Backend, path string, ctx int) (testLM, error) {
	return OpenLFM3(l, be, path, ctx)
}

// d1Prompts are prompts of internal/systemone's form (a state and a question).
var d1Prompts = []string{
	"Customer message: I was charged twice for my order last week and nobody has replied.\n\n\nQUESTION:\nWhich team should handle this?\n\nOptions:\nA billing\nB shipping and returns\nC Bugs, crashes and errors\n\nReply with the option code only.",
	"Sensor log: temperature 81 C, fan at 100 %, two warnings in the last hour.\n\n\nQUESTION:\nIs the machine overheating?\n\nReply yes or no.",
	"Email: Congratulations! You have won a free cruise. Click the link and enter your card number to claim it.\n\n\nQUESTION:\nIs this email spam?\n\nReply yes or no.",
	"東京の天気: 晴れ、最高気温 12 度、風が強い。\n\n\nQUESTION:\nHow warm is it?\n\nOptions:\nA cold\nB mild\nC hot\n\nReply with the option code only.",
}

func d1Rows(t *testing.T, m *LFM3, tok *tokenizer.Tokenizer, text string) []float32 {
	t.Helper()
	ids := tok.Encode("<|startoftext|><|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think></think>")
	var x []float32
	for _, id := range ids {
		r, err := m.TokenRow(id)
		if err != nil {
			t.Fatal(err)
		}
		x = append(x, r...)
	}
	return x
}

// headLogits is h times every row of the output layer.
func headLogits(t *testing.T, m *LFM3, h []float32) []float32 {
	t.Helper()
	out := make([]float32, m.Cfg.Vocab)
	for v := range out {
		r, err := m.HeadRow(int32(v))
		if err != nil {
			t.Fatal(err)
		}
		var s float64
		for j, x := range r {
			s += float64(x) * float64(h[j])
		}
		out[v] = float32(s)
	}
	return out
}

// TestD1Decide reads d1Prompts as d1 decides on HTP0 and against BONSAIAI_TEST_D1_REF (a BF16
// GGUF of the same model) on the CPU device: the final hidden state's relative error and the KL
// of the next token's distribution (what the labels' rows read).
func TestD1Decide(t *testing.T) {
	hm, tok := openKind(t, "D1", "", "", 1024, openD1)
	h := hm.(*LFM3)
	ref := os.Getenv("BONSAIAI_TEST_D1_REF")
	var r *LFM3
	if ref != "" {
		rm, _ := openKind(t, "D1", "CPU", ref, 1024, openD1)
		r = rm.(*LFM3)
	}
	for _, p := range d1Prompts {
		x := d1Rows(t, h, tok, p)
		t0 := time.Now()
		a, err := h.Decide(x)
		if err != nil {
			t.Fatal(err)
		}
		dt := time.Since(t0)
		if r == nil {
			t.Logf("%d rows in %v", len(x)/h.Cfg.Hidden, dt)
			continue
		}
		b, err := r.Decide(d1Rows(t, r, tok, p))
		if err != nil {
			t.Fatal(err)
		}
		var num, den float64
		for i := range a {
			d := float64(a[i] - b[i])
			num += d * d
			den += float64(b[i]) * float64(b[i])
		}
		la, lb := headLogits(t, h, a), headLogits(t, r, b)
		t.Logf("%d rows in %v: hidden relative error %.4f, KL %.4f, top-1 %q / %q", len(x)/h.Cfg.Hidden, dt,
			math.Sqrt(num/den), klDiv(lb, la), tok.Decode([]int32{argmax(la)}, false), tok.Decode([]int32{argmax(lb)}, false))
	}
}
