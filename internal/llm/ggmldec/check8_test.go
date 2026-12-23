package ggmldec

import (
	"context"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

type checker interface {
	testLM
	CheckRows() int
	Check(context.Context, []int32) error
	CheckRow(int) []float32
	Commit(int) error
}

// checkRowsAgainstSteps steps rows greedy tokens after a prompt, then reads the prompt again and
// checks those tokens with a wrong one at row keep in one call: the rows up to it agree with
// stepping, and after a commit of keep the next step does too.
func checkRowsAgainstSteps(t *testing.T, m checker, tok *tokenizer.Tokenizer, chat string, rows, keep int) {
	t.Helper()
	if m.CheckRows() < rows {
		t.Skipf("checks of %d rows (BONSAIAI_DEV=ggml.checkrows=%d)", m.CheckRows(), rows)
	}
	prompt := tok.Encode(chat)
	var ref [][]float32
	var toks []int32
	lg, err := m.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	next := argmax(lg)
	for range rows + 1 {
		toks = append(toks, next)
		l, err := m.Forward([]int32{next}, false)
		if err != nil {
			t.Fatal(err)
		}
		ref = append(ref, append([]float32(nil), l...))
		next = argmax(l)
	}
	m.Reset()
	if _, err := m.Forward(prompt, false); err != nil {
		t.Fatal(err)
	}
	drafts := append([]int32(nil), toks[:rows]...)
	drafts[keep] = 0
	if err := m.Check(context.Background(), drafts); err != nil {
		t.Fatal(err)
	}
	for i := range keep {
		k := klDiv(ref[i], m.CheckRow(i))
		t.Logf("check row %d: KL against stepping %.5f, argmax %d / %d", i, k, argmax(m.CheckRow(i)), argmax(ref[i]))
		if argmax(m.CheckRow(i)) != argmax(ref[i]) || k > 0.05 {
			t.Errorf("check row %d differs from stepping (KL %.4f)", i, k)
		}
	}
	if err := m.Commit(keep); err != nil {
		t.Fatal(err)
	}
	l, err := m.Forward([]int32{toks[keep]}, false)
	if err != nil {
		t.Fatal(err)
	}
	k := klDiv(ref[keep], l)
	t.Logf("the step after a commit of %d: KL against stepping %.5f", keep, k)
	if argmax(l) != argmax(ref[keep]) || k > 0.05 {
		t.Errorf("the step after a commit of %d differs (KL %.4f)", keep, k)
	}
}

func TestLFM3Check8(t *testing.T) {
	m, tok := openLFM3(t, "", 1024)
	checkRowsAgainstSteps(t, m, tok, lfm3Chat, 8, 5)
}

func TestGemma4Check8(t *testing.T) {
	m, tok := gemma4(t, "", 1024)
	c, ok := m.(checker)
	if !ok {
		t.Fatal("Gemma 4 does not check drafts")
	}
	checkRowsAgainstSteps(t, c, tok, gemma4Chat, 8, 5)
}

func TestQ35Check8(t *testing.T) {
	m, tok := openTest(t, 1024)
	checkRowsAgainstSteps(t, m, tok, q35Chat, 8, 5)
}

// q35Chat is FrogNano's chat template's prompt of a message, thinking off.
const q35Chat = "<|im_start|>user\nWrite a Go function that returns the n-th Fibonacci number, iteratively.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

// The checks of 32 rows (chat's draftGrow after a check that kept all), a wrong draft at row 20.
func TestLFM3Check32(t *testing.T) {
	m, tok := openLFM3(t, "", 1024)
	checkRowsAgainstSteps(t, m, tok, lfm3Chat, 32, 20)
}

func TestGemma4Check32(t *testing.T) {
	m, tok := gemma4(t, "", 1024)
	c, ok := m.(checker)
	if !ok {
		t.Fatal("Gemma 4 does not check drafts")
	}
	checkRowsAgainstSteps(t, c, tok, gemma4Chat, 32, 20)
}

func TestQ35Check32(t *testing.T) {
	m, tok := openTest(t, 1024)
	checkRowsAgainstSteps(t, m, tok, q35Chat, 32, 20)
}
