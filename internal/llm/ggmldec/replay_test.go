package ggmldec

import (
	"context"
	"fmt"
	"hash/fnv"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// lookupDrafts is chat.LookupDraft: the tokens that followed the latest earlier occurrence of
// seq's last 4 down to 1 tokens, up to k.
func lookupDrafts(seq []int32, k int) []int32 {
	for n := 4; n >= 1; n-- {
		if len(seq) <= n {
			continue
		}
		key := seq[len(seq)-n:]
	next:
		for i := len(seq) - n - 1; i >= 0; i-- {
			for j := range n {
				if seq[i+j] != key[j] {
					continue next
				}
			}
			return seq[i+n : min(i+n+k, len(seq))]
		}
	}
	return nil
}

// lookupReplay answers BONSAIAI_TEST_REPLAY_PROMPT's text (in the chat format chat, with %s for
// it) greedily a token a step, then generates that answer again as the chat does with the
// prompt's drafts: each call checks the next token and up to CheckRows-1 lookup drafts, keeps
// those the answer has, and commits. The answer is the same in every run (steps of one row),
// so runs with other BONSAIAI_DEV=ggml.checkrows or ggml.f16rows time the same work.
func lookupReplay(t *testing.T, m checker, tok *tokenizer.Tokenizer, chat string, n int) {
	t.Helper()
	path := os.Getenv("BONSAIAI_TEST_REPLAY_PROMPT")
	if path == "" {
		t.Skip("BONSAIAI_TEST_REPLAY_PROMPT not set")
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	prompt := tok.Encode(strings.Replace(chat, "%s", strings.TrimSpace(string(b)), 1))
	lg, err := m.Forward(prompt, false)
	if err != nil {
		t.Fatal(err)
	}
	first := argmax(lg)
	answer := []int32{first}
	t0 := time.Now()
	for len(answer) < n {
		l, err := m.Forward(answer[len(answer)-1:], false)
		if err != nil {
			t.Fatal(err)
		}
		answer = append(answer, argmax(l))
	}
	stepTime := time.Since(t0)
	h := fnv.New32a()
	for _, x := range answer {
		h.Write([]byte{byte(x), byte(x >> 8), byte(x >> 16)})
	}

	m.Reset()
	if _, err := m.Forward(prompt, false); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	seq := append(append([]int32(nil), prompt...), first)
	done, calls, drafted, kept := 1, 0, 0, 0
	// BONSAIAI_TEST_REPLAY_GROW=R: the drafts' length as the chat's draftGrow, from R rows, doubled
	// after a check that kept all, back to R after one that did not
	lo := envInt("BONSAIAI_TEST_REPLAY_GROW", 0) - 1
	most := m.CheckRows() - 1
	if lo > 0 {
		most = min(lo, most)
	}
	// BONSAIAI_TEST_REPLAY_TRACE=FILE: a line a call, "ROWS KEPT" (a step: 1 1), for a cost model
	var trace *os.File
	if p := os.Getenv("BONSAIAI_TEST_REPLAY_TRACE"); p != "" {
		if trace, err = os.Create(p); err != nil {
			t.Fatal(err)
		}
		defer trace.Close()
	}
	t0 = time.Now()
	for done < n {
		drafts := lookupDrafts(seq, most)
		if len(drafts) > n-done-1 {
			drafts = drafts[:n-done-1]
		}
		toks := append([]int32{answer[done-1]}, drafts...)
		calls++
		if len(toks) == 1 {
			if _, err := m.Forward(toks, false); err != nil {
				t.Fatal(err)
			}
			seq = append(seq, answer[done])
			done++
			if trace != nil {
				fmt.Fprintln(trace, 1, 1)
			}
			continue
		}
		if err := m.Check(ctx, toks); err != nil {
			t.Fatal(err)
		}
		a := 0
		for a < len(drafts) && drafts[a] == answer[done+a] {
			a++
		}
		if err := m.Commit(a + 1); err != nil {
			t.Fatal(err)
		}
		drafted += len(drafts)
		kept += a
		if trace != nil {
			fmt.Fprintln(trace, len(toks), a+1)
		}
		if lo > 0 {
			if a < len(drafts) {
				most = min(lo, m.CheckRows()-1)
			} else if len(drafts) >= most {
				// BONSAIAI_TEST_REPLAY_JUMP=1: straight to the most rows
				most = min(2*(most+1)-1, m.CheckRows()-1)
				if os.Getenv("BONSAIAI_TEST_REPLAY_JUMP") != "" {
					most = m.CheckRows() - 1
				}
			}
		}
		seq = append(seq, answer[done:done+a+1]...)
		done += a + 1
	}
	d := time.Since(t0)
	t.Logf("answer %08x: %d tokens stepped at %.1f tokens/s; with the prompt's drafts (checks of up to %d) %.1f tokens/s, %d calls, %d of %d drafts kept, %.2f tokens a call",
		h.Sum32(), n, float64(n)/stepTime.Seconds(), m.CheckRows(), float64(n-1)/d.Seconds(), calls, kept, drafted, float64(n-1)/float64(calls))
}

func TestLFM3LookupReplay(t *testing.T) {
	m, tok := openLFM3(t, "", 8192)
	lookupReplay(t, m, tok, "<|startoftext|><|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think></think>", 400)
}

func TestGemma4LookupReplay(t *testing.T) {
	m, tok := gemma4(t, "", 8192)
	c, ok := m.(checker)
	if !ok {
		t.Fatal("Gemma 4 does not check drafts")
	}
	lookupReplay(t, c, tok, "<bos><|turn>user\n%s<turn|>\n<|turn>model\n", 400)
}

func TestQ35LookupReplay(t *testing.T) {
	m, tok := openTest(t, 4096)
	lookupReplay(t, m, tok, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", 400)
}
