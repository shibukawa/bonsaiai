package chat

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/chatwire"
)

// fakeF35 is a model of the overlays' interface whose logits pick token+1, and whose checks or
// steps give NaN where asked.
type fakeF35 struct {
	pos               int
	nanCheck, nanStep bool
	checked           []int32
	commits, discards int
	steps             []int32
}

const fakeVocab = 16

func (f *fakeF35) logits(tok int32, nan bool) []float32 {
	l := make([]float32, fakeVocab)
	if nan {
		for i := range l {
			l[i] = float32(math.NaN())
		}
		return l
	}
	l[(int(tok)+1)%fakeVocab] = 1
	return l
}

func (f *fakeF35) Pos() int { return f.pos }
func (f *fakeF35) Reset()   { f.pos = 0 }
func (f *fakeF35) Step(_ context.Context, t int32) ([]float32, error) {
	f.steps = append(f.steps, t)
	f.pos++
	return f.logits(t, f.nanStep), nil
}
func (f *fakeF35) Prompt(_ context.Context, ts []int32) ([]float32, error) {
	f.pos += len(ts)
	return f.logits(ts[len(ts)-1], f.nanStep), nil
}
func (f *fakeF35) PromptRows() int                           { return 1 }
func (f *fakeF35) VocabSize() int                            { return fakeVocab }
func (f *fakeF35) RowBytes() int                             { return 0 }
func (f *fakeF35) ExportRows(int, int) ([]byte, error)       { return nil, nil }
func (f *fakeF35) ImportRows(int, []byte) error              { return nil }
func (f *fakeF35) State() ([]byte, error)                    { return nil, nil }
func (f *fakeF35) SetState(int, []byte) error                { return nil }
func (f *fakeF35) CanCheck() bool                            { return true }
func (f *fakeF35) CheckRows() int                            { return 8 }
func (f *fakeF35) Check(_ context.Context, ts []int32) error { f.checked = ts; return nil }
func (f *fakeF35) CheckRow(i int) []float32                  { return f.logits(f.checked[i], f.nanCheck) }
func (f *fakeF35) Commit(n int) error                        { f.commits++; f.pos += n; return nil }
func (f *fakeF35) Discard() error                            { f.discards++; return nil }
func (f *fakeF35) CanDraft() bool                            { return false }
func (f *fakeF35) Draft(context.Context, int32) ([]int32, error) {
	return nil, errors.New("no drafter")
}

// acceptAll keeps the drafts the rows agree with (greedy), as the engine's accept does.
func acceptAll(toks []int32) func(row func(i int) []float32) int {
	return func(row func(i int) []float32) int {
		n := 1
		for n < len(toks) {
			r := row(n - 1)
			best := 0
			for i := range r {
				if r[i] > r[best] {
					best = i
				}
			}
			if int32(best) != toks[n] {
				break
			}
			n++
		}
		return n
	}
}

// A check whose rows are numbers is committed; one whose rows are not is discarded and its tokens
// run as decode steps; a step whose logits are not numbers is ErrState.
func TestFLMCheckNotNumbers(t *testing.T) {
	toks := []int32{3, 4, 5, 9}
	f := &fakeF35{}
	s := &flmSession{m: f, context: 100}
	if _, kept, err := s.SpeculateTokens(toks, acceptAll(toks)); err != nil || kept != 3 || f.commits != 1 || len(f.steps) != 0 {
		t.Fatalf("a good check: kept %d, %v, commits %d, steps %v", kept, err, f.commits, f.steps)
	}

	f = &fakeF35{nanCheck: true}
	s = &flmSession{m: f, context: 100}
	l, kept, err := s.SpeculateTokens(toks, acceptAll(toks))
	if err != nil || kept != 3 || f.commits != 0 || f.discards != 1 || len(f.steps) != 3 || s.badChecks != 1 {
		t.Fatalf("a NaN check: kept %d, %v, commits %d, discards %d, steps %v", kept, err, f.commits, f.discards, f.steps)
	}
	if notNumbers(l) {
		t.Error("the steps' logits are not numbers")
	}

	f = &fakeF35{nanCheck: true, nanStep: true}
	s = &flmSession{m: f, context: 100}
	if _, _, err := s.SpeculateTokens(toks, acceptAll(toks)); !errors.Is(err, chatwire.ErrState) {
		t.Errorf("NaN steps after a NaN check: %v, want ErrState", err)
	}
	if _, err := s.StepTokens([]int32{1}); !errors.Is(err, chatwire.ErrState) {
		t.Errorf("a NaN step: %v, want ErrState", err)
	}
}
