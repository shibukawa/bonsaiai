package decode

import (
	"slices"
	"testing"

	bonsaiai "github.com/shibukawa/bonsaiai"
)

// tailProgram is a program of 2 tokens a step that gives one row's logits (last picks it) and its
// hidden state h, with a cache of 8 positions: the logits after a token x are x, x+1, x+2 and
// x+3, its h is x, 2x and 3x. runs and tails count its calls.
func tailProgram(runs, tails *int, tail bool) Program {
	const q, cache, vocab, width = 2, 8, 4, 3
	p := Program{
		In: map[string][]byte{"x": make([]byte, 2*q), "last": make([]byte, 2*q),
			"kv_k_0": make([]byte, 2*cache), "kv_v_0": make([]byte, 2*cache)},
		InShape: map[string][]int{"x": {1, q, 1}, "last": {1, 1, q}, "kv_k_0": {1, 1, cache, 1}, "kv_v_0": {1, 1, cache, 1}},
		Out: map[string][]byte{"y": make([]byte, 2*vocab), "h": make([]byte, 2*width),
			"kv_k_0_new": make([]byte, 2*q), "kv_v_0_new": make([]byte, 2*q)},
		OutShape: map[string][]int{"y": {1, 1, vocab}, "h": {1, 1, width}, "kv_k_0_new": {1, 1, q, 1}, "kv_v_0_new": {1, 1, q, 1}},
	}
	x := make([]float32, q)
	head := func() {
		last := make([]float32, q)
		bonsaiai.DecodeF16(last, p.In["last"])
		var v float32
		for i, l := range last {
			v += l * x[i]
		}
		bonsaiai.EncodeF16(p.Out["y"], []float32{v, v + 1, v + 2, v + 3})
		bonsaiai.EncodeF16(p.Out["h"], []float32{v, 2 * v, 3 * v})
	}
	p.Run = func() error {
		*runs++
		bonsaiai.DecodeF16(x, p.In["x"])
		bonsaiai.EncodeF16(p.Out["kv_k_0_new"], x)
		bonsaiai.EncodeF16(p.Out["kv_v_0_new"], x)
		head()
		return nil
	}
	if tail {
		p.RunTail = func() error {
			*tails++
			head()
			return nil
		}
	}
	return p
}

// A program that gives a row's logits at a time checks drafts a row at a time: the first row's
// from the step, the next's from its last part run again when it is asked for, the hidden
// states of the rows kept, and the cache's rows of those alone.
func TestSpeculateTail(t *testing.T) {
	var runs, tails int
	s, err := New(tailProgram(&runs, &tails, true), fakeModel{})
	if err != nil {
		t.Fatal(err)
	}
	rows := func(toks ...float32) [][]float32 {
		var out [][]float32
		for _, v := range toks {
			out = append(out, []float32{v})
		}
		return out
	}
	// the draft kept: both rows read, one more call of the last part
	var seen [][]float32
	logits, kept, err := s.Speculate(rows(5, 7), func(row func(int) []float32) int {
		seen = append(seen, row(0), row(1), row(0))
		return 2
	})
	if err != nil {
		t.Fatal(err)
	}
	if kept != 2 || !slices.Equal(logits, []float32{7, 8, 9, 10}) || runs != 1 || tails != 1 {
		t.Errorf("kept %d, logits %v, %d runs and %d of the last part; want 2, those after 7, 1 and 1", kept, logits, runs, tails)
	}
	if !slices.Equal(seen[0], []float32{5, 6, 7, 8}) || !slices.Equal(seen[1], []float32{7, 8, 9, 10}) || !slices.Equal(seen[2], seen[0]) {
		t.Errorf("the rows read: %v", seen)
	}
	if h := s.HiddenRows(); len(h) != 2 || !slices.Equal(h[0], []float32{5, 10, 15}) || !slices.Equal(h[1], []float32{7, 14, 21}) {
		t.Errorf("the hidden states %v, want those of 5 and 7", h)
	}
	if !slices.Equal(s.Hidden(), []float32{7, 14, 21}) || s.Pos() != 2 {
		t.Errorf("the last hidden state %v at %d", s.Hidden(), s.Pos())
	}
	// the draft refused: the first row alone, the last part not run again, one token kept
	logits, kept, err = s.Speculate(rows(3, 9), func(row func(int) []float32) int {
		row(0)
		return 1
	})
	if err != nil {
		t.Fatal(err)
	}
	if kept != 1 || !slices.Equal(logits, []float32{3, 4, 5, 6}) || runs != 2 || tails != 1 || s.Pos() != 3 {
		t.Errorf("kept %d, logits %v, %d runs and %d of the last part, at %d; want 1, those after 3, 2 and 1, at 3", kept, logits, runs, tails, s.Pos())
	}
	if h := s.HiddenRows(); len(h) != 1 || !slices.Equal(h[0], []float32{3, 6, 9}) {
		t.Errorf("the hidden states %v, want that of 3", h)
	}
	// the cache holds the kept tokens' rows
	k := make([]float32, 8)
	bonsaiai.DecodeF16(k, s.progs[0].p.In["kv_k_0"])
	if !slices.Equal(k[:4], []float32{5, 7, 3, 0}) {
		t.Errorf("the cache's keys %v, want 5, 7 and 3", k[:4])
	}
	// a step of two tokens gives the logits after the last, a step of one its own
	if logits, err = s.Step(rows(2, 4)); err != nil || !slices.Equal(logits, []float32{4, 5, 6, 7}) {
		t.Errorf("a step of 2 and 4: %v %v", logits, err)
	}
	if logits, err = s.Step(rows(6)); err != nil || !slices.Equal(logits, []float32{6, 7, 8, 9}) {
		t.Errorf("a step of 6: %v %v", logits, err)
	}
	if tails != 1 {
		t.Errorf("the steps ran the last part again (%d)", tails)
	}
	// without a last part to run again, such a program checks no drafts
	s2, err := New(tailProgram(&runs, &tails, false), fakeModel{})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := s2.Speculate(rows(1, 2), func(func(int) []float32) int { return 1 }); err == nil {
		t.Error("a program of one row's logits checked a draft without running its last part again")
	}
}
