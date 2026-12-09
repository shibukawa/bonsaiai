package flmdec

import (
	"fmt"
)

// State is what a decode step reads and writes of the sequence beyond its products: the n-gram
// table's rows, the n-gram block's convolution window, each Gated DeltaNet layer's recurrence and
// each full attention layer's keys and values. Model's own (ownState) keeps them on the host for
// the overlay alone; the chat runtime's IRON model keeps them where its prompt chunks read them
// (internal/llm/iron/flm.go), so a prompt and decode steps take turns on one sequence.
type State interface {
	// NGram writes the n-gram table's rows of the token at pos (the tokens before it the
	// sequence's) into dst (the config's PLEEmbedDim).
	NGram(dst []float32, token int32, pos int) error
	// PLEWindow is the n-gram block's convolution window at pos: its taps' T rows of N D
	// channels, the oldest first, row (the normed gated values of pos) the last; T is (K - 1)
	// dilation + 1, the rows before the sequence zeros.
	PLEWindow(row []float32, pos int) ([]float32, error)
	// Linear runs Gated DeltaNet layer i's host part at pos on its projection's row y (q, k, v
	// | z | a | b in the release's order): the gated norm's output without its weight (value
	// heads dv).
	Linear(i int, y []float32, pos int) ([]float32, error)
	// Attend runs full attention layer i at pos: q (heads hd) and k (kv heads hd) normed and
	// rotated, v, the indexer's queries iq and key ik as projected; each head's output before
	// its gate (heads hd).
	Attend(i int, q, k, v, iq, ik []float32, pos int) ([]float32, error)
	// Reset starts a new sequence.
	Reset()
}

// ownState is State on the host for the overlay alone: the n-gram context, the convolution's
// rows, the recurrences, dense attention over every position (the indexer's budget is not
// reached: its queries and keys are not read).
type ownState struct {
	m    *Model
	ple  [][]float32 // the normed gated values before, the latest last
	gdn  map[int]*gdnHost
	attn map[int]*attnKV
}

type attnKV struct{ keys, vals [][]float32 }

func (s *ownState) NGram(dst []float32, token int32, pos int) error {
	if pos == 0 {
		s.m.ngCtx = s.m.ngram.NGram.NewContext()
	}
	s.m.ngram.Embed(dst, s.m.ngCtx, int64(token), s.m.ngRows)
	return nil
}

func (s *ownState) PLEWindow(row []float32, pos int) ([]float32, error) {
	c := s.m.C
	T := (c.PLEConvKernel-1)*c.NGramSize + 1
	if pos == 0 {
		s.ple = s.ple[:0]
	}
	s.ple = append(s.ple, row)
	if len(s.ple) > T {
		s.ple = s.ple[len(s.ple)-T:]
	}
	w := make([]float32, T*len(row))
	for i, r := range s.ple {
		copy(w[(T-len(s.ple)+i)*len(row):], r)
	}
	return w, nil
}

func (s *ownState) Linear(i int, y []float32, pos int) ([]float32, error) {
	g, ok := s.gdn[i]
	if !ok {
		return nil, fmt.Errorf("flmdec: layer %d is no Gated DeltaNet layer", i)
	}
	if pos == 0 {
		g.reset()
	}
	return g.step(y), nil
}

func (s *ownState) Attend(i int, q, k, v, iq, ik []float32, pos int) ([]float32, error) {
	a, ok := s.attn[i]
	if !ok {
		return nil, fmt.Errorf("flmdec: layer %d is no attention layer", i)
	}
	if pos == 0 {
		a.keys, a.vals = a.keys[:0], a.vals[:0]
	}
	if len(a.keys) != pos {
		return nil, fmt.Errorf("flmdec: attention of layer %d at %d with %d positions kept", i, pos, len(a.keys))
	}
	a.keys, a.vals = append(a.keys, k), append(a.vals, v)
	c := s.m.C
	return denseAttend(q, a.keys, a.vals, c.NumHeads, c.NumKVHeads, c.HeadDim), nil
}

func (s *ownState) Reset() {
	s.ple = s.ple[:0]
	for _, g := range s.gdn {
		g.reset()
	}
	for _, a := range s.attn {
		a.keys, a.vals = a.keys[:0], a.vals[:0]
	}
	s.m.ngCtx = s.m.ngram.NGram.NewContext()
}
