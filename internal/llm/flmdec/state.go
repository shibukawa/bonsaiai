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

// ChunkState is State for a prompt's pass of T tokens at once (Model.PromptAt): the same parts,
// a row a token, in order.
type ChunkState interface {
	State
	// NGramRows is NGram of the T tokens from pos (dst T rows of PLEEmbedDim).
	NGramRows(dst []float32, tokens []int32, pos int) error
	// PLEPrev gives the n-gram block's convolution's rows before pos (T0 rows of N D, the oldest
	// first; T0 = (K - 1) dilation) and keeps those the tokens after the pass read: rows is the
	// pass's (T rows of N D).
	PLEPrev(rows []float32, T, pos int) ([]float32, error)
	// LinearChunk is Linear of T rows (y T rows of the projection's row): T rows of the output.
	LinearChunk(i int, y []float32, T, pos int) ([]float32, error)
	// AttendChunk is Attend of T rows, each over the positions up to its own.
	AttendChunk(i int, q, k, v, iq, ik []float32, T, pos int) ([]float32, error)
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

func (s *ownState) NGramRows(dst []float32, tokens []int32, pos int) error {
	P := len(dst) / len(tokens)
	for t, tok := range tokens {
		if err := s.NGram(dst[t*P:(t+1)*P], tok, pos+t); err != nil {
			return err
		}
	}
	return nil
}

func (s *ownState) PLEPrev(rows []float32, T, pos int) ([]float32, error) {
	c := s.m.C
	T0 := (c.PLEConvKernel - 1) * c.NGramSize
	ND := len(rows) / T
	if pos == 0 {
		s.ple = s.ple[:0]
	}
	prev := make([]float32, T0*ND)
	for i, r := range s.ple[max(0, len(s.ple)-T0):] {
		copy(prev[(T0-min(T0, len(s.ple))+i)*ND:], r)
	}
	for t := 0; t < T; t++ {
		s.ple = append(s.ple, append([]float32(nil), rows[t*ND:(t+1)*ND]...))
	}
	if len(s.ple) > T0+1 {
		s.ple = s.ple[len(s.ple)-T0-1:]
	}
	return prev, nil
}

func (s *ownState) LinearChunk(i int, y []float32, T, pos int) ([]float32, error) {
	n := len(y) / T
	var out []float32
	for t := 0; t < T; t++ {
		o, err := s.Linear(i, y[t*n:(t+1)*n], pos+t)
		if err != nil {
			return nil, err
		}
		out = append(out, o...)
	}
	return out, nil
}

func (s *ownState) AttendChunk(i int, q, k, v, iq, ik []float32, T, pos int) ([]float32, error) {
	nq, nk, niq, nik := len(q)/T, len(k)/T, len(iq)/T, len(ik)/T
	var out []float32
	for t := 0; t < T; t++ {
		o, err := s.Attend(i, q[t*nq:(t+1)*nq], append([]float32(nil), k[t*nk:(t+1)*nk]...), append([]float32(nil), v[t*nk:(t+1)*nk]...),
			iq[t*niq:(t+1)*niq], ik[t*nik:(t+1)*nik], pos+t)
		if err != nil {
			return nil, err
		}
		out = append(out, o...)
	}
	return out, nil
}
