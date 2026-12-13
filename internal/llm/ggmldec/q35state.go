package ggmldec

import (
	"context"
	"errors"
	"fmt"
	"sort"

	"github.com/shibukawa/bonsaiai/internal/ggml"
)

// The sequence's state for the chat engine (chat's flmLM): the attention layers' keys and values
// by position (rows), the Gated DeltaNet layers' windows and recurrent states after the
// positions run (state).

// Step reads one token after the sequence and returns the logits after it.
func (m *Q35) Step(_ context.Context, tok int32) ([]float32, error) {
	return m.Forward([]int32{tok}, false)
}

// Prompt reads tokens after the sequence (in micro-batches) and returns the logits after the last.
func (m *Q35) Prompt(_ context.Context, toks []int32) ([]float32, error) {
	return m.Forward(toks, false)
}

// PromptRows is the most tokens a call takes (Forward splits them in micro-batches itself).
func (m *Q35) PromptRows() int { return 4 * UBatch }

// VocabSize is the logits' length.
func (m *Q35) VocabSize() int { return m.Cfg.Vocab }

// Context is the positions the cache holds.
func (m *Q35) Context() int { return m.ctx }

func (m *Q35) attnLayers() []int {
	var ls []int
	for il := range m.kc {
		ls = append(ls, il)
	}
	sort.Ints(ls)
	return ls
}

func (m *Q35) kvRow() int { return int(m.l.RowSize(ggml.F16, int64(m.Cfg.HeadDim*m.Cfg.KVHeads))) }

// RowBytes is a position's keys and values: each attention layer's K then V, in f16.
func (m *Q35) RowBytes() int { return 2 * len(m.kc) * m.kvRow() }

// ExportRows copies positions [from, to) of the caches.
func (m *Q35) ExportRows(from, to int) ([]byte, error) {
	if from < 0 || to > m.pos || from > to {
		return nil, fmt.Errorf("ggmldec: rows %d to %d of %d", from, to, m.pos)
	}
	n, kr, rb := to-from, m.kvRow(), m.RowBytes()
	out := make([]byte, n*rb)
	buf := make([]byte, n*kr)
	for li, il := range m.attnLayers() {
		for j, t := range []ggml.Tensor{m.kc[il], m.vc[il]} {
			ggml.GetAt(m.l, t, uintptr(from*kr), buf)
			for p := range n {
				copy(out[p*rb+(2*li+j)*kr:], buf[p*kr:(p+1)*kr])
			}
		}
	}
	return out, nil
}

// ImportRows writes rows (ExportRows's) at positions from on.
func (m *Q35) ImportRows(from int, rows []byte) error {
	rb, kr := m.RowBytes(), m.kvRow()
	if len(rows)%rb != 0 || from < 0 || from+len(rows)/rb > m.ctx {
		return fmt.Errorf("ggmldec: %d bytes of rows at %d", len(rows), from)
	}
	n := len(rows) / rb
	buf := make([]byte, n*kr)
	for li, il := range m.attnLayers() {
		for j, t := range []ggml.Tensor{m.kc[il], m.vc[il]} {
			for p := range n {
				copy(buf[p*kr:(p+1)*kr], rows[p*rb+(2*li+j)*kr:])
			}
			ggml.SetAt(m.l, t, uintptr(from*kr), buf)
		}
	}
	return nil
}

func (m *Q35) recurrentLayers() []int {
	var ls []int
	for il := range m.conv {
		ls = append(ls, il)
	}
	sort.Ints(ls)
	return ls
}

func (m *Q35) stateBytes() int {
	n := 0
	for _, il := range m.recurrentLayers() {
		n += int(m.conv[il].Ne[0]+m.ssm[il].Ne[0]) * 4
	}
	return n
}

// State copies the windows and recurrent states (about 50 MB for FrogNano).
func (m *Q35) State() ([]byte, error) {
	out := make([]byte, 0, m.stateBytes())
	for _, il := range m.recurrentLayers() {
		for _, t := range []ggml.Tensor{m.conv[il], m.ssm[il]} {
			b := make([]byte, t.Ne[0]*4)
			ggml.Get(m.l, t, b)
			out = append(out, b...)
		}
	}
	return out, nil
}

// SetState puts back State's bytes as the state after pos positions.
func (m *Q35) SetState(pos int, st []byte) error {
	if len(st) != m.stateBytes() || pos < 0 || pos > m.ctx {
		return fmt.Errorf("ggmldec: %d bytes of state for position %d", len(st), pos)
	}
	off := 0
	for _, il := range m.recurrentLayers() {
		for _, t := range []ggml.Tensor{m.conv[il], m.ssm[il]} {
			n := int(t.Ne[0]) * 4
			ggml.Set(m.l, t, st[off:off+n])
			off += n
		}
	}
	m.pos = pos
	return nil
}

var errNoCheck = errors.New("ggmldec: no check of drafts yet")

// The check of drafts (M2c) and a drafter: none yet.
func (m *Q35) CanCheck() bool                                { return false }
func (m *Q35) CheckRows() int                                { return 1 }
func (m *Q35) Check(context.Context, []int32) error          { return errNoCheck }
func (m *Q35) CheckRow(int) []float32                        { return nil }
func (m *Q35) Commit(int) error                              { return errNoCheck }
func (m *Q35) CanDraft() bool                                { return false }
func (m *Q35) Draft(context.Context, int32) ([]int32, error) { return nil, errNoCheck }
