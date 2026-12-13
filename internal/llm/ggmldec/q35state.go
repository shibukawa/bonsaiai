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

// CheckRowsN is the tokens a check of drafts reads: the next token and 3 drafts (the QNN path's
// draft 4).
const CheckRowsN = 4

// checked is a check of drafts in flight: where it started, its tokens and every row's logits.
type checked struct {
	pos    int
	toks   []int32
	logits []float32
}

var errNoDrafter = errors.New("ggmldec: no drafter")

// CanCheck: drafts are checked in one call of up to CheckRowsN rows.
func (m *Q35) CanCheck() bool { return true }

// CheckRows is the most tokens a check reads.
func (m *Q35) CheckRows() int { return CheckRowsN }

// Check reads toks (the next token, then drafts) in one call and keeps every row's logits; the
// windows and states before them are copied aside on the device for Commit.
func (m *Q35) Check(_ context.Context, toks []int32) error {
	for _, il := range m.recurrentLayers() {
		m.l.Copy(m.conv[il], m.bconv[il])
		m.l.Copy(m.ssm[il], m.bssm[il])
	}
	pos := m.pos
	lg, err := m.Forward(toks, true)
	if err != nil {
		return err
	}
	m.check = checked{pos: pos, toks: append([]int32(nil), toks...), logits: lg}
	return nil
}

// CheckRow is the logits after the check's token i.
func (m *Q35) CheckRow(i int) []float32 {
	v := m.Cfg.Vocab
	return m.check.logits[i*v : (i+1)*v]
}

// Commit keeps the check's first n tokens: all, as they are; fewer, the windows and states put
// back and the n read again (the keys and values past them are never read: masked, then
// overwritten).
func (m *Q35) Commit(n int) error {
	c := m.check
	m.check = checked{}
	if n < 1 || n > len(c.toks) {
		return fmt.Errorf("ggmldec: %d of %d checked rows kept", n, len(c.toks))
	}
	if n == len(c.toks) {
		return nil
	}
	for _, il := range m.recurrentLayers() {
		m.l.Copy(m.bconv[il], m.conv[il])
		m.l.Copy(m.bssm[il], m.ssm[il])
	}
	m.pos = c.pos
	_, err := m.Forward(c.toks[:n], false)
	return err
}

// The block drafter: none (the multi-token prediction layer's drafts come in M2c).
func (m *Q35) CanDraft() bool                                { return false }
func (m *Q35) Draft(context.Context, int32) ([]int32, error) { return nil, errNoDrafter }
