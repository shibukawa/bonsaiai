package ggmldec

import (
	"context"
	"encoding/binary"
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/ggml"
)

// The sequence's state for the chat engine (chat's flmLM): the attention layers' keys and values
// by position (rows); the Gated DeltaNet layers' windows and recurrent states, the n-gram
// embedding's window and the tokens before the next position (state).

// Step reads one token after the sequence and returns the logits after it.
func (m *Qwen4) Step(_ context.Context, tok int32) ([]float32, error) {
	return m.Forward([]int32{tok}, false)
}

// Prompt reads tokens after the sequence (in micro-batches) and returns the logits after the last.
func (m *Qwen4) Prompt(_ context.Context, toks []int32) ([]float32, error) {
	return m.Forward(toks, false)
}

// PromptRows is the most tokens a call takes (Forward splits them in micro-batches itself).
func (m *Qwen4) PromptRows() int { return 4 * UBatch }

// VocabSize is the logits' length.
func (m *Qwen4) VocabSize() int { return m.Cfg.Vocab }

// Context is the positions the cache holds.
func (m *Qwen4) Context() int { return m.ctx }

// HasMTP: the multi-token prediction layer is not run.
func (m *Qwen4) HasMTP() bool { return false }

// CanDraft: no drafter of its own.
func (m *Qwen4) CanDraft() bool { return false }

// Draft guesses no drafts.
func (m *Qwen4) Draft(context.Context, int32) ([]int32, error) { return nil, nil }

// CanCheck: no checks of drafts (a check's rows would have to be replayed through the n-gram
// embedding's window and the Gated DeltaNet layers).
func (m *Qwen4) CanCheck() bool { return false }

// CheckRows is the most tokens a check reads (none).
func (m *Qwen4) CheckRows() int { return 0 }

// Check is not supported (CanCheck).
func (m *Qwen4) Check(context.Context, []int32) error { return errNoDrafter }

// CheckRow is not supported (CanCheck).
func (m *Qwen4) CheckRow(int) []float32 { return nil }

// Commit is not supported (CanCheck).
func (m *Qwen4) Commit(int) error { return errNoDrafter }

func (m *Qwen4) kvRow() int { return int(m.l.RowSize(ggml.F16, int64(m.Cfg.HeadDim*m.Cfg.KVHeads))) }

// RowBytes is a position's keys and values: each attention layer's K then V, in f16.
func (m *Qwen4) RowBytes() int { return 2 * len(m.kc) * m.kvRow() }

// ExportRows copies positions [from, to) of the caches.
func (m *Qwen4) ExportRows(from, to int) ([]byte, error) {
	if from < 0 || to > m.pos || from > to {
		return nil, fmt.Errorf("ggmldec: rows %d to %d of %d", from, to, m.pos)
	}
	n, kr, rb := to-from, m.kvRow(), m.RowBytes()
	out := make([]byte, n*rb)
	buf := make([]byte, n*kr)
	for li, il := range sortedKeys(m.kc) {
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
func (m *Qwen4) ImportRows(from int, rows []byte) error {
	rb, kr := m.RowBytes(), m.kvRow()
	if len(rows)%rb != 0 || from < 0 || from+len(rows)/rb > m.ctx {
		return fmt.Errorf("ggmldec: %d bytes of rows at %d", len(rows), from)
	}
	n := len(rows) / rb
	buf := make([]byte, n*kr)
	for li, il := range sortedKeys(m.kc) {
		for j, t := range []ggml.Tensor{m.kc[il], m.vc[il]} {
			for p := range n {
				copy(buf[p*kr:(p+1)*kr], rows[p*rb+(2*li+j)*kr:])
			}
			ggml.SetAt(m.l, t, uintptr(from*kr), buf)
		}
	}
	return nil
}

// stateTensors are the state's tensors in State's order.
func (m *Qwen4) stateTensors() []ggml.Tensor {
	var ts []ggml.Tensor
	for _, il := range sortedKeys(m.conv) {
		ts = append(ts, m.conv[il], m.ssm[il])
	}
	if m.pleWin != nil {
		ts = append(ts, m.pleWin)
	}
	return ts
}

func (m *Qwen4) stateBytes() int {
	n := 4 * len(m.prev)
	for _, t := range m.stateTensors() {
		n += int(t.Ne[0]*t.Ne[1]) * 4
	}
	return n
}

// State copies the windows, the recurrent states and the tokens before the next position.
func (m *Qwen4) State() ([]byte, error) {
	out := make([]byte, 0, m.stateBytes())
	for _, t := range m.stateTensors() {
		b := make([]byte, t.Ne[0]*t.Ne[1]*4)
		ggml.Get(m.l, t, b)
		out = append(out, b...)
	}
	for _, p := range m.prev {
		out = binary.LittleEndian.AppendUint32(out, uint32(p))
	}
	return out, nil
}

// SetState puts back State's bytes as the state after pos positions.
func (m *Qwen4) SetState(pos int, st []byte) error {
	if len(st) != m.stateBytes() || pos < 0 || pos > m.ctx {
		return fmt.Errorf("ggmldec: %d bytes of state for position %d", len(st), pos)
	}
	off := 0
	for _, t := range m.stateTensors() {
		n := int(t.Ne[0]*t.Ne[1]) * 4
		ggml.Set(m.l, t, st[off:off+n])
		off += n
	}
	for i := range m.prev {
		m.prev[i] = int32(binary.LittleEndian.Uint32(st[off:]))
		off += 4
	}
	m.pos = pos
	return nil
}
