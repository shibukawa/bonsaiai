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

func (m *Qwen4) kvRow() int { return int(m.l.RowSize(ggml.F16, int64(m.Cfg.HeadDim*m.Cfg.KVHeads))) }

func (m *Qwen4) idxRow() int { return int(m.l.RowSize(ggml.F16, int64(m.Cfg.IdxDim))) }

// rowPart is a cache a position's row is in, and the row's bytes.
type rowPart struct {
	t    ggml.Tensor
	size int
}

// rowParts are a position's parts of the caches, in RowBytes's order: each attention layer's K,
// V and the indexer's raw key.
func (m *Qwen4) rowParts() []rowPart {
	var ps []rowPart
	for _, il := range m.attnLayers() {
		ps = append(ps, rowPart{m.kc[il], m.kvRow()}, rowPart{m.vc[il], m.kvRow()}, rowPart{m.kidx[il], m.idxRow()})
	}
	return ps
}

// RowBytes is a position's keys and values: each attention layer's K, V and the indexer's raw
// key, in f16.
func (m *Qwen4) RowBytes() int {
	n := 0
	for _, p := range m.rowParts() {
		n += p.size
	}
	return n
}

// ExportRows copies positions [from, to) of the caches.
func (m *Qwen4) ExportRows(from, to int) ([]byte, error) {
	if from < 0 || to > m.pos || from > to {
		return nil, fmt.Errorf("ggmldec: rows %d to %d of %d", from, to, m.pos)
	}
	n, rb := to-from, m.RowBytes()
	out := make([]byte, n*rb)
	off := 0
	for _, pt := range m.rowParts() {
		buf := make([]byte, n*pt.size)
		ggml.GetAt(m.l, pt.t, uintptr(from*pt.size), buf)
		for p := range n {
			copy(out[p*rb+off:], buf[p*pt.size:(p+1)*pt.size])
		}
		off += pt.size
	}
	return out, nil
}

// ImportRows writes rows (ExportRows's) at positions from on.
func (m *Qwen4) ImportRows(from int, rows []byte) error {
	rb := m.RowBytes()
	if len(rows)%rb != 0 || from < 0 || from+len(rows)/rb > m.ctx {
		return fmt.Errorf("ggmldec: %d bytes of rows at %d", len(rows), from)
	}
	n := len(rows) / rb
	off := 0
	for _, pt := range m.rowParts() {
		buf := make([]byte, n*pt.size)
		for p := range n {
			copy(buf[p*pt.size:(p+1)*pt.size], rows[p*rb+off:])
		}
		ggml.SetAt(m.l, pt.t, uintptr(from*pt.size), buf)
		off += pt.size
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
	m.mtp.forget(pos)
	return nil
}

// attnLayers are the trunk's attention layers (the MTP layer's cache is not the sequence's rows).
func (m *Qwen4) attnLayers() []int {
	var ls []int
	for _, il := range sortedKeys(m.kc) {
		if il < m.Cfg.Layers {
			ls = append(ls, il)
		}
	}
	return ls
}
