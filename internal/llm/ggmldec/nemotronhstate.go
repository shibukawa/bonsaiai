package ggmldec

import (
	"context"
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/ggml"
)

// The sequence's state for the chat engine (chat's flmLM): the attention layers' keys and values
// by position (rows), the Mamba-2 layers' convolution windows and scan states (state).
//
// Checks of drafts: the next token and up to checkRows-1 drafts (CheckRowsN) read in one call,
// every row's logits kept. The windows and scan states before the check are copied aside on their
// devices, and the check's graph keeps each Mamba-2 layer's rows into its convolution and its dt
// (nhPend), so that a check that keeps fewer rows puts the states back and runs those layers'
// convolutions and scans again for the kept rows alone (replay), not the model. The keys and
// values past the kept rows are never read: masked, then overwritten.

// Step reads one token after the sequence and returns the logits after it.
func (m *NemotronH) Step(_ context.Context, tok int32) ([]float32, error) {
	return m.Forward([]int32{tok}, false)
}

// Prompt reads tokens after the sequence (in micro-batches) and returns the logits after the last.
func (m *NemotronH) Prompt(_ context.Context, toks []int32) ([]float32, error) {
	return m.Forward(toks, false)
}

// PromptRows is the most tokens a call takes (Forward splits them in micro-batches itself).
func (m *NemotronH) PromptRows() int { return 4 * UBatch }

// HasMTP: no multi-token prediction layer.
func (m *NemotronH) HasMTP() bool { return false }

func (m *NemotronH) kvRow() int {
	return int(m.l.RowSize(ggml.F16, int64(m.Cfg.HeadDim*m.Cfg.KVHeads)))
}

// rowParts are a position's parts of the caches, in RowBytes's order: each attention layer's K
// and V.
func (m *NemotronH) rowParts() []rowPart {
	var ps []rowPart
	for _, il := range sortedKeys(m.kc) {
		ps = append(ps, rowPart{m.kc[il], m.kvRow()}, rowPart{m.vc[il], m.kvRow()})
	}
	return ps
}

// RowBytes is a position's keys and values: each attention layer's K and V, in f16.
func (m *NemotronH) RowBytes() int { return 2 * len(m.kc) * m.kvRow() }

// ExportRows copies positions [from, to) of the caches.
func (m *NemotronH) ExportRows(from, to int) ([]byte, error) {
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
func (m *NemotronH) ImportRows(from int, rows []byte) error {
	rb := m.RowBytes()
	if rb == 0 || len(rows)%rb != 0 || from < 0 || from+len(rows)/rb > m.ctx {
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

// stateTensors are the state's tensors in State's order: each Mamba-2 layer's window and scan
// state.
func (m *NemotronH) stateTensors() []ggml.Tensor {
	var ts []ggml.Tensor
	for _, il := range sortedKeys(m.conv) {
		ts = append(ts, m.conv[il], m.ssm[il])
	}
	return ts
}

func (m *NemotronH) stateBytes() int {
	n := 0
	for _, t := range m.stateTensors() {
		n += int(t.Ne[0]) * 4
	}
	return n
}

// State copies the windows and the scan states (2 MiB a Mamba-2 layer, 46 MiB for Cascade 3).
func (m *NemotronH) State() ([]byte, error) {
	out := make([]byte, 0, m.stateBytes())
	for _, t := range m.stateTensors() {
		b := make([]byte, t.Ne[0]*4)
		ggml.Get(m.l, t, b)
		out = append(out, b...)
	}
	return out, nil
}

// SetState puts back State's bytes as the state after pos positions.
func (m *NemotronH) SetState(pos int, st []byte) error {
	if len(st) != m.stateBytes() || pos < 0 || pos > m.ctx {
		return fmt.Errorf("ggmldec: %d bytes of state for position %d", len(st), pos)
	}
	off := 0
	for _, t := range m.stateTensors() {
		n := int(t.Ne[0]) * 4
		ggml.Set(m.l, t, st[off:off+n])
		off += n
	}
	m.pos = pos
	return nil
}

// nhPend are a check's rows into a Mamba-2 layer: its convolution's input [ch] and dt [nh] a row.
type nhPend struct{ xbc, dt ggml.Tensor }

// nhChecked is a check in flight: where it started, its tokens and every row's logits.
type nhChecked struct {
	pos    int
	toks   []int32
	logits []float32
}

// CanCheck: drafts are checked in one call of up to CheckRows rows.
func (m *NemotronH) CanCheck() bool { return true }

// CheckRows is the most tokens a check reads.
func (m *NemotronH) CheckRows() int { return m.checkRows }

// Check reads toks (the next token, then drafts) in one call and keeps every row's logits.
func (m *NemotronH) Check(_ context.Context, toks []int32) error {
	if len(toks) == 0 || len(toks) > m.checkRows {
		return fmt.Errorf("ggmldec: a check of %d rows (1 to %d)", len(toks), m.checkRows)
	}
	for _, il := range sortedKeys(m.conv) {
		m.l.Copy(m.conv[il], m.bconv[il])
		m.l.Copy(m.ssm[il], m.bssm[il])
	}
	pos := m.pos
	lg, err := m.Forward(toks, true)
	if err != nil {
		return err
	}
	m.check = nhChecked{pos: pos, toks: append([]int32(nil), toks...), logits: lg}
	return nil
}

// CheckRow is the logits after the check's token i.
func (m *NemotronH) CheckRow(i int) []float32 {
	v := m.Cfg.Vocab
	return m.check.logits[i*v : (i+1)*v]
}

// Commit keeps the check's first n tokens: all, as they are; fewer, the states put back and the
// kept rows' convolutions and scans run again.
func (m *NemotronH) Commit(n int) error {
	c := m.check
	m.check = nhChecked{}
	if n < 1 || n > len(c.toks) {
		return fmt.Errorf("ggmldec: %d of %d checked rows kept", n, len(c.toks))
	}
	if n == len(c.toks) {
		return nil
	}
	for _, il := range sortedKeys(m.conv) {
		m.l.Copy(m.bconv[il], m.conv[il])
		m.l.Copy(m.bssm[il], m.ssm[il])
	}
	if err := m.replay(n); err != nil {
		return err
	}
	m.pos = c.pos + n
	return nil
}

// replay runs, from the states put back, each Mamba-2 layer's convolution and scan over the
// check's first n rows (nhPend): their windows and states after the kept rows.
func (m *NemotronH) replay(n int) error {
	if m.rlast == nil || m.rlast.key.n != n {
		if m.rlast != nil {
			m.rlast.c.Free()
			m.rlast = nil
		}
		c, err := m.l.NewCtx(64*len(m.pend)+16, 32*len(m.pend)+16)
		if err != nil {
			return err
		}
		g := c.Graph(32*len(m.pend) + 16)
		b := &nhBuilder{m: m, c: c, g: g, n: n}
		ch, nh, k := int64(m.Cfg.ConvChannels()), int64(m.Cfg.SSMHeads), int64(n)
		for _, il := range sortedKeys(m.conv) {
			p := m.pend[il]
			xbc := c.Reshape3D(c.View1D(p.xbc, ch*k, 0), ch, k, 1)
			dt := c.Reshape2D(c.View1D(p.dt, nh*k, 0), nh, k)
			b.convScan(il, xbc, dt, k)
		}
		m.rlast = &nhGraph{key: graphKey{n: n}, c: c, g: g}
		if err := m.rsched.Alloc(g); err != nil {
			m.rlast.c.Free()
			m.rlast = nil
			return err
		}
	}
	return m.rsched.Compute(m.rlast.g)
}

// CanDraft: no drafter of its own.
func (m *NemotronH) CanDraft() bool { return false }

// Draft guesses no drafts.
func (m *NemotronH) Draft(context.Context, int32) ([]int32, error) { return nil, nil }
