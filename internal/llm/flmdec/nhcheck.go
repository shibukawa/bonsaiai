package flmdec

import (
	"context"
	"errors"
	"fmt"
)

// A check of drafts (chat's flmSession: the next token and drafts in one call, a prefix of them
// kept): the rows as a pass on the prefill overlay, every row's logits by the head on the decode
// overlay. The overlays compute one row a task on the decode side, so the check cannot be the
// decode's: on the prefill overlay the dense products read their weights once for all the rows,
// but the routed experts of different rows are different (up to 6 a row), so a check of 8 rows
// costs about 4 steps (2027-01-02: 4 rows 204 ms, 8 rows 276 ms, a step 66.6 ms, the heads 7 ms a
// row more). Before the pass the Mamba-2 layers' windows and states are copied aside; a check
// that keeps fewer rows puts them back and runs those layers' convolutions and scans again for
// the kept rows alone from the in_proj rows the pass kept. The attention's rows past the kept
// ones are left and written over.

// NHCheckRows is a check's rows at most (the next token and 7 drafts).
var NHCheckRows = 8

type nhCheck struct {
	pos0  int
	rows  [][]float32
	keep  [][]float32    // by layer: a Mamba-2 layer's in_proj rows
	saved [][2][]float32 // by layer: its window and state before the check
}

// CanCheck says whether checks run (the prompt's passes are loaded: UsePrompt).
func (m *NHModel) CanCheck() bool { return len(m.pps) > 0 }

// CheckRows is a check's rows at most.
func (m *NHModel) CheckRows() int {
	if !m.CanCheck() {
		return 1
	}
	return min(NHCheckRows, m.pps[0].rows)
}

// Check runs toks (the next token, then drafts) at the next positions in one pass: CheckRow's
// logits after each, then Commit keeps a prefix.
func (m *NHModel) Check(ctx context.Context, toks []int32) error {
	if !m.CanCheck() || len(toks) < 1 || len(toks) > m.CheckRows() {
		return fmt.Errorf("flmdec: a check of %d rows (%d at most)", len(toks), m.CheckRows())
	}
	if m.E != nil {
		if err := m.E.End(ctx); err != nil {
			return err
		}
	}
	L := len(m.layers)
	ck := &nhCheck{pos0: m.pos, rows: make([][]float32, len(toks)), keep: make([][]float32, L), saved: make([][2][]float32, L)}
	for i, ly := range m.layers {
		if mb := ly.mamba; mb != nil {
			ck.saved[i] = [2][]float32{append([]float32(nil), mb.win...), append([]float32(nil), mb.S...)}
		}
	}
	ch := &nhChain{done: make([]chan struct{}, L), keep: ck.keep, rows: ck.rows}
	for i := range ch.done {
		ch.done[i] = make(chan struct{})
	}
	if _, err := m.promptPass(ctx, m.pps[0], toks, m.pos, ch, true); err != nil {
		m.chk = nil
		return err
	}
	m.pos += len(toks)
	m.chk = ck
	return nil
}

// CheckRow is the logits after the check's row i.
func (m *NHModel) CheckRow(i int) []float32 {
	if m.chk == nil || i < 0 || i >= len(m.chk.rows) {
		return nil
	}
	return m.chk.rows[i]
}

// Commit keeps the check's first n rows: the sequence as after n steps.
func (m *NHModel) Commit(n int) error {
	ck := m.chk
	if ck == nil {
		return errors.New("flmdec: no check to commit")
	}
	m.chk = nil
	R := len(ck.rows)
	if n < 1 || n > R {
		return fmt.Errorf("flmdec: %d rows kept of %d", n, R)
	}
	m.pos = ck.pos0 + n
	if n == R {
		return nil
	}
	ip := NHInProj(m.L.C)
	for i, ly := range m.layers {
		if mb := ly.mamba; mb != nil {
			copy(mb.win, ck.saved[i][0])
			copy(mb.S, ck.saved[i][1])
			mb.rows(ck.keep[i][:n*ip], n)
		}
		if a := ly.attn; a != nil {
			a.n = m.pos
		}
	}
	return nil
}
