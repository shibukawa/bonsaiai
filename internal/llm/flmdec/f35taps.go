package flmdec

import (
	"context"
	"errors"
	"fmt"
	"unsafe"
)

// The drafter's taps (the target's layers 1, 9, 16, 23 and 28's outputs, bf16) by position in a ring
// of dfTapWindow: [tapLo, tapHi) are kept. A prompt pass writes them (its rows), a check of drafts its
// kept rows'; a decode step writes none, and the window starts over after it (the drafter then
// restarts from the anchor alone, as FastFlowLM's does).

const dfTapWindow = 2048

type f35Taps struct {
	ring         []uint16 // [window][5][D]
	lo, hi       int
	resetPending bool
}

func (t *f35Taps) row(pos int) []uint16 {
	s := pos % dfTapWindow
	return t.ring[s*dfNTap*dfD : (s+1)*dfNTap*dfD]
}

// forget drops the window (a decode step ran without taps, or the state moved); reset as well
// empties the drafter's context.
func (m *F35) forgetTaps(pos int, reset bool) {
	if m.taps == nil {
		return
	}
	m.taps.lo, m.taps.hi = pos, pos
	if reset {
		m.taps.resetPending = true
	}
}

// promptTaps keeps layer i's output rows (hidden, T rows from position pos0) where i is a tap
// layer; after the last tap layer the window is theirs.
func (m *F35) promptTaps(i int, hidden []float32, T, pos0 int) {
	t := m.taps
	if t == nil {
		return
	}
	k := -1
	for j, l := range dfTapLayers {
		if l == i {
			k = j
		}
	}
	if k < 0 {
		return
	}
	D := m.S.D
	from := max(0, T-dfTapWindow)
	for r := from; r < T; r++ {
		dst := t.row(pos0 + r)[k*D : (k+1)*D]
		for j, v := range hidden[r*D : (r+1)*D] {
			dst[j] = bf16(v)
		}
	}
	if k == dfNTap-1 {
		if t.hi != pos0 || t.lo > pos0 {
			t.lo = pos0 + from
		}
		t.hi = pos0 + T
		t.lo = max(t.lo, t.hi-dfTapWindow)
	}
}

// commitTaps keeps the taps of a check's first n rows (the verify's slots T0..T4) at pos.
func (m *F35) commitTaps(pos, n int) error {
	t, v := m.taps, m.ver
	if t == nil {
		return nil
	}
	D := m.S.D
	LD := f35VL * D
	if err := v.x.SyncFromDevice(vT3*LD*2, 5*LD*2); err != nil {
		return err
	}
	xs := unsafe.Slice((*uint16)(unsafe.Pointer(&v.x.Bytes()[0])), vSlots*LD)
	slots := [dfNTap]int{vT0, vT1, vT2, vT3, vT4}
	if t.hi != pos {
		t.lo = pos
	}
	for r := 0; r < n; r++ {
		row := t.row(pos + r)
		for k, s := range slots {
			copy(row[k*D:(k+1)*D], xs[s*LD+r*D:s*LD+(r+1)*D])
		}
	}
	t.hi = pos + n
	t.lo = max(t.lo, t.hi-dfTapWindow)
	return nil
}

// UseDrafter loads the DFlash2 drafter in dir (UseVerify first): Draft guesses blocks from then on.
func (m *F35) UseDrafter(dir string) error {
	v := m.ver
	if v == nil {
		return errors.New("flmdec: a drafter needs the verify overlay (UseVerify)")
	}
	d, err := m.loadDrafter(v.k, dir)
	if err != nil {
		return err
	}
	cold, err := v.sws["cold_draft"].run(v.k, v.x)
	if err != nil {
		d.close()
		return err
	}
	v.runs = append(v.runs, cold)
	v.cold = cold
	m.dr = d
	m.taps = &f35Taps{ring: make([]uint16, dfTapWindow*dfNTap*m.S.D)}
	m.forgetTaps(m.pos, true)
	return nil
}

// HasDrafter reports whether a drafter is loaded (UseDrafter).
func (m *F35) HasDrafter() bool { return m.dr != nil }

// CanDraft reports whether Draft guesses (a drafter loaded, a check fitting at the position).
func (m *F35) CanDraft() bool { return m.dr != nil && m.CanCheck() && m.pos > 0 }

// DraftProf is where the drafter's time went so far.
func (m *F35) DraftProf() DraftProf {
	if m.dr == nil {
		return DraftProf{}
	}
	return m.dr.Prof
}

// Draft guesses the 7 tokens after anchor (the next token, at the sequence's position): the drafter
// reads the taps it has not read yet (or starts over at the position without them), then its block
// pass. The array is left on the drafter's overlay for the Check that follows.
func (m *F35) Draft(ctx context.Context, anchor int32) ([]int32, error) {
	d, t, v := m.dr, m.taps, m.ver
	if d == nil {
		return nil, errors.New("flmdec: no drafter (UseDrafter)")
	}
	pos := m.pos
	if err := v.cold.Run(ctx); err != nil {
		return nil, fmt.Errorf("flmdec: cold_draft: %w", err)
	}
	v.warm = true
	if t.resetPending {
		d.restart(0)
		t.resetPending = false
	}
	have := min(d.filled, pos)
	switch {
	case have < pos && t.hi == pos && t.lo < pos:
		from := max(have, t.lo)
		if from > have {
			d.restart(from)
		}
		n := pos - from
		taps := make([]uint16, n*dfNTap*m.S.D)
		for p := from; p < pos; p++ {
			copy(taps[(p-from)*dfNTap*m.S.D:], t.row(p))
		}
		if err := d.extend(ctx, from, n, taps); err != nil {
			return nil, err
		}
	case have < pos:
		d.restart(pos)
	case d.filled != pos:
		if err := d.extend(ctx, pos, 0, nil); err != nil {
			return nil, err
		}
	}
	emb := bf16Floats(m.embed[int(anchor)*2*m.S.D : (int(anchor)+1)*2*m.S.D])
	return d.draft(ctx, pos, anchor, emb)
}
