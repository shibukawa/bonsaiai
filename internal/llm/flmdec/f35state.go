package flmdec

import (
	"context"
	"fmt"
)

// The sequence's state of F35, the device's buffers: each attention layer's keys and values by
// position (bf16, K rows then V rows from MaxL), each Gated DeltaNet layer's convolution rows and
// recurrent state (lin_cache). A mark is the position and every lin_cache there (State); going back
// to it puts them back (SetState). The rows (ExportRows) are the keys and values of positions.

// RowBytes is a position's keys and values (every attention layer's, bf16).
func (m *F35) RowBytes() int {
	n := 0
	for _, ly := range m.lay {
		if ly.attn {
			n += 2 * m.S.KVHeads * m.S.DH * 2
		}
	}
	return n
}

// ExportRows is the keys and values of positions from to to (a position's every attention layer's
// key then value, in layer order).
func (m *F35) ExportRows(from, to int) ([]byte, error) {
	if from < 0 || to > m.pos || from > to {
		return nil, fmt.Errorf("flmdec: rows %d to %d of a sequence of %d", from, to, m.pos)
	}
	w := m.S.KVHeads * m.S.DH * 2 // bytes of a row
	vOff := m.S.MaxL * w
	for _, ly := range m.lay {
		if ly.attn {
			if err := ly.state.SyncFromDevice(from*w, (to-from)*w); err != nil {
				return nil, err
			}
			if err := ly.state.SyncFromDevice(vOff+from*w, (to-from)*w); err != nil {
				return nil, err
			}
		}
	}
	out := make([]byte, 0, (to-from)*m.RowBytes())
	for t := from; t < to; t++ {
		for _, ly := range m.lay {
			if ly.attn {
				b := ly.state.Bytes()
				out = append(out, b[t*w:(t+1)*w]...)
				out = append(out, b[vOff+t*w:vOff+(t+1)*w]...)
			}
		}
	}
	return out, nil
}

// ImportRows puts rows (ExportRows') at the positions from from on. The recurrent states are not
// the rows': SetState puts them.
func (m *F35) ImportRows(from int, rows []byte) error {
	rb := m.RowBytes()
	if rb == 0 || len(rows)%rb != 0 || from+len(rows)/rb > m.S.MaxL {
		return fmt.Errorf("flmdec: %d bytes of rows from %d (%d a row)", len(rows), from, rb)
	}
	n := len(rows) / rb
	w := m.S.KVHeads * m.S.DH * 2
	vOff := m.S.MaxL * w
	o := 0
	for t := from; t < from+n; t++ {
		for _, ly := range m.lay {
			if ly.attn {
				b := ly.state.Bytes()
				o += copy(b[t*w:(t+1)*w], rows[o:])
				o += copy(b[vOff+t*w:vOff+(t+1)*w], rows[o:])
			}
		}
	}
	for _, ly := range m.lay {
		if ly.attn {
			if err := ly.state.SyncToDevice(from*w, n*w); err != nil {
				return err
			}
			if err := ly.state.SyncToDevice(vOff+from*w, n*w); err != nil {
				return err
			}
		}
	}
	return nil
}

// StateBytes is State's bytes.
func (m *F35) StateBytes() int {
	n := 0
	for _, ly := range m.lay {
		if !ly.attn {
			n += ly.state.Size()
		}
	}
	return n
}

// State is the Gated DeltaNet layers' lin_cache after the positions run so far.
func (m *F35) State() ([]byte, error) {
	out := make([]byte, 0, m.StateBytes())
	for _, ly := range m.lay {
		if !ly.attn {
			if err := ly.state.SyncFromDevice(0, ly.state.Size()); err != nil {
				return nil, err
			}
			out = append(out, ly.state.Bytes()...)
		}
	}
	return out, nil
}

// SetState goes back (or on) to position pos with the recurrent states st (State's there); the
// keys and values up to pos must be in place (ImportRows, or the sequence's own).
func (m *F35) SetState(pos int, st []byte) error {
	if len(st) != m.StateBytes() {
		return fmt.Errorf("flmdec: a state of %d bytes, not %d", len(st), m.StateBytes())
	}
	if pos > m.S.MaxL {
		return fmt.Errorf("flmdec: position %d past the %d the caches hold", pos, m.S.MaxL)
	}
	o := 0
	for _, ly := range m.lay {
		if !ly.attn {
			o += copy(ly.state.Bytes(), st[o:])
			if err := ly.state.SyncToDevice(0, ly.state.Size()); err != nil {
				return err
			}
		}
	}
	m.pos = pos
	m.forgetTaps(pos, true)
	return nil
}

// PromptRows is the tokens a prompt call runs at most: a pass's (UsePrompt), else 1 (decode steps).
func (m *F35) PromptRows() int {
	if m.pre == nil {
		return 1
	}
	return m.pre.rows
}

// Prompt runs tokens at the sequence's next positions (in passes of PromptRows on the prompt path,
// else decode steps): the logits after the last.
func (m *F35) Prompt(ctx context.Context, tokens []int32) ([]float32, error) {
	if m.pre != nil {
		var lg []float32
		for len(tokens) > 0 {
			n := min(len(tokens), m.pre.rows)
			var err error
			if lg, err = m.prompt(ctx, tokens[:n]); err != nil {
				return nil, err
			}
			tokens = tokens[n:]
		}
		return lg, nil
	}
	var lg []float32
	for _, t := range tokens {
		var err error
		if lg, err = m.Step(ctx, t); err != nil {
			return nil, err
		}
	}
	return lg, nil
}
