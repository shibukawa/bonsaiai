package iron

import (
	"fmt"
	"slices"
)

// The recurrent states' ring (tools/amd/iron_qwen4.py --state-ring): an export whose versions
// take the values ckpt_read and ckpt_write keeps its recurrent states in K + 1 slots, not one per
// prompt-chunk boundary: slot 0 the zeros before the sequence, chunk k's (its positions
// (k - 1) chunk .. k chunk - 1, the state after the last of them run) in slot (k - 1) % K + 1.
// The host gives each call the slot it reads and the one it writes, and keeps the position each
// slot's state follows (held: the last position run into it, -1 none): a state is read back
// (StateAt, a call from a position) only while its slot still holds it; past the ring a sequence
// goes back to a mark of its own.

// openRing finds the ring: K is the fewest slots of a state less slot 0 (a Gated DeltaNet's has a
// check's spare slots after the ring's).
func (m *Model) openRing() {
	m.ring, m.held = 0, nil
	if m.decode == nil || !slices.Contains(m.decode.m.Values, "ckpt_write") || len(m.Manifest.Checkpoints) == 0 {
		return
	}
	k := 0
	for _, c := range m.Manifest.Checkpoints {
		if k == 0 || c.Slots-1 < k {
			k = c.Slots - 1
		}
	}
	if k < 1 {
		return
	}
	m.ring, m.held = k, make([]int, k+1)
	for s := range m.held {
		m.held[s] = -1
	}
	for i := range m.Manifest.Checkpoints {
		m.Manifest.Checkpoints[i].Ring = k
	}
}

// ringValues adds the slots of a call that reads the state before first and runs up to last.
func (m *Model) ringValues(values map[string]int64, first, last int) {
	if m.ring == 0 {
		return
	}
	c := m.Manifest.Checkpoints[0]
	values["ckpt_read"] = int64(stateSlot(c, first))
	values["ckpt_write"] = int64(stateSlot(c, last+1))
}

// ringHolds says whether the slot a call from pos reads holds the state before pos: always
// without a ring and at 0.
func (m *Model) ringHolds(pos int) bool {
	if m.ring == 0 || pos <= 0 {
		return true
	}
	return m.held[stateSlot(m.Manifest.Checkpoints[0], pos)] == pos-1
}

// ringCheck refuses a call from pos whose slot no longer holds the state before it.
func (m *Model) ringCheck(pos int) error {
	if !m.ringHolds(pos) {
		return fmt.Errorf("iron: the recurrent states before position %d are no longer in the ring of %d slots", pos, m.ring)
	}
	return nil
}

// ringWrote records that a call ran up to position last: its slot holds the state after it, and
// no slot one past it (of the sequence before it went back).
func (m *Model) ringWrote(last int) {
	if m.ring == 0 || last < 0 {
		return
	}
	for s, h := range m.held {
		if h > last {
			m.held[s] = -1
		}
	}
	m.held[stateSlot(m.Manifest.Checkpoints[0], last+1)] = last
}
