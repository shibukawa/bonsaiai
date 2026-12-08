package iron

import "testing"

// TestRing: a ring of 3 slots of 256-position chunks holds the last three chunks' states; a call
// from a boundary the ring dropped is refused, slot 0 always holds the start.
func TestRing(t *testing.T) {
	m := &Model{Manifest: &Manifest{Checkpoints: []Checkpoint{{Buffer: "a.state.slots", Slots: 3 + 1 + 2, Chunk: 256},
		{Buffer: "a.conv.state.slots", Slots: 3 + 1, Chunk: 256}}},
		decode: &version{m: &Version{Values: []string{"ckpt_read", "ckpt_write"}}}}
	m.Manifest.Config.PrefillChunk = 256
	m.openRing()
	if m.ring != 3 {
		t.Fatalf("a ring of %d, want 3", m.ring)
	}
	c := m.Manifest.Checkpoints[0]
	for _, x := range [][2]int{{0, 0}, {1, 1}, {256, 1}, {257, 2}, {768, 3}, {769, 1}, {1025, 2}} {
		if got := stateSlot(c, x[0]); got != x[1] {
			t.Fatalf("slot of a call from %d: %d, want %d", x[0], got, x[1])
		}
	}
	v := map[string]int64{}
	m.ringValues(v, 768, 1023)
	if v["ckpt_read"] != 3 || v["ckpt_write"] != 1 {
		t.Fatalf("a chunk from 768 reads %d, writes %d; want 3, 1", v["ckpt_read"], v["ckpt_write"])
	}
	// a prompt of 5 chunks, then a step
	for start := 0; start < 1280; start += 256 {
		if err := m.ringCheck(start); err != nil {
			t.Fatal(err)
		}
		m.ringWrote(start + 255)
	}
	for _, x := range []struct {
		pos  int
		good bool
	}{{0, true}, {256, false}, {512, false}, {768, true}, {1024, true}, {1280, true}, {1100, false}} {
		if got := m.ringHolds(x.pos); got != x.good {
			t.Fatalf("holds the state before %d: %v, want %v", x.pos, got, x.good)
		}
	}
	// back to 768 (its slot holds chunk 3) and on: chunk 4's slot taken again by the new chunk 4
	m.ringWrote(800)
	if !m.ringHolds(801) {
		t.Fatal("the state after 800 is not held")
	}
	if m.ringHolds(1280) {
		t.Fatal("chunk 5's state still taken for held after going back into chunk 4")
	}
}
