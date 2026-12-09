package chat

import (
	"slices"
	"testing"
	"time"
)

// TestDFlashGate holds the drafter back for dflashPause chances once its checks, after
// dflashWarm of them, advance fewer tokens for their time than the lookup's would have, and not
// while they pay.
func TestDFlashGate(t *testing.T) {
	draft, check := 12*time.Millisecond, 33*time.Millisecond // Gemma 4 E2B's: 1.36 tokens to pay
	g := newDFlashGate()
	for i := range dflashWarm - 1 {
		g.checked(1, 1, draft, check)
		if !g.allow() {
			t.Fatalf("held back after %d checks, before dflashWarm", i+1)
		}
	}
	g.checked(1, 1, draft, check) // the 8th: 1 token a check against 1.36
	for i := range dflashPause {
		if g.allow() {
			t.Fatalf("allowed at the %d-th chance of the pause", i+1)
		}
	}
	if !g.allow() {
		t.Fatal("still held back after the pause")
	}
	// a trial that fails again, judged on its own checks: a pause twice as long
	for range dflashWarm {
		g.checked(1, 1, draft, check)
	}
	if g.pause != 2*dflashPause {
		t.Fatalf("a pause of %d after a second trial that fails, want %d", g.pause, 2*dflashPause)
	}
	for range g.pause {
		g.allow()
	}
	// tried again, judged on its own checks: they pay now
	for range 20 {
		g.checked(3, 1, draft, check)
		if !g.allow() {
			t.Fatal("held back while its checks pay (3 tokens against 1.36)")
		}
	}
	// a check that pays only just: the means decide, not one check
	g = newDFlashGate()
	for i := range 40 {
		adv := 1
		if i%2 == 0 {
			adv = 2
		}
		g.checked(adv, 1, draft, check) // 1.5 on average against 1.36
		if !g.allow() {
			t.Fatalf("held back at check %d, 1.5 tokens a check against 1.36", i+1)
		}
	}
	// against the lookup: LFM3-1.7B on a Japanese answer, the drafter 1.55 tokens a check at
	// 22.7 + 5.8 ms, the lookup's 1.44 at 22.7: held back, after dflashWarm checks
	g = newDFlashGate()
	held := 0
	for i := range 40 {
		adv, look := 1, 1
		if i%20 < 11 {
			adv = 2
		}
		if i%25 < 11 {
			look = 2
		}
		g.checked(adv, look, 5800*time.Microsecond, 22700*time.Microsecond)
		if !g.allow() {
			held = i + 1
			break
		}
	}
	if held < dflashWarm {
		t.Fatalf("held back after %d checks: want after dflashWarm, where the lookup advances about as much for less time", held)
	}
	// a story: its first lines hard to guess, then the drafter's drafts pay; the trial after the
	// pause is judged on its own checks, not held back by the first ones
	g = newDFlashGate()
	for range dflashWarm {
		g.checked(1, 1, draft, check)
		g.allow()
	}
	for range dflashPause {
		g.allow()
	}
	for i := range 3 * dflashWarm {
		if !g.allow() {
			t.Fatalf("held back at check %d after the pause, its drafts paying (2 tokens against 1.36)", i+1)
		}
		g.checked(2, 1, draft, check)
	}
	off := newDFlashGate()
	off.off = true
	for range 40 {
		off.checked(1, 1, draft, check)
		if !off.allow() {
			t.Fatal("BONSAIAI_DEV=dflash.gate=0 held the drafter back")
		}
	}
}

// TestKeepLast keeps the last n pending rows of the context, which starts again at the first of
// them with its ring empty.
func TestKeepLast(t *testing.T) {
	d := &dflashDrafter{base: 10, pos: 3}
	for i := range 9 {
		d.fed = append(d.fed, int32(100+i))
	}
	for i := 3; i < 9; i++ {
		d.pend = append(d.pend, []float32{float32(i)})
	}
	d.last = []float32{-1}
	d.keepLast(2)
	if d.base != 17 || d.pos != 0 || d.last != nil {
		t.Fatalf("base %d pos %d last %v, want 17, 0 and none", d.base, d.pos, d.last)
	}
	if !slices.Equal(d.fed, []int32{107, 108}) || len(d.pend) != 2 || d.pend[0][0] != 7 || d.pend[1][0] != 8 {
		t.Fatalf("fed %v pend %v, want the last two", d.fed, d.pend)
	}
	if d.base+len(d.fed) != 19 {
		t.Fatal("the context no longer reaches where it did")
	}
}
