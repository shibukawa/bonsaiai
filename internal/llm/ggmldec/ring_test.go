package ggmldec

import (
	"math/rand/v2"
	"testing"
)

// TestRingMask follows what a ring holds through calls of up to UBatch rows, checks whose last
// rows Commit drops, and SetState's going back to an earlier position (its Window-1 rows put
// back): every row must see exactly the positions of its window, each from the row it wrote.
func TestRingMask(t *testing.T) {
	const window = 128
	rows := ringRows(window)
	if rows != 1280 || rows < UBatch+window-1 {
		t.Fatalf("a ring of %d rows", rows)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	held := make([]int, rows) // the position each ring row holds, -1 none
	for j := range held {
		held[j] = -1
	}
	pos := 0
	saved := map[int][]int{} // State at a position: the positions of its Window-1 rows
	for call := range 3000 {
		var n int
		switch r := rng.IntN(10); {
		case r < 2:
			n = 1 + rng.IntN(UBatch)
		case r < 5:
			n = 1 + rng.IntN(CheckRowsN)
		default:
			n = 1
		}
		start, end := pos, pos+n-1
		for i := range n { // the rows are written before the attention reads
			held[(start+i)%rows] = start + i
		}
		mask := ringMask(n, rows, start, window)
		for i := range n {
			p := start + i
			seen := map[int]bool{}
			for j := range rows {
				if mask[i*rows+j] == maskInf {
					continue
				}
				if q := end - (end-j)%rows; held[j] != q {
					t.Fatalf("call %d, row %d (position %d): ring row %d holds %d, taken for %d", call, i, p, j, held[j], q)
				}
				seen[held[j]] = true
			}
			want := min(p+1, window)
			if len(seen) != want {
				t.Fatalf("call %d, position %d: %d positions seen, want %d", call, p, len(seen), want)
			}
			for q := max(0, p-window+1); q <= p; q++ {
				if !seen[q] {
					t.Fatalf("call %d, position %d: %d not seen", call, p, q)
				}
			}
		}
		pos = end + 1
		if n > 1 && n <= CheckRowsN && rng.IntN(2) == 0 {
			pos = start + 1 + rng.IntN(n) // a check: Commit keeps a prefix, the rest stays in the ring
		}
		if rng.IntN(50) == 0 { // State: the Window-1 rows before pos
			var ps []int
			for _, sp := range ringSpans(pos-(window-1), window-1, rows) {
				for j := sp[0]; j < sp[0]+sp[1]; j++ {
					ps = append(ps, held[j])
				}
			}
			saved[pos] = ps
		}
		if len(saved) > 0 && rng.IntN(40) == 0 { // SetState back to a mark
			for at, ps := range saved {
				if at > pos {
					continue
				}
				k := 0
				for _, sp := range ringSpans(at-(window-1), window-1, rows) {
					for j := sp[0]; j < sp[0]+sp[1]; j++ {
						held[j] = ps[k]
						k++
					}
				}
				pos = at
				break
			}
		}
	}
}

func TestRingSpans(t *testing.T) {
	for _, c := range []struct {
		from, n, rows int
		want          [][2]int
	}{
		{0, 127, 1280, [][2]int{{0, 127}}},
		{1200, 127, 1280, [][2]int{{1200, 80}, {0, 47}}},
		{-127, 127, 1280, [][2]int{{1153, 127}}},
		{-27, 127, 1280, [][2]int{{1253, 27}, {0, 100}}},
		{2560 + 5, 127, 1280, [][2]int{{5, 127}}},
	} {
		got := ringSpans(c.from, c.n, c.rows)
		if len(got) != len(c.want) {
			t.Errorf("ringSpans(%d, %d, %d) = %v, want %v", c.from, c.n, c.rows, got, c.want)
			continue
		}
		for i := range got {
			if got[i] != c.want[i] {
				t.Errorf("ringSpans(%d, %d, %d) = %v, want %v", c.from, c.n, c.rows, got, c.want)
			}
		}
	}
}
