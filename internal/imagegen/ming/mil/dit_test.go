package mil

import (
	"slices"
	"testing"
)

// DitGroups counts the first group's noise refiners among its blocks, covers every layer once in
// order, and gives no group more than per blocks.
func TestDitGroups(t *testing.T) {
	c := Dit{Layers: 30, Refiners: 2}
	for _, tc := range []struct {
		per   int
		first [2]int
		n     int
	}{
		{3, [2]int{0, 1}, 11},
		{5, [2]int{0, 3}, 7},
		{2, [2]int{0, 1}, 16}, // at least one layer beside the refiners
	} {
		gs := DitGroups(c, tc.per)
		if gs[0] != tc.first || len(gs) != tc.n {
			t.Fatalf("per %d: %v", tc.per, gs)
		}
		next := 0
		for i, g := range gs {
			blocks := g[1]
			if i == 0 {
				blocks += c.Refiners
			}
			if g[0] != next || g[1] < 1 || (blocks > tc.per && g[1] > 1) {
				t.Fatalf("per %d: %v", tc.per, gs)
			}
			next += g[1]
		}
		if next != c.Layers {
			t.Fatalf("per %d: %v covers %d layers", tc.per, gs, next)
		}
	}
	if gs := DitGroups(c, 3); !slices.Equal(gs[len(gs)-1:], [][2]int{{28, 2}}) {
		t.Fatalf("%v", gs)
	}
}
