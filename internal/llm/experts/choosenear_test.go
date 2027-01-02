package experts

import (
	"slices"
	"testing"
)

// ChooseNear swaps the lowest chosen experts that are not in memory for the next ones in order
// that are, within the margin, and weighs the experts it ends with as Choose does.
func TestChooseNear(t *testing.T) {
	r := Routing{Score: "sigmoid", Norm: true, Scale: 2}
	// keys in order: 0 (3.0), 1 (2.0), 2 (1.0), 3 (0.9), 4 (0.5), 5 (-1)
	logits := []float32{3, 2, 1, 0.9, 0.5, -1}
	in := func(set ...int) func(int) bool { return func(e int) bool { return slices.Contains(set, e) } }
	key := func(e int) float32 { s, _, _ := r.rank(logits, nil); return s[e] }
	for _, c := range []struct {
		name   string
		ok     func(int) bool
		swaps  int
		margin float32
		want   []int
		n      int
	}{
		{"all in memory", in(0, 1, 2, 3, 4, 5), 1, 1, []int{0, 1, 2}, 0},
		{"the lowest swapped", in(0, 1, 3), 1, 0.1, []int{0, 1, 3}, 1},
		{"too far below", in(0, 1, 4), 1, 0.01, []int{0, 1, 2}, 0},
		{"none in memory to take", in(0, 1), 1, 1, []int{0, 1, 2}, 0},
		{"two swapped, each a later one", in(0, 3, 4), 2, 1, []int{0, 4, 3}, 2},
		{"swaps 0 is Choose", in(0), 0, 1, []int{0, 1, 2}, 0},
		{"the top is not swapped past swaps", in(1, 2, 3, 4), 1, 1, []int{0, 1, 2}, 0},
	} {
		idx, w := make([]int, 3), make([]float32, 3)
		n := r.ChooseNear(logits, nil, idx, w, c.ok, c.swaps, 4, c.margin)
		if !slices.Equal(idx, c.want) || n != c.n {
			t.Errorf("%s: %v (%d swapped), want %v (%d)", c.name, idx, n, c.want, c.n)
			continue
		}
		var sum float32
		for j, e := range idx {
			sum += key(e)
			_ = j
		}
		for j, e := range idx {
			if want := key(e) / (sum + 1e-6) * 2; abs32(w[j]-want) > 1e-6 {
				t.Errorf("%s: weight %d %v, want %v", c.name, j, w[j], want)
			}
		}
	}
	// with nothing to swap it is Choose, a bias and all
	bias := []float32{0, 0, 0, 5, 0, 0}
	idx, w := make([]int, 3), make([]float32, 3)
	r.Choose(logits, bias, idx, w)
	idx2, w2 := make([]int, 3), make([]float32, 3)
	r.ChooseNear(logits, bias, idx2, w2, func(int) bool { return true }, 3, 4, 1)
	if !slices.Equal(idx, idx2) || !slices.Equal(w, w2) || !slices.Equal(idx, []int{3, 0, 1}) {
		t.Errorf("Choose %v %v, ChooseNear %v %v", idx, w, idx2, w2)
	}
}

func abs32(x float32) float32 {
	if x < 0 {
		return -x
	}
	return x
}
