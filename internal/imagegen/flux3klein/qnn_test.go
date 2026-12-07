package flux3klein

import (
	"context"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm/runner"
)

type fakeProg struct {
	in  map[string][]int
	out []int
	got map[string][]float32
	runner.Program
}

func (f *fakeProg) Inputs() map[string][]int { return f.in }
func (f *fakeProg) Output() []int            { return f.out }
func (f *fakeProg) Run(_ context.Context, in map[string][]float32) ([]float32, error) {
	f.got = in
	n := 1
	for _, d := range f.out {
		n *= d
	}
	y := make([]float32, n)
	for i := range y {
		y[i] = float32(i)
	}
	return y, nil
}

// qnnProgram lays a variant's text rows and a picture's patches over a program's fixed rows: the
// text's then the image's, zeros past each, their keys masked; a group of single blocks gives the
// residual streams over the fixed rows, the last the picture's patches' velocity alone.
func TestQNNProgram(t *testing.T) {
	const D, E, Lat = 2, 3, 4
	T, F := QNNTextRows, 8
	p := &Pipeline{W: 32, H: 32, m: &ProgramManifest{Dit: Config{Hidden: E}}} // 4 patches
	L, N := 80, 4
	cos := make([]float32, (L+N)*D)
	for i := range cos {
		cos[i] = 1
	}
	last := &fakeProg{in: map[string][]int{"x": {1, T + F, E}, "cos": {1, T + F, 1, D}, "mask": {1, 1, 1, T + F}, "mods": {1, 8, E}}, out: []int{1, F, Lat}}
	q := newQNNProgram(last, p)
	v, err := q.Run(context.Background(), map[string][]float32{"x": make([]float32, (L+N)*E), "cos": cos, "sin": cos, "mods": make([]float32, 8*E)})
	if err != nil {
		t.Fatal(err)
	}
	if len(v) != N*Lat {
		t.Errorf("the last group gives %d values, want the picture's %d", len(v), N*Lat)
	}
	m := last.got["mask"]
	if m[L-1] != 0 || m[L] != -1e4 || m[T] != 0 || m[T+N-1] != 0 || m[T+N] != -1e4 || len(m) != T+F {
		t.Errorf("mask %v", m)
	}
	if c := last.got["cos"]; c[(L-1)*D] != 1 || c[L*D] != 0 || c[T*D] != 1 || c[(T+N)*D] != 0 {
		t.Error("the rotary rows are not laid out over the fixed rows")
	}
	text := &fakeProg{in: map[string][]int{"x": {1, T, 5}, "kbias": {1, 1, 1, T}, "cos": {1, T, 1, D}}, out: []int{1, T, 5}}
	q = newQNNProgram(text, p)
	v, err = q.Run(context.Background(), map[string][]float32{"x": make([]float32, L*5), "kbias": make([]float32, L), "cos": make([]float32, L*D), "sin": make([]float32, L*D)})
	if err != nil || len(v) != L*5 {
		t.Fatalf("a text group gives %d values (%v), want %d", len(v), err, L*5)
	}
	if kb := text.got["kbias"]; len(kb) != T || kb[L-1] != 0 || kb[L] != -1e4 {
		t.Error("the pads past the variant's text rows are not masked")
	}
	if got := segs([]float32{1, 2, 3}, 1, [2]int{2, 3}, [2]int{1, 2}); !slices.Equal(got, []float32{1, 2, 0, 3, 0}) {
		t.Errorf("segs %v", got)
	}
}
