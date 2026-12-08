package ming

import (
	"context"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm/runner"
)

// The Hexagon NPU's export names its programs as Apple's functions: NAME_FN.mlpackage, a DiT's
// group the set of fixed rows that holds the size's frames (an edit's two).
func TestQNNFile(t *testing.T) {
	q := &QNNInfo{DitRows: map[int][]int{DefaultCapRows: {4096}, EditCapRows: {8192}}}
	for name, want := range map[string]string{
		"directvlm.mlpackage#t256":             "directvlm_t256.mlpackage",
		"dit_cap.mlpackage#c1024":              "dit_cap_c1024.mlpackage",
		"vae_s0_5.mlpackage#s768x1152":         "vae_s0_5_s768x1152.mlpackage",
		"con_00.mlpackage#main":                "con_00_main.mlpackage",
		"dit_00.mlpackage#s1024x1024_c512":     "dit_00_f4096_c512.mlpackage",
		"dit_27.mlpackage#s512x512_c512":       "dit_27_f4096_c512.mlpackage",
		"dit_03.mlpackage#s1024x1024_c1024_r1": "dit_03_f8192_c1024.mlpackage",
		"text_01_r512.mlpackage":               "text_01_r512.mlpackage",
	} {
		got, _, err := q.file(name)
		if err != nil || got != want {
			t.Errorf("%s: %s %v, want %s", name, got, err, want)
		}
	}
	if _, _, err := q.file("dit_00.mlpackage#s1280x1280_c512"); err == nil {
		t.Error("a size of more frames than the sets hold was named")
	}
}

type fakeDit struct {
	in  map[string][]int
	got map[string][]float32
	runner.Program
}

func (f *fakeDit) Inputs() map[string][]int { return f.in }
func (f *fakeDit) Run(_ context.Context, in map[string][]float32) ([]float32, error) {
	f.got = in
	return []float32{1}, nil
}

// qnnDitProgram puts the frames' rows over the program's fixed rows (zeros past them, before the
// caption's), and masks their keys with the caption's pads.
func TestQNNDitProgram(t *testing.T) {
	const fixed, capRows, D, L, E = 6, 2, 2, 3, 4
	n := 4
	f := &fakeDit{in: map[string][]int{"x": {1, fixed, L}, "cap": {1, capRows, E}, "cos": {1, fixed + capRows, 1, D},
		"mask": {1, 1, 1, fixed + capRows}, "mods": {1, 5, E}}}
	p, err := newQNNDitProgram(f)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := p.Inputs()["kbias"]; !ok {
		t.Error("the pipeline gives no kbias to a program that names none")
	}
	cos := make([]float32, (n+capRows)*D)
	for i := range cos {
		cos[i] = float32(i + 1)
	}
	x := make([]float32, n*L)
	for i := range x {
		x[i] = 1
	}
	if _, err := p.Run(context.Background(), map[string][]float32{"x": x, "cos": cos, "sin": cos, "kbias": {0, -1e4}, "cap": make([]float32, capRows*E)}); err != nil {
		t.Fatal(err)
	}
	if want := []float32{0, 0, 0, 0, -1e4, -1e4, 0, -1e4}; !slices.Equal(f.got["mask"], want) {
		t.Errorf("mask %v, want %v", f.got["mask"], want)
	}
	wantCos := append(append(append([]float32{}, cos[:n*D]...), 0, 0, 0, 0), cos[n*D:]...)
	if !slices.Equal(f.got["cos"], wantCos) {
		t.Errorf("cos %v, want %v", f.got["cos"], wantCos)
	}
	if xs := f.got["x"]; len(xs) != fixed*L || xs[n*L-1] != 1 || xs[n*L] != 0 {
		t.Errorf("patches %v", xs)
	}
	if _, ok := f.got["kbias"]; ok {
		t.Error("kbias passed to a program over fixed rows")
	}
}
