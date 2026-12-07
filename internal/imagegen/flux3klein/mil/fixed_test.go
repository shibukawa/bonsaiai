package mil

import (
	"math/rand"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/milcpu"
)

// The DiT's programs over fixed rows (Qualcomm's: one set for every size and text length) give
// what diffusers' blocks give for a prompt of fewer text rows and a picture of fewer patches: the
// rows past them zeros, their rotary rows zero, their keys masked out. Here a text of 3 rows and a
// picture of 6 patches through programs of 5 text rows and 10 image rows.
func TestDitFixedRows(t *testing.T) {
	run := tiny()
	root := t.TempDir()
	ws := tinyCheckpoint(t, run, root)
	w, err := OpenWeights(root, run)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	rng := rand.New(rand.NewSource(9))
	randn := func(n int, s float64) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * s)
		}
		return v
	}
	E, L, N, D := run.Hidden, run.TextRows, run.Tokens(), run.HeadDim
	x, ctx, mods := randn(N*run.Latent, 1), randn(L*E, 1), randn(ModRows*E, 0.3)
	want := refDit(run, ws, x, ctx, mods)
	const T, F = 5, 10
	c := run
	c.TextRows, c.Fixed, c.QChunk = T, F, 4
	m := func(lo, hi int) milcpu.Tensor {
		return milcpu.Tensor{Shape: []int{1, hi - lo, E}, Data: mods[lo*E : hi*E]}
	}
	// pad puts n rows of v (width wide) at the head of rows rows
	pad := func(v []float32, n, rows, width int) []float32 {
		out := make([]float32, rows*width)
		copy(out, v[:n*width])
		return out
	}
	mask := func(segs ...[2]int) milcpu.Tensor { // (kept, rows) per segment
		var v []float32
		for _, s := range segs {
			for i := 0; i < s[1]; i++ {
				if i >= s[0] {
					v = append(v, -1e4)
				} else {
					v = append(v, 0)
				}
			}
		}
		return milcpu.Tensor{Shape: []int{1, 1, 1, len(v)}, Data: v}
	}
	cs := make([]float32, len(ctx))
	for i, v := range ctx {
		cs[i] = v / TextStreamScale
	}
	icos, isin := RopeValues(run, run.ImageIDs())
	jcos, jsin := RopeValues(run, run.JointIDs())
	rope := func(v []float32, rows int) milcpu.Tensor { return milcpu.Tensor{Shape: []int{1, rows, 1, D}, Data: v} }
	txt := writeRun(t, TextModes(c, 0, 1), w, map[string]milcpu.Tensor{"x": {Shape: []int{1, T, E}, Data: pad(cs, L, T, E)},
		"mods": m(ModTextEarly, ModTextEarly+3), "mask": mask([2]int{L, T})})
	img := writeRun(t, ImageModes(c, 0, 1), w, map[string]milcpu.Tensor{"x": {Shape: []int{1, F, c.Latent}, Data: pad(x, N, F, c.Latent)},
		"mods": m(ModImageEarly, ModImageEarly+3), "cos": rope(pad(icos, N, F, D), F), "sin": rope(pad(isin, N, F, D), F), "mask": mask([2]int{N, F})})
	if len(txt) != T*E || len(img) != F*E {
		t.Fatalf("the mode blocks give %d and %d values, want %d and %d", len(txt), len(img), T*E, F*E)
	}
	// the single blocks' rows: the text's over T, then the image's over F
	joint := func(v []float32) []float32 {
		return append(pad(v[:L*D], L, T, D), pad(v[L*D:], N, F, D)...)
	}
	sm := mask([2]int{L, T}, [2]int{N, F})
	h := writeRun(t, Singles(c, 0, 1), w, map[string]milcpu.Tensor{"x": {Shape: []int{1, T + F, E}, Data: append(txt, img...)},
		"mods": m(ModTextSingle, ModOut), "cos": rope(joint(jcos), T+F), "sin": rope(joint(jsin), T+F), "mask": sm})
	got := writeRun(t, Singles(c, 1, 1), w, map[string]milcpu.Tensor{"x": {Shape: []int{1, T + F, E}, Data: h},
		"mods": m(ModTextSingle, ModRows), "cos": rope(joint(jcos), T+F), "sin": rope(joint(jsin), T+F), "mask": sm})
	if len(got) != F*c.Latent {
		t.Fatalf("%d values of velocity, want the fixed rows' %d", len(got), F*c.Latent)
	}
	if rel := relRMS(got[:len(want)], want); rel > 1e-2 {
		t.Errorf("the velocity over fixed rows is %.3g off diffusers' (relative RMS)", rel)
	} else {
		t.Logf("relative RMS %.2g", rel)
	}
	if n := Singles(c, 0, 1).Name; n != "dit_single_0_t5_f10" {
		t.Errorf("the single blocks over fixed rows are named %s", n)
	}
}
