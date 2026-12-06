package mil

import (
	"fmt"
	"math"
	"math/rand"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// The DiT's programs over Fixed rows (Qualcomm's: one set for every size and edit) give what
// diffusers' blocks give for a picture of fewer patches, with zeros past them, their rotary rows
// zero and their keys masked out: here a picture of 4 patches with references of its size and of
// half (9 image rows) over 16 rows, and the same programs for a picture of 9 patches (48 x 48).
func TestDitFixedRows(t *testing.T) {
	edit := tiny()
	edit.Refs = []int{1, 2}
	plain := tiny()
	plain.Width, plain.Height = 48, 48
	for _, run := range []Dit{edit, plain} {
		testDitFixed(t, run, 16)
	}
	c := tiny()
	c.Fixed, c.QChunk = 16, 8
	if n := Doubles(c, 0, 1).Name; n != "dit_double_0_r16" {
		t.Errorf("the doubles over fixed rows are named %s", n)
	}
}

func testDitFixed(t *testing.T, run Dit, rows int) {
	t.Helper()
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
	E, N, T, D := run.Hidden, run.ImageRows(), run.TextRows, run.HeadDim
	x, ctx, mods := randn(N*run.Latent, 1), randn(T*E, 1), randn(ModRows*E, 0.3)
	want := refDit(run, ws, x, ctx, mods)
	cos, sin := RopeValues(run)
	// over the fixed rows: zeros past the image stream's N rows, before the text's
	pad := func(v []float32, width int) []float32 {
		out := make([]float32, (rows+T)*width)
		copy(out, v[:N*width])
		copy(out[rows*width:], v[N*width:])
		return out
	}
	c := run
	c.Fixed, c.QChunk = rows, 8 // the queries in chunks: 19 rows as 8, 8 and 3
	R := rows + T
	px := make([]float32, rows*run.Latent)
	copy(px, x)
	cs := make([]float32, len(ctx))
	for i, v := range ctx {
		cs[i] = v / DitScale
	}
	mask := make([]float32, R)
	for i := N; i < rows; i++ {
		mask[i] = -1e4
	}
	rope := []int{1, R, 1, D}
	common := map[string]milcpu.Tensor{"cos": {Shape: rope, Data: pad(cos, D)}, "sin": {Shape: rope, Data: pad(sin, D)},
		"mask": {Shape: []int{1, 1, 1, R}, Data: mask}}
	in := func(m map[string]milcpu.Tensor) map[string]milcpu.Tensor {
		for k, v := range common {
			m[k] = v
		}
		return m
	}
	h := writeRun(t, Doubles(c, 0, 1), w, in(map[string]milcpu.Tensor{
		"x": {Shape: []int{1, rows, run.Latent}, Data: px}, "ctx": {Shape: []int{1, T, E}, Data: cs},
		"mods": {Shape: []int{1, ModSingle, E}, Data: mods[:ModSingle*E]}}))
	if len(h) != R*E {
		t.Fatalf("the doubles give %d values, want %d", len(h), R*E)
	}
	got := writeRun(t, Singles(c, 0, 2), w, in(map[string]milcpu.Tensor{
		"x": {Shape: []int{1, R, E}, Data: h}, "mods": {Shape: []int{1, ModRows - ModSingle, E}, Data: mods[ModSingle*E:]}}))
	if len(got) != rows*run.Latent {
		t.Fatalf("%d values of velocity, want the fixed rows' %d", len(got), rows*run.Latent)
	}
	got = got[:len(want)] // the picture's patches
	var num, den float64
	for i := range want {
		d := float64(got[i]) - want[i]
		num, den = num+d*d, den+want[i]*want[i]
	}
	if rel := math.Sqrt(num / den); rel > 1e-2 {
		t.Errorf("%dx%d refs %v: the velocity over %d fixed rows is %.3g off diffusers' (relative RMS)", run.Width, run.Height, run.Refs, rows, rel)
	} else {
		t.Logf("%dx%d refs %v: relative RMS %.2g", run.Width, run.Height, run.Refs, rel)
	}
}

// A program written twice is the same bytes, the manifest's identifiers and the metadata's order
// too (mlpackage's write): the Hexagon NPU's compile cache is keyed by the package's digest, which
// random identifiers changed at every conversion.
func TestPackageSameBytes(t *testing.T) {
	c := tiny()
	root := t.TempDir()
	tinyCheckpoint(t, c, root)
	w, err := OpenWeights(root, c)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	c.Fixed, c.QChunk = 16, 8
	var digests []string
	for i := 0; i < 2; i++ {
		path := filepath.Join(t.TempDir(), "p.mlpackage")
		describe := func(p *mlpackage.Package) {
			for _, k := range []string{"a", "b", "c", "d", "e", "f"} {
				p.Metadata["com.example."+k] = k
			}
		}
		if _, err := llm.WritePart(path, Doubles(c, 0, 1), w, llm.Options{Backend: llm.BackendQNN, Format: "int8"}, describe); err != nil {
			t.Fatal(err)
		}
		d, err := cache.TreeDigest(path)
		if err != nil {
			t.Fatal(err)
		}
		digests = append(digests, fmt.Sprintf("%x", d))
	}
	if digests[0] != digests[1] {
		t.Errorf("the same program written twice: digests %s and %s", digests[0], digests[1])
	}
}
