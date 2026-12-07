package mil

import (
	"fmt"
	"math"
	"math/rand"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
)

// fakeDit is random weights of a DiT of c's shape, by name.
type fakeDit struct {
	c Dit
	m map[string][]float32
}

func (f *fakeDit) shape(name string) []int {
	c := f.c
	E, D := c.Hidden, c.HeadDim
	switch {
	case strings.HasSuffix(name, "all_x_embedder.2-1.weight"):
		return []int{E, c.Latent}
	case strings.HasSuffix(name, "all_x_embedder.2-1.bias"):
		return []int{E}
	case strings.HasSuffix(name, "all_final_layer.2-1.linear.weight"):
		return []int{c.Latent, E}
	case strings.HasSuffix(name, "all_final_layer.2-1.linear.bias"):
		return []int{c.Latent}
	case strings.HasSuffix(name, "cap_embedder.0.weight"):
		return []int{c.CapFeat}
	case strings.HasSuffix(name, "cap_embedder.1.weight"):
		return []int{E, c.CapFeat}
	case strings.HasSuffix(name, "cap_embedder.1.bias"):
		return []int{E}
	case strings.Contains(name, "norm_q") || strings.Contains(name, "norm_k"):
		return []int{D}
	case strings.Contains(name, "_norm"):
		return []int{E}
	case strings.HasSuffix(name, "w1.weight") || strings.HasSuffix(name, "w3.weight"):
		return []int{c.MLP, E}
	case strings.HasSuffix(name, "w2.weight"):
		return []int{E, c.MLP}
	case strings.Contains(name, "attention.to_"):
		return []int{E, E}
	}
	return nil
}

func (f *fakeDit) Get(name string) ([]float32, []int, error) {
	sh := f.shape(name)
	if sh == nil {
		return nil, nil, fmt.Errorf("fake: no %s", name)
	}
	if v, ok := f.m[name]; ok {
		return v, sh, nil
	}
	n := 1
	for _, d := range sh {
		n *= d
	}
	rng := rand.New(rand.NewSource(int64(len(f.m) + 1)))
	v := make([]float32, n)
	s := 1 / math.Sqrt(float64(sh[len(sh)-1]))
	norm := len(sh) == 1 && !strings.HasSuffix(name, ".bias")
	for i := range v {
		v[i] = float32(rng.NormFloat64() * s)
		if norm {
			v[i] = 1 + 0.1*float32(rng.NormFloat64())
		}
	}
	f.m[name] = v
	return v, sh, nil
}

func (f *fakeDit) Rows(string, int, int) ([]float32, error) { return nil, fmt.Errorf("fake: no rows") }
func (f *fakeDit) Source() string                           { return "fake" }
func (f *fakeDit) Close() error                             { return nil }

// runPart writes p as a Core ML package and runs it with the CPU interpreter.
func runPart(t *testing.T, p *Part, w llm.Weights, in map[string]milcpu.Tensor) []float32 {
	t.Helper()
	path := filepath.Join(t.TempDir(), p.Name+".mlpackage")
	if _, err := llm.WritePart(path, p, w, llm.Options{Backend: llm.BackendCoreML, Format: "fp16"}, nil); err != nil {
		t.Fatal(err)
	}
	prog, closer, err := milcpu.OpenPackage(path)
	if err != nil {
		t.Fatal(err)
	}
	defer closer.Close()
	out, err := prog.Run(in, milcpu.Options{})
	if err != nil {
		t.Fatal(err)
	}
	return out["y"].Data
}

// The DiT's groups over Fixed rows (Qualcomm's: one set for every size and edit) give the
// patches' output of the groups over the picture's own rows: zeros past the frames' rows, their
// rotary rows zero, their keys masked out of the noise refiner's attention and the layers', with
// the caption's pads.
func TestDitFixedRows(t *testing.T) {
	c := Dit{Width: 64, Height: 64, Hidden: 32, Heads: 2, HeadDim: 16, MLP: 64, Latent: 8, Layers: 2, Refiners: 1,
		Axes: []int{4, 6, 6}, AxesLens: []int{64, 64, 64}, Theta: 256, Eps: 1e-6, CapRows: 8}
	const rows, capLen = 24, 5
	w := &fakeDit{c: c, m: map[string][]float32{}}
	rng := rand.New(rand.NewSource(3))
	randn := func(n int, s float64) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * s)
		}
		return v
	}
	E, F, R, D := c.Hidden, c.FrameRows(), c.Rows(), c.HeadDim
	x, capRows := randn(F*c.Latent, 1), randn(c.CapRows*E, 0.3)
	mods0, mods1 := randn(DitMods(c, 0, 1)*E, 0.3), randn(DitMods(c, 1, 1)*E, 0.3)
	cos, sin := Rope(c, capLen)
	kb := KeyBias(c, capLen)
	tensor := func(v []float32, shape ...int) milcpu.Tensor { return milcpu.Tensor{Shape: shape, Data: v} }
	// the picture's own rows
	common := func(m map[string]milcpu.Tensor) map[string]milcpu.Tensor {
		m["cos"], m["sin"] = tensor(cos, 1, R, 1, D), tensor(sin, 1, R, 1, D)
		m["kbias"] = tensor(kb, 1, 1, 1, c.CapRows)
		return m
	}
	h := runPart(t, DitGroup(c, 0, 1), w, common(map[string]milcpu.Tensor{"x": tensor(x, 1, F, c.Latent),
		"cap": tensor(capRows, 1, c.CapRows, E), "mods": tensor(mods0, 1, DitMods(c, 0, 1), E)}))
	want := runPart(t, DitGroup(c, 1, 1), w, common(map[string]milcpu.Tensor{"x": tensor(h, 1, R, E),
		"mods": tensor(mods1, 1, DitMods(c, 1, 1), E)}))
	// over the fixed rows
	fc := c
	fc.Fixed, fc.QChunk = rows, 8
	FR := rows + c.CapRows
	pad := func(v []float32, width int) []float32 {
		out := make([]float32, FR*width)
		copy(out, v[:F*width])
		copy(out[rows*width:], v[F*width:])
		return out
	}
	mask := make([]float32, FR)
	for i := F; i < rows; i++ {
		mask[i] = -1e4
	}
	copy(mask[rows:], kb)
	px := make([]float32, rows*c.Latent)
	copy(px, x)
	fcommon := func(m map[string]milcpu.Tensor) map[string]milcpu.Tensor {
		m["cos"], m["sin"] = tensor(pad(cos, D), 1, FR, 1, D), tensor(pad(sin, D), 1, FR, 1, D)
		m["mask"] = tensor(mask, 1, 1, 1, FR)
		return m
	}
	fh := runPart(t, DitGroup(fc, 0, 1), w, fcommon(map[string]milcpu.Tensor{"x": tensor(px, 1, rows, c.Latent),
		"cap": tensor(capRows, 1, c.CapRows, E), "mods": tensor(mods0, 1, DitMods(c, 0, 1), E)}))
	got := runPart(t, DitGroup(fc, 1, 1), w, fcommon(map[string]milcpu.Tensor{"x": tensor(fh, 1, FR, E),
		"mods": tensor(mods1, 1, DitMods(c, 1, 1), E)}))
	if len(got) != rows*c.Latent {
		t.Fatalf("%d values, want the fixed rows' %d", len(got), rows*c.Latent)
	}
	got = got[:len(want)]
	var num, den float64
	for i := range want {
		d := float64(got[i] - want[i])
		num, den = num+d*d, den+float64(want[i])*float64(want[i])
	}
	if rel := math.Sqrt(num / den); rel > 1e-2 {
		t.Errorf("the output over %d fixed rows is %.3g off the picture's own rows' (relative RMS)", rows, rel)
	} else {
		t.Logf("relative RMS %.2g", rel)
	}
	if n := DitGroup(fc, 0, 1).Name; n != "dit_00_f24_c8" {
		t.Errorf("the group over fixed rows is named %s", n)
	}
}

// The caption's program with the heads together (QChunk: the Hexagon NPU's, whose exp of the
// pads' mask is NaN in the Neural Engine's form) gives what the Neural Engine's form gives.
func TestDitCapHeadsTogether(t *testing.T) {
	c := Dit{Width: 64, Height: 64, Hidden: 32, Heads: 2, HeadDim: 16, MLP: 64, Latent: 8, CapFeat: 24, Layers: 2, Refiners: 2,
		Axes: []int{4, 6, 6}, AxesLens: []int{64, 64, 64}, Theta: 256, Eps: 1e-6, CapRows: CapQueries + 32}
	w := &fakeDit{c: c, m: map[string][]float32{}}
	rng := rand.New(rand.NewSource(5))
	randn := func(n int, s float64) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * s)
		}
		return v
	}
	const capLen = CapQueries + 10
	cos, sin := CaptionRope(c, capLen)
	in := map[string]milcpu.Tensor{
		"c1":    {Shape: []int{1, CapQueries, c.CapFeat}, Data: randn(CapQueries*c.CapFeat, 1)},
		"c2":    {Shape: []int{1, c.TextRows(), c.Hidden}, Data: randn(c.TextRows()*c.Hidden, 1)},
		"cos":   {Shape: []int{1, c.CapRows, 1, c.HeadDim}, Data: cos},
		"sin":   {Shape: []int{1, c.CapRows, 1, c.HeadDim}, Data: sin},
		"kbias": {Shape: []int{1, 1, 1, c.CapRows}, Data: KeyBias(c, capLen)},
	}
	want := runPart(t, DitCap(c), w, in)
	hc := c
	hc.QChunk = 128
	got := runPart(t, DitCap(hc), w, in)
	var num, den float64
	for i := range want {
		d := float64(got[i] - want[i])
		num, den = num+d*d, den+float64(want[i])*float64(want[i])
	}
	if rel := math.Sqrt(num / den); rel > 1e-2 || math.IsNaN(rel) {
		t.Errorf("the caption with the heads together is %.3g off the Neural Engine's form", rel)
	} else {
		t.Logf("relative RMS %.2g", rel)
	}
}
