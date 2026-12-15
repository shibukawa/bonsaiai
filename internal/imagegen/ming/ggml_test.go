package ming

import (
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming/mil"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
)

// TestGGMLDevices runs the caption's graph and a step at 1024 x 1024 on HTP0 and on the CPU device
// from the ggml-hexagon package BONSAIAI_TEST_MING_GGML, with the modulations of the export
// BONSAIAI_TEST_MING_EXPORT's checkpoint at sigma 0.9 and random caption rows: the outputs' cosine,
// NaN, infinities and largest magnitude. MING_STOP ends the step before that layer.
func TestGGMLDevices(t *testing.T) {
	export, pkg := os.Getenv("BONSAIAI_TEST_MING_EXPORT"), os.Getenv("BONSAIAI_TEST_MING_GGML")
	if export == "" || pkg == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_MING_EXPORT, BONSAIAI_TEST_MING_GGML or " + ggml.EnvDir + " not set")
	}
	ggmldec.MingStop, _ = strconv.Atoi(os.Getenv("MING_STOP"))
	root := filepath.Join(export, ImageDir)
	const capRows, capLen = 512, mil.CapQueries + 40
	c, err := mil.ReadDit(root, 1024, 1024, capRows)
	if err != nil {
		t.Fatal(err)
	}
	te, err := readTimeEmbed(root, c)
	if err != nil {
		t.Fatal(err)
	}
	mods := te.mods(c, 1-0.9)
	r := rand.New(rand.NewPCG(7, 7))
	randn := func(n int, s float64) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64() * s)
		}
		return v
	}
	c1 := randn(mil.CapQueries*c.CapFeat, 1)
	c2 := make([]float32, c.TextRows()*c.Hidden)
	copy(c2, randn((capLen-mil.CapQueries)*c.Hidden, 1))
	x := randn(c.ImageRows()*c.Latent, 1)
	rows := ggmldec.MingRows{GH: c.GH(), GW: c.GW(), Frames: 1, Cap: capRows, CapLen: capLen}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	stats := func(name string, y []float32) {
		nan, inf, big := 0, 0, 0.0
		for _, v := range y {
			switch {
			case v != v:
				nan++
			case math.IsInf(float64(v), 0):
				inf++
			default:
				big = max(big, math.Abs(float64(v)))
			}
		}
		t.Logf("%s: %d values, %d NaN, %d inf, the largest %.4g", name, len(y), nan, inf, big)
	}
	run := func(dev string) (capOut, y []float32) {
		d, err := l.DeviceByName(dev)
		if err != nil {
			t.Fatal(err)
		}
		be, err := l.Open(d)
		if err != nil {
			t.Fatal(err)
		}
		defer l.Close(be)
		m, err := ggmldec.OpenMing(l, be, filepath.Join(pkg, GGMLFile))
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		if capOut, err = m.Cap(rows, c1, c2); err != nil {
			t.Fatal(err)
		}
		if y, err = m.Step(rows, x, capOut, mods); err != nil {
			t.Fatal(err)
		}
		stats(dev+" cap", capOut)
		stats(dev+" step", y)
		return capOut, y
	}
	hc, hy := run("HTP0")
	cc, cy := run("CPU")
	t.Logf("cap cosine %.5f, step cosine %.5f", cosine(hc, cc), cosine(hy, cy))
}

func cosine(a, b []float32) float64 {
	var ab, aa, bb float64
	for i := range a {
		if a[i] != a[i] || b[i] != b[i] || math.IsInf(float64(a[i]), 0) {
			continue
		}
		ab += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	return ab / math.Sqrt(aa*bb)
}
