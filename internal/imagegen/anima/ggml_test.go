package anima

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/imagegen/hostmath"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
)

// TestGGMLDevices runs a step of the DiT at 1024 x 1024 on HTP0 and on the CPU device from the
// ggml-hexagon package BONSAIAI_TEST_ANIMA_GGML, under the conditioning of a dump
// (bonsaiai-image generate --dump's cond.bin, BONSAIAI_TEST_ANIMA_COND), on noise at the sigma
// ANIMA_SIGMA (0.955): the outputs' cosine, NaN, infinities and the largest magnitude.
func TestGGMLDevices(t *testing.T) {
	path, condPath := os.Getenv("BONSAIAI_TEST_ANIMA_GGML"), os.Getenv("BONSAIAI_TEST_ANIMA_COND")
	if path == "" || condPath == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_ANIMA_GGML, BONSAIAI_TEST_ANIMA_COND or " + ggml.EnvDir + " not set")
	}
	raw, err := os.ReadFile(condPath)
	if err != nil {
		t.Fatal(err)
	}
	cond := make([]float32, len(raw)/2)
	for i := range cond {
		cond[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[2*i:])) << 16)
	}
	sigma := 0.955
	if v, err := strconv.ParseFloat(os.Getenv("ANIMA_SIGMA"), 64); err == nil {
		sigma = v
	}
	const gh, gw = 64, 64
	r := rand.New(rand.NewPCG(7, 7))
	patches := make([]float32, gh*gw*ggmldec.AnimaPatchDim)
	for i := range patches {
		patches[i] = float32(r.NormFloat64())
	}
	tproj := hostmath.Sinusoid(sigma, ggmldec.AnimaTimeIn)
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	run := func(dev string) []float32 {
		d, err := l.DeviceByName(dev)
		if err != nil {
			t.Fatal(err)
		}
		be, err := l.Open(d)
		if err != nil {
			t.Fatal(err)
		}
		defer l.Close(be)
		m, err := ggmldec.OpenAnima(l, be, path)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		y, err := m.Step(gh, gw, patches, tproj, cond)
		if err != nil {
			t.Fatal(err)
		}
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
		t.Logf("%s: %d values, %d NaN, %d inf, the largest %.4g (splits %d)", dev, len(y), nan, inf, big, m.Splits())
		return y
	}
	h, c := run("HTP0"), run("CPU")
	var ab, aa, bb float64
	for i := range h {
		if h[i] != h[i] || math.IsInf(float64(h[i]), 0) {
			continue
		}
		ab += float64(h[i]) * float64(c[i])
		aa += float64(h[i]) * float64(h[i])
		bb += float64(c[i]) * float64(c[i])
	}
	t.Logf("cosine %.5f", ab/math.Sqrt(aa*bb))
}
