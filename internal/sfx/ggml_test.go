package sfx

import (
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
)

// TestGGMLDevices runs the DiT's velocity over 1500 frames on HTP0 and on the CPU device from the
// ggml-hexagon package BONSAIAI_TEST_SFX_GGML, with the timing of the tables BONSAIAI_TEST_SFX_TABLES
// (TablesFile) at the timesteps of SFX_TIMESTEPS (comma separated, default 950,500,50,10) and
// random latents and context: NaN, infinities, the largest magnitude and the cosine. SFX_STOP ends
// the graph after that many blocks (ggmldec.WanStop).
func TestGGMLDevices(t *testing.T) {
	pkg, tables := os.Getenv("BONSAIAI_TEST_SFX_GGML"), os.Getenv("BONSAIAI_TEST_SFX_TABLES")
	if pkg == "" || tables == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_SFX_GGML, BONSAIAI_TEST_SFX_TABLES or " + ggml.EnvDir + " not set")
	}
	ggmldec.WanStop, _ = strconv.Atoi(os.Getenv("SFX_STOP"))
	ggmldec.WanStopPart, _ = strconv.Atoi(os.Getenv("SFX_STOP_PART"))
	w, err := OpenWeights(nil, map[string][]string{"": {tables}})
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	timing, err := LoadTiming(w, "dit.")
	if err != nil {
		t.Fatal(err)
	}
	steps := []float64{950, 500, 50, 10}
	if v := os.Getenv("SFX_TIMESTEPS"); v != "" {
		steps = nil
		for _, f := range splitComma(v) {
			n, _ := strconv.ParseFloat(f, 64)
			steps = append(steps, n)
		}
	}
	r := rand.New(rand.NewPCG(7, 7))
	randn := func(n int, s float64) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64() * s)
		}
		return v
	}
	x, ctx := randn(Frames*ggmldec.WanLatent, 1), randn(TextRows*DitDim, 0.5)
	var mod []float32
	if p := os.Getenv("SFX_INPUTS"); p != "" { // a call's inputs saved (PREFIX.x, .ctx, .mod)
		read := func(ext string) []float32 {
			b, err := os.ReadFile(p + ext)
			if err != nil {
				t.Fatal(err)
			}
			v := make([]float32, len(b)/4)
			for i := range v {
				v[i] = math.Float32frombits(uint32(b[4*i]) | uint32(b[4*i+1])<<8 | uint32(b[4*i+2])<<16 | uint32(b[4*i+3])<<24)
			}
			return v
		}
		x, ctx, mod = read(".x"), read(".ctx"), read(".mod")
		steps = []float64{0}
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	run := func(dev string) [][]float32 {
		d, err := l.DeviceByName(dev)
		if err != nil {
			t.Fatal(err)
		}
		be, err := l.Open(d)
		if err != nil {
			t.Fatal(err)
		}
		defer l.Close(be)
		m, err := ggmldec.OpenWan(l, be, filepath.Join(pkg, GGMLFile))
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		t.Logf("%s t=: the attentions' score divisors %v", dev, m.Divisors)
		var out [][]float32
		for _, ts := range steps {
			md := mod
			if md == nil {
				temb, tmod := timing.Embed(ts)
				md = timing.Mod(0, DitLayers, temb, tmod)
			}
			v, err := m.Velocity(x, ctx, md)
			if err != nil {
				t.Fatal(err)
			}
			t0 := time.Now() // the call again, its graph made: a step's time
			if _, err := m.Velocity(x, ctx, md); err != nil {
				t.Fatal(err)
			}
			t.Logf("%s t=%g: a call %v", dev, ts, time.Since(t0).Round(time.Millisecond))
			nan, inf, big := 0, 0, 0.0
			for _, y := range v {
				switch {
				case y != y:
					nan++
				case math.IsInf(float64(y), 0):
					inf++
				default:
					big = max(big, math.Abs(float64(y)))
				}
			}
			t.Logf("%s t=%g: %d NaN, %d inf, largest %.4g", dev, ts, nan, inf, big)
			out = append(out, v)
		}
		return out
	}
	h, c := run("HTP0"), run("CPU")
	for i, ts := range steps {
		var ab, aa, bb float64
		for j := range h[i] {
			if h[i][j] != h[i][j] || math.IsInf(float64(h[i][j]), 0) {
				continue
			}
			ab += float64(h[i][j]) * float64(c[i][j])
			aa += float64(h[i][j]) * float64(h[i][j])
			bb += float64(c[i][j]) * float64(c[i][j])
		}
		t.Logf("t=%g: cosine %.5f", ts, ab/math.Sqrt(aa*bb))
	}
}

func splitComma(s string) []string {
	var out []string
	start := 0
	for i := 0; i <= len(s); i++ {
		if i == len(s) || s[i] == ',' {
			out = append(out, s[start:i])
			start = i + 1
		}
	}
	return out
}
