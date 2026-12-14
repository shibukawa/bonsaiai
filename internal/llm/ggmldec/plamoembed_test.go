package ggmldec

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/ggml"
)

// TestPlamoEmbedAgainstCPU writes PLaMo-Embedding's checkpoint in BONSAIAI_TEST_PLAMO_EMBED_CKPT
// as a GGUF into BONSAIAI_TEST_PLAMO_EMBED_GGML (when it has none) and reads token sequences of
// several lengths on HTP0 and on the CPU device: the cosine of their mean hidden states, and of
// each row's.
func TestPlamoEmbedAgainstCPU(t *testing.T) {
	ck, dir := os.Getenv("BONSAIAI_TEST_PLAMO_EMBED_CKPT"), os.Getenv("BONSAIAI_TEST_PLAMO_EMBED_GGML")
	if ck == "" || dir == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_PLAMO_EMBED_CKPT, BONSAIAI_TEST_PLAMO_EMBED_GGML or " + ggml.EnvDir + " not set")
	}
	path := filepath.Join(dir, "model.gguf")
	if _, err := os.Stat(path); err != nil {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := WritePlamoEmbedGGUF(ck, path); err != nil {
			t.Fatal(err)
		}
	}
	l, err := ggml.Load("")
	if err != nil {
		t.Fatal(err)
	}
	open := func(name string) *PlamoEmbed {
		d, err := l.DeviceByName(name)
		if err != nil {
			t.Fatal(err)
		}
		be, err := l.Open(d)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { l.Close(be) })
		m, err := OpenPlamoEmbed(l, be, path)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(m.Close)
		return m
	}
	h, c := open("HTP0"), open("CPU")
	d := h.Cfg.Hidden
	for _, n := range []int{5, 40, 128, 700, 7, 3000, 30} { // buckets again after others
		ids := make([]int32, n)
		ids[0] = 1 // <|startoftext|>
		for i := 1; i < n; i++ {
			ids[i] = int32(1000 + (i*7919)%40000)
		}
		yh, err := h.Hidden(ids)
		if err != nil {
			t.Fatal(err)
		}
		yc, err := c.Hidden(ids)
		if err != nil {
			t.Fatal(err)
		}
		mean := func(y []float32) []float64 {
			s := make([]float64, d)
			for r := 1; r < n; r++ {
				for j := range d {
					s[j] += float64(y[r*d+j])
				}
			}
			return s
		}
		worst := 1.0
		for r := range n {
			worst = math.Min(worst, cos64(f64(yh[r*d:(r+1)*d]), f64(yc[r*d:(r+1)*d])))
		}
		got := cos64(mean(yh), mean(yc))
		t.Logf("%d tokens: mean cosine %.6f, rows' worst %.5f (HTP splits %d)", n, got, worst, h.Splits())
		if got < 0.998 { // the HTP's W8A8 matrix products (0.9988-0.9991 against QNN's fp16 programs)
			t.Errorf("%d tokens: HTP0 and the CPU differ (%.5f)", n, got)
		}
	}
	t.Logf("HTP %v in %d calls, CPU %v in %d", h.Time, h.Calls, c.Time, c.Calls)
}

func f64(x []float32) []float64 {
	o := make([]float64, len(x))
	for i, v := range x {
		o[i] = float64(v)
	}
	return o
}

func cos64(a, b []float64) float64 {
	var ab, aa, bb float64
	for i := range a {
		ab += a[i] * b[i]
		aa += a[i] * a[i]
		bb += b[i] * b[i]
	}
	return ab / math.Sqrt(aa*bb)
}
