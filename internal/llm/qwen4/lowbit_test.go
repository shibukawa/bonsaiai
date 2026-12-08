package qwen4

import (
	"io"
	"math"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
)

// The release's experts as the host runs them: the derived checkpoint's MXFP4 of them,
// dequantized, is near them row for row (the gate and up interleaved alike).
func TestReleaseExperts(t *testing.T) {
	src, c := tinyRelease(t)
	out := filepath.Join(t.TempDir(), "derived")
	if err := DeriveMXFP4(qwen35.DirSource(src), "test", out, io.Discard); err != nil {
		t.Fatal(err)
	}
	r, err := OpenReleaseExperts(src)
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	rec := &experts.HostRecord{Checkpoint: filepath.Join(out, "model.safetensors.index.json"), Act: c.ExpertAct(), Layers: map[int]experts.MXFP4{}}
	for _, l := range c.RoutedLayers() {
		rec.Layers[l] = c.HostExperts(l)
	}
	h, err := experts.OpenHostWith(rec, c.ExpertShape(), experts.Placement{Unwired: true})
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	m := experts.MXFP4Rows(h)
	H, I := c.HiddenSize, c.MoEIntermediate
	l, e := c.RoutedLayers()[len(c.RoutedLayers())-1], c.NumExperts-1
	for _, k := range []struct {
		n    int
		rel  func(int, int, []float32) error
		mxfp func(int, int, []float32) error
	}{{2 * I * H, r.GateUp, m.GateUp}, {H * I, r.Down, m.Down}} {
		a, b := make([]float32, k.n), make([]float32, k.n)
		if err := k.rel(l, e, a); err != nil {
			t.Fatal(err)
		}
		if err := k.mxfp(l, e, b); err != nil {
			t.Fatal(err)
		}
		var d, n float64
		for i := range a {
			d += float64(a[i]-b[i]) * float64(a[i]-b[i])
			n += float64(a[i]) * float64(a[i])
		}
		if rel := math.Sqrt(d / n); rel > 0.2 || n == 0 {
			t.Errorf("%d values: relative error %.3f against MXFP4", k.n, rel)
		}
	}
}
