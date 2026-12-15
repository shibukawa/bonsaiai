package moge

import (
	"context"
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
)

// TestGGMLAgainstProgram writes the encoder of the MoGe-2 checkpoint BONSAIAI_TEST_MOGE_PT
// (model.pt) as a GGUF into a temporary folder and estimates a picture with the export in
// BONSAIAI_TEST_MOGE_EXPORT (QNN's programs) whole, and with its encoder on ggml's graphs: the
// cosine of the depths (where both are finite) and the times.
func TestGGMLAgainstProgram(t *testing.T) {
	pt, ex := os.Getenv("BONSAIAI_TEST_MOGE_PT"), os.Getenv("BONSAIAI_TEST_MOGE_EXPORT")
	if pt == "" || ex == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_MOGE_PT, BONSAIAI_TEST_MOGE_EXPORT or " + ggml.EnvDir + " not set")
	}
	dir := t.TempDir()
	if err := ggmldec.WriteMoGeGGUF(pt, filepath.Join(dir, GGMLFile)); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filepath.Join("..", "..", "..", "tools", "coreai", "prebuiltcheck", "testdata", "dog.png"))
	if err != nil {
		t.Fatal(err)
	}
	img, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	dev, _, err := llm.OpenDevice(ctx, "qnn", cache.Root())
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	run := func(ggmlDir string) *Result {
		e, err := Open(ctx, dev, ex)
		if err != nil {
			t.Fatal(err)
		}
		defer e.Close()
		var r *Result
		for i := range 3 {
			t0 := time.Now()
			if ggmlDir != "" {
				r, err = e.EstimateGGML(ctx, img, ggmlDir)
			} else {
				r, err = e.Estimate(ctx, img)
			}
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("ggml %v, run %d: %v (fov %.1f)", ggmlDir != "", i, time.Since(t0), r.FovX)
		}
		return r
	}
	rq := run("")
	rg := run(dir)
	var ab, aa, bb float64
	agree := 0
	for i := range rq.Depth {
		if rq.Mask[i] == rg.Mask[i] {
			agree++
		}
		a, b := float64(rq.Depth[i]), float64(rg.Depth[i])
		if math.IsInf(a, 0) || math.IsInf(b, 0) {
			continue
		}
		ab, aa, bb = ab+a*b, aa+a*a, bb+b*b
	}
	c := ab / math.Sqrt(aa*bb)
	t.Logf("depth: cosine %.5f; masks agree on %d of %d pixels; fov %.2f and %.2f", c, agree, len(rq.Depth), rq.FovX, rg.FovX)
	if c < 0.99 {
		t.Errorf("the depths differ")
	}
}
