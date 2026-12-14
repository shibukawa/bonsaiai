package depth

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

// TestGGMLVitAgainstProgram writes the DA3 checkpoint in BONSAIAI_TEST_DA3_CKPT's backbone as a
// GGUF (with its config.json) into a temporary folder and estimates a picture's depth with the
// export in BONSAIAI_TEST_DA3_EXPORT (its programs, QNN's) whole, and with its ViT on ggml's
// graphs: the cosine of the features and of the depths, and the times.
func TestGGMLVitAgainstProgram(t *testing.T) {
	ck, ex := os.Getenv("BONSAIAI_TEST_DA3_CKPT"), os.Getenv("BONSAIAI_TEST_DA3_EXPORT")
	if ck == "" || ex == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_DA3_CKPT, BONSAIAI_TEST_DA3_EXPORT or " + ggml.EnvDir + " not set")
	}
	dir := t.TempDir()
	if err := ggmldec.WriteDinoGGUF(ck, GGMLPrefix, filepath.Join(dir, GGMLFile)); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(ck, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644)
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
	run := func(ggmlDir string) (*Result, []float32) {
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
			t.Logf("ggml %v, run %d: %v", ggmlDir != "", i, time.Since(t0))
		}
		s := e.cur
		feats, err := s.prog.vit.Run(ctx, map[string][]float32{"patches": s.Patches(img)})
		if err != nil {
			t.Fatal(err)
		}
		return r, feats
	}
	rq, fq := run("")
	rg, fg := run(dir)
	t.Logf("features: cosine %.5f (%d and %d values)", cos32(fq, fg), len(fq), len(fg))
	t.Logf("depth: cosine %.5f", cos32(rq.Depth, rg.Depth))
	if cos32(rq.Depth, rg.Depth) < 0.99 {
		t.Errorf("the depths differ")
	}
}

func cos32(a, b []float32) float64 {
	var ab, aa, bb float64
	for i := range min(len(a), len(b)) {
		ab += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	return ab / math.Sqrt(aa*bb)
}
