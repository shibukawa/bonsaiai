package siglip

import (
	"image"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/llm/ggmldec"
)

// TestGGMLAgainstCPU runs the SigLIP 2 checkpoint in BONSAIAI_TEST_SIGLIP_CKPT (written as a
// GGUF into BONSAIAI_TEST_SIGLIP_GGML when that has none) on HTP0 and on the CPU device: the
// cosine of their picture and text embeddings, and the default labels' top 5 on HTP0.
func TestGGMLAgainstCPU(t *testing.T) {
	ck, dir := os.Getenv("BONSAIAI_TEST_SIGLIP_CKPT"), os.Getenv("BONSAIAI_TEST_SIGLIP_GGML")
	if ck == "" || dir == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_SIGLIP_CKPT, BONSAIAI_TEST_SIGLIP_GGML or " + ggml.EnvDir + " not set")
	}
	if _, err := os.Stat(filepath.Join(dir, GGMLFile)); err != nil {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := ggmldec.WriteSiglipGGUF(ck, filepath.Join(dir, GGMLFile)); err != nil {
			t.Fatal(err)
		}
		for _, f := range []string{"config.json", "tokenizer.json"} {
			b, err := os.ReadFile(filepath.Join(ck, f))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, f), b, 0o644); err != nil {
				t.Fatal(err)
			}
		}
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
	labels := DefaultLabels()
	texts := make([]string, len(labels))
	for i, l := range labels {
		texts[i] = "This is a photo of " + l + "."
	}
	type run struct {
		img   []float32
		texts [][]float32
		m     *GGML
	}
	do := func(dev string) run {
		m, err := openGGML(t.Context(), dir, filepath.Base(ck), dev)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		e, err := m.Image(t.Context(), img)
		if err != nil {
			t.Fatal(err)
		}
		ts, err := m.Texts(t.Context(), texts)
		if err != nil {
			t.Fatal(err)
		}
		first, ttexts := m.s.VisionTime, m.s.TextTime
		for range 4 {
			if _, err := m.Image(t.Context(), img); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := m.Texts(t.Context(), texts[:GGMLLabels]); err != nil {
			t.Fatal(err)
		}
		v, tx := m.s.Splits()
		t.Logf("%s: splits %d %d; picture %v (then %v each), %d texts %v (then %d in %v)", dev, v, tx, first, (m.s.VisionTime-first)/4,
			len(texts), ttexts, GGMLLabels, m.s.TextTime-ttexts)
		return run{e, ts, m}
	}
	h, c := do("HTP0"), do("CPU")
	worst := 1.0
	for i := range texts {
		worst = math.Min(worst, Dot(h.texts[i], c.texts[i]))
	}
	t.Logf("picture cosine %.5f, texts' worst %.5f", Dot(h.img, c.img), worst)
	for i, s := range h.m.Rank(h.img, labels, h.texts)[:5] {
		t.Logf("HTP %d: %s %.4f", i, s.Label, s.Score)
	}
	for i, s := range c.m.Rank(c.img, labels, c.texts)[:5] {
		t.Logf("CPU %d: %s %.4f", i, s.Label, s.Score)
	}
	if Dot(h.img, c.img) < 0.99 || worst < 0.99 {
		t.Errorf("HTP0 and the CPU differ")
	}
}
