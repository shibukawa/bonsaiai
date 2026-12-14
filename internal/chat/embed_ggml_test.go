package chat

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
)

// TestEmbedGGMLAgainstQNN embeds texts with the ggml-hexagon package in BONSAIAI_TEST_EMBED_GGML
// and with QNN's programs of the store's record under BONSAIAI_TEST_EMBED_QNN (the cache's root:
// models/plamo-embedding-1b/qnn, tables.safetensors, the checkpoint's config.json): each text's
// cosine between the two, and the time of a text on each.
func TestEmbedGGMLAgainstQNN(t *testing.T) {
	gdir, root := os.Getenv("BONSAIAI_TEST_EMBED_GGML"), os.Getenv("BONSAIAI_TEST_EMBED_QNN")
	if gdir == "" || root == "" || os.Getenv(ggml.EnvDir) == "" {
		t.Skip("BONSAIAI_TEST_EMBED_GGML, BONSAIAI_TEST_EMBED_QNN or " + ggml.EnvDir + " not set")
	}
	ctx := context.Background()
	g, err := LoadEmbedderGGML(ctx, gdir, "plamo-embedding-1b", nil)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	q, err := LoadEmbedder(ctx, EmbedConfig{
		Packages: []string{
			filepath.Join(root, "models/plamo-embedding-1b/qnn/embed-r1-fp16-s128.mlpackage"),
			filepath.Join(root, "models/plamo-embedding-1b/qnn/embed-r1-fp16-s1024.mlpackage"),
		},
		ModelConfig: filepath.Join(root, "original/pfnet/plamo-embedding-1b/config.json"),
		Weights:     filepath.Join(root, "models/plamo-embedding-1b/tables.safetensors"),
		Backend:     "qnn", CacheDir: root,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer q.Close()
	long := ""
	for range 40 {
		long += "日本の首都は東京で、人口はおよそ千四百万人です。"
	}
	texts := []struct {
		s     string
		query bool
	}{
		{"日本の首都はどこですか？", true},
		{"東京は日本の首都です。", false},
		{"大阪はたこ焼きで有名な街です。", false},
		{"The quick brown fox jumps over the lazy dog.", false},
		{"機械学習モデルをNPUで高速に動かす方法", true},
		{long, false},
	}
	var ge, qe [][]float32
	var gt, qt time.Duration
	for _, x := range texts {
		a, err := g.Embed(ctx, x.s, x.query, true)
		if err != nil {
			t.Fatal(err)
		}
		b, err := q.Embed(ctx, x.s, x.query, true)
		if err != nil {
			t.Fatal(err)
		}
		// again for the warm time
		a2, _ := g.Embed(ctx, x.s, x.query, true)
		b2, _ := q.Embed(ctx, x.s, x.query, true)
		gt += a2.Time
		qt += b2.Time
		c := Cosine(a.Vector, b.Vector)
		t.Logf("%d tokens: cosine %.5f; ggml %v, QNN %v", a.Tokens, c, a2.Time, b2.Time)
		if c < 0.99 {
			t.Errorf("%q: ggml and QNN differ (%.4f)", x.s[:min(len(x.s), 30)], c)
		}
		ge, qe = append(ge, a.Vector), append(qe, b.Vector)
	}
	for _, j := range []int{1, 2, 3} {
		t.Logf("query 0 · text %d: ggml %.4f, QNN %.4f", j, Cosine(ge[0], ge[j]), Cosine(qe[0], qe[j]))
	}
	t.Logf("warm totals: ggml %v, QNN %v", gt, qt)
}
