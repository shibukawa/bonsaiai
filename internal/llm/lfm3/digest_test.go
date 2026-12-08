package lfm3

import (
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks/blockstest"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// The programs BuildCached writes, byte for byte, in each option set (blockstest) and LFM3's own:
// PostScale, HiddenOut, a cache in chunks (llm.CacheChunks) and a d1 model. A refactoring that
// must not change them keeps testdata/build-digests.txt as it is.
func TestBuildDigests(t *testing.T) {
	type lcase struct {
		name string
		opts Options
	}
	c := tinyConfig()
	var cs []lcase
	for _, k := range blockstest.Cases(c.NumLayers, c.PagedLayers()) {
		cs = append(cs, lcase{k.Name, Options{Options: k.Opts}})
	}
	cs = append(cs,
		lcase{"post-scale cache q4", Options{Options: llm.Options{Seq: 4, Cache: 8}, PostScale: 64}},
		lcase{"hidden-out cache q4", Options{Options: llm.Options{Seq: 4, Cache: 8}, HiddenOut: true}},
		lcase{"hidden-out hidden cache q4", Options{Options: llm.Options{Seq: 4, Cache: 8, Hidden: true}, HiddenOut: true}},
		lcase{"chunked cache q2", Options{Options: llm.Options{Seq: 2, Cache: llm.CacheChunkOver + 40, Format: "fp16"}}},
	)
	got := map[string]string{}
	for _, k := range cs {
		got[k.name] = blockstest.Digest(t, func(b *mlpackage.Builder) ([]mlpackage.Feature, []mlpackage.Feature, error) {
			return BuildCached(b, c, llm.NewSynthetic(c), k.opts)
		})
	}
	d1 := tinyConfig()
	d1.D1 = true
	d1.LayerTypes = []string{"conv", "full_attention", "full_attention"}
	got["d1 s6"] = blockstest.Digest(t, func(b *mlpackage.Builder) ([]mlpackage.Feature, []mlpackage.Feature, error) {
		return BuildCached(b, d1, llm.NewSynthetic(d1), Options{Options: llm.Options{Seq: 6}})
	})
	got["step inputs"] = blockstest.StepDigest(c.StepInputs, 2, 8, llm.CacheChunkOver+40)
	got["paged step inputs"] = blockstest.StepDigest(c.PagedStepInputs, 2, 8, llm.CacheChunkOver+40)
	blockstest.Golden(t, "testdata/build-digests.txt", got)
}
