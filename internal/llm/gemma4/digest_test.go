package gemma4

import (
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks/blockstest"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// The programs Build writes, byte for byte, in each option set (blockstest), with the layers that
// reuse earlier keys and values (from layer 3) in parts of their own: a refactoring that must not
// change them keeps testdata/build-digests.txt as it is.
func TestBuildDigests(t *testing.T) {
	c := tinyConfig(t)
	w := newWeights(c)
	cs := blockstest.Cases(c.NumLayers, c.PagedLayers())
	for _, k := range []blockstest.Case{
		{Name: "shared s6 layers 0..3", Opts: llm.Options{Seq: 6, Layers: 3, Format: "fp16"}},
		{Name: "shared s6 layers 3..", Opts: llm.Options{Seq: 6, Start: 3, Format: "fp16"}},
		{Name: "shared cache q4 layers 0..3 lastrow", Opts: llm.Options{Seq: 4, Cache: 8, Layers: 3, LastRow: true}},
		{Name: "shared cache q4 layers 0..4 lastrow", Opts: llm.Options{Seq: 4, Cache: 8, Layers: 4, LastRow: true}},
		{Name: "shared cache q4 layers 3.. lastrow", Opts: llm.Options{Seq: 4, Cache: 8, Start: 3, LastRow: true}},
		{Name: "shared cache q4 layers 4.. lastrow", Opts: llm.Options{Seq: 4, Cache: 8, Start: 4, LastRow: true}},
	} {
		cs = append(cs, k)
	}
	got := map[string]string{}
	for _, k := range cs {
		got[k.Name] = blockstest.Digest(t, func(b *mlpackage.Builder) ([]mlpackage.Feature, []mlpackage.Feature, error) {
			return Build(b, c, w, Options{Options: k.Opts})
		})
	}
	got["step inputs"] = blockstest.StepDigest(c.StepInputs, 2, 8)
	got["paged step inputs"] = blockstest.StepDigest(c.PagedStepInputs, 2, 8)
	blockstest.Golden(t, "testdata/build-digests.txt", got)
}
