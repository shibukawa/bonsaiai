package plamo3

import (
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks/blockstest"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// The programs Build writes, byte for byte, in each option set (blockstest), in fp16 but for one part: a refactoring that
// must not change them keeps testdata/build-digests.txt as it is.
func TestBuildDigests(t *testing.T) {
	c := tinyConfig(t)
	w := llm.NewSynthetic(c)
	got := map[string]string{}
	cs := slices.DeleteFunc(blockstest.Cases(c.NumLayers, c.PagedLayers()), func(k blockstest.Case) bool {
		return k.Opts.Format == "lut4r" // not a format PLaMo 3 takes
	})
	for i := range cs {
		if cs[i].Opts.Format == "" {
			cs[i].Opts.Format = "fp16" // the tiny vocabulary of 40 is no multiple of lut4's group
		}
	}
	cs = append(cs, blockstest.Case{Name: "layers 0..2 s6 lut4", Opts: llm.Options{Seq: 6, Layers: 2}})
	for _, k := range cs {
		got[k.Name] = blockstest.Digest(t, func(b *mlpackage.Builder) ([]mlpackage.Feature, []mlpackage.Feature, error) {
			return Build(b, c, w, k.Opts)
		})
	}
	got["step inputs"] = blockstest.StepDigest(c.StepInputs, 2, 8)
	got["paged step inputs"] = blockstest.StepDigest(c.PagedStepInputs, 2, 8)
	blockstest.Golden(t, "testdata/build-digests.txt", got)
}
