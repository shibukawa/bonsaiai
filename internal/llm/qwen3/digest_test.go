package qwen3

import (
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks/blockstest"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// The programs Build writes, byte for byte, in each option set (blockstest): a refactoring that
// must not change them keeps testdata/build-digests.txt as it is.
func TestBuildDigests(t *testing.T) {
	got := map[string]string{}
	for _, m := range []struct {
		name string
		cfg  *Config
	}{{"qwen3", tinyConfig(t)}, {"qwen2", tinyQwen2Config(t)}} {
		c := m.cfg
		w := llm.NewSynthetic(c)
		cs := blockstest.Cases(c.NumLayers, c.PagedLayers())
		cs = append(cs, blockstest.Case{Name: "split mlp", Opts: llm.Options{Seq: 6}})
		for _, k := range cs {
			if k.Name == "split mlp" {
				defer func(s int) { mlpSplit = s }(mlpSplit)
				mlpSplit = 32
			}
			got[m.name+" "+k.Name] = blockstest.Digest(t, func(b *mlpackage.Builder) ([]mlpackage.Feature, []mlpackage.Feature, error) {
				return Build(b, c, w, k.Opts)
			})
			mlpSplit = llm.NeuralEngineMaxDim
		}
	}
	for _, c := range []*Config{tinyConfig(t), tinyQwen2Config(t)} {
		n := "qwen3"
		if c.qwen2 {
			n = "qwen2"
		}
		got[n+" step inputs"] = blockstest.StepDigest(c.StepInputs, 2, 8)
		got[n+" paged step inputs"] = blockstest.StepDigest(c.PagedStepInputs, 2, 8)
	}
	blockstest.Golden(t, "testdata/build-digests.txt", got)
}
