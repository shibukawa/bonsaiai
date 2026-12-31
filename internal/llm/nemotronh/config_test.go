package nemotronh

import (
	"os"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
)

// Nemotron-Labs-Cascade-3-30B-A3B's config.json parses, and its tensors have the shapes of the
// checkpoint's (model-00001-of-00013.safetensors's header).
func TestCascade3Config(t *testing.T) {
	raw, err := os.ReadFile("testdata/cascade3_config.json")
	if err != nil {
		t.Fatal(err)
	}
	if !IsConfig(raw) {
		t.Fatal("not a Nemotron-H config")
	}
	c, err := ParseConfig(raw)
	if err != nil {
		t.Fatal(err)
	}
	tensors := c.Tensors()
	for name, want := range map[string][]int{
		"backbone.embeddings.weight":              {131072, 2688},
		"lm_head.weight":                          {131072, 2688},
		"backbone.layers.0.mixer.in_proj.weight":  {10304, 2688},
		"backbone.layers.0.mixer.conv1d.weight":   {6144, 1, 4},
		"backbone.layers.0.mixer.conv1d.bias":     {6144},
		"backbone.layers.0.mixer.A_log":           {64},
		"backbone.layers.0.mixer.norm.weight":     {4096},
		"backbone.layers.0.mixer.out_proj.weight": {2688, 4096},
		"backbone.layers.1.mixer.gate.weight":     {128, 2688},
		"backbone.layers.5.mixer.q_proj.weight":   {4096, 2688},
		"backbone.layers.5.mixer.k_proj.weight":   {256, 2688},
	} {
		if got := tensors[name]; !slices.Equal(got, want) {
			t.Errorf("%s: %v, want %v", name, got, want)
		}
	}
	kinds := map[byte]int{}
	for i := range c.NumLayers {
		kinds[c.Kind(i)]++
	}
	if kinds[Mamba] != 23 || kinds[MoE] != 23 || kinds[Attention] != 6 || kinds[MLP] != 0 {
		t.Errorf("blocks %v, want 23 Mamba2, 23 MoE, 6 attention", kinds)
	}
	if r := c.Routing(); r.Scale != 2.5 || !r.Bias || !r.Norm || r.Score != "sigmoid" {
		t.Errorf("routing %+v", r)
	}
	// a part before each E block and one after the first
	plan, err := llm.PlanRouted(c, llm.Options{Seq: 1, Cache: 2048}, 1<<40)
	if err != nil {
		t.Fatal(err)
	}
	if len(plan) != 24 {
		t.Errorf("%d parts, want 24", len(plan))
	}
}
