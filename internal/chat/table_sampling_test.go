package chat

import (
	"testing"

	"github.com/shibukawa/bonsaiai/internal/catalog"
)

// TestModelSampling: a definition's sampling goes over the default field by field, extends
// inherits it, and a model without one keeps the default.
func TestModelSampling(t *testing.T) {
	defer func() {
		if err := LoadModels(nil, false, nil); err != nil {
			t.Fatal(err)
		}
	}()
	defs := Definitions{Name: "test", YAML: []byte(`version: 1
models:
  my-gpt-oss:
    extends: gpt-oss-20b
  my-lfm3:
    extends: LFM3-1.7B
    sampling: {temperature: 0.3}
`)}
	if err := LoadModelsWith(nil, []Definitions{defs}, false, nil); err != nil {
		t.Fatal(err)
	}
	def := Sampling{Temperature: 0.1, TopK: 50, Repetition: 1.05}
	for _, c := range []struct {
		name string
		want Sampling
	}{
		{"gpt-oss-20b", Sampling{Temperature: 0.6, TopK: 0, TopP: 1, Repetition: 1}},
		{"my-gpt-oss", Sampling{Temperature: 0.6, TopK: 0, TopP: 1, Repetition: 1}},
		{"my-lfm3", Sampling{Temperature: 0.3, TopK: 50, Repetition: 1.05}},
		{"LFM3-1.7B", def},
	} {
		m, ok := Lookup(c.name)
		if !ok {
			t.Fatalf("%s: not in the definitions", c.name)
		}
		e := &Engine{ModelSampling: m.Sampling}
		if got := e.SamplingOver(def); got.Temperature != c.want.Temperature || got.TopK != c.want.TopK || got.TopP != c.want.TopP || got.Repetition != c.want.Repetition {
			t.Errorf("%s: %+v, want %+v", c.name, got, c.want)
		}
	}
	var none *catalog.Sampling
	if a, b, cc, d := none.Over(1, 2, 3, 4); a != 1 || b != 2 || cc != 3 || d != 4 {
		t.Error("a nil Sampling changed the base")
	}
}
