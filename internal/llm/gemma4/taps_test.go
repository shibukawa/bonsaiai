package gemma4

import (
	"fmt"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// tap_K is the reference's hidden state entering layer K (vLLM's aux hidden state K: the output of
// layer K-1 with its per-layer input and layer_scalar; K = the layers before the final norm).
func TestTapsMatchReference(t *testing.T) {
	c := tinyConfig(t)
	w := newWeights(c)
	ref := reference(t, c, w, tokens)
	ks := []int{1, c.firstShared() + 1, c.NumLayers}
	list := fmt.Sprint(ks[0], ",", ks[1], ",", ks[2])
	p := build(t, c, w, Options{Options: llm.Options{Seq: len(tokens), Format: "fp16", Params: map[string]string{"taps": list}}})
	out := p.run(t, map[string][]float32{"x": rows(t, w, c.Embedding(), tokens), "ple": rows(t, w, c.perLayerTable(), tokens)})
	for _, k := range ks {
		got, ok := out[fmt.Sprintf("tap_%d", k)]
		if !ok {
			t.Fatalf("no tap_%d", k)
		}
		if e := relErr(got, ref.hidden[k]); e > 1e-4 {
			t.Errorf("tap_%d: relative error %g against the hidden state entering layer %d", k, e, k)
		} else {
			t.Logf("tap_%d: relative error %.2g", k, e)
		}
	}
	if e := relErr(out["y"], ref.logits); e > 1e-4 {
		t.Errorf("logits with taps: relative error %g", e)
	}
}

// A program of the last row's logits computes every row up to its last tap, past the first layer
// that reuses keys and values (from which it computes the last row alone without taps).
func TestTapsKeepRows(t *testing.T) {
	c := tinyConfig(t)
	w := newWeights(c)
	k := c.firstShared() + 1
	for _, taps := range []string{"", fmt.Sprint(k)} {
		p := build(t, c, w, Options{Options: llm.Options{Seq: 4, Cache: 8, Format: "fp16", LastRow: true, Params: map[string]string{"taps": taps}}})
		for _, f := range p.outs {
			if f.Name == fmt.Sprintf("tap_%d", k) && !slices.Equal(f.Shape, []int{1, 4, c.HiddenSize}) {
				t.Errorf("tap_%d of shape %v", k, f.Shape)
			}
		}
		if taps != "" && !slices.ContainsFunc(p.outs, func(f mlpackage.Feature) bool { return f.Name == fmt.Sprintf("tap_%d", k) }) {
			t.Errorf("no tap_%d", k)
		}
	}
	for _, bad := range []string{"0", fmt.Sprint(c.NumLayers + 1), "2,1"} {
		if _, err := Taps(bad, c.NumLayers); err == nil {
			t.Errorf("taps %q accepted", bad)
		}
	}
}
