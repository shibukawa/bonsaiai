package inkling2

import (
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"
)

// Inkling-2-Mini's config.json (testdata: its text_config, without the vision and MTP configs):
// 24 decoder layers, 12 of them run three times; the blocks entering each layer are those of
// transformers' forward (Inkling2LoopTextModel: each pass restarts from the blocks entering the
// loop, the post loop layers see the last pass's).
func TestParseMini(t *testing.T) {
	raw, err := os.ReadFile("testdata/inkling-2-mini.config.json")
	if err != nil {
		t.Fatal(err)
	}
	c, err := ParseConfig(raw)
	if err != nil {
		t.Fatal(err)
	}
	if c.Layers() != 48 || c.HiddenSize != 2304 || c.UnpaddedVocab != 200058 || c.Passes != 3 || c.GateRank != 64 {
		t.Fatalf("parsed %+v", c)
	}
	for _, l := range []int{5, 11, 17, 23} {
		if c.isSliding(l) {
			t.Errorf("layer %d is not a full attention layer", l)
		}
	}
	for v, want := range map[int]int{0: 0, 5: 5, 6: 6, 17: 17, 18: 6, 29: 17, 30: 6, 41: 17, 42: 18, 47: 23} {
		if got := c.WeightLayer(v); got != want {
			t.Errorf("WeightLayer(%d) = %d, want %d", v, got, want)
		}
	}
	for v, want := range map[int][]int{0: nil, 1: {0}, 6: {0}, 7: {0, 6}, 13: {0, 6, 12}, 18: {0}, 19: {0, 6}, 25: {0, 6, 24},
		30: {0}, 37: {0, 6, 36}, 42: {0, 6, 36}, 43: {0, 6, 36, 42}, 48: {0, 6, 36, 42}} {
		if got := c.blocksOf(v); !slices.Equal(got, want) {
			t.Errorf("blocksOf(%d) = %v, want %v", v, got, want)
		}
	}
	if b, p := c.messageBank(2); !slices.Equal(b, []int{24}) || p != 1 {
		t.Errorf("messageBank(2) = %v, %d; want [24], 1", b, p)
	}
	if c.passInput(18) != 6 || c.passInput(19) != 19 {
		t.Errorf("passInput(18) = %d, passInput(19) = %d", c.passInput(18), c.passInput(19))
	}
}

// Settings the conversion does not build are refused rather than ignored.
func TestParseRejects(t *testing.T) {
	raw, err := os.ReadFile("testdata/inkling-2-mini.config.json")
	if err != nil {
		t.Fatal(err)
	}
	for name, tc := range map[string]struct {
		set  map[string]any
		want string
	}{
		"shared experts":   {map[string]any{"n_shared_experts": 1}, "n_shared_experts"},
		"softmax router":   {map[string]any{"scoring_func": "softmax"}, "scoring_func"},
		"no gate bias":     {map[string]any{"use_gate_bias": false}, "use_gate_bias"},
		"value norm gamma": {map[string]any{"use_value_norm_no_gamma": false}, "use_value_norm_no_gamma"},
		"raw values":       {map[string]any{"attn_res_normalize_values": false}, "attn_res_normalize_values"},
		"q bias":           {map[string]any{"q_bias": true}, "q_bias"},
		"swa heads":        {map[string]any{"swa_num_attention_heads": 16}, "sliding window layers' heads"},
		"rope":             {map[string]any{"rope_scaling": map[string]any{"type": "yarn"}}, "rope_scaling"},
		"variable loop":    {map[string]any{"loop_config": map[string]any{"is_varloop": true}}, "is_varloop"},
		"loop off blocks":  {map[string]any{"loop_config": map[string]any{"core_start": 4}}, "does not start and end at blocks"},
		"local layers":     {map[string]any{"local_layer_ids": []int{0, 1, 2}}, "local_layer_ids"},
		"layer type":       {map[string]any{"layer_types": slices.Repeat([]string{"linear_attention"}, 24)}, "only hybrid_sliding and hybrid"},
	} {
		var top map[string]any
		if err := json.Unmarshal(raw, &top); err != nil {
			t.Fatal(err)
		}
		text := top["text_config"].(map[string]any)
		for k, v := range tc.set {
			if lc, ok := v.(map[string]any); ok && k == "loop_config" {
				for kk, vv := range lc {
					text[k].(map[string]any)[kk] = vv
				}
				continue
			}
			text[k] = v
		}
		if name == "layer type" {
			delete(text, "local_layer_ids")
		}
		b, _ := json.Marshal(top)
		_, err := ParseConfig(b)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: error %v, want one about %q", name, err, tc.want)
		}
	}
	if _, err := ParseConfig([]byte(`{"model_type": "inkling2"}`)); err == nil {
		t.Error("the non looped Inkling 2 (inkling2) was accepted")
	}
}
