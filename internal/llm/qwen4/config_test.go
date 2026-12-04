package qwen4

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func releaseConfig(t *testing.T) []byte {
	t.Helper()
	raw, err := os.ReadFile("testdata/qwen4-35b-a3b-config.json")
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func TestParseReleaseConfig(t *testing.T) {
	c, err := ParseConfig(releaseConfig(t))
	if err != nil {
		t.Fatal(err)
	}
	if c.Prefix != "model.language_model." || c.NumLayers != 40 || c.HiddenSize != 2048 || c.HCCount != 4 || c.HCLowRank != 256 {
		t.Errorf("parsed %+v", c)
	}
	if c.OutputGateType != "sigmoid" || c.EOSTokenID != 248044 || *c.Seed != 1234 {
		t.Errorf("output gate %q, eos %d, seed %d", c.OutputGateType, c.EOSTokenID, *c.Seed)
	}
	if c.NGramLayer() != 1 || c.NGramHeads() != 16 || c.NGramHeadDim() != 128 {
		t.Errorf("n-gram at layer %d, %d heads of %d", c.NGramLayer(), c.NGramHeads(), c.NGramHeadDim())
	}
	if c.RotaryDim() != 64 || c.DenseContext() != 2051 {
		t.Errorf("rotary %d, dense up to %d", c.RotaryDim(), c.DenseContext())
	}
	full := 0
	for i := range c.NumLayers {
		if !c.IsLinear(i) {
			full++
		}
	}
	if full != 10 || c.IsLinear(3) || !c.IsLinear(0) {
		t.Errorf("%d full attention layers", full)
	}
}

// edit sets a key of the release config's text_config (a nil value deletes it) and parses it.
func edit(t *testing.T, key string, v any) error {
	t.Helper()
	var top map[string]any
	if err := json.Unmarshal(releaseConfig(t), &top); err != nil {
		t.Fatal(err)
	}
	tc := top["text_config"].(map[string]any)
	if key == "model_type" {
		top[key] = v
	} else if v == nil {
		delete(tc, key)
	} else {
		tc[key] = v
	}
	raw, _ := json.Marshal(top)
	_, err := ParseConfig(raw)
	return err
}

func TestParseConfigRejects(t *testing.T) {
	for _, tc := range []struct {
		key  string
		v    any
		want string
	}{
		{"model_type", "qwen3_5_moe", "model_type"},
		{"hidden_act", "gelu", "hidden_act"},
		{"output_gate_type", "relu", "output_gate_type"},
		{"attention_bias", true, "attention_bias"},
		{"rope_parameters", map[string]any{"rope_type": "yarn", "rope_theta": 1e7, "partial_rotary_factor": 0.25}, "rope type"},
		{"layer_types", []string{"linear_attention"}, "layer_types"},
		{"norm_topk_prob", false, "norm_topk_prob"},
		{"moe_intermediate_size", 500, "MXFP4"},
		{"ple_layer_ids", []int{2, 5}, "one is supported"},
		{"ple_layer_ids", []int{41}, "outside"},
		{"heads_per_ngram", 3, "n-gram heads"},
		{"ple_embed_dim", 1280, "MXFP4"},
		{"indexer_kv_heads", 2, "indexer_kv_heads"},
		{"indexer_budget", 2049, "multiple"},
		{"indexer_head_dim", 32, "rotary"},
		{"hc_count", 1, "residual streams"},
	} {
		err := edit(t, tc.key, tc.v)
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s = %v: %v, want an error of %q", tc.key, tc.v, err, tc.want)
		}
	}
	// the defaults where the keys are missing
	if err := edit(t, "output_gate_type", nil); err != nil {
		t.Errorf("without output_gate_type: %v", err)
	}
}
