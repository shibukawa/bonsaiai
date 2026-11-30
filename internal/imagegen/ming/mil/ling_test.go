package mil

import (
	"math"
	"slices"
	"strings"
	"testing"
)

// Ming-Image-0.2-Design's mllm/config.json (its llm_config, the fields read).
const mingConfig = `{"llm_config": {"model_type": "bailing_moe_v2", "hidden_size": 2048, "num_hidden_layers": 20,
 "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128, "partial_rotary_factor": 0.5,
 "intermediate_size": 5120, "moe_intermediate_size": 512, "num_experts": 256, "num_experts_per_tok": 8,
 "num_shared_experts": 1, "first_k_dense_replace": 1, "n_group": 8, "topk_group": 4, "routed_scaling_factor": 2.5,
 "norm_topk_prob": true, "norm_softmax": false, "use_expert_bias": true, "use_qkv_bias": false, "use_bias": false,
 "rope_theta": 600000, "rms_norm_eps": 1e-06, "hidden_act": "silu", "vocab_size": 157184,
 "rope_scaling": {"factor": null, "type": "video_rope"}}, "vision_config": {}}`

func TestParseLing(t *testing.T) {
	l, err := ParseLing([]byte(mingConfig))
	if err != nil {
		t.Fatal(err)
	}
	want := Ling{Hidden: 2048, Layers: 20, Heads: 16, KVHeads: 4, HeadDim: 128, RotaryDim: 64, MLP: 5120, Inter: 512, Shared: 512,
		Experts: 256, TopK: 8, Dense: 1, Groups: 8, GroupTop: 4, RoutedScale: 2.5, Theta: 600000, Eps: 1e-6, Vocab: 157184}
	if l != want {
		t.Fatalf("got %+v\nwant %+v", l, want)
	}
	for _, bad := range []struct{ from, to string }{
		{`"use_bias": false`, `"use_bias": true`},
		{`"factor": null`, `"factor": 2`},
		{`"norm_topk_prob": true`, `"norm_topk_prob": false`},
		{`"moe_intermediate_size": 512`, `"moe_intermediate_size": 500`},
		{`"model_type": "bailing_moe_v2"`, `"model_type": "bailing_moe"`},
	} {
		if _, err := ParseLing([]byte(strings.Replace(mingConfig, bad.from, bad.to, 1))); err == nil {
			t.Errorf("%s: accepted", bad.to)
		}
	}
}

// BailingMoeV2Gate's choice: a group's two largest scores with the bias rank it, the top experts
// are taken from the best groups alone, weighed by their scores without the bias over their sum
// times the scaling factor.
func TestChoose(t *testing.T) {
	// 4 groups of 2: group 1 holds the single best expert without the bias (3) but a poor second,
	// group 2 two good ones, group 3 is best with the bias
	logits := []float32{0, -4, -4, 4, 2, 2, -1, -1}
	bias := []float32{0, 0, 0, 0, 0, 0, 1, 1}
	l := Ling{Experts: 8, TopK: 3, Groups: 4, GroupTop: 2, RoutedScale: 2.5}
	idx, w := make([]int, 3), make([]float32, 3)
	l.Choose(logits, bias, idx, w)
	// group sums: g0 0.5+0.018, g1 0.982+0.018, g2 0.881*2, g3 (0.269+1)*2: groups 3 and 2
	if !slices.Equal(idx, []int{6, 7, 4}) {
		t.Fatalf("chose %v, want [6 7 4]", idx)
	}
	sig := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	sum := 2*sig(-1) + sig(2)
	for i, want := range []float64{sig(-1), sig(-1), sig(2)} {
		if got := float64(w[i]); math.Abs(got-want/sum*2.5) > 1e-6 {
			t.Errorf("weight %d = %g, want %g", i, got, want/sum*2.5)
		}
	}
	// with every group, expert 3 comes before group 2's
	l.GroupTop = 4
	l.Choose(logits, bias, idx, w)
	if !slices.Equal(idx, []int{6, 7, 3}) {
		t.Errorf("with every group chose %v, want [6 7 3]", idx)
	}
}
