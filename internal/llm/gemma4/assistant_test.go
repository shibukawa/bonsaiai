package gemma4

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/decode"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// tinyAssistant is a small drafter as config.json says it (google/gemma-4-E2B-it-assistant's,
// shrunk): 2 layers of 32 sharing the target's keys and values, a sliding one and a full one, 2
// query heads on 1 kv head, a backbone of 24, a vocabulary of 64 in 8 clusters.
const tinyAssistant = `{"architectures": ["Gemma4AssistantForCausalLM"], "model_type": "gemma4_assistant",
	"backbone_hidden_size": 24, "num_centroids": 8, "centroid_intermediate_top_k": 2, "use_ordered_embeddings": true,
	"tie_word_embeddings": true, "text_config": {"model_type": "gemma4_text", "hidden_size": 32,
	"intermediate_size": 24, "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
	"head_dim": 16, "global_head_dim": 32, "vocab_size": 64, "hidden_size_per_layer_input": 0,
	"vocab_size_per_layer_input": 0, "rms_norm_eps": 1e-6, "sliding_window": 4,
	"hidden_activation": "gelu_pytorch_tanh", "final_logit_softcapping": null, "tie_word_embeddings": true,
	"num_kv_shared_layers": 2, "use_double_wide_mlp": false, "attention_bias": false, "attention_k_eq_v": false,
	"enable_moe_block": false, "use_bidirectional_attention": null,
	"layer_types": ["sliding_attention", "full_attention"],
	"rope_parameters": {
		"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
		"sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}}}`

func tinyAssistantConfig(t *testing.T) *Assistant {
	t.Helper()
	a, err := ParseAssistant([]byte(tinyAssistant))
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// value is a deterministic pseudo random value in [-s, s), rounded to fp16.
func value(i, j int, s float64) float64 {
	x := math.Sin(float64(i*131+j*17)+0.3) * s
	return r16(x)
}

// assistantStep is a step's inputs: x, the target's keys and values by layer type (one kv head,
// keys x head_dim) and which of them the step sees, and the position.
type assistantStep struct {
	x    []float64
	k, v map[string][]float64
	seen map[string][]bool
	pos  int
}

func newAssistantStep(a *Assistant, cache, pos int) assistantStep {
	c := &a.Text
	s := assistantStep{k: map[string][]float64{}, v: map[string][]float64{}, seen: map[string][]bool{}, pos: pos}
	for j := range 2 * a.BackboneHidden {
		s.x = append(s.x, value(1, j, 1))
	}
	for ti, lt := range []string{"sliding_attention", "full_attention"} {
		keys, hd := c.cacheLen(lt, cache)+1, c.headDim(lt)
		for r := range keys * hd {
			s.k[lt] = append(s.k[lt], value(10+ti, r, 2))
			s.v[lt] = append(s.v[lt], value(20+ti, r, 1))
		}
		for r := range keys {
			// every third slot masked (the slot past the target's cache among them)
			s.seen[lt] = append(s.seen[lt], r%3 != 1 && r != keys-1)
		}
	}
	return s
}

// invFreq is the rotation's inverse frequencies of a layer type, half a head of them: Gemma 4's
// default, and its proportional one (_compute_proportional_rope_parameters: the first
// partial_rotary_factor * head_dim / 2 of the full head's progression, the rest 0).
func invFreq(c *Config, lt string) []float64 {
	p := c.RopeParameters[lt]
	hd := c.headDim(lt)
	n := hd / 2
	if p.Type == "proportional" && p.PartialFactor != nil {
		n = int(*p.PartialFactor * float64(hd) / 2)
	}
	inv := make([]float64, hd/2)
	for i := range n {
		inv[i] = 1 / math.Pow(p.Theta, float64(2*i)/float64(hd))
	}
	return inv
}

// rope is the step's rotary tables of a layer type (head_dim, rotate_half's layout), in fp16.
func rope(c *Config, lt string, pos int) (cos, sin []float64) {
	inv := invFreq(c, lt)
	hd := c.headDim(lt)
	for j := range hd {
		a := float64(pos) * inv[j%(hd/2)]
		cos, sin = append(cos, r16(math.Cos(a))), append(sin, r16(math.Sin(a)))
	}
	return cos, sin
}

// assistantReference is Gemma4AssistantForCausalLM's forward written out from
// modeling_gemma4_assistant.py and modeling_gemma4.py in float64 for a step: pre_projection, each
// Gemma4TextDecoderLayer whose attention reuses the target's keys and values (q_proj, q_norm,
// RoPE, attention unscaled over the slots seen, o_proj), the final norm; then post_projection and
// the centroids' logits.
func assistantReference(t *testing.T, a *Assistant, w llm.Weights, s assistantStep) (y, h, hn []float64) {
	c := &a.Text
	d := c.HiddenSize
	matvec := func(m []float64, rows int, x []float64) []float64 {
		out := make([]float64, rows)
		for r := range rows {
			for j, v := range x {
				out[r] += m[r*len(x)+j] * v
			}
		}
		return out
	}
	rms := func(x, wt []float64) []float64 {
		var ss float64
		for _, v := range x {
			ss += v * v
		}
		k := 1 / math.Sqrt(ss/float64(len(x))+c.NormEps)
		out := make([]float64, len(x))
		for i, v := range x {
			out[i] = v * k
			if wt != nil {
				out[i] *= wt[i]
			}
		}
		return out
	}
	gelu := func(x float64) float64 {
		return 0.5 * x * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(x+0.044715*x*x*x)))
	}
	cur := matvec(f16(t, w, "pre_projection.weight"), d, s.x)
	for i := range c.NumLayers {
		p := fmt.Sprintf("model.layers.%d.", i)
		lt := c.LayerTypes[i]
		hd, nh := c.headDim(lt), c.NumHeads
		x := rms(cur, f16(t, w, p+"input_layernorm.weight"))
		q := matvec(f16(t, w, p+"self_attn.q_proj.weight"), nh*hd, x)
		qn := f16(t, w, p+"self_attn.q_norm.weight")
		cos, sin := rope(c, lt, s.pos)
		keys := len(s.seen[lt])
		o := make([]float64, nh*hd)
		for hh := range nh {
			qh := rms(q[hh*hd:(hh+1)*hd], qn)
			rot := make([]float64, hd)
			for j := range hd {
				var half float64
				if j < hd/2 {
					half = -qh[j+hd/2]
				} else {
					half = qh[j-hd/2]
				}
				rot[j] = qh[j]*cos[j] + half*sin[j]
			}
			scores := make([]float64, keys)
			top := math.Inf(-1)
			for r := range keys {
				if !s.seen[lt][r] {
					continue
				}
				for j := range hd {
					scores[r] += rot[j] * s.k[lt][r*hd+j]
				}
				top = max(top, scores[r])
			}
			var z float64
			for r := range keys {
				if s.seen[lt][r] {
					scores[r] = math.Exp(scores[r] - top)
					z += scores[r]
				}
			}
			for r := range keys {
				if s.seen[lt][r] {
					for j := range hd {
						o[hh*hd+j] += scores[r] / z * s.v[lt][r*hd+j]
					}
				}
			}
		}
		att := rms(matvec(f16(t, w, p+"self_attn.o_proj.weight"), d, o), f16(t, w, p+"post_attention_layernorm.weight"))
		for j := range cur {
			cur[j] += att[j]
		}
		x = rms(cur, f16(t, w, p+"pre_feedforward_layernorm.weight"))
		f := c.IntermediateSize
		g, u := matvec(f16(t, w, p+"mlp.gate_proj.weight"), f, x), matvec(f16(t, w, p+"mlp.up_proj.weight"), f, x)
		for j := range g {
			g[j] = gelu(g[j]) * u[j]
		}
		ff := rms(matvec(f16(t, w, p+"mlp.down_proj.weight"), d, g), f16(t, w, p+"post_feedforward_layernorm.weight"))
		k := f16(t, w, p+"layer_scalar")[0]
		for j := range cur {
			cur[j] = (cur[j] + ff[j]) * k
		}
	}
	hn = rms(cur, f16(t, w, "model.norm.weight"))
	return matvec(f16(t, w, "masked_embedding.centroids.weight"), a.Centroids, hn),
		matvec(f16(t, w, "post_projection.weight"), a.BackboneHidden, hn), hn
}

// buildAssistant builds a's step for a cache of cache positions on the CPU interpreter.
func buildAssistant(t *testing.T, a *Assistant, w llm.Weights, cache int) program {
	t.Helper()
	prog, ins, outs := buildCachedWith(t, func(b *mlpackage.Builder) ([]mlpackage.Feature, []mlpackage.Feature, error) {
		return a.BuildCached(b, w, llm.Options{Seq: 1, Cache: cache, Format: "fp16"})
	})
	return program{prog, ins, outs, 0}
}

// feed is the program's inputs of a step.
func (s assistantStep) feed(a *Assistant) map[string][]float32 {
	c := &a.Text
	in := map[string][]float32{"x": f32(s.x)}
	for _, lt := range []string{"sliding_attention", "full_attention"} {
		in[sharedName("k", lt)], in[sharedName("v", lt)] = f32(s.k[lt]), f32(s.v[lt])
		mask := make([]float32, len(s.seen[lt]))
		for r, ok := range s.seen[lt] {
			if !ok {
				mask[r] = -1e4
			}
		}
		in["mask_"+lt] = mask
		cos, sin := rope(c, lt, s.pos)
		in["rope_cos_"+lt], in["rope_sin_"+lt] = f32(cos), f32(sin)
	}
	return in
}

// A step of the drafter gives the reference's centroid logits, next hidden state and normed
// hidden state, at positions inside and past the sliding window.
func TestAssistantMatchesReference(t *testing.T) {
	a := tinyAssistantConfig(t)
	w := weights{llm.NewSynthetic(a)}
	const cache = 7
	p := buildAssistant(t, a, w, cache)
	for _, pos := range []int{2, 5, 40} {
		s := newAssistantStep(a, cache, pos)
		got := p.run(t, s.feed(a))
		y, h, hn := assistantReference(t, a, w, s)
		ey, eh, en := relErr(got["y"], y), relErr(got["h"], h), relErr(got["hn"], hn)
		if ey > 1e-4 || eh > 1e-4 || en > 1e-4 {
			t.Errorf("position %d: relative error y %.2g, h %.2g, hn %.2g", pos, ey, eh, en)
		} else {
			t.Logf("position %d: y %.2g, h %.2g, hn %.2g", pos, ey, eh, en)
		}
	}
}

func TestParseAssistantRejects(t *testing.T) {
	for _, change := range []struct{ old, new string }{
		{`"use_ordered_embeddings": true`, `"use_ordered_embeddings": false`},
		{`"num_kv_shared_layers": 2`, `"num_kv_shared_layers": 1`},
		{`"hidden_size_per_layer_input": 0`, `"hidden_size_per_layer_input": 8`},
		{`"num_centroids": 8`, `"num_centroids": 7`},
		{`"model_type": "gemma4_assistant"`, `"model_type": "gemma4"`},
		{`"attention_k_eq_v": false`, `"attention_k_eq_v": true`},
	} {
		raw := strings.Replace(tinyAssistant, change.old, change.new, 1)
		if raw == tinyAssistant {
			t.Fatalf("%q not in the config", change.old)
		}
		if _, err := ParseAssistant([]byte(raw)); err == nil {
			t.Errorf("%s accepted", change.new)
		}
	}
}

// buildCachedWith builds the program fn writes and loads it on the CPU interpreter.
func buildCachedWith(t *testing.T, fn func(b *mlpackage.Builder) ([]mlpackage.Feature, []mlpackage.Feature, error)) (*milcpu.Program, []mlpackage.Feature, []mlpackage.Feature) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "weight.bin")
	blobs, err := mlpackage.NewBlobWriter(path)
	if err != nil {
		t.Fatal(err)
	}
	b := mlpackage.NewBuilder("CoreML8", blobs)
	ins, outs, err := fn(b)
	if err != nil {
		t.Fatal(err)
	}
	var vars []*mlpackage.Var
	for _, o := range outs {
		vars = append(vars, &mlpackage.Var{Name: o.Name})
	}
	prog := b.Finish(vars...)
	if err := blobs.Close(); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	p, err := milcpu.Load(prog, f)
	if err != nil {
		t.Fatal(err)
	}
	return p, ins, outs
}

// The target's session gives the keys and values the assistant reads (decode.Session.CacheRow):
// the source layers' cached rows are the reference's shared keys and values, every position of
// the full layer's and the window's of the sliding layer's ring.
func TestTargetCacheRows(t *testing.T) {
	c := tinyConfig(t)
	w := newWeights(c)
	n := len(tokens)
	ref := reference(t, c, w, tokens)
	path, _ := writeParts(t, c, w, llm.Options{Seq: 1, Cache: 12, Format: "fp16", Params: map[string]string{"hidden-out": "1"}}, 1)
	s, err := decode.New(cpuProgram(t, path), c)
	if err != nil {
		t.Fatal(err)
	}
	// with hidden-out, h after each token: the reference's final hidden state after the norm
	nw := f16(t, w, c.Prefix+"norm.weight")
	d := c.HiddenSize
	for pos := range n {
		row, err := llm.TokenRow(w, c, tokens[pos])
		if err != nil {
			t.Fatal(err)
		}
		if _, err := s.Step([][]float32{row}); err != nil {
			t.Fatal(err)
		}
		hs := s.HiddenRows()
		if len(hs) != 1 {
			t.Fatalf("position %d: %d hidden rows", pos, len(hs))
		}
		last := ref.hidden[c.NumLayers][pos*d : (pos+1)*d]
		var ss float64
		for _, v := range last {
			ss += v * v
		}
		k := 1 / math.Sqrt(ss/float64(d)+c.NormEps)
		want := make([]float64, d)
		for j, v := range last {
			want[j] = v * k * nw[j]
		}
		if e := relErr(hs[0], want); e > 5e-3 {
			t.Errorf("position %d: h relative error %g against the reference's after the final norm", pos, e)
		}
	}
	for _, lt := range []string{"sliding_attention", "full_attention"} {
		src := c.source(lt)
		hd := c.headDim(lt)
		for kv, kind := range []string{"k", "v"} {
			name := fmt.Sprintf("kv_%s_%d", kind, src)
			want := ref.sharedKV(c, kv, lt)
			heads, d, ok := s.CacheShape(name)
			if !ok || heads != c.NumKVHeads || d != hd {
				t.Fatalf("%s: shape %d x %d (%v)", name, heads, d, ok)
			}
			dst := make([]byte, 2*hd)
			var got, exp []float32
			for pos := range n {
				for h := range heads {
					held := s.CacheRow(name, pos, h, dst)
					inRing := lt == "full_attention" || pos >= n-c.cacheLen(lt, 12)
					if held != inRing {
						t.Fatalf("%s position %d: held %v, in the ring %v", name, pos, held, inRing)
					}
					if !held {
						continue
					}
					v := make([]float32, hd)
					for j := range hd {
						v[j] = mlpackage.Float16Value(uint16(dst[2*j]) | uint16(dst[2*j+1])<<8)
					}
					got = append(got, v...)
					exp = append(exp, want[(h*n+pos)*hd:(h*n+pos+1)*hd]...)
				}
			}
			if e := relErr32(got, exp); e > 5e-3 {
				t.Errorf("%s: relative error %g against the reference's shared %s", name, e, kind)
			}
		}
	}
	if s.CacheRow("kv_k_99", 0, 0, make([]byte, 64)) {
		t.Error("a cache the session has not")
	}
}

// The host's rotary tables (Assistant.Rope) are the reference's.
func TestAssistantRope(t *testing.T) {
	a := tinyAssistantConfig(t)
	for _, pos := range []int{0, 7, 300} {
		got := a.Rope(pos)
		for _, lt := range AssistantTypes {
			cos, sin := rope(&a.Text, lt, pos)
			if e := relErr(got["rope_cos_"+lt], cos); e > 1e-3 {
				t.Errorf("position %d %s: cos relative error %g", pos, lt, e)
			}
			if e := relErr(got["rope_sin_"+lt], sin); e > 1e-3 && pos > 0 {
				t.Errorf("position %d %s: sin relative error %g", pos, lt, e)
			}
		}
	}
}
