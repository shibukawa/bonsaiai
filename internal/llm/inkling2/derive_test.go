package inkling2

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm/experts"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// deriveJSON is a release's config of two layers whose experts are 4 of 64 x 32: layer 0's in
// NVFP4, layer 1's in MXFP8, as Inkling-2-Mini's layers 0 to 19 and 20 to 23.
const deriveJSON = `{"model_type": "inkling2_loop", "quantization_config": {"quant_method": "modelopt"},
	"text_config": {"model_type": "inkling2_loop_text", "hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 16, "unpadded_vocab_size": 16,
		"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32, "swa_num_attention_heads": 2, "swa_num_key_value_heads": 1, "swa_head_dim": 32,
		"n_layers_per_attn_res_block": 1, "n_routed_experts": 4, "num_experts_per_tok": 2, "intermediate_size": 32,
		"layer_types": ["hybrid_sliding", "hybrid"], "loop_config": {"core_start": 1, "core_end": 2, "num_passes": 1, "gate_rank": 4}}}`

var e2m1 = [16]float64{0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6}

// releaseExpert is a release's expert e (rows x cols) dequantized as transformers does
// (Inkling2LoopDequantizeExperts): NVFP4's nibbles (the even value low) times the FP8 scale of
// their 16 and amax / denominator, or MXFP8's values times 2^(scale-127) of their 32.
func releaseExpert(t map[string][]byte, name string, e, rows, cols int, nvfp4 bool) []float64 {
	out := make([]float64, rows*cols)
	if nvfp4 {
		v, s := t[name], t[name+"_scale"]
		amax := math.Float32frombits(binary.LittleEndian.Uint32(t[name+"_amax"][4*e:]))
		den := math.Float32frombits(binary.LittleEndian.Uint32(t[name+"_outer_scale_denominator"]))
		for i := range rows * cols {
			b := v[(e*rows*cols+i)/2]
			code := b & 15
			if i%2 == 1 {
				code = b >> 4
			}
			out[i] = e2m1[code] * float64(mxfp4.FP8(s[(e*rows*cols+i)/16])) * float64(amax) / float64(den)
		}
		return out
	}
	v, s := t[name], t[name+"_scale"]
	for i := range rows * cols {
		out[i] = float64(mxfp4.FP8(v[e*rows*cols+i])) * math.Ldexp(1, int(s[(e*rows*cols+i)/32])-127)
	}
	return out
}

// Derive's experts run by the host give the release's experts' outputs (dequantized as
// transformers does): the NVFP4 ones exactly but for the vectors' int8, the MXFP8 ones made Q8,
// or NVFP4 (FormNVFP4) to within 4 bits' rounding.
func TestDeriveHostExperts(t *testing.T) {
	r := rand.New(rand.NewPCG(13, 14))
	E, H, I := 4, 64, 32
	src := t.TempDir()
	if err := os.WriteFile(filepath.Join(src, "config.json"), []byte(deriveJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	tensors := map[string][]byte{}
	var outs []safetensors.Out
	add := func(name, dtype string, shape []int, b []byte) {
		tensors[name] = b
		outs = append(outs, safetensors.Out{Name: name, DType: dtype, Shape: shape, Size: int64(len(b)), Data: bytes.NewReader(b)})
	}
	random := func(n, lo, span int) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(lo + r.IntN(span))
		}
		return b
	}
	f32s := func(v ...float32) []byte {
		b := make([]byte, 4*len(v))
		for i, x := range v {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
		}
		return b
	}
	for _, m := range []struct {
		name       string
		rows, cols int
	}{{"w13_weight", 2 * I, H}, {"w2_weight", H, I}} {
		p := prefix + "layers.0.mlp.experts." + m.name
		add(p, "U8", []int{E, m.rows, m.cols / 2}, random(E*m.rows*m.cols/2, 0, 256))
		add(p+"_scale", "F8_E4M3", []int{E, m.rows, m.cols / 16}, random(E*m.rows*m.cols/16, 0x20, 0x18))
		add(p+"_amax", "F32", []int{E}, f32s(1.5, 2, 2.5, 3))
		add(p+"_outer_scale_denominator", "F32", []int{1}, f32s(2688))
		p = prefix + "layers.1.mlp.experts." + m.name
		v := random(E*m.rows*m.cols, 0, 256)
		for i, b := range v {
			if b&0x7f == 0x7f {
				v[i] = 0 // not NaN
			}
		}
		add(p, "F8_E4M3", []int{E, m.rows, m.cols}, v)
		add(p+"_scale", "U8", []int{E, m.rows, m.cols / 32}, random(E*m.rows*m.cols/32, 118, 4))
	}
	for l := range 2 {
		add(fmt.Sprintf("%slayers.%d.mlp.gate.bias", prefix, l), "F32", []int{E}, f32s(0.1, -0.2, 0.3, 0))
	}
	add(prefix+"norm.weight", "BF16", []int{H}, make([]byte, 2*H))
	add("model.visual.blocks.0.weight", "BF16", []int{2}, make([]byte, 4))
	if err := safetensors.Write(filepath.Join(src, "model.safetensors"), outs, nil); err != nil {
		t.Fatal(err)
	}

	for _, form := range []string{FormQ8, FormNVFP4} {
		t.Run(form, func(t *testing.T) {
			out := t.TempDir()
			if err := DeriveHostExpertsForm(qwen35.DirSource(src), "test", out, form, io.Discard); err != nil {
				t.Fatal(err)
			}
			raw, err := os.ReadFile(filepath.Join(out, "config.json"))
			if err != nil {
				t.Fatal(err)
			}
			c, err := ParseConfig(raw)
			if err != nil {
				t.Fatal(err)
			}
			q8 := []int{1}
			if form == FormNVFP4 {
				q8 = nil
			}
			if !IsDerived(raw) || c.derived == nil || !slices.Equal(c.derived.Q8Layers, q8) || c.derived.Form != form {
				t.Fatalf("the derived config's record: %+v", c.derived)
			}
			rec := &experts.HostRecord{Checkpoint: filepath.Join(out, "model.safetensors.index.json"), Act: c.ExpertAct(), Layers: map[int]experts.MXFP4{}}
			for v := range c.Layers() {
				rec.Layers[v] = c.HostExperts(v)
			}
			h, err := experts.OpenHost(rec, c.ExpertShape())
			if err != nil {
				t.Fatal(err)
			}
			defer h.Close()
			if b := h.ChoiceBias(1); len(b) != E || b[1] != -0.2 {
				t.Errorf("layer 1's router bias %v", b)
			}
			x := make([]float32, H)
			for i := range x {
				x[i] = float32(r.NormFloat64())
			}
			idx, wt := []int{3, 1}, []float32{0.7, 0.3}
			for l := range 2 {
				got := [][]float32{make([]float32, H)}
				if err := h.Run(l, [][]float32{x}, [][]int{idx}, [][]float32{wt}, got); err != nil {
					t.Fatal(err)
				}
				want := make([]float64, H)
				p := fmt.Sprintf("%slayers.%d.mlp.experts.", prefix, l)
				for k, e := range idx {
					gu := releaseExpert(tensors, p+"w13_weight", e, 2*I, H, l == 0)
					dn := releaseExpert(tensors, p+"w2_weight", e, H, I, l == 0)
					act := make([]float64, I)
					for j := range I {
						var g, u float64
						for m := range H {
							g += gu[(2*j)*H+m] * float64(x[m]) // the gate the even rows
							u += gu[(2*j+1)*H+m] * float64(x[m])
						}
						act[j] = c.GateSoftcap * math.Tanh(g/c.GateSoftcap) * sigmoid(g) * c.UpSoftcap * math.Tanh(u/c.UpSoftcap)
					}
					for o := range H {
						var y float64
						for j := range I {
							y += dn[o*I+j] * act[j]
						}
						want[o] += float64(wt[k]) * y
					}
				}
				var dot, na, nb float64
				for o := range H {
					dot += want[o] * float64(got[0][o])
					na += want[o] * want[o]
					nb += float64(got[0][o]) * float64(got[0][o])
				}
				cos := dot / math.Sqrt(na*nb)
				t.Logf("layer %d: cos %.6f, norms %.4g and %.4g", l, cos, math.Sqrt(na), math.Sqrt(nb))
				// layer 1's MXFP8 in 4 bits (FormNVFP4): about 8.6 % a weight
				minCos, maxNorm := 0.999, 0.02
				if form == FormNVFP4 && l == 1 {
					minCos, maxNorm = 0.99, 0.05
				}
				if cos < minCos || math.Abs(math.Sqrt(nb/na)-1) > maxNorm {
					t.Errorf("layer %d: cos %.6f, norms %.4g and %.4g", l, cos, math.Sqrt(na), math.Sqrt(nb))
				}
			}
		})
	}
}
