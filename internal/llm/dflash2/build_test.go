package dflash2

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/milcpu"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// tinyJSON is a small DFlash2 drafter as its config.json says it (RadixArk's for Qwen4-35B-A3B,
// shrunk): 2 layers of 32, GQA of 4 heads on 2, a block of 4, the features of 2 target layers,
// a window of 6 positions.
const tinyJSON = `{"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": 32,
	"num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
	"intermediate_size": 48, "vocab_size": 64, "draft_vocab_size": 64, "rms_norm_eps": 1e-6,
	"hidden_act": "silu", "attention_bias": false, "use_gemma_norm": false, "is_causal": true,
	"layer_types": ["sliding_attention", "sliding_attention"], "sliding_window": 6,
	"use_sliding_window": true, "rope_theta": 10000, "partial_rotary_factor": 1.0,
	"rope_scaling": {"rope_theta": 10000, "partial_rotary_factor": 1.0, "rope_type": "default", "use_fope": false},
	"rope_is_neox_style": true, "has_embed_tokens": false, "tie_word_embeddings": false,
	"dflash_config": {"block_size": 4, "target_layer_ids": [1, 3], "num_target_layers": null,
		"mask_token_id": 63, "mask_token": "<|MASK|>", "attention_mode": "gqa", "conv_kernel_size": 2,
		"conv_group_size": 4, "selector_rank": 8, "selector_top_k": 4, "output_multiplier": 1.0,
		"final_logit_softcapping": null, "projector_type": null, "attention_sink_bias": false,
		"attention_value_scale": null}}`

func tiny(t *testing.T) (*Config, llm.Synthetic) {
	t.Helper()
	c, err := ParseConfig([]byte(tinyJSON))
	if err != nil {
		t.Fatal(err)
	}
	return c, llm.NewSynthetic(c)
}

func round16(v float64) float64 {
	return float64(mlpackage.Float16Value(mlpackage.Float16Bits(float32(v))))
}

func f16(t *testing.T, w llm.Weights, name string) []float64 {
	t.Helper()
	v, _, err := w.Get(name)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = round16(float64(x))
	}
	return out
}

func matvec(m []float64, rows int, v []float64) []float64 {
	cols := len(v)
	y := make([]float64, rows)
	for r := range y {
		for j := range cols {
			y[r] += m[r*cols+j] * v[j]
		}
	}
	return y
}

func rms(v, w []float64, eps float64) []float64 {
	var s float64
	for _, x := range v {
		s += x * x
	}
	r := 1 / math.Sqrt(s/float64(len(v))+round16(eps))
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = x * r * w[i]
	}
	return out
}

func silu(x float64) float64 { return x / (1 + math.Exp(-x)) }

// ref is DFlash2DraftModel's forward (sglang's models/dflash.py: DFlashDecoderLayer with
// DFlashGroupedConv, DFlashAttention with kv_proj_only for the context, the final norm,
// _draft_rows, the target's lm_head and the selector's hidden_projection) written out in float64
// over a block whose context is every row of feats before it, its anchor at len(feats). Weights
// are rounded to fp16, as the program stores them, and so are the rotary tables.
type ref struct {
	t *testing.T
	c *Config
	w llm.Weights
	// ring is the context positions before the call's fresh ones that a full_attention layer sees
	// (the program's ring; the checkpoint's sees them all)
	ring, fresh int
}

// sees reports whether the block's row at qp sees the key at pos in layer l, the anchor at P:
// sglang's causal rows within the window; speculators' whole block, the window's positions
// before the anchor in a sliding layer, and in a full one every position (of the ring).
func (r ref) sees(l, pos, qp, P, win int) bool {
	c := r.c
	if !c.blockSeesAll() {
		return pos <= qp && qp-pos < win
	}
	switch {
	case pos >= P:
		return true
	case c.full(l):
		return P-r.fresh-pos <= r.ring
	}
	return P-pos <= win
}

func (r ref) forward(feats [][]float64, x [][]float64) (logits, sel [][]float64) {
	c, t, w := r.c, r.t, r.w
	d, nh, nkv, hd := c.HiddenSize, c.NumHeads, c.NumKVHeads, c.HeadDim
	b, P := len(x), len(feats)
	k, gs := c.DFlash.ConvKernel, c.DFlash.ConvGroup
	groups := d / gs
	inv := make([]float64, hd/2)
	for i := range inv {
		inv[i] = 1 / math.Pow(c.RopeTheta, float64(2*i)/float64(hd))
	}
	rope := func(v []float64, pos int) []float64 {
		out := make([]float64, hd)
		if c.Liquid {
			// lfm3-metal's rope_il: pairs of adjacent dims (2i, 2i+1), on the checkpoint's own order
			for i := range hd / 2 {
				a := float64(pos) * inv[i]
				cos, sin := round16(math.Cos(a)), round16(math.Sin(a))
				out[2*i] = v[2*i]*cos - v[2*i+1]*sin
				out[2*i+1] = v[2*i+1]*cos + v[2*i]*sin
			}
			return out
		}
		for j := range hd {
			a := float64(pos) * inv[j%(hd/2)]
			cos, sin := round16(math.Cos(a)), round16(math.Sin(a))
			rh := v[(j+hd/2)%hd]
			if j < hd/2 {
				rh = -rh
			}
			out[j] = v[j]*cos + rh*sin
		}
		return out
	}
	// project_target_hidden
	fc, hn := f16(t, w, "fc.weight"), f16(t, w, "hidden_norm.weight")
	ctx := make([][]float64, P)
	for p := range P {
		ctx[p] = rms(matvec(fc, d, feats[p]), hn, c.NormEps)
	}
	// conv: the kernels of both sides from a projection of the sublayer's input
	conv := func(p string, in [][]float64) (out [][]float64, finish func([][]float64) [][]float64) {
		kp, base := f16(t, w, p+"kernel_projection.weight"), f16(t, w, p+"base_kernel")
		coef := func(side, tap, row, ch int, proj []float64) float64 {
			return base[(side*k+tap)*d+ch] + proj[(side*k+tap)*groups+ch/gs]
		}
		projs := make([][]float64, b)
		for i := range b {
			projs[i] = matvec(kp, 2*k*groups, in[i])
		}
		apply := func(side int, v [][]float64) [][]float64 {
			o := make([][]float64, b)
			for i := range b {
				o[i] = make([]float64, d)
				for ch := range d {
					for tap := range k {
						if i-tap >= 0 {
							o[i][ch] += coef(side, tap, i, ch, projs[i]) * v[i-tap][ch]
						}
					}
				}
			}
			return o
		}
		return apply(0, in), func(v [][]float64) [][]float64 { return apply(1, v) }
	}
	h := make([][]float64, b)
	for i := range b {
		h[i] = append([]float64(nil), x[i]...)
	}
	heads := func(v []float64, n int, norm []float64, pos int) [][]float64 {
		out := make([][]float64, n)
		for j := range n {
			hv := v[j*hd : (j+1)*hd]
			if norm != nil {
				hv = rope(rms(hv, norm, c.NormEps), pos)
			}
			out[j] = hv
		}
		return out
	}
	win := c.Window()
	for l := range c.NumLayers {
		lp := c.layer(l)
		a := lp + "self_attn."
		wq, wk, wv, wo := f16(t, w, a+"q_proj.weight"), f16(t, w, a+"k_proj.weight"), f16(t, w, a+"v_proj.weight"), f16(t, w, a+"o_proj.weight")
		qn, kn := f16(t, w, a+"q_norm.weight"), f16(t, w, a+"k_norm.weight")
		type kv struct {
			pos  int
			k, v [][]float64
		}
		var keys []kv
		for p := range P {
			keys = append(keys, kv{p, heads(matvec(wk, nkv*hd, ctx[p]), nkv, kn, p), heads(matvec(wv, nkv*hd, ctx[p]), nkv, nil, 0)})
		}
		in := make([][]float64, b)
		for i := range b {
			in[i] = rms(h[i], f16(t, w, lp+"input_layernorm.weight"), c.NormEps)
		}
		hc, finish := conv(lp+"attention_conv.", in)
		qs := make([][][]float64, b)
		for i := range b {
			qs[i] = heads(matvec(wq, nh*hd, hc[i]), nh, qn, P+i)
			keys = append(keys, kv{P + i, heads(matvec(wk, nkv*hd, hc[i]), nkv, kn, P+i), heads(matvec(wv, nkv*hd, hc[i]), nkv, nil, 0)})
		}
		att := make([][]float64, b)
		for i := range b {
			qp := P + i
			att[i] = make([]float64, nh*hd)
			for hh := range nh {
				g := hh / (nh / nkv)
				var scores []float64
				var vis []kv
				for _, e := range keys {
					if r.sees(l, e.pos, qp, P, win) {
						var s float64
						for j := range hd {
							s += qs[i][hh][j] * e.k[g][j]
						}
						scores = append(scores, s/math.Sqrt(float64(hd)))
						vis = append(vis, e)
					}
				}
				mx := math.Inf(-1)
				for _, s := range scores {
					mx = max(mx, s)
				}
				var sum float64
				for j := range scores {
					scores[j] = math.Exp(scores[j] - mx)
					sum += scores[j]
				}
				for j, e := range vis {
					for dd := range hd {
						att[i][hh*hd+dd] += scores[j] / sum * e.v[g][dd]
					}
				}
			}
			att[i] = matvec(wo, d, att[i])
		}
		att = finish(att)
		for i := range b {
			for j := range d {
				h[i][j] += att[i][j]
			}
			in[i] = rms(h[i], f16(t, w, lp+"post_attention_layernorm.weight"), c.NormEps)
		}
		mc, finishM := conv(lp+"mlp_conv.", in)
		mp := lp + "mlp."
		gate, up, down := f16(t, w, mp+"gate_proj.weight"), f16(t, w, mp+"up_proj.weight"), f16(t, w, mp+"down_proj.weight")
		mo := make([][]float64, b)
		for i := range b {
			gv, uv := matvec(gate, c.IntermediateSize, mc[i]), matvec(up, c.IntermediateSize, mc[i])
			for j := range gv {
				gv[j] = silu(gv[j]) * uv[j]
			}
			mo[i] = matvec(down, d, gv)
		}
		mo = finishM(mo)
		for i := range b {
			for j := range d {
				h[i][j] += mo[i][j]
			}
		}
	}
	head, proj, fn := f16(t, w, c.Head), f16(t, w, "candidate_selector.hidden_projection.weight"), f16(t, w, "norm.weight")
	for i := 1; i < b; i++ {
		f := rms(h[i], fn, c.NormEps)
		logits = append(logits, matvec(head, c.VocabSize, f))
		sel = append(sel, matvec(proj, c.DFlash.SelectorRank, f))
	}
	return logits, sel
}

// buildProgram builds the drafter's call and loads it into the CPU interpreter.
func buildProgram(t *testing.T, c *Config, w llm.Weights, opts llm.Options) (*milcpu.Program, []mlpackage.Feature, []mlpackage.Feature) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "weight.bin")
	blobs, err := mlpackage.NewBlobWriter(path)
	if err != nil {
		t.Fatal(err)
	}
	b := mlpackage.NewBuilder("CoreML8", blobs)
	ins, outs, err := c.BuildCached(b, w, opts)
	if err != nil {
		t.Fatal(err)
	}
	var names []*mlpackage.Var
	for _, o := range outs {
		names = append(names, &mlpackage.Var{Name: o.Name})
	}
	prog := b.Finish(names...)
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

// value is a deterministic test input in (-scale, scale), fp16 exact.
func value(i, j int, scale float64) float64 {
	return round16(scale * math.Sin(float64(i*131+j*17)*0.37+0.1))
}

func relErr(got []float32, want [][]float64, w int) float64 {
	var se, sr float64
	for i, row := range want {
		for j, r := range row {
			e := float64(got[i*w+j]) - r
			se += e * e
			sr += r * r
		}
	}
	return math.Sqrt(se / sr)
}

// drafter runs the program as the host does: calls of valid new context rows each, the ring
// written from kv_k_N_new and kv_v_N_new at position mod cache.
type drafter struct {
	t     *testing.T
	c     *Config
	p     *milcpu.Program
	ins   []mlpackage.Feature
	cache int
	ring  map[string][]float32
	pos   int
}

func newDrafter(t *testing.T, c *Config, w llm.Weights, cache int) *drafter {
	p, ins, _ := buildProgram(t, c, w, llm.Options{Seq: c.Block(), Cache: cache, Format: "fp16", FormatFor: []string{"lm_head=fp16"}})
	dr := &drafter{t: t, c: c, p: p, ins: ins, cache: cache, ring: map[string][]float32{}}
	for _, f := range ins {
		if len(f.Name) > 3 && f.Name[:3] == "kv_" {
			dr.ring[f.Name] = make([]float32, f.Shape[1]*f.Shape[2]*f.Shape[3])
		}
	}
	return dr
}

// call adds feats (valid rows) to the context and drafts the block x after them.
func (dr *drafter) call(feats, x [][]float64) (y, sel []float32) {
	c, b := dr.c, dr.c.Block()
	in := map[string]milcpu.Tensor{}
	xs := make([]float32, b*c.HiddenSize)
	for i := range b {
		for j := range c.HiddenSize {
			xs[i*c.HiddenSize+j] = float32(x[i][j])
		}
	}
	// the rows after feats padded with them, as the host does (a norm of zeros is NaN in fp16)
	ctx := make([]float32, b*c.Features())
	for i := range b {
		for j, v := range feats[i%len(feats)] {
			ctx[i*c.Features()+j] = float32(v)
		}
	}
	vals := c.StepInputs(dr.pos, len(feats), b, dr.cache)
	for _, f := range dr.ins {
		var v []float32
		switch {
		case f.Name == "x":
			v = xs
		case f.Name == "ctx":
			v = ctx
		case dr.ring[f.Name] != nil:
			v = dr.ring[f.Name]
		default:
			v = vals[f.Name]
		}
		if v == nil {
			dr.t.Fatalf("no value for %s", f.Name)
		}
		in[f.Name] = milcpu.Tensor{Shape: f.Shape, Data: v}
	}
	out, err := dr.p.Run(in, milcpu.Options{})
	if err != nil {
		dr.t.Fatal(err)
	}
	for name, ring := range dr.ring {
		nw := out[name+"_new"].Data
		heads, hd := 2, c.HeadDim
		heads = len(ring) / (dr.cache * hd)
		for r := range feats {
			slot := (dr.pos + r) % dr.cache
			for h := range heads {
				copy(ring[(h*dr.cache+slot)*hd:(h*dr.cache+slot+1)*hd], nw[(h*b+r)*hd:(h*b+r+1)*hd])
			}
		}
	}
	dr.pos += len(feats)
	return out["y"].Data, out["sel"].Data
}

// Calls of 1 to 4 new context rows, past the window and around the ring (of the window's
// length, and longer), give the reference's logits and selector rows of each block.
func TestAgainstFP64(t *testing.T) {
	c, w := tiny(t)
	testAgainstFP64(t, c, w)
}

// tinySpeculators is a small drafter of vLLM's speculators (rasyosef's for Gemma 4 E2B, shrunk):
// sliding layers seeing every row of the block, a full_attention layer, the features of 2
// target layers as vLLM's aux_hidden_state_layer_ids name them.
const tinySpeculators = `{"architectures": ["DFlash2DraftModel"], "aux_hidden_state_layer_ids": [1, 3],
	"block_size": 4, "conv_group_size": 4, "conv_kernel_size": 2, "draft_vocab_size": 64, "mask_token_id": 4,
	"sample_from_anchor": false, "selector_rank": 8, "selector_top_k": 4, "sliding_window_non_causal": true,
	"speculators_model_type": "dflash2", "target_hidden_size": null, "tie_word_embeddings": false,
	"transformer_layer_config": {"attention_bias": false, "head_dim": 8, "hidden_act": "silu", "hidden_size": 32,
		"intermediate_size": 48, "layer_types": ["sliding_attention", "full_attention"], "model_type": "qwen3",
		"num_attention_heads": 4, "num_hidden_layers": 2, "num_key_value_heads": 2, "rms_norm_eps": 1e-06,
		"rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}, "sliding_window": 6, "vocab_size": 64}}`

// The same for a drafter of speculators: its rows see the whole block, its sliding layer the
// window before the anchor, its full layer all the ring holds.
func TestSpeculatorsAgainstFP64(t *testing.T) {
	c, err := ParseConfig([]byte(tinySpeculators))
	if err != nil {
		t.Fatal(err)
	}
	if !c.Speculators || !c.full(1) || c.full(0) {
		t.Fatalf("parsed %+v", c)
	}
	testAgainstFP64(t, c, llm.NewSynthetic(c))
}

func testAgainstFP64(t *testing.T, c *Config, w llm.Synthetic) {
	testAgainstRef(t, c, w, w)
}

// testAgainstRef runs the program on the checkpoint w and the reference on rw (the same tensors,
// as the reference reads them).
func testAgainstRef(t *testing.T, c *Config, w, rw llm.Weights) {
	for _, cache := range []int{6, 9} {
		t.Run(fmt.Sprint(cache), func(t *testing.T) {
			dr := newDrafter(t, c, w, cache)
			var all [][]float64
			step := 0
			for _, n := range []int{3, 1, 4, 2, 4, 1, 3} {
				var feats [][]float64
				for range n {
					row := make([]float64, c.Features())
					for j := range row {
						row[j] = value(len(all), j, 2)
					}
					feats = append(feats, row)
					all = append(all, row)
				}
				x := make([][]float64, c.Block())
				for i := range x {
					x[i] = make([]float64, c.HiddenSize)
					for j := range x[i] {
						x[i][j] = value(1000+step*10+i, j, 4)
					}
				}
				y, sel := dr.call(feats, x)
				wantY, wantSel := ref{t, c, rw, cache, n}.forward(all, x)
				ey, es := relErr(y, wantY, c.VocabSize), relErr(sel, wantSel, c.DFlash.SelectorRank)
				if ey > 1e-4 || es > 1e-4 {
					t.Errorf("call %d (context %d): logits relative error %g, selector rows %g", step, len(all), ey, es)
				} else {
					t.Logf("call %d (context %d): logits %.2g, selector rows %.2g", step, len(all), ey, es)
				}
				step++
			}
		})
	}
}

// tinyLiquid is a small native drafter of Liquid AI (LiquidAI/LFM3-1.7B-DFlash2's config.json,
// shrunk): full attention layers, RoPE on pairs of dims, no mask token in the config.
const tinyLiquid = `{"hidden_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
	"intermediate_size": 48, "num_hidden_layers": 2, "block_size": 4, "target_layer_ids": [1, 3],
	"max_position_embeddings": 128000, "rope_theta": 1000000.0, "norm_eps": 1e-05, "conv_kernel_size": 2,
	"conv_group_size": 4, "selector_rank": 8, "selector_top_k": 4, "vocab_size": 64,
	"architectures": ["DFlash2DraftLfm3"], "model_type": "lfm3_dflash2_draft", "torch_dtype": "bfloat16",
	"prediction_tokens": 3, "verified_anchor_tokens": 1, "rope_is_neox_style": false,
	"trained_context_length": 32768, "target_model": "LiquidAI/LFM3-1.7B"}`

// liquidRenamed reads a Liquid AI checkpoint under the names the reference reads, its tensors as
// they are (the reference rotates pairs of dims, as lfm3-metal does).
type liquidRenamed struct{ *liquidWeights }

func (w liquidRenamed) Get(n string) ([]float32, []int, error) {
	name, _ := w.name(n)
	return w.Weights.Get(name)
}

// The program on a Liquid AI checkpoint (renamed, each head's query and key dims from pairs to
// halves: LiquidWeights) gives what lfm3-metal's drafter computes on it: the reference with its
// names, its order and RoPE on pairs; every row of a block sees the others and the whole context.
func TestLiquidAgainstFP64(t *testing.T) {
	c, err := ParseConfig([]byte(tinyLiquid))
	if err != nil {
		t.Fatal(err)
	}
	if !c.Liquid || !c.full(0) || !c.full(1) || c.DFlash.MaskToken != LiquidMaskToken || c.Block() != 4 || c.NormEps != 1e-5 {
		t.Fatalf("parsed %+v", c)
	}
	c.SlidingWindow = 6 // rings of 6 and 9, around which the full layers see what they hold
	// the checkpoint: the tensors under Liquid AI's names
	ck := llm.Synthetic{}
	lw := &liquidWeights{hd: c.HeadDim}
	for n, shape := range c.Tensors() {
		name, _ := lw.name(n)
		ck[name] = shape
	}
	if _, ok := ck["layers.1.mlp.w3.weight"]; !ok {
		t.Fatalf("no layers.1.mlp.w3.weight among %v", ck.Names())
	}
	sharp := sharpNorms{ck}
	testAgainstRef(t, c, c.LiquidWeights(sharp), liquidRenamed{&liquidWeights{Weights: sharp, hd: c.HeadDim}})
}

// sharpNorms is w with the queries' and keys' norms 10 times larger: scores far from uniform, so
// that a wrong order of the dims RoPE pairs shows in the logits (with w's, 1e-5 of them).
type sharpNorms struct{ llm.Synthetic }

func (w sharpNorms) Get(n string) ([]float32, []int, error) {
	v, shape, err := w.Synthetic.Get(n)
	if err == nil && strings.HasSuffix(n, "_layernorm.weight") && strings.Contains(n, "self_attn.") {
		for i := range v {
			v[i] *= 10
		}
	}
	return v, shape, err
}

// halves undoes lfm3-metal's lfm.py interleaved (a GGUF's halves to the checkpoint's pairs).
func TestHalves(t *testing.T) {
	const hd, cols, heads = 8, 3, 2
	v := make([]float32, heads*hd*cols)
	for i := range v {
		v[i] = float32(i)
	}
	// interleaved: out[2i+s] = in[s*hd/2+i] within a head
	pairs := make([]float32, len(v))
	for h := range heads {
		for i := range hd / 2 {
			for s := range 2 {
				copy(pairs[(h*hd+2*i+s)*cols:(h*hd+2*i+s+1)*cols], v[(h*hd+s*hd/2+i)*cols:(h*hd+s*hd/2+i+1)*cols])
			}
		}
	}
	got := halves(pairs, heads*hd, cols, hd)
	for i := range v {
		if got[i] != v[i] {
			t.Fatalf("halves(interleaved(v))[%d] = %g, not %g", i, got[i], v[i])
		}
	}
}

func TestParseLiquidRejects(t *testing.T) {
	for _, change := range []struct{ old, new string }{
		{`"rope_is_neox_style": false`, `"rope_is_neox_style": true`},
		{`"verified_anchor_tokens": 1`, `"verified_anchor_tokens": 2`},
		{`"prediction_tokens": 3`, `"prediction_tokens": 7`},
		{`["DFlash2DraftLfm3"]`, `["DFlash2DraftModel"]`},
	} {
		raw := replaceOnce(t, tinyLiquid, change.old, change.new)
		if _, err := ParseConfig([]byte(raw)); err == nil {
			t.Errorf("%s accepted", change.new)
		}
	}
}

func TestParseRejects(t *testing.T) {
	for _, change := range []struct{ old, new string }{
		{`"is_causal": true`, `"is_causal": false`},
		{`"hidden_act": "silu"`, `"hidden_act": "gelu"`},
		{`"final_logit_softcapping": null`, `"final_logit_softcapping": 30.0`},
		{`"attention_value_scale": null`, `"attention_value_scale": 0.5`},
		{`"use_gemma_norm": false`, `"use_gemma_norm": true`},
		{`"rope_type": "default"`, `"rope_type": "yarn"`},
		{`"layer_types": ["sliding_attention", "sliding_attention"]`, `"layer_types": ["sliding_attention", "full_attention"]`},
		{`"architectures": ["DFlash2DraftModel"]`, `"architectures": ["DFlashDraftModel"]`},
		{`"attention_value_scale": null}`, `"attention_value_scale": null, "feature_source": "stream_mean"}`},
	} {
		raw := replaceOnce(t, tinyJSON, change.old, change.new)
		if _, err := ParseConfig([]byte(raw)); err == nil {
			t.Errorf("%s accepted", change.new)
		}
	}
}

func replaceOnce(t *testing.T, s, old, new string) string {
	t.Helper()
	for i := 0; i+len(old) <= len(s); i++ {
		if s[i:i+len(old)] == old {
			return s[:i] + new + s[i+len(old):]
		}
	}
	t.Fatalf("%q not in the config", old)
	return ""
}
