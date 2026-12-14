package ggmldec

import (
	"fmt"
	"math"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
)

// Gemma4Config is Gemma 4's hyperparameters as the GGUF has them (llama.cpp's gemma4; the dense
// models with per-layer embeddings, E2B and E4B).
type Gemma4Config struct {
	Hidden, Layers int
	Heads, KVHeads int
	// HeadDim is the full attention layers' head size, HeadDimSWA the sliding ones'
	HeadDim, HeadDimSWA int
	SWA                 []bool
	Window              int
	Eps                 float32
	// the rope: NeoX, the full attention layers' partial rotation as frequency factors
	// (rope_freqs) at FreqBase over RopeDims, the sliding ones' at FreqBaseSWA over RopeDimsSWA
	RopeDims, RopeDimsSWA int
	FreqBase, FreqBaseSWA float32
	// PLEDim is the per-layer embedding's size a layer (0: none)
	PLEDim int
	// KVFrom is the layers past the first with their own keys and values: each reads the last
	// such layer's of its kind (llama.cpp's kv_source)
	KVFrom   []int
	OwnKV    int // the layers with their own keys and values, from the first
	SoftCap  float32
	CtxTrain int
	Vocab    int
}

func readGemma4Config(f *gguf.File) (Gemma4Config, error) {
	if a := f.String("general.architecture"); a != "gemma4" {
		return Gemma4Config{}, fmt.Errorf("ggmldec: not a gemma4 GGUF (%s)", a)
	}
	num := func(k string, d float64) float64 {
		if v, ok := f.Number("gemma4." + k); ok {
			return v
		}
		return d
	}
	c := Gemma4Config{
		Hidden: int(num("embedding_length", 0)), Layers: int(num("block_count", 0)),
		Heads: int(num("attention.head_count", 0)), KVHeads: int(num("attention.head_count_kv", 0)),
		HeadDim: int(num("attention.key_length", 0)), HeadDimSWA: int(num("attention.key_length_swa", 0)),
		Window: int(num("attention.sliding_window", 0)), Eps: float32(num("attention.layer_norm_rms_epsilon", 1e-6)),
		FreqBase: float32(num("rope.freq_base", 1e6)), FreqBaseSWA: float32(num("rope.freq_base_swa", 1e4)),
		PLEDim: int(num("embedding_length_per_layer_input", 0)), SoftCap: float32(num("final_logit_softcapping", 0)),
		CtxTrain: int(num("context_length", 0)),
	}
	c.RopeDims = int(num("rope.dimension_count", float64(c.HeadDim)))
	c.RopeDimsSWA = int(num("rope.dimension_count_swa", float64(c.HeadDimSWA)))
	if v, _ := f.KV["gemma4.attention.sliding_window_pattern"].([]float64); len(v) == c.Layers {
		for _, x := range v {
			c.SWA = append(c.SWA, x != 0)
		}
	} else {
		return c, fmt.Errorf("ggmldec: gemma4: %d sliding window marks for %d layers", len(v), c.Layers)
	}
	shared := int(num("attention.shared_kv_layers", 0))
	c.OwnKV = c.Layers - shared
	if c.OwnKV < 2 {
		return c, fmt.Errorf("ggmldec: gemma4: %d layers of their own keys and values", c.OwnKV)
	}
	for il := range c.Layers {
		src := -1
		if il >= c.OwnKV {
			src = c.OwnKV - 1
			if c.SWA[il] {
				src = c.OwnKV - 2
			}
			if c.SWA[src] != c.SWA[il] {
				return c, fmt.Errorf("ggmldec: gemma4: layer %d reads layer %d's keys and values, of another kind", il, src)
			}
		}
		c.KVFrom = append(c.KVFrom, src)
	}
	emb, ok := f.Lookup("token_embd.weight")
	if !ok {
		return c, fmt.Errorf("ggmldec: no token_embd.weight")
	}
	c.Vocab = emb.Shape[0]
	if c.Hidden == 0 || c.Layers <= 0 || c.HeadDim == 0 || c.HeadDimSWA == 0 || c.KVHeads == 0 {
		return c, fmt.Errorf("ggmldec: gemma4: hidden %d, %d layers, heads of %d and %d, %d kv heads", c.Hidden, c.Layers, c.HeadDim, c.HeadDimSWA, c.KVHeads)
	}
	return c, nil
}

// headDim is layer il's head size.
func (c *Gemma4Config) headDim(il int) int {
	if c.SWA[il] {
		return c.HeadDimSWA
	}
	return c.HeadDim
}

// Gemma4 is Gemma 4's trunk on one backend (a decoder): the attention layers' f16 KV cache (the
// shared layers reading their sources'), the per-layer embeddings read on the host.
type Gemma4 struct {
	*decoder
	Cfg   Gemma4Config
	rope  ggml.Rope
	ropeS ggml.Rope
}

// gemma4Scale is inScale for the inputs of the projections the sandwich norms read: the
// attention's output (attn_output), the MLP's (ffn_down) and the per-layer embedding's (proj).
var gemma4Scale = [3]float32{inScale, inScale, inScale}

// OpenGemma4 loads a gemma4 GGUF onto a backend, with a cache of ctx positions. The per-layer
// embedding table stays in the file (its rows read on the host), and the shared layers' keys
// and values projections, unused, are not loaded.
func OpenGemma4(l *ggml.Lib, be ggml.Backend, path string, ctx int) (*Gemma4, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	cfg, err := readGemma4Config(f)
	if err != nil {
		f.Close()
		return nil, err
	}
	sh := shape{Hidden: cfg.Hidden, Layers: cfg.Layers, Vocab: cfg.Vocab, Eps: cfg.Eps, SWA: cfg.SWA, Window: cfg.Window,
		Conv: make([]bool, cfg.Layers), KVFrom: cfg.KVFrom}
	for il := range cfg.Layers {
		sh.KVDim = append(sh.KVDim, cfg.headDim(il)*cfg.KVHeads)
	}
	skip := func(name string) bool {
		if name == "per_layer_token_embd.weight" {
			return true
		}
		var il int
		var rest string
		if _, err := fmt.Sscanf(name, "blk.%d.%s", &il, &rest); err == nil && il < cfg.Layers && cfg.KVFrom[il] >= 0 {
			return strings.HasPrefix(rest, "attn_k") || strings.HasPrefix(rest, "attn_v")
		}
		return false
	}
	d, err := openDecoder(l, be, f, ctx, sh, skip)
	if err != nil {
		return nil, err
	}
	m := &Gemma4{decoder: d, Cfg: cfg}
	m.rope = ggml.Rope{Dims: cfg.RopeDims, Mode: ggml.RopeNeoX, CtxOrig: cfg.CtxTrain, FreqBase: cfg.FreqBase,
		FreqScale: 1, ExtFactor: 0, AttnFactor: 1, BetaFast: 32, BetaSlow: 1}
	m.ropeS = m.rope
	m.ropeS.Dims, m.ropeS.FreqBase = cfg.RopeDimsSWA, cfg.FreqBaseSWA
	if err := d.start(m); err != nil {
		return nil, err
	}
	return m, nil
}

// setRows sets the call's per-layer embedding rows, read from the file's table.
func (m *Gemma4) setRows(b *dBuilder, toks []int32) error {
	t := b.inRows
	if t == nil {
		return nil
	}
	rows, err := tableRows(m.file, "per_layer_token_embd.weight", m.Cfg.PLEDim*m.Cfg.Layers, m.Cfg.Vocab, toks)
	if err != nil {
		return err
	}
	ggml.Set(m.l, t, rows)
	return nil
}

// build is the trunk (llama.cpp's llama_model_gemma4::graph, its dense layers): the logits of
// the last row (every row with all). Past the layers with their own keys and values, which the
// others read and do not write, only the rows whose logits are wanted are computed (llama.cpp's
// prune_shared).
func (m *Gemma4) build(b *dBuilder, all bool) ggml.Tensor {
	c, cfg, n := b.c, &m.Cfg, int64(b.n)
	b.inputs()
	h := int64(cfg.Hidden)
	x := c.Scale(b.inEmb, float32(math.Sqrt(float64(h))))
	var ple ggml.Tensor // (PLEDim, Layers, n)
	if cfg.PLEDim > 0 {
		pd, nl := int64(cfg.PLEDim), int64(cfg.Layers)
		in := c.Input(c.New2D(ggml.F32, pd*nl, n))
		b.inRows = in
		tok := c.Reshape3D(c.Scale(in, float32(math.Sqrt(float64(pd))/math.Sqrt2)), pd, nl, n)
		proj := c.Reshape3D(c.MulMat(m.w["per_layer_model_proj.weight"], x), pd, nl, n)
		// project_per_layer_inputs: the projection's scale 1/sqrt(hidden) folded into the norm's
		// epsilon, the input's 1/sqrt(2) into its weight
		proj = c.Mul(c.RMSNorm(proj, cfg.Eps*float32(h)), c.Scale(m.w["per_layer_proj_norm.weight"], 1/math.Sqrt2))
		ple = c.Add(proj, tok)
	}
	pos, rows := b.inPos, n
	for il := range cfg.Layers {
		if il == cfg.OwnKV && !all && n > 1 {
			// the shared layers write no cache: the last row alone from here
			x = b.lastRows(x, 1)
			pos = c.View1D(b.inPos, 1, uintptr(n-1)*4)
			rows = 1
		}
		res := x
		cur := b.norm(x, b.wt(il, "attn_norm.weight"))
		cur = m.attention(b, il, cur, pos, rows)
		cur = b.postK(cur, b.wt(il, "post_attention_norm.weight"), gemma4Scale[0])
		attnOut := c.Add(cur, res)
		f := b.norm(attnOut, b.wt(il, "ffn_norm.weight"))
		f = c.GeGLU(c.MulMat(b.wt(il, "ffn_gate.weight"), f), c.MulMat(b.wt(il, "ffn_up.weight"), f))
		f = c.MulMat(b.wt(il, "ffn_down.weight"), scaled(c, f, gemma4Scale[1]))
		cur = c.Add(b.postK(f, b.wt(il, "post_ffw_norm.weight"), gemma4Scale[1]), attnOut)
		if ple != nil {
			pd := int64(cfg.PLEDim)
			slice := c.View2D(ple, pd, n, ple.Nb[2], uintptr(il)*ple.Nb[1]) // (PLEDim, n) of layer il
			if rows < n {
				slice = b.lastRows(slice, rows)
			}
			g := c.Mul(c.GELU(c.MulMat(b.wt(il, "inp_gate.weight"), cur)), slice)
			g = c.MulMat(b.wt(il, "proj.weight"), scaled(c, g, gemma4Scale[2]))
			cur = c.Add(cur, b.postK(g, b.wt(il, "post_norm.weight"), gemma4Scale[2]))
		}
		if s := b.opt(il, "layer_output_scale.weight"); s != nil {
			cur = c.Mul(cur, s)
		}
		x = cur
	}
	if !all && rows > 1 {
		x = b.lastRows(x, 1)
	}
	x = b.norm(x, m.w["output_norm.weight"])
	logits := c.MulMat(b.head(), x)
	if cfg.SoftCap > 0 {
		logits = c.Scale(c.Tanh(c.Scale(logits, 1/cfg.SoftCap)), cfg.SoftCap)
	}
	return logits
}

// scaled is t multiplied by k, or t when k is 1.
func scaled(c *ggml.Ctx, t ggml.Tensor, k float32) ggml.Tensor {
	if k == 1 {
		return t
	}
	return c.Scale(t, k)
}

// attention is a layer's attention (rows of them, the call's last when fewer than its rows):
// q, k normed by head with weights and v without, rotated, the scores unscaled (Gemma 4's
// scaling 1); a shared layer reads its source's cache.
func (m *Gemma4) attention(b *dBuilder, il int, x, pos ggml.Tensor, rows int64) ggml.Tensor {
	c, cfg := b.c, &m.Cfg
	hd, nh, nkv := int64(cfg.headDim(il)), int64(cfg.Heads), int64(cfg.KVHeads)
	r, ff := &m.rope, m.w["rope_freqs.weight"]
	if cfg.SWA[il] {
		r, ff = &m.ropeS, nil
	}
	q := c.Reshape3D(c.MulMat(b.wt(il, "attn_q.weight"), x), hd, nh, rows)
	q = c.RopeExt(b.norm(q, b.wt(il, "attn_q_norm.weight")), pos, ff, r)
	var k, v ggml.Tensor
	if cfg.KVFrom[il] < 0 {
		k = c.Reshape3D(c.MulMat(b.wt(il, "attn_k.weight"), x), hd, nkv, rows)
		if w := b.opt(il, "attn_v.weight"); w != nil {
			v = c.Reshape3D(c.MulMat(w, x), hd, nkv, rows)
		} else {
			v = k // use_alternative_attention: the keys' projection
		}
		k = c.RopeExt(b.norm(k, b.wt(il, "attn_k_norm.weight")), pos, ff, r)
		v = c.RMSNorm(v, cfg.Eps)
	}
	o := b.attendScaled(il, q, k, v, hd, nkv, 1)
	return c.MulMat(b.wt(il, "attn_output.weight"), scaled(c, c.Reshape2D(o, hd*nh, rows), gemma4Scale[0]))
}
