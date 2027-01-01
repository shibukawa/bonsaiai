package ggmldec

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
)

// PLaMo3Config is PLaMo 3's hyperparameters as the GGUF has them (llama.cpp's plamo3).
type PLaMo3Config struct {
	Hidden, Layers, FF int
	Heads, HeadDim     int
	// KVHeads is each layer's key and value heads
	KVHeads []int
	// SWA marks the sliding window attention layers, of Window positions
	SWA    []bool
	Window int
	Eps    float32
	// the rope: NeoX, the full attention layers' YaRN (FreqScale of CtxOrig positions), the
	// sliding ones' their own base unscaled
	RopeDims              int
	FreqBase, FreqBaseSWA float32
	FreqScale             float32
	YaRN                  bool
	CtxOrig               int
	BetaFast, BetaSlow    float32
	Vocab                 int
}

func readPLaMo3Config(f *gguf.File) (PLaMo3Config, error) {
	if a := f.String("general.architecture"); a != "plamo3" {
		return PLaMo3Config{}, fmt.Errorf("ggmldec: not a plamo3 GGUF (%s)", a)
	}
	num := func(k string, d float64) float64 {
		if v, ok := f.Number("plamo3." + k); ok {
			return v
		}
		return d
	}
	c := PLaMo3Config{
		Hidden: int(num("embedding_length", 0)), Layers: int(num("block_count", 0)), FF: int(num("feed_forward_length", 0)),
		Heads: int(num("attention.head_count", 0)), HeadDim: int(num("attention.key_length", 0)),
		Window: int(num("attention.sliding_window", 0)), Eps: float32(num("attention.layer_norm_rms_epsilon", 1e-6)),
		FreqBase: float32(num("rope.freq_base", 10000)), FreqBaseSWA: float32(num("rope.freq_base_swa", 10000)),
		FreqScale: 1, BetaFast: float32(num("rope.scaling.yarn_beta_fast", 32)), BetaSlow: float32(num("rope.scaling.yarn_beta_slow", 1)),
	}
	c.CtxOrig = int(num("rope.scaling.original_context_length", num("context_length", 0)))
	if f.String("plamo3.rope.scaling.type") == "yarn" {
		c.YaRN = true
		if s := num("rope.scaling.factor", 0); s > 0 {
			c.FreqScale = float32(1 / s)
		}
	}
	if v := num("attention.value_length", float64(c.HeadDim)); int(v) != c.HeadDim {
		return c, fmt.Errorf("ggmldec: plamo3: keys of %d and values of %d a head", c.HeadDim, int(v))
	}
	c.RopeDims = int(num("rope.dimension_count", float64(c.HeadDim)))
	switch v := f.KV["plamo3.attention.head_count_kv"].(type) {
	case []float64:
		for _, x := range v {
			c.KVHeads = append(c.KVHeads, int(x))
		}
	case float64:
		for range c.Layers {
			c.KVHeads = append(c.KVHeads, int(v))
		}
	}
	// the sliding window layers: an array of marks, or a period whose last layer is full
	// (llama.cpp's set_swa_pattern, 8 by default)
	switch v := f.KV["plamo3.attention.sliding_window_pattern"].(type) {
	case []float64:
		for _, x := range v {
			c.SWA = append(c.SWA, x != 0)
		}
	default:
		period := 8
		if x, ok := v.(float64); ok {
			period = int(x)
		}
		for il := range c.Layers {
			c.SWA = append(c.SWA, c.Window > 0 && (period == 0 || il%period < period-1))
		}
	}
	emb, ok := f.Lookup("token_embd.weight")
	if !ok {
		return c, fmt.Errorf("ggmldec: no token_embd.weight")
	}
	c.Vocab = emb.Shape[0]
	if c.Hidden == 0 || c.Layers <= 0 || c.HeadDim == 0 || len(c.KVHeads) != c.Layers || len(c.SWA) != c.Layers {
		return c, fmt.Errorf("ggmldec: plamo3: hidden %d, %d layers, head %d, %d kv heads and %d sliding marks", c.Hidden, c.Layers, c.HeadDim, len(c.KVHeads), len(c.SWA))
	}
	return c, nil
}

// PLaMo3 is PLaMo 3's trunk on one backend (a decoder): its attention layers' f16 KV cache, the
// sliding window layers reading only their window.
type PLaMo3 struct {
	*decoder
	Cfg   PLaMo3Config
	rope  ggml.Rope
	ropeS ggml.Rope
}

// OpenPLaMo3 loads a plamo3 GGUF onto a backend, with a cache of ctx positions.
func OpenPLaMo3(l *ggml.Lib, be ggml.Backend, path string, ctx int) (*PLaMo3, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	cfg, err := readPLaMo3Config(f)
	if err != nil {
		f.Close()
		return nil, err
	}
	sh := shape{Hidden: cfg.Hidden, Layers: cfg.Layers, Vocab: cfg.Vocab, Eps: cfg.Eps, SWA: cfg.SWA, Window: cfg.Window,
		Conv: make([]bool, cfg.Layers)}
	for il := range cfg.Layers {
		sh.KVDim = append(sh.KVDim, cfg.HeadDim*cfg.KVHeads[il])
	}
	d, err := openDecoder(l, be, f, ctx, sh, nil)
	if err != nil {
		return nil, err
	}
	m := &PLaMo3{decoder: d, Cfg: cfg}
	// llama.cpp's for plamo3: NeoX; with YaRN its ext_factor 1 for every layer, the full ones'
	// frequencies scaled (ggml applies YaRN's magnitude itself: attn_factor stays 1), the sliding
	// ones' unscaled at their own base
	ext := float32(0)
	if cfg.YaRN {
		ext = 1
	}
	m.rope = ggml.Rope{Dims: cfg.RopeDims, Mode: ggml.RopeNeoX, CtxOrig: cfg.CtxOrig, FreqBase: cfg.FreqBase,
		FreqScale: cfg.FreqScale, ExtFactor: ext, AttnFactor: 1, BetaFast: cfg.BetaFast, BetaSlow: cfg.BetaSlow}
	m.ropeS = m.rope
	m.ropeS.FreqBase, m.ropeS.FreqScale = cfg.FreqBaseSWA, 1
	if err := d.start(m); err != nil {
		return nil, err
	}
	return m, nil
}

// plamoFFNScale is inScale for ffn_down's inputs: 1, none. PLaMo 3's SwiGLU outputs are large,
// and multiplied by 64 they overflowed fp16 in ggml-hexagon (every logit NaN on HTP0, right
// with the SwiGLU on the CPU); unscaled, stepping 60 tokens matches the CPU device (KL 0.015).
const plamoFFNScale = 1

// plamoAttnScale is inScale for attn_output's inputs in a call of n rows: inScale for up to
// hmxMinRows (ggml-hexagon's HVX products, every decode step: the reason for inScale), 8 for more
// (its HMX ones, prompts and checks of drafts). PLaMo 3 Translate 0.8B's attention outputs reach
// about a thousand on a translation's prompt, and multiplied by 64 they overflowed fp16 in the HMX
// products (every logit NaN at the prompt's end, "the model's state was lost"; right with 32).
// 8 leaves the HMX products' logits as 64 did where it did not overflow (0.8B and 2B, 320 rows of
// text: mean KL against the CPU device 0.0213 and 0.0157 with either; 1 gives 0.0234 and 0.0177).
func plamoAttnScale(n int) float32 {
	if n <= hmxMinRows {
		return inScale
	}
	return 8
}

// build is the trunk (llama.cpp's llama_model_plamo3::graph): the logits of the last row
// (every row with all).
func (m *PLaMo3) build(b *dBuilder, all bool) ggml.Tensor {
	c, cfg, n := b.c, &m.Cfg, int64(b.n)
	b.inputs()
	keep := n
	if !all {
		keep = 1
	}
	x := b.inEmb
	for il := range cfg.Layers {
		res := x
		cur := m.attention(b, il, b.norm(x, b.wt(il, "attn_norm.weight")))
		if il == cfg.Layers-1 && keep < n {
			cur = b.lastRows(cur, keep)
			res = b.lastRows(res, keep)
		}
		cur = c.Add(b.postK(cur, b.opt(il, "post_attention_norm"), plamoAttnScale(b.n)), res)
		h := b.norm(cur, b.wt(il, "ffn_norm.weight"))
		h = c.MulMat(b.wt(il, "ffn_down.weight"), c.SwiGLUHalves(c.MulMat(b.wt(il, "ffn_up.weight"), h)))
		x = c.Add(b.postK(h, b.opt(il, "post_ffw_norm"), plamoFFNScale), cur)
	}
	x = b.norm(x, m.w["output_norm.weight"])
	return c.MulMat(b.head(), x)
}

// attention is a layer's attention: the fused qkv, q and k normed by head and rotated, the
// output projected from inputs multiplied by plamoAttnScale (the sandwich norm after it takes it
// back).
func (m *PLaMo3) attention(b *dBuilder, il int, x ggml.Tensor) ggml.Tensor {
	c, cfg, n := b.c, &m.Cfg, int64(b.n)
	hd, nh, nkv := int64(cfg.HeadDim), int64(cfg.Heads), int64(cfg.KVHeads[il])
	qkv := c.MulMat(b.wt(il, "attn_qkv.weight"), x)
	es := m.l.RowSize(qkv.Type, 1)
	q := c.View3D(qkv, hd, nh, n, es*uintptr(hd), qkv.Nb[1], 0)
	k := c.View3D(qkv, hd, nkv, n, es*uintptr(hd), qkv.Nb[1], es*uintptr(hd*nh))
	v := c.Cont(c.View3D(qkv, hd, nkv, n, es*uintptr(hd), qkv.Nb[1], es*uintptr(hd*(nh+nkv))))
	q = b.norm(q, b.wt(il, "attn_q_norm.weight"))
	k = b.norm(k, b.wt(il, "attn_k_norm.weight"))
	r := &m.rope
	if cfg.SWA[il] {
		r = &m.ropeS
	}
	q = c.RopeExt(q, b.inPos, nil, r)
	k = c.RopeExt(k, b.inPos, nil, r)
	o := b.attend(il, q, k, v, hd, nkv)
	return c.MulMat(b.wt(il, "attn_output.weight"), c.Scale(c.Reshape2D(o, hd*nh, n), plamoAttnScale(b.n)))
}
