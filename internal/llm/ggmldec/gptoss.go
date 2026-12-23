package ggmldec

import (
	"fmt"
	"math"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
)

// GptOssArch is the GGUF architecture of gpt-oss (llama.cpp's openai-moe).
const GptOssArch = "gpt-oss"

// GptOssConfig is gpt-oss's hyperparameters as the GGUF has them.
type GptOssConfig struct {
	Hidden, Layers       int
	Heads, KVHeads, Head int
	Experts, ExpertsUsed int
	Window               int
	SWA                  []bool
	Eps                  float32
	FreqBase, FreqScale  float32
	CtxOrig              int
	BetaFast, BetaSlow   float32
	Vocab                int
}

func readGptOssConfig(f *gguf.File) (GptOssConfig, error) {
	if a := f.String("general.architecture"); a != GptOssArch {
		return GptOssConfig{}, fmt.Errorf("ggmldec: not a %s GGUF (%s)", GptOssArch, a)
	}
	num := func(k string, d float64) float64 {
		if v, ok := f.Number(GptOssArch + "." + k); ok {
			return v
		}
		return d
	}
	c := GptOssConfig{
		Hidden: int(num("embedding_length", 0)), Layers: int(num("block_count", 0)),
		Heads: int(num("attention.head_count", 0)), KVHeads: int(num("attention.head_count_kv", 0)),
		Head: int(num("attention.key_length", 64)), Experts: int(num("expert_count", 0)), ExpertsUsed: int(num("expert_used_count", 0)),
		Window: int(num("attention.sliding_window", 128)), Eps: float32(num("attention.layer_norm_rms_epsilon", 1e-5)),
		FreqBase: float32(num("rope.freq_base", 150000)), FreqScale: 1, CtxOrig: int(num("rope.scaling.original_context_length", 4096)),
		BetaFast: float32(num("rope.scaling.yarn_beta_fast", 32)), BetaSlow: float32(num("rope.scaling.yarn_beta_slow", 1)),
	}
	if f.String(GptOssArch+".rope.scaling.type") == "yarn" {
		if s := num("rope.scaling.factor", 0); s > 0 {
			c.FreqScale = float32(1 / s)
		}
	}
	if v := num("attention.value_length", float64(c.Head)); int(v) != c.Head {
		return c, fmt.Errorf("ggmldec: gpt-oss: keys of %d and values of %d a head", c.Head, int(v))
	}
	// the sliding window layers: an array of marks, or llama.cpp's pattern of 2 (the even layers)
	switch v := f.KV[GptOssArch+".attention.sliding_window_pattern"].(type) {
	case []float64:
		for _, x := range v {
			c.SWA = append(c.SWA, x != 0)
		}
	default:
		for il := range c.Layers {
			c.SWA = append(c.SWA, il%2 == 0)
		}
	}
	emb, ok := f.Lookup("token_embd.weight")
	if !ok {
		return c, fmt.Errorf("ggmldec: no token_embd.weight")
	}
	c.Vocab = emb.Shape[0]
	if c.Hidden == 0 || c.Layers <= 0 || c.Heads == 0 || c.KVHeads == 0 || c.Experts == 0 || c.ExpertsUsed == 0 || len(c.SWA) != c.Layers {
		return c, fmt.Errorf("ggmldec: gpt-oss: hidden %d, %d layers, %d/%d heads, %d of %d experts, %d sliding marks",
			c.Hidden, c.Layers, c.Heads, c.KVHeads, c.ExpertsUsed, c.Experts, len(c.SWA))
	}
	return c, nil
}

// GptOss is gpt-oss's trunk on one backend (a decoder): attention with a learned sink a head, its
// layers alternately of a sliding window and full, and a mixture of experts (MXFP4) of a softmax
// over the router's top experts.
type GptOss struct {
	*decoder
	Cfg  GptOssConfig
	rope ggml.Rope
	// capture keeps each layer's experts' inputs, activations and choices of the last graph
	// built (caps) for an importance matrix (WriteGptOssSmall)
	capture bool
	caps    []gptOssCap
}

// gptOssCap is a layer's tensors of a call for an importance matrix: x the rows the experts'
// up and gate read (hidden, n), act what down reads (ff, k, n), logits the router's (experts, n:
// its top k chose them; argsort's top k is a view the host does not read whole).
type gptOssCap struct {
	il             int
	x, act, logits ggml.Tensor
}

// OpenGptOss loads a gpt-oss GGUF onto a backend, with a cache of ctx positions. The token table
// stays in the file (the host reads its rows); the output layer is its own.
func OpenGptOss(l *ggml.Lib, be ggml.Backend, path string, ctx int) (*GptOss, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	cfg, err := readGptOssConfig(f)
	if err != nil {
		f.Close()
		return nil, err
	}
	// the sliding window layers' caches in rings of 1280 rows: 24 KB a position, not 48, which
	// leaves the HTP session room for longer caches (docs/design/qualcomm-hexagon.md)
	sh := shape{Hidden: cfg.Hidden, Layers: cfg.Layers, Vocab: cfg.Vocab, Eps: cfg.Eps, SWA: cfg.SWA, Window: cfg.Window,
		Conv: make([]bool, cfg.Layers), SWARing: true, CheckRows: CheckRowsN}
	for range cfg.Layers {
		sh.KVDim = append(sh.KVDim, cfg.Head*cfg.KVHeads)
	}
	d, err := openDecoder(l, be, f, ctx, sh, func(name string) bool { return name == "token_embd.weight" })
	if err != nil {
		return nil, err
	}
	m := &GptOss{decoder: d, Cfg: cfg}
	// llama.cpp's for gpt-oss: NeoX, YaRN for every layer (ext_factor 1; ggml applies YaRN's
	// magnitude itself, attn_factor 1)
	ext := float32(0)
	if cfg.FreqScale != 1 {
		ext = 1
	}
	m.rope = ggml.Rope{Dims: cfg.Head, Mode: ggml.RopeNeoX, CtxOrig: cfg.CtxOrig, FreqBase: cfg.FreqBase,
		FreqScale: cfg.FreqScale, ExtFactor: ext, AttnFactor: 1, BetaFast: cfg.BetaFast, BetaSlow: cfg.BetaSlow}
	if err := d.start(m); err != nil {
		return nil, err
	}
	return m, nil
}

// gptOssAlpha and gptOssLimit are gpt-oss's SwiGLU's (llama.cpp's LLM_FFN_SWIGLU_OAI_MOE).
const (
	gptOssAlpha = 1.702
	gptOssLimit = 7.0
)

// build is the trunk (llama.cpp's llama_model_openai_moe::graph): the logits of the last row
// (every row with all).
func (m *GptOss) build(b *dBuilder, all bool) ggml.Tensor {
	c, cfg, n := b.c, &m.Cfg, int64(b.n)
	b.inputs()
	if m.capture {
		m.caps = nil
	}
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
		cur = c.Add(cur, res)
		x = c.Add(m.experts(b, il, b.norm(cur, b.wt(il, "post_attention_norm.weight"))), cur)
	}
	x = b.norm(x, m.w["output_norm.weight"])
	return c.MulMat(b.head(), x)
}

// attention is a layer's attention: q, k and v with their biases, rotated, attended with the
// layer's sinks, projected with its bias.
func (m *GptOss) attention(b *dBuilder, il int, x ggml.Tensor) ggml.Tensor {
	c, cfg, n := b.c, &m.Cfg, int64(b.n)
	hd, nh, nkv := int64(cfg.Head), int64(cfg.Heads), int64(cfg.KVHeads)
	lin := func(name string) ggml.Tensor {
		return c.Add(c.MulMat(b.wt(il, name+".weight"), x), b.wt(il, name+".bias"))
	}
	q := c.RopeExt(c.Reshape3D(lin("attn_q"), hd, nh, n), b.inPos, nil, &m.rope)
	k := c.RopeExt(c.Reshape3D(lin("attn_k"), hd, nkv, n), b.inPos, nil, &m.rope)
	v := c.Reshape3D(lin("attn_v"), hd, nkv, n)
	o := b.attendSinks(il, q, k, v, hd, nkv, float32(1/math.Sqrt(float64(hd))), b.wt(il, "attn_sinks.weight"))
	o = c.Reshape2D(o, hd*nh, o.Ne[2])
	return c.Add(c.MulMat(b.wt(il, "attn_output.weight"), o), b.wt(il, "attn_output.bias"))
}

// experts is a layer's mixture of experts (llama.cpp's build_moe_ffn of gpt-oss): the router's
// top experts weighted by the softmax of their logits, each expert's up and gate with their
// biases, the clamped SwiGLU, down with its bias, the weighted sum.
func (m *GptOss) experts(b *dBuilder, il int, x ggml.Tensor) ggml.Tensor {
	c, cfg := b.c, &m.Cfg
	n, d, k := x.Ne[1], x.Ne[0], int64(cfg.ExpertsUsed)
	logits := c.Add(c.MulMat(b.wt(il, "ffn_gate_inp.weight"), x), b.wt(il, "ffn_gate_inp.bias")) // experts, n
	sel := c.ArgsortTopK(logits, cfg.ExpertsUsed)                                                // k, n
	w := c.GetRows(c.Reshape3D(logits, 1, int64(cfg.Experts), n), sel)                           // 1, k, n
	w = c.Reshape3D(c.SoftMax(c.Reshape2D(w, k, n)), 1, k, n)
	in := c.Reshape3D(x, d, 1, n)
	// a k-quant's rows padded to 256s (WriteGptOssSmall): the rows they multiply padded with zeros
	widen := func(a, w ggml.Tensor) ggml.Tensor {
		if p := w.Ne[0] - a.Ne[0]; p > 0 {
			return c.Pad(a, int(p), 0, 0, 0)
		}
		return a
	}
	upW, gateW, downW := b.wt(il, "ffn_up_exps.weight"), b.wt(il, "ffn_gate_exps.weight"), b.wt(il, "ffn_down_exps.weight")
	up := c.AddID(c.MulMatID(upW, widen(in, upW), sel), b.wt(il, "ffn_up_exps.bias"), sel)
	gate := c.AddID(c.MulMatID(gateW, widen(in, gateW), sel), b.wt(il, "ffn_gate_exps.bias"), sel)
	act := c.SwiGLUOAI(gate, up, gptOssAlpha, gptOssLimit)
	out := c.AddID(c.MulMatID(downW, widen(act, downW), sel), b.wt(il, "ffn_down_exps.bias"), sel) // d, k, n
	if m.capture {
		for _, t := range []ggml.Tensor{x, act, logits} {
			c.Expand(b.g, c.Output(t))
		}
		m.caps = append(m.caps, gptOssCap{il, x, act, logits})
	}
	out = c.Mul(out, w)
	sum := c.View2D(out, d, n, out.Nb[2], 0)
	for i := int64(1); i < k; i++ {
		sum = c.Add(sum, c.View2D(out, d, n, out.Nb[2], uintptr(i)*out.Nb[1]))
	}
	return sum
}
