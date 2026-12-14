package ggmldec

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
)

// LFM3Config is LFM3's hyperparameters as the GGUF has them (llama.cpp's lfm3).
type LFM3Config struct {
	Hidden, Layers, FF int
	Heads, HeadDim     int
	// KVHeads is each layer's key and value heads: 0 for a short convolution layer
	KVHeads []int
	// SWA marks the sliding window attention layers, of Window positions
	SWA    []bool
	Window int
	// ConvL is the short convolution's taps (its window ConvL-1 rows before)
	ConvL                 int
	Eps                   float32
	RopeDims              int
	FreqBase, FreqBaseSWA float32
	CtxTrain              int
	Vocab                 int
}

// Conv reports whether layer i is a short convolution layer (else attention).
func (c *LFM3Config) Conv(i int) bool { return c.KVHeads[i] == 0 }

func readLFM3Config(f *gguf.File) (LFM3Config, error) {
	num := func(k string) int {
		v, _ := f.Number("lfm3." + k)
		return int(v)
	}
	c := LFM3Config{
		Hidden: num("embedding_length"), Layers: num("block_count"), FF: num("feed_forward_length"),
		Heads: num("attention.head_count"), HeadDim: num("attention.key_length"),
		Window: num("attention.sliding_window"), ConvL: num("shortconv.l_cache"),
		RopeDims: num("rope.dimension_count"), CtxTrain: num("context_length"),
	}
	if f.String("general.architecture") != "lfm3" {
		return c, fmt.Errorf("ggmldec: not an lfm3 GGUF (%s)", f.String("general.architecture"))
	}
	// per layer: an array, or one number for every layer
	perLayer := func(k string) []float64 {
		switch v := f.KV["lfm3."+k].(type) {
		case []float64:
			return v
		case float64:
			out := make([]float64, c.Layers)
			for i := range out {
				out[i] = v
			}
			return out
		}
		return nil
	}
	kv, swa := perLayer("attention.head_count_kv"), perLayer("attention.sliding_window_pattern")
	if len(kv) != c.Layers || len(swa) != c.Layers {
		return c, fmt.Errorf("ggmldec: lfm3: %d layers, %d kv heads and %d sliding window marks", c.Layers, len(kv), len(swa))
	}
	for i := range c.Layers {
		c.KVHeads = append(c.KVHeads, int(kv[i]))
		c.SWA = append(c.SWA, swa[i] != 0 && kv[i] != 0)
	}
	eps, _ := f.Number("lfm3.attention.layer_norm_rms_epsilon")
	c.Eps = float32(eps)
	fb, _ := f.Number("lfm3.rope.freq_base")
	c.FreqBase = float32(fb)
	fs, _ := f.Number("lfm3.rope.freq_base_swa")
	c.FreqBaseSWA = float32(fs)
	if c.HeadDim == 0 && c.Heads > 0 {
		c.HeadDim = c.Hidden / c.Heads
	}
	if c.RopeDims == 0 {
		c.RopeDims = c.HeadDim
	}
	emb, ok := f.Lookup("token_embd.weight")
	if !ok {
		return c, fmt.Errorf("ggmldec: no token_embd.weight")
	}
	c.Vocab = emb.Shape[0]
	if c.Hidden == 0 || c.Layers <= 0 || c.HeadDim == 0 || c.ConvL < 2 {
		return c, fmt.Errorf("ggmldec: lfm3: hidden %d, %d layers, head %d, conv %d", c.Hidden, c.Layers, c.HeadDim, c.ConvL)
	}
	return c, nil
}

// LFM3 is LFM3's trunk on one backend (a decoder): the attention layers' f16 KV cache, the short
// convolution layers' windows.
type LFM3 struct {
	*decoder
	Cfg   LFM3Config
	rope  ggml.Rope
	ropeS ggml.Rope
}

// OpenLFM3 loads an lfm3 GGUF onto a backend, with a cache of ctx positions.
func OpenLFM3(l *ggml.Lib, be ggml.Backend, path string, ctx int) (*LFM3, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	cfg, err := readLFM3Config(f)
	if err != nil {
		f.Close()
		return nil, err
	}
	sh := shape{Hidden: cfg.Hidden, Layers: cfg.Layers, Vocab: cfg.Vocab, Eps: cfg.Eps, SWA: cfg.SWA, Window: cfg.Window, ConvW: cfg.ConvL - 1}
	for il := range cfg.Layers {
		sh.KVDim = append(sh.KVDim, cfg.HeadDim*cfg.KVHeads[il])
		sh.Conv = append(sh.Conv, cfg.Conv(il))
	}
	d, err := openDecoder(l, be, f, ctx, sh, nil)
	if err != nil {
		return nil, err
	}
	m := &LFM3{decoder: d, Cfg: cfg}
	// llama.cpp's for lfm3: NeoX, yarn off (ext_factor 0), the full attention layers' partial
	// rotation as frequency factors (rope_freqs: 1e30 past the rotated pairs)
	m.rope = ggml.Rope{Dims: cfg.RopeDims, Mode: ggml.RopeNeoX, CtxOrig: cfg.CtxTrain,
		FreqBase: cfg.FreqBase, FreqScale: 1, ExtFactor: 0, AttnFactor: 1, BetaFast: 32, BetaSlow: 1}
	m.ropeS = m.rope
	m.ropeS.FreqBase = cfg.FreqBaseSWA
	if err := d.start(m); err != nil {
		return nil, err
	}
	return m, nil
}

// build is the trunk: the logits of the last row (every row with all).
func (m *LFM3) build(b *dBuilder, all bool) ggml.Tensor {
	c, cfg, n := b.c, &m.Cfg, int64(b.n)
	b.inputs()
	keep := n // rows past the last layer's mixer
	if !all {
		keep = 1
	}
	x := b.inEmb
	for il := range cfg.Layers {
		res := x
		cur := b.norm(x, b.wt(il, "attn_norm.weight"))
		if cfg.Conv(il) {
			cur = m.shortConv(b, il, cur)
		} else {
			cur = m.attention(b, il, cur)
		}
		cur = b.post(cur, b.opt(il, "post_attention_norm.weight"))
		if il == cfg.Layers-1 && keep < n {
			cur = b.lastRows(cur, keep)
			res = b.lastRows(res, keep)
		}
		cur = c.Add(cur, res)
		h := b.norm(cur, b.wt(il, "ffn_norm.weight"))
		sw := c.SwiGLU(c.MulMat(b.wt(il, "ffn_gate.weight"), h), c.MulMat(b.wt(il, "ffn_up.weight"), h))
		h = c.MulMat(b.wt(il, "ffn_down.weight"), c.Scale(sw, inScale))
		h = b.post(h, b.opt(il, "post_ffw_norm.weight"))
		x = c.Add(h, cur)
	}
	x = b.norm(x, b.m.w["output_norm.weight"])
	if b.dec || b.hid {
		return x // a decision model's final hidden state (Decide), or StepRows's
	}
	return c.MulMat(b.head(), x)
}

// attention is an attention layer (build_attn_block): q and k normed by head and rotated, the
// cache written at the new positions and read up to them (a sliding window layer its window),
// each head's output gated by a sigmoid of the layer's input.
func (m *LFM3) attention(b *dBuilder, il int, x ggml.Tensor) ggml.Tensor {
	c, cfg, n, l := b.c, &m.Cfg, int64(b.n), m.l
	hd, nh, nkv := int64(cfg.HeadDim), int64(cfg.Heads), int64(cfg.KVHeads[il])
	var q, k, v ggml.Tensor
	if w, ok := m.w[fmt.Sprintf("blk.%d.attn_qkv.weight", il)]; ok {
		qkv := c.MulMat(w, x)
		es := l.RowSize(qkv.Type, 1)
		q = c.View3D(qkv, hd, nh, n, es*uintptr(hd), qkv.Nb[1], 0)
		k = c.View3D(qkv, hd, nkv, n, es*uintptr(hd), qkv.Nb[1], es*uintptr(hd*nh))
		v = c.Cont(c.View3D(qkv, hd, nkv, n, es*uintptr(hd), qkv.Nb[1], es*uintptr(hd*(nh+nkv))))
	} else {
		q = c.Reshape3D(c.MulMat(b.wt(il, "attn_q.weight"), x), hd, nh, n)
		k = c.Reshape3D(c.MulMat(b.wt(il, "attn_k.weight"), x), hd, nkv, n)
		v = c.Reshape3D(c.MulMat(b.wt(il, "attn_v.weight"), x), hd, nkv, n)
	}
	q = b.norm(q, b.wt(il, "attn_q_norm.weight"))
	k = b.norm(k, b.wt(il, "attn_k_norm.weight"))
	if cfg.SWA[il] {
		q = c.RopeExt(q, b.inPos, nil, &m.ropeS)
		k = c.RopeExt(k, b.inPos, nil, &m.ropeS)
	} else {
		ff := m.w["rope_freqs.weight"]
		q = c.RopeExt(q, b.inPos, ff, &m.rope)
		k = c.RopeExt(k, b.inPos, ff, &m.rope)
	}

	o := b.attend(il, q, k, v, hd, nkv)
	// o: [hd, nh, n]; the gate a head
	gate := c.Sigmoid(c.MulMat(b.wt(il, "attn_gate.weight"), x)) // [nh, n]
	o = c.Mul(o, c.Reshape3D(gate, 1, nh, n))
	return c.MulMat(b.wt(il, "attn_output.weight"), c.Scale(c.Reshape2D(o, hd*nh, n), inScale))
}

// shortConv is a short convolution layer (build_lfm_shortconv): in_proj to b, c and x, the
// window of b*x convolved by channel, times c, out_proj.
func (m *LFM3) shortConv(b *dBuilder, il int, x ggml.Tensor) ggml.Tensor {
	c, cfg, n := b.c, &m.Cfg, int64(b.n)
	h, w := int64(cfg.Hidden), int64(cfg.ConvL-1)
	bcx := c.MulMat(b.wt(il, "shortconv.in_proj.weight"), x) // [3h, n]
	es := m.l.RowSize(bcx.Type, 1)
	bg := c.View2D(bcx, h, n, bcx.Nb[1], 0)
	cg := c.View2D(bcx, h, n, bcx.Nb[1], es*uintptr(h))
	xv := c.View2D(bcx, h, n, bcx.Nb[1], es*uintptr(2*h))
	bx := c.Transpose(c.Reshape3D(c.Cont(c.Mul(bg, xv)), h, n, 1)) // [n, h, 1]

	states := c.Reshape3D(m.conv[il], w, h, 1)
	convIn := c.Concat(states, bx, 0) // [w+n, h, 1]
	tail := c.View3D(convIn, w, h, 1, convIn.Nb[1], convIn.Nb[2], uintptr(n)*convIn.Nb[0])
	b.side(c.Cpy(tail, states))
	if b.saveRows {
		b.side(c.Cpy(convIn, c.View1D(m.pend[il], (w+n)*h, 0)))
	}
	conv := c.SSMConv(convIn, b.wt(il, "shortconv.conv.weight")) // [h, n, 1]
	y := c.Mul(cg, c.Reshape2D(conv, h, n))
	return c.MulMat(b.wt(il, "shortconv.out_proj.weight"), c.Scale(y, inScale))
}

// Decide reads the rows x (n of Hidden: the tokens' embeddings, an image's rows among them) from
// position 0 as a d1 decision model reads its prompt, its full attention layers both ways and
// the others causally, and returns the final hidden state (normed) of the last row: the host
// multiplies it by the output layer's rows of the answers' labels (internal/systemone). The
// prompt is one call, UBatch rows at most; the cache holds nothing after it.
func (m *LFM3) Decide(x []float32) ([]float32, error) {
	n := len(x) / m.Cfg.Hidden
	if n*m.Cfg.Hidden != len(x) || n == 0 || n > min(UBatch, m.ctx) {
		return nil, fmt.Errorf("ggmldec: a decision's prompt of %d rows (%d at most)", n, min(UBatch, m.ctx))
	}
	m.Reset()
	defer m.Reset()
	return m.run(x, nil, false, true)
}

// TokenRow is token t's row of the embedding table, HeadRow its row of the output layer (the
// embedding's when they are tied), read from the file.
func (m *LFM3) TokenRow(t int32) ([]float32, error) { return m.row("token_embd.weight", t) }

// HeadRow is token t's row of the output layer (TokenRow).
func (m *LFM3) HeadRow(t int32) ([]float32, error) {
	if _, ok := m.file.Lookup("output.weight"); ok {
		return m.row("output.weight", t)
	}
	return m.row("token_embd.weight", t)
}

func (m *LFM3) row(name string, t int32) ([]float32, error) {
	if t < 0 || int(t) >= m.Cfg.Vocab {
		return nil, fmt.Errorf("ggmldec: token %d out of the vocabulary", t)
	}
	h := m.Cfg.Hidden
	return m.file.Float32Range(name, int(t)*h, int(t+1)*h)
}
