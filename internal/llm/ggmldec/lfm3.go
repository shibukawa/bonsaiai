package ggmldec

import (
	"context"
	"fmt"
	"math"
	"slices"
	"time"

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

// LFM3 is LFM3's trunk on one backend: weights, the attention layers' f16 KV cache (every
// position, the sliding window layers' too, reading only their window), the short convolution
// layers' windows.
type LFM3 struct {
	Cfg LFM3Config
	l   *ggml.Lib
	be  ggml.Backend
	ctx int // positions the cache holds
	pos int

	file *gguf.File
	wctx *ggml.Ctx
	wbuf ggml.Buffer
	w    map[string]ggml.Tensor
	sctx *ggml.Ctx
	sbuf ggml.Buffer
	kc   map[int]ggml.Tensor // [HeadDim*KVHeads, ctx] f16
	vc   map[int]ggml.Tensor
	conv map[int]ggml.Tensor // [(ConvL-1)*Hidden] f32: (ConvL-1, Hidden), the rows before
	// a check's convolution inputs, the window before its rows and its rows (ConvL-1+rows,
	// Hidden), for Commit to keep a prefix
	pend  map[int]ggml.Tensor
	check checked
	// keepLast is the graph that sets the windows after a check's first rows (Commit)
	keepLast *lfm3Keep

	cpu   ggml.Backend // the scheduler's last backend
	sched *ggml.Scheduler
	ksch  *ggml.Scheduler
	last  *lfm3Graph
	rope  ggml.Rope
	ropeS ggml.Rope

	// Stats sums the host's phases of every call (for finding where time goes).
	Stats Stats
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
	m := &LFM3{Cfg: cfg, l: l, be: be, ctx: ctx, file: f,
		kc: map[int]ggml.Tensor{}, vc: map[int]ggml.Tensor{}, conv: map[int]ggml.Tensor{}, pend: map[int]ggml.Tensor{}}
	// llama.cpp's for lfm3: NeoX, yarn off (ext_factor 0), the full attention layers' partial
	// rotation as frequency factors (rope_freqs: 1e30 past the rotated pairs)
	m.rope = ggml.Rope{Dims: cfg.RopeDims, Mode: ggml.RopeNeoX, CtxOrig: cfg.CtxTrain,
		FreqBase: cfg.FreqBase, FreqScale: 1, ExtFactor: 0, AttnFactor: 1, BetaFast: 32, BetaSlow: 1}
	m.ropeS = m.rope
	m.ropeS.FreqBase = cfg.FreqBaseSWA
	if m.wctx, m.wbuf, m.w, err = loadTensors(l, be, f, f.Names()); err != nil {
		m.Close()
		return nil, err
	}
	if err := m.makeState(); err != nil {
		m.Close()
		return nil, err
	}
	cd, err := l.DeviceByName("CPU")
	if err != nil {
		m.Close()
		return nil, err
	}
	if m.cpu, err = l.Open(cd); err != nil {
		m.Close()
		return nil, err
	}
	if m.sched, err = l.NewScheduler([]ggml.Backend{be, m.cpu}, graphNodes); err != nil {
		m.Close()
		return nil, err
	}
	if m.ksch, err = l.NewScheduler([]ggml.Backend{be, m.cpu}, 256); err != nil {
		m.Close()
		return nil, err
	}
	if err := m.warmUp(); err != nil {
		m.Close()
		return nil, err
	}
	return m, nil
}

// warmUp reads one micro-batch and one token and forgets them (Q35.warmUp).
func (m *LFM3) warmUp() error {
	n := min(UBatch, m.ctx-1)
	if _, err := m.Forward(make([]int32, n), false); err != nil {
		return err
	}
	if _, err := m.Forward([]int32{0}, false); err != nil {
		return err
	}
	m.Reset()
	return nil
}

func (m *LFM3) makeState() error {
	c, err := m.l.NewCtx(4*m.Cfg.Layers+2, 1)
	if err != nil {
		return err
	}
	m.sctx = c
	cfg := &m.Cfg
	for il := range cfg.Layers {
		if cfg.Conv(il) {
			w := int64(cfg.ConvL - 1)
			m.conv[il] = c.New1D(ggml.F32, w*int64(cfg.Hidden))
			m.pend[il] = c.New1D(ggml.F32, (w+CheckRowsN)*int64(cfg.Hidden))
		} else {
			kv := int64(cfg.HeadDim * cfg.KVHeads[il])
			m.kc[il] = c.New2D(ggml.F16, kv, int64(m.ctx))
			m.vc[il] = c.New2D(ggml.F16, kv, int64(m.ctx))
		}
	}
	if m.sbuf, err = c.Alloc(m.be); err != nil {
		return err
	}
	// zero, KV rows included: the attention reads rows never written, masked with -inf, and a
	// NaN there would still poison the sum
	m.l.ClearBuffer(m.sbuf, 0)
	m.Reset()
	return nil
}

// Reset empties the sequence: positions back to 0, the windows to zero.
func (m *LFM3) Reset() {
	m.pos = 0
	for _, t := range m.conv {
		ggml.Set(m.l, t, make([]float32, t.Ne[0]))
	}
}

// Pos is the tokens in the cache.
func (m *LFM3) Pos() int { return m.pos }

// Close frees everything.
func (m *LFM3) Close() {
	if m.last != nil {
		m.last.c.Free()
	}
	if m.keepLast != nil {
		m.keepLast.c.Free()
	}
	if m.sched != nil {
		m.sched.Free()
	}
	if m.ksch != nil {
		m.ksch.Free()
	}
	if m.cpu != 0 {
		m.l.Close(m.cpu)
	}
	if m.sbuf != 0 {
		m.l.FreeBuffer(m.sbuf)
	}
	if m.sctx != nil {
		m.sctx.Free()
	}
	if m.wbuf != 0 {
		m.l.FreeBuffer(m.wbuf)
	}
	if m.wctx != nil {
		m.wctx.Free()
	}
	m.file.Close()
}

// Forward reads toks after the cache's positions and returns the logits after the last token,
// or after every token when all is set (rows of Vocab). Longer inputs go in UBatch rows a graph.
func (m *LFM3) Forward(toks []int32, all bool) ([]float32, error) {
	var out []float32
	for len(toks) > 0 {
		k := min(len(toks), UBatch)
		last := k == len(toks)
		lg, err := m.forward(toks[:k], all)
		if err != nil {
			return nil, err
		}
		if all || last {
			out = append(out, lg...)
		}
		toks = toks[k:]
	}
	return out, nil
}

func (m *LFM3) forward(toks []int32, all bool) ([]float32, error) {
	n := len(toks)
	if n == 0 {
		return nil, fmt.Errorf("ggmldec: no tokens")
	}
	if m.pos+n > m.ctx {
		return nil, fmt.Errorf("ggmldec: %d tokens past the cache's %d positions", m.pos+n, m.ctx)
	}
	st := &m.Stats
	st.Calls++
	t0 := time.Now()
	emb, err := embedRows(m.file, m.Cfg.Hidden, m.Cfg.Vocab, toks)
	if err != nil {
		return nil, err
	}
	t1 := time.Now()
	gr, fresh, err := m.graph(n, all)
	if err != nil {
		return nil, err
	}
	b := gr.b
	t2 := time.Now()
	if fresh {
		if err := m.sched.Alloc(gr.g); err != nil {
			return nil, err
		}
	}
	t3 := time.Now()
	b.start = m.pos
	ggml.Set(m.l, b.inEmb, emb)
	ggml.Set(m.l, b.inPos, b.positions())
	ggml.Set(m.l, b.inMask, causalMask(n, b.kv, 0, b.start, 0, 0))
	if b.inMaskS != nil {
		ggml.Set(m.l, b.inMaskS, causalMask(n, b.swaLen, b.kv-b.swaLen, b.start, 0, m.Cfg.Window))
	}
	ggml.Set(m.l, b.inIdx, b.indices())
	t4 := time.Now()
	if err := m.sched.Compute(gr.g); err != nil {
		return nil, err
	}
	st.Splits = m.sched.Splits()
	st.Nodes = m.l.Nodes(gr.g)
	t5 := time.Now()
	rows := 1
	if all {
		rows = n
	}
	out := make([]float32, rows*m.Cfg.Vocab)
	ggml.Get(m.l, gr.logits, out)
	t6 := time.Now()
	st.Embed += t1.Sub(t0)
	st.Build += t2.Sub(t1)
	st.Alloc += t3.Sub(t2)
	st.Set += t4.Sub(t3)
	st.Compute += t5.Sub(t4)
	st.Fetch += t6.Sub(t5)
	m.pos += n
	return out, nil
}

// inScale multiplies the inputs of the projections whose outputs the sandwich norms read
// (out_proj, attn_output, ffn_down); the norm's epsilon by its square, which leaves the model
// unchanged. Those inputs are small in LFM3 (RMS 0.001-0.01 for out_proj's), and ggml-hexagon's
// matrix products of up to 4 rows (HVX, every decode step) quantize the activations to Q8_0
// with an fp16 scale that is flushed to zero below fp16's normal range: blocks of activations
// under about 8e-3 became zeros, and stepping read a text at a mean KL of 0.61 against the BF16
// model where reading it whole read it at 0.24 (Q4_0). A power of two, so exact.
const inScale = 64

// swaViews: the sliding window layers read the last rows of the cache their windows need (off:
// the whole cache, for tests)
var swaViews = true

type lfm3Graph struct {
	key    graphKey
	c      *ggml.Ctx
	g      ggml.Graph
	b      *lfm3Builder
	logits ggml.Tensor
}

// swaRows is the cache rows the sliding window layers read for n rows whose attention reads kv:
// the last of them, enough for the first row's window (kv is at most kvPad-1 past the rows),
// fixed for a graph's key.
func (m *LFM3) swaRows(n, kv int) int {
	if !swaViews {
		return kv
	}
	w := (n+m.Cfg.Window-1+kvPad-1)/kvPad*kvPad + kvPad
	return min(w, kv)
}

// graph returns the graph for n rows at the cache's position: the last one again when its
// shape is the same, else a new one (allocated before use).
func (m *LFM3) graph(n int, all bool) (*lfm3Graph, bool, error) {
	kv := min(m.ctx, (m.pos+n+kvPad-1)/kvPad*kvPad)
	key := graphKey{n, kv, all}
	if m.last != nil && m.last.key == key {
		return m.last, false, nil
	}
	c, err := m.l.NewCtx(16384, graphNodes)
	if err != nil {
		return nil, false, err
	}
	g := c.Graph(graphNodes)
	b := &lfm3Builder{m: m, c: c, g: g, n: n, kv: kv, swaLen: m.swaRows(n, kv), saveRows: all && n <= CheckRowsN}
	logits := b.build(all)
	c.Expand(g, c.Output(logits))
	if m.last != nil {
		m.last.c.Free()
	}
	m.last = &lfm3Graph{key: key, c: c, g: g, b: b, logits: logits}
	return m.last, true, nil
}

// lfm3Builder is one call's graph (llama.cpp's llama_model_lfm3::graph, with a memory).
type lfm3Builder struct {
	m      *LFM3
	c      *ggml.Ctx
	g      ggml.Graph
	n, kv  int
	swaLen int // the rows the sliding window layers read, the cache's [kv-swaLen, kv)
	// start is the position of the first row, set before each call of a reused graph
	start int
	// saveRows: a check's graph, the convolutions' inputs kept (LFM3.pend)
	saveRows bool

	inEmb, inPos, inMask, inMaskS, inIdx ggml.Tensor
}

func (b *lfm3Builder) wt(il int, name string) ggml.Tensor {
	t, ok := b.m.w[fmt.Sprintf("blk.%d.%s", il, name)]
	if !ok {
		panic(fmt.Sprintf("ggmldec: no weight blk.%d.%s", il, name))
	}
	return t
}

// opt is layer il's weight name, nil when the file has none.
func (b *lfm3Builder) opt(il int, name string) ggml.Tensor {
	return b.m.w[fmt.Sprintf("blk.%d.%s", il, name)]
}

func (b *lfm3Builder) side(t ggml.Tensor) { b.c.Expand(b.g, t) }

func (b *lfm3Builder) norm(x, w ggml.Tensor) ggml.Tensor {
	return b.c.Mul(b.c.RMSNorm(x, b.m.Cfg.Eps), w)
}

// post is the sandwich norm w after a projection of inputs multiplied by inScale (its epsilon
// by inScale's square), or without one the scale taken back.
func (b *lfm3Builder) post(x, w ggml.Tensor) ggml.Tensor {
	if w == nil {
		return b.c.Scale(x, 1.0/inScale)
	}
	return b.c.Mul(b.c.RMSNorm(x, b.m.Cfg.Eps*inScale*inScale), w)
}

// lastRows is a view of t's last k rows.
func (b *lfm3Builder) lastRows(t ggml.Tensor, k int64) ggml.Tensor {
	return b.c.View2D(t, t.Ne[0], k, t.Nb[1], uintptr(t.Ne[1]-k)*t.Nb[1])
}

// build is the trunk: the logits of the last row (every row with all).
func (b *lfm3Builder) build(all bool) ggml.Tensor {
	c, cfg, n := b.c, &b.m.Cfg, int64(b.n)
	b.inEmb = c.Input(c.New2D(ggml.F32, int64(cfg.Hidden), n))
	b.inPos = c.Input(c.New1D(ggml.I32, n))
	b.inMask = c.Input(c.New2D(ggml.F16, int64(b.kv), n))
	if slices.Contains(cfg.SWA, true) {
		b.inMaskS = c.Input(c.New2D(ggml.F16, int64(b.swaLen), n))
	}
	b.inIdx = c.Input(c.New1D(ggml.I64, n))
	keep := n // rows past the last layer's mixer
	if !all {
		keep = 1
	}
	x := b.inEmb
	for il := range cfg.Layers {
		res := x
		cur := b.norm(x, b.wt(il, "attn_norm.weight"))
		if cfg.Conv(il) {
			cur = b.shortConv(il, cur)
		} else {
			cur = b.attention(il, cur)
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
	return c.MulMat(b.head(), x)
}

// head is the output layer (the embedding's when tied).
func (b *lfm3Builder) head() ggml.Tensor {
	if t, ok := b.m.w["output.weight"]; ok {
		return t
	}
	return b.m.w["token_embd.weight"]
}

// attention is an attention layer (build_attn_block): q and k normed by head and rotated, the
// cache written at the new positions and read up to them (a sliding window layer its window),
// each head's output gated by a sigmoid of the layer's input.
func (b *lfm3Builder) attention(il int, x ggml.Tensor) ggml.Tensor {
	c, cfg, n, l := b.c, &b.m.Cfg, int64(b.n), b.m.l
	hd, nh, nkv := int64(cfg.HeadDim), int64(cfg.Heads), int64(cfg.KVHeads[il])
	var q, k, v ggml.Tensor
	if w, ok := b.m.w[fmt.Sprintf("blk.%d.attn_qkv.weight", il)]; ok {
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
	swa := cfg.SWA[il]
	if swa {
		q = c.RopeExt(q, b.inPos, nil, &b.m.ropeS)
		k = c.RopeExt(k, b.inPos, nil, &b.m.ropeS)
	} else {
		ff := b.m.w["rope_freqs.weight"]
		q = c.RopeExt(q, b.inPos, ff, &b.m.rope)
		k = c.RopeExt(k, b.inPos, ff, &b.m.rope)
	}

	kc := c.SetRows(b.m.kc[il], c.Reshape2D(k, hd*nkv, n), b.inIdx)
	vc := c.SetRows(b.m.vc[il], c.Reshape2D(v, hd*nkv, n), b.inIdx)
	b.side(kc)
	b.side(vc)
	f16 := l.RowSize(ggml.F16, hd)
	from, rows, mask := int64(0), int64(b.kv), b.inMask
	if swa {
		from, rows, mask = int64(b.kv-b.swaLen), int64(b.swaLen), b.inMaskS
	}
	off := uintptr(from) * f16 * uintptr(nkv)
	kview := c.View3D(kc, hd, nkv, rows, f16, f16*uintptr(nkv), off)
	vview := c.View3D(vc, hd, nkv, rows, f16, f16*uintptr(nkv), off)

	o := c.FlashAttn(c.Permute(q, 0, 2, 1, 3), c.Permute(kview, 0, 2, 1, 3), c.Permute(vview, 0, 2, 1, 3),
		mask, float32(1/math.Sqrt(float64(hd))))
	// o: [hd, nh, n]; the gate a head
	gate := c.Sigmoid(c.MulMat(b.wt(il, "attn_gate.weight"), x)) // [nh, n]
	o = c.Mul(c.Reshape3D(o, hd, nh, n), c.Reshape3D(gate, 1, nh, n))
	return c.MulMat(b.wt(il, "attn_output.weight"), c.Scale(c.Reshape2D(o, hd*nh, n), inScale))
}

// shortConv is a short convolution layer (build_lfm_shortconv): in_proj to b, c and x, the
// window of b*x convolved by channel, times c, out_proj.
func (b *lfm3Builder) shortConv(il int, x ggml.Tensor) ggml.Tensor {
	c, cfg, n := b.c, &b.m.Cfg, int64(b.n)
	h, w := int64(cfg.Hidden), int64(cfg.ConvL-1)
	bcx := c.MulMat(b.wt(il, "shortconv.in_proj.weight"), x) // [3h, n]
	es := b.m.l.RowSize(bcx.Type, 1)
	bg := c.View2D(bcx, h, n, bcx.Nb[1], 0)
	cg := c.View2D(bcx, h, n, bcx.Nb[1], es*uintptr(h))
	xv := c.View2D(bcx, h, n, bcx.Nb[1], es*uintptr(2*h))
	bx := c.Transpose(c.Reshape3D(c.Cont(c.Mul(bg, xv)), h, n, 1)) // [n, h, 1]

	states := c.Reshape3D(b.m.conv[il], w, h, 1)
	convIn := c.Concat(states, bx, 0) // [w+n, h, 1]
	tail := c.View3D(convIn, w, h, 1, convIn.Nb[1], convIn.Nb[2], uintptr(n)*convIn.Nb[0])
	b.side(c.Cpy(tail, states))
	if b.saveRows {
		b.side(c.Cpy(convIn, c.View1D(b.m.pend[il], (w+n)*h, 0)))
	}
	conv := c.SSMConv(convIn, b.wt(il, "shortconv.conv.weight")) // [h, n, 1]
	y := c.Mul(cg, c.Reshape2D(conv, h, n))
	return c.MulMat(b.wt(il, "shortconv.out_proj.weight"), c.Scale(y, inScale))
}

// positions are rope's: one a token.
func (b *lfm3Builder) positions() []int32 {
	p := make([]int32, b.n)
	for i := range p {
		p[i] = int32(b.start + i)
	}
	return p
}

func (b *lfm3Builder) indices() []int64 {
	x := make([]int64, b.n)
	for i := range x {
		x[i] = int64(b.start + i)
	}
	return x
}

// The sequence's state for the chat engine (chat's flmLM): the attention layers' keys and values
// by position (rows), the short convolution layers' windows after the positions run (state).

// Step reads one token after the sequence and returns the logits after it.
func (m *LFM3) Step(_ context.Context, tok int32) ([]float32, error) {
	return m.Forward([]int32{tok}, false)
}

// Prompt reads tokens after the sequence (in micro-batches) and returns the logits after the last.
func (m *LFM3) Prompt(_ context.Context, toks []int32) ([]float32, error) {
	return m.Forward(toks, false)
}

// PromptRows is the most tokens a call takes (Forward splits them in micro-batches itself).
func (m *LFM3) PromptRows() int { return 4 * UBatch }

// VocabSize is the logits' length.
func (m *LFM3) VocabSize() int { return m.Cfg.Vocab }

// Context is the positions the cache holds.
func (m *LFM3) Context() int { return m.ctx }

// HasMTP: LFM3 has no multi-token prediction layer.
func (m *LFM3) HasMTP() bool { return false }

// CanDraft: no drafter of its own (the chat's drafts are the prompt's).
func (m *LFM3) CanDraft() bool { return false }

// Draft guesses no drafts.
func (m *LFM3) Draft(context.Context, int32) ([]int32, error) { return nil, nil }

func (m *LFM3) attnLayers() []int { return sortedKeys(m.kc) }
func (m *LFM3) convLayers() []int { return sortedKeys(m.conv) }

func sortedKeys(t map[int]ggml.Tensor) []int {
	ls := make([]int, 0, len(t))
	for il := range t {
		ls = append(ls, il)
	}
	slices.Sort(ls)
	return ls
}

// kvRow is one layer's keys (or values) of a position.
func (m *LFM3) kvRow(il int) int {
	return int(m.l.RowSize(ggml.F16, int64(m.Cfg.HeadDim*m.Cfg.KVHeads[il])))
}

// RowBytes is a position's keys and values: each attention layer's K then V, in f16.
func (m *LFM3) RowBytes() int {
	n := 0
	for _, il := range m.attnLayers() {
		n += 2 * m.kvRow(il)
	}
	return n
}

// ExportRows copies positions [from, to) of the caches.
func (m *LFM3) ExportRows(from, to int) ([]byte, error) {
	if from < 0 || to > m.pos || from > to {
		return nil, fmt.Errorf("ggmldec: rows %d to %d of %d", from, to, m.pos)
	}
	n, rb := to-from, m.RowBytes()
	out := make([]byte, n*rb)
	off := 0
	for _, il := range m.attnLayers() {
		kr := m.kvRow(il)
		buf := make([]byte, n*kr)
		for _, t := range []ggml.Tensor{m.kc[il], m.vc[il]} {
			ggml.GetAt(m.l, t, uintptr(from*kr), buf)
			for p := range n {
				copy(out[p*rb+off:], buf[p*kr:(p+1)*kr])
			}
			off += kr
		}
	}
	return out, nil
}

// ImportRows writes rows (ExportRows's) at positions from on.
func (m *LFM3) ImportRows(from int, rows []byte) error {
	rb := m.RowBytes()
	if len(rows)%rb != 0 || from < 0 || from+len(rows)/rb > m.ctx {
		return fmt.Errorf("ggmldec: %d bytes of rows at %d", len(rows), from)
	}
	n, off := len(rows)/rb, 0
	for _, il := range m.attnLayers() {
		kr := m.kvRow(il)
		buf := make([]byte, n*kr)
		for _, t := range []ggml.Tensor{m.kc[il], m.vc[il]} {
			for p := range n {
				copy(buf[p*kr:(p+1)*kr], rows[p*rb+off:])
			}
			ggml.SetAt(m.l, t, uintptr(from*kr), buf)
			off += kr
		}
	}
	return nil
}

func (m *LFM3) stateBytes() int {
	n := 0
	for _, il := range m.convLayers() {
		n += int(m.conv[il].Ne[0]) * 4
	}
	return n
}

// State copies the windows (about 0.6 MB for LFM3-1.7B).
func (m *LFM3) State() ([]byte, error) {
	out := make([]byte, 0, m.stateBytes())
	for _, il := range m.convLayers() {
		t := m.conv[il]
		b := make([]byte, t.Ne[0]*4)
		ggml.Get(m.l, t, b)
		out = append(out, b...)
	}
	return out, nil
}

// SetState puts back State's bytes as the state after pos positions.
func (m *LFM3) SetState(pos int, st []byte) error {
	if len(st) != m.stateBytes() || pos < 0 || pos > m.ctx {
		return fmt.Errorf("ggmldec: %d bytes of state for position %d", len(st), pos)
	}
	off := 0
	for _, il := range m.convLayers() {
		t := m.conv[il]
		n := int(t.Ne[0]) * 4
		ggml.Set(m.l, t, st[off:off+n])
		off += n
	}
	m.pos = pos
	return nil
}

// CanCheck: drafts are checked in one call of up to CheckRowsN rows.
func (m *LFM3) CanCheck() bool { return true }

// CheckRows is the most tokens a check reads.
func (m *LFM3) CheckRows() int { return CheckRowsN }

// Check reads toks (the next token, then drafts) in one call and keeps every row's logits and
// the convolutions' inputs (LFM3.pend) for Commit.
func (m *LFM3) Check(_ context.Context, toks []int32) error {
	if len(toks) > CheckRowsN {
		return fmt.Errorf("ggmldec: a check of %d rows (%d at most)", len(toks), CheckRowsN)
	}
	pos := m.pos
	lg, err := m.Forward(toks, true)
	if err != nil {
		return err
	}
	m.check = checked{pos: pos, toks: append([]int32(nil), toks...), logits: lg}
	return nil
}

// CheckRow is the logits after the check's token i.
func (m *LFM3) CheckRow(i int) []float32 {
	v := m.Cfg.Vocab
	return m.check.logits[i*v : (i+1)*v]
}

// Commit keeps the check's first n tokens: all, as they are; fewer, each window set to the
// ConvL-1 inputs before the n-th row (from the check's saved inputs). The keys and values past
// them are never read: masked, then overwritten.
func (m *LFM3) Commit(n int) error {
	c := m.check
	m.check = checked{}
	if n < 1 || n > len(c.toks) {
		return fmt.Errorf("ggmldec: %d of %d checked rows kept", n, len(c.toks))
	}
	if n == len(c.toks) {
		return nil
	}
	if err := m.keep(len(c.toks), n); err != nil {
		return err
	}
	m.pos = c.pos + n
	return nil
}

type lfm3Keep struct {
	rows, n int
	c       *ggml.Ctx
	g       ggml.Graph
}

// keep sets each window from a check of rows rows to the inputs before its row n.
func (m *LFM3) keep(rows, n int) error {
	if m.keepLast == nil || m.keepLast.rows != rows || m.keepLast.n != n {
		if m.keepLast != nil {
			m.keepLast.c.Free()
			m.keepLast = nil
		}
		ls := m.convLayers()
		c, err := m.l.NewCtx(8*len(ls)+8, 8*len(ls)+8)
		if err != nil {
			return err
		}
		g := c.Graph(8*len(ls) + 8)
		h, w := int64(m.Cfg.Hidden), int64(m.Cfg.ConvL-1)
		for _, il := range ls {
			in := c.Reshape3D(c.View1D(m.pend[il], (w+int64(rows))*h, 0), w+int64(rows), h, 1)
			tail := c.View3D(in, w, h, 1, in.Nb[1], in.Nb[2], uintptr(n)*in.Nb[0])
			c.Expand(g, c.Cpy(tail, c.Reshape3D(m.conv[il], w, h, 1)))
		}
		m.keepLast = &lfm3Keep{rows: rows, n: n, c: c, g: g}
		if err := m.ksch.Alloc(g); err != nil {
			m.keepLast.c.Free()
			m.keepLast = nil
			return err
		}
	}
	return m.ksch.Compute(m.keepLast.g)
}
