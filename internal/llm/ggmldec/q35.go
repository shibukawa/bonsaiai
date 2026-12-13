// Package ggmldec runs language models as ggml graphs BonsaiAI builds itself (docs/design/
// qualcomm-hexagon.md, path ②): on Snapdragon's HTP through ggml's Hexagon backend, the weights
// a GGUF file's, the caches and recurrent states tensors of ours.
package ggmldec

import (
	"fmt"
	"math"
	"runtime"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
)

// Q35Config is Qwen3.5's hyperparameters as the GGUF has them (llama.cpp's qwen35).
type Q35Config struct {
	Hidden, Layers, FF      int
	Heads, KVHeads, HeadDim int
	KHeads, VHeads, State   int // the Gated DeltaNet's key heads, value heads, head size
	ConvK                   int
	FullInterval            int
	Eps                     float32
	RopeDims                int
	Sections                [4]int32
	FreqBase                float32
	CtxTrain                int
	Vocab                   int
}

// Recurrent reports whether layer i is a Gated DeltaNet layer (else full attention).
func (c *Q35Config) Recurrent(i int) bool { return (i+1)%c.FullInterval != 0 }

// ConvChannels is the channels of the short convolution: q, k and v.
func (c *Q35Config) ConvChannels() int { return 2*c.KHeads*c.State + c.VHeads*c.State }

func readQ35Config(f *gguf.File) (Q35Config, error) {
	num := func(k string) int {
		v, _ := f.Number("qwen35." + k)
		return int(v)
	}
	c := Q35Config{
		Hidden: num("embedding_length"), FF: num("feed_forward_length"),
		Heads: num("attention.head_count"), KVHeads: num("attention.head_count_kv"),
		HeadDim: num("attention.key_length"),
		KHeads:  num("ssm.group_count"), VHeads: num("ssm.time_step_rank"), State: num("ssm.state_size"),
		ConvK: num("ssm.conv_kernel"), FullInterval: num("full_attention_interval"),
		RopeDims: num("rope.dimension_count"), CtxTrain: num("context_length"),
	}
	c.Layers = num("block_count") - num("nextn_predict_layers")
	eps, _ := f.Number("qwen35.attention.layer_norm_rms_epsilon")
	c.Eps = float32(eps)
	fb, _ := f.Number("qwen35.rope.freq_base")
	c.FreqBase = float32(fb)
	if s, ok := f.KV["qwen35.rope.dimension_sections"].([]float64); ok {
		for i := 0; i < len(s) && i < 4; i++ {
			c.Sections[i] = int32(s[i])
		}
	}
	emb, ok := f.Lookup("token_embd.weight")
	if !ok {
		return c, fmt.Errorf("ggmldec: no token_embd.weight")
	}
	c.Vocab = emb.Shape[0]
	if c.FullInterval == 0 {
		c.FullInterval = 4
	}
	if c.Hidden == 0 || c.Layers <= 0 || c.HeadDim == 0 || c.State == 0 {
		return c, fmt.Errorf("ggmldec: not a qwen35 GGUF")
	}
	return c, nil
}

// Q35 is Qwen3.5's trunk on one backend: weights, the attention layers' f16 KV cache, the
// Gated DeltaNet layers' convolution windows and recurrent states.
type Q35 struct {
	Cfg Q35Config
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
	conv map[int]ggml.Tensor // [(ConvK-1)*ConvChannels] f32
	ssm  map[int]ggml.Tensor // [State*State*VHeads] f32
	// the windows and states before a check of drafts, to go back to (Check, Commit)
	bconv, bssm map[int]ggml.Tensor
	check       checked
	cpu         ggml.Backend // the scheduler's last backend
	sched       *ggml.Scheduler
	// last is the graph the scheduler allocated last, reused while the shape repeats (a graph
	// once allocated cannot be allocated again: its tensors keep their buffers)
	last *graph
	rope ggml.Rope

	// Stats sums the host's phases of every call (for finding where time goes).
	Stats Stats
}

// Stats are the summed phases of Forward's graphs.
type Stats struct {
	Calls                                    int
	Splits                                   int // the last graph's parts by backend
	Nodes                                    int // the last graph's nodes
	Embed, Build, Alloc, Set, Compute, Fetch time.Duration
}

// graphNodes is the most nodes a graph has (about 2100 for FrogNano).
const graphNodes = 8192

// OpenQ35 loads a qwen35 GGUF (converted with the merges off) onto a backend, with a cache of
// ctx positions.
func OpenQ35(l *ggml.Lib, be ggml.Backend, path string, ctx int) (*Q35, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	cfg, err := readQ35Config(f)
	if err != nil {
		f.Close()
		return nil, err
	}
	m := &Q35{Cfg: cfg, l: l, be: be, ctx: ctx, file: f, w: map[string]ggml.Tensor{},
		kc: map[int]ggml.Tensor{}, vc: map[int]ggml.Tensor{}, conv: map[int]ggml.Tensor{}, ssm: map[int]ggml.Tensor{},
		bconv: map[int]ggml.Tensor{}, bssm: map[int]ggml.Tensor{}}
	m.rope = ggml.Rope{Dims: cfg.RopeDims, Sections: cfg.Sections, Mode: ggml.RopeIMRoPE, CtxOrig: cfg.CtxTrain,
		FreqBase: cfg.FreqBase, FreqScale: 1, ExtFactor: 0, AttnFactor: 1, BetaFast: 32, BetaSlow: 1}
	if err := m.loadWeights(); err != nil {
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
	if err := m.warmUp(); err != nil {
		m.Close()
		return nil, err
	}
	return m, nil
}

// warmUp reads one micro-batch and one token and forgets them: the first graphs of each size
// pay the backend's one-time work (about 2.4 s for 1024 rows on HTP0: buffers, the weights'
// repacking), which would otherwise land on the first prompt.
func (m *Q35) warmUp() error {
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

// loadWeights makes a tensor of each trunk weight (the MTP layer's left out) and copies the
// file's bytes in unchanged.
func (m *Q35) loadWeights() error {
	var names []string
	for _, n := range m.file.Names() {
		if isMTP(n, m.Cfg.Layers) {
			continue
		}
		names = append(names, n)
	}
	c, err := m.l.NewCtx(len(names)+1, 1)
	if err != nil {
		return err
	}
	m.wctx = c
	for _, n := range names {
		t, _ := m.file.Lookup(n)
		ne := make([]int64, 4)
		for i := range ne {
			ne[i] = 1
		}
		for i, d := range t.Shape {
			ne[len(t.Shape)-1-i] = int64(d)
		}
		switch len(t.Shape) {
		case 1:
			m.w[n] = c.New1D(ggml.Type(t.Type), ne[0])
		case 2:
			m.w[n] = c.New2D(ggml.Type(t.Type), ne[0], ne[1])
		default:
			m.w[n] = c.New4D(ggml.Type(t.Type), ne[0], ne[1], ne[2], ne[3])
		}
	}
	if m.wbuf, err = c.Alloc(m.be); err != nil {
		return err
	}
	m.l.MarkWeights(m.wbuf)
	for _, n := range names {
		b, err := m.file.Bytes(n)
		if err != nil {
			return err
		}
		ggml.Set(m.l, m.w[n], b)
	}
	return nil
}

func isMTP(name string, layers int) bool {
	var il int
	if _, err := fmt.Sscanf(name, "blk.%d.", &il); err == nil {
		return il >= layers
	}
	return false
}

func (m *Q35) makeState() error {
	c, err := m.l.NewCtx(6*m.Cfg.Layers, 1)
	if err != nil {
		return err
	}
	m.sctx = c
	cfg := &m.Cfg
	for il := range cfg.Layers {
		if cfg.Recurrent(il) {
			m.conv[il] = c.New1D(ggml.F32, int64((cfg.ConvK-1)*cfg.ConvChannels()))
			m.ssm[il] = c.New1D(ggml.F32, int64(cfg.State*cfg.State*cfg.VHeads))
			m.bconv[il] = c.New1D(ggml.F32, m.conv[il].Ne[0])
			m.bssm[il] = c.New1D(ggml.F32, m.ssm[il].Ne[0])
		} else {
			m.kc[il] = c.New2D(ggml.F16, int64(cfg.HeadDim*cfg.KVHeads), int64(m.ctx))
			m.vc[il] = c.New2D(ggml.F16, int64(cfg.HeadDim*cfg.KVHeads), int64(m.ctx))
		}
	}
	if m.sbuf, err = c.Alloc(m.be); err != nil {
		return err
	}
	// zero, KV rows included: the padding of the attention reads rows never written, masked
	// with -inf, and a NaN there would still poison the sum
	m.l.ClearBuffer(m.sbuf, 0)
	m.Reset()
	return nil
}

// Reset empties the sequence: positions back to 0, the recurrent states and windows to zero.
func (m *Q35) Reset() {
	m.pos = 0
	for il, t := range m.conv {
		ggml.Set(m.l, t, make([]float32, t.Ne[0]))
		ggml.Set(m.l, m.ssm[il], make([]float32, m.ssm[il].Ne[0]))
	}
}

// Pos is the tokens in the cache.
func (m *Q35) Pos() int { return m.pos }

// Close frees everything.
func (m *Q35) Close() {
	if m.last != nil {
		m.last.c.Free()
	}
	if m.sched != nil {
		m.sched.Free()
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

// embed reads the tokens' rows of the embedding (on the host: the table is Q6_K, its copy on
// the device is the output layer's), the rows in parallel (2048 one by one took 25-65 ms).
func (m *Q35) embed(toks []int32) ([]float32, error) {
	h := m.Cfg.Hidden
	out := make([]float32, h*len(toks))
	for _, t := range toks {
		if t < 0 || int(t) >= m.Cfg.Vocab {
			return nil, fmt.Errorf("ggmldec: token %d out of the vocabulary", t)
		}
	}
	workers := min(len(toks), runtime.GOMAXPROCS(0))
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for w := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := w; i < len(toks); i += workers {
				row, err := m.file.Float32Range("token_embd.weight", int(toks[i])*h, int(toks[i]+1)*h)
				if err != nil {
					errs[w] = err
					return
				}
				copy(out[i*h:], row)
			}
		}()
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// UBatch is the most rows one graph reads: ggml-hexagon fails to plan some kernels past 1024
// (htp_kparams_solve at 2048), and 1024 is GenieX's NPU micro-batch too.
const UBatch = 1024

// Forward reads toks after the cache's positions and returns the logits after the last token,
// or after every token when all is set (rows of Vocab). Longer inputs go in UBatch rows a graph.
func (m *Q35) Forward(toks []int32, all bool) ([]float32, error) {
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

func (m *Q35) forward(toks []int32, all bool) ([]float32, error) {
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
	emb, err := m.embed(toks)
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
	ggml.Set(m.l, b.inEmb, emb)
	ggml.Set(m.l, b.inPos, b.positions())
	ggml.Set(m.l, b.inMask, b.mask())
	ggml.Set(m.l, b.inIdx, b.indices())
	t4 := time.Now()
	if err := m.sched.Compute(gr.g); err != nil {
		return nil, err
	}
	logits, g := gr.logits, gr.g
	m.Stats.Splits = m.sched.Splits()
	m.Stats.Nodes = m.l.Nodes(g)
	t5 := time.Now()
	rows := 1
	if all {
		rows = n
	}
	out := make([]float32, rows*m.Cfg.Vocab)
	ggml.Get(m.l, logits, out)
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

// kvPad is the step the attention's length grows by: the cache read is padded to it (the rows
// past the sequence masked), so one graph serves kvPad steps of decode, as llama.cpp's does.
var kvPad = 256

type graphKey struct {
	n, kv int
	all   bool
}

type graph struct {
	key    graphKey
	c      *ggml.Ctx
	g      ggml.Graph
	b      *builder
	logits ggml.Tensor
}

// graph returns the graph for n rows at the cache's position: the last one again when its
// shape is the same, else a new one (allocated before use).
func (m *Q35) graph(n int, all bool) (*graph, bool, error) {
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
	b := &builder{m: m, c: c, g: g, n: n, kv: kv}
	logits := c.Output(b.build(all))
	c.Expand(g, logits)
	if m.last != nil {
		m.last.c.Free()
	}
	m.last = &graph{key: key, c: c, g: g, b: b, logits: logits}
	return m.last, true, nil
}

// builder is one call's graph (llama.cpp's llama_model_qwen35::graph).
type builder struct {
	m     *Q35
	c     *ggml.Ctx
	g     ggml.Graph
	n, kv int

	inEmb, inPos, inMask, inIdx ggml.Tensor
}

func (b *builder) wt(il int, name string) ggml.Tensor {
	t, ok := b.m.w[fmt.Sprintf("blk.%d.%s", il, name)]
	if !ok {
		panic(fmt.Sprintf("ggmldec: no weight blk.%d.%s", il, name))
	}
	return t
}

// side adds a write of the caches or states to the graph where it is built, as llama.cpp does.
func (b *builder) side(t ggml.Tensor) { b.c.Expand(b.g, t) }

func (b *builder) norm(x, w ggml.Tensor) ggml.Tensor {
	return b.c.Mul(b.c.RMSNorm(x, b.m.Cfg.Eps), w)
}

func (b *builder) build(all bool) ggml.Tensor {
	c, cfg, n := b.c, &b.m.Cfg, int64(b.n)
	b.inEmb = c.Input(c.New2D(ggml.F32, int64(cfg.Hidden), n))
	b.inPos = c.Input(c.New1D(ggml.I32, 4*n))
	b.inMask = c.Input(c.New2D(ggml.F16, int64(b.kv), n))
	b.inIdx = c.Input(c.New1D(ggml.I64, n))
	x := b.inEmb
	for il := range cfg.Layers {
		res := x
		cur := b.norm(x, b.wt(il, "attn_norm.weight"))
		if cfg.Recurrent(il) {
			cur = b.linear(il, cur)
		} else {
			cur = b.attention(il, cur)
		}
		if il == cfg.Layers-1 && !all && n > 1 {
			cur = b.lastRow(cur)
			res = b.lastRow(res)
		}
		cur = c.Add(cur, res)
		ffnRes := cur
		h := b.norm(cur, b.wt(il, "post_attention_norm.weight"))
		h = c.MulMat(b.wt(il, "ffn_down.weight"),
			c.SwiGLU(c.MulMat(b.wt(il, "ffn_gate.weight"), h), c.MulMat(b.wt(il, "ffn_up.weight"), h)))
		x = c.Add(h, ffnRes)
	}
	x = b.norm(x, b.m.w["output_norm.weight"])
	head, ok := b.m.w["output.weight"]
	if !ok {
		head = b.m.w["token_embd.weight"]
	}
	return c.MulMat(head, x)
}

func (b *builder) lastRow(t ggml.Tensor) ggml.Tensor {
	return b.c.View2D(t, t.Ne[0], 1, t.Nb[1], uintptr(b.n-1)*t.Nb[1])
}

// attention is a full attention layer (build_layer_attn): q with its gate, q and k normed,
// rope, the cache written at the new positions and read up to them, the gated output.
func (b *builder) attention(il int, x ggml.Tensor) ggml.Tensor {
	c, cfg, n, l := b.c, &b.m.Cfg, int64(b.n), b.m.l
	hd, nh, nkv := int64(cfg.HeadDim), int64(cfg.Heads), int64(cfg.KVHeads)
	qFull := c.MulMat(b.wt(il, "attn_q.weight"), x) // [2*hd*nh, n]
	k := c.MulMat(b.wt(il, "attn_k.weight"), x)
	v := c.MulMat(b.wt(il, "attn_v.weight"), x)
	es := uintptr(4)
	q := c.View3D(qFull, hd, nh, n, es*uintptr(2*hd), es*uintptr(2*hd*nh), 0)
	q = b.norm(q, b.wt(il, "attn_q_norm.weight"))
	k = b.norm(c.Reshape3D(k, hd, nkv, n), b.wt(il, "attn_k_norm.weight"))
	gate := c.Cont2D(c.View3D(qFull, hd, nh, n, es*uintptr(2*hd), es*uintptr(2*hd*nh), es*uintptr(hd)), hd*nh, n)
	v = c.Reshape3D(v, hd, nkv, n)
	q = c.RopeMulti(q, b.inPos, &b.m.rope)
	k = c.RopeMulti(k, b.inPos, &b.m.rope)

	kc := c.SetRows(b.m.kc[il], c.Reshape2D(k, hd*nkv, n), b.inIdx)
	vc := c.SetRows(b.m.vc[il], c.Reshape2D(v, hd*nkv, n), b.inIdx)
	b.side(kc)
	b.side(vc)
	f16 := l.RowSize(ggml.F16, hd)
	kv := int64(b.kv)
	kview := c.View3D(kc, hd, nkv, kv, f16, f16*uintptr(nkv), 0)
	vview := c.View3D(vc, hd, nkv, kv, f16, f16*uintptr(nkv), 0)

	o := c.FlashAttn(c.Permute(q, 0, 2, 1, 3), c.Permute(kview, 0, 2, 1, 3), c.Permute(vview, 0, 2, 1, 3),
		b.inMask, float32(1/math.Sqrt(float64(hd))))
	o = c.Reshape2D(o, hd*nh, n)
	o = c.Mul(o, c.Sigmoid(gate))
	return c.MulMat(b.wt(il, "attn_output.weight"), o)
}

// linear is a Gated DeltaNet layer (build_layer_attn_linear).
func (b *builder) linear(il int, x ggml.Tensor) ggml.Tensor {
	c, cfg, n, l := b.c, &b.m.Cfg, int64(b.n), b.m.l
	S, Hk, Hv := int64(cfg.State), int64(cfg.KHeads), int64(cfg.VHeads)
	ch := int64(cfg.ConvChannels())
	ck := int64(cfg.ConvK)

	qkv := c.Reshape3D(c.MulMat(b.wt(il, "attn_qkv.weight"), x), ch, n, 1)
	z := c.MulMat(b.wt(il, "attn_gate.weight"), x)
	beta := c.Sigmoid(c.Reshape4D(c.MulMat(b.wt(il, "ssm_beta.weight"), x), 1, Hv, n, 1))
	alpha := c.Reshape3D(c.MulMat(b.wt(il, "ssm_alpha.weight"), x), Hv, n, 1)
	g := c.Mul(c.Softplus(c.Add(alpha, b.wt(il, "ssm_dt.bias"))), b.wt(il, "ssm_a"))
	g = c.Reshape4D(g, 1, Hv, n, 1)

	// the window: the last ConvK-1 rows before these, then these; its tail kept for the next call.
	// (Channels first, a concat along the rows and a copy to rows first cost more on HTP0: 6.7 +
	// 16.9 ms against 12.6 for 1024 rows; the convolution itself is 1.4 ms a layer there.)
	states := c.Reshape3D(b.m.conv[il], ck-1, ch, 1)
	convIn := c.Concat(states, c.Transpose(qkv), 0) // [ck-1+n, ch, 1]
	tail := c.View3D(convIn, ck-1, ch, 1, convIn.Nb[1], convIn.Nb[2], uintptr(n)*convIn.Nb[0])
	b.side(c.Cpy(tail, states))
	conv := c.SiLU(c.SSMConv(convIn, b.wt(il, "ssm_conv1d.weight"))) // [ch, n, 1]

	rs := func(k int64) uintptr { return l.RowSize(conv.Type, k) }
	q := c.View4D(conv, S, Hk, n, 1, rs(S), rs(ch), rs(ch)*uintptr(n), 0)
	k := c.View4D(conv, S, Hk, n, 1, rs(S), rs(ch), rs(ch)*uintptr(n), rs(S*Hk))
	v := c.View4D(conv, S, Hv, n, 1, rs(S), rs(ch), rs(ch)*uintptr(n), rs(2*S*Hk))
	l2 := func(t ggml.Tensor) ggml.Tensor {
		d := float32(t.Ne[0])
		return c.Scale(c.RMSNorm(t, cfg.Eps/d), 1/float32(math.Sqrt(float64(d))))
	}
	q, k = l2(q), l2(k)

	state := c.Reshape4D(b.m.ssm[il], S, S, Hv, 1)
	res := c.GatedDeltaNet(q, k, v, g, beta, state)
	f := func(k int64) uintptr { return l.RowSize(res.Type, k) }
	out := c.View4D(res, S, Hv, n, 1, f(S), f(S*Hv), f(S*Hv*n), 0)
	newState := c.View4D(res, S, S, Hv, 1, f(S), f(S*S), f(S*S*Hv), f(S*Hv*n))
	b.side(c.Cpy(newState, state))

	z4 := c.View4D(z, S, Hv, n, 1, l.RowSize(z.Type, S), z.Nb[1], z.Nb[1]*uintptr(n), 0)
	o := c.Mul(b.norm(out, b.wt(il, "ssm_norm.weight")), c.SiLU(z4))
	return c.MulMat(b.wt(il, "ssm_out.weight"), c.Reshape2D(o, S*Hv, n))
}

// positions are rope's: four a token, section-major, [p, p, p, 0].
func (b *builder) positions() []int32 {
	p := make([]int32, 4*b.n)
	for i := range b.n {
		for s := range 3 {
			p[s*b.n+i] = int32(b.m.pos + i)
		}
	}
	return p
}

// mask is causal over the cache's first kv positions (f16 0 or -inf).
func (b *builder) mask() []uint16 {
	m := make([]uint16, b.kv*b.n)
	for i := range b.n {
		for j := b.m.pos + i + 1; j < b.kv; j++ {
			m[i*b.kv+j] = 0xfc00
		}
	}
	return m
}

func (b *builder) indices() []int64 {
	x := make([]int64, b.n)
	for i := range x {
		x[i] = int64(b.m.pos + i)
	}
	return x
}
