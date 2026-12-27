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

// shape is what a decoder's state and graphs need of a model, by layer.
type shape struct {
	Hidden, Layers, Vocab int
	Eps                   float32
	// KVDim is each layer's keys (or values) of a position (head size times key and value heads);
	// 0 for a layer without attention
	KVDim []int
	// Conv marks the short convolution layers (LFM3's), of windows of ConvW rows
	Conv  []bool
	ConvW int
	// SWA marks the sliding window attention layers, of Window positions
	SWA    []bool
	Window int
	// SWARing keeps the sliding window layers' keys and values in a ring of their last positions
	// (decoder.ring), not a row a position of the whole cache: gpt-oss's 12 of 24 layers, half its
	// cache (docs/design/qualcomm-hexagon.md, "The HTP session's room")
	SWARing bool
	// KVFrom is each layer's source of keys and values when it reads another's and writes none
	// (Gemma 4's shared layers); nil or -1 for its own
	KVFrom []int
	// CheckRows is the most tokens a check of drafts reads, 0 for decoderCheckRows's default
	// (gpt-oss: each row's experts are its own, so 8 rows cost 4 steps)
	CheckRows int
}

// kvFrom is the layer whose keys and values layer il reads, -1 its own.
func (sh *shape) kvFrom(il int) int {
	if sh.KVFrom == nil {
		return -1
	}
	return sh.KVFrom[il]
}

// archGraph builds an architecture's graph of one call on a decoder's builder: the logits of
// the last row (every row with all).
type archGraph interface {
	build(b *dBuilder, all bool) ggml.Tensor
}

// rowInputs is an archGraph with inputs of its own by token besides the embedding's rows, set
// before each call (Gemma 4's per-layer embeddings).
type rowInputs interface {
	setRows(b *dBuilder, toks []int32) error
}

// decoder is a model's trunk on one backend, what LFM3 and PLaMo 3 share: weights, the
// attention layers' f16 KV cache (every position, the sliding window layers' too, reading only
// their window, unless shape.SWARing puts theirs in rings), the short convolution layers'
// windows, the graphs of the calls.
type decoder struct {
	sh   shape
	arch archGraph
	l    *ggml.Lib
	be   ggml.Backend
	ctx  int // positions the cache holds
	pos  int
	// ring is the rows of the sliding window layers' caches when they are rings (shape.SWARing),
	// 0 when each holds every position: position p in row p mod ring (ringRows)
	ring int

	file   *gguf.File
	rowSrc func(int32) ([]float32, bool) // negative tokens' rows (SetRowSource)
	wctx   *ggml.Ctx
	wbuf   ggml.Buffer
	w      map[string]ggml.Tensor
	sctx   *ggml.Ctx
	sbuf   ggml.Buffer
	kc     map[int]ggml.Tensor // [KVDim, ctx] f16
	vc     map[int]ggml.Tensor
	conv   map[int]ggml.Tensor // [ConvW*Hidden] f32: (ConvW, Hidden), the rows before
	// a check's convolution inputs, the window before its rows and its rows (ConvW+rows,
	// Hidden), for Commit to keep a prefix
	pend map[int]ggml.Tensor
	// checkRows is the most tokens a check reads (CheckRows)
	checkRows int
	check     checked
	// keepLast is the graph that sets the windows after a check's first rows (Commit)
	keepLast *dKeep

	cpu   ggml.Backend // the scheduler's last backend
	sched *ggml.Scheduler
	ksch  *ggml.Scheduler
	last  *dGraph

	// Stats sums the host's phases of every call (for finding where time goes).
	Stats Stats
}

func (m *decoder) stats() Stats     { return m.Stats }
func (m *decoder) statsRef() *Stats { return &m.Stats }

// openDecoder loads the file's weights onto be (but those skip names: read on the host, or
// unused) and makes the state of ctx positions; start warms it up once arch can build (its
// weights are the decoder's).
func openDecoder(l *ggml.Lib, be ggml.Backend, f *gguf.File, ctx int, sh shape, skip func(string) bool) (*decoder, error) {
	m := &decoder{sh: sh, l: l, be: be, ctx: ctx, file: f,
		kc: map[int]ggml.Tensor{}, vc: map[int]ggml.Tensor{}, conv: map[int]ggml.Tensor{}, pend: map[int]ggml.Tensor{},
		checkRows: decoderCheckRows(sh.CheckRows)}
	if r := ringRows(sh.Window); swaRings && sh.SWARing && slices.Contains(sh.SWA, true) && r < ctx {
		m.ring = r
	}
	names := f.Names()
	if skip != nil {
		names = slices.DeleteFunc(names, skip)
	}
	var err error
	if m.wctx, m.wbuf, m.w, err = loadTensors(l, be, f, names); err != nil {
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
	return m, nil
}

// start sets the architecture's graph and warms the decoder up.
func (m *decoder) start(arch archGraph) error {
	m.arch = arch
	if err := m.warmUp(); err != nil {
		m.Close()
		return err
	}
	return nil
}

// warmUp reads one micro-batch and one token and forgets them (Q35.warmUp), the scheduler's
// buffers sized first for the largest graph (Qwen4.warmUp): a micro-batch at the cache's end.
// Without it each graph past the buffers grew them, about 2.5 s on the HTP (Gemma 4 E4B: a
// micro-batch of 1024 rows 0.25 s, 2.5 s each time a prompt reached further into the cache than
// before, a prompt of 3304 tokens 3.4 to 8 s in a chat against 0.9 s).
func (m *decoder) warmUp() error {
	n := min(UBatch, m.ctx-1)
	if err := m.reserve(n); err != nil {
		return err
	}
	if _, err := m.Forward(make([]int32, n), false); err != nil {
		return err
	}
	if _, err := m.Forward([]int32{0}, false); err != nil {
		return err
	}
	m.Reset()
	return nil
}

// reserve sizes the scheduler's buffers for a call of n rows that reads the whole cache.
func (m *decoder) reserve(n int) error {
	c, err := m.l.NewCtx(16384, graphNodes)
	if err != nil {
		return err
	}
	defer c.Free()
	g := c.Graph(graphNodes)
	b := &dBuilder{m: m, c: c, g: g, n: n, kv: m.ctx, swaLen: m.swaRows(n, m.ctx)}
	c.Expand(g, c.Output(m.arch.build(b, false)))
	return m.sched.Reserve(g)
}

func (m *decoder) makeState() error {
	c, err := m.l.NewCtx(4*m.sh.Layers+2, 1)
	if err != nil {
		return err
	}
	m.sctx = c
	sh := &m.sh
	for il := range sh.Layers {
		if sh.Conv[il] {
			w := int64(sh.ConvW)
			m.conv[il] = c.New1D(ggml.F32, w*int64(sh.Hidden))
			m.pend[il] = c.New1D(ggml.F32, (w+int64(m.checkRows))*int64(sh.Hidden))
		} else if kv := int64(sh.KVDim[il]); kv > 0 && sh.kvFrom(il) < 0 {
			rows := int64(m.ctx)
			if m.ringLayer(il) {
				rows = int64(m.ring)
			}
			m.kc[il] = c.New2D(ggml.F16, kv, rows)
			m.vc[il] = c.New2D(ggml.F16, kv, rows)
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
func (m *decoder) Reset() {
	m.pos = 0
	for _, t := range m.conv {
		ggml.Set(m.l, t, make([]float32, t.Ne[0]))
	}
}

// Pos is the tokens in the cache.
func (m *decoder) Pos() int { return m.pos }

// Close frees everything.
func (m *decoder) Close() {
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
func (m *decoder) Forward(toks []int32, all bool) ([]float32, error) {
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

func (m *decoder) forward(toks []int32, all bool) ([]float32, error) {
	n := len(toks)
	if n == 0 {
		return nil, fmt.Errorf("ggmldec: no tokens")
	}
	if m.pos+n > m.ctx {
		return nil, fmt.Errorf("ggmldec: %d tokens past the cache's %d positions", m.pos+n, m.ctx)
	}
	t0 := time.Now()
	emb, err := m.embed(toks)
	if err != nil {
		return nil, err
	}
	m.Stats.Embed += time.Since(t0)
	return m.run(emb, toks, all, false)
}

// SetRowSource gives the rows of negative tokens, read in place of the token table's: an image's
// or a clip's embeddings (the chat engine's ids of them).
func (m *decoder) SetRowSource(f func(int32) ([]float32, bool)) { m.rowSrc = f }

// embed is the tokens' rows: the token table's, a negative token's from the row source.
func (m *decoder) embed(toks []int32) ([]float32, error) {
	if m.rowSrc == nil || !slices.ContainsFunc(toks, func(t int32) bool { return t < 0 }) {
		return embedRows(m.file, m.sh.Hidden, m.sh.Vocab, toks)
	}
	h := m.sh.Hidden
	var ids []int32
	for _, t := range toks {
		if t >= 0 {
			ids = append(ids, t)
		}
	}
	var rows []float32
	if len(ids) > 0 {
		var err error
		if rows, err = embedRows(m.file, h, m.sh.Vocab, ids); err != nil {
			return nil, err
		}
	}
	out := make([]float32, h*len(toks))
	j := 0
	for i, t := range toks {
		if t >= 0 {
			copy(out[i*h:(i+1)*h], rows[j*h:(j+1)*h])
			j++
			continue
		}
		r, ok := m.rowSrc(t)
		if !ok || len(r) != h {
			return nil, fmt.Errorf("ggmldec: no row of %d values for token %d (an image or a clip no longer kept)", h, t)
		}
		copy(out[i*h:(i+1)*h], r)
	}
	return out, nil
}

// run reads the rows emb (of the tokens toks; nil when the rows are given) after the cache's
// positions and returns the logits of the last row (every row with all), or with dec a decision
// model's final hidden state of the last row: its full attention layers read the call's rows
// both ways (decMask).
func (m *decoder) run(emb []float32, toks []int32, all, dec bool) ([]float32, error) {
	return m.runMode(emb, toks, all, dec, false)
}

// StepRows reads the rows emb (the hidden size each: embeddings the host made, LFM3-Audio's
// speech feedback) causally after the cache's positions and returns the final hidden state
// (normed) of the last row, not the logits: the speech output's text model (internal/speech).
func (m *decoder) StepRows(emb []float32) ([]float32, error) {
	return m.runMode(emb, nil, false, false, true)
}

// runMode is run, with hid the final hidden state of the last row out in place of the logits.
func (m *decoder) runMode(emb []float32, toks []int32, all, dec, hid bool) ([]float32, error) {
	n := len(emb) / m.sh.Hidden
	if n == 0 || m.pos+n > m.ctx {
		return nil, fmt.Errorf("ggmldec: %d rows at position %d of %d", n, m.pos, m.ctx)
	}
	if m.ring > 0 && (n > m.ring-m.sh.Window+1 || dec) {
		// a ring holds a call's rows and the window before its first: no more rows, and no
		// decision model's both-ways attention
		return nil, fmt.Errorf("ggmldec: %d rows (decision %v) in rings of %d", n, dec, m.ring)
	}
	st := &m.Stats
	st.Calls++
	t1 := time.Now()
	gr, fresh, err := m.graph(n, all, dec, hid)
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
	if dec {
		ggml.Set(m.l, b.inMask, decMask(n, b.kv, b.start))
	} else {
		ggml.Set(m.l, b.inMask, causalMask(n, b.kv, 0, b.start, 0, 0))
	}
	if b.inMaskS != nil && m.ring > 0 {
		ggml.Set(m.l, b.inMaskS, ringMask(n, m.ring, b.start, m.sh.Window))
		ggml.Set(m.l, b.inIdxS, b.ringIndices())
	} else if b.inMaskS != nil {
		ggml.Set(m.l, b.inMaskS, causalMask(n, b.swaLen, b.kv-b.swaLen, b.start, 0, m.sh.Window))
	}
	ggml.Set(m.l, b.inIdx, b.indices())
	if r, ok := m.arch.(rowInputs); ok && toks != nil {
		if err := r.setRows(b, toks); err != nil {
			return nil, err
		}
	}
	t4 := time.Now()
	if err := m.sched.Compute(gr.g); err != nil {
		return nil, err
	}
	st.Splits = m.sched.Splits()
	st.Nodes = m.l.Nodes(gr.g)
	t5 := time.Now()
	out := make([]float32, gr.logits.Ne[0]*gr.logits.Ne[1])
	ggml.Get(m.l, gr.logits, out)
	t6 := time.Now()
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
// unchanged (LFM3's and PLaMo 3's). Those inputs are small in LFM3 (RMS 0.001-0.01 for out_proj's), and ggml-hexagon's
// matrix products of up to 4 rows (HVX, every decode step) quantize the activations to Q8_0
// with an fp16 scale that is flushed to zero below fp16's normal range: blocks of activations
// under about 8e-3 became zeros, and stepping read a text at a mean KL of 0.61 against the BF16
// model where reading it whole read it at 0.24 (Q4_0). A power of two, so exact.
const inScale = 64

// swaRings: the sliding window layers' caches are rings where the model asks (shape.SWARing;
// off: a row a position, for tests)
var swaRings = true

// swaViews: the sliding window layers read the last rows of the cache their windows need (off:
// the whole cache, for tests)
var swaViews = true

// dKey is what a graph is built for: its rows, the cache rows its attention reads, every row's
// logits or the last's, a decision model's hidden state.
type dKey struct {
	n, kv         int
	all, dec, hid bool
}

type dGraph struct {
	key    dKey
	c      *ggml.Ctx
	g      ggml.Graph
	b      *dBuilder
	logits ggml.Tensor
}

// swaRows is the cache rows the sliding window layers read for n rows whose attention reads kv:
// the last of them, enough for the first row's window (kv is at most kvPad-1 past the rows),
// fixed for a graph's key.
func (m *decoder) swaRows(n, kv int) int {
	if m.ring > 0 {
		return m.ring // the whole ring, each row masked by the position it holds (ringMask)
	}
	if !swaViews {
		return kv
	}
	w := (n+m.sh.Window-1+kvPad-1)/kvPad*kvPad + kvPad
	return min(w, kv)
}

// graph returns the graph for n rows at the cache's position: the last one again when its
// shape is the same, else a new one (allocated before use).
func (m *decoder) graph(n int, all, dec, hid bool) (*dGraph, bool, error) {
	kv := min(m.ctx, (m.pos+n+kvPad-1)/kvPad*kvPad)
	key := dKey{n, kv, all, dec, hid}
	if m.last != nil && m.last.key == key {
		return m.last, false, nil
	}
	c, err := m.l.NewCtx(16384, graphNodes)
	if err != nil {
		return nil, false, err
	}
	if smallRowsF32(n) {
		c.MatPrec = ggml.PrecF32
	}
	g := c.Graph(graphNodes)
	b := &dBuilder{m: m, c: c, g: g, n: n, kv: kv, swaLen: m.swaRows(n, kv), saveRows: all && n <= m.checkRows, dec: dec, hid: hid}
	logits := m.arch.build(b, all)
	c.Expand(g, c.Output(logits))
	if m.last != nil {
		m.last.c.Free()
	}
	m.last = &dGraph{key: key, c: c, g: g, b: b, logits: logits}
	return m.last, true, nil
}

// dBuilder is one call's graph: its inputs, the helpers the architectures' graphs share.
type dBuilder struct {
	m      *decoder
	c      *ggml.Ctx
	g      ggml.Graph
	n, kv  int
	swaLen int // the rows the sliding window layers read, the cache's [kv-swaLen, kv)
	// start is the position of the first row, set before each call of a reused graph
	start int
	// saveRows: a check's graph, the convolutions' inputs kept (decoder.pend)
	saveRows bool
	// dec: a decision model's call, its final hidden state of the last row out (decoder.run)
	dec bool
	// hid: a causal call with the final hidden state of the last row out (StepRows)
	hid bool

	inEmb, inPos, inMask, inMaskS, inIdx ggml.Tensor
	// inIdxS is the rows' places in the sliding window layers' rings (decoder.ring), nil without
	inIdxS ggml.Tensor
	// inRows is an architecture's own input by token (rowInputs), nil for none
	inRows ggml.Tensor
	// kw, vw are each layer's cache after this call's rows are written, for the layers that
	// read it (shape.KVFrom)
	kw, vw map[int]ggml.Tensor
}

func (b *dBuilder) wt(il int, name string) ggml.Tensor {
	t, ok := b.m.w[fmt.Sprintf("blk.%d.%s", il, name)]
	if !ok {
		panic(fmt.Sprintf("ggmldec: no weight blk.%d.%s", il, name))
	}
	return t
}

// opt is layer il's weight name, nil when the file has none.
func (b *dBuilder) opt(il int, name string) ggml.Tensor {
	return b.m.w[fmt.Sprintf("blk.%d.%s", il, name)]
}

func (b *dBuilder) side(t ggml.Tensor) { b.c.Expand(b.g, t) }

func (b *dBuilder) norm(x, w ggml.Tensor) ggml.Tensor {
	return b.c.Mul(b.c.RMSNorm(x, b.m.sh.Eps), w)
}

// post is the sandwich norm w after a projection of inputs multiplied by inScale (postK).
func (b *dBuilder) post(x, w ggml.Tensor) ggml.Tensor { return b.postK(x, w, inScale) }

// postK is the sandwich norm w after a projection of inputs multiplied by k (its epsilon by k's
// square), or without one the scale taken back.
func (b *dBuilder) postK(x, w ggml.Tensor, k float32) ggml.Tensor {
	if w == nil {
		if k == 1 {
			return x
		}
		return b.c.Scale(x, 1/k)
	}
	return b.c.Mul(b.c.RMSNorm(x, b.m.sh.Eps*k*k), w)
}

// lastRows is a view of t's last k rows.
func (b *dBuilder) lastRows(t ggml.Tensor, k int64) ggml.Tensor {
	return b.c.View2D(t, t.Ne[0], k, t.Nb[1], uintptr(t.Ne[1]-k)*t.Nb[1])
}

// inputs makes the call's inputs: the rows' embeddings, positions, masks (the sliding window
// layers' when there are some) and cache rows.
func (b *dBuilder) inputs() {
	c, n := b.c, int64(b.n)
	b.inEmb = c.Input(c.New2D(ggml.F32, int64(b.m.sh.Hidden), n))
	b.inPos = c.Input(c.New1D(ggml.I32, n))
	b.inMask = c.Input(c.New2D(ggml.F16, int64(b.kv), n))
	if slices.Contains(b.m.sh.SWA, true) {
		b.inMaskS = c.Input(c.New2D(ggml.F16, int64(b.swaLen), n))
	}
	b.inIdx = c.Input(c.New1D(ggml.I64, n))
	if b.m.ring > 0 {
		b.inIdxS = c.Input(c.New1D(ggml.I64, n))
	}
}

// attend writes layer il's keys and values (hd a head, rotated already) at the call's positions
// and returns the attention of q (hd, heads, n) over the cache up to them (a sliding window
// layer's over its window), scaled by 1/sqrt(hd): (hd, heads, n).
func (b *dBuilder) attend(il int, q, k, v ggml.Tensor, hd, nkv int64) ggml.Tensor {
	return b.attendScaled(il, q, k, v, hd, nkv, float32(1/math.Sqrt(float64(hd))))
}

// attendScaled is attend with the scores scaled by scale. A layer that reads another's cache
// (shape.KVFrom) takes nil k and v and writes nothing; its q may be the call's last rows alone.
func (b *dBuilder) attendScaled(il int, q, k, v ggml.Tensor, hd, nkv int64, scale float32) ggml.Tensor {
	return b.attendSinks(il, q, k, v, hd, nkv, scale, nil)
}

// attendSinks is attendScaled with a learned sink a head (gpt-oss's; nil for none).
func (b *dBuilder) attendSinks(il int, q, k, v ggml.Tensor, hd, nkv int64, scale float32, sinks ggml.Tensor) ggml.Tensor {
	c, n, l := b.c, int64(b.n), b.m.l
	var kc, vc ggml.Tensor
	if src := b.m.sh.kvFrom(il); src >= 0 {
		kc, vc = b.kw[src], b.vw[src]
	} else {
		idx := b.inIdx
		if b.m.ringLayer(il) {
			idx = b.inIdxS
		}
		kc = c.SetRows(b.m.kc[il], c.Reshape2D(k, hd*nkv, n), idx)
		vc = c.SetRows(b.m.vc[il], c.Reshape2D(v, hd*nkv, n), idx)
		b.side(kc)
		b.side(vc)
		if b.kw == nil {
			b.kw, b.vw = map[int]ggml.Tensor{}, map[int]ggml.Tensor{}
		}
		b.kw[il], b.vw[il] = kc, vc
	}
	f16 := l.RowSize(ggml.F16, hd)
	from, rows, mask := int64(0), int64(b.kv), b.inMask
	if b.m.ringLayer(il) {
		from, rows, mask = 0, int64(b.m.ring), b.inMaskS
	} else if b.m.sh.SWA[il] {
		from, rows, mask = int64(b.kv-b.swaLen), int64(b.swaLen), b.inMaskS
	}
	qn := q.Ne[2]
	if qn < n {
		mask = b.lastRows(mask, qn) // the call's last rows alone
	}
	off := uintptr(from) * f16 * uintptr(nkv)
	kview := c.View3D(kc, hd, nkv, rows, f16, f16*uintptr(nkv), off)
	vview := c.View3D(vc, hd, nkv, rows, f16, f16*uintptr(nkv), off)
	var o ggml.Tensor
	if sinks != nil {
		o = c.FlashAttnSinks(c.Permute(q, 0, 2, 1, 3), c.Permute(kview, 0, 2, 1, 3), c.Permute(vview, 0, 2, 1, 3),
			mask, sinks, scale)
	} else {
		o = c.FlashAttn(c.Permute(q, 0, 2, 1, 3), c.Permute(kview, 0, 2, 1, 3), c.Permute(vview, 0, 2, 1, 3),
			mask, scale)
	}
	return c.Reshape3D(o, hd, q.Ne[1], qn)
}

// head is the output layer (the embedding's when tied).
func (b *dBuilder) head() ggml.Tensor {
	if t, ok := b.m.w["output.weight"]; ok {
		return t
	}
	return b.m.w["token_embd.weight"]
}

// positions are rope's: one a token.
func (b *dBuilder) positions() []int32 {
	p := make([]int32, b.n)
	for i := range p {
		p[i] = int32(b.start + i)
	}
	return p
}

// ringIndices are the rows' places in the rings: position mod ring.
func (b *dBuilder) ringIndices() []int64 {
	x := make([]int64, b.n)
	for i := range x {
		x[i] = int64((b.start + i) % b.m.ring)
	}
	return x
}

func (b *dBuilder) indices() []int64 {
	x := make([]int64, b.n)
	for i := range x {
		x[i] = int64(b.start + i)
	}
	return x
}

// The sequence's state for the chat engine (chat's flmLM): the attention layers' keys and values
// by position (rows), the short convolution layers' windows after the positions run (state).

// Step reads one token after the sequence and returns the logits after it.
func (m *decoder) Step(_ context.Context, tok int32) ([]float32, error) {
	return m.Forward([]int32{tok}, false)
}

// Prompt reads tokens after the sequence (in micro-batches) and returns the logits after the last.
func (m *decoder) Prompt(_ context.Context, toks []int32) ([]float32, error) {
	return m.Forward(toks, false)
}

// PromptRows is the most tokens a call takes (Forward splits them in micro-batches itself).
func (m *decoder) PromptRows() int { return 4 * UBatch }

// VocabSize is the logits' length.
func (m *decoder) VocabSize() int { return m.sh.Vocab }

// Context is the positions the cache holds.
func (m *decoder) Context() int { return m.ctx }

// HasMTP: no multi-token prediction layer.
func (m *decoder) HasMTP() bool { return false }

// CanDraft: no drafter of its own (the chat's drafts are the prompt's).
func (m *decoder) CanDraft() bool { return false }

// Draft guesses no drafts.
func (m *decoder) Draft(context.Context, int32) ([]int32, error) { return nil, nil }

// attnLayers are the layers whose caches hold a row a position (ExportRows); ringLayers those
// whose caches are rings, part of the state (State).
func (m *decoder) attnLayers() []int {
	return slices.DeleteFunc(sortedKeys(m.kc), m.ringLayer)
}

func (m *decoder) ringLayers() []int {
	return slices.DeleteFunc(sortedKeys(m.kc), func(il int) bool { return !m.ringLayer(il) })
}

// ringLayer reports whether the cache layer il reads (its own, or shape.KVFrom's) is a ring.
func (m *decoder) ringLayer(il int) bool {
	if src := m.sh.kvFrom(il); src >= 0 {
		il = src
	}
	return m.ring > 0 && m.sh.SWA[il]
}

// ringRows is the rows of a sliding window layer's ring: a call's rows (UBatch at most) and the
// window before its first, in kvPad's steps (1280 for gpt-oss's 128). A check's rows that Commit
// drops stay in it: their rows are taken for positions a ring before theirs, past every window.
func ringRows(window int) int {
	return (UBatch + window - 1 + kvPad - 1) / kvPad * kvPad
}

// ringMask is the mask of n rows from start over a ring of rows rows: its row j holds the last
// position up to the call's last row that is j mod rows, seen by the rows whose window has it.
func ringMask(n, rows, start, window int) []uint16 {
	m := make([]uint16, rows*n)
	end := start + n - 1
	for i := range n {
		p := start + i
		row := m[i*rows : (i+1)*rows]
		for j := range rows {
			if q := end - (end-j)%rows; q < 0 || q > p || q <= p-window {
				row[j] = maskInf
			}
		}
	}
	return m
}

// ringSpans are the places of positions [from, from+n) in a ring of rows rows (n at most rows):
// one span, or two where it wraps; a negative position at its place modulo rows.
func ringSpans(from, n, rows int) [][2]int {
	at := ((from % rows) + rows) % rows
	if at+n <= rows {
		return [][2]int{{at, n}}
	}
	return [][2]int{{at, rows - at}, {0, n - (rows - at)}}
}
func (m *decoder) convLayers() []int { return sortedKeys(m.conv) }

func sortedKeys(t map[int]ggml.Tensor) []int {
	ls := make([]int, 0, len(t))
	for il := range t {
		ls = append(ls, il)
	}
	slices.Sort(ls)
	return ls
}

// kvRow is one layer's keys (or values) of a position.
func (m *decoder) kvRow(il int) int {
	return int(m.l.RowSize(ggml.F16, int64(m.sh.KVDim[il])))
}

// RowBytes is a position's keys and values: each attention layer's K then V, in f16.
func (m *decoder) RowBytes() int {
	n := 0
	for _, il := range m.attnLayers() {
		n += 2 * m.kvRow(il)
	}
	return n
}

// ExportRows copies positions [from, to) of the caches.
func (m *decoder) ExportRows(from, to int) ([]byte, error) {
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
func (m *decoder) ImportRows(from int, rows []byte) error {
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

func (m *decoder) stateBytes() int {
	n := 0
	for _, il := range m.convLayers() {
		n += int(m.conv[il].Ne[0]) * 4
	}
	for _, il := range m.ringLayers() {
		n += 2 * (m.sh.Window - 1) * m.kvRow(il)
	}
	return n
}

// State copies the windows (about 0.6 MB for LFM3-1.7B; none without short convolutions) and the
// rings' rows the next position's window reads, its Window-1 before it (3 MB for gpt-oss's 12
// rings): the rows of the layers that hold every position are ExportRows's.
func (m *decoder) State() ([]byte, error) {
	out := make([]byte, 0, m.stateBytes())
	for _, il := range m.convLayers() {
		t := m.conv[il]
		b := make([]byte, t.Ne[0]*4)
		ggml.Get(m.l, t, b)
		out = append(out, b...)
	}
	w := m.sh.Window - 1
	for _, il := range m.ringLayers() {
		kr := m.kvRow(il)
		for _, t := range []ggml.Tensor{m.kc[il], m.vc[il]} {
			for _, sp := range ringSpans(m.pos-w, w, m.ring) {
				b := make([]byte, sp[1]*kr)
				ggml.GetAt(m.l, t, uintptr(sp[0]*kr), b)
				out = append(out, b...)
			}
		}
	}
	return out, nil
}

// SetState puts back State's bytes as the state after pos positions.
func (m *decoder) SetState(pos int, st []byte) error {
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
	w := m.sh.Window - 1
	for _, il := range m.ringLayers() {
		kr := m.kvRow(il)
		for _, t := range []ggml.Tensor{m.kc[il], m.vc[il]} {
			for _, sp := range ringSpans(pos-w, w, m.ring) {
				n := sp[1] * kr
				ggml.SetAt(m.l, t, uintptr(sp[0]*kr), st[off:off+n])
				off += n
			}
		}
	}
	m.pos = pos
	return nil
}

// CanCheck: drafts are checked in one call of up to CheckRows rows.
func (m *decoder) CanCheck() bool { return true }

// CheckRows is the most tokens a check reads.
func (m *decoder) CheckRows() int { return m.checkRows }

// Check reads toks (the next token, then drafts) in one call and keeps every row's logits and
// the convolutions' inputs (decoder.pend) for Commit.
func (m *decoder) Check(_ context.Context, toks []int32) error {
	if len(toks) > m.checkRows {
		return fmt.Errorf("ggmldec: a check of %d rows (%d at most)", len(toks), m.checkRows)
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
func (m *decoder) CheckRow(i int) []float32 {
	v := m.sh.Vocab
	return m.check.logits[i*v : (i+1)*v]
}

// Commit keeps the check's first n tokens: all, as they are; fewer, each window set to the
// ConvL-1 inputs before the n-th row (from the check's saved inputs). The keys and values past
// them are never read: masked, then overwritten.
func (m *decoder) Commit(n int) error {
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

type dKeep struct {
	rows, n int
	c       *ggml.Ctx
	g       ggml.Graph
}

// keep sets each window from a check of rows rows to the inputs before its row n.
func (m *decoder) keep(rows, n int) error {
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
		h, w := int64(m.sh.Hidden), int64(m.sh.ConvW)
		for _, il := range ls {
			in := c.Reshape3D(c.View1D(m.pend[il], (w+int64(rows))*h, 0), w+int64(rows), h, 1)
			tail := c.View3D(in, w, h, 1, in.Nb[1], in.Nb[2], uintptr(n)*in.Nb[0])
			c.Expand(g, c.Cpy(tail, c.Reshape3D(m.conv[il], w, h, 1)))
		}
		m.keepLast = &dKeep{rows: rows, n: n, c: c, g: g}
		if err := m.ksch.Alloc(g); err != nil {
			m.keepLast.c.Free()
			m.keepLast = nil
			return err
		}
	}
	return m.ksch.Compute(m.keepLast.g)
}
