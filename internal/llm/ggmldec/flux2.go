package ggmldec

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux2klein/mil"
)

// Flux2Arch is the GGUF architecture of FLUX.2 klein's text encoder and DiT (WriteFlux2GGUF).
const Flux2Arch = "flux2klein"

// Flux2Config is FLUX.2 klein's shapes, from the GGUF's metadata.
type Flux2Config struct {
	Hidden, Heads, HeadDim, MLP, Latent, Context, Doubles, Singles int
	Axes                                                           [4]int
	Theta, Eps                                                     float64
	// Qwen3's layers the DiT reads (up to its last tap)
	TextHidden, TextLayers, TextHeads, TextKVHeads, TextHeadDim, TextMLP int
	TextTheta, TextEps                                                   float64
}

// WriteFlux2GGUF writes FLUX.2 klein's Qwen3 layers up to the DiT's last tap (text.*) and its
// DiT (dit.*) from the Diffusers repository at root as a GGUF at out: the matrices in Q8_0, the
// norms in F32. The names are mil.Weights', a part NAME#PART as NAME.PART: the query and key rows
// (and their norms) in RopePerm's order, a single block's fused projection as its q, k and v and
// its MLP's gate and up rows together (mlp), its output projection as its attn and mlp columns.
// The timestep's embedding (the modulations) stays the host's, as Qwen3's embedding rows.
func WriteFlux2GGUF(root, out string) error {
	c, err := mil.ReadDit(root, 1024, 1024)
	if err != nil {
		return err
	}
	t, err := mil.ReadText(root)
	if err != nil {
		return err
	}
	ws, err := mil.OpenWeights(root, c)
	if err != nil {
		return err
	}
	defer ws.Close()
	textLayers := mil.TextTaps[len(mil.TextTaps)-1]
	var w gguf.Writer
	w.KV("general.architecture", Flux2Arch)
	kv := func(k string, v any) { w.KV(Flux2Arch+"."+k, v) }
	kv("hidden", uint32(c.Hidden))
	kv("heads", uint32(c.Heads))
	kv("head_dim", uint32(c.HeadDim))
	kv("mlp", uint32(c.MLP))
	kv("latent", uint32(c.Latent))
	kv("context", uint32(c.Context))
	kv("doubles", uint32(c.Doubles))
	kv("singles", uint32(c.Singles))
	for i, a := range c.Axes {
		kv(fmt.Sprintf("axes.%d", i), uint32(a))
	}
	kv("theta", float32(c.Theta))
	kv("eps", float32(c.Eps))
	kv("text.hidden", uint32(t.Hidden))
	kv("text.layers", uint32(textLayers))
	kv("text.heads", uint32(t.Heads))
	kv("text.kv_heads", uint32(t.KVHeads))
	kv("text.head_dim", uint32(t.HeadDim))
	kv("text.mlp", uint32(t.MLP))
	kv("text.theta", float32(t.Theta))
	kv("text.eps", float32(t.Eps))
	add := func(name string, get func() ([]float32, []int, error)) error {
		_, shape, err := get()
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		n := 1
		for _, d := range shape {
			n *= d
		}
		q := len(shape) == 2 && shape[1]%32 == 0 && shape[0] > 1
		typ := gguf.F32
		if q {
			typ = gguf.Q8_0
		}
		return w.Tensor(strings.ReplaceAll(name, "#", "."), shape, typ, gguf.Size(typ, n), func(o io.Writer) error {
			x, _, err := get()
			if err != nil {
				return err
			}
			if q {
				_, err = o.Write(ggml.QuantizeQ8_0(x))
				return err
			}
			return binary.Write(o, binary.LittleEndian, x)
		})
	}
	tensor := func(name string) func() ([]float32, []int, error) {
		return func() ([]float32, []int, error) { return ws.Get(name) }
	}
	// joined is the rows of the parts one after another
	joined := func(parts ...string) func() ([]float32, []int, error) {
		return func() ([]float32, []int, error) {
			var out []float32
			rows, cols := 0, 0
			for _, p := range parts {
				x, sh, err := ws.Get(p)
				if err != nil {
					return nil, nil, err
				}
				out = append(out, x...)
				rows, cols = rows+sh[0], sh[1]
			}
			return out, []int{rows, cols}, nil
		}
	}
	var names []string
	var gets []func() ([]float32, []int, error)
	put := func(name string, get func() ([]float32, []int, error)) {
		names, gets = append(names, name), append(gets, get)
	}
	for i := range textLayers {
		p := fmt.Sprintf("text.model.layers.%d.", i)
		for _, n := range []string{"input_layernorm", "post_attention_layernorm", "self_attn.q_proj", "self_attn.k_proj",
			"self_attn.v_proj", "self_attn.o_proj", "self_attn.q_norm", "self_attn.k_norm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"} {
			put(p+n+".weight", tensor(p+n+".weight"))
		}
	}
	for _, n := range []string{"dit.x_embedder.weight", "dit.context_embedder.weight", "dit.proj_out.weight"} {
		put(n, tensor(n))
	}
	for i := range c.Doubles {
		p := fmt.Sprintf("dit.transformer_blocks.%d.", i)
		for _, n := range []string{"attn.to_q", "attn.to_k", "attn.to_v", "attn.norm_q", "attn.norm_k", "attn.to_out.0",
			"attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.norm_added_q", "attn.norm_added_k", "attn.to_add_out",
			"ff.linear_in", "ff.linear_out", "ff_context.linear_in", "ff_context.linear_out"} {
			put(p+n+".weight", tensor(p+n+".weight"))
		}
	}
	for i := range c.Singles {
		p := fmt.Sprintf("dit.single_transformer_blocks.%d.attn.", i)
		f := p + "to_qkv_mlp_proj.weight#"
		for _, part := range []string{"q", "k", "v"} {
			put(f+part, tensor(f+part))
		}
		put(f+"mlp", joined(f+"gate", f+"up"))
		put(p+"norm_q.weight", tensor(p+"norm_q.weight"))
		put(p+"norm_k.weight", tensor(p+"norm_k.weight"))
		put(p+"to_out.weight#attn", tensor(p+"to_out.weight#attn"))
		put(p+"to_out.weight#mlp", tensor(p+"to_out.weight#mlp"))
	}
	for i, n := range names {
		if err := add(n, gets[i]); err != nil {
			return err
		}
	}
	return w.Write(out)
}

// Flux2 is FLUX.2 klein's text encoder (Qwen3's layers the DiT reads), context_embedder and DiT
// on ggml's graphs: Text and Ctx by the text encoder's programs (mil.TextGroup, Ctx), Step a
// whole step of the DiT in one graph. The text's and the DiT's graphs each have a scheduler of
// their own, so that neither is built nor its buffers allocated again as the other runs (a graph
// of another shape on the same scheduler cost about 2 s on the HTP).
type Flux2 struct {
	Cfg  Flux2Config
	l    *ggml.Lib
	be   ggml.Backend
	cpu  ggml.Backend
	file *gguf.File
	wctx *ggml.Ctx
	wbuf ggml.Buffer
	w    map[string]ggml.Tensor

	text, dit flux2Slot
	factors   []float32 // the frequency factors of the DiT's rope (RopeMultiFactors)

	Time time.Duration
	// Trace, when set, is told of each call: its graph, time and the scheduler's splits
	Trace func(format string, args ...any)
}

// flux2Slot is a scheduler and the graph last built on it.
type flux2Slot struct {
	sch *ggml.Scheduler
	g   *flux2Graph
}

type flux2Key struct {
	kind                string // text, ctx, dit
	first, count, n, nb int    // the text's layers; the rows; the image stream's rows (dit)
	tokens              int    // the picture's patches (dit)
}

type flux2Graph struct {
	key                flux2Key
	c                  *ggml.Ctx
	g                  ggml.Graph
	x, ctx, mods, mask ggml.Tensor
	pos, factors, y    ggml.Tensor
}

// OpenFlux2 loads a WriteFlux2GGUF file onto be.
func OpenFlux2(l *ggml.Lib, be ggml.Backend, path string) (*Flux2, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	if a := f.String("general.architecture"); a != Flux2Arch {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s is not a %s GGUF (%s)", path, Flux2Arch, a)
	}
	num := func(k string) float64 { v, _ := f.Number(Flux2Arch + "." + k); return v }
	in := func(k string) int { return int(num(k)) }
	c := Flux2Config{Hidden: in("hidden"), Heads: in("heads"), HeadDim: in("head_dim"), MLP: in("mlp"), Latent: in("latent"),
		Context: in("context"), Doubles: in("doubles"), Singles: in("singles"), Theta: num("theta"), Eps: num("eps"),
		TextHidden: in("text.hidden"), TextLayers: in("text.layers"), TextHeads: in("text.heads"), TextKVHeads: in("text.kv_heads"),
		TextHeadDim: in("text.head_dim"), TextMLP: in("text.mlp"), TextTheta: num("text.theta"), TextEps: num("text.eps")}
	for i := range c.Axes {
		c.Axes[i] = in(fmt.Sprintf("axes.%d", i))
	}
	if c.Hidden == 0 || c.HeadDim%2 != 0 || c.Axes[0]+c.Axes[1]+c.Axes[2]+c.Axes[3] != c.HeadDim {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s: axes %v for heads of %d", path, c.Axes, c.HeadDim)
	}
	m := &Flux2{Cfg: c, l: l, be: be, file: f}
	if m.wctx, m.wbuf, m.w, err = loadTensors(l, be, f, f.Names()); err != nil {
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
	for _, s := range []*flux2Slot{&m.text, &m.dit} {
		if s.sch, err = l.NewScheduler([]ggml.Backend{be, m.cpu}, graphNodes); err != nil {
			m.Close()
			return nil, err
		}
	}
	m.factors = flux2Factors(c)
	return m, nil
}

// flux2Factors divide the frequencies of ggml's multi-section rope (pair i of a head at
// theta^(-2i/head_dim)) into FLUX's: pair i of axis a's section at theta^(-2k/axes[a]), k its
// pair in the section.
func flux2Factors(c Flux2Config) []float32 {
	var out []float32
	i := 0
	for _, dim := range c.Axes {
		for k := 0; k < dim/2; k++ {
			ggmlF := math.Pow(c.Theta, -2*float64(i)/float64(c.HeadDim))
			flux := math.Pow(c.Theta, -2*float64(k)/float64(dim))
			out = append(out, float32(ggmlF/flux))
			i++
		}
	}
	return out
}

// Close frees everything.
func (m *Flux2) Close() {
	for _, s := range []*flux2Slot{&m.text, &m.dit} {
		s.drop()
		if s.sch != nil {
			s.sch.Free()
		}
	}
	if m.cpu != 0 {
		m.l.Close(m.cpu)
	}
	if m.wbuf != 0 {
		m.l.FreeBuffer(m.wbuf)
	}
	if m.wctx != nil {
		m.wctx.Free()
	}
	m.file.Close()
}

func (s *flux2Slot) drop() {
	if s.g != nil {
		s.g.c.Free()
		s.g = nil
	}
}

func (m *Flux2) wt(name string) ggml.Tensor {
	t, ok := m.w[name]
	if !ok {
		panic("ggmldec: no weight " + name)
	}
	return t
}

// graph is the graph of key on the slot, built by build unless it is the slot's last one.
func (m *Flux2) graph(s *flux2Slot, key flux2Key, build func(g *flux2Graph) ggml.Tensor) (*flux2Graph, error) {
	if s.g != nil && s.g.key == key {
		return s.g, nil
	}
	s.drop()
	c, err := m.l.NewCtx(16384, graphNodes)
	if err != nil {
		return nil, err
	}
	g := &flux2Graph{key: key, c: c, g: c.Graph(graphNodes)}
	g.y = c.Output(c.Cont(build(g)))
	c.Expand(g.g, g.y)
	if err := s.sch.Alloc(g.g); err != nil {
		c.Free()
		return nil, err
	}
	s.g = g
	return g, nil
}

func (m *Flux2) compute(s *flux2Slot) ([]float32, error) {
	g := s.g
	t0 := time.Now()
	if err := s.sch.Compute(g.g); err != nil {
		return nil, err
	}
	if m.Trace != nil {
		m.Trace("ggml %s over %d rows: %.3f s, %d splits", g.key.kind, g.key.n, time.Since(t0).Seconds(), s.sch.Splits())
	}
	out := make([]float32, g.y.Ne[0]*g.y.Ne[1])
	ggml.Get(m.l, g.y, out)
	return out, nil
}

// Text is Qwen3's layers first..first+count-1 (mil.TextGroup) over x, the rows' residual stream
// divided by Flux2TextScale (rows x TextHidden), with kbias a key's bias (0 for the prompt's, -10000 for the pads'): the
// prompt's rows attend causally, the pads to the prompt's keys alone. Output the residual stream
// after them, divided by it.
func (m *Flux2) Text(first, count int, x, kbias []float32) ([]float32, error) {
	t0 := time.Now()
	cfg := m.Cfg
	th := cfg.TextHidden
	n := len(kbias)
	if len(x) != n*th {
		return nil, fmt.Errorf("ggmldec: %d values for %d rows of %d", len(x), n, th)
	}
	g, err := m.graph(&m.text, flux2Key{kind: "text", first: first, count: count, n: n}, func(g *flux2Graph) ggml.Tensor {
		return m.buildText(g, first, count, n)
	})
	if err != nil {
		return nil, err
	}
	mask := textMask(kbias)
	pos := make([]int32, n)
	for i := range pos {
		pos[i] = int32(i)
	}
	ggml.Set(m.l, g.x, x)
	ggml.Set(m.l, g.mask, mask)
	ggml.Set(m.l, g.pos, pos)
	out, err := m.compute(&m.text)
	m.Time += time.Since(t0)
	return out, err
}

func (m *Flux2) buildText(g *flux2Graph, first, count, rows int) ggml.Tensor {
	cfg, c := m.Cfg, g.c
	n := int64(rows)
	g.x = c.Input(c.New2D(ggml.F32, int64(cfg.TextHidden), n))
	g.mask = c.Input(c.New2D(ggml.F16, n, n))
	g.pos = c.Input(c.New1D(ggml.I32, n))
	q := qwenText{prefix: "text.model.layers.%d.", headDim: cfg.TextHeadDim, heads: cfg.TextHeads, kvHeads: cfg.TextKVHeads,
		theta: cfg.TextTheta, eps: cfg.TextEps, scale: Flux2TextScale}
	return qwenLayers(c, m.wt, q, g.x, g.mask, g.pos, first, count, n)
}

// qwenText is the shape of Qwen3's layers a picture model's text encoder runs (FLUX.2 klein's
// Qwen3-4B, FLUX.3 klein's Qwen3-VL's language model).
type qwenText struct {
	prefix                  string // a layer's names, with its index's %d
	headDim, heads, kvHeads int
	theta, eps              float64
	// scale divides the residual stream (Flux2TextScale): the projections into it take their
	// inputs divided by it
	scale float32
}

// qwenLayers is Qwen3's layers first..first+count-1 over x (hidden, n), the residual stream divided
// by q.scale, with mask (the keys' biases, F16 n x n) and pos (each row's position, NeoX rope);
// out the residual stream after them (no final norm).
func qwenLayers(c *ggml.Ctx, wt func(string) ggml.Tensor, q qwenText, x, mask, pos ggml.Tensor, first, count int, n int64) ggml.Tensor {
	hd, nh, nkv := int64(q.headDim), int64(q.heads), int64(q.kvHeads)
	eps := float32(q.eps)
	rope := ggml.Rope{Dims: q.headDim, Mode: ggml.RopeNeoX, FreqBase: float32(q.theta), FreqScale: 1, AttnFactor: 1}
	for il := first; il < first+count; il++ {
		p := fmt.Sprintf(q.prefix, il)
		w := func(name string) ggml.Tensor { return wt(p + name + ".weight") }
		h := c.Mul(c.RMSNorm(x, eps), w("input_layernorm"))
		proj := func(name string, heads int64, norm string) ggml.Tensor {
			y := c.Reshape3D(c.MulMat(w("self_attn."+name), h), hd, heads, n)
			if norm != "" {
				y = c.RopeExt(c.Mul(c.RMSNorm(y, eps), w("self_attn."+norm)), pos, nil, &rope)
			}
			return y
		}
		qq, k, v := proj("q_proj", nh, "q_norm"), proj("k_proj", nkv, "k_norm"), proj("v_proj", nkv, "")
		perm := func(t ggml.Tensor) ggml.Tensor { return c.Permute(t, 0, 2, 1, 3) }
		o := c.FlashAttn(perm(qq), perm(c.Cast(k, ggml.F16)), perm(c.Cast(v, ggml.F16)), mask, float32(1/math.Sqrt(float64(hd))))
		x = c.Add(x, c.MulMat(w("self_attn.o_proj"), c.Scale(c.Reshape2D(o, hd*nh, n), 1/q.scale)))
		h = c.Mul(c.RMSNorm(x, eps), w("post_attention_layernorm"))
		x = c.Add(x, c.MulMat(w("mlp.down_proj"), c.Scale(c.SwiGLU(c.MulMat(w("mlp.gate_proj"), h), c.MulMat(w("mlp.up_proj"), h)), 1/q.scale)))
	}
	return x
}

// textMask is the text's keys' biases for flash attention (F16, rows x rows): the prompt's rows
// attend causally, every row to no pad (kbias: 0 for a prompt's key, -10000 for a pad's).
func textMask(kbias []float32) []uint16 {
	n := len(kbias)
	mask := make([]uint16, n*n)
	ninf := ggml.F32ToF16(float32(math.Inf(-1)))
	for q := range n {
		for k := range n {
			v := ninf
			if k <= q {
				v = ggml.F32ToF16(kbias[k])
			}
			mask[q*n+k] = v
		}
	}
	return mask
}

// Ctx is context_embedder of the text's rows: x (rows x Context, the taps' hidden states side by
// side, divided by Flux2TextScale), out rows x Hidden divided by Flux2DitScale.
func (m *Flux2) Ctx(x []float32) ([]float32, error) {
	t0 := time.Now()
	cfg := m.Cfg
	if len(x)%cfg.Context != 0 {
		return nil, fmt.Errorf("ggmldec: %d values in rows of %d", len(x), cfg.Context)
	}
	n := len(x) / cfg.Context
	g, err := m.graph(&m.text, flux2Key{kind: "ctx", n: n}, func(g *flux2Graph) ggml.Tensor {
		g.x = g.c.Input(g.c.New2D(ggml.F32, int64(cfg.Context), int64(n)))
		return g.c.MulMat(m.wt("dit.context_embedder.weight"), g.c.Scale(g.x, float32(Flux2TextScale)/Flux2DitScale))
	})
	if err != nil {
		return nil, err
	}
	ggml.Set(m.l, g.x, x)
	out, err := m.compute(&m.text)
	m.Time += time.Since(t0)
	return out, err
}

// Flux2Rows are a DiT call's rows: the image stream's (the picture's patches, then the
// references') and the text's, each with its four rope positions (mil.RopeValues').
type Flux2Rows struct {
	Image, Text int
	// Pos are each row's positions (image rows first), [row][axis]
	Pos [][4]int32
}

// posInput is the multi-section rope's positions: axis-major, a row each.
func (r Flux2Rows) posInput() []int32 {
	n := len(r.Pos)
	out := make([]int32, 4*n)
	for i, p := range r.Pos {
		for a := range 4 {
			out[a*n+i] = p[a]
		}
	}
	return out
}

// Flux2TextScale and Flux2DitScale divide the text encoder's and the DiT's residual streams in
// the graphs (mil.TextScale and DitScale): the HTP's products and sums are bound by fp16's range,
// which FLUX.2's residual streams pass (65504, then inf, by its seventh block at some steps; then
// NaN), as Qwen3's attention sinks near it. The projections into them take their inputs divided
// by it; the norms do not see it.
const (
	Flux2TextScale = 8
	Flux2DitScale  = 32
)

// Flux2ModRows are the modulation rows (Hidden each) Step takes, the step's: the double blocks'
// image stream's shift, 1 + scale and gate of the attention, then of the MLP, then their text
// stream's (12); the single blocks' shift, 1 + scale and gate (3); norm_out's 1 + scale and shift.
const Flux2ModRows = 17

// Step is the DiT's velocity of the picture's patches (tokens x Latent, the first of the image
// stream's) from x, the image stream's patches (rows.Image x Latent), and ctx, Ctx's rows
// (rows.Text x Hidden, divided by Flux2DitScale), under mods (Flux2ModRows rows).
func (m *Flux2) Step(rows Flux2Rows, x, ctx, mods []float32, tokens int) ([]float32, error) {
	t0 := time.Now()
	cfg := m.Cfg
	E, N, T := cfg.Hidden, rows.Image, rows.Text
	switch {
	case len(mods) != Flux2ModRows*E || len(rows.Pos) != N+T:
		return nil, fmt.Errorf("ggmldec: %d modulation values, %d positions for %d rows", len(mods), len(rows.Pos), N+T)
	case len(x) != N*cfg.Latent || len(ctx) != T*E || tokens <= 0 || tokens > N:
		return nil, fmt.Errorf("ggmldec: %d patch values and %d of text for %d and %d rows (%d patches out)", len(x), len(ctx), N, T, tokens)
	}
	g, err := m.graph(&m.dit, flux2Key{kind: "dit", n: N + T, nb: N, tokens: tokens}, func(g *flux2Graph) ggml.Tensor {
		return m.buildDit(g, N, T, tokens)
	})
	if err != nil {
		return nil, err
	}
	ggml.Set(m.l, g.x, x)
	ggml.Set(m.l, g.ctx, ctx)
	ggml.Set(m.l, g.mods, mods)
	ggml.Set(m.l, g.pos, rows.posInput())
	ggml.Set(m.l, g.factors, m.factors)
	out, err := m.compute(&m.dit)
	m.Time += time.Since(t0)
	return out, err
}

// mod is modulation row r, (Hidden, 1).
func (m *Flux2) mod(g *flux2Graph, r int) ggml.Tensor {
	return g.c.View2D(g.mods, g.mods.Ne[0], 1, g.mods.Nb[1], uintptr(r)*g.mods.Nb[1])
}

// modulate is the norm of x (no weight) times the row scale1 (1 + scale), plus the row shift.
func (m *Flux2) modulate(g *flux2Graph, x ggml.Tensor, shift, scale1 int) ggml.Tensor {
	c := g.c
	return c.Add(c.Mul(m.norm(g, x), m.mod(g, scale1)), m.mod(g, shift))
}

// norm is the norm of x without a weight.
func (m *Flux2) norm(g *flux2Graph, x ggml.Tensor) ggml.Tensor {
	return g.c.Norm(x, float32(m.Cfg.Eps))
}

// head is a projection of h into heads (head_dim, heads, rows), its norm's weight when norm is
// given.
func (m *Flux2) head(g *flux2Graph, w string, h ggml.Tensor, norm string) ggml.Tensor {
	c, cfg := g.c, m.Cfg
	y := c.Reshape3D(c.MulMat(m.wt(w), h), int64(cfg.HeadDim), int64(cfg.Heads), h.Ne[1])
	if norm != "" {
		y = c.Mul(c.RMSNorm(y, float32(cfg.Eps)), m.wt(norm))
	}
	return y
}

// attend is the attention over all the rows of q, k, v (head_dim, heads, rows), q and k turned by
// the rows' positions first: (Hidden, rows).
func (m *Flux2) attend(g *flux2Graph, q, k, v ggml.Tensor) ggml.Tensor {
	c, cfg := g.c, m.Cfg
	var sec [4]int32
	for i, a := range cfg.Axes {
		sec[i] = int32(a / 2)
	}
	rope := ggml.Rope{Dims: cfg.HeadDim, Sections: sec, Mode: ggml.RopeMRoPE, FreqBase: float32(cfg.Theta), FreqScale: 1, AttnFactor: 1}
	q = c.RopeMultiFactors(q, g.pos, g.factors, &rope)
	k = c.RopeMultiFactors(k, g.pos, g.factors, &rope)
	perm := func(t ggml.Tensor) ggml.Tensor { return c.Permute(t, 0, 2, 1, 3) }
	o := c.FlashAttn(perm(q), perm(c.Cast(k, ggml.F16)), perm(c.Cast(v, ggml.F16)), nil, float32(1/math.Sqrt(float64(cfg.HeadDim))))
	return c.Reshape2D(o, int64(cfg.Hidden), q.Ne[2])
}

// buildDit is a step's graph: the patches embedded beside the text's rows, the double blocks over
// the two streams, the single blocks over them together, norm_out and proj_out of the picture's
// patches.
func (m *Flux2) buildDit(g *flux2Graph, N, T, tokens int) ggml.Tensor {
	cfg, c := m.Cfg, g.c
	E := int64(cfg.Hidden)
	n, t := int64(N), int64(T)
	g.mods = c.Input(c.New2D(ggml.F32, E, Flux2ModRows))
	g.pos = c.Input(c.New1D(ggml.I32, 4*(n+t)))
	g.factors = c.Input(c.New1D(ggml.F32, int64(len(m.factors))))
	g.x = c.Input(c.New2D(ggml.F32, int64(cfg.Latent), n))
	g.ctx = c.Input(c.New2D(ggml.F32, E, t))
	down := func(t ggml.Tensor) ggml.Tensor { return c.Scale(t, 1.0/Flux2DitScale) }
	xi, xt := c.MulMat(m.wt("dit.x_embedder.weight"), down(g.x)), g.ctx
	type stream struct {
		q, k, v, qn, kn, o, in, out string
		mod                         int
	}
	for i := range cfg.Doubles {
		p := fmt.Sprintf("dit.transformer_blocks.%d.", i)
		ss := []stream{
			{p + "attn.to_q.weight", p + "attn.to_k.weight", p + "attn.to_v.weight", p + "attn.norm_q.weight", p + "attn.norm_k.weight",
				p + "attn.to_out.0.weight", p + "ff.linear_in.weight", p + "ff.linear_out.weight", 0},
			{p + "attn.add_q_proj.weight", p + "attn.add_k_proj.weight", p + "attn.add_v_proj.weight", p + "attn.norm_added_q.weight",
				p + "attn.norm_added_k.weight", p + "attn.to_add_out.weight", p + "ff_context.linear_in.weight", p + "ff_context.linear_out.weight", 6},
		}
		xs := []ggml.Tensor{xi, xt}
		var qs, ks, vs [2]ggml.Tensor
		for j, s := range ss {
			h := m.modulate(g, xs[j], s.mod, s.mod+1)
			qs[j], ks[j], vs[j] = m.head(g, s.q, h, s.qn), m.head(g, s.k, h, s.kn), m.head(g, s.v, h, "")
		}
		o := m.attend(g, c.Concat(qs[0], qs[1], 2), c.Concat(ks[0], ks[1], 2), c.Concat(vs[0], vs[1], 2))
		os := []ggml.Tensor{c.View2D(o, E, n, o.Nb[1], 0), c.View2D(o, E, t, o.Nb[1], uintptr(n)*o.Nb[1])}
		for j, s := range ss {
			y := c.Add(xs[j], c.Mul(c.MulMat(m.wt(s.o), down(os[j])), m.mod(g, s.mod+2)))
			h := m.modulate(g, y, s.mod+3, s.mod+4)
			xs[j] = c.Add(y, c.Mul(c.MulMat(m.wt(s.out), down(c.SwiGLUHalves(c.MulMat(m.wt(s.in), h)))), m.mod(g, s.mod+5)))
		}
		xi, xt = xs[0], xs[1]
	}
	x := c.Concat(xi, xt, 1)
	for i := range cfg.Singles {
		p := fmt.Sprintf("dit.single_transformer_blocks.%d.attn.", i)
		f := p + "to_qkv_mlp_proj.weight."
		h := m.modulate(g, x, 12, 13)
		o := m.attend(g, m.head(g, f+"q", h, p+"norm_q.weight"), m.head(g, f+"k", h, p+"norm_k.weight"), m.head(g, f+"v", h, ""))
		mlp := c.SwiGLUHalves(c.MulMat(m.wt(f+"mlp"), h))
		y := c.Add(c.MulMat(m.wt(p+"to_out.weight.attn"), down(o)), c.MulMat(m.wt(p+"to_out.weight.mlp"), down(mlp)))
		x = c.Add(x, c.Mul(y, m.mod(g, 14)))
	}
	h := c.View2D(x, E, int64(tokens), x.Nb[1], 0)
	h = c.Add(c.Mul(m.norm(g, h), m.mod(g, 15)), m.mod(g, 16))
	return c.MulMat(m.wt("dit.proj_out.weight"), h)
}
