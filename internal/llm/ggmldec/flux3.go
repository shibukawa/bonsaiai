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
	"github.com/shibukawa/bonsaiai/internal/imagegen/flux3klein/mil"
)

// Flux3Arch is the GGUF architecture of FLUX.3 klein's text encoder and DiT (WriteFlux3GGUF).
const Flux3Arch = "flux3klein"

// The residual streams' divisors in the graphs (flux3klein's mil): the HTP's products and sums are
// bound by fp16's range. Qwen3-VL's stream by Flux3TextScale; the DiT's image stream by
// Flux3DitScale, its text stream by Flux3TextStreamScale (it reaches 9.7e6 in the last single
// blocks).
const (
	Flux3TextScale       = 8
	Flux3DitScale        = 32
	Flux3TextStreamScale = 1024
)

// Flux3ModRows are a step's modulation rows (Hidden each, the scales as 1 + scale): the text mode
// blocks' shift, scale and gate, the image mode blocks', the single blocks' text and image ones,
// norm_out's scale and shift (mil.ModRows).
const Flux3ModRows = 14

// Flux3Config is FLUX.3 klein's shapes, from the GGUF's metadata.
type Flux3Config struct {
	Hidden, Heads, HeadDim, MLP, Latent, Context, Modes, Singles int
	Axes                                                         [4]int
	Theta, Eps                                                   float64
	// Qwen3-VL's language model up to the DiT's last tap
	TextHidden, TextLayers, TextHeads, TextKVHeads, TextHeadDim int
	TextTheta, TextEps                                          float64
}

// WriteFlux3GGUF writes FLUX.3 klein's Qwen3-VL language model up to the DiT's last tap (text.*)
// and its DiT (dit.*) from the Diffusers repository at root as a GGUF at out: the matrices in
// Q8_0, the norms in F32, the names mil.Weights' (the query and key rows and their norms in
// RopePerm's order; a block's ff.linear_in whole, its gate rows first).
func WriteFlux3GGUF(root, out string) error {
	c, err := mil.ReadDit(root, 1024, 1024, mil.TextPad)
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
	w.KV("general.architecture", Flux3Arch)
	kv := func(k string, v any) { w.KV(Flux3Arch+"."+k, v) }
	for k, v := range map[string]int{"hidden": c.Hidden, "heads": c.Heads, "head_dim": c.HeadDim, "mlp": c.MLP, "latent": c.Latent,
		"context": c.Context, "modes": c.Modes, "singles": c.Singles, "text.hidden": t.Hidden, "text.layers": textLayers,
		"text.heads": t.Heads, "text.kv_heads": t.KVHeads, "text.head_dim": t.HeadDim} {
		kv(k, uint32(v))
	}
	for i, a := range c.Axes {
		kv(fmt.Sprintf("axes.%d", i), uint32(a))
	}
	kv("theta", float32(c.Theta))
	kv("eps", float32(c.Eps))
	kv("text.theta", float32(t.Theta))
	kv("text.eps", float32(t.Eps))
	var names []string
	for i := range textLayers {
		p := fmt.Sprintf("text.model.language_model.layers.%d.", i)
		for _, n := range []string{"input_layernorm", "post_attention_layernorm", "self_attn.q_proj", "self_attn.k_proj",
			"self_attn.v_proj", "self_attn.o_proj", "self_attn.q_norm", "self_attn.k_norm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"} {
			names = append(names, p+n+".weight")
		}
	}
	names = append(names, "dit.x_embedders.image.weight", "dit.context_embedder.weight", "dit.proj_out.weight")
	block := func(p string) {
		for _, n := range []string{"attn.to_q", "attn.to_k", "attn.to_v", "attn.norm_q", "attn.norm_k", "attn.to_out.0", "ff.linear_in", "ff.linear_out"} {
			names = append(names, p+n+".weight")
		}
	}
	for i := range c.Modes {
		block(fmt.Sprintf("dit.txt_mode_blocks.%d.", i))
		block(fmt.Sprintf("dit.mode_blocks.image.%d.", i))
	}
	for i := range c.Singles {
		block(fmt.Sprintf("dit.single_transformer_blocks.%d.", i))
	}
	for _, name := range names {
		_, shape, err := ws.Get(name)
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
		name := name
		if err := w.Tensor(strings.ReplaceAll(name, "#", "."), shape, typ, gguf.Size(typ, n), func(o io.Writer) error {
			x, _, err := ws.Get(name)
			if err != nil {
				return err
			}
			if q {
				_, err = o.Write(ggml.QuantizeQ8_0(x))
				return err
			}
			return binary.Write(o, binary.LittleEndian, x)
		}); err != nil {
			return err
		}
	}
	return w.Write(out)
}

// Flux3 is FLUX.3 klein's text encoder (Qwen3-VL's language model up to the last tap),
// context_embedder and DiT on ggml's graphs: Text and Ctx by the text encoder's programs, Step a
// whole step of the DiT (the mode blocks of each stream, the single blocks, norm_out and
// proj_out) in one graph, each kind on a scheduler of its own (flux2Slot).
type Flux3 struct {
	Cfg  Flux3Config
	l    *ggml.Lib
	be   ggml.Backend
	cpu  ggml.Backend
	file *gguf.File
	wctx *ggml.Ctx
	wbuf ggml.Buffer
	w    map[string]ggml.Tensor

	text, dit  flux2Slot
	posT, posI ggml.Tensor // the DiT graph's text and image positions (Step), beside g.pos (joint)
	factors    []float32
	Time       time.Duration
	Trace      func(format string, args ...any)
}

// OpenFlux3 loads a WriteFlux3GGUF file onto be.
func OpenFlux3(l *ggml.Lib, be ggml.Backend, path string) (*Flux3, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	if a := f.String("general.architecture"); a != Flux3Arch {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s is not a %s GGUF (%s)", path, Flux3Arch, a)
	}
	num := func(k string) float64 { v, _ := f.Number(Flux3Arch + "." + k); return v }
	in := func(k string) int { return int(num(k)) }
	c := Flux3Config{Hidden: in("hidden"), Heads: in("heads"), HeadDim: in("head_dim"), MLP: in("mlp"), Latent: in("latent"),
		Context: in("context"), Modes: in("modes"), Singles: in("singles"), Theta: num("theta"), Eps: num("eps"),
		TextHidden: in("text.hidden"), TextLayers: in("text.layers"), TextHeads: in("text.heads"), TextKVHeads: in("text.kv_heads"),
		TextHeadDim: in("text.head_dim"), TextTheta: num("text.theta"), TextEps: num("text.eps")}
	for i := range c.Axes {
		c.Axes[i] = in(fmt.Sprintf("axes.%d", i))
	}
	if c.Hidden == 0 || c.Axes[0]+c.Axes[1]+c.Axes[2]+c.Axes[3] != c.HeadDim {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s: axes %v for heads of %d", path, c.Axes, c.HeadDim)
	}
	m := &Flux3{Cfg: c, l: l, be: be, file: f}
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
	// the image's positions are the patches' row and column halved (mil.ImageRopeScale): given
	// whole, their axes' frequencies halved
	fc := Flux2Config{HeadDim: c.HeadDim, Axes: c.Axes, Theta: c.Theta}
	m.factors = flux2Factors(fc)
	i := 0
	for a, dim := range c.Axes {
		for range dim / 2 {
			if a == 1 || a == 2 {
				m.factors[i] /= float32(mil.ImageRopeScale)
			}
			i++
		}
	}
	return m, nil
}

// Close frees everything.
func (m *Flux3) Close() {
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

func (m *Flux3) wt(name string) ggml.Tensor {
	t, ok := m.w[name]
	if !ok {
		panic("ggmldec: no weight " + name)
	}
	return t
}

func (m *Flux3) graph(s *flux2Slot, key flux2Key, build func(g *flux2Graph) ggml.Tensor) (*flux2Graph, error) {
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

func (m *Flux3) compute(s *flux2Slot) ([]float32, error) {
	t0 := time.Now()
	if err := s.sch.Compute(s.g.g); err != nil {
		return nil, err
	}
	if m.Trace != nil {
		m.Trace("ggml %s over %d rows: %.3f s, %d splits", s.g.key.kind, s.g.key.n, time.Since(t0).Seconds(), s.sch.Splits())
	}
	out := make([]float32, s.g.y.Ne[0]*s.g.y.Ne[1])
	ggml.Get(m.l, s.g.y, out)
	return out, nil
}

// Text is Qwen3-VL's layers first..first+count-1 over x, the rows' residual stream divided by
// Flux3TextScale (rows x TextHidden), with kbias a key's bias (0 for the prompt's, the first rows,
// -10000 for the pads'): the prompt's rows at positions 0.., the pads at 1 (mil.TextPositions).
// Output the residual stream after them, divided by it.
func (m *Flux3) Text(first, count int, x, kbias []float32) ([]float32, error) {
	t0 := time.Now()
	cfg := m.Cfg
	n := len(kbias)
	if len(x) != n*cfg.TextHidden {
		return nil, fmt.Errorf("ggmldec: %d values for %d rows of %d", len(x), n, cfg.TextHidden)
	}
	g, err := m.graph(&m.text, flux2Key{kind: "text", first: first, count: count, n: n}, func(g *flux2Graph) ggml.Tensor {
		c := g.c
		r := int64(n)
		g.x = c.Input(c.New2D(ggml.F32, int64(cfg.TextHidden), r))
		g.mask = c.Input(c.New2D(ggml.F16, r, r))
		g.pos = c.Input(c.New1D(ggml.I32, r))
		q := qwenText{prefix: "text.model.language_model.layers.%d.", headDim: cfg.TextHeadDim, heads: cfg.TextHeads,
			kvHeads: cfg.TextKVHeads, theta: cfg.TextTheta, eps: cfg.TextEps, scale: Flux3TextScale}
		return qwenLayers(c, m.wt, q, g.x, g.mask, g.pos, first, count, r)
	})
	if err != nil {
		return nil, err
	}
	prompt := 0
	for _, b := range kbias {
		if b == 0 {
			prompt++
		}
	}
	pos := make([]int32, n)
	for i := range pos {
		pos[i] = 1
		if i < prompt {
			pos[i] = int32(i)
		}
	}
	ggml.Set(m.l, g.x, x)
	ggml.Set(m.l, g.mask, textMask(kbias))
	ggml.Set(m.l, g.pos, pos)
	out, err := m.compute(&m.text)
	m.Time += time.Since(t0)
	return out, err
}

// Ctx is context_embedder of the text's rows: x0 and x1 (rows x Context/2 each, the first four
// taps' hidden states side by side and the last four's, divided by Flux3TextScale), out rows x
// Hidden divided by Flux3TextStreamScale.
func (m *Flux3) Ctx(x0, x1 []float32) ([]float32, error) {
	t0 := time.Now()
	cfg := m.Cfg
	half := cfg.Context / 2
	if len(x0)%half != 0 || len(x1) != len(x0) {
		return nil, fmt.Errorf("ggmldec: %d and %d values in rows of %d", len(x0), len(x1), half)
	}
	n := len(x0) / half
	g, err := m.graph(&m.text, flux2Key{kind: "ctx", n: n}, func(g *flux2Graph) ggml.Tensor {
		c := g.c
		g.x = c.Input(c.New2D(ggml.F32, int64(half), int64(n)))
		g.ctx = c.Input(c.New2D(ggml.F32, int64(half), int64(n)))
		return c.MulMat(m.wt("dit.context_embedder.weight"), c.Scale(c.Concat(g.x, g.ctx, 0), float32(Flux3TextScale)/Flux3TextStreamScale))
	})
	if err != nil {
		return nil, err
	}
	ggml.Set(m.l, g.x, x0)
	ggml.Set(m.l, g.ctx, x1)
	out, err := m.compute(&m.text)
	m.Time += time.Since(t0)
	return out, err
}

// Step is the DiT's velocity of the picture's patches (gh x gw rows of Latent, row major) under
// the text's stream txt (textRows x Hidden: Ctx's, divided by Flux3TextStreamScale) and mods
// (Flux3ModRows rows, the scales as 1 + scale): gh x gw rows of Latent.
func (m *Flux3) Step(gh, gw int, txt, patches, mods []float32) ([]float32, error) {
	t0 := time.Now()
	cfg := m.Cfg
	E, N := cfg.Hidden, gh*gw
	L := len(txt) / E
	if len(txt) != L*E || len(patches) != N*cfg.Latent || len(mods) != Flux3ModRows*E {
		return nil, fmt.Errorf("ggmldec: %d text values, %d patch values, %d modulation values for %dx%d", len(txt), len(patches), len(mods), gh, gw)
	}
	g, err := m.graph(&m.dit, flux2Key{kind: "dit", n: L + N, nb: gw, tokens: N}, func(g *flux2Graph) ggml.Tensor {
		return m.buildDit(g, L, N)
	})
	if err != nil {
		return nil, err
	}
	// positions: the text's rows (0, 0, 0, i), the image's (0, row, column, 0) (halved by the
	// factors)
	text := make([]int32, 4*L)
	for i := range L {
		text[3*L+i] = int32(i)
	}
	img := make([]int32, 4*N)
	for r := range N {
		img[N+r], img[2*N+r] = int32(r/gw), int32(r%gw)
	}
	joint := make([]int32, 4*(L+N))
	for a := range 4 {
		copy(joint[a*(L+N):], text[a*L:(a+1)*L])
		copy(joint[a*(L+N)+L:], img[a*N:(a+1)*N])
	}
	ggml.Set(m.l, g.ctx, txt)
	ggml.Set(m.l, g.x, patches)
	ggml.Set(m.l, g.mods, mods)
	ggml.Set(m.l, m.posT, text)
	ggml.Set(m.l, m.posI, img)
	ggml.Set(m.l, g.pos, joint)
	ggml.Set(m.l, g.factors, m.factors)
	out, err := m.compute(&m.dit)
	m.Time += time.Since(t0)
	return out, err
}

func (m *Flux3) buildDit(g *flux2Graph, L, N int) ggml.Tensor {
	cfg, c := m.Cfg, g.c
	E, D, H := int64(cfg.Hidden), int64(cfg.HeadDim), int64(cfg.Heads)
	l, n := int64(L), int64(N)
	g.ctx = c.Input(c.New2D(ggml.F32, E, l))
	g.x = c.Input(c.New2D(ggml.F32, int64(cfg.Latent), n))
	g.mods = c.Input(c.New2D(ggml.F32, E, Flux3ModRows))
	m.posT = c.Input(c.New1D(ggml.I32, 4*l))
	m.posI = c.Input(c.New1D(ggml.I32, 4*n))
	g.pos = c.Input(c.New1D(ggml.I32, 4*(l+n)))
	g.factors = c.Input(c.New1D(ggml.F32, int64(len(m.factors))))
	mod := func(r int) ggml.Tensor { return c.View2D(g.mods, E, 1, g.mods.Nb[1], uintptr(r)*g.mods.Nb[1]) }
	modulate := func(x ggml.Tensor, shift, scale1 int) ggml.Tensor {
		return c.Add(c.Mul(c.Norm(x, float32(cfg.Eps)), mod(scale1)), mod(shift))
	}
	var sec [4]int32
	for i, a := range cfg.Axes {
		sec[i] = int32(a / 2)
	}
	rope := ggml.Rope{Dims: cfg.HeadDim, Sections: sec, Mode: ggml.RopeMRoPE, FreqBase: float32(cfg.Theta), FreqScale: 1, AttnFactor: 1}
	perm := func(t ggml.Tensor) ggml.Tensor { return c.Permute(t, 0, 2, 1, 3) }
	rows := func(t ggml.Tensor, lo, k int64) ggml.Tensor {
		return c.View2D(t, t.Ne[0], k, t.Nb[1], uintptr(lo)*t.Nb[1])
	}
	// attend is a block's attention over h's rows at positions pos: (Hidden, rows)
	attend := func(p string, h, pos ggml.Tensor) ggml.Tensor {
		r := h.Ne[1]
		head := func(w, norm string) ggml.Tensor {
			y := c.Reshape3D(c.MulMat(m.wt(p+w+".weight"), h), D, H, r)
			if norm != "" {
				y = c.RopeMultiFactors(c.Mul(c.RMSNorm(y, float32(cfg.Eps)), m.wt(p+norm+".weight")), pos, g.factors, &rope)
			}
			return y
		}
		q, k, v := head("attn.to_q", "attn.norm_q"), head("attn.to_k", "attn.norm_k"), head("attn.to_v", "")
		o := c.FlashAttn(perm(q), perm(c.Cast(k, ggml.F16)), perm(c.Cast(v, ggml.F16)), nil, float32(1/math.Sqrt(float64(D))))
		return c.Reshape2D(o, E, r)
	}
	// out is a block's attention output o and feedforward f (of the modulated rows h) into a
	// stream held divided by s: their projections of o / s and f / s, summed
	ff := func(p string, h ggml.Tensor) ggml.Tensor {
		return c.SwiGLUHalves(c.MulMat(m.wt(p+"ff.linear_in.weight"), h))
	}
	out := func(p string, o, f ggml.Tensor, s float32) ggml.Tensor {
		return c.Add(c.MulMat(m.wt(p+"attn.to_out.0.weight"), c.Scale(o, 1/s)), c.MulMat(m.wt(p+"ff.linear_out.weight"), c.Scale(f, 1/s)))
	}
	mode := func(p string, x ggml.Tensor, r int, pos ggml.Tensor, s float32) ggml.Tensor {
		h := modulate(x, r, r+1)
		return c.Add(x, c.Mul(out(p, attend(p, h, pos), ff(p, h), s), mod(r+2)))
	}
	xt := g.ctx
	xi := c.MulMat(m.wt("dit.x_embedders.image.weight"), c.Scale(g.x, 1.0/Flux3DitScale))
	for i := range cfg.Modes {
		xt = mode(fmt.Sprintf("dit.txt_mode_blocks.%d.", i), xt, mil.ModTextEarly, m.posT, Flux3TextStreamScale)
	}
	for i := range cfg.Modes {
		xi = mode(fmt.Sprintf("dit.mode_blocks.image.%d.", i), xi, mil.ModImageEarly, m.posI, Flux3DitScale)
	}
	for i := range cfg.Singles {
		p := fmt.Sprintf("dit.single_transformer_blocks.%d.", i)
		h := c.Concat(modulate(xt, mil.ModTextSingle, mil.ModTextSingle+1), modulate(xi, mil.ModImageSingle, mil.ModImageSingle+1), 1)
		o, f := attend(p, h, g.pos), ff(p, h)
		xt = c.Add(xt, c.Mul(out(p, rows(o, 0, l), rows(f, 0, l), Flux3TextStreamScale), mod(mil.ModTextSingle+2)))
		xi = c.Add(xi, c.Mul(out(p, rows(o, l, n), rows(f, l, n), Flux3DitScale), mod(mil.ModImageSingle+2)))
	}
	h := modulate(xi, mil.ModOut+1, mil.ModOut)
	return c.MulMat(m.wt("dit.proj_out.weight"), h)
}
