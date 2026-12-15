package ggmldec

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// WanArch is the GGUF architecture of MOSS-SoundEffect's DiT (a Wan 1.3B over the audio
// latents' frames, WriteWanGGUF).
const WanArch = "wan-audio"

// The DiT's shape (internal/sfx's).
const (
	wanDim     = 1536
	wanLayers  = 30
	wanHeads   = 12
	wanHeadDim = 128
	wanFFN     = 8960
	// WanLatent is a frame's latent (the DAC VAE's 128 channels).
	WanLatent = 128
	// WanTextRows and WanModRows are the context's rows (the text embedding, sfx.Context's) and
	// the modulation rows a step takes (sfx.Timing.Mod of every block and the head).
	WanTextRows = 512
	WanModRows  = 6*wanLayers + 2
	// WanDitScale divides the residual stream (sfx.DitScale, the host's gates carrying it).
	WanDitScale = 4
	// wanVScale divides the attentions' values before they are made fp16, the output projection's
	// result multiplied back (the HTP's products are bound by fp16's range).
	wanVScale = 64
	wanEps    = 1e-6
)

// WriteWanGGUF writes MOSS-SoundEffect's DiT (transformer/) and text encoder (text_encoder/:
// Qwen3-1.7B's layers, as text.model.layers...) from its repository at root as a GGUF at out: the
// matrices in Q8_0 (the patch embedding's 1 x 1 convolution as a matrix), the rest in F32. The
// self-attention's query and key rows (and their biases and norms' weights) are reordered a head
// at a time so that Wan's rotated pairs (2j, 2j + 1) are NeoX's (j, j + 64). The text embedding
// (sfx.Context), the time embedding, Qwen3's token table and final norm stay their program's and
// the host's.
func WriteWanGGUF(root, out string) error {
	var paths []string
	for _, d := range []string{"transformer", "text_encoder"} {
		ps, err := filepath.Glob(filepath.Join(root, d, "*.safetensors"))
		if err != nil || len(ps) == 0 {
			return fmt.Errorf("ggmldec: no safetensors in %s", filepath.Join(root, d))
		}
		paths = append(paths, ps...)
	}
	sort.Strings(paths)
	var files []*safetensors.File
	defer func() {
		for _, f := range files {
			f.Close()
		}
	}()
	for _, p := range paths {
		f, err := safetensors.Open(p)
		if err != nil {
			return err
		}
		files = append(files, f)
	}
	get := func(name string) ([]float32, []int, error) {
		name = strings.TrimPrefix(name, "text.") // the text encoder's names past the prefix
		for _, f := range files {
			if t, ok := f.Lookup(name); ok {
				v, err := f.Float32(name)
				return v, t.Shape, err
			}
		}
		return nil, nil, fmt.Errorf("ggmldec: no tensor %s in %s", name, root)
	}
	reorder := func(v []float32, rowLen int) []float32 {
		o := make([]float32, len(v))
		half := wanHeadDim / 2
		for h := range wanDim / wanHeadDim {
			for j := range wanHeadDim {
				src := 2 * j
				if j >= half {
					src = 2*(j-half) + 1
				}
				copy(o[(h*wanHeadDim+j)*rowLen:(h*wanHeadDim+j+1)*rowLen], v[(h*wanHeadDim+src)*rowLen:(h*wanHeadDim+src+1)*rowLen])
			}
		}
		return o
	}
	var w gguf.Writer
	w.KV("general.architecture", WanArch)
	add := func(name string, roped bool) error {
		v, shape, err := get(name)
		if err != nil {
			return err
		}
		if len(shape) == 3 && shape[2] == 1 { // a 1 x 1 convolution
			shape = shape[:2]
		}
		n := len(v)
		q := len(shape) == 2 && shape[1]%32 == 0 && shape[0] > 1
		typ := gguf.F32
		if q {
			typ = gguf.Q8_0
		}
		return w.Tensor(name, shape, typ, gguf.Size(typ, n), func(o io.Writer) error {
			x, _, err := get(name)
			if err != nil {
				return err
			}
			if roped {
				rowLen := 1
				if len(shape) == 2 {
					rowLen = shape[1]
				}
				x = reorder(x, rowLen)
			}
			if q {
				_, err = o.Write(ggml.QuantizeQ8_0(x))
				return err
			}
			return binary.Write(o, binary.LittleEndian, x)
		})
	}
	names := []string{"patch_embedding.weight", "patch_embedding.bias", "proj_out.weight", "proj_out.bias"}
	for _, n := range names {
		if err := add(n, false); err != nil {
			return err
		}
	}
	for i := range wanLayers {
		p := fmt.Sprintf("blocks.%d.", i)
		for _, a := range []string{"attn1.", "attn2."} {
			for _, n := range []string{"to_q.weight", "to_q.bias", "to_k.weight", "to_k.bias", "norm_q.weight", "norm_k.weight"} {
				if err := add(p+a+n, a == "attn1." && !strings.HasPrefix(n, "to_v")); err != nil {
					return err
				}
			}
			for _, n := range []string{"to_v.weight", "to_v.bias", "to_out.0.weight", "to_out.0.bias"} {
				if err := add(p+a+n, false); err != nil {
					return err
				}
			}
		}
		for _, n := range []string{"norm2.weight", "norm2.bias", "ffn.net.0.proj.weight", "ffn.net.0.proj.bias", "ffn.net.2.weight", "ffn.net.2.bias"} {
			if err := add(p+n, false); err != nil {
				return err
			}
		}
	}
	for i := range wanTextLayers {
		p := fmt.Sprintf("text.model.layers.%d.", i)
		for _, n := range []string{"input_layernorm", "post_attention_layernorm", "self_attn.q_proj", "self_attn.k_proj",
			"self_attn.v_proj", "self_attn.o_proj", "self_attn.q_norm", "self_attn.k_norm", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"} {
			if err := add(p+n+".weight", false); err != nil {
				return err
			}
		}
	}
	return w.Write(out)
}

// The text encoder's shape (Qwen3-1.7B, sfx's PromptRows of the prompt).
const (
	wanTextLayers = 28
	// WanTextHidden is a text row's width.
	WanTextHidden = 2048
	// WanPromptRows are the rows the text encoder reads (sfx.PromptRows).
	WanPromptRows = 256
	// wanTextScale divides Qwen3's residual stream in the graph (its first token's massive
	// activation reaches 1.2e4).
	wanTextScale = 8
)

// WanStop, when not 0, ends a step's graph after that many blocks (the residual stream out,
// divided by WanDitScale): where a value first goes wrong on a device (tests).
var WanStop int

// WanStopPart, when not 0, ends WanStop's block after its self-attention (1) or its
// cross-attention (2) (tests).
var WanStopPart int

// Wan is MOSS-SoundEffect's DiT on ggml's graphs: the velocity of a step, every block and the head
// in one graph (a graph a frame count).
type Wan struct {
	l    *ggml.Lib
	be   ggml.Backend
	cpu  ggml.Backend
	file *gguf.File
	wctx *ggml.Ctx
	wbuf ggml.Buffer
	w    map[string]ggml.Tensor
	slot flux2Slot
	text flux2Slot // the text encoder's graph, on a scheduler of its own
	Time time.Duration
	// Divisors are each block's self- and cross-attention's (2i, 2i+1) scores' divisor: 0 for
	// flash attention (scoreDivisor)
	Divisors [2 * wanLayers]float32
}

// OpenWan loads a WriteWanGGUF file onto be.
func OpenWan(l *ggml.Lib, be ggml.Backend, path string) (*Wan, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	if a := f.String("general.architecture"); a != WanArch {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s is not a %s GGUF (%s)", path, WanArch, a)
	}
	m := &Wan{l: l, be: be, file: f}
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
	for i := range wanLayers {
		for j, a := range []string{"attn1", "attn2"} {
			d, err := m.scoreDivisor(fmt.Sprintf("blocks.%d.%s.", i, a))
			if err != nil {
				m.Close()
				return nil, err
			}
			m.Divisors[2*i+j] = d
		}
	}
	for _, s := range []*flux2Slot{&m.slot, &m.text} {
		if s.sch, err = l.NewScheduler([]ggml.Backend{be, m.cpu}, graphNodes); err != nil {
			m.Close()
			return nil, err
		}
	}
	return m, nil
}

// Text is Qwen3-1.7B's layers over x, the prompt's embedding rows and the pads' (WanPromptRows x
// WanTextHidden), causal: the last hidden state before the final norm (the host's).
func (m *Wan) Text(x []float32) ([]float32, error) {
	t0 := time.Now()
	n := WanPromptRows
	if len(x) != n*WanTextHidden {
		return nil, fmt.Errorf("ggmldec: %d text values for %d rows of %d", len(x), n, WanTextHidden)
	}
	s := &m.text
	if s.g == nil {
		c, err := m.l.NewCtx(16384, graphNodes)
		if err != nil {
			return nil, err
		}
		g := &flux2Graph{key: flux2Key{kind: "text", n: n}, c: c, g: c.Graph(graphNodes)}
		r := int64(n)
		g.x = c.Input(c.New2D(ggml.F32, WanTextHidden, r))
		g.mask = c.Input(c.New2D(ggml.F16, r, r))
		g.pos = c.Input(c.New1D(ggml.I32, r))
		q := qwenText{prefix: "text.model.layers.%d.", headDim: 128, heads: 16, kvHeads: 8, theta: 1e6, eps: 1e-6, scale: wanTextScale}
		y := c.Scale(qwenLayers(c, m.wt, q, c.Scale(g.x, 1.0/wanTextScale), g.mask, g.pos, 0, wanTextLayers, r), wanTextScale)
		g.y = c.Output(c.Cont(y))
		c.Expand(g.g, g.y)
		if err := s.sch.Alloc(g.g); err != nil {
			c.Free()
			return nil, err
		}
		s.g = g
	}
	g := s.g
	pos := make([]int32, n)
	for i := range pos {
		pos[i] = int32(i)
	}
	ggml.Set(m.l, g.x, x)
	ggml.Set(m.l, g.mask, textMask(make([]float32, n)))
	ggml.Set(m.l, g.pos, pos)
	if err := s.sch.Compute(g.g); err != nil {
		return nil, err
	}
	out := make([]float32, g.y.Ne[0]*g.y.Ne[1])
	ggml.Get(m.l, g.y, out)
	m.Time += time.Since(t0)
	return out, nil
}

// Close frees everything.
func (m *Wan) Close() {
	for _, s := range []*flux2Slot{&m.slot, &m.text} {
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

func (m *Wan) wt(name string) ggml.Tensor {
	t, ok := m.w[name]
	if !ok {
		panic("ggmldec: no weight " + name)
	}
	return t
}

// Velocity is the DiT's velocity (frames x WanLatent) at the latents x (frames x WanLatent),
// under ctx (WanTextRows x 1536, sfx.Context's) and mod (WanModRows rows of 1536: every block's
// shift, 1 + scale, gate / WanDitScale of the attention and of the feed-forward, then the head's
// shift and 1 + scale).
func (m *Wan) Velocity(x, ctx, mod []float32) ([]float32, error) {
	t0 := time.Now()
	frames := len(x) / WanLatent
	if len(x) != frames*WanLatent || len(ctx) != WanTextRows*wanDim || len(mod) != WanModRows*wanDim {
		return nil, fmt.Errorf("ggmldec: %d latent values, %d context values, %d modulation values", len(x), len(ctx), len(mod))
	}
	s := &m.slot
	key := flux2Key{kind: "wan", n: frames}
	if s.g == nil || s.g.key != key {
		s.drop()
		c, err := m.l.NewCtx(16384, graphNodes)
		if err != nil {
			return nil, err
		}
		g := &flux2Graph{key: key, c: c, g: c.Graph(graphNodes)}
		g.y = c.Output(c.Cont(m.build(g, int64(frames))))
		c.Expand(g.g, g.y)
		if err := s.sch.Alloc(g.g); err != nil {
			c.Free()
			return nil, err
		}
		s.g = g
	}
	g := s.g
	pos := make([]int32, frames)
	for i := range pos {
		pos[i] = int32(i)
	}
	ggml.Set(m.l, g.x, x)
	ggml.Set(m.l, g.ctx, ctx)
	ggml.Set(m.l, g.mods, mod)
	ggml.Set(m.l, g.pos, pos)
	if err := s.sch.Compute(g.g); err != nil {
		return nil, err
	}
	out := make([]float32, g.y.Ne[0]*g.y.Ne[1])
	ggml.Get(m.l, g.y, out)
	m.Time += time.Since(t0)
	return out, nil
}

// wanScoreLimit bounds an attention's scores for the HTP's flash attention, which holds them
// times log2(e) in fp16 (65504 / log2(e) = 45404; past it, wrong values or NaN), with a margin
// for fp16's rounding of q and k.
const wanScoreLimit = 32768

// scoreDivisor is the attention p's (blocks.i.attnN.) scores' divisor: 0 when its norms' weights
// bound them within wanScoreLimit (flash attention), else the least power of two that brings the
// bound within it (the scores divided before the softmax in f32 gives the scale back). q and k
// are RMS-normed over all wanDim features, so the squares of a row's normed values sum to wanDim;
// the rope turns each pair (i, i + head_dim/2, NeoX order), so a head's score q·k/sqrt(head_dim)
// is at most wanDim times the largest product of the pairs' largest |weight| of q and of k, over
// sqrt(head_dim). Block 3's self-attention's weights reach 22.7, a bound of 70000; its scores
// reached 47600 at the last steps, the HTP's velocity wrong.
func (m *Wan) scoreDivisor(p string) (float32, error) {
	wq, wk := make([]float32, wanDim), make([]float32, wanDim)
	for _, w := range []struct {
		name string
		to   []float32
	}{{p + "norm_q.weight", wq}, {p + "norm_k.weight", wk}} {
		t, ok := m.w[w.name]
		if !ok || t.Type != ggml.F32 || t.Ne[0] != wanDim {
			return 0, fmt.Errorf("ggmldec: %s is not %d F32 values", w.name, wanDim)
		}
		ggml.Get(m.l, t, w.to)
	}
	pairMax := func(w []float32, i int) float64 {
		return max(math.Abs(float64(w[i])), math.Abs(float64(w[i+wanHeadDim/2])))
	}
	var big float64
	for h := 0; h < wanDim; h += wanHeadDim {
		for i := h; i < h+wanHeadDim/2; i++ {
			big = max(big, pairMax(wq, i)*pairMax(wk, i))
		}
	}
	bound := wanDim * big / math.Sqrt(wanHeadDim)
	if bound <= wanScoreLimit {
		return 0, nil
	}
	d := float32(2)
	for bound/float64(d) > wanScoreLimit {
		d *= 2
	}
	return d, nil
}

func (m *Wan) build(g *flux2Graph, n int64) ggml.Tensor {
	c := g.c
	E, D, H := int64(wanDim), int64(wanHeadDim), int64(wanHeads)
	g.x = c.Input(c.New2D(ggml.F32, WanLatent, n))
	g.ctx = c.Input(c.New2D(ggml.F32, E, WanTextRows))
	g.mods = c.Input(c.New2D(ggml.F32, E, WanModRows))
	g.pos = c.Input(c.New1D(ggml.I32, n))
	mod := func(r int) ggml.Tensor { return c.View2D(g.mods, E, 1, g.mods.Nb[1], uintptr(r)*g.mods.Nb[1]) }
	linear := func(name string, x ggml.Tensor) ggml.Tensor {
		return c.Add(c.MulMat(m.wt(name+".weight"), x), m.wt(name+".bias"))
	}
	ln := func(x ggml.Tensor) ggml.Tensor { return c.Norm(x, wanEps) }
	rope := ggml.Rope{Dims: wanHeadDim, Mode: ggml.RopeNeoX, FreqBase: 10000, FreqScale: 1, AttnFactor: 1}
	perm := func(t ggml.Tensor) ggml.Tensor { return c.Permute(t, 0, 2, 1, 3) }
	sc := float32(1 / math.Sqrt(wanHeadDim))
	// small is the named Linear of x divided by wanVScale (its bias too): its output wanVScale
	// times smaller (the projections of a row of a peaky norm, near sqrt(1536) times its RMS, passed
	// fp16's range on the HTP at the last steps)
	small := func(name string, x ggml.Tensor) ggml.Tensor {
		return c.Add(c.MulMat(m.wt(name+".weight"), c.Scale(x, 1.0/wanVScale)), c.Scale(m.wt(name+".bias"), 1.0/wanVScale))
	}
	// qk is a query or key projection, RMS-normed over all its features with its weight (the norm
	// does not see small's scale)
	qk := func(name string, x ggml.Tensor, rows int64, turn bool) ggml.Tensor {
		y := c.Reshape3D(c.Mul(c.RMSNorm(small(name, x), wanEps/(wanVScale*wanVScale)), m.wt(strings.Replace(name, "to_", "norm_", 1)+".weight")), D, H, rows)
		if turn {
			y = c.RopeExt(y, g.pos, nil, &rope)
		}
		return y
	}
	// attend is the attention of q over k and the values of vin (projected by p's to_v, divided by
	// wanVScale before fp16), through its output projection: wanVScale times smaller
	// the queries times 1/sqrt(head_dim) before the scores (sfx's scaledQueries). div is the
	// scores' divisor (Divisors): 0 for flash attention, else the scores divided by it and the
	// softmax (f32) multiplying them back, the matmuls' K and V in fp16 for the HMX (in place of
	// the flash attention, which would hold them past fp16's range)
	attend := func(p string, q, k, vin ggml.Tensor, rows, kvRows int64, div float32) ggml.Tensor {
		v := c.Reshape3D(small(p+"to_v", vin), D, H, kvRows)
		var o ggml.Tensor
		if div == 0 {
			o = c.FlashAttn(perm(c.Scale(q, sc)), perm(c.Cast(k, ggml.F16)), perm(c.Cast(v, ggml.F16)), nil, 1)
		} else {
			s := c.MulMat(c.Cast(perm(k), ggml.F16), c.Cont(perm(c.Scale(q, sc/div))))
			o = c.MulMat(c.Cast(c.Permute(v, 1, 2, 0, 3), ggml.F16), c.SoftMaxExt(s, nil, div))
			o = c.Cont(perm(o))
		}
		o = c.Reshape2D(o, E, rows)
		return c.Add(c.MulMat(m.wt(p+"to_out.0.weight"), o), c.Scale(m.wt(p+"to_out.0.bias"), 1.0/wanVScale))
	}
	// gate is modulation row r times wanVScale (a gate of an output wanVScale times smaller)
	gate := func(r int) ggml.Tensor { return c.Scale(mod(r), wanVScale) }
	x := c.Scale(linear("patch_embedding", g.x), 1.0/WanDitScale)
	for i := range wanLayers {
		p := fmt.Sprintf("blocks.%d.", i)
		r := 6 * i
		// self-attention, the frames turned by their index
		h := c.Add(c.Mul(ln(x), mod(r+1)), mod(r))
		a := p + "attn1."
		o := attend(a, qk(a+"to_q", h, n, true), qk(a+"to_k", h, n, true), h, n, n, m.Divisors[2*i])
		x = c.Add(x, c.Mul(o, gate(r+2)))
		if WanStop == i+1 && WanStopPart == 1 {
			return x
		}
		// cross-attention over the text (norm2 affine)
		h = c.Add(c.Mul(ln(x), m.wt(p+"norm2.weight")), m.wt(p+"norm2.bias"))
		a = p + "attn2."
		o = attend(a, qk(a+"to_q", h, n, false), qk(a+"to_k", g.ctx, WanTextRows, false), g.ctx, n, WanTextRows, m.Divisors[2*i+1])
		x = c.Add(x, c.Scale(o, float32(wanVScale)/WanDitScale))
		if WanStop == i+1 && WanStopPart == 2 {
			return x
		}
		// feed-forward
		h = c.Add(c.Mul(ln(x), mod(r+4)), mod(r+3))
		// the down projection's input divided (its output's largest passed fp16's range on the HTP at
		// the last steps, NaN in the sound), the gate's multiplied back
		f := small(p+"ffn.net.2", c.GELU(linear(p+"ffn.net.0.proj", h)))
		x = c.Add(x, c.Mul(f, gate(r+5)))
		if WanStop == i+1 {
			return x
		}
	}
	r := 6 * wanLayers
	h := c.Add(c.Mul(ln(x), mod(r+1)), mod(r))
	return linear("proj_out", h)
}
