package ggmldec

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// AnimaArch is the GGUF architecture of Anima's DiT (Cosmos-Predict2 2B, WriteAnimaGGUF).
const AnimaArch = "anima"

// The Cosmos-Predict2 2B DiT's shape (anima's mil).
const (
	animaHidden  = 2048
	animaLayers  = 28
	animaHeads   = 16
	animaHeadDim = 128
	animaMLP     = 8192
	animaLoRA    = 256
	// AnimaPatchDim is a patch's features (16 latent channels by 2 x 2, c * 4 + dy * 2 + dx); the
	// padding mask's channel, zero for a whole picture, is left out of the embedding.
	AnimaPatchDim = 64
	// AnimaOutDim is a patch's velocity (dy * 32 + dx * 16 + c).
	AnimaOutDim = 64
	// AnimaTimeIn is the timestep's sinusoid the host gives (cos first).
	AnimaTimeIn = animaHidden
	// AnimaTextRows and AnimaTextDim are the text's conditioning the cross-attentions read (the
	// LLM adapter's output).
	AnimaTextRows = 512
	AnimaTextDim  = 1024
	// AnimaDitScale divides the residual stream in the graph (anima's mil.DitScale): it reaches
	// 2.7e5 in blocks 12 to 20, past fp16's range, which binds the HTP's products and sums.
	AnimaDitScale = 32
)

// WriteAnimaGGUF writes the DiT of Anima's diffusion model checkpoint (a ComfyUI split file:
// model.diffusion_model. or net. and the names) as a GGUF at out: the matrices in Q8_0 (the patch
// embedding without the padding mask's channel), the norms in F32.
func WriteAnimaGGUF(path, out string) error {
	st, err := safetensors.Open(path)
	if err != nil {
		return err
	}
	defer st.Close()
	prefix := "model.diffusion_model."
	for _, n := range st.Names() {
		if len(n) > 4 && n[:4] == "net." {
			prefix = "net."
			break
		}
	}
	var w gguf.Writer
	w.KV("general.architecture", AnimaArch)
	get := func(name string) func() ([]float32, []int, error) {
		return func() ([]float32, []int, error) {
			t, ok := st.Lookup(prefix + name)
			if !ok {
				return nil, nil, fmt.Errorf("ggmldec: %s has no %s%s", path, prefix, name)
			}
			x, err := st.Float32(prefix + name)
			return x, t.Shape, err
		}
	}
	add := func(name string, get func() ([]float32, []int, error)) error {
		_, shape, err := get()
		if err != nil {
			return err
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
		return w.Tensor(name, shape, typ, gguf.Size(typ, n), func(o io.Writer) error {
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
	// the patch embedding's columns of the 16 channels' 2 x 2, the mask channel's 4 left out
	embed := func() ([]float32, []int, error) {
		x, sh, err := get("x_embedder.proj.1.weight")()
		if err != nil {
			return nil, nil, err
		}
		if len(sh) != 2 || sh[1] != AnimaPatchDim+4 {
			return nil, nil, fmt.Errorf("ggmldec: x_embedder.proj.1.weight of %v", sh)
		}
		out := make([]float32, sh[0]*AnimaPatchDim)
		for o := range sh[0] {
			copy(out[o*AnimaPatchDim:(o+1)*AnimaPatchDim], x[o*sh[1]:o*sh[1]+AnimaPatchDim])
		}
		return out, []int{sh[0], AnimaPatchDim}, nil
	}
	if err := add("x_embedder.weight", embed); err != nil {
		return err
	}
	names := []string{"t_embedder.1.linear_1.weight", "t_embedder.1.linear_2.weight", "t_embedding_norm.weight",
		"final_layer.adaln_modulation.1.weight", "final_layer.adaln_modulation.2.weight", "final_layer.linear.weight"}
	for i := range animaLayers {
		p := fmt.Sprintf("blocks.%d.", i)
		for _, m := range []string{"self_attn", "cross_attn", "mlp"} {
			names = append(names, p+"adaln_modulation_"+m+".1.weight", p+"adaln_modulation_"+m+".2.weight")
		}
		for _, a := range []string{"self_attn", "cross_attn"} {
			for _, n := range []string{"q_proj", "k_proj", "v_proj", "output_proj", "q_norm", "k_norm"} {
				names = append(names, p+a+"."+n+".weight")
			}
		}
		names = append(names, p+"mlp.layer1.weight", p+"mlp.layer2.weight")
	}
	for _, n := range names {
		if err := add(n, get(n)); err != nil {
			return err
		}
	}
	return w.Write(out)
}

// Anima is Anima's DiT on ggml's graphs: the time embedding, the 28 blocks and the final layer of
// a step as one graph (a graph a step's shape: the patches' grid).
type Anima struct {
	l    *ggml.Lib
	be   ggml.Backend
	cpu  ggml.Backend
	file *gguf.File
	wctx *ggml.Ctx
	wbuf ggml.Buffer
	w    map[string]ggml.Tensor
	slot flux2Slot

	Time time.Duration
}

// OpenAnima loads a WriteAnimaGGUF file onto be.
func OpenAnima(l *ggml.Lib, be ggml.Backend, path string) (*Anima, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	if a := f.String("general.architecture"); a != AnimaArch {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s is not an %s GGUF (%s)", path, AnimaArch, a)
	}
	m := &Anima{l: l, be: be, file: f}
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
	if m.slot.sch, err = l.NewScheduler([]ggml.Backend{be, m.cpu}, graphNodes); err != nil {
		m.Close()
		return nil, err
	}
	return m, nil
}

// Close frees everything.
func (m *Anima) Close() {
	m.slot.drop()
	if m.slot.sch != nil {
		m.slot.sch.Free()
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

func (m *Anima) wt(name string) ggml.Tensor {
	t, ok := m.w[name]
	if !ok {
		panic("ggmldec: no weight " + name)
	}
	return t
}

// animaFactors are the frequency factors of ggml's multi-section rope (pair i at
// 10000^(-2i/128)) that make Cosmos's: the frame's 22 pairs (at 0 for a picture), the row's 21 at
// its NTK-scaled theta, the column's 21 (anima's mil.RopeValues).
func animaFactors() []float32 {
	D := animaHeadDim
	dimH := D / 6 * 2
	dimT := D - 2*dimH
	theta := 10000 * math.Pow(4, float64(dimH)/float64(dimH-2))
	out := make([]float32, D/2)
	for i := range out {
		ggmlF := math.Pow(10000, -2*float64(i)/float64(D))
		f := ggmlF // the frame's: any, its position is 0
		switch k := i - dimT/2; {
		case k >= 0 && k < dimH/2:
			f = math.Pow(theta, -2*float64(k)/float64(dimH))
		case k >= dimH/2:
			f = math.Pow(theta, -2*float64(k-dimH/2)/float64(dimH))
		}
		out[i] = float32(ggmlF / f)
	}
	return out
}

// Step is the DiT's velocity of each patch (gh x gw patches of AnimaPatchDim, row major; out
// AnimaOutDim each) at the timestep whose sinusoid is tproj (AnimaTimeIn), under the text's
// conditioning ctx (AnimaTextRows x AnimaTextDim).
func (m *Anima) Step(gh, gw int, patches, tproj, ctx []float32) ([]float32, error) {
	t0 := time.Now()
	n := gh * gw
	if len(patches) != n*AnimaPatchDim || len(tproj) != AnimaTimeIn || len(ctx) != AnimaTextRows*AnimaTextDim {
		return nil, fmt.Errorf("ggmldec: %d patch values for %dx%d, %d of the time, %d of the text", len(patches), gh, gw, len(tproj), len(ctx))
	}
	g, err := m.graph(gh, gw)
	if err != nil {
		return nil, err
	}
	pos := make([]int32, 4*n)
	for py := range gh {
		for px := range gw {
			i := py*gw + px
			pos[n+i], pos[2*n+i] = int32(py), int32(px) // the frame's and the fourth axis's 0
		}
	}
	ggml.Set(m.l, g.x, patches)
	ggml.Set(m.l, g.mods, tproj)
	ggml.Set(m.l, g.ctx, ctx)
	ggml.Set(m.l, g.pos, pos)
	ggml.Set(m.l, g.factors, animaFactors())
	if err := m.slot.sch.Compute(g.g); err != nil {
		return nil, err
	}
	out := make([]float32, g.y.Ne[0]*g.y.Ne[1])
	ggml.Get(m.l, g.y, out)
	m.Time += time.Since(t0)
	return out, nil
}

// Splits is the scheduler's splits of the step's graph (1: all of it on the device).
func (m *Anima) Splits() int { return m.slot.sch.Splits() }

func (m *Anima) graph(gh, gw int) (*flux2Graph, error) {
	key := flux2Key{kind: "anima", n: gh * gw, nb: gw}
	s := &m.slot
	if s.g != nil && s.g.key == key {
		return s.g, nil
	}
	s.drop()
	c, err := m.l.NewCtx(16384, graphNodes)
	if err != nil {
		return nil, err
	}
	g := &flux2Graph{key: key, c: c, g: c.Graph(graphNodes)}
	g.y = c.Output(c.Cont(m.build(g, int64(gh*gw))))
	c.Expand(g.g, g.y)
	if err := s.sch.Alloc(g.g); err != nil {
		c.Free()
		return nil, err
	}
	s.g = g
	return g, nil
}

// build is a step's graph: the time embedding (t_embedder, t_embedding_norm), the patch
// embedding, the blocks (each its own adaLN-LoRA modulations: self-attention, cross-attention
// over the text, the GELU MLP) and the final layer. The residual stream is held divided by
// AnimaDitScale (the projections into it take their inputs divided by it; the attentions' values
// are divided before the attention: the last block's self-attention passed fp16's range on the
// HTP, NaN in the velocity, where the CPU device's stayed within 1e3).
func (m *Anima) build(g *flux2Graph, n int64) ggml.Tensor {
	c := g.c
	E, H, D := int64(animaHidden), int64(animaHeads), int64(animaHeadDim)
	down := func(t ggml.Tensor) ggml.Tensor { return c.Scale(t, 1.0/AnimaDitScale) }
	g.x = c.Input(c.New2D(ggml.F32, AnimaPatchDim, n))
	g.mods = c.Input(c.New2D(ggml.F32, AnimaTimeIn, 1))
	g.ctx = c.Input(c.New2D(ggml.F32, AnimaTextDim, AnimaTextRows))
	g.pos = c.Input(c.New1D(ggml.I32, 4*n))
	g.factors = c.Input(c.New1D(ggml.F32, animaHeadDim/2))
	// the time: temb (3E) and the normed sinusoid's SiLU
	temb := c.MulMat(m.wt("t_embedder.1.linear_2.weight"), c.SiLU(c.MulMat(m.wt("t_embedder.1.linear_1.weight"), g.mods)))
	act := c.SiLU(c.Mul(c.RMSNorm(g.mods, 1e-6), m.wt("t_embedding_norm.weight")))
	part := func(t ggml.Tensor, i int64) ggml.Tensor { return c.View2D(t, E, 1, t.Nb[1], uintptr(i*E)*4) }
	mod := func(p string) (shift, scale1, gate ggml.Tensor) {
		mm := c.Add(c.MulMat(m.wt(p+".2.weight"), c.MulMat(m.wt(p+".1.weight"), act)), temb)
		return part(mm, 0), c.ScaleBias(part(mm, 1), 1, 1), part(mm, 2)
	}
	ln := func(x, shift, scale1 ggml.Tensor) ggml.Tensor {
		return c.Add(c.Mul(c.Norm(x, 1e-6), scale1), shift)
	}
	var sec [4]int32
	dimH := int32(animaHeadDim / 6 * 2)
	sec[0], sec[1], sec[2] = int32(animaHeadDim/2)-dimH, dimH/2, dimH/2
	rope := ggml.Rope{Dims: animaHeadDim, Sections: sec, Mode: ggml.RopeMRoPE, FreqBase: 10000, FreqScale: 1, AttnFactor: 1}
	heads := func(t ggml.Tensor, rows int64, norm string) ggml.Tensor {
		y := c.Reshape3D(t, D, H, rows)
		if norm != "" {
			y = c.Mul(c.RMSNorm(y, 1e-6), m.wt(norm))
		}
		return y
	}
	perm := func(t ggml.Tensor) ggml.Tensor { return c.Permute(t, 0, 2, 1, 3) }
	sc := float32(1 / math.Sqrt(float64(D)))
	x := c.MulMat(m.wt("x_embedder.weight"), down(g.x))
	for i := range animaLayers {
		p := fmt.Sprintf("blocks.%d.", i)
		w := func(name string) ggml.Tensor { return m.wt(p + name + ".weight") }
		// self-attention
		shift, scale1, gate := mod(p + "adaln_modulation_self_attn")
		h := ln(x, shift, scale1)
		q := c.RopeMultiFactors(heads(c.MulMat(w("self_attn.q_proj"), h), n, p+"self_attn.q_norm.weight"), g.pos, g.factors, &rope)
		k := c.RopeMultiFactors(heads(c.MulMat(w("self_attn.k_proj"), h), n, p+"self_attn.k_norm.weight"), g.pos, g.factors, &rope)
		v := heads(down(c.MulMat(w("self_attn.v_proj"), h)), n, "")
		o := c.Reshape2D(c.FlashAttn(perm(q), perm(c.Cast(k, ggml.F16)), perm(c.Cast(v, ggml.F16)), nil, sc), E, n)
		x = c.Add(x, c.Mul(c.MulMat(w("self_attn.output_proj"), o), gate))
		// cross-attention over the text
		shift, scale1, gate = mod(p + "adaln_modulation_cross_attn")
		h = ln(x, shift, scale1)
		q = heads(c.MulMat(w("cross_attn.q_proj"), h), n, p+"cross_attn.q_norm.weight")
		k = heads(c.MulMat(w("cross_attn.k_proj"), g.ctx), AnimaTextRows, p+"cross_attn.k_norm.weight")
		v = heads(down(c.MulMat(w("cross_attn.v_proj"), g.ctx)), AnimaTextRows, "")
		o = c.Reshape2D(c.FlashAttn(perm(q), perm(c.Cast(k, ggml.F16)), perm(c.Cast(v, ggml.F16)), nil, sc), E, n)
		x = c.Add(x, c.Mul(c.MulMat(w("cross_attn.output_proj"), o), gate))
		// MLP
		shift, scale1, gate = mod(p + "adaln_modulation_mlp")
		h = ln(x, shift, scale1)
		f := c.GELUErf(c.MulMat(w("mlp.layer1"), h))
		x = c.Add(x, c.Mul(c.MulMat(w("mlp.layer2"), down(f)), gate))
	}
	// the final layer: its own modulation of 2E added to temb's first 2E
	fm := c.Add(c.MulMat(m.wt("final_layer.adaln_modulation.2.weight"), c.MulMat(m.wt("final_layer.adaln_modulation.1.weight"), act)),
		c.View2D(temb, 2*E, 1, temb.Nb[1], 0))
	h := ln(x, part(fm, 0), c.ScaleBias(part(fm, 1), 1, 1))
	return c.MulMat(m.wt("final_layer.linear.weight"), h)
}
