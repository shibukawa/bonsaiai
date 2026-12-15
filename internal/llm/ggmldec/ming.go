package ggmldec

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming/mil"
)

// MingArch is the GGUF architecture of Ming-Image's DiT (Z-Image's single-stream DiT,
// WriteMingGGUF).
const MingArch = "ming"

// The DiT's residual stream is held divided by MingDitScale in the graphs (ming's mil.DitScale),
// its post norms' weights carrying it; the attention's output projection and the feed-forward's
// down projection take their inputs times mingOutScale, which the post norm after each does not
// see (their outputs passed fp16's range on the HTP: mil.HeadsOutScale).
const (
	MingDitScale = 8
	mingOutScale = 1.0 / 64
)

// MingStop, when not 0, ends a step's graph before that layer (the residual stream out, divided
// by MingDitScale): where a value first goes wrong on a device (tests).
var MingStop int

// MingConfig is Ming-Image's DiT's shape, from the GGUF's metadata.
type MingConfig struct {
	Hidden, Heads, HeadDim, MLP, Latent, CapFeat, Layers, Refiners int
	Axes                                                           [3]int
	Theta, Eps                                                     float64
}

// WriteMingGGUF writes Ming-Image's DiT from its folder root (transformer/) as a GGUF at out: the
// matrices in Q8_0, the norms and biases in F32, the names mil.Weights' (the query and key rows
// and their norms in RopePerm's order). The timestep's embedding and the modulations stay the
// host's (timeembed.go).
func WriteMingGGUF(root, out string) error {
	c, err := mil.ReadDit(root, 1024, 1024, 2*mil.CapQueries)
	if err != nil {
		return err
	}
	ws, err := mil.OpenWeights(root, c.HeadDim)
	if err != nil {
		return err
	}
	defer ws.Close()
	var w gguf.Writer
	w.KV("general.architecture", MingArch)
	kv := func(k string, v any) { w.KV(MingArch+"."+k, v) }
	for k, v := range map[string]int{"hidden": c.Hidden, "heads": c.Heads, "head_dim": c.HeadDim, "mlp": c.MLP, "latent": c.Latent,
		"cap_feat": c.CapFeat, "layers": c.Layers, "refiners": c.Refiners} {
		kv(k, uint32(v))
	}
	for i, a := range c.Axes {
		kv(fmt.Sprintf("axes.%d", i), uint32(a))
	}
	kv("theta", float32(c.Theta))
	kv("eps", float32(c.Eps))
	names := []string{"dit.all_x_embedder.2-1.weight", "dit.all_x_embedder.2-1.bias", "dit.cap_embedder.0.weight",
		"dit.cap_embedder.1.weight", "dit.cap_embedder.1.bias", "dit.all_final_layer.2-1.linear.weight", "dit.all_final_layer.2-1.linear.bias"}
	block := func(p string) {
		for _, n := range []string{"attention.to_q", "attention.to_k", "attention.to_v", "attention.norm_q", "attention.norm_k",
			"attention.to_out.0", "attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"} {
			names = append(names, p+n+".weight")
		}
	}
	for i := range c.Refiners {
		block(fmt.Sprintf("dit.noise_refiner.%d.", i))
		block(fmt.Sprintf("dit.context_refiner.%d.", i))
	}
	for i := range c.Layers {
		block(fmt.Sprintf("dit.layers.%d.", i))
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
		if err := w.Tensor(name, shape, typ, gguf.Size(typ, n), func(o io.Writer) error {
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

// Ming is Ming-Image's DiT on ggml's graphs: Cap the caption's (cap_embedder and the context
// refiner, once a picture), Step a whole step (x_embedder, the noise refiner over the frames, the
// layers over the frames and the caption, the final layer), each on a scheduler of its own.
type Ming struct {
	Cfg  MingConfig
	l    *ggml.Lib
	be   ggml.Backend
	cpu  ggml.Backend
	file *gguf.File
	wctx *ggml.Ctx
	wbuf ggml.Buffer
	w    map[string]ggml.Tensor

	cap, dit flux2Slot
	factors  []float32
	posF     ggml.Tensor // the step graph's frames' positions (the noise refiner's), beside g.pos (every row)
	Time     time.Duration
	Trace    func(format string, args ...any)
}

// OpenMing loads a WriteMingGGUF file onto be.
func OpenMing(l *ggml.Lib, be ggml.Backend, path string) (*Ming, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	if a := f.String("general.architecture"); a != MingArch {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s is not a %s GGUF (%s)", path, MingArch, a)
	}
	num := func(k string) float64 { v, _ := f.Number(MingArch + "." + k); return v }
	in := func(k string) int { return int(num(k)) }
	c := MingConfig{Hidden: in("hidden"), Heads: in("heads"), HeadDim: in("head_dim"), MLP: in("mlp"), Latent: in("latent"),
		CapFeat: in("cap_feat"), Layers: in("layers"), Refiners: in("refiners"), Theta: num("theta"), Eps: num("eps")}
	for i := range c.Axes {
		c.Axes[i] = in(fmt.Sprintf("axes.%d", i))
	}
	if c.Hidden == 0 || c.Axes[0]+c.Axes[1]+c.Axes[2] != c.HeadDim {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s: axes %v for heads of %d", path, c.Axes, c.HeadDim)
	}
	m := &Ming{Cfg: c, l: l, be: be, file: f}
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
	for _, s := range []*flux2Slot{&m.cap, &m.dit} {
		if s.sch, err = l.NewScheduler([]ggml.Backend{be, m.cpu}, graphNodes); err != nil {
			m.Close()
			return nil, err
		}
	}
	m.factors = flux2Factors(Flux2Config{HeadDim: c.HeadDim, Axes: [4]int{c.Axes[0], c.Axes[1], c.Axes[2], 0}, Theta: c.Theta})
	return m, nil
}

// Close frees everything.
func (m *Ming) Close() {
	for _, s := range []*flux2Slot{&m.cap, &m.dit} {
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

func (m *Ming) wt(name string) ggml.Tensor {
	t, ok := m.w[name]
	if !ok {
		panic("ggmldec: no weight " + name)
	}
	return t
}

func (m *Ming) graph(s *flux2Slot, key flux2Key, build func(g *flux2Graph) ggml.Tensor) (*flux2Graph, error) {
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

func (m *Ming) compute(s *flux2Slot) ([]float32, error) {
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

// MingRows are a call's rows: the frames' (the picture's patches gh x gw, then each reference's)
// and the caption's, capLen of them (mil.CapQueries and the text's) before its pads.
type MingRows struct {
	GH, GW, Frames, Cap, CapLen int
}

func (r MingRows) frameRows() int { return r.GH * r.GW * r.Frames }

// positions are the rope's (mil.Rope): a frame's patch (y, x) at (the caption padded to 32 + 1 +
// the frame, y, x), the caption's row l at (1 + l, 0, 0); axis-major, the frames' rows first when
// frames, the caption's when cap.
func (r MingRows) positions(frames, cap bool) []int32 {
	capPadded := (r.CapLen + 31) / 32 * 32
	var rows [][3]int32
	if frames {
		for f := range r.Frames {
			for y := range r.GH {
				for x := range r.GW {
					rows = append(rows, [3]int32{int32(capPadded + 1 + f), int32(y), int32(x)})
				}
			}
		}
	}
	if cap {
		for l := range r.Cap {
			rows = append(rows, [3]int32{int32(1 + l), 0, 0})
		}
	}
	n := len(rows)
	out := make([]int32, 4*n)
	for i, p := range rows {
		for a := range 3 {
			out[a*n+i] = p[a]
		}
	}
	return out
}

// keyMask is flash attention's mask (F16, keys x queries) over rows whose last cap are the
// caption's: its pads past capLen masked out as keys, every other key open.
func keyMask(rows, cap, capLen int) []uint16 {
	ninf := ggml.F32ToF16(float32(math.Inf(-1)))
	row := make([]uint16, rows)
	for k := rows - cap + capLen; k < rows; k++ {
		row[k] = ninf
	}
	out := make([]uint16, rows*rows)
	for q := range rows {
		copy(out[q*rows:], row)
	}
	return out
}

// Cap is the caption's rows (DitCap): c1 the connector's (mil.CapQueries x CapFeat), c2 the text's
// rows of proj_directvlm (zeros past them; Cap - CapQueries rows of Hidden); out the Cap rows
// after the context refiner, divided by MingDitScale (Step's cap).
func (m *Ming) Cap(r MingRows, c1, c2 []float32) ([]float32, error) {
	t0 := time.Now()
	cfg := m.Cfg
	E, T := cfg.Hidden, r.Cap-mil.CapQueries
	if len(c1) != mil.CapQueries*cfg.CapFeat || len(c2) != T*E {
		return nil, fmt.Errorf("ggmldec: %d and %d caption values for %d rows", len(c1), len(c2), r.Cap)
	}
	g, err := m.graph(&m.cap, flux2Key{kind: "cap", n: r.Cap}, func(g *flux2Graph) ggml.Tensor {
		c := g.c
		g.x = c.Input(c.New2D(ggml.F32, int64(cfg.CapFeat), mil.CapQueries))
		g.ctx = c.Input(c.New2D(ggml.F32, int64(E), int64(T)))
		g.mask = c.Input(c.New2D(ggml.F16, int64(r.Cap), int64(r.Cap)))
		g.pos = c.Input(c.New1D(ggml.I32, int64(4*r.Cap)))
		g.factors = c.Input(c.New1D(ggml.F32, int64(len(m.factors))))
		h := c.Mul(c.RMSNorm(g.x, float32(cfg.Eps)), m.wt("dit.cap_embedder.0.weight"))
		h = c.Add(c.MulMat(m.wt("dit.cap_embedder.1.weight"), h), m.wt("dit.cap_embedder.1.bias"))
		x := c.Scale(c.Concat(h, g.ctx, 1), 1.0/MingDitScale)
		for i := range cfg.Refiners {
			x = m.block(g, fmt.Sprintf("dit.context_refiner.%d.", i), x, g.pos, g.mask, -1)
		}
		return x
	})
	if err != nil {
		return nil, err
	}
	ggml.Set(m.l, g.x, c1)
	ggml.Set(m.l, g.ctx, c2)
	ggml.Set(m.l, g.mask, keyMask(r.Cap, r.Cap, r.CapLen))
	ggml.Set(m.l, g.pos, r.positions(false, true))
	ggml.Set(m.l, g.factors, m.factors)
	out, err := m.compute(&m.cap)
	m.Time += time.Since(t0)
	return out, err
}

// Step is the DiT's output for the picture's patches (GH x GW rows of Latent, Ming's velocity
// negated) from x, the frames' patches (frames x GH x GW rows of Latent), and cap, Cap's rows,
// under mods: ModsPerBlock rows a modulated block (the noise refiner's, then the layers': 1 +
// scale_msa, tanh(gate_msa), 1 + scale_mlp, tanh(gate_mlp)) and the final layer's 1 + scale.
func (m *Ming) Step(r MingRows, x, cap, mods []float32) ([]float32, error) {
	t0 := time.Now()
	cfg := m.Cfg
	E, F := cfg.Hidden, r.frameRows()
	nm := mil.ModsPerBlock*(cfg.Refiners+cfg.Layers) + 1
	if len(x) != F*cfg.Latent || len(cap) != r.Cap*E || len(mods) != nm*E {
		return nil, fmt.Errorf("ggmldec: %d patch values, %d caption values, %d modulation values for %d and %d rows", len(x), len(cap), len(mods), F, r.Cap)
	}
	g, err := m.graph(&m.dit, flux2Key{kind: "dit", n: F + r.Cap, nb: r.GW, tokens: r.GH * r.GW, count: r.Cap}, func(g *flux2Graph) ggml.Tensor {
		return m.buildStep(g, r, nm)
	})
	if err != nil {
		return nil, err
	}
	ggml.Set(m.l, g.x, x)
	ggml.Set(m.l, g.ctx, cap)
	ggml.Set(m.l, g.mods, mods)
	ggml.Set(m.l, g.mask, keyMask(F+r.Cap, r.Cap, r.CapLen))
	ggml.Set(m.l, m.posF, r.positions(true, false))
	ggml.Set(m.l, g.pos, r.positions(true, true))
	ggml.Set(m.l, g.factors, m.factors)
	out, err := m.compute(&m.dit)
	m.Time += time.Since(t0)
	return out, err
}

func (m *Ming) buildStep(g *flux2Graph, r MingRows, nm int) ggml.Tensor {
	cfg, c := m.Cfg, g.c
	E, F, R := int64(cfg.Hidden), int64(r.frameRows()), int64(r.frameRows()+r.Cap)
	g.x = c.Input(c.New2D(ggml.F32, int64(cfg.Latent), F))
	g.ctx = c.Input(c.New2D(ggml.F32, E, int64(r.Cap)))
	g.mods = c.Input(c.New2D(ggml.F32, E, int64(nm)))
	g.mask = c.Input(c.New2D(ggml.F16, R, R))
	m.posF = c.Input(c.New1D(ggml.I32, 4*F))
	g.pos = c.Input(c.New1D(ggml.I32, 4*R))
	g.factors = c.Input(c.New1D(ggml.F32, int64(len(m.factors))))
	x := c.Scale(c.Add(c.MulMat(m.wt("dit.all_x_embedder.2-1.weight"), g.x), m.wt("dit.all_x_embedder.2-1.bias")), 1.0/MingDitScale)
	row := 0
	for i := range cfg.Refiners {
		x = m.block(g, fmt.Sprintf("dit.noise_refiner.%d.", i), x, m.posF, nil, row)
		row += mil.ModsPerBlock
	}
	x = c.Concat(x, g.ctx, 1)
	for i := range cfg.Layers {
		if MingStop > 0 && i == MingStop {
			return x
		}
		x = m.block(g, fmt.Sprintf("dit.layers.%d.", i), x, g.pos, g.mask, row)
		row += mil.ModsPerBlock
	}
	n := int64(r.GH * r.GW)
	h := c.Mul(c.Norm(c.View2D(x, E, n, x.Nb[1], 0), 1e-6), m.mod(g, row))
	return c.Add(c.MulMat(m.wt("dit.all_final_layer.2-1.linear.weight"), h), m.wt("dit.all_final_layer.2-1.linear.bias"))
}

func (m *Ming) mod(g *flux2Graph, r int) ggml.Tensor {
	return g.c.View2D(g.mods, g.mods.Ne[0], 1, g.mods.Nb[1], uintptr(r)*g.mods.Nb[1])
}

// block is TransformerBlock p over x (the residual stream divided by MingDitScale) at positions
// pos, mask (nil: none) on its attention's keys; modulated by mods rows r..r+3 (r < 0: none, the
// context refiner).
func (m *Ming) block(g *flux2Graph, p string, x, pos, mask ggml.Tensor, r int) ggml.Tensor {
	cfg, c := m.Cfg, g.c
	E, D, H := int64(cfg.Hidden), int64(cfg.HeadDim), int64(cfg.Heads)
	eps := float32(cfg.Eps)
	n := x.Ne[1]
	w := func(name string) ggml.Tensor { return m.wt(p + name + ".weight") }
	norm := func(t ggml.Tensor, name string, s float32) ggml.Tensor {
		y := c.Mul(c.RMSNorm(t, eps), w(name))
		if s != 1 {
			y = c.Scale(y, s)
		}
		return y
	}
	modulated := func(t ggml.Tensor, k int) ggml.Tensor {
		if r < 0 {
			return t
		}
		return c.Mul(t, m.mod(g, r+k))
	}
	var sec [4]int32
	for i, a := range cfg.Axes {
		sec[i] = int32(a / 2)
	}
	rope := ggml.Rope{Dims: cfg.HeadDim, Sections: sec, Mode: ggml.RopeMRoPE, FreqBase: float32(cfg.Theta), FreqScale: 1, AttnFactor: 1}
	h := modulated(norm(x, "attention_norm1", 1), 0)
	head := func(name, nrm string) ggml.Tensor {
		y := c.Reshape3D(c.MulMat(w("attention."+name), h), D, H, n)
		if nrm != "" {
			y = c.RopeMultiFactors(c.Mul(c.RMSNorm(y, eps), w("attention."+nrm)), pos, g.factors, &rope)
		}
		return y
	}
	q, k := head("to_q", "norm_q"), head("to_k", "norm_k")
	// the values times mingOutScale before they are made fp16 (the attention's sum is linear in
	// them; the post norm after the output projection does not see it): the modulated rows' values
	// passed fp16's range on the HTP, NaN in most rows from the first block
	v := c.Reshape3D(c.MulMat(w("attention.to_v"), c.Scale(h, mingOutScale)), D, H, n)
	perm := func(t ggml.Tensor) ggml.Tensor { return c.Permute(t, 0, 2, 1, 3) }
	o := c.Reshape2D(c.FlashAttn(perm(q), perm(c.Cast(k, ggml.F16)), perm(c.Cast(v, ggml.F16)), mask, float32(1/math.Sqrt(float64(D)))), E, n)
	a := norm(c.MulMat(w("attention.to_out.0"), o), "attention_norm2", 1.0/MingDitScale)
	x = c.Add(x, modulated(a, 1))
	h = modulated(norm(x, "ffn_norm1", 1), 2)
	// the up projection's input times mingOutScale, so that silu(gate) up is made small (it passed
	// fp16's range on the HTP for the caption's rows); the post norm does not see it
	f := c.SwiGLU(c.MulMat(w("feed_forward.w1"), h), c.MulMat(w("feed_forward.w3"), c.Scale(h, mingOutScale)))
	f = norm(c.MulMat(w("feed_forward.w2"), f), "ffn_norm2", 1.0/MingDitScale)
	return c.Add(x, modulated(f, 3))
}
