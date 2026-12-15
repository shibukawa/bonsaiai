package ggmldec

import (
	"encoding/binary"
	"fmt"
	"io"
	"maps"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// DinoArch is the GGUF architecture of WriteDinoGGUF's files: a DINOv2 backbone (Depth Anything
// 3's, MoGe-2's).
const DinoArch = "dinov2"

// DinoPatchIn is a patch's values the patch embedding takes: 3 x 14 x 14, padded (the host's rows,
// depth.PatchRows).
const DinoPatchIn = 640

// WriteDinoGGUF writes the DINOv2 backbone of the checkpoint in dir (model.safetensors), its
// tensors under prefix, as a GGUF at out with the prefix dropped: the patch embedding's kernel as
// a matrix of a patch's padded values (channel, row, column), the blocks' matrices in Q8_0 with
// each layer scale folded into the projection before it (attn.proj, mlp.fc2: weights and bias),
// the rest in F32 (pos_embed as the checkpoint holds it, interpolated per picture size by the
// host).
func WriteDinoGGUF(dir, prefix, out string) error {
	st, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return err
	}
	defer st.Close()
	return WriteDinoGGUFFrom(stSource{st}, prefix, out, nil, nil)
}

// DinoSource is a checkpoint's tensors: their names, and a tensor's values and shape.
type DinoSource interface {
	Names() []string
	Tensor(name string) ([]float32, []int, error)
}

type stSource struct{ st *safetensors.File }

func (s stSource) Names() []string { return s.st.Names() }
func (s stSource) Tensor(name string) ([]float32, []int, error) {
	t, ok := s.st.Lookup(name)
	if !ok {
		return nil, nil, fmt.Errorf("no tensor %s", name)
	}
	x, err := s.st.Float32(name)
	return x, t.Shape, err
}

// WriteDinoGGUFFrom is WriteDinoGGUF of a checkpoint src, the tensors of extra besides (by their
// names in the GGUF, from their names in src: MoGe-2's projections and scale head) in Q8_0 when
// matrices, else F32.
func WriteDinoGGUFFrom(src DinoSource, prefix, out string, extra, kv map[string]string) error {
	var w gguf.Writer
	w.KV("general.architecture", DinoArch)
	for _, k := range slices.Sorted(maps.Keys(kv)) {
		w.KV(DinoArch+"."+k, kv[k])
	}
	add := func(name string, shape []int, q bool, v func() ([]float32, error)) error {
		n := 1
		for _, d := range shape {
			n *= d
		}
		typ := gguf.F32
		if q {
			typ = gguf.Q8_0
		}
		return w.Tensor(name, shape, typ, gguf.Size(typ, n), func(o io.Writer) error {
			x, err := v()
			if err != nil {
				return err
			}
			if len(x) != n {
				return fmt.Errorf("%d values for %v", len(x), shape)
			}
			if q {
				_, err = o.Write(ggml.QuantizeQ8_0(x))
				return err
			}
			return binary.Write(o, binary.LittleEndian, x)
		})
	}
	tensor := func(name string) ([]float32, error) {
		x, _, err := src.Tensor(name)
		return x, err
	}
	shapeOf := func(name string) []int {
		_, sh, _ := src.Tensor(name)
		return sh
	}
	get := func(name string) func() ([]float32, error) {
		return func() ([]float32, error) { return tensor(prefix + name) }
	}
	// scaled is a projection's weights (or bias) times its layer scale ls by output row
	scaled := func(name, ls string, cols int) func() ([]float32, error) {
		return func() ([]float32, error) {
			x, err := tensor(prefix + name)
			if err != nil {
				return nil, err
			}
			g, err := tensor(prefix + ls)
			if err != nil {
				return nil, err
			}
			for r := range g {
				for k := range cols {
					x[r*cols+k] *= g[r]
				}
			}
			return x, nil
		}
	}
	var names []string
	for _, n := range src.Names() {
		if strings.HasPrefix(n, prefix) {
			names = append(names, strings.TrimPrefix(n, prefix))
		}
	}
	slices.Sort(names)
	if !slices.Contains(names, "patch_embed.proj.weight") {
		return fmt.Errorf("ggmldec: no DINOv2 backbone under %s", prefix)
	}
	for _, name := range names {
		t := struct{ Shape []int }{shapeOf(prefix + name)}
		var err error
		switch {
		case strings.HasSuffix(name, ".ls1.gamma") || strings.HasSuffix(name, ".ls2.gamma") || name == "mask_token" || strings.Contains(name, "register"):
			continue // folded (layer scales), or not read
		case name == "patch_embed.proj.weight":
			e := t.Shape[0]
			err = add(name, []int{e, DinoPatchIn}, true, func() ([]float32, error) {
				x, err := tensor(prefix + name)
				if err != nil {
					return nil, err
				}
				k := len(x) / e
				out := make([]float32, e*DinoPatchIn)
				for o := range e {
					copy(out[o*DinoPatchIn:], x[o*k:(o+1)*k])
				}
				return out, nil
			})
		case strings.HasSuffix(name, "attn.proj.weight") || strings.HasSuffix(name, "attn.proj.bias"):
			b := strings.TrimSuffix(name, ".attn.proj.weight")
			b = strings.TrimSuffix(b, ".attn.proj.bias")
			cols := 1
			if len(t.Shape) == 2 {
				cols = t.Shape[1]
			}
			err = add(name, t.Shape, len(t.Shape) == 2, scaled(name, b+".ls1.gamma", cols))
		case strings.HasSuffix(name, "mlp.fc2.weight") || strings.HasSuffix(name, "mlp.fc2.bias"):
			b := strings.TrimSuffix(name, ".mlp.fc2.weight")
			b = strings.TrimSuffix(b, ".mlp.fc2.bias")
			cols := 1
			if len(t.Shape) == 2 {
				cols = t.Shape[1]
			}
			err = add(name, t.Shape, len(t.Shape) == 2, scaled(name, b+".ls2.gamma", cols))
		default:
			shape := t.Shape
			n := 1
			for _, d := range shape {
				n *= d
			}
			if shape[0] == 1 && len(shape) > 1 {
				shape = shape[1:] // cls_token, camera_token, pos_embed: their batch of one dropped
			}
			q := len(shape) == 2 && shape[1]%32 == 0 && shape[0] > 2 && strings.Contains(name, "blocks.")
			err = add(name, shape, q, get(name))
		}
		if err != nil {
			return fmt.Errorf("ggmldec: %s: %w", name, err)
		}
	}
	keys := make([]string, 0, len(extra))
	for k := range extra {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, k := range keys {
		from := extra[k]
		shape := shapeOf(from)
		q := len(shape) == 2 && shape[1]%32 == 0 && shape[0] > 2
		if err := add(k, shape, q, func() ([]float32, error) { return tensor(from) }); err != nil {
			return fmt.Errorf("ggmldec: %s: %w", k, err)
		}
	}
	return w.Write(out)
}

// DinoConfig is a DINOv2 backbone's shape at one picture size (depth's mil.Config): the blocks it
// runs, the features it outputs and the any-view settings (-1 off): from AltStart the odd blocks
// attend "globally" (every patch at one rope position) and the camera token replaces the class
// token's row, from QKNormStart layer norms of q and k by head, from RopeStart a 2-D rope;
// CatToken puts the last local block's output beside each normed feature.
type DinoConfig struct {
	GH, GW                           int // the patch grid
	Hidden, Heads, Layers            int
	OutLayers                        []int
	AltStart, QKNormStart, RopeStart int
	CatToken                         bool
	// MoGe-2's encoder after the backbone (MoGeDim > 0): the out layers' features through their
	// output projections, summed, MoGeDim wide; in the class token's row the scale head (dims
	// MoGeScale, ReLU between) of the last feature's class token, zeros after
	MoGeDim   int
	MoGeScale []int
}

// Tokens is the class token and the patches.
func (c DinoConfig) Tokens() int { return 1 + c.GH*c.GW }

// DinoViT is a DINOv2 backbone on one backend (WriteDinoGGUF's weights), its graph of one picture
// size.
type DinoViT struct {
	Cfg  DinoConfig
	l    *ggml.Lib
	be   ggml.Backend
	cpu  ggml.Backend
	file *gguf.File
	wctx *ggml.Ctx
	wbuf ggml.Buffer
	w    map[string]ggml.Tensor

	sch *ggml.Scheduler
	g   *dinoGraph
	pos []float32 // the position embedding of this size, the class token and the bias added

	Time time.Duration
}

type dinoGraph struct {
	zeros                      ggml.Tensor // MoGe-2's row 0 after the scale head's outputs
	c                          *ggml.Ctx
	g                          ggml.Graph
	in, pos, rows, cols, fl, y ggml.Tensor
	rowsV, colsV               []int32
}

// OpenDinoViT loads a WriteDinoGGUF file onto be for pictures of cfg's grid; pos is the position
// embedding interpolated to it (Tokens x Hidden, the class token's row first: depth's mil.PosEmbed).
func OpenDinoViT(l *ggml.Lib, be ggml.Backend, path string, cfg DinoConfig, pos []float32) (*DinoViT, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	if a := f.String("general.architecture"); a != DinoArch {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s is not a %s GGUF (%s)", path, DinoArch, a)
	}
	e, n := cfg.Hidden, cfg.Tokens()
	if len(pos) != n*e {
		f.Close()
		return nil, fmt.Errorf("ggmldec: a position embedding of %d values for %d tokens of %d", len(pos), n, e)
	}
	m := &DinoViT{Cfg: cfg, l: l, be: be, file: f}
	if m.wctx, m.wbuf, m.w, err = loadTensors(l, be, f, f.Names()); err != nil {
		m.Close()
		return nil, err
	}
	// the class token's row and the patch embedding's bias, added on the host
	cls, err := f.Float32("cls_token")
	if err != nil {
		m.Close()
		return nil, err
	}
	bias, err := f.Float32("patch_embed.proj.bias")
	if err != nil {
		m.Close()
		return nil, err
	}
	m.pos = slices.Clone(pos)
	for t := range n {
		for j := range e {
			if t == 0 {
				m.pos[j] += cls[j]
			} else {
				m.pos[t*e+j] += bias[j]
			}
		}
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
	if m.sch, err = l.NewScheduler([]ggml.Backend{be, m.cpu}, graphNodes); err != nil {
		m.Close()
		return nil, err
	}
	return m, nil
}

// Close frees everything.
func (m *DinoViT) Close() {
	if m.g != nil {
		m.g.c.Free()
	}
	if m.sch != nil {
		m.sch.Free()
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

func (m *DinoViT) wt(name string) ggml.Tensor {
	t, ok := m.w[name]
	if !ok {
		panic("ggmldec: no weight " + name)
	}
	return t
}

// FeatDim is a feature's width: the hidden size, twice it with CatToken.
func (m *DinoViT) FeatDim() int {
	if m.Cfg.CatToken {
		return 2 * m.Cfg.Hidden
	}
	return m.Cfg.Hidden
}

// Features is the backbone of a picture's patch rows (Tokens rows of DinoPatchIn, the class
// token's row zeros): each out layer's feature side by side, token major (Tokens x 4 FeatDim, as
// depth's converted ViT outputs them).
func (m *DinoViT) Features(patches []float32) ([]float32, error) {
	n := m.Cfg.Tokens()
	if len(patches) != n*DinoPatchIn {
		return nil, fmt.Errorf("ggmldec: %d patch values, not %d rows of %d", len(patches), n, DinoPatchIn)
	}
	t0 := time.Now()
	if m.g == nil {
		if err := m.build(); err != nil {
			return nil, err
		}
	}
	g := m.g
	ggml.Set(m.l, g.in, patches)
	ggml.Set(m.l, g.pos, m.pos)
	if g.zeros != nil {
		ggml.Set(m.l, g.zeros, make([]float32, g.zeros.Ne[0]))
	}
	if g.rows != nil {
		ggml.Set(m.l, g.rows, g.rowsV)
		ggml.Set(m.l, g.cols, g.colsV)
		ggml.Set(m.l, g.fl, make([]int32, n)) // flat: every patch at (1, 1), the camera at (0, 0)
	}
	if err := m.sch.Compute(g.g); err != nil {
		return nil, err
	}
	out := make([]float32, g.y.Ne[0]*g.y.Ne[1])
	ggml.Get(m.l, g.y, out)
	m.Time += time.Since(t0)
	return out, nil
}

// build makes the graph (depth's mil.FeatList).
func (m *DinoViT) build() error {
	cfg := m.Cfg
	c, err := m.l.NewCtx(16384, graphNodes)
	if err != nil {
		return err
	}
	gr := c.Graph(graphNodes)
	e, n := int64(cfg.Hidden), int64(cfg.Tokens())
	nh := int64(cfg.Heads)
	hd := e / nh
	g := &dinoGraph{c: c, g: gr}
	g.in = c.Input(c.New2D(ggml.F32, DinoPatchIn, n))
	g.pos = c.Input(c.New2D(ggml.F32, e, n))
	x := c.Add(c.MulMat(m.wt("patch_embed.proj.weight"), g.in), g.pos)
	ln := func(x ggml.Tensor, name string, eps float32) ggml.Tensor {
		return c.Add(c.Mul(c.Norm(x, eps), m.wt(name+".weight")), m.wt(name+".bias"))
	}
	if cfg.RopeStart >= 0 {
		g.rows = c.Input(c.New1D(ggml.I32, n))
		g.cols = c.Input(c.New1D(ggml.I32, n))
		g.fl = c.Input(c.New1D(ggml.I32, n))
		g.rowsV, g.colsV = make([]int32, n), make([]int32, n)
		for t := 1; t < int(n); t++ {
			g.rowsV[t] = int32((t-1)/cfg.GW + 1)
			g.colsV[t] = int32((t-1)%cfg.GW + 1)
		}
	}
	// the rope of RotaryPositionEmbedding2D: the first 32 dims of a head turned by the row, the
	// last 32 by the column (rotate_half in each), frequency 100
	rope := ggml.Rope{Dims: 32, Mode: ggml.RopeNeoX, FreqBase: 100, FreqScale: 1, AttnFactor: 1}
	turn := func(t, rows, cols ggml.Tensor) ggml.Tensor {
		es := m.l.RowSize(t.Type, 1)
		a := c.Cont(c.View3D(t, 32, nh, n, t.Nb[1], t.Nb[2], 0))
		b := c.Cont(c.View3D(t, 32, nh, n, t.Nb[1], t.Nb[2], 32*es))
		return c.Concat(c.RopeExt(a, rows, nil, &rope), c.RopeExt(b, cols, nil, &rope), 0)
	}
	var feats []ggml.Tensor
	local := x
	for i := range cfg.Layers {
		p := fmt.Sprintf("blocks.%d.", i)
		glob := cfg.AltStart >= 0 && i >= cfg.AltStart && i%2 == 1
		if cfg.AltStart >= 0 && i == cfg.AltStart {
			// the reference view's camera token in the class token's row
			cam := c.View2D(m.wt("camera_token"), e, 1, m.wt("camera_token").Nb[1], 0)
			x = c.Concat(cam, c.View2D(x, e, n-1, x.Nb[1], x.Nb[1]), 1)
		}
		h := ln(x, p+"norm1", 1e-6)
		qkv := c.Add(c.MulMat(m.wt(p+"attn.qkv.weight"), h), m.wt(p+"attn.qkv.bias")) // [3e, n]
		es := m.l.RowSize(qkv.Type, 1)
		head := func(j int64, norm string) ggml.Tensor {
			t := c.Cont(c.View3D(qkv, hd, nh, n, uintptr(hd)*es, qkv.Nb[1], uintptr(j*e)*es))
			if norm == "" {
				return t
			}
			if cfg.QKNormStart >= 0 && i >= cfg.QKNormStart {
				t = c.Add(c.Mul(c.Norm(t, 1e-5), m.wt(p+"attn."+norm+".weight")), m.wt(p+"attn."+norm+".bias"))
			}
			if cfg.RopeStart >= 0 && i >= cfg.RopeStart {
				if glob {
					t = turn(t, g.fl, g.fl)
				} else {
					t = turn(t, g.rows, g.cols)
				}
			}
			return t
		}
		q, k, v := head(0, "q_norm"), head(1, "k_norm"), head(2, "")
		perm := func(t ggml.Tensor) ggml.Tensor { return c.Permute(t, 0, 2, 1, 3) }
		o := c.FlashAttn(perm(q), perm(c.Cast(k, ggml.F16)), perm(c.Cast(v, ggml.F16)), nil, float32(1/math.Sqrt(float64(hd))))
		x = c.Add(x, c.Add(c.MulMat(m.wt(p+"attn.proj.weight"), c.Reshape2D(o, e, n)), m.wt(p+"attn.proj.bias")))
		h = ln(x, p+"norm2", 1e-6)
		f := c.GELUErf(c.Add(c.MulMat(m.wt(p+"mlp.fc1.weight"), h), m.wt(p+"mlp.fc1.bias")))
		x = c.Add(x, c.Add(c.MulMat(m.wt(p+"mlp.fc2.weight"), f), m.wt(p+"mlp.fc2.bias")))
		if !glob {
			local = x
		}
		if slices.Contains(cfg.OutLayers, i) {
			nx := ln(x, "norm", 1e-6)
			if cfg.CatToken {
				nx = c.Concat(local, nx, 0)
			}
			feats = append(feats, nx)
		}
	}
	var y ggml.Tensor
	if cfg.MoGeDim > 0 {
		y = m.moge(c, g, feats)
	} else {
		y = feats[0]
		for _, f := range feats[1:] {
			y = c.Concat(y, f, 0)
		}
	}
	y = c.Cont(y)
	c.Expand(gr, c.Output(y))
	g.y = y
	m.g = g
	return m.sch.Alloc(gr)
}

// moge is MoGe-2's encoder after the backbone (moge's mil.Vit): the projections' sum, the scale
// head's outputs in row 0.
func (m *DinoViT) moge(c *ggml.Ctx, g *dinoGraph, feats []ggml.Tensor) ggml.Tensor {
	cfg := m.Cfg
	dim, e, n := int64(cfg.MoGeDim), int64(cfg.Hidden), int64(cfg.Tokens())
	var f ggml.Tensor
	for i, nx := range feats {
		p := fmt.Sprintf("output_projections.%d.", i)
		y := c.Add(c.MulMat(m.wt(p+"weight"), nx), m.wt(p+"bias"))
		if f == nil {
			f = y
		} else {
			f = c.Add(f, y)
		}
	}
	last := feats[len(feats)-1]
	h := c.View2D(last, e, 1, last.Nb[1], 0) // the class token's
	for j := 0; j+1 < len(cfg.MoGeScale); j++ {
		p := fmt.Sprintf("scale_head.%d.", 2*j)
		h = c.Add(c.MulMat(m.wt(p+"weight"), h), m.wt(p+"bias"))
		if j+2 < len(cfg.MoGeScale) {
			h = c.ReLU(h)
		}
	}
	g.zeros = c.Input(c.New2D(ggml.F32, dim-h.Ne[0], 1))
	row0 := c.Concat(h, g.zeros, 0)
	return c.Concat(row0, c.View2D(f, dim, n-1, f.Nb[1], f.Nb[1]), 1)
}

// Splits is the graph's parts by backend (1: all on the device).
func (m *DinoViT) Splits() int { return m.sch.Splits() }
