package ggmldec

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/onnx"
)

// ESAMArch is the GGUF architecture of WriteEfficientSAMGGUF's files: EfficientSAM's image encoder
// (a ViT at 1024 x 1024 and its neck).
const ESAMArch = "efficientsam"

// ESAMConfig is the encoder's shape (GGUF metadata, JSON).
type ESAMConfig struct {
	Hidden, Heads, Layers, Grid, Patch, Out int
	Eps, NeckEps                            float64
}

// ESAMPatchIn is a patch's values the patch embedding takes: 3 x 16 x 16 (channel, row, column).
const ESAMPatchIn = 768

// WriteEfficientSAMGGUF writes the image encoder of EfficientSAM's ONNX export at path
// (efficientsam_{ti,s}_encoder.onnx) as a GGUF at out. The linear layers' weights, held under
// the ONNX file's own names, are taken by the MatMul nodes that read them
// (/image_encoder/blocks.N/attn/qkv/MatMul ...), transposed to (out, in), in Q8_0; the patch
// embedding's kernel as a matrix of a patch's values; the position embedding resized to the
// patch grid as the graph's Resize does (cubic, a = -0.75, half_pixel), F32; the neck's 1 x 1
// convolution as a matrix, its 3 x 3 one as a kernel (F32), its layer norms' weights.
func WriteEfficientSAMGGUF(path, out string) error {
	g, err := onnx.Load(path)
	if err != nil {
		return err
	}
	init := func(name string) (*onnx.Tensor, error) {
		t, ok := g.Init[name]
		if !ok {
			return nil, fmt.Errorf("ggmldec: %s has no initializer %s", path, name)
		}
		return t, nil
	}
	byNode := map[string]*onnx.Node{}
	for _, n := range g.Nodes {
		byNode[n.Name] = n
	}
	// a MatMul node's weight (its second input, (in, out)) transposed to (out, in)
	matmul := func(node string) ([]float32, []int, error) {
		n, ok := byNode[node]
		if !ok || len(n.In) < 2 {
			return nil, nil, fmt.Errorf("ggmldec: no MatMul %s", node)
		}
		t, err := init(n.In[1])
		if err != nil {
			return nil, nil, err
		}
		in, o := t.Shape[0], t.Shape[1]
		v := t.Values()
		w := make([]float32, in*o)
		for i := range in {
			for j := range o {
				w[j*in+i] = float32(v[i*o+j])
			}
		}
		return w, []int{o, in}, nil
	}
	f32 := func(t *onnx.Tensor) []float32 {
		v := t.Values()
		out := make([]float32, len(v))
		for i, x := range v {
			out[i] = float32(x)
		}
		return out
	}
	pe, err := init("model.image_encoder.patch_embed.proj.weight")
	if err != nil {
		return err
	}
	cfg := ESAMConfig{Hidden: pe.Shape[0], Patch: pe.Shape[2], Grid: 1024 / pe.Shape[2], Out: 256, Eps: 1e-6, NeckEps: 1e-6}
	for {
		if _, ok := g.Init[fmt.Sprintf("model.image_encoder.blocks.%d.norm1.weight", cfg.Layers)]; !ok {
			break
		}
		cfg.Layers++
	}
	cfg.Heads = cfg.Hidden / 64
	if n, ok := byNode["/image_encoder/blocks.0/norm1/LayerNormalization"]; ok {
		cfg.Eps = n.Float("epsilon", 1e-5)
	}
	if n, ok := byNode["/image_encoder/neck/neck.1/Constant_1"]; ok {
		if a, ok := n.Attrs["value"]; ok && a.T != nil && len(a.T.Values()) == 1 {
			cfg.NeckEps = a.T.Values()[0]
		}
	}
	if n, ok := byNode["/image_encoder/neck/neck.0/Conv"]; ok {
		if t, err := init(n.In[1]); err == nil {
			cfg.Out = t.Shape[0]
		}
	}
	var w gguf.Writer
	w.KV("general.architecture", ESAMArch)
	cj, _ := json.Marshal(cfg)
	w.KV(ESAMArch+".config", string(cj))
	add := func(name string, shape []int, q bool, x []float32) error {
		n := 1
		for _, d := range shape {
			n *= d
		}
		if len(x) != n {
			return fmt.Errorf("ggmldec: %s: %d values for %v", name, len(x), shape)
		}
		typ := gguf.F32
		if q {
			typ = gguf.Q8_0
		}
		return w.Tensor(name, shape, typ, gguf.Size(typ, n), func(o io.Writer) error {
			if q {
				_, err := o.Write(ggml.QuantizeQ8_0(x))
				return err
			}
			return binary.Write(o, binary.LittleEndian, x)
		})
	}
	addInit := func(name, from string) error {
		t, err := init(from)
		if err != nil {
			return err
		}
		return add(name, []int{len(t.Values())}, false, f32(t))
	}
	d := cfg.Hidden
	if err := add("patch_embed.weight", []int{d, ESAMPatchIn}, true, f32(pe)); err != nil {
		return err
	}
	if err := addInit("patch_embed.bias", "model.image_encoder.patch_embed.proj.bias"); err != nil {
		return err
	}
	// the position embedding: the Resize of the patch grid's
	var posName string
	if n, ok := byNode["/image_encoder/Resize"]; ok {
		posName = n.In[0]
	}
	pt, err := init(posName)
	if err != nil {
		return err
	}
	pos := resizeCubic(f32(pt), d, pt.Shape[2], pt.Shape[3], cfg.Grid, cfg.Grid) // (d, G, G)
	tok := make([]float32, cfg.Grid*cfg.Grid*d)                                  // (G*G, d), token major
	for c := range d {
		for p := range cfg.Grid * cfg.Grid {
			tok[p*d+c] = pos[c*cfg.Grid*cfg.Grid+p]
		}
	}
	if err := add("pos_embed", []int{cfg.Grid * cfg.Grid, d}, false, tok); err != nil {
		return err
	}
	for il := range cfg.Layers {
		p := fmt.Sprintf("blocks.%d.", il)
		src := "model.image_encoder." + p
		for _, nm := range []string{"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "attn.qkv.bias", "attn.proj.bias", "mlp.fc1.bias", "mlp.fc2.bias"} {
			if err := addInit(p+nm, src+nm); err != nil {
				return err
			}
		}
		for _, mm := range []struct{ name, node string }{
			{"attn.qkv.weight", "attn/qkv/MatMul"}, {"attn.proj.weight", "attn/proj/MatMul"},
			{"mlp.fc1.weight", "mlp/fc1/MatMul"}, {"mlp.fc2.weight", "mlp/fc2/MatMul"},
		} {
			x, shape, err := matmul(fmt.Sprintf("/image_encoder/blocks.%d/%s", il, mm.node))
			if err != nil {
				return err
			}
			if err := add(p+mm.name, shape, shape[1]%32 == 0, x); err != nil {
				return err
			}
		}
	}
	// the neck: conv 1 x 1, LayerNorm2d, conv 3 x 3, LayerNorm2d (their weights the Mul and Add
	// nodes' initializers)
	n0, err := init("model.image_encoder.neck.0.weight")
	if err != nil {
		return err
	}
	if err := add("neck.0.weight", []int{n0.Shape[0], n0.Shape[1]}, n0.Shape[1]%32 == 0, f32(n0)); err != nil {
		return err
	}
	n2, err := init("model.image_encoder.neck.2.weight")
	if err != nil {
		return err
	}
	if err := add("neck.2.weight", n2.Shape, false, f32(n2)); err != nil {
		return err
	}
	for _, ln := range []string{"neck.1", "neck.3"} {
		for _, part := range []struct{ node, name string }{{"Mul", "weight"}, {"Add_1", "bias"}} {
			n, ok := byNode[fmt.Sprintf("/image_encoder/neck/%s/%s", ln, part.node)]
			if !ok {
				return fmt.Errorf("ggmldec: no neck node %s/%s", ln, part.node)
			}
			name := n.In[0]
			if _, ok := g.Init[name]; !ok {
				name = n.In[1]
			}
			if err := addInit(ln+"."+part.name, name); err != nil {
				return err
			}
		}
	}
	return w.Write(out)
}

// resizeCubic is x (c, h, w) resized to (c, H, W) as ONNX's Resize of mode cubic (a = -0.75),
// half_pixel, the edges clamped: torch's bicubic interpolate without align_corners.
func resizeCubic(x []float32, c, h, w, H, W int) []float32 {
	const a = -0.75
	cubic := func(t float64) float64 {
		t = math.Abs(t)
		switch {
		case t <= 1:
			return (a+2)*t*t*t - (a+3)*t*t + 1
		case t < 2:
			return a*t*t*t - 5*a*t*t + 8*a*t - 4*a
		}
		return 0
	}
	type tap struct {
		i [4]int
		f [4]float64
	}
	taps := func(n, in int) []tap {
		t := make([]tap, n)
		s := float64(in) / float64(n)
		for o := range n {
			src := (float64(o)+0.5)*s - 0.5
			i0 := int(math.Floor(src))
			fr := src - float64(i0)
			for k := range 4 {
				t[o].i[k] = min(max(i0-1+k, 0), in-1)
				t[o].f[k] = cubic(float64(k-1) - fr)
			}
		}
		return t
	}
	ty, tx := taps(H, h), taps(W, w)
	out := make([]float32, c*H*W)
	for ch := range c {
		p := x[ch*h*w:]
		for oy, a := range ty {
			for ox, b := range tx {
				var s float64
				for i := range 4 {
					for j := range 4 {
						s += a.f[i] * b.f[j] * float64(p[a.i[i]*w+b.i[j]])
					}
				}
				out[(ch*H+oy)*W+ox] = float32(s)
			}
		}
	}
	return out
}

// ESAMEncoder is EfficientSAM's image encoder on one backend.
type ESAMEncoder struct {
	Cfg  ESAMConfig
	l    *ggml.Lib
	be   ggml.Backend
	cpu  ggml.Backend
	file *gguf.File
	wctx *ggml.Ctx
	wbuf ggml.Buffer
	w    map[string]ggml.Tensor

	sch     *ggml.Scheduler
	c       *ggml.Ctx
	g       ggml.Graph
	in, out ggml.Tensor
	Time    time.Duration
}

// OpenEfficientSAM loads a WriteEfficientSAMGGUF file onto be.
func OpenEfficientSAM(l *ggml.Lib, be ggml.Backend, path string) (*ESAMEncoder, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	if a := f.String("general.architecture"); a != ESAMArch {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s is not a %s GGUF (%s)", path, ESAMArch, a)
	}
	m := &ESAMEncoder{l: l, be: be, file: f}
	if err := json.Unmarshal([]byte(f.String(ESAMArch+".config")), &m.Cfg); err != nil {
		f.Close()
		return nil, err
	}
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
	if m.sch, err = l.NewScheduler([]ggml.Backend{be, m.cpu}, graphNodes); err != nil {
		m.Close()
		return nil, err
	}
	if err := m.build(); err != nil {
		m.Close()
		return nil, err
	}
	return m, nil
}

// Close frees everything.
func (m *ESAMEncoder) Close() {
	if m.c != nil {
		m.c.Free()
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

func (m *ESAMEncoder) wt(name string) ggml.Tensor {
	t, ok := m.w[name]
	if !ok {
		panic("ggmldec: no weight " + name)
	}
	return t
}

// build makes the graph: the patch rows' product, the position embedding, the blocks (layer
// norm, attention of heads of 64, exact GELU MLP), the neck; the embedding (Out, Grid, Grid)
// channel major.
func (m *ESAMEncoder) build() error {
	cfg := m.Cfg
	c, err := m.l.NewCtx(4096, graphNodes)
	if err != nil {
		return err
	}
	gr := c.Graph(graphNodes)
	d, n, gs := int64(cfg.Hidden), int64(cfg.Grid*cfg.Grid), int64(cfg.Grid)
	nh := int64(cfg.Heads)
	hd := d / nh
	eps := float32(cfg.Eps)
	ln := func(x ggml.Tensor, name string, e float32) ggml.Tensor {
		return c.Add(c.Mul(c.Norm(x, e), m.wt(name+".weight")), m.wt(name+".bias"))
	}
	lin := func(x ggml.Tensor, name string) ggml.Tensor {
		return c.Add(c.MulMat(m.wt(name+".weight"), x), m.wt(name+".bias"))
	}
	m.in = c.Input(c.New2D(ggml.F32, ESAMPatchIn, n))
	x := c.Add(lin(m.in, "patch_embed"), m.wt("pos_embed"))
	for il := range cfg.Layers {
		p := fmt.Sprintf("blocks.%d.", il)
		qkv := lin(ln(x, p+"norm1", eps), p+"attn.qkv") // [3d, n]
		es := m.l.RowSize(qkv.Type, 1)
		head := func(j int64) ggml.Tensor {
			t := c.View3D(qkv, hd, nh, n, uintptr(hd)*es, qkv.Nb[1], uintptr(j*d)*es)
			return c.Permute(c.Cont(t), 0, 2, 1, 3)
		}
		o := c.FlashAttn(head(0), c.Cast(head(1), ggml.F16), c.Cast(head(2), ggml.F16), nil, float32(1/math.Sqrt(float64(hd))))
		x = c.Add(x, lin(c.Reshape2D(o, d, n), p+"attn.proj"))
		x = c.Add(x, lin(c.GELUErf(lin(ln(x, p+"norm2", eps), p+"mlp.fc1")), p+"mlp.fc2"))
	}
	// the neck, its layer norms over the channels of each position (the rows here)
	ne := float32(cfg.NeckEps)
	o := int64(cfg.Out)
	y := c.MulMat(m.wt("neck.0.weight"), x) // [out, n]
	y = c.Add(c.Mul(c.Norm(y, ne), m.wt("neck.1.weight")), m.wt("neck.1.bias"))
	img := c.Cont(c.Permute(c.Reshape3D(y, o, gs, gs), 2, 0, 1, 3)) // [W, H, C]
	img = c.Conv2DDirect(m.wt("neck.2.weight"), img, 1, 1, 1, 1, 1, 1)
	y = c.Reshape2D(c.Cont(c.Permute(img, 1, 2, 0, 3)), o, n) // [C, n]
	y = c.Add(c.Mul(c.Norm(y, ne), m.wt("neck.3.weight")), m.wt("neck.3.bias"))
	m.out = c.Cont(c.Permute(c.Reshape3D(y, o, gs, gs), 2, 0, 1, 3)) // [W, H, C]: channel major
	c.Expand(gr, c.Output(m.out))
	m.c, m.g = c, gr
	return m.sch.Alloc(gr)
}

// Embed is the encoder of a picture's patch rows (Grid*Grid rows of ESAMPatchIn normalized
// values): its embedding, Out x Grid x Grid channel major.
func (m *ESAMEncoder) Embed(patches []float32) ([]float32, error) {
	n := m.Cfg.Grid * m.Cfg.Grid
	if len(patches) != n*ESAMPatchIn {
		return nil, fmt.Errorf("ggmldec: %d patch values, not %d rows of %d", len(patches), n, ESAMPatchIn)
	}
	t0 := time.Now()
	ggml.Set(m.l, m.in, patches)
	if err := m.sch.Compute(m.g); err != nil {
		return nil, err
	}
	out := make([]float32, m.Cfg.Out*n)
	ggml.Get(m.l, m.out, out)
	m.Time += time.Since(t0)
	return out, nil
}

// Splits is the graph's parts by backend (1: all on the device).
func (m *ESAMEncoder) Splits() int { return m.sch.Splits() }
