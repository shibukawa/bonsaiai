package ggmldec

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// SiglipArch is the GGUF architecture of WriteSiglipGGUF's files.
const SiglipArch = "siglip"

// Names of WriteSiglipGGUF's tensors made from the checkpoint's: the pooling head's attention
// split from torch's in_proj, and its query (the probe through the query projection) computed.
const (
	siglipHead      = "vision_model.head.attention."
	siglipHeadQuery = siglipHead + "query"
	// SiglipTokenTable is the text tower's token embedding table, read on the host
	SiglipTokenTable = "text_model.embeddings.token_embedding.weight"
)

// WriteSiglipGGUF writes the SigLIP 2 checkpoint in dir (model.safetensors) as a GGUF at out,
// its tensors named as the checkpoint's but for the vision tower's patch embedding (its kernel
// as a matrix of the patch's values, channel, row, column) and the pooling head (the attention's
// k_proj, v_proj and out_proj, and its query): the matrices in Q8_0 (the token table too, read on
// the host), the rest in F32.
func WriteSiglipGGUF(dir, out string) error {
	st, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return err
	}
	defer st.Close()
	var w gguf.Writer
	w.KV("general.architecture", SiglipArch)
	add := func(name string, shape []int, v func() ([]float32, error)) error {
		n := 1
		for _, d := range shape {
			n *= d
		}
		typ := gguf.F32
		if len(shape) == 2 && shape[1]%32 == 0 && shape[0] > 1 && !strings.Contains(name, "position_embedding") {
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
			if typ == gguf.Q8_0 {
				_, err = o.Write(ggml.QuantizeQ8_0(x))
				return err
			}
			return binary.Write(o, binary.LittleEndian, x)
		})
	}
	get := func(name string) func() ([]float32, error) {
		return func() ([]float32, error) { return st.Float32(name) }
	}
	rows := func(name string, from, to, width int) func() ([]float32, error) {
		return func() ([]float32, error) { return st.Float32Range(name, from*width, to*width) }
	}
	names := st.Names()
	slices.Sort(names)
	for _, name := range names {
		t, _ := st.Lookup(name)
		switch {
		case strings.HasSuffix(name, "patch_embedding.weight"):
			// (E, 3, P, P) as (E, 3 P P): a patch's values (channel, row, column) a row
			err = add(name, []int{t.Shape[0], t.Shape[1] * t.Shape[2] * t.Shape[3]}, get(name))
		case strings.HasPrefix(name, "vision_model.head.attention.in_proj_weight"):
			e := t.Shape[1]
			for i, p := range []string{"q_proj", "k_proj", "v_proj"} {
				if p == "q_proj" {
					continue
				}
				if err = add(siglipHead+p+".weight", []int{e, e}, rows(name, i*e, (i+1)*e, e)); err != nil {
					break
				}
			}
			if err == nil {
				err = add(siglipHeadQuery, []int{e}, func() ([]float32, error) {
					return siglipQuery(st, e)
				})
			}
		case strings.HasPrefix(name, "vision_model.head.attention.in_proj_bias"):
			e := t.Shape[0] / 3
			for i, p := range []string{"k_proj", "v_proj"} {
				if err = add(siglipHead+p+".bias", []int{e}, rows(name, i+1, i+2, e)); err != nil {
					break
				}
			}
		case name == "vision_model.head.probe":
			// in the query
		case name == "logit_scale" || name == "logit_bias":
			var v []float32
			if v, err = st.Float32(name); err == nil {
				if len(v) != 1 {
					err = fmt.Errorf("%d values", len(v))
				} else {
					w.KV(SiglipArch+"."+name, v[0])
				}
			}
		default:
			err = add(name, t.Shape, get(name))
		}
		if err != nil {
			return fmt.Errorf("ggmldec: %s: %w", name, err)
		}
	}
	return w.Write(out)
}

// siglipQuery is the pooling head's query: the probe through in_proj's first E rows, plus their
// bias.
func siglipQuery(st *safetensors.File, e int) ([]float32, error) {
	probe, err := st.Float32("vision_model.head.probe")
	if err != nil {
		return nil, err
	}
	wq, err := st.Float32Range("vision_model.head.attention.in_proj_weight", 0, e*e)
	if err != nil {
		return nil, err
	}
	bq, err := st.Float32Range("vision_model.head.attention.in_proj_bias", 0, e)
	if err != nil {
		return nil, err
	}
	q := make([]float32, e)
	for j := range e {
		s := float64(bq[j])
		for k := range e {
			s += float64(probe[k]) * float64(wq[j*e+k])
		}
		q[j] = float32(s)
	}
	return q, nil
}

// SiglipTower is a tower's size.
type SiglipTower struct {
	Hidden, Heads, Layers int
	Eps                   float32
}

// SiglipConfig is what the graphs of a SigLIP 2 need: its towers, the vision tower's patches
// (of PatchIn values), the text tower's tokens a text and the texts a call.
type SiglipConfig struct {
	Vision, Text      SiglipTower
	Patches, PatchIn  int
	TextLen, Labels   int
	Projection, Vocab int
}

// Siglip is a SigLIP 2 on one backend: the vision tower's graph of a picture's patches and the
// text tower's of Labels texts.
type Siglip struct {
	Cfg SiglipConfig
	l   *ggml.Lib
	be  ggml.Backend
	cpu ggml.Backend

	file *gguf.File
	wctx *ggml.Ctx
	wbuf ggml.Buffer
	w    map[string]ggml.Tensor

	vsch, tsch *ggml.Scheduler
	vg, tg     *wGraph
	VisionTime time.Duration
	TextTime   time.Duration
}

// OpenSiglip loads a WriteSiglipGGUF file onto be (the token table stays in the file).
func OpenSiglip(l *ggml.Lib, be ggml.Backend, path string, cfg SiglipConfig) (*Siglip, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	if a := f.String("general.architecture"); a != SiglipArch {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s is not a %s GGUF (%s)", path, SiglipArch, a)
	}
	m := &Siglip{Cfg: cfg, l: l, be: be, file: f}
	names := slices.DeleteFunc(f.Names(), func(n string) bool { return n == SiglipTokenTable })
	if m.wctx, m.wbuf, m.w, err = loadTensors(l, be, f, names); err != nil {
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
	if m.vsch, err = l.NewScheduler([]ggml.Backend{be, m.cpu}, graphNodes); err != nil {
		m.Close()
		return nil, err
	}
	if m.tsch, err = l.NewScheduler([]ggml.Backend{be, m.cpu}, graphNodes); err != nil {
		m.Close()
		return nil, err
	}
	return m, nil
}

// Close frees everything.
func (m *Siglip) Close() {
	for _, g := range []*wGraph{m.vg, m.tg} {
		if g != nil {
			g.c.Free()
		}
	}
	for _, s := range []*ggml.Scheduler{m.vsch, m.tsch} {
		if s != nil {
			s.Free()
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

func (m *Siglip) wt(name string) ggml.Tensor {
	t, ok := m.w[name]
	if !ok {
		panic("ggmldec: no weight " + name)
	}
	return t
}

func (m *Siglip) ln(c *ggml.Ctx, x ggml.Tensor, name string, eps float32) ggml.Tensor {
	return c.Add(c.Mul(c.Norm(x, eps), m.wt(name+".weight")), m.wt(name+".bias"))
}

func (m *Siglip) linear(c *ggml.Ctx, x ggml.Tensor, name string) ggml.Tensor {
	return c.Add(c.MulMat(m.wt(name+".weight"), x), m.wt(name+".bias"))
}

// attend is the attention of each of seqs sequences (x's rows, n of them each) over itself,
// unmasked: q (D, n seqs) against k and v, heads of D/heads, scaled by 1/sqrt(head).
func (m *Siglip) attend(c *ggml.Ctx, q, k, v ggml.Tensor, heads, n, seqs int) ggml.Tensor {
	d := q.Ne[0]
	hd := d / int64(heads)
	four := func(t ggml.Tensor, rows int) ggml.Tensor {
		return c.Permute(c.Reshape4D(t, hd, int64(heads), int64(rows), int64(seqs)), 0, 2, 1, 3)
	}
	qn := int(q.Ne[1]) / seqs
	o := c.FlashAttn(four(q, qn), four(c.Cast(k, ggml.F16), n), four(c.Cast(v, ggml.F16), n), nil, float32(1/math.Sqrt(float64(hd))))
	return c.Reshape2D(o, d, int64(qn*seqs))
}

// block is an encoder layer (SiglipEncoderLayer): pre norm attention and GELU (tanh) MLP.
func (m *Siglip) block(c *ggml.Ctx, x ggml.Tensor, p string, t SiglipTower, n, seqs int) ggml.Tensor {
	h := m.ln(c, x, p+"layer_norm1", t.Eps)
	o := m.attend(c, m.linear(c, h, p+"self_attn.q_proj"), m.linear(c, h, p+"self_attn.k_proj"), m.linear(c, h, p+"self_attn.v_proj"), t.Heads, n, seqs)
	x = c.Add(x, m.linear(c, o, p+"self_attn.out_proj"))
	h = m.ln(c, x, p+"layer_norm2", t.Eps)
	return c.Add(x, m.linear(c, c.GELU(m.linear(c, h, p+"mlp.fc1")), p+"mlp.fc2"))
}

// Image is the vision tower of a picture's patches (Patches rows of PatchIn values): its
// embedding before normalizing (Vision.Hidden).
func (m *Siglip) Image(patches []float32) ([]float32, error) {
	cfg := m.Cfg
	if len(patches) != cfg.Patches*cfg.PatchIn {
		return nil, fmt.Errorf("ggmldec: %d patch values, not %d of %d", len(patches), cfg.Patches, cfg.PatchIn)
	}
	t0 := time.Now()
	if m.vg == nil {
		c, err := m.l.NewCtx(8192, graphNodes)
		if err != nil {
			return nil, err
		}
		g := c.Graph(graphNodes)
		v := cfg.Vision
		in := c.Input(c.New2D(ggml.F32, int64(cfg.PatchIn), int64(cfg.Patches)))
		const p = "vision_model."
		x := c.Add(m.linear(c, in, p+"embeddings.patch_embedding"), m.wt(p+"embeddings.position_embedding.weight"))
		for il := range v.Layers {
			x = m.block(c, x, fmt.Sprintf("%sencoder.layers.%d.", p, il), v, cfg.Patches, 1)
		}
		x = m.ln(c, x, p+"post_layernorm", v.Eps)
		// the pooling head: its query against the patches, out_proj, then a residual MLP
		q := c.Reshape2D(m.wt(siglipHeadQuery), int64(v.Hidden), 1)
		o := m.attend(c, q, m.linear(c, x, siglipHead+"k_proj"), m.linear(c, x, siglipHead+"v_proj"), v.Heads, cfg.Patches, 1)
		y := m.linear(c, o, siglipHead+"out_proj")
		h := m.ln(c, y, p+"head.layernorm", v.Eps)
		y = c.Add(y, m.linear(c, c.GELU(m.linear(c, h, p+"head.mlp.fc1")), p+"head.mlp.fc2"))
		c.Expand(g, c.Output(y))
		m.vg = &wGraph{c: c, g: g, in: in, logits: y}
		if err := m.vsch.Alloc(g); err != nil {
			return nil, err
		}
	}
	ggml.Set(m.l, m.vg.in, patches)
	if err := m.vsch.Compute(m.vg.g); err != nil {
		return nil, err
	}
	out := make([]float32, cfg.Vision.Hidden)
	ggml.Get(m.l, m.vg.logits, out)
	m.VisionTime += time.Since(t0)
	return out, nil
}

// TokenRows are the token table's rows of ids (TextLen of each of Labels texts), the text
// tower's input.
func (m *Siglip) TokenRows(ids []int32) ([]float32, error) {
	return tableRows(m.file, SiglipTokenTable, m.Cfg.Text.Hidden, m.Cfg.Vocab, ids)
}

// Texts is the text tower of Labels texts' token rows (TextLen rows of Text.Hidden each, text
// after text; TokenRows): each text's embedding before normalizing (Projection), text after text.
func (m *Siglip) Texts(rows []float32) ([]float32, error) {
	cfg := m.Cfg
	e, n, b := cfg.Text.Hidden, cfg.TextLen, cfg.Labels
	if len(rows) != e*n*b {
		return nil, fmt.Errorf("ggmldec: %d token values, not %d texts of %d rows of %d", len(rows), b, n, e)
	}
	t0 := time.Now()
	if m.tg == nil {
		c, err := m.l.NewCtx(8192, graphNodes)
		if err != nil {
			return nil, err
		}
		g := c.Graph(graphNodes)
		t := cfg.Text
		in := c.Input(c.New2D(ggml.F32, int64(e), int64(n*b)))
		const p = "text_model."
		x := c.Reshape2D(c.Add(c.Reshape3D(in, int64(e), int64(n), int64(b)), m.wt(p+"embeddings.position_embedding.weight")), int64(e), int64(n*b))
		for il := range t.Layers {
			x = m.block(c, x, fmt.Sprintf("%sencoder.layers.%d.", p, il), t, n, b)
		}
		x3 := c.Reshape3D(x, int64(e), int64(n), int64(b))
		last := c.Cont(c.View2D(x3, int64(e), int64(b), x3.Nb[2], uintptr(n-1)*x3.Nb[1])) // each text's last token
		y := m.linear(c, m.ln(c, last, p+"final_layer_norm", t.Eps), p+"head")
		c.Expand(g, c.Output(y))
		m.tg = &wGraph{c: c, g: g, in: in, logits: y}
		if err := m.tsch.Alloc(g); err != nil {
			return nil, err
		}
	}
	ggml.Set(m.l, m.tg.in, rows)
	if err := m.tsch.Compute(m.tg.g); err != nil {
		return nil, err
	}
	out := make([]float32, cfg.Projection*b)
	ggml.Get(m.l, m.tg.logits, out)
	m.TextTime += time.Since(t0)
	return out, nil
}

// Logit is the checkpoint's logit_scale (before exp) and logit_bias.
func (m *Siglip) Logit() (scale, bias float64, err error) {
	scale, ok := m.file.Number(SiglipArch + ".logit_scale")
	bias, ok2 := m.file.Number(SiglipArch + ".logit_bias")
	if !ok || !ok2 {
		return 0, 0, fmt.Errorf("ggmldec: the GGUF has no %s.logit_scale and logit_bias", SiglipArch)
	}
	return scale, bias, nil
}

// Splits are the graphs' parts by backend, vision then text (1: all on the device).
func (m *Siglip) Splits() (int, int) { return m.vsch.Splits(), m.tsch.Splits() }
