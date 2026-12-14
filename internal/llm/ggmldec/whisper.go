package ggmldec

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/llm/whisper"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// WhisperArch is the GGUF architecture of WriteWhisperGGUF's files; the checkpoint's config.json
// is their metadata whisper.config.
const WhisperArch = "whisper"

// WriteWhisperGGUF writes the Whisper checkpoint in dir (config.json, model.safetensors) as a
// GGUF at out, its tensors named as the checkpoint's: the linear layers' weights and the token
// embeddings (the output layer too) in Q8_0, the convolutions' kernels in F16, the rest (biases,
// norms, position embeddings) in F32. proj_out, tied to the token embeddings, is left out.
func WriteWhisperGGUF(dir, out string) error {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return err
	}
	if _, err := whisper.ParseConfig(raw); err != nil {
		return err
	}
	st, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return err
	}
	defer st.Close()
	var w gguf.Writer
	w.KV("general.architecture", WhisperArch)
	w.KV("whisper.config", string(raw))
	names := st.Names()
	slices.Sort(names)
	for _, name := range names {
		if name == "proj_out.weight" {
			continue
		}
		t, _ := st.Lookup(name)
		n := 1
		for _, d := range t.Shape {
			n *= d
		}
		typ := gguf.F32
		switch {
		case len(t.Shape) == 3:
			typ = gguf.F16 // the convolutions' kernels (ggml_conv_1d's im2col is F16)
		case len(t.Shape) == 2 && t.Shape[1]%32 == 0 && !strings.Contains(name, "embed_positions"):
			typ = gguf.Q8_0
		}
		name := name
		err := w.Tensor(name, t.Shape, typ, gguf.Size(typ, n), func(o io.Writer) error {
			v, err := st.Float32(name)
			if err != nil {
				return err
			}
			switch typ {
			case gguf.Q8_0:
				_, err = o.Write(ggml.QuantizeQ8_0(v))
			case gguf.F16:
				b := make([]uint16, len(v))
				for i, x := range v {
					b[i] = ggml.F32ToF16(x)
				}
				err = binary.Write(o, binary.LittleEndian, b)
			default:
				err = binary.Write(o, binary.LittleEndian, v)
			}
			return err
		})
		if err != nil {
			return err
		}
	}
	return w.Write(out)
}

// Whisper is a Whisper checkpoint on one backend: the encoder's graph, which also writes each
// decoder layer's cross attention keys and values (f16), and the decoder's of a token a call
// over its own f16 KV cache (TargetPositions).
type Whisper struct {
	Cfg *whisper.Config
	l   *ggml.Lib
	be  ggml.Backend
	cpu ggml.Backend

	file *gguf.File
	wctx *ggml.Ctx
	wbuf ggml.Buffer
	w    map[string]ggml.Tensor
	sctx *ggml.Ctx
	sbuf ggml.Buffer
	// kc, vc are each decoder layer's self attention cache, xk, xv its cross attention's keys and
	// values ([DModel, positions] f16)
	kc, vc, xk, xv map[int]ggml.Tensor

	esch, dsch *ggml.Scheduler
	enc        *wGraph
	dec        *wGraph
	at         int // the decoder's next position

	// EncodeTime and Steps time the encoder and the decoder's calls.
	EncodeTime, StepTime time.Duration
	Steps                int
}

type wGraph struct {
	kv     int
	c      *ggml.Ctx
	g      ggml.Graph
	in     ggml.Tensor // the mel frames, or the decoder's rows
	pos    ggml.Tensor // the decoder's cache rows (I64)
	mask   ggml.Tensor
	logits ggml.Tensor
	// Cohere's: the cross attention's mask of the clip's positions, the rope's position
	xmask, rpos ggml.Tensor
}

// OpenWhisper loads a WriteWhisperGGUF file onto be.
func OpenWhisper(l *ggml.Lib, be ggml.Backend, path string) (*Whisper, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	if a := f.String("general.architecture"); a != WhisperArch {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s is not a %s GGUF (%s)", path, WhisperArch, a)
	}
	cfg, err := whisper.ParseConfig([]byte(f.String("whisper.config")))
	if err != nil {
		f.Close()
		return nil, err
	}
	m := &Whisper{Cfg: cfg, l: l, be: be, file: f,
		kc: map[int]ggml.Tensor{}, vc: map[int]ggml.Tensor{}, xk: map[int]ggml.Tensor{}, xv: map[int]ggml.Tensor{}}
	if m.wctx, m.wbuf, m.w, err = loadTensors(l, be, f, f.Names()); err != nil {
		m.Close()
		return nil, err
	}
	c, err := l.NewCtx(4*cfg.DecoderLayers+2, 1)
	if err != nil {
		m.Close()
		return nil, err
	}
	m.sctx = c
	d := int64(cfg.DModel)
	for il := range cfg.DecoderLayers {
		m.kc[il] = c.New2D(ggml.F16, d, int64(cfg.TargetPositions))
		m.vc[il] = c.New2D(ggml.F16, d, int64(cfg.TargetPositions))
		m.xk[il] = c.New2D(ggml.F16, d, int64(cfg.SourcePositions))
		m.xv[il] = c.New2D(ggml.F16, d, int64(cfg.SourcePositions))
	}
	if m.sbuf, err = c.Alloc(be); err != nil {
		m.Close()
		return nil, err
	}
	l.ClearBuffer(m.sbuf, 0)
	cd, err := l.DeviceByName("CPU")
	if err != nil {
		m.Close()
		return nil, err
	}
	if m.cpu, err = l.Open(cd); err != nil {
		m.Close()
		return nil, err
	}
	if m.esch, err = l.NewScheduler([]ggml.Backend{be, m.cpu}, graphNodes); err != nil {
		m.Close()
		return nil, err
	}
	if m.dsch, err = l.NewScheduler([]ggml.Backend{be, m.cpu}, graphNodes); err != nil {
		m.Close()
		return nil, err
	}
	// the first graphs pay the backend's one-time work (about 1.9 s for the encoder's on HTP0):
	// at loading, not on the first clip
	if err := m.Encode(make([]float32, m.Frames()*cfg.MelBins)); err != nil {
		m.Close()
		return nil, err
	}
	if _, err := m.Step(0); err != nil {
		m.Close()
		return nil, err
	}
	m.Reset()
	m.EncodeTime, m.StepTime, m.Steps = 0, 0, 0
	return m, nil
}

// Close frees everything.
func (m *Whisper) Close() {
	for _, g := range []*wGraph{m.enc, m.dec} {
		if g != nil {
			g.c.Free()
		}
	}
	for _, s := range []*ggml.Scheduler{m.esch, m.dsch} {
		if s != nil {
			s.Free()
		}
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

func (m *Whisper) wt(name string) ggml.Tensor {
	t, ok := m.w[name]
	if !ok {
		panic("ggmldec: no weight " + name)
	}
	return t
}

// ln is a LayerNorm of the weights NAME.weight and NAME.bias.
func (m *Whisper) ln(c *ggml.Ctx, x ggml.Tensor, name string) ggml.Tensor {
	return c.Add(c.Mul(c.Norm(x, 1e-5), m.wt(name+".weight")), m.wt(name+".bias"))
}

// linear is NAME.weight times x, plus NAME.bias when there is one.
func (m *Whisper) linear(c *ggml.Ctx, x ggml.Tensor, name string) ggml.Tensor {
	y := c.MulMat(m.wt(name+".weight"), x)
	if b, ok := m.w[name+".bias"]; ok {
		y = c.Add(y, b)
	}
	return y
}

// attend is the attention of q (DModel, n) over k and v (DModel or f16 caches of rows), heads of
// HEAD, scaled by 1/sqrt(head): (DModel, n).
func (m *Whisper) attend(c *ggml.Ctx, q, k, v, mask ggml.Tensor, heads int) ggml.Tensor {
	d := q.Ne[0]
	hd := d / int64(heads)
	q3 := c.Reshape3D(q, hd, int64(heads), q.Ne[1])
	k3 := c.Reshape3D(k, hd, int64(heads), k.Ne[1])
	v3 := c.Reshape3D(v, hd, int64(heads), v.Ne[1])
	o := c.FlashAttn(c.Permute(q3, 0, 2, 1, 3), c.Permute(k3, 0, 2, 1, 3), c.Permute(v3, 0, 2, 1, 3), mask, float32(1/math.Sqrt(float64(hd))))
	return c.Reshape2D(o, d, q.Ne[1])
}

// Frames is the mel frames a window has (30 s).
func (m *Whisper) Frames() int { return 2 * m.Cfg.SourcePositions }

// Encode reads a window's log mel frames (frame major, Frames() x MelBins) and writes the cross
// attention's keys and values of every decoder layer.
func (m *Whisper) Encode(mel []float32) error {
	cfg := m.Cfg
	if len(mel) != m.Frames()*cfg.MelBins {
		return fmt.Errorf("ggmldec: %d mel values, not %d frames of %d", len(mel), m.Frames(), cfg.MelBins)
	}
	t0 := time.Now()
	if m.enc == nil {
		c, err := m.l.NewCtx(16384, graphNodes)
		if err != nil {
			return err
		}
		g := c.Graph(graphNodes)
		d, src := int64(cfg.DModel), int64(cfg.SourcePositions)
		in := c.Input(c.New2D(ggml.F32, int64(cfg.MelBins), int64(m.Frames())))
		p := "model.encoder."
		conv := func(x ggml.Tensor, name string, stride int) ggml.Tensor {
			y := c.Conv1D(m.wt(p+name+".weight"), x, stride, 1, 1) // (time, D)
			return c.GELU(c.Add(y, c.Reshape2D(m.wt(p+name+".bias"), 1, d)))
		}
		x := conv(c.Cont(c.Transpose(in)), "conv1", 1)
		x = conv(x, "conv2", 2)
		x = c.Add(c.Cont(c.Transpose(x)), m.wt(p+"embed_positions.weight")) // (D, src)
		for il := range cfg.EncoderLayers {
			l := fmt.Sprintf("%slayers.%d.", p, il)
			h := m.ln(c, x, l+"self_attn_layer_norm")
			q := m.linear(c, h, l+"self_attn.q_proj")
			k := c.Cast(m.linear(c, h, l+"self_attn.k_proj"), ggml.F16)
			v := c.Cast(m.linear(c, h, l+"self_attn.v_proj"), ggml.F16)
			x = c.Add(x, m.linear(c, m.attend(c, q, k, v, nil, cfg.EncoderHeads), l+"self_attn.out_proj"))
			h = m.ln(c, x, l+"final_layer_norm")
			x = c.Add(x, m.linear(c, c.GELU(m.linear(c, h, l+"fc1")), l+"fc2"))
		}
		x = m.ln(c, x, p+"layer_norm")
		for il := range cfg.DecoderLayers {
			l := fmt.Sprintf("model.decoder.layers.%d.encoder_attn.", il)
			c.Expand(g, c.Cpy(c.Cast(m.linear(c, x, l+"k_proj"), ggml.F16), c.Reshape2D(m.xk[il], d, src)))
			c.Expand(g, c.Cpy(c.Cast(m.linear(c, x, l+"v_proj"), ggml.F16), c.Reshape2D(m.xv[il], d, src)))
		}
		m.enc = &wGraph{c: c, g: g, in: in}
		if err := m.esch.Alloc(g); err != nil {
			return err
		}
	}
	ggml.Set(m.l, m.enc.in, mel)
	if err := m.esch.Compute(m.enc.g); err != nil {
		return err
	}
	m.l.Sync(m.be)
	m.EncodeTime += time.Since(t0)
	return nil
}

// EncoderSplits is the encoder graph's parts by backend (1: all on the device).
func (m *Whisper) EncoderSplits() int { return m.esch.Splits() }

// DecoderSplits is the decoder graph's.
func (m *Whisper) DecoderSplits() int { return m.dsch.Splits() }

// Reset starts the decoder at position 0.
func (m *Whisper) Reset() { m.at = 0 }

// Pos is the decoder's next position, Positions its last plus one.
func (m *Whisper) Pos() int       { return m.at }
func (m *Whisper) Positions() int { return m.Cfg.TargetPositions }

// Step reads token id at the decoder's next position and returns the logits after it.
func (m *Whisper) Step(id int32) ([]float32, error) {
	cfg := m.Cfg
	if m.at >= cfg.TargetPositions {
		return nil, fmt.Errorf("ggmldec: past the decoder's %d positions", cfg.TargetPositions)
	}
	if id < 0 || int(id) >= cfg.VocabSize {
		return nil, fmt.Errorf("ggmldec: token %d out of the vocabulary", id)
	}
	t0 := time.Now()
	d := cfg.DModel
	emb, err := m.file.Float32Range("model.decoder.embed_tokens.weight", int(id)*d, int(id+1)*d)
	if err != nil {
		return nil, err
	}
	pe, err := m.file.Float32Range("model.decoder.embed_positions.weight", m.at*d, (m.at+1)*d)
	if err != nil {
		return nil, err
	}
	for i := range emb {
		emb[i] += pe[i]
	}
	kv := min(cfg.TargetPositions, (m.at+1+63)/64*64)
	if m.dec == nil || m.dec.kv != kv {
		if m.dec != nil {
			m.dec.c.Free()
			m.dec = nil
		}
		if err := m.buildStep(kv); err != nil {
			return nil, err
		}
	}
	g := m.dec
	ggml.Set(m.l, g.in, emb)
	ggml.Set(m.l, g.pos, []int64{int64(m.at)})
	ggml.Set(m.l, g.mask, causalMask(1, kv, 0, m.at, 0, 0))
	if err := m.dsch.Compute(g.g); err != nil {
		return nil, err
	}
	out := make([]float32, cfg.VocabSize)
	ggml.Get(m.l, g.logits, out)
	m.at++
	m.StepTime += time.Since(t0)
	m.Steps++
	return out, nil
}

// buildStep makes the decoder's graph of a token whose self attention reads kv cache rows.
func (m *Whisper) buildStep(kv int) error {
	cfg := m.Cfg
	c, err := m.l.NewCtx(4096, graphNodes)
	if err != nil {
		return err
	}
	g := c.Graph(graphNodes)
	d := int64(cfg.DModel)
	in := c.Input(c.New2D(ggml.F32, d, 1))
	pos := c.Input(c.New1D(ggml.I64, 1))
	mask := c.Input(c.New2D(ggml.F16, int64(kv), 1))
	f16 := m.l.RowSize(ggml.F16, d)
	x := in
	for il := range cfg.DecoderLayers {
		l := fmt.Sprintf("model.decoder.layers.%d.", il)
		h := m.ln(c, x, l+"self_attn_layer_norm")
		q := m.linear(c, h, l+"self_attn.q_proj")
		kc := c.SetRows(m.kc[il], m.linear(c, h, l+"self_attn.k_proj"), pos)
		vc := c.SetRows(m.vc[il], m.linear(c, h, l+"self_attn.v_proj"), pos)
		c.Expand(g, kc)
		c.Expand(g, vc)
		k := c.View2D(kc, d, int64(kv), f16, 0)
		v := c.View2D(vc, d, int64(kv), f16, 0)
		x = c.Add(x, m.linear(c, m.attend(c, q, k, v, mask, cfg.DecoderHeads), l+"self_attn.out_proj"))
		h = m.ln(c, x, l+"encoder_attn_layer_norm")
		q = m.linear(c, h, l+"encoder_attn.q_proj")
		x = c.Add(x, m.linear(c, m.attend(c, q, m.xk[il], m.xv[il], nil, cfg.DecoderHeads), l+"encoder_attn.out_proj"))
		h = m.ln(c, x, l+"final_layer_norm")
		x = c.Add(x, m.linear(c, c.GELU(m.linear(c, h, l+"fc1")), l+"fc2"))
	}
	x = m.ln(c, x, "model.decoder.layer_norm")
	logits := c.MulMat(m.wt("model.decoder.embed_tokens.weight"), x)
	c.Expand(g, c.Output(logits))
	m.dec = &wGraph{kv: kv, c: c, g: g, in: in, pos: pos, mask: mask, logits: logits}
	return m.dsch.Alloc(g)
}
