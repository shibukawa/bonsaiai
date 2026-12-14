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
	"github.com/shibukawa/bonsaiai/internal/llm/cohereasr"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// CohereArch is the GGUF architecture of WriteCohereGGUF's files.
const CohereArch = "cohere_asr_v2"

// Cohere Transcribe 2's tensor names (cohereasr's).
const (
	cohereEncP      = "encoder."
	cohereDec       = "transf_decoder._decoder."
	cohereEmbed     = cohereDec + "embedding.token_embedding.weight"
	cohereBridge    = cohereDec + "encoder_bridge.weight"
	cohereBNEps     = 1e-5 // nn.BatchNorm1d's, the convolution module's norm
	cohereDWFolded  = "conv.depthwise_folded.weight"
	cohereDWBiasFld = "conv.depthwise_folded.bias"
)

// WriteCohereGGUF writes the Cohere Transcribe 2 checkpoint in dir (config.json,
// model.safetensors) as a GGUF at out: its tensors under the checkpoint's names, the linear
// layers' and the pointwise convolutions' weights as matrices in Q8_0 (the token embeddings too,
// the tied output layer), the subsampling's 3x3 kernels and the norms in F32; each convolution
// module's depthwise kernel with its batch norm's running statistics folded in
// (conv.depthwise_folded.weight and .bias, F32). config.json is its metadata. The word timestamp
// heads (aux_ctc) and the feature extractor's tables are left out.
func WriteCohereGGUF(dir, out string) error {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return err
	}
	cfg, err := cohereasr.ParseConfig(raw)
	if err != nil {
		return err
	}
	st, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return err
	}
	defer st.Close()
	var w gguf.Writer
	w.KV("general.architecture", CohereArch)
	w.KV(CohereArch+".config", string(raw))
	add := func(name string, shape []int, typ gguf.Type, v func() ([]float32, error)) error {
		n := 1
		for _, d := range shape {
			n *= d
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
	names := st.Names()
	slices.Sort(names)
	d, k := cfg.Enc.HiddenSize, cfg.Enc.ConvKernel
	for _, name := range names {
		t, _ := st.Lookup(name)
		switch {
		case strings.HasPrefix(name, "aux_ctc.") || strings.HasPrefix(name, "preprocessor.") || strings.HasSuffix(name, "num_batches_tracked"):
			continue
		case strings.Contains(name, ".conv.batch_norm.") || strings.Contains(name, ".conv.depthwise_conv."):
			if !strings.HasSuffix(name, "conv.depthwise_conv.weight") {
				continue // folded with the kernel
			}
			p := strings.TrimSuffix(name, "conv.depthwise_conv.weight")
			taps, bias, err := cohereFold(st, p, d, k, cfg.Enc.ConvolutionBias)
			if err != nil {
				return fmt.Errorf("ggmldec: %s: %w", name, err)
			}
			if err := add(p+cohereDWFolded, []int{d, k}, gguf.F32, func() ([]float32, error) { return taps, nil }); err != nil {
				return err
			}
			if err := add(p+cohereDWBiasFld, []int{d}, gguf.F32, func() ([]float32, error) { return bias, nil }); err != nil {
				return err
			}
			continue
		}
		shape := t.Shape
		// a 1x1 convolution's (or a pointwise one's) kernel as its matrix
		if len(shape) >= 3 && shape[len(shape)-1] == 1 && (len(shape) == 3 || shape[len(shape)-2] == 1) {
			shape = shape[:2]
		}
		typ := gguf.F32
		if len(shape) == 2 && shape[1]%32 == 0 && shape[0] > 1 && !strings.HasSuffix(name, "_norm.weight") {
			typ = gguf.Q8_0
		}
		if err := add(name, shape, typ, get(name)); err != nil {
			return fmt.Errorf("ggmldec: %s: %w", name, err)
		}
	}
	return w.Write(out)
}

// cohereFold is a convolution module's depthwise kernel (d channels of k taps) with its batch
// norm's running statistics folded into it: (conv(h) - mean) / sqrt(var + eps) * weight + bias.
func cohereFold(st *safetensors.File, p string, d, k int, convBias bool) ([]float32, []float32, error) {
	dw, err := st.Float32(p + "conv.depthwise_conv.weight")
	if err != nil {
		return nil, nil, err
	}
	get := func(n string) ([]float32, error) { return st.Float32(p + "conv.batch_norm." + n) }
	bw, err := get("weight")
	if err != nil {
		return nil, nil, err
	}
	bb, err := get("bias")
	if err != nil {
		return nil, nil, err
	}
	mean, err := get("running_mean")
	if err != nil {
		return nil, nil, err
	}
	variance, err := get("running_var")
	if err != nil {
		return nil, nil, err
	}
	var cb []float32
	if convBias {
		if cb, err = st.Float32(p + "conv.depthwise_conv.bias"); err != nil {
			return nil, nil, err
		}
	}
	taps := make([]float32, d*k)
	bias := make([]float32, d)
	for ch := range d {
		s := float64(bw[ch]) / math.Sqrt(float64(variance[ch])+cohereBNEps)
		for j := range k {
			taps[ch*k+j] = float32(float64(dw[ch*k+j]) * s)
		}
		b := -float64(mean[ch])
		if cb != nil {
			b += float64(cb[ch])
		}
		bias[ch] = float32(b*s + float64(bb[ch]))
	}
	return taps, bias, nil
}

// Cohere is Cohere Transcribe 2 on one backend: the encoder's graph of a chunk of up to Frames
// mel frames (the rest masked, as the converted programs), which writes each decoder layer's
// cross attention keys and values (f16), and the decoder's graph of a token a call.
type Cohere struct {
	Cfg *cohereasr.Config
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
	// values ([hidden, positions] f16)
	kc, vc, xk, xv map[int]ggml.Tensor

	frames, n  int // the encoder's mel frames and positions
	valid      int // the last chunk's positions
	esch, dsch *ggml.Scheduler
	enc        *cohereEnc
	dec        *wGraph
	at         int

	EncodeTime, StepTime time.Duration
	Steps                int
}

type cohereEnc struct {
	c                       *ggml.Ctx
	g                       ggml.Graph
	in, m1, m2, m3, pm, kmk ggml.Tensor
	zeros, pos              ggml.Tensor
}

// CohereFrames is the mel frames of the encoder's chunk (the converted programs' audio-frames).
const CohereFrames = 3500

// cohereSteps is the decoder's positions (the converted decoder's cache).
const cohereSteps = 512

// OpenCohere loads a WriteCohereGGUF file onto be.
func OpenCohere(l *ggml.Lib, be ggml.Backend, path string) (*Cohere, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	if a := f.String("general.architecture"); a != CohereArch {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s is not a %s GGUF (%s)", path, CohereArch, a)
	}
	cfg, err := cohereasr.ParseConfig([]byte(f.String(CohereArch + ".config")))
	if err != nil {
		f.Close()
		return nil, err
	}
	m := &Cohere{Cfg: cfg, l: l, be: be, file: f, frames: CohereFrames, n: cohereasr.Tokens(CohereFrames),
		kc: map[int]ggml.Tensor{}, vc: map[int]ggml.Tensor{}, xk: map[int]ggml.Tensor{}, xv: map[int]ggml.Tensor{}}
	if m.wctx, m.wbuf, m.w, err = loadTensors(l, be, f, f.Names()); err != nil {
		m.Close()
		return nil, err
	}
	dc := cfg.Dec
	c, err := l.NewCtx(4*dc.NumLayers+2, 1)
	if err != nil {
		m.Close()
		return nil, err
	}
	m.sctx = c
	kvd := int64(dc.NumKVHeads * dc.HeadDim)
	xd := int64(dc.NumHeads * dc.HeadDim)
	for il := range dc.NumLayers {
		m.kc[il] = c.New2D(ggml.F16, kvd, cohereSteps)
		m.vc[il] = c.New2D(ggml.F16, kvd, cohereSteps)
		m.xk[il] = c.New2D(ggml.F16, xd, int64(m.n))
		m.xv[il] = c.New2D(ggml.F16, xd, int64(m.n))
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
	// the first graphs' one-time work at loading, not on the first clip
	if err := m.Encode(make([]float32, 8*cfg.Enc.MelBins), 8); err != nil {
		m.Close()
		return nil, err
	}
	if _, err := m.Step(int32(cfg.StartToken)); err != nil {
		m.Close()
		return nil, err
	}
	m.Reset()
	m.EncodeTime, m.StepTime, m.Steps = 0, 0, 0
	return m, nil
}

// Close frees everything.
func (m *Cohere) Close() {
	if m.enc != nil {
		m.enc.c.Free()
	}
	if m.dec != nil {
		m.dec.c.Free()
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

func (m *Cohere) wt(name string) ggml.Tensor {
	t, ok := m.w[name]
	if !ok {
		panic("ggmldec: no weight " + name)
	}
	return t
}

// linear is NAME.weight times x, plus NAME.bias when there is one.
func (m *Cohere) linear(c *ggml.Ctx, x ggml.Tensor, name string) ggml.Tensor {
	y := c.MulMat(m.wt(name+".weight"), x)
	if b, ok := m.w[name+".bias"]; ok {
		y = c.Add(y, b)
	}
	return y
}

func (m *Cohere) rms(c *ggml.Ctx, x ggml.Tensor, name string, eps float64) ggml.Tensor {
	return c.Mul(c.RMSNorm(x, float32(eps)), m.wt(name))
}

// Frames is the mel frames of a chunk the encoder takes.
func (m *Cohere) Frames() int { return m.frames }

// Encode reads a chunk's log mel frames (frame major, mel bins wide), of which the first valid
// are the clip's, and writes the cross attention's keys and values of every decoder layer.
func (m *Cohere) Encode(feats []float32, valid int) error {
	ec := m.Cfg.Enc
	mels := ec.MelBins
	if valid <= 0 || valid > m.frames || len(feats) < valid*mels {
		return fmt.Errorf("ggmldec: %d valid mel frames of %d (%d values)", valid, m.frames, len(feats))
	}
	t0 := time.Now()
	if m.enc == nil {
		if err := m.buildEncoder(); err != nil {
			return err
		}
	}
	e := m.enc
	x := make([]float32, m.frames*mels)
	copy(x, feats[:valid*mels])
	ggml.Set(m.l, e.in, x)
	half := func(t int) int { return (t + 1) / 2 }
	ones := func(n, k int) []float32 {
		v := make([]float32, n)
		for i := range k {
			v[i] = 1
		}
		return v
	}
	t1, t2 := half(m.frames), half(half(m.frames))
	v1, v2, v3 := half(valid), half(half(valid)), cohereasr.Tokens(valid)
	ggml.Set(m.l, e.m1, ones(t1, v1))
	ggml.Set(m.l, e.m2, ones(t2, v2))
	ggml.Set(m.l, e.m3, ones(m.n, v3))
	ggml.Set(m.l, e.pm, ones(m.n, v3))
	km := make([]uint16, m.n*m.n)
	for r := range m.n {
		for j := v3; j < m.n; j++ {
			km[r*m.n+j] = maskInf
		}
	}
	ggml.Set(m.l, e.kmk, km)
	// every input each call: the scheduler may lend an input's memory between calls
	ps := make([]int32, m.n)
	for i := range ps {
		ps[i] = int32(i)
	}
	ggml.Set(m.l, e.pos, ps)
	ggml.Set(m.l, e.zeros, make([]float32, e.zeros.Ne[0]*e.zeros.Ne[1]))
	if err := m.esch.Compute(e.g); err != nil {
		return err
	}
	m.l.Sync(m.be)
	m.valid = v3
	m.EncodeTime += time.Since(t0)
	return nil
}

// buildEncoder makes the encoder's graph: the subsampling's three stride 2 convolutions (each
// stage's output past the clip zeroed), the projection, the Conformer blocks (the keys and the
// convolution module's input past the clip masked), the final norm, the bridge to the decoder's
// width and each decoder layer's cross keys (normed by head) and values.
func (m *Cohere) buildEncoder() error {
	ec, dc := m.Cfg.Enc, m.Cfg.Dec
	c, err := m.l.NewCtx(65536, graphNodes)
	if err != nil {
		return err
	}
	g := c.Graph(graphNodes)
	mels, ch := int64(ec.MelBins), int64(ec.SubChannels)
	d, n := int64(ec.HiddenSize), int64(m.n)
	half := func(t int64) int64 { return (t + 1) / 2 }
	t1, t2 := half(int64(m.frames)), half(half(int64(m.frames)))
	e := &cohereEnc{c: c, g: g}
	e.in = c.Input(c.New4D(ggml.F32, mels, int64(m.frames), 1, 1)) // [mel, time, 1, 1]
	e.m1 = c.Input(c.New3D(ggml.F32, 1, t1, 1))
	e.m2 = c.Input(c.New3D(ggml.F32, 1, t2, 1))
	e.m3 = c.Input(c.New3D(ggml.F32, 1, n, 1))
	e.pm = c.Input(c.New2D(ggml.F32, 1, n))
	e.kmk = c.Input(c.New2D(ggml.F16, n, n))
	k := int64(ec.ConvKernel)
	pad := (k - 1) / 2
	e.zeros = c.Input(c.New3D(ggml.F32, pad, d, 1))
	p := cohereEncP + "pre_encode."
	bias := func(x ggml.Tensor, name string) ggml.Tensor {
		return c.Add(x, c.Reshape3D(m.wt(name), 1, 1, ch))
	}
	// [W, H, C] with C first, for the pointwise convolutions' matrix products, and back
	pointwise := func(x ggml.Tensor, name string) ggml.Tensor {
		w, h := x.Ne[0], x.Ne[1]
		y := c.Reshape2D(c.Cont(c.Permute(x, 1, 2, 0, 3)), ch, w*h) // [C, W*H]
		y = m.linear(c, y, name)
		return c.Cont(c.Permute(c.Reshape3D(y, ch, w, h), 2, 0, 1, 3)) // [W, H, C]
	}
	x := c.Conv2DDirect(m.wt(p+"conv.0.weight"), e.in, 2, 2, 1, 1, 1, 1) // [mel/2, t1, C]
	x = c.Mul(c.SiLU(bias(x, p+"conv.0.bias")), e.m1)
	x = c.Conv2DDwDirect(m.wt(p+"conv.2.weight"), x, 2, 2, 1, 1, 1, 1)
	x = c.Mul(c.SiLU(pointwise(bias(x, p+"conv.2.bias"), p+"conv.3")), e.m2)
	x = c.Conv2DDwDirect(m.wt(p+"conv.5.weight"), x, 2, 2, 1, 1, 1, 1)
	x = c.Mul(c.SiLU(pointwise(bias(x, p+"conv.5.bias"), p+"conv.6")), e.m3) // [F, n, C]
	f := x.Ne[0]
	x = c.Reshape2D(c.Cont(c.Permute(x, 0, 2, 1, 3)), f*ch, n) // channel major
	x = m.linear(c, x, p+"out")
	nh, hd := int64(ec.NumHeads), int64(ec.HeadDim)
	rope := ggml.Rope{Dims: int(hd), Mode: ggml.RopeNeoX, FreqBase: float32(ec.Rope.Theta), FreqScale: 1, AttnFactor: 1}
	pos := c.Input(c.New1D(ggml.I32, n))
	e.pos = pos
	eps := ec.RMSNormEps
	for il := range ec.NumLayers {
		l := fmt.Sprintf("%slayers.%d.", cohereEncP, il)
		ff := func(name string, h ggml.Tensor) ggml.Tensor {
			g := c.SiLU(m.linear(c, h, name+"gate_proj"))
			return m.linear(c, c.Mul(g, m.linear(c, h, name+"up_proj")), name+"down_proj")
		}
		x = c.Add(x, c.Scale(ff(l+"feed_forward1.", m.rms(c, x, l+"norm_feed_forward1.weight", eps)), 0.5))
		h := m.rms(c, x, l+"norm_self_att.weight", eps)
		a := l + "self_attn."
		heads := func(t ggml.Tensor, norm string) ggml.Tensor {
			t = c.Reshape3D(t, hd, nh, n)
			if norm != "" {
				t = c.RopeExt(c.Mul(c.RMSNorm(t, float32(eps)), m.wt(a+norm+".weight")), pos, nil, &rope)
			}
			return c.Permute(t, 0, 2, 1, 3)
		}
		q := heads(m.linear(c, h, a+"linear_q"), "q_norm")
		kk := heads(c.Cast(m.linear(c, h, a+"linear_k"), ggml.F32), "k_norm")
		v := heads(m.linear(c, h, a+"linear_v"), "")
		o := c.FlashAttn(q, c.Cast(kk, ggml.F16), c.Cast(v, ggml.F16), e.kmk, float32(1/math.Sqrt(float64(hd))))
		x = c.Add(x, m.linear(c, c.Reshape2D(o, hd*nh, n), a+"linear_out"))
		// the convolution module: pointwise_conv1's GLU, the positions past the clip zeroed, the
		// depthwise convolution (batch norm folded), SiLU, pointwise_conv2
		h = m.rms(c, x, l+"norm_conv.weight", eps)
		cv := l + "conv."
		pw := m.linear(c, h, cv+"pointwise_conv1") // [2d, n]
		val := c.View2D(pw, d, n, pw.Nb[1], 0)
		gate := c.View2D(pw, d, n, pw.Nb[1], uintptr(d)*m.l.RowSize(pw.Type, 1))
		h = c.Mul(c.Mul(val, c.Sigmoid(gate)), e.pm)
		ht := c.Transpose(c.Reshape3D(c.Cont(h), d, n, 1)) // [n, d, 1]
		in := c.Concat(c.Concat(e.zeros, ht, 0), e.zeros, 0)
		y := c.Reshape2D(c.SSMConv(in, m.wt(l+cohereDWFolded)), d, n)
		y = c.SiLU(c.Add(y, m.wt(l+cohereDWBiasFld)))
		x = c.Add(x, m.linear(c, y, cv+"pointwise_conv2"))
		x = c.Add(x, c.Scale(ff(l+"feed_forward2.", m.rms(c, x, l+"norm_feed_forward2.weight", eps)), 0.5))
	}
	x = m.rms(c, x, cohereEncP+"final_norm.weight", eps)
	br := c.MulMat(m.wt(cohereBridge), x) // [dec hidden, n]
	dnh, dhd := int64(dc.NumHeads), int64(dc.HeadDim)
	for il := range dc.NumLayers {
		l := fmt.Sprintf("%slayers.%d.cross_attention.", cohereDec, il)
		kx := c.Reshape3D(m.linear(c, br, l+"k_proj"), dhd, dnh, n)
		kx = c.Mul(c.RMSNorm(kx, float32(dc.RMSNormEps)), m.wt(l+"k_norm.weight"))
		c.Expand(g, c.Cpy(c.Cast(c.Reshape2D(kx, dhd*dnh, n), ggml.F16), m.xk[il]))
		c.Expand(g, c.Cpy(c.Cast(m.linear(c, br, l+"v_proj"), ggml.F16), m.xv[il]))
	}
	m.enc = e
	return m.esch.Alloc(g)
}

// EncoderSplits is the encoder graph's parts by backend (1: all on the device).
func (m *Cohere) EncoderSplits() int { return m.esch.Splits() }

// DecoderSplits is the decoder graph's.
func (m *Cohere) DecoderSplits() int { return m.dsch.Splits() }

// Reset starts the decoder at position 0.
func (m *Cohere) Reset() { m.at = 0 }

// Pos is the decoder's next position, Positions its last plus one.
func (m *Cohere) Pos() int       { return m.at }
func (m *Cohere) Positions() int { return cohereSteps }

// Step reads token id at the decoder's next position and returns the logits after it.
func (m *Cohere) Step(id int32) ([]float32, error) {
	dc := m.Cfg.Dec
	if m.at >= cohereSteps {
		return nil, fmt.Errorf("ggmldec: past the decoder's %d positions", cohereSteps)
	}
	if id < 0 || int(id) >= dc.VocabSize {
		return nil, fmt.Errorf("ggmldec: token %d out of the vocabulary", id)
	}
	t0 := time.Now()
	emb, err := tableRows(m.file, cohereEmbed, dc.HiddenSize, dc.VocabSize, []int32{id})
	if err != nil {
		return nil, err
	}
	kv := min(cohereSteps, (m.at+1+63)/64*64)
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
	xm := make([]uint16, m.n)
	for j := m.valid; j < m.n; j++ {
		xm[j] = maskInf
	}
	ggml.Set(m.l, g.xmask, xm)
	ggml.Set(m.l, g.rpos, []int32{int32(m.at)})
	if err := m.dsch.Compute(g.g); err != nil {
		return nil, err
	}
	out := make([]float32, dc.VocabSize)
	ggml.Get(m.l, g.logits, out)
	m.at++
	m.StepTime += time.Since(t0)
	m.Steps++
	return out, nil
}

// buildStep makes the decoder's graph of a token whose self attention reads kv cache rows.
func (m *Cohere) buildStep(kv int) error {
	dc := m.Cfg.Dec
	c, err := m.l.NewCtx(4096, graphNodes)
	if err != nil {
		return err
	}
	g := c.Graph(graphNodes)
	d := int64(dc.HiddenSize)
	nh, nkv, hd := int64(dc.NumHeads), int64(dc.NumKVHeads), int64(dc.HeadDim)
	in := c.Input(c.New2D(ggml.F32, d, 1))
	pos := c.Input(c.New1D(ggml.I64, 1))
	rpos := c.Input(c.New1D(ggml.I32, 1))
	mask := c.Input(c.New2D(ggml.F16, int64(kv), 1))
	xmask := c.Input(c.New2D(ggml.F16, int64(m.n), 1))
	rope := ggml.Rope{Dims: int(hd), Mode: ggml.RopeNeoX, FreqBase: float32(dc.Rope.Theta), FreqScale: 1, AttnFactor: 1}
	eps := dc.RMSNormEps
	f16 := m.l.RowSize(ggml.F16, hd*nkv)
	scale := float32(1 / math.Sqrt(float64(hd)))
	x := in
	for il := range dc.NumLayers {
		l := fmt.Sprintf("%slayers.%d.", cohereDec, il)
		h := m.rms(c, x, l+"self_norm.weight", eps)
		sa := l + "self_attention."
		norm := func(t ggml.Tensor, heads int64, name string) ggml.Tensor {
			return c.Mul(c.RMSNorm(c.Reshape3D(t, hd, heads, 1), float32(eps)), m.wt(name))
		}
		q := c.RopeExt(norm(m.linear(c, h, sa+"q_proj"), nh, sa+"q_norm.weight"), rpos, nil, &rope)
		k := c.RopeExt(norm(m.linear(c, h, sa+"k_proj"), nkv, sa+"k_norm.weight"), rpos, nil, &rope)
		kc := c.SetRows(m.kc[il], c.Reshape2D(k, hd*nkv, 1), pos)
		vc := c.SetRows(m.vc[il], m.linear(c, h, sa+"v_proj"), pos)
		c.Expand(g, kc)
		c.Expand(g, vc)
		kview := c.View3D(kc, hd, nkv, int64(kv), m.l.RowSize(ggml.F16, hd), f16, 0)
		vview := c.View3D(vc, hd, nkv, int64(kv), m.l.RowSize(ggml.F16, hd), f16, 0)
		o := c.FlashAttn(c.Permute(q, 0, 2, 1, 3), c.Permute(kview, 0, 2, 1, 3), c.Permute(vview, 0, 2, 1, 3), mask, scale)
		x = c.Add(x, m.linear(c, c.Reshape2D(o, hd*nh, 1), sa+"o_proj"))
		h = m.rms(c, x, l+"cross_norm.weight", eps)
		ca := l + "cross_attention."
		q = norm(m.linear(c, h, ca+"q_proj"), nh, ca+"q_norm.weight")
		xk := c.Reshape3D(m.xk[il], hd, nh, int64(m.n))
		xv := c.Reshape3D(m.xv[il], hd, nh, int64(m.n))
		o = c.FlashAttn(c.Permute(q, 0, 2, 1, 3), c.Permute(xk, 0, 2, 1, 3), c.Permute(xv, 0, 2, 1, 3), xmask, scale)
		x = c.Add(x, m.linear(c, c.Reshape2D(o, hd*nh, 1), ca+"o_proj"))
		h = m.rms(c, x, l+"ffn_norm.weight", eps)
		gt := c.SiLU(m.linear(c, h, l+"ffn.gate_proj"))
		x = c.Add(x, m.linear(c, c.Mul(gt, m.linear(c, h, l+"ffn.up_proj")), l+"ffn.down_proj"))
	}
	x = m.rms(c, x, cohereDec+"final_norm.weight", eps)
	logits := c.MulMat(m.wt(cohereEmbed), x)
	c.Expand(g, c.Output(logits))
	m.dec = &wGraph{kv: kv, c: c, g: g, in: in, pos: pos, mask: mask, logits: logits, xmask: xmask, rpos: rpos}
	return m.dsch.Alloc(g)
}
