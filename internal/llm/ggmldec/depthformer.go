package ggmldec

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// DepthformerArch is the GGUF architecture of WriteDepthformerGGUF's files: LFM3-Audio's
// depthformer, the speech output's codes of a frame from the text model's hidden state.
const DepthformerArch = "lfm3-depthformer"

// DepthformerConfig is the depthformer's shape (GGUF metadata, JSON).
type DepthformerConfig struct {
	Hidden, Heads, KVHeads, HeadDim, FF, Layers int
	Eps                                         float64
	Codebooks, Vocab, TextHidden                int
}

// depthformer tensor names of LFM3-Audio's checkpoint (lfm3gen.ParseDepth's)
const (
	dfPrefix = "depthformer.model."
	dfLinear = "depth_linear."
	dfEmb    = "depth_embeddings."
)

// WriteDepthformerGGUF writes the depthformer of the LFM3-Audio checkpoint in dir (config.json,
// model.safetensors) as a GGUF at out: the layers under their names (the prefix dropped) and the
// projection of the text model's hidden state, matrices in Q8_0; codebook_norm, each codebook's
// norm weight a row, and codebook_heads, each codebook's code table (its output layer) stacked
// (codebooks, vocab, hidden) in Q8_0. The host keeps the mask embedding and the code tables it
// looks the inputs up in.
func WriteDepthformerGGUF(dir, out string) error {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return err
	}
	var top struct {
		ModelType  string `json:"model_type"`
		Codebooks  int    `json:"codebooks"`
		AudioVocab int    `json:"audio_vocab_size"`
		LFM        struct {
			HiddenSize int `json:"hidden_size"`
		} `json:"lfm"`
		Depthformer struct {
			HiddenSize       int     `json:"hidden_size"`
			IntermediateSize int     `json:"intermediate_size"`
			NumLayers        int     `json:"num_hidden_layers"`
			NumHeads         int     `json:"num_attention_heads"`
			NumKVHeads       int     `json:"num_key_value_heads"`
			HeadDim          int     `json:"head_dim"`
			NormEps          float64 `json:"norm_eps"`
		} `json:"depthformer"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return err
	}
	if top.ModelType != "lfm3_audio" {
		return fmt.Errorf("ggmldec: %s: the depthformer of an LFM3-Audio checkpoint (model_type lfm3_audio), not %q", dir, top.ModelType)
	}
	df := top.Depthformer
	cfg := DepthformerConfig{Hidden: df.HiddenSize, Heads: df.NumHeads, KVHeads: max(df.NumKVHeads, 1), HeadDim: df.HeadDim, FF: df.IntermediateSize,
		Layers: df.NumLayers, Eps: df.NormEps, Codebooks: top.Codebooks, Vocab: top.AudioVocab, TextHidden: top.LFM.HiddenSize}
	if cfg.HeadDim == 0 && cfg.Heads > 0 {
		cfg.HeadDim = cfg.Hidden / cfg.Heads
	}
	st, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return err
	}
	defer st.Close()
	var w gguf.Writer
	w.KV("general.architecture", DepthformerArch)
	cj, _ := json.Marshal(cfg)
	w.KV(DepthformerArch+".config", string(cj))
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
	get := func(name string) func() ([]float32, error) {
		return func() ([]float32, error) { return st.Float32(name) }
	}
	d, n := cfg.Hidden, cfg.Codebooks
	if err := add("linear.weight", []int{n * d, cfg.TextHidden}, true, get(dfLinear+"weight")); err != nil {
		return err
	}
	if err := add("linear.bias", []int{n * d}, false, get(dfLinear+"bias")); err != nil {
		return err
	}
	if err := add("embedding_norm.weight", []int{d}, false, get(dfPrefix+"embedding_norm.weight")); err != nil {
		return err
	}
	for il := range cfg.Layers {
		p := fmt.Sprintf("layers.%d.", il)
		for _, nm := range []string{"operator_norm.weight", "ffn_norm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight"} {
			t, _ := st.Lookup(dfPrefix + p + nm)
			if err := add(p+nm, t.Shape, false, get(dfPrefix+p+nm)); err != nil {
				return err
			}
		}
		for _, nm := range []string{"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
			"self_attn.gate_proj.weight", "feed_forward.w1.weight", "feed_forward.w3.weight", "feed_forward.w2.weight"} {
			t, ok := st.Lookup(dfPrefix + p + nm)
			if !ok {
				return fmt.Errorf("ggmldec: no %s", dfPrefix+p+nm)
			}
			if err := add(p+nm, t.Shape, t.Shape[1]%32 == 0, get(dfPrefix+p+nm)); err != nil {
				return err
			}
		}
	}
	if err := add("codebook_norm", []int{n, d}, false, func() ([]float32, error) {
		out := make([]float32, 0, n*d)
		for cb := range n {
			x, err := st.Float32(fmt.Sprintf("%s%d.embedding_norm.weight", dfEmb, cb))
			if err != nil {
				return nil, err
			}
			out = append(out, x...)
		}
		return out, nil
	}); err != nil {
		return err
	}
	if err := add("codebook_heads", []int{n, cfg.Vocab, d}, true, func() ([]float32, error) {
		out := make([]float32, 0, n*cfg.Vocab*d)
		for cb := range n {
			x, err := st.Float32(fmt.Sprintf("%s%d.embedding.weight", dfEmb, cb))
			if err != nil {
				return nil, err
			}
			out = append(out, x...)
		}
		return out, nil
	}); err != nil {
		return err
	}
	return w.Write(out)
}

// Depthformer is LFM3-Audio's depthformer on one backend: a MaskGIT pass of a frame's codebooks.
type Depthformer struct {
	Cfg  DepthformerConfig
	l    *ggml.Lib
	be   ggml.Backend
	cpu  ggml.Backend
	file *gguf.File
	wctx *ggml.Ctx
	wbuf ggml.Buffer
	w    map[string]ggml.Tensor

	sch            *ggml.Scheduler
	c              *ggml.Ctx
	g              ggml.Graph
	x, h, pos, out ggml.Tensor
	Time           time.Duration
	Calls          int
}

// OpenDepthformer loads a WriteDepthformerGGUF file onto be.
func OpenDepthformer(l *ggml.Lib, be ggml.Backend, path string) (*Depthformer, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	if a := f.String("general.architecture"); a != DepthformerArch {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s is not a %s GGUF (%s)", path, DepthformerArch, a)
	}
	m := &Depthformer{l: l, be: be, file: f}
	if err := json.Unmarshal([]byte(f.String(DepthformerArch+".config")), &m.Cfg); err != nil {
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
func (m *Depthformer) Close() {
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

func (m *Depthformer) wt(name string) ggml.Tensor {
	t, ok := m.w[name]
	if !ok {
		panic("ggmldec: no weight " + name)
	}
	return t
}

// build makes the graph of a pass (lfm3gen's Depth.Build): x (hidden, codebooks), each codebook's
// code embedding or the mask's, plus the projection of h (the text model's final hidden state);
// the bidirectional stack (QK norm, NeoX rope at base 1e6, a sigmoid gate a head, SwiGLU); the
// final norm, each codebook's norm and its code table: the logits (vocab, codebooks).
func (m *Depthformer) build() error {
	cfg := m.Cfg
	c, err := m.l.NewCtx(4096, graphNodes)
	if err != nil {
		return err
	}
	g := c.Graph(graphNodes)
	d, n := int64(cfg.Hidden), int64(cfg.Codebooks)
	nh, nkv, hd := int64(cfg.Heads), int64(cfg.KVHeads), int64(cfg.HeadDim)
	eps := float32(cfg.Eps)
	m.x = c.Input(c.New2D(ggml.F32, d, n))
	m.h = c.Input(c.New2D(ggml.F32, int64(cfg.TextHidden), 1))
	m.pos = c.Input(c.New1D(ggml.I32, n))
	rope := ggml.Rope{Dims: int(hd), Mode: ggml.RopeNeoX, FreqBase: 1e6, FreqScale: 1, AttnFactor: 1}
	norm := func(x ggml.Tensor, name string) ggml.Tensor { return c.Mul(c.RMSNorm(x, eps), m.wt(name)) }
	p := c.Add(c.MulMat(m.wt("linear.weight"), m.h), m.wt("linear.bias"))
	cur := c.Add(c.Reshape2D(p, d, n), m.x)
	for il := range cfg.Layers {
		l := fmt.Sprintf("layers.%d.", il)
		h := norm(cur, l+"operator_norm.weight")
		heads := func(name string, k int64, nn string) ggml.Tensor {
			t := c.Reshape3D(c.MulMat(m.wt(l+"self_attn."+name+"_proj.weight"), h), hd, k, n)
			if nn != "" {
				t = c.RopeExt(norm(t, l+"self_attn."+nn+".weight"), m.pos, nil, &rope)
			}
			return c.Permute(t, 0, 2, 1, 3)
		}
		q, k, v := heads("q", nh, "q_norm"), heads("k", nkv, "k_norm"), heads("v", nkv, "")
		o := c.FlashAttn(q, c.Cast(k, ggml.F16), c.Cast(v, ggml.F16), nil, float32(1/math.Sqrt(float64(hd)))) // [hd, nh, n]
		gate := c.Sigmoid(c.MulMat(m.wt(l+"self_attn.gate_proj.weight"), h))                                  // [nh, n]
		o = c.Mul(o, c.Reshape3D(gate, 1, nh, n))
		cur = c.Add(cur, c.MulMat(m.wt(l+"self_attn.o_proj.weight"), c.Reshape2D(o, hd*nh, n)))
		f := norm(cur, l+"ffn_norm.weight")
		gt := c.SiLU(c.MulMat(m.wt(l+"feed_forward.w1.weight"), f))
		cur = c.Add(cur, c.MulMat(m.wt(l+"feed_forward.w2.weight"), c.Mul(gt, c.MulMat(m.wt(l+"feed_forward.w3.weight"), f))))
	}
	cur = norm(cur, "embedding_norm.weight")
	cur = c.Mul(c.RMSNorm(cur, eps), m.wt("codebook_norm"))               // [d, n]
	logits := c.MulMat(m.wt("codebook_heads"), c.Reshape3D(cur, d, 1, n)) // [vocab, 1, n]
	m.out = c.Cont(c.Reshape2D(logits, int64(cfg.Vocab), n))
	c.Expand(g, c.Output(m.out))
	m.c, m.g = c, g
	return m.sch.Alloc(g)
}

// Pass is one MaskGIT pass: x (codebooks rows of hidden: each codebook's code embedding or the
// mask embedding) and h (the text model's final hidden state) in, the logits of every codebook
// (codebooks rows of vocab) out.
func (m *Depthformer) Pass(x, h []float32) ([]float32, error) {
	cfg := m.Cfg
	if len(x) != cfg.Codebooks*cfg.Hidden || len(h) != cfg.TextHidden {
		return nil, fmt.Errorf("ggmldec: a depthformer pass of %d and %d values", len(x), len(h))
	}
	t0 := time.Now()
	pos := make([]int32, cfg.Codebooks)
	for i := range pos {
		pos[i] = int32(i)
	}
	ggml.Set(m.l, m.x, x)
	ggml.Set(m.l, m.h, h)
	ggml.Set(m.l, m.pos, pos)
	if err := m.sch.Compute(m.g); err != nil {
		return nil, err
	}
	out := make([]float32, cfg.Codebooks*cfg.Vocab)
	ggml.Get(m.l, m.out, out)
	m.Time += time.Since(t0)
	m.Calls++
	return out, nil
}

// Splits is the graph's parts by backend (1: all on the device).
func (m *Depthformer) Splits() int { return m.sch.Splits() }
