package ggmldec

import (
	"encoding/binary"
	"encoding/json"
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
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// PlamoEmbedArch is the GGUF architecture of WritePlamoEmbedGGUF's files.
const PlamoEmbedArch = "plamo-bi"

// plamoEmbedTable is the token embedding table, read on the host.
const plamoEmbedTable = "embed_tokens.weight"

// WritePlamoEmbedGGUF writes PLaMo-Embedding's checkpoint in dir (PlamoBiModel: config.json,
// model.safetensors) as a GGUF at out, its tensors named as the checkpoint's: the matrices in Q8_0
// (the token table too, read on the host), the norms' weights (the heads' too) in F32, the
// config's sizes as metadata.
func WritePlamoEmbedGGUF(dir, out string) error {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return err
	}
	cfg, err := parsePlamoEmbedConfig(raw)
	if err != nil {
		return err
	}
	st, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return err
	}
	defer st.Close()
	var w gguf.Writer
	w.KV("general.architecture", PlamoEmbedArch)
	p := PlamoEmbedArch + "."
	w.KV(p+"hidden", uint32(cfg.Hidden))
	w.KV(p+"heads", uint32(cfg.Heads))
	w.KV(p+"kv_heads", uint32(cfg.KVHeads))
	w.KV(p+"head_dim", uint32(cfg.HeadDim))
	w.KV(p+"ffn", uint32(cfg.FFN))
	w.KV(p+"layers", uint32(cfg.Layers))
	w.KV(p+"vocab", uint32(cfg.Vocab))
	w.KV(p+"positions", uint32(cfg.Positions))
	w.KV(p+"eps", float32(cfg.Eps))
	names := st.Names()
	slices.Sort(names)
	for _, name := range names {
		t, _ := st.Lookup(name)
		n := 1
		for _, d := range t.Shape {
			n *= d
		}
		typ := gguf.F32
		if len(t.Shape) == 2 && t.Shape[1]%32 == 0 && !strings.HasSuffix(name, "_weight") {
			typ = gguf.Q8_0 // not the heads' norm weights (q_weight, k_weight)
		}
		err := w.Tensor(name, t.Shape, typ, gguf.Size(typ, n), func(o io.Writer) error {
			x, err := st.Float32(name)
			if err != nil {
				return err
			}
			if typ == gguf.Q8_0 {
				_, err = o.Write(ggml.QuantizeQ8_0(x))
				return err
			}
			return binary.Write(o, binary.LittleEndian, x)
		})
		if err != nil {
			return fmt.Errorf("ggmldec: %s: %w", name, err)
		}
	}
	return w.Write(out)
}

// PlamoEmbedConfig is PlamoBiModel's sizes.
type PlamoEmbedConfig struct {
	Hidden, Heads, KVHeads, HeadDim, FFN, Layers, Vocab, Positions int
	Eps                                                            float64
}

func parsePlamoEmbedConfig(raw []byte) (PlamoEmbedConfig, error) {
	var c struct {
		Arch      []string `json:"architectures"`
		Hidden    int      `json:"hidden_size"`
		Heads     int      `json:"num_attention_heads"`
		KVHeads   int      `json:"num_key_value_heads"`
		HeadDim   int      `json:"hidden_size_per_head"`
		FFN       int      `json:"intermediate_size"`
		Layers    int      `json:"num_hidden_layers"`
		Vocab     int      `json:"vocab_size"`
		Positions int      `json:"max_position_embeddings"`
		Eps       float64  `json:"rms_norm_eps"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return PlamoEmbedConfig{}, fmt.Errorf("ggmldec: config.json: %w", err)
	}
	if !slices.Equal(c.Arch, []string{"PlamoBiModel"}) || c.Heads <= 0 || c.KVHeads <= 0 || c.Heads%c.KVHeads != 0 || c.HeadDim <= 0 {
		return PlamoEmbedConfig{}, fmt.Errorf("ggmldec: config.json: not a PlamoBiModel of a shape it runs (%v)", c.Arch)
	}
	return PlamoEmbedConfig{c.Hidden, c.Heads, c.KVHeads, c.HeadDim, c.FFN, c.Layers, c.Vocab, c.Positions, c.Eps}, nil
}

// plamoEmbedQKEps is the epsilon of the heads' query and key norms (modeling_plamo.py's).
const plamoEmbedQKEps = 1e-6

// PlamoEmbed is PLaMo-Embedding (PlamoBiModel) on one backend: the last hidden state of a text,
// its attention both ways. A text's rows are padded to a bucket (PlamoEmbedBuckets), the padding
// masked; the graph is built for the bucket of a call, kept while the calls' bucket stays (a graph
// allocated again keeps its tensors' old places, which the scheduler takes as fixed).
type PlamoEmbed struct {
	Cfg PlamoEmbedConfig
	l   *ggml.Lib
	be  ggml.Backend
	cpu ggml.Backend

	file *gguf.File
	wctx *ggml.Ctx
	wbuf ggml.Buffer
	w    map[string]ggml.Tensor

	sch *ggml.Scheduler
	cur *peGraph // the graph allocated last
	// Time is the graphs' time, Calls their calls.
	Time  time.Duration
	Calls int
}

type peGraph struct {
	rows               int
	c                  *ggml.Ctx
	g                  ggml.Graph
	in, pos, mask, out ggml.Tensor
}

// PlamoEmbedBuckets are the rows a graph reads: a text's tokens padded to the first that holds them.
var PlamoEmbedBuckets = []int{32, 64, 128, 256, 512, 1024, 2048, 4096}

// OpenPlamoEmbed loads a WritePlamoEmbedGGUF file onto be (the token table stays in the file).
func OpenPlamoEmbed(l *ggml.Lib, be ggml.Backend, path string) (*PlamoEmbed, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	if a := f.String("general.architecture"); a != PlamoEmbedArch {
		f.Close()
		return nil, fmt.Errorf("ggmldec: %s is not a %s GGUF (%s)", path, PlamoEmbedArch, a)
	}
	num := func(k string) int { v, _ := f.Number(PlamoEmbedArch + "." + k); return int(v) }
	eps, _ := f.Number(PlamoEmbedArch + ".eps")
	m := &PlamoEmbed{l: l, be: be, file: f,
		Cfg: PlamoEmbedConfig{num("hidden"), num("heads"), num("kv_heads"), num("head_dim"), num("ffn"), num("layers"), num("vocab"), num("positions"), eps}}
	names := slices.DeleteFunc(f.Names(), func(n string) bool { return n == plamoEmbedTable })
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
	if m.sch, err = l.NewScheduler([]ggml.Backend{be, m.cpu}, graphNodes); err != nil {
		m.Close()
		return nil, err
	}
	return m, nil
}

// Close frees everything.
func (m *PlamoEmbed) Close() {
	if m.cur != nil {
		m.cur.c.Free()
		m.cur = nil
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

func (m *PlamoEmbed) wt(name string) ggml.Tensor {
	t, ok := m.w[name]
	if !ok {
		panic("ggmldec: no weight " + name)
	}
	return t
}

// MaxTokens is the most tokens a text can have: the largest bucket within the model's positions.
func (m *PlamoEmbed) MaxTokens() int {
	n := 0
	for _, b := range PlamoEmbedBuckets {
		if b <= m.Cfg.Positions {
			n = b
		}
	}
	return n
}

// graph is the graph of a bucket of n rows, allocated.
func (m *PlamoEmbed) graph(n int) (*peGraph, error) {
	if m.cur != nil && m.cur.rows == n {
		return m.cur, nil
	}
	if m.cur != nil {
		m.cur.c.Free()
		m.cur = nil
	}
	cfg := m.Cfg
	c, err := m.l.NewCtx(16384, graphNodes)
	if err != nil {
		return nil, err
	}
	g := c.Graph(graphNodes)
	d, hd, nh, nkv := int64(cfg.Hidden), int64(cfg.HeadDim), int64(cfg.Heads), int64(cfg.KVHeads)
	rows := int64(n)
	in := c.Input(c.New2D(ggml.F32, d, rows))
	pos := c.Input(c.New1D(ggml.I32, rows))
	mask := c.Input(c.New2D(ggml.F16, rows, rows))
	rope := ggml.Rope{Dims: cfg.HeadDim, Mode: ggml.RopeNeoX, FreqBase: 10000, FreqScale: 1, AttnFactor: 1}
	eps := float32(cfg.Eps)
	x := in
	for il := range cfg.Layers {
		p := fmt.Sprintf("layers.layers.%d.", il)
		h := c.Mul(c.RMSNorm(x, eps), m.wt(p+"norm.weight"))
		qkv := c.MulMat(m.wt(p+"self_attn.qkv_proj.weight"), h) // (nh + 2 nkv) hd, rows
		heads := func(from, k int64, w string) ggml.Tensor {
			t := c.Cont(c.View3D(qkv, hd, k, rows, uintptr(hd)*4, qkv.Nb[1], uintptr(from*hd)*4))
			t = c.Mul(c.RMSNorm(t, plamoEmbedQKEps), m.wt(p+"self_attn."+w))
			return t
		}
		q := c.RopeExt(heads(0, nh, "q_weight"), pos, nil, &rope)
		k := c.RopeExt(heads(nh, nkv, "k_weight"), pos, nil, &rope)
		v := c.View3D(qkv, hd, nkv, rows, uintptr(hd)*4, qkv.Nb[1], uintptr((nh+nkv)*hd)*4)
		perm := func(t ggml.Tensor) ggml.Tensor { return c.Permute(t, 0, 2, 1, 3) }
		o := c.FlashAttn(perm(q), perm(c.Cast(k, ggml.F16)), perm(c.Cast(v, ggml.F16)), mask, float32(1/math.Sqrt(float64(hd))))
		o = c.Reshape2D(o, nh*hd, rows)
		x = c.Add(x, c.MulMat(m.wt(p+"self_attn.o_proj.weight"), o))
		h = c.Mul(c.RMSNorm(x, eps), m.wt(p+"norm2.weight"))
		gu := c.MulMat(m.wt(p+"mlp.gate_up_proj.weight"), h) // gate, then up
		x = c.Add(x, c.MulMat(m.wt(p+"mlp.down_proj.weight"), c.SwiGLUHalves(gu)))
	}
	out := c.Mul(c.RMSNorm(x, eps), m.wt("norm.weight"))
	c.Expand(g, c.Output(out))
	pg := &peGraph{rows: n, c: c, g: g, in: in, pos: pos, mask: mask, out: out}
	if err := m.sch.Alloc(g); err != nil {
		c.Free()
		return nil, err
	}
	m.cur = pg
	return pg, nil
}

// Hidden is the last hidden state of the tokens ids (their rows, one after another).
func (m *PlamoEmbed) Hidden(ids []int32) ([]float32, error) {
	n := len(ids)
	i := slices.IndexFunc(PlamoEmbedBuckets, func(b int) bool { return b >= n })
	if n == 0 || i < 0 || PlamoEmbedBuckets[i] > m.Cfg.Positions && n > m.MaxTokens() {
		return nil, fmt.Errorf("ggmldec: %d tokens, at most %d", n, m.MaxTokens())
	}
	b := PlamoEmbedBuckets[i]
	d := m.Cfg.Hidden
	x, err := tableRows(m.file, plamoEmbedTable, d, m.Cfg.Vocab, ids)
	if err != nil {
		return nil, err
	}
	t0 := time.Now()
	g, err := m.graph(b)
	if err != nil {
		return nil, err
	}
	x = append(x, make([]float32, (b-n)*d)...)
	pos := make([]int32, b)
	for j := range pos {
		pos[j] = int32(j)
	}
	// every row sees the text's rows, not the padding
	mask := make([]uint16, b*b)
	for r := range b {
		for j := n; j < b; j++ {
			mask[r*b+j] = maskInf
		}
	}
	ggml.Set(m.l, g.in, x)
	ggml.Set(m.l, g.pos, pos)
	ggml.Set(m.l, g.mask, mask)
	if err := m.sch.Compute(g.g); err != nil {
		return nil, err
	}
	out := make([]float32, b*d)
	ggml.Get(m.l, g.out, out)
	m.Time += time.Since(t0)
	m.Calls++
	return out[:n*d], nil
}

// Splits is the parts of the graph allocated last by backend (1: all on the device).
func (m *PlamoEmbed) Splits() int { return m.sch.Splits() }
