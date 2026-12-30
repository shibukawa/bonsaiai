package ggmldec

import (
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/mapped"
)

// Qwen4Arch is Qwen4-35B-A3B's GGUF architecture (llama.cpp's qwen4exp).
const Qwen4Arch = "qwen4exp"

// Qwen4Config is Qwen4's hyperparameters as the GGUF has them.
type Qwen4Config struct {
	Hidden, Layers          int
	Heads, KVHeads, HeadDim int
	KHeads, VHeads, State   int // the Gated DeltaNet's key heads, value heads, head size
	ConvK                   int
	HC, HCRank              int // the residual streams and their mixer's rank
	Experts, ExpertsUsed    int
	Eps                     float32
	RopeDims                int
	Sections                [4]int32
	FreqBase                float32
	CtxTrain                int
	Vocab                   int
	Recurrent               []bool // a Gated DeltaNet layer (else full attention), by layer
	// the n-gram embedding (PLE) of layer PLELayer (-1: none): PLEHeads rows of PLEDim a token from
	// the table per_layer_token_embd, at rows hashed from the token and the PLEN-1 before it
	PLELayer, PLEHeads, PLEDim, PLEN, PLEPerGram, PLEConvK int
	PLEEOS                                                 int32
	PLEMult, PLEOffsets, PLEVocabs                         []uint64
	// the sparse attention's indexer: its heads of IdxDim, the cells it keeps (IdxTopK, in blocks
	// of Compress cells), past which a query attends to its best blocks and its unfinished one
	IdxHeads, IdxDim, IdxTopK, Compress int
}

// DenseContext is the positions up to which the indexer keeps every block (dense attention).
func (c *Qwen4Config) DenseContext() int { return c.IdxTopK + c.Compress - 1 }

// ConvChannels is the channels of the Gated DeltaNet's short convolution: q, k and v.
func (c *Qwen4Config) ConvChannels() int { return 2*c.KHeads*c.State + c.VHeads*c.State }

// pleHist is the rows before a token the n-gram embedding's dilated convolution reads.
func (c *Qwen4Config) pleHist() int { return (c.PLEConvK - 1) * c.PLEN }

func readQwen4Config(f *gguf.File) (Qwen4Config, error) {
	k := func(s string) string { return Qwen4Arch + "." + s }
	num := func(s string) int {
		v, _ := f.Number(k(s))
		return int(v)
	}
	arr := func(s string) []float64 {
		v, _ := f.KV[k(s)].([]float64)
		return v
	}
	c := Qwen4Config{
		Hidden: num("embedding_length"), Heads: num("attention.head_count"), KVHeads: num("attention.head_count_kv"),
		HeadDim: num("attention.key_length"),
		KHeads:  num("ssm.group_count"), VHeads: num("ssm.time_step_rank"), State: num("ssm.state_size"), ConvK: num("ssm.conv_kernel"),
		HC: num("hyper_connection.count"), HCRank: num("hyper_connection.low_rank"),
		Experts: num("expert_count"), ExpertsUsed: num("expert_used_count"),
		RopeDims: num("rope.dimension_count"), CtxTrain: num("context_length"),
		PLELayer: -1,
	}
	c.Layers = num("block_count") - num("nextn_predict_layers")
	c.IdxHeads, c.IdxDim, c.IdxTopK = num("attention.indexer.head_count"), num("attention.indexer.key_length"), num("attention.indexer.top_k")
	for _, r := range arr("attention.compress_ratios") {
		c.Compress = max(c.Compress, int(r))
	}
	eps, _ := f.Number(k("attention.layer_norm_rms_epsilon"))
	c.Eps = float32(eps)
	fb, _ := f.Number(k("rope.freq_base"))
	c.FreqBase = float32(fb)
	for i, v := range arr("rope.dimension_sections") {
		if i < 4 {
			c.Sections[i] = int32(v)
		}
	}
	rec := arr("attention.recurrent_layers")
	interval := max(num("full_attention_interval"), 1)
	for il := range c.Layers {
		if len(rec) > il {
			c.Recurrent = append(c.Recurrent, rec[il] != 0)
		} else {
			c.Recurrent = append(c.Recurrent, (il+1)%interval != 0)
		}
	}
	if ls := arr("ple.layers"); len(ls) == 1 {
		c.PLELayer = int(ls[0])
		c.PLEN, c.PLEPerGram, c.PLEConvK = num("ple.ngram_size"), num("ple.heads_per_ngram"), num("ple.conv_kernel")
		c.PLEDim = num("embedding_length_per_layer_input")
		c.PLEHeads = (c.PLEN - 1) * c.PLEPerGram
		c.PLEEOS = int32(num("ple.eos_token_id"))
		for _, v := range arr("ple.layer_multipliers") {
			c.PLEMult = append(c.PLEMult, uint64(v))
		}
		for _, v := range arr("ple.head_offsets") {
			c.PLEOffsets = append(c.PLEOffsets, uint64(v))
		}
		for _, v := range arr("ple.head_vocab_sizes") {
			c.PLEVocabs = append(c.PLEVocabs, uint64(v))
		}
		if c.PLEN < 2 || len(c.PLEMult) < c.PLEN || len(c.PLEOffsets) < c.PLEHeads || len(c.PLEVocabs) < c.PLEHeads || c.PLEDim == 0 || c.PLEConvK == 0 {
			return c, fmt.Errorf("ggmldec: qwen4exp's n-gram embedding: n %d, %d heads of %d, %d multipliers", c.PLEN, c.PLEHeads, c.PLEDim, len(c.PLEMult))
		}
		// the multipliers are u64 in the file, read as float64: exact below 2^53
		for _, v := range arr("ple.layer_multipliers") {
			if v >= 1<<53 {
				return c, fmt.Errorf("ggmldec: qwen4exp's n-gram multiplier %g is past float64's integers", v)
			}
		}
	}
	emb, ok := f.Lookup("token_embd.weight")
	if !ok {
		return c, fmt.Errorf("ggmldec: no token_embd.weight")
	}
	c.Vocab = emb.Shape[0]
	if c.IdxHeads == 0 || c.IdxDim == 0 || c.Compress < 2 || c.IdxTopK%c.Compress != 0 {
		return c, fmt.Errorf("ggmldec: qwen4exp's indexer: %d heads of %d, %d cells in blocks of %d", c.IdxHeads, c.IdxDim, c.IdxTopK, c.Compress)
	}
	if c.Hidden == 0 || c.Layers <= 0 || c.HeadDim == 0 || c.State == 0 || c.HC < 2 || c.HCRank == 0 || c.Experts == 0 || c.ExpertsUsed == 0 {
		return c, fmt.Errorf("ggmldec: not a qwen4exp GGUF (hidden %d, %d layers, %d streams, %d of %d experts)", c.Hidden, c.Layers, c.HC, c.ExpertsUsed, c.Experts)
	}
	return c, nil
}

// Qwen4HTPBytes is the most bytes of the file's weights Qwen4 puts on the HTP session: a session
// maps about 16 GiB in all (its weights as the HTP repacks them, Q3_K's larger; its caches and
// graphs' buffers: fastrpc_mmap's "out of IOVA space" past it; 13.4 GB of the Q3_K package's
// fit with a cache of 8192 positions, 14.6 did not). The layers go to it from the last, the first
// layers past it run whole on the CPU (their weights, caches and states there: one change of
// device a call, where the experts alone on the CPU took two a layer; a CPU layer takes about 4.5
// ms, an HTP one 1.2).
var Qwen4HTPBytes int64 = 13500 << 20

// qwen4ForceSparse runs the indexer within the dense context too (tests: it must keep every key).
var qwen4ForceSparse bool

// Qwen4CPUThreads are the CPU backend's threads (0: ggml's default; 8 thrashed beside the HTP's).
var Qwen4CPUThreads = 0

// q4dev is a device Qwen4 runs layers on: its backend, its weights (the CPU's matrices in its
// repack buffer type), its layers' states.
type q4dev struct {
	name       string
	dev        ggml.Device
	be         ggml.Backend
	own        bool // opened here (closed with the model)
	cpu        bool
	wctx, rctx *ggml.Ctx
	wbuf, rbuf ggml.Buffer
	sctx       *ggml.Ctx
	sbuf       ggml.Buffer
	states     int
	bytes      int64
}

// Qwen4 is Qwen4-35B-A3B's trunk (the MTP layer left out): hc_count residual streams mixed into
// and out of each block (hyper-connections), the n-gram embedding added at its layer, Gated
// DeltaNet layers and gated full attention layers, each with a mixture of experts and a shared
// expert. The attention is dense (the indexer's choice of every key up to its budget).
type Qwen4 struct {
	Cfg Qwen4Config
	l   *ggml.Lib
	ctx int // positions the cache holds
	pos int

	file *gguf.File
	// fm is the file mapped, tok and ple its token table and n-gram table read by rows on the host
	fm       *mapped.File
	tok, ple *mappedTable
	w        map[string]ggml.Tensor
	// devs are the CPU (0) and the HTP sessions; on[il] is layer il's, head the output layer's
	devs []*q4dev
	on   []int
	head int
	// CPULayers are the layers (from 0) the CPU runs, CPUBufferType its matrices' buffer type;
	// Placement names each device's layers
	CPULayers     int
	CPUBufferType string
	Placement     string

	kc, vc map[int]ggml.Tensor // [HeadDim*KVHeads, ctx] f16
	kidx   map[int]ggml.Tensor // the indexer's raw keys [IdxDim, ctx] f16, by trunk attention layer
	conv   map[int]ggml.Tensor // [(ConvK-1)*ConvChannels] f32
	ssm    map[int]ggml.Tensor // [State*State*VHeads] f32
	// pleWin is the n-gram embedding's convolution's rows before the next token ([HC*Hidden,
	// pleHist] f32), pleTaps its kernel by tap ([HC*Hidden, PLEConvK] f32)
	pleWin, pleTaps ggml.Tensor
	// prev are the PLEN-1 tokens before the next position, oldest first (-1: none)
	prev []int32
	// a check of drafts (qwen4check.go): the states before it, its rows' recurrences' inputs
	bconv, bssm      map[int]ggml.Tensor
	pleWinB, plePend ggml.Tensor
	pend             map[int]*q4pend
	check            q4checked
	rsched           *ggml.Scheduler
	rlast            *q4graph
	// the multi-token prediction layer (qwen4mtp.go); hid are the last call's final streams,
	// rows of HC*Hidden from position hidPos
	hasMTP bool
	mtp    q4mtp
	hid    []float32
	hidPos int

	sched *ggml.Scheduler
	last  *q4graph
	rope  ggml.Rope
	// sl: the experts in slots on the HTP (qwen4slots.go, OpenQwen4Slots); nil: every expert held
	sl *q4slots

	Stats Stats
}

// OpenQwen4 loads a qwen4exp GGUF onto a backend (the first layers past Qwen4HTPBytes on the CPU),
// with a cache of ctx positions. The token table and the n-gram table stay in the file (the host
// reads their rows).
func OpenQwen4(l *ggml.Lib, be ggml.Backend, path string, ctx int) (*Qwen4, error) {
	return openQwen4(l, be, path, ctx, 0)
}

// openQwen4 is OpenQwen4, with slots routed experts a layer on be in place of them all when
// slots > 0 (OpenQwen4Slots finishes it: no graphs of whole calls, no warm-up).
func openQwen4(l *ggml.Lib, be ggml.Backend, path string, ctx, slots int) (*Qwen4, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	cfg, err := readQwen4Config(f)
	if err != nil {
		f.Close()
		return nil, err
	}
	m := &Qwen4{Cfg: cfg, l: l, ctx: ctx, file: f, w: map[string]ggml.Tensor{},
		kc: map[int]ggml.Tensor{}, vc: map[int]ggml.Tensor{}, kidx: map[int]ggml.Tensor{}, conv: map[int]ggml.Tensor{}, ssm: map[int]ggml.Tensor{},
		bconv: map[int]ggml.Tensor{}, bssm: map[int]ggml.Tensor{}, pend: map[int]*q4pend{}}
	if slots > 0 {
		m.sl = &q4slots{n: slots}
	}
	m.rope = ggml.Rope{Dims: cfg.RopeDims, Sections: cfg.Sections, Mode: ggml.RopeIMRoPE, CtxOrig: cfg.CtxTrain,
		FreqBase: cfg.FreqBase, FreqScale: 1, ExtFactor: 0, AttnFactor: 1, BetaFast: 32, BetaSlow: 1}
	if m.fm, err = mapped.View(path); err != nil {
		f.Close()
		return nil, err
	}
	if m.tok, err = newMappedTable(f, m.fm, "token_embd.weight"); err != nil {
		m.fm.Close()
		f.Close()
		return nil, err
	}
	if cfg.PLELayer >= 0 {
		if m.ple, err = newMappedTable(f, m.fm, "per_layer_token_embd.weight"); err != nil {
			m.fm.Close()
			f.Close()
			return nil, err
		}
	}
	cd, err := l.DeviceByName("CPU")
	if err != nil {
		m.fm.Close()
		f.Close()
		return nil, err
	}
	cb, err := l.Open(cd)
	if err != nil {
		m.fm.Close()
		f.Close()
		return nil, err
	}
	m.devs = []*q4dev{{name: "CPU", dev: cd, be: cb, own: true, cpu: true}}
	if Qwen4CPUThreads > 0 {
		if err := l.SetThreads(cd, cb, Qwen4CPUThreads); err != nil {
			m.Close()
			return nil, err
		}
	}
	// the layers on be (one HTP session: layers split over two virtual sessions, HTP0 and HTP1 of
	// GGML_HEXAGON_DEVICES=2, failed HTP1's dspqueue_write, and GenieX's own bench used HTP0 alone)
	if name := l.BackendName(be); name != "CPU" {
		m.devs = append(m.devs, &q4dev{name: name, be: be})
	}
	if err := m.loadWeights(); err != nil {
		m.Close()
		return nil, err
	}
	if err := m.makeState(); err != nil {
		m.Close()
		return nil, err
	}
	if m.sl != nil {
		return m, nil
	}
	var bes []ggml.Backend
	for _, d := range m.devs[1:] {
		bes = append(bes, d.be)
	}
	if m.sched, err = l.NewScheduler(append(bes, cb), graphNodes); err != nil {
		m.Close()
		return nil, err
	}
	if m.rsched, err = l.NewScheduler(append(bes, cb), 1024); err != nil {
		m.Close()
		return nil, err
	}
	if err := m.warmUp(); err != nil {
		m.Close()
		return nil, err
	}
	return m, nil
}

// warmUp reads one micro-batch and one token and forgets them: the first graphs pay the
// backends' one-time work (about 30 s here: the buffers, the weights' repacking), which would
// otherwise land on the first prompt.
func (m *Qwen4) warmUp() error {
	n := min(UBatch, m.ctx-1)
	// the buffers of the largest graph (a micro-batch at the cache's end) first: a graph past them
	// grew them, about 25 s on the HTP (a 2048-token prompt's second micro-batch); a cache too
	// large for the HTP's mapping fails here, not in a chat
	c, err := m.l.NewCtx(32768, graphNodes)
	if err != nil {
		return err
	}
	g := c.Graph(graphNodes)
	b := &q4builder{m: m, c: c, g: g, n: n, kv: m.ctx, sparse: m.ctx > m.Cfg.IdxTopK || qwen4ForceSparse}
	lg, _ := b.build(false)
	c.Expand(g, c.Output(lg))
	err = m.sched.Reserve(g)
	c.Free()
	if err != nil {
		return err
	}
	if _, err := m.Forward(make([]int32, n), false); err != nil {
		return err
	}
	if _, err := m.Forward([]int32{0}, false); err != nil {
		return err
	}
	m.Reset()
	m.Stats = Stats{}
	return nil
}

// layerOf is the layer of a weight's name, -1 for none.
func layerOf(n string) int {
	var il int
	if _, err := fmt.Sscanf(n, "blk.%d.", &il); err != nil {
		return -1
	}
	return il
}

// loadWeights places the layers (Qwen4HTPBytes) and loads each device's weights; the token table
// and the n-gram table stay in the file.
func (m *Qwen4) loadWeights() error {
	cfg := &m.Cfg
	size := func(n string) int64 {
		t, _ := m.file.Lookup(n)
		return int64(gguf.Size(t.Type, t.Len()))
	}
	skip := func(n string) bool {
		return n == "token_embd.weight" || n == "per_layer_token_embd.weight" || layerOf(n) > cfg.Layers ||
			(m.sl != nil && isRouted(n)) // the slots' banks hold them (slotsOpen)
	}
	byLayer := make([]int64, cfg.Layers)
	var head int64
	for _, n := range m.file.Names() {
		switch il := layerOf(n); {
		case skip(n):
		case il == cfg.Layers:
			m.hasMTP = true // the MTP layer: on the CPU
		case il >= 0:
			byLayer[il] += size(n)
		default:
			head += size(n)
		}
	}
	// the caches past 8192 positions (what the budget was found with) take its room: the attention
	// layers' keys and values and the indexer's raw keys, all f16
	budget := Qwen4HTPBytes
	if m.sl != nil {
		budget -= m.slotBytes(m.sl.n)
	}
	if m.ctx > 8192 {
		attn := 0
		for il := range cfg.Layers {
			if !cfg.Recurrent[il] {
				attn++
			}
		}
		budget -= int64(m.ctx-8192) * int64(attn) * int64(2*(2*cfg.HeadDim*cfg.KVHeads+cfg.IdxDim))
	}
	// from the last layer back, the last session first (it holds the output layer)
	m.on = make([]int, cfg.Layers+1) // the MTP layer's (cfg.Layers) the CPU
	d := len(m.devs) - 1
	m.head = d
	used := head
	for il := cfg.Layers - 1; il >= 0; il-- {
		for d > 0 && used+byLayer[il] > budget {
			d--
			used = 0
		}
		m.on[il] = d
		used += byLayer[il]
	}
	if d == 0 {
		// no session: the CPU runs the output layer too
		m.head = 0
	}
	for il := range cfg.Layers {
		if m.on[il] == 0 {
			m.CPULayers++
		}
	}
	m.on[cfg.Layers] = 0
	if m.sl != nil && m.CPULayers > 0 {
		return fmt.Errorf("ggmldec: with %d slots a layer (%.1f GB) %d layers do not fit on the HTP (Qwen4HTPBytes)", m.sl.n, float64(m.slotBytes(m.sl.n))/1e9, m.CPULayers)
	}
	// the CPU's Q4_0 and Q8_0 matrices in its repack buffer type (rows a multiple of its
	// interleaves), the rest in its plain buffers
	repack := func(n string) bool {
		t, _ := m.file.Lookup(n)
		r := len(t.Shape)
		return (t.Type == gguf.Q4_0 || t.Type == gguf.Q8_0) && r >= 2 && t.Shape[r-2]%8 == 0 && t.Shape[r-1]%32 == 0
	}
	plain := make([][]string, len(m.devs))
	var packed []string
	for _, n := range m.file.Names() {
		if skip(n) {
			continue
		}
		di := m.head
		if il := layerOf(n); il >= 0 {
			di = m.on[il]
		}
		m.devs[di].bytes += size(n)
		if di == 0 && repack(n) {
			packed = append(packed, n)
		} else {
			plain[di] = append(plain[di], n)
		}
	}
	for di, names := range plain {
		if len(names) == 0 {
			continue
		}
		dv := m.devs[di]
		var w map[string]ggml.Tensor
		var err error
		if dv.wctx, dv.wbuf, w, err = loadTensors(m.l, dv.be, m.file, names); err != nil {
			return fmt.Errorf("ggmldec: %s's weights: %w", dv.name, err)
		}
		for n, t := range w {
			m.w[n] = t
		}
	}
	if len(packed) > 0 {
		cpu := m.devs[0]
		bts, err := m.l.ExtraBufferTypes(cpu.dev)
		if err != nil {
			return err
		}
		var bt ggml.BufferType
		for _, b := range bts {
			if m.l.BufferTypeName(b) == "CPU_REPACK" {
				bt = b
			}
		}
		m.CPUBufferType = "CPU"
		alloc := func(c *ggml.Ctx) (ggml.Buffer, error) { return c.Alloc(cpu.be) }
		if bt != 0 {
			m.CPUBufferType = m.l.BufferTypeName(bt)
			alloc = func(c *ggml.Ctx) (ggml.Buffer, error) { return c.AllocIn(bt) }
		}
		var w map[string]ggml.Tensor
		if cpu.rctx, cpu.rbuf, w, err = loadTensorsWith(m.l, alloc, m.file, packed); err != nil {
			return err
		}
		for n, t := range w {
			m.w[n] = t
		}
	}
	var parts []string
	for di, dv := range m.devs {
		var ls []int
		for il := range cfg.Layers {
			if m.on[il] == di {
				ls = append(ls, il)
			}
		}
		if len(ls) > 0 {
			parts = append(parts, fmt.Sprintf("%s layers %d-%d (%.1f GB)", dv.name, ls[0], ls[len(ls)-1], float64(dv.bytes)/1e9))
		}
	}
	m.Placement = strings.Join(parts, ", ")
	return nil
}

func (m *Qwen4) makeState() error {
	cfg := &m.Cfg
	for _, dv := range m.devs {
		c, err := m.l.NewCtx(12*cfg.Layers+16, 1)
		if err != nil {
			return err
		}
		dv.sctx = c
	}
	// a layer's states where its weights are
	at := func(il int) *ggml.Ctx {
		dv := m.devs[m.on[il]]
		dv.states++
		return dv.sctx
	}
	for il := range cfg.Layers {
		if cfg.Recurrent[il] {
			c := at(il)
			m.conv[il] = c.New1D(ggml.F32, int64((cfg.ConvK-1)*cfg.ConvChannels()))
			m.ssm[il] = c.New1D(ggml.F32, int64(cfg.State*cfg.State*cfg.VHeads))
			m.bconv[il] = c.New1D(ggml.F32, m.conv[il].Ne[0])
			m.bssm[il] = c.New1D(ggml.F32, m.ssm[il].Ne[0])
			S, Hk, Hv, r := int64(cfg.State), int64(cfg.KHeads), int64(cfg.VHeads), int64(CheckRowsN)
			m.pend[il] = &q4pend{q: c.New1D(ggml.F32, S*Hk*r), k: c.New1D(ggml.F32, S*Hk*r), v: c.New1D(ggml.F32, S*Hv*r),
				g: c.New1D(ggml.F32, Hv*r), beta: c.New1D(ggml.F32, Hv*r), qkv: c.New1D(ggml.F32, int64(cfg.ConvChannels())*r)}
		} else {
			m.kc[il] = at(il).New2D(ggml.F16, int64(cfg.HeadDim*cfg.KVHeads), int64(m.ctx))
			m.vc[il] = at(il).New2D(ggml.F16, int64(cfg.HeadDim*cfg.KVHeads), int64(m.ctx))
			m.kidx[il] = at(il).New2D(ggml.F16, int64(cfg.IdxDim), int64(m.ctx))
		}
	}
	if m.hasMTP {
		il := cfg.Layers
		m.kc[il] = at(il).New2D(ggml.F16, int64(cfg.HeadDim*cfg.KVHeads), int64(m.ctx))
		m.vc[il] = at(il).New2D(ggml.F16, int64(cfg.HeadDim*cfg.KVHeads), int64(m.ctx))
	}
	wide := int64(cfg.HC * cfg.Hidden)
	if cfg.PLELayer >= 0 {
		m.pleWin = at(cfg.PLELayer).New2D(ggml.F32, wide, int64(cfg.pleHist()))
		m.pleTaps = at(cfg.PLELayer).New2D(ggml.F32, wide, int64(cfg.PLEConvK))
		m.pleWinB = at(cfg.PLELayer).New2D(ggml.F32, wide, int64(cfg.pleHist()))
		m.plePend = at(cfg.PLELayer).New2D(ggml.F32, wide, CheckRowsN)
	}
	for _, dv := range m.devs {
		if dv.states == 0 {
			continue // no tensors (Alloc fails on an empty context)
		}
		var err error
		if dv.sbuf, err = dv.sctx.Alloc(dv.be); err != nil {
			return fmt.Errorf("ggmldec: %s's states: %w", dv.name, err)
		}
		m.l.ClearBuffer(dv.sbuf, 0)
	}
	if cfg.PLELayer >= 0 {
		// the kernel [PLEConvK, 1, wide] (tap fastest) as one row of wide a tap
		w, err := m.file.Float32(fmt.Sprintf("blk.%d.ple_conv1d.weight", cfg.PLELayer))
		if err != nil {
			return err
		}
		k := cfg.PLEConvK
		taps := make([]float32, int(wide)*k)
		for ch := range int(wide) {
			for j := range k {
				taps[j*int(wide)+ch] = w[ch*k+j]
			}
		}
		ggml.Set(m.l, m.pleTaps, taps)
	}
	m.Reset()
	return nil
}

// Reset empties the sequence: positions back to 0, the recurrent states and windows to zero.
func (m *Qwen4) Reset() {
	m.pos = 0
	m.mtp.forget(0)
	for il, t := range m.conv {
		ggml.Set(m.l, t, make([]float32, t.Ne[0]))
		ggml.Set(m.l, m.ssm[il], make([]float32, m.ssm[il].Ne[0]))
	}
	if m.pleWin != nil {
		ggml.Set(m.l, m.pleWin, make([]float32, m.pleWin.Ne[0]*m.pleWin.Ne[1]))
	}
	m.prev = make([]int32, max(m.Cfg.PLEN-1, 0))
	for i := range m.prev {
		m.prev[i] = -1
	}
}

// Pos is the tokens in the cache.
func (m *Qwen4) Pos() int { return m.pos }

// Close frees everything.
func (m *Qwen4) Close() {
	if m.sl != nil {
		m.sl.close(m.l)
	}
	if m.last != nil {
		m.last.c.Free()
	}
	if m.sched != nil {
		m.sched.Free()
	}
	if m.rlast != nil {
		m.rlast.c.Free()
	}
	if m.rsched != nil {
		m.rsched.Free()
	}
	m.mtp.close()
	for _, dv := range m.devs {
		for _, b := range []ggml.Buffer{dv.sbuf, dv.wbuf, dv.rbuf} {
			if b != 0 {
				m.l.FreeBuffer(b)
			}
		}
		for _, c := range []*ggml.Ctx{dv.sctx, dv.wctx, dv.rctx} {
			if c != nil {
				c.Free()
			}
		}
		if dv.own {
			m.l.Close(dv.be)
		}
	}
	m.fm.Close()
	m.file.Close()
}

// pleRows are the n-gram table's rows of toks after the sequence's (PLEHeads a token, from the
// hash of each n-gram ending at the token: llama.cpp's llm_graph_input_qwen4exp_ple), and the
// tokens before the next position after them.
func (m *Qwen4) pleRows(toks []int32) ([]int32, []int32) {
	cfg := &m.Cfg
	np := cfg.PLEN - 1
	hist := append(append([]int32(nil), m.prev...), toks...) // oldest first
	rows := make([]int32, 0, len(toks)*cfg.PLEHeads)
	ctx := make([]int64, cfg.PLEN)
	for i := range toks {
		at := np + i // the token's place in hist
		ctx[0] = int64(toks[i])
		cut := false
		for s := 1; s < cfg.PLEN; s++ {
			t := hist[at-s]
			// an EOS (or no token) before the token ends its context there
			cut = cut || t < 0 || t == cfg.PLEEOS
			if cut {
				ctx[s] = int64(cfg.PLEEOS)
			} else {
				ctx[s] = int64(t)
			}
		}
		for n := 2; n <= cfg.PLEN; n++ {
			mixed := uint64(ctx[0]) * cfg.PLEMult[0]
			for j := 1; j < n; j++ {
				mixed ^= uint64(ctx[j]) * cfg.PLEMult[j]
			}
			base := (n - 2) * cfg.PLEPerGram
			for g := range cfg.PLEPerGram {
				h := base + g
				rows = append(rows, int32(mixed%cfg.PLEVocabs[h]+cfg.PLEOffsets[h]))
			}
		}
	}
	return rows, append([]int32(nil), hist[len(hist)-np:]...)
}

// Forward reads toks after the cache's positions and returns the logits after the last token,
// or after every token when all is set (rows of Vocab). Longer inputs go in UBatch rows a graph.
func (m *Qwen4) Forward(toks []int32, all bool) ([]float32, error) {
	var out []float32
	for len(toks) > 0 {
		k := min(len(toks), UBatch)
		last := k == len(toks)
		lg, err := m.forward(toks[:k], all)
		if err != nil {
			return nil, err
		}
		if all || last {
			out = append(out, lg...)
		}
		toks = toks[k:]
	}
	return out, nil
}

func (m *Qwen4) forward(toks []int32, all bool) ([]float32, error) {
	cfg := &m.Cfg
	n := len(toks)
	if n == 0 {
		return nil, fmt.Errorf("ggmldec: no tokens")
	}
	if m.pos+n > m.ctx {
		return nil, fmt.Errorf("ggmldec: %d tokens past the cache's %d positions", m.pos+n, m.ctx)
	}
	st := &m.Stats
	st.Calls++
	t0 := time.Now()
	emb, err := m.tok.get(toks)
	if err != nil {
		return nil, err
	}
	var ple []float32
	var prev []int32
	if cfg.PLELayer >= 0 {
		var rows []int32
		rows, prev = m.pleRows(toks)
		if ple, err = m.ple.get(rows); err != nil {
			return nil, err
		}
	}
	t1 := time.Now()
	gr, fresh, err := m.graph(n, all)
	if err != nil {
		return nil, err
	}
	t2 := time.Now()
	if fresh {
		if err := m.sched.Alloc(gr.g); err != nil {
			return nil, err
		}
	}
	t3 := time.Now()
	b := gr.b
	b.start = m.pos
	ggml.Set(m.l, b.inEmb, emb)
	if b.inPle != nil {
		ggml.Set(m.l, b.inPle, ple)
	}
	ggml.Set(m.l, b.inPos, b.positions())
	ggml.Set(m.l, b.inMask, causalMask(b.n, b.kv, 0, b.start, 0, 0))
	ggml.Set(m.l, b.inIdx, b.indices())
	if b.sparse {
		b.setSparse()
	}
	if m.sl != nil {
		b.setSlots()
	}
	t4 := time.Now()
	if err := m.sched.Compute(gr.g); err != nil {
		return nil, err
	}
	st.Splits = m.sched.Splits()
	st.Nodes = m.l.Nodes(gr.g)
	t5 := time.Now()
	rows := 1
	if all {
		rows = n
	}
	out := make([]float32, rows*cfg.Vocab)
	ggml.Get(m.l, gr.logits, out)
	if gr.hidden != nil {
		hr, W := int(gr.hidden.Ne[1]), cfg.HC*cfg.Hidden
		if cap(m.hid) < hr*W {
			m.hid = make([]float32, hr*W)
		}
		m.hid = m.hid[:hr*W]
		ggml.Get(m.l, gr.hidden, m.hid)
		m.hidPos = m.pos + n - hr
	}
	if m.sl != nil {
		if err := m.slotsAfter(b); err != nil {
			return nil, err
		}
	}
	t6 := time.Now()
	st.Embed += t1.Sub(t0)
	st.Build += t2.Sub(t1)
	st.Alloc += t3.Sub(t2)
	st.Set += t4.Sub(t3)
	st.Compute += t5.Sub(t4)
	st.Fetch += t6.Sub(t5)
	start := m.pos
	m.pos += n
	if prev != nil {
		m.prev = prev
	}
	if m.mtp.on {
		if err := m.mtpFeed(toks, start); err != nil {
			return nil, err
		}
	}
	return out, nil
}

type q4graph struct {
	key    graphKey
	c      *ggml.Ctx
	g      ggml.Graph
	b      *q4builder
	logits ggml.Tensor
	hidden ggml.Tensor // the final streams of the last rows (for the MTP layer); nil: none
}

// graph returns the graph for n rows at the cache's position: the last one again when its
// shape is the same, else a new one (allocated before use).
func (m *Qwen4) graph(n int, all bool) (*q4graph, bool, error) {
	kv := min(m.ctx, (m.pos+n+kvPad-1)/kvPad*kvPad)
	key := graphKey{n, kv, all}
	if m.last != nil && m.last.key == key {
		return m.last, false, nil
	}
	c, err := m.l.NewCtx(32768, graphNodes)
	if err != nil {
		return nil, false, err
	}
	g := c.Graph(graphNodes)
	b := &q4builder{m: m, c: c, g: g, n: n, kv: kv, saveRows: all && n <= CheckRowsN, sparse: kv > m.Cfg.IdxTopK || qwen4ForceSparse}
	logits, hidden := b.build(all)
	c.Expand(g, c.Output(logits))
	if hidden != nil {
		c.Expand(g, c.Output(hidden))
	}
	if m.last != nil {
		m.last.c.Free()
	}
	m.last = &q4graph{key: key, c: c, g: g, b: b, logits: logits, hidden: hidden}
	return m.last, true, nil
}

// q4builder is one call's graph (llama.cpp's llama_model_qwen4exp::graph).
type q4builder struct {
	m     *Qwen4
	c     *ggml.Ctx
	g     ggml.Graph
	n, kv int
	start int // the position of the first row, set before each call
	// lo is the first position the attention sees (the MTP layer's cache starts anywhere)
	lo int
	// saveRows: a check's graph, the recurrences' inputs kept (q4pend)
	saveRows bool

	inEmb, inPle, inPos, inMask, inIdx ggml.Tensor
	// the slots' (one graph a call, qwen4slots.go): each layer's order of its experts (the slots'
	// first) and their mask (-inf: not in a slot), its true top k (out)
	slotPerm, slotMask, slotTrue []ggml.Tensor
	// sparse: the indexer chooses the attention's keys (kv past the dense context); its inputs:
	// the blocks' rope positions, their visibility a row, their cells, each row's unfinished
	// block's cells, the heads' weights
	sparse                                         bool
	inPoolPos, inPoolMask, inPoolIdx, inTail, inIW ggml.Tensor
}

func (b *q4builder) wt(il int, name string) ggml.Tensor {
	t, ok := b.m.w[fmt.Sprintf("blk.%d.%s", il, name)]
	if !ok {
		panic(fmt.Sprintf("ggmldec: no weight blk.%d.%s", il, name))
	}
	return t
}

func (b *q4builder) top(name string) ggml.Tensor {
	t, ok := b.m.w[name]
	if !ok {
		panic("ggmldec: no weight " + name)
	}
	return t
}

func (b *q4builder) side(t ggml.Tensor) { b.c.Expand(b.g, t) }

func (b *q4builder) norm(x, w ggml.Tensor) ggml.Tensor {
	return b.c.Mul(b.c.RMSNorm(x, b.m.Cfg.Eps), w)
}

// streamNorm is the RMS norm of each stream of x [Hidden, HC, rows] times w ([HC*Hidden], the
// converter's 1 + w).
func (b *q4builder) streamNorm(x, w ggml.Tensor) ggml.Tensor {
	cfg := &b.m.Cfg
	return b.c.Mul(b.c.RMSNorm(x, cfg.Eps), b.c.Reshape2D(w, int64(cfg.Hidden), int64(cfg.HC)))
}

// rowsOf is a view of rows [from, from+k) of each column of t (a 2 D tensor), made contiguous.
func (b *q4builder) rowsOf(t ggml.Tensor, from, k int64) ggml.Tensor {
	return b.c.Cont(b.c.View2D(t, k, t.Ne[1], t.Nb[1], uintptr(from)*b.m.l.RowSize(t.Type, 1)))
}

// hcMix is a block's mix of the streams x [Hidden, HC, rows] (llama.cpp's build_hc_mix): the
// streams normed, gated by sigmoid(up(silu(down(normed) / HC))), their mean; and with
// downInject's last HC rows the block's injection's logits ([HC, rows]; nil without).
func (b *q4builder) hcMix(x, norm, down, up ggml.Tensor, inject bool) (mixed, inj ggml.Tensor) {
	c, cfg := b.c, &b.m.Cfg
	E, HC, R := int64(cfg.Hidden), int64(cfg.HC), int64(cfg.HCRank)
	rows := x.Ne[2]
	xn := c.Reshape2D(b.streamNorm(x, norm), E*HC, rows)
	lo := c.Scale(c.MulMat(down, xn), 1/float32(HC)) // [R (+HC), rows]
	if inject {
		inj = b.rowsOf(lo, R, HC)
		lo = b.rowsOf(lo, 0, R)
	}
	gate := c.MulMat(up, c.SiLU(lo)) // [E*HC, rows]
	return c.HCPreGated(c.Reshape3D(xn, E, HC, rows), c.Reshape3D(gate, E, HC, rows), 1/float32(HC)), inj
}

// hcCombine is the streams res [Hidden, HC, rows] plus the block's output out [Hidden, rows]
// times each stream's weight 2 sigmoid(inj) (llama.cpp's build_hc_combine).
func (b *q4builder) hcCombine(res, out, inj ggml.Tensor) ggml.Tensor {
	c := b.c
	return c.HCPost(out, res, c.Scale(c.Sigmoid(inj), 2))
}

// lastStreams is a view of the last k rows of the streams res [Hidden, HC, rows].
func (b *q4builder) lastStreams(res ggml.Tensor, k int64) ggml.Tensor {
	return b.c.View3D(res, res.Ne[0], res.Ne[1], k, res.Nb[1], res.Nb[2], uintptr(res.Ne[2]-k)*res.Nb[2])
}

func (b *q4builder) lastRows(t ggml.Tensor, k int64) ggml.Tensor {
	return b.c.View2D(t, t.Ne[0], k, t.Nb[1], uintptr(t.Ne[1]-k)*t.Nb[1])
}

// build is the trunk: the logits of the last row (every row with all).
func (b *q4builder) build(all bool) (logits, hidden ggml.Tensor) {
	c, cfg, n := b.c, &b.m.Cfg, int64(b.n)
	E, HC := int64(cfg.Hidden), int64(cfg.HC)
	b.inEmb = c.Input(c.New2D(ggml.F32, E, n))
	if cfg.PLELayer >= 0 {
		b.inPle = c.Input(c.New2D(ggml.F32, int64(cfg.PLEDim*cfg.PLEHeads), n))
	}
	b.inPos = c.Input(c.New1D(ggml.I32, 4*n))
	if b.sparse {
		cp, P := int64(cfg.Compress), int64(b.kv/cfg.Compress)
		b.inPoolPos = c.Input(c.New1D(ggml.I32, 4*P))
		b.inPoolMask = c.Input(c.New2D(ggml.F16, P, n))
		b.inPoolIdx = c.Input(c.New2D(ggml.I32, cp, P))
		b.inTail = c.Input(c.New2D(ggml.I32, cp-1, n))
		b.inIW = c.Input(c.New2D(ggml.F32, int64(cfg.IdxHeads), n))
	}
	b.inMask = c.Input(c.New2D(ggml.F16, int64(b.kv), n))
	b.inIdx = c.Input(c.New1D(ggml.I64, n))
	wide := c.New3D(ggml.F32, E, HC, n) // the streams' shape (Repeat's)
	res := c.Repeat(c.Reshape3D(b.inEmb, E, 1, n), wide)
	keep := n
	if !all {
		keep = 1
		if b.m.mtp.on {
			keep = min(n, mtpRows)
		}
	}
	for il := range cfg.Layers {
		if il == cfg.PLELayer {
			res = b.ple(il, res)
		}
		cur, inj := b.hcMix(res, b.wt(il, "hc_attn_norm.weight"), b.wt(il, "hc_attn_down_inject.weight"), b.wt(il, "hc_attn_up.weight"), true)
		if cfg.Recurrent[il] {
			cur = b.linear(il, cur)
		} else {
			cur = b.attention(il, cur)
		}
		if il == cfg.Layers-1 && keep < n {
			cur, inj, res = b.lastRows(cur, keep), b.lastRows(inj, keep), b.lastStreams(res, keep)
		}
		res = b.hcCombine(res, cur, inj)
		cur, inj = b.hcMix(res, b.wt(il, "hc_ffn_norm.weight"), b.wt(il, "hc_ffn_down_inject.weight"), b.wt(il, "hc_ffn_up.weight"), true)
		res = b.hcCombine(res, b.moe(il, cur), inj)
	}
	if b.m.mtp.on {
		hidden = c.Cont(c.Reshape2D(c.Cont(res), E*HC, res.Ne[2]))
	}
	if !all && keep > 1 {
		res = b.lastStreams(res, 1)
	}
	// the final mixer is the output norm
	x, _ := b.hcMix(res, b.top("output_hc_norm.weight"), b.top("output_hc_down.weight"), b.top("output_hc_up.weight"), false)
	return c.MulMat(b.top("output.weight"), x), hidden
}

// ple is the n-gram embedding at layer il on the streams res (llama.cpp's build_ple): the rows'
// key a stream and one value, each stream's gate sigmoid of the signed square root of its normed
// key's dot product with its normed stream over sqrt(Hidden), the gated values plus the silu of
// the causal convolution of their norm (taps PLEN rows apart, the rows before from pleWin).
func (b *q4builder) ple(il int, res ggml.Tensor) ggml.Tensor {
	c, cfg, m := b.c, &b.m.Cfg, b.m
	E, HC, n := int64(cfg.Hidden), int64(cfg.HC), res.Ne[2]
	wide := E * HC
	key := c.Reshape3D(c.MulMat(b.wt(il, "ple_key.weight"), b.inPle), E, HC, n)
	val := c.MulMat(b.wt(il, "ple_value.weight"), b.inPle) // [E, n]
	key = b.streamNorm(key, b.wt(il, "ple_norm_key.weight"))
	q := b.streamNorm(res, b.wt(il, "ple_norm_query.weight"))
	s := c.Scale(c.SumRows(c.Mul(key, q)), 1/float32(math.Sqrt(float64(E)))) // [1, HC, n]
	// sign(s) sqrt(max(|s|, 1e-6)) as s / sqrt(max(|s|, 1e-6)): the same but below 1e-6
	gate := c.Sigmoid(c.Div(s, c.Sqrt(c.Clamp(c.Abs(s), 1e-6, float32(math.Inf(1))))))
	gated := c.Mul(c.Repeat(c.Reshape3D(val, E, 1, n), res), gate)
	normed := c.Reshape2D(b.streamNorm(gated, b.wt(il, "ple_norm_conv.weight")), wide, n)

	hist, dil := int64(cfg.pleHist()), int64(cfg.PLEN)
	if b.saveRows {
		b.side(c.Cpy(normed, c.View2D(m.plePend, wide, n, m.plePend.Nb[1], 0)))
	}
	padded := c.Concat(m.pleWin, normed, 1) // [wide, hist+n]
	b.side(c.Cpy(c.View2D(padded, wide, hist, padded.Nb[1], uintptr(n)*padded.Nb[1]), m.pleWin))
	var y ggml.Tensor
	for k := range int64(cfg.PLEConvK) {
		tap := c.View1D(m.pleTaps, wide, uintptr(k)*m.pleTaps.Nb[1])
		term := c.Mul(c.View2D(padded, wide, n, padded.Nb[1], uintptr(k*dil)*padded.Nb[1]), tap)
		if y == nil {
			y = term
		} else {
			y = c.Add(y, term)
		}
	}
	conv := c.Reshape3D(c.SiLU(y), E, HC, n)
	return c.Add(res, c.Add(gated, conv))
}

// attention is a full attention layer (dense): q with its gate, q and k normed, rope over the
// first RopeDims of each head, the cache written at the new positions and read up to them, the
// output gated by sigmoid of the gate.
func (b *q4builder) attention(il int, x ggml.Tensor) ggml.Tensor {
	c, cfg, n, l := b.c, &b.m.Cfg, int64(b.n), b.m.l
	if x.Ne[1] != n {
		n = x.Ne[1]
	}
	hd, nh, nkv := int64(cfg.HeadDim), int64(cfg.Heads), int64(cfg.KVHeads)
	qFull := c.MulMat(b.wt(il, "attn_q.weight"), x) // [2*hd*nh, n]
	k := c.MulMat(b.wt(il, "attn_k.weight"), x)
	v := c.MulMat(b.wt(il, "attn_v.weight"), x)
	es := uintptr(4)
	q := c.View3D(qFull, hd, nh, n, es*uintptr(2*hd), es*uintptr(2*hd*nh), 0)
	q = b.norm(q, b.wt(il, "attn_q_norm.weight"))
	k = b.norm(c.Reshape3D(k, hd, nkv, n), b.wt(il, "attn_k_norm.weight"))
	gate := c.Cont2D(c.View3D(qFull, hd, nh, n, es*uintptr(2*hd), es*uintptr(2*hd*nh), es*uintptr(hd)), hd*nh, n)
	v = c.Reshape3D(v, hd, nkv, n)
	q = c.RopeMulti(q, b.inPos, &b.m.rope)
	k = c.RopeMulti(k, b.inPos, &b.m.rope)
	mask := b.inMask
	if ki, ok := b.m.kidx[il]; ok {
		mask = b.indexer(il, x, ki, n)
	}

	kc := c.SetRows(b.m.kc[il], c.Reshape2D(k, hd*nkv, n), b.inIdx)
	vc := c.SetRows(b.m.vc[il], c.Reshape2D(v, hd*nkv, n), b.inIdx)
	b.side(kc)
	b.side(vc)
	f16 := l.RowSize(ggml.F16, hd)
	kv := int64(b.kv)
	kview := c.View3D(kc, hd, nkv, kv, f16, f16*uintptr(nkv), 0)
	vview := c.View3D(vc, hd, nkv, kv, f16, f16*uintptr(nkv), 0)
	o := c.FlashAttn(c.Permute(q, 0, 2, 1, 3), c.Permute(kview, 0, 2, 1, 3), c.Permute(vview, 0, 2, 1, 3),
		mask, float32(1/math.Sqrt(float64(hd))))
	o = c.Reshape2D(o, hd*nh, n)
	o = c.Mul(o, c.Sigmoid(gate))
	return c.MulMat(b.wt(il, "attn_output.weight"), o)
}

// indexer is attention layer il's sparse attention indexer (Qwen4's QSA: llama.cpp's
// build_qsa_sel, internal/llm/qwen4's indexer.go) on its input x: the rows' raw keys written to
// the layer's cache ki at their positions, and, past the dense context, the attention's mask of
// the keys each row keeps: the cells of its IdxTopK/Compress best complete blocks and of its own
// unfinished block. A block's key is the mean of its cells' raw keys, normed and rotated at its
// first position, made anew each call from the cache (no state of its own: a check's rows or an
// imported prefix need nothing more); a block's score the heads' relu(q·k) summed over
// sqrt(IdxDim). Within the dense context the mask is the causal one.
func (b *q4builder) indexer(il int, x, ki ggml.Tensor, n int64) ggml.Tensor {
	c, cfg := b.c, &b.m.Cfg
	D := int64(cfg.IdxDim)
	raw := c.MulMat(b.wt(il, "indexer.k_proj.weight"), x) // [D, n]
	kc := c.SetRows(ki, raw, b.inIdx)
	b.side(kc)
	if !b.sparse {
		return b.inMask
	}
	cp, P := int64(cfg.Compress), int64(b.kv/cfg.Compress)
	// the blocks' keys: the mean of each block's cells, normed, rotated at its first position
	cells := c.Reshape3D(c.Cast(c.View2D(kc, D, cp*P, kc.Nb[1], 0), ggml.F32), D, cp, P)
	var sum ggml.Tensor
	for j := range cp {
		v := c.View2D(cells, D, P, cells.Nb[2], uintptr(j)*cells.Nb[1])
		if sum == nil {
			sum = c.Cont(v)
		} else {
			sum = c.Add(sum, v)
		}
	}
	pooled := b.norm(c.Scale(sum, 1/float32(cp)), b.wt(il, "indexer.k_norm.weight"))
	pooled = c.RopeMulti(c.Reshape3D(pooled, D, 1, P), b.inPoolPos, &b.m.rope)
	q := c.Reshape3D(c.MulMat(b.wt(il, "indexer.q_proj.weight"), x), D, int64(cfg.IdxHeads), n)
	q = c.RopeMulti(b.norm(q, b.wt(il, "indexer.q_norm.weight")), b.inPos, &b.m.rope)
	score := c.LightningIndexer(q, pooled, b.inIW, b.inPoolMask) // [P, n]
	top := c.TopK(score, min(int(P), cfg.IdxTopK/cfg.Compress))
	return c.TopKMask(b.inMask, top, score, b.inPoolIdx, b.inTail)
}

// linear is a Gated DeltaNet layer (llama.cpp's build_layer_attn_linear): Qwen3.5's (Q35.linear)
// with q, k, v and the gate z from one matmul, beta and alpha from one, and a sigmoid output gate.
func (b *q4builder) linear(il int, x ggml.Tensor) ggml.Tensor {
	c, cfg, l := b.c, &b.m.Cfg, b.m.l
	n := x.Ne[1]
	S, Hk, Hv := int64(cfg.State), int64(cfg.KHeads), int64(cfg.VHeads)
	ch := int64(cfg.ConvChannels())
	ck := int64(cfg.ConvK)

	qkvz := c.MulMat(b.wt(il, "attn_qkv_gate.weight"), x) // [ch + S*Hv, n]
	qkv := c.Reshape3D(b.rowsOf(qkvz, 0, ch), ch, n, 1)
	z := b.rowsOf(qkvz, ch, S*Hv)
	ba := c.MulMat(b.wt(il, "ssm_beta_alpha.weight"), x) // [2*Hv, n]
	beta := c.Sigmoid(c.Reshape4D(b.rowsOf(ba, 0, Hv), 1, Hv, n, 1))
	alpha := c.Reshape3D(b.rowsOf(ba, Hv, Hv), Hv, n, 1)
	g := c.Mul(c.Softplus(c.Add(alpha, b.wt(il, "ssm_dt.bias"))), b.wt(il, "ssm_a"))
	g = c.Reshape4D(g, 1, Hv, n, 1)

	states := c.Reshape3D(b.m.conv[il], ck-1, ch, 1)
	convIn := c.Concat(states, c.Transpose(qkv), 0) // [ck-1+n, ch, 1]
	tail := c.View3D(convIn, ck-1, ch, 1, convIn.Nb[1], convIn.Nb[2], uintptr(n)*convIn.Nb[0])
	b.side(c.Cpy(tail, states))
	conv := c.SiLU(c.SSMConv(convIn, b.wt(il, "ssm_conv1d.weight"))) // [ch, n, 1]

	rs := func(k int64) uintptr { return l.RowSize(conv.Type, k) }
	q := c.View4D(conv, S, Hk, n, 1, rs(S), rs(ch), rs(ch)*uintptr(n), 0)
	k := c.View4D(conv, S, Hk, n, 1, rs(S), rs(ch), rs(ch)*uintptr(n), rs(S*Hk))
	v := c.View4D(conv, S, Hv, n, 1, rs(S), rs(ch), rs(ch)*uintptr(n), rs(2*S*Hk))
	l2 := func(t ggml.Tensor) ggml.Tensor {
		d := float32(t.Ne[0])
		return c.Scale(c.RMSNorm(t, cfg.Eps/d), 1/float32(math.Sqrt(float64(d))))
	}
	q, k = l2(q), l2(k)
	if b.saveRows {
		p := b.m.pend[il]
		save := func(src, dst ggml.Tensor) {
			b.side(c.Cpy(src, c.View1D(dst, src.Ne[0]*src.Ne[1]*src.Ne[2]*src.Ne[3], 0)))
		}
		save(q, p.q)
		save(k, p.k)
		save(v, p.v)
		save(g, p.g)
		save(beta, p.beta)
		save(qkv, p.qkv)
	}

	state := c.Reshape4D(b.m.ssm[il], S, S, Hv, 1)
	res := c.GatedDeltaNet(q, k, v, g, beta, state)
	f := func(k int64) uintptr { return l.RowSize(res.Type, k) }
	out := c.View4D(res, S, Hv, n, 1, f(S), f(S*Hv), f(S*Hv*n), 0)
	newState := c.View4D(res, S, S, Hv, 1, f(S), f(S*S), f(S*S*Hv), f(S*Hv*n))
	b.side(c.Cpy(newState, state))

	z4 := c.Reshape4D(z, S, Hv, n, 1)
	o := c.Mul(b.norm(out, b.wt(il, "ssm_norm.weight")), c.Sigmoid(z4))
	return c.MulMat(b.wt(il, "ssm_out.weight"), c.Reshape2D(o, S*Hv, n))
}

// moe is a layer's mixture of experts (llama.cpp's build_moe_ffn, softmax gating, the chosen
// weights normalized) plus its shared expert gated by sigmoid of its own gate.
func (b *q4builder) moe(il int, x ggml.Tensor) ggml.Tensor {
	if b.m.sl != nil {
		return b.fusedSlotMoE(il, x) // qwen4slots.go: the experts from the slots
	}
	c, cfg := b.c, &b.m.Cfg
	n, d, k := x.Ne[1], x.Ne[0], int64(cfg.ExpertsUsed)
	probs := c.SoftMax(c.MulMat(b.wt(il, "ffn_gate_inp.weight"), x)) // [experts, n]
	sel := c.ArgsortTopK(probs, cfg.ExpertsUsed)                     // [k, n]
	w := c.Reshape2D(c.GetRows(c.Reshape3D(probs, 1, int64(cfg.Experts), n), sel), k, n)
	w = c.Reshape3D(c.Div(w, c.SumRows(w)), 1, k, n)
	in := c.Reshape3D(x, d, 1, n)
	up := c.MulMatID(b.wt(il, "ffn_up_exps.weight"), in, sel)
	gate := c.MulMatID(b.wt(il, "ffn_gate_exps.weight"), in, sel)
	out := c.MulMatID(b.wt(il, "ffn_down_exps.weight"), c.SwiGLU(gate, up), sel) // [d, k, n]
	out = c.Mul(out, w)
	sum := c.View2D(out, d, n, out.Nb[2], 0)
	for i := int64(1); i < k; i++ {
		sum = c.Add(sum, c.View2D(out, d, n, out.Nb[2], uintptr(i)*out.Nb[1]))
	}
	sh := c.MulMat(b.wt(il, "ffn_down_shexp.weight"),
		c.SwiGLU(c.MulMat(b.wt(il, "ffn_gate_shexp.weight"), x), c.MulMat(b.wt(il, "ffn_up_shexp.weight"), x)))
	sg := c.Sigmoid(c.MulMat(c.Reshape2D(b.wt(il, "ffn_gate_inp_shexp.weight"), d, 1), x)) // [1, n]
	return c.Add(sum, c.Mul(sh, sg))
}

// positions are rope's: four a token, section-major, [p, p, p, 0].
func (b *q4builder) positions() []int32 {
	p := make([]int32, 4*b.n)
	for i := range b.n {
		for s := range 3 {
			p[s*b.n+i] = int32(b.start + i)
		}
	}
	return p
}

// setSparse sets the indexer's inputs of the rows from b.start: the blocks' first positions (rope's,
// section-major), each row's complete blocks (0, else -inf), the blocks' cells, each row's
// unfinished block's cells up to itself (b.kv where none: out of range, skipped), the heads'
// weights 1/sqrt(IdxDim).
func (b *q4builder) setSparse() {
	m, cfg := b.m, &b.m.Cfg
	cp, P, n := cfg.Compress, b.kv/cfg.Compress, b.n
	pos := make([]int32, 4*P)
	idx := make([]int32, cp*P)
	for j := range P {
		for s := range 3 {
			pos[s*P+j] = int32(j * cp)
		}
		for k := range cp {
			idx[j*cp+k] = int32(j*cp + k)
		}
	}
	mask := make([]uint16, P*n)
	tail := make([]int32, (cp-1)*n)
	for i := range n {
		p := b.start + i
		count := p + 1
		row := mask[i*P : (i+1)*P]
		for j := range row {
			if (j+1)*cp > count {
				row[j] = maskInf
			}
		}
		t := tail[i*(cp-1) : (i+1)*(cp-1)]
		for k := range t {
			t[k] = int32(b.kv)
		}
		if count%cp != 0 {
			for k, c := 0, p/cp*cp; c <= p; k, c = k+1, c+1 {
				t[k] = int32(c)
			}
		}
	}
	w := make([]float32, cfg.IdxHeads*n)
	for i := range w {
		w[i] = float32(1 / math.Sqrt(float64(cfg.IdxDim)))
	}
	ggml.Set(m.l, b.inPoolPos, pos)
	ggml.Set(m.l, b.inPoolMask, mask)
	ggml.Set(m.l, b.inPoolIdx, idx)
	ggml.Set(m.l, b.inTail, tail)
	ggml.Set(m.l, b.inIW, w)
}

func (b *q4builder) indices() []int64 {
	x := make([]int64, b.n)
	for i := range x {
		x[i] = int64(b.start + i)
	}
	return x
}
