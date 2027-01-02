package ggmldec

import (
	"cmp"
	"fmt"
	"math"
	"runtime"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
	"github.com/shibukawa/bonsaiai/internal/mapped"
)

// NemotronHArch is Nemotron-H MoE's GGUF architecture (llama.cpp's nemotron_h_moe:
// NVIDIA's Nemotron 3 Nano and Nemotron-Labs-Cascade-3-30B-A3B).
const NemotronHArch = "nemotron_h_moe"

// The kinds of a Nemotron-H block.
const (
	nhMamba = iota
	nhAttention
	nhMoE
)

// NemotronHConfig is Nemotron-H MoE's hyperparameters as the GGUF has them.
type NemotronHConfig struct {
	Hidden, Layers          int
	Heads, KVHeads, HeadDim int
	// the Mamba-2 mixer: its inner size, heads (time_step_rank), groups of B and C, state, kernel
	Inner, SSMHeads, Groups, State, ConvK int
	Experts, ExpertsUsed                  int
	ExpertScale                           float32 // the chosen weights' factor after their norm
	Eps                                   float32
	Vocab                                 int
	Kinds                                 []int // nhMamba, nhAttention or nhMoE, by layer
}

// ConvChannels is the channels of the Mamba mixer's convolution: x, B and C.
func (c *NemotronHConfig) ConvChannels() int { return c.Inner + 2*c.Groups*c.State }

// HeadDimSSM is a Mamba head's size.
func (c *NemotronHConfig) HeadDimSSM() int { return c.Inner / c.SSMHeads }

func readNemotronHConfig(f *gguf.File) (NemotronHConfig, error) {
	k := func(s string) string { return NemotronHArch + "." + s }
	num := func(s string) int {
		v, _ := f.Number(k(s))
		return int(v)
	}
	c := NemotronHConfig{
		Hidden: num("embedding_length"), Layers: num("block_count"), HeadDim: num("attention.key_length"),
		Inner: num("ssm.inner_size"), SSMHeads: num("ssm.time_step_rank"), Groups: num("ssm.group_count"),
		State: num("ssm.state_size"), ConvK: num("ssm.conv_kernel"),
		Experts: num("expert_count"), ExpertsUsed: num("expert_used_count"),
	}
	if a := f.String("general.architecture"); a != NemotronHArch {
		return c, fmt.Errorf("ggmldec: not a %s GGUF (%q)", NemotronHArch, a)
	}
	eps, _ := f.Number(k("attention.layer_norm_rms_epsilon"))
	c.Eps = float32(eps)
	sc, ok := f.Number(k("expert_weights_scale"))
	if !ok {
		sc = 1
	}
	c.ExpertScale = float32(sc)
	if v, ok := f.KV[k("expert_weights_norm")].(bool); ok && !v {
		return c, fmt.Errorf("ggmldec: %s without the chosen experts' weights normed", NemotronHArch)
	}
	// a layer's kind by its tensors (llama.cpp's by its kv heads and feed-forward size: the same
	// layers): ssm_in Mamba, attn_q attention, ffn_gate_inp MoE; the dense MLP blocks of other
	// Nemotron-H models are not taken
	has := func(il int, n string) bool { _, ok := f.Lookup(fmt.Sprintf("blk.%d.%s", il, n)); return ok }
	for il := range c.Layers {
		switch {
		case has(il, "ssm_in.weight"):
			c.Kinds = append(c.Kinds, nhMamba)
		case has(il, "attn_q.weight") && c.HeadDim > 0:
			q, _ := f.Lookup(fmt.Sprintf("blk.%d.attn_q.weight", il))
			kt, _ := f.Lookup(fmt.Sprintf("blk.%d.attn_k.weight", il))
			h, kvh := q.Shape[0]/c.HeadDim, kt.Shape[0]/c.HeadDim
			if (c.Heads != 0 && c.Heads != h) || (c.KVHeads != 0 && c.KVHeads != kvh) {
				return c, fmt.Errorf("ggmldec: %s's attention layers of %d/%d and %d/%d heads", NemotronHArch, c.Heads, c.KVHeads, h, kvh)
			}
			c.Heads, c.KVHeads = h, kvh
			c.Kinds = append(c.Kinds, nhAttention)
		case has(il, "ffn_gate_inp.weight"):
			c.Kinds = append(c.Kinds, nhMoE)
		default:
			return c, fmt.Errorf("ggmldec: %s's layer %d is none of Mamba, attention and MoE", NemotronHArch, il)
		}
	}
	emb, ok := f.Lookup("token_embd.weight")
	if !ok {
		return c, fmt.Errorf("ggmldec: no token_embd.weight")
	}
	c.Vocab = emb.Shape[0]
	if _, ok := f.Lookup("output.weight"); !ok {
		return c, fmt.Errorf("ggmldec: no output.weight (tied embeddings are not taken)")
	}
	if c.Hidden == 0 || c.Layers == 0 || c.Inner == 0 || c.SSMHeads == 0 || c.Groups == 0 || c.State == 0 || c.ConvK < 2 ||
		c.Inner%c.SSMHeads != 0 || c.SSMHeads%c.Groups != 0 || c.Experts == 0 || c.ExpertsUsed == 0 || (c.Heads == 0) != (c.KVHeads == 0) {
		return c, fmt.Errorf("ggmldec: not a %s GGUF (hidden %d, %d layers, Mamba %d/%d heads/%d groups, %d of %d experts, attention %d/%d)",
			NemotronHArch, c.Hidden, c.Layers, c.Inner, c.SSMHeads, c.Groups, c.ExpertsUsed, c.Experts, c.Heads, c.KVHeads)
	}
	return c, nil
}

// NemotronHTPBytes is the most bytes of the file's weights NemotronH puts on the HTP session
// (Qwen4HTPBytes's reasons: a session maps about 16 GiB in all); the first layers past it run on
// the CPU. With the Q4_0 experts (18.5 GB), a cache of 8192 and a prompt of 2048 (Snapdragon X2
// Plus, 2026-12-30): 13500 MiB put layers 0-13 on the CPU, 326 prompt tokens/s and 26.8 generated;
// 15000 layers 0-8, 419 and 25.3; 16000 layers 0-6, 471 and 22.9; the CPU alone 119 and 25.6.
// On GenieX v0.14.0 (2027-01-02): 12000 MiB 337-356 and 29.4-29.6, 13500 393-417 and 30.0-30.1,
// 15000 469-507 and 29.7-31.2, 16000 513-569 and 29.6-31.5 (a cache of 32768 and a prompt of
// 16384: 445-466 and 26.0-26.3 against 15000's 428-439 and 26.2); 16500 and more do not map.
var NemotronHTPBytes int64 = 16000 << 20

// NemotronHCPUThreads are the CPU backend's threads for a step or a check of drafts (0: ggml's
// default, 4), NemotronHPromptThreads for the prompt's calls of more rows (0: every core). The CPU
// layers bound the prompt, the memory a step: on a Snapdragon X2 Plus (6 cores; the experts-only
// GGUF, layers 0-8 on the CPU, a prompt of 2048) 4 threads read 424 prompt tokens/s and generated
// 25.2, 5 468 and 23.0, 6 504 and 22.4 (more threads, slower steps).
var (
	NemotronHCPUThreads    = 0
	NemotronHPromptThreads = 0
)

// nhScale multiplies the inputs of the projections back to the residual, their outputs divided
// by it again (for the experts folded into their weights), by site: the routed experts' down,
// the shared expert's down, ssm_out, attn_output. ggml-hexagon's decode products quantize
// activations to Q8_0 with an fp16 scale that is flushed below 6e-5 (inScale's note). Powers of
// two: exact. HTP0 against the CPU (160 tokens a step, mean KL): 0.049 with none, 0.036 with 64
// everywhere; the shared expert's relu² is large, and 128 there made infinities (NaN) where 256
// at the other sites did not, so it has none (0.041: the run's noise is about 0.02).
var nhScale = [4]float32{64, 1, 64, 64}

const (
	nhExpertsScale = iota
	nhSharedScale
	nhSSMScale
	nhAttnScale
)

// NemotronH is Nemotron-H MoE: Mamba-2 blocks, attention blocks without positions (NoPE) and
// mixture-of-experts blocks (sigmoid routing with a bias for the choice, relu² experts, a shared
// expert), each x + mixer(rmsnorm(x)).
type NemotronH struct {
	Cfg NemotronHConfig
	l   *ggml.Lib
	ctx int
	pos int

	file *gguf.File
	fm   *mapped.File
	tok  *mappedTable
	w    map[string]ggml.Tensor
	devs []*q4dev
	on   []int
	head int
	// CPULayers are the layers (from 0) the CPU runs, CPUBufferType its matrices' buffer type;
	// Placement names each device's layers
	CPULayers     int
	CPUBufferType string
	Placement     string

	kc, vc map[int]ggml.Tensor // [HeadDim*KVHeads, ctx] f16
	conv   map[int]ggml.Tensor // [(ConvK-1)*ConvChannels] f32
	ssm    map[int]ggml.Tensor // [State*HeadDimSSM*SSMHeads] f32
	ids    map[int]ggml.Tensor // the scans' state slot (0), one a device

	// checks of drafts (nemotronhstate.go): the most rows a check reads, the windows and scan
	// states before a check, a check's rows into each Mamba-2 layer (nhPend), the check in flight
	checkRows   int
	bconv, bssm map[int]ggml.Tensor
	pend        map[int]*nhPend
	check       nhChecked

	// the Mamba-2 layers' states, backups, saved rows and ids, and the replay's small weights (rw,
	// by name), on a device past the CPU in its host buffer type (HTP0-HOST, which the CPU reads
	// too: hostStates), so that the replay runs on the CPU alone and the HTP's session keeps the
	// check's graph lowered (it keeps the last graph's only)
	rw         map[string]ggml.Tensor
	hctx       []*ggml.Ctx
	hbuf       []ggml.Buffer
	hostStates bool

	// the CPU backend's threads for steps and checks, for the prompt's calls, and now
	stepThreads, promptThreads, threads int

	// the graphs of the model's calls and of the replay
	sched  *ggml.Scheduler
	last   *nhGraph
	rsched *ggml.Scheduler
	rlast  *nhGraph

	Stats Stats
}

func (m *NemotronH) stats() Stats     { return m.Stats }
func (m *NemotronH) statsRef() *Stats { return &m.Stats }

// OpenNemotronH loads a nemotron_h_moe GGUF onto a backend (the first layers past
// NemotronHTPBytes on the CPU), with a cache of ctx positions. The token table stays in the file.
func OpenNemotronH(l *ggml.Lib, be ggml.Backend, path string, ctx int) (*NemotronH, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	cfg, err := readNemotronHConfig(f)
	if err != nil {
		f.Close()
		return nil, err
	}
	m := &NemotronH{Cfg: cfg, l: l, ctx: ctx, file: f, w: map[string]ggml.Tensor{},
		kc: map[int]ggml.Tensor{}, vc: map[int]ggml.Tensor{}, conv: map[int]ggml.Tensor{}, ssm: map[int]ggml.Tensor{}, ids: map[int]ggml.Tensor{},
		checkRows: decoderCheckRows(CheckRowsN), bconv: map[int]ggml.Tensor{}, bssm: map[int]ggml.Tensor{}, pend: map[int]*nhPend{}}
	if m.fm, err = mapped.View(path); err != nil {
		f.Close()
		return nil, err
	}
	if m.tok, err = newMappedTable(f, m.fm, "token_embd.weight"); err != nil {
		m.fm.Close()
		f.Close()
		return nil, err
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
	m.stepThreads = cmp.Or(NemotronHCPUThreads, 4)
	m.promptThreads = cmp.Or(NemotronHPromptThreads, runtime.NumCPU())
	if err := m.setThreads(m.stepThreads); err != nil {
		m.Close()
		return nil, err
	}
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
	var bes []ggml.Backend
	for _, d := range m.devs[1:] {
		bes = append(bes, d.be)
	}
	if m.sched, err = l.NewScheduler(append(bes, cb), graphNodes); err != nil {
		m.Close()
		return nil, err
	}
	rbes := append(bes, cb)
	if m.hostStates {
		rbes = []ggml.Backend{cb}
	}
	if m.rsched, err = l.NewScheduler(rbes, 1024); err != nil {
		m.Close()
		return nil, err
	}
	if err := m.warmUp(); err != nil {
		m.Close()
		return nil, err
	}
	return m, nil
}

// warmUp reserves the largest graph's buffers, then reads one micro-batch and one token and
// forgets them (the backends' one-time work).
func (m *NemotronH) warmUp() error {
	n := min(UBatch, m.ctx-1)
	c, err := m.l.NewCtx(32768, graphNodes)
	if err != nil {
		return err
	}
	g := c.Graph(graphNodes)
	b := &nhBuilder{m: m, c: c, g: g, n: n, kv: m.ctx}
	c.Expand(g, c.Output(b.build(false)))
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

// loadWeights places the layers (NemotronHTPBytes, the attention caches past 8192 positions
// taken from it) and loads each device's weights; the token table stays in the file.
func (m *NemotronH) loadWeights() error {
	cfg := &m.Cfg
	size := func(n string) int64 {
		t, _ := m.file.Lookup(n)
		return int64(gguf.Size(t.Type, t.Len()))
	}
	skip := func(n string) bool { return n == "token_embd.weight" || layerOf(n) >= cfg.Layers }
	byLayer := make([]int64, cfg.Layers)
	var head int64
	for _, n := range m.file.Names() {
		switch il := layerOf(n); {
		case skip(n):
		case il >= 0:
			byLayer[il] += size(n)
		default:
			head += size(n)
		}
	}
	budget := NemotronHTPBytes
	if m.ctx > 8192 {
		attn := 0
		for _, k := range cfg.Kinds {
			if k == nhAttention {
				attn++
			}
		}
		budget -= int64(m.ctx-8192) * int64(attn) * int64(2*2*cfg.HeadDim*cfg.KVHeads)
	}
	m.on = make([]int, cfg.Layers)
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
		// layers on the CPU: the output layer too (its 374 MB of Q8_0 read there; on the HTP's
		// session a generated token was no faster, 23.8-24.9 tokens/s against 25.1-25.6, the
		// steps bound by the memory either way; Snapdragon X2 Plus, 2026-12-31)
		m.head = 0
	}
	for il := range cfg.Layers {
		if m.on[il] == 0 {
			m.CPULayers++
		}
	}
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

// NemotronHHostStates puts the Mamba-2 layers' states on a device past the CPU in its host buffer
// type, and runs the replay on the CPU alone (see NemotronH.rw): a check of 4 keeping 1 costs 4-10
// ms more than one keeping all, not 8-16 (HTP0, docs/design/llm-nemotron.md); the steps the same.
var NemotronHHostStates = true

func (m *NemotronH) makeState() error {
	cfg := &m.Cfg
	for _, dv := range m.devs {
		c, err := m.l.NewCtx(8*cfg.Layers+4, 1)
		if err != nil {
			return err
		}
		dv.sctx = c
	}
	at := func(il int) *ggml.Ctx {
		dv := m.devs[m.on[il]]
		dv.states++
		return dv.sctx
	}
	// the Mamba-2 layers' tensors: in the device's host buffer type past the CPU
	host := map[int]*ggml.Ctx{}
	hostType := map[int]ggml.BufferType{}
	m.hostStates = NemotronHHostStates
	for d, dv := range m.devs {
		if dv.cpu || !NemotronHHostStates {
			continue
		}
		dev, err := m.l.BackendDevice(dv.be)
		if err != nil {
			return err
		}
		bt, err := m.l.HostBufferType(dev)
		if err != nil {
			return err
		}
		if bt == 0 {
			m.hostStates = false
			continue
		}
		c, err := m.l.NewCtx(12*cfg.Layers+4, 1)
		if err != nil {
			return err
		}
		m.hctx = append(m.hctx, c)
		host[d], hostType[d] = c, bt
	}
	m.rw = map[string]ggml.Tensor{}
	mamba := func(il int) *ggml.Ctx {
		c, ok := host[m.on[il]]
		if !ok {
			return at(il)
		}
		for _, name := range []string{"ssm_conv1d.weight", "ssm_conv1d.bias", "ssm_a"} {
			key := fmt.Sprintf("blk.%d.%s", il, name)
			w := m.w[key]
			m.rw[key] = c.New4D(w.Type, w.Ne[0], w.Ne[1], w.Ne[2], w.Ne[3])
		}
		return c
	}
	ids := map[int]ggml.Tensor{} // by device
	for il, k := range cfg.Kinds {
		switch k {
		case nhMamba:
			c := mamba(il)
			m.conv[il] = c.New1D(ggml.F32, int64((cfg.ConvK-1)*cfg.ConvChannels()))
			m.ssm[il] = c.New1D(ggml.F32, int64(cfg.State*cfg.HeadDimSSM()*cfg.SSMHeads))
			m.bconv[il] = c.New1D(ggml.F32, m.conv[il].Ne[0])
			m.bssm[il] = c.New1D(ggml.F32, m.ssm[il].Ne[0])
			r := int64(m.checkRows)
			m.pend[il] = &nhPend{xbc: c.New1D(ggml.F32, int64(cfg.ConvChannels())*r), dt: c.New1D(ggml.F32, int64(cfg.SSMHeads)*r)}
			d := m.on[il]
			if _, ok := ids[d]; !ok {
				ids[d] = c.New1D(ggml.I32, 1)
			}
			m.ids[il] = ids[d]
		case nhAttention:
			m.kc[il] = at(il).New2D(ggml.F16, int64(cfg.HeadDim*cfg.KVHeads), int64(m.ctx))
			m.vc[il] = at(il).New2D(ggml.F16, int64(cfg.HeadDim*cfg.KVHeads), int64(m.ctx))
		}
	}
	for _, dv := range m.devs {
		if dv.states == 0 {
			continue
		}
		var err error
		if dv.sbuf, err = dv.sctx.Alloc(dv.be); err != nil {
			return fmt.Errorf("ggmldec: %s's states: %w", dv.name, err)
		}
		m.l.ClearBuffer(dv.sbuf, 0)
	}
	for d, c := range host {
		b, err := c.AllocIn(hostType[d])
		if err != nil {
			return fmt.Errorf("ggmldec: %s's states in its host buffer: %w", m.devs[d].name, err)
		}
		m.hbuf = append(m.hbuf, b)
		m.l.ClearBuffer(b, 0)
	}
	for key, t := range m.rw {
		m.l.Copy(m.w[key], t)
	}
	for _, t := range ids {
		ggml.Set(m.l, t, []int32{0})
	}
	m.Reset()
	return nil
}

// Reset empties the sequence: positions back to 0, the Mamba states and windows to zero.
func (m *NemotronH) Reset() {
	m.pos = 0
	for il, t := range m.conv {
		ggml.Set(m.l, t, make([]float32, t.Ne[0]))
		ggml.Set(m.l, m.ssm[il], make([]float32, m.ssm[il].Ne[0]))
	}
}

// Pos is the tokens in the cache.
func (m *NemotronH) Pos() int { return m.pos }

// VocabSize is the logits' size.
func (m *NemotronH) VocabSize() int { return m.Cfg.Vocab }

// Context is the positions the cache holds.
func (m *NemotronH) Context() int { return m.ctx }

// Close frees everything.
func (m *NemotronH) Close() {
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
	for _, b := range m.hbuf {
		m.l.FreeBuffer(b)
	}
	for _, c := range m.hctx {
		c.Free()
	}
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

// Forward reads toks after the cache's positions and returns the logits after the last token,
// or after every token when all is set (rows of Vocab). Longer inputs go in UBatch rows a graph.
func (m *NemotronH) Forward(toks []int32, all bool) ([]float32, error) {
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

func (m *NemotronH) forward(toks []int32, all bool) ([]float32, error) {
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
	t1 := time.Now()
	th := m.stepThreads
	if n > m.checkRows {
		th = m.promptThreads
	}
	if err := m.setThreads(th); err != nil {
		return nil, err
	}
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
	if b.inMask != nil {
		ggml.Set(m.l, b.inMask, causalMask(b.n, b.kv, 0, b.start, 0, 0))
		idx := make([]int64, n)
		for i := range idx {
			idx[i] = int64(b.start + i)
		}
		ggml.Set(m.l, b.inIdx, idx)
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
	t6 := time.Now()
	st.Embed += t1.Sub(t0)
	st.Build += t2.Sub(t1)
	st.Alloc += t3.Sub(t2)
	st.Set += t4.Sub(t3)
	st.Compute += t5.Sub(t4)
	st.Fetch += t6.Sub(t5)
	m.pos += n
	return out, nil
}

// setThreads sets the CPU backend's threads (NemotronHCPUThreads) when they change.
func (m *NemotronH) setThreads(n int) error {
	if n == m.threads {
		return nil
	}
	cpu := m.devs[0]
	if err := m.l.SetThreads(cpu.dev, cpu.be, n); err != nil {
		return err
	}
	m.threads = n
	return nil
}

type nhGraph struct {
	key    graphKey
	c      *ggml.Ctx
	g      ggml.Graph
	b      *nhBuilder
	logits ggml.Tensor
}

// graph returns the graph for n rows at the cache's position: the last one again when its
// shape is the same, else a new one (allocated before use).
func (m *NemotronH) graph(n int, all bool) (*nhGraph, bool, error) {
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
	b := &nhBuilder{m: m, c: c, g: g, n: n, kv: kv, saveRows: all && n <= m.checkRows}
	logits := b.build(all)
	c.Expand(g, c.Output(logits))
	if m.last != nil {
		m.last.c.Free()
	}
	m.last = &nhGraph{key: key, c: c, g: g, b: b, logits: logits}
	return m.last, true, nil
}

// nhBuilder is one call's graph (llama.cpp's llama_model_nemotron_h::graph).
type nhBuilder struct {
	m     *NemotronH
	c     *ggml.Ctx
	g     ggml.Graph
	n, kv int
	start int
	// saveRows: a check's graph, the Mamba-2 layers' rows kept (nhPend); replay: the replay's (small)
	saveRows, replay bool

	inEmb, inMask, inIdx ggml.Tensor
}

func (b *nhBuilder) wt(il int, name string) ggml.Tensor {
	t, ok := b.m.w[fmt.Sprintf("blk.%d.%s", il, name)]
	if !ok {
		panic(fmt.Sprintf("ggmldec: no weight blk.%d.%s", il, name))
	}
	return t
}

// small is a Mamba-2 layer's weight the replay reads: its copy in the host's memory there (rw).
func (b *nhBuilder) small(il int, name string) ggml.Tensor {
	if b.replay {
		if t, ok := b.m.rw[fmt.Sprintf("blk.%d.%s", il, name)]; ok {
			return t
		}
	}
	return b.wt(il, name)
}

func (b *nhBuilder) top(name string) ggml.Tensor {
	t, ok := b.m.w[name]
	if !ok {
		panic("ggmldec: no weight " + name)
	}
	return t
}

func (b *nhBuilder) side(t ggml.Tensor) { b.c.Expand(b.g, t) }

func (b *nhBuilder) norm(x, w ggml.Tensor) ggml.Tensor {
	return b.c.Mul(b.c.RMSNorm(x, b.m.Cfg.Eps), w)
}

// rowsOf is a view of rows [from, from+k) of each column of t (a 2 D tensor), made contiguous.
func (b *nhBuilder) rowsOf(t ggml.Tensor, from, k int64) ggml.Tensor {
	return b.c.Cont(b.c.View2D(t, k, t.Ne[1], t.Nb[1], uintptr(from)*b.m.l.RowSize(t.Type, 1)))
}

func (b *nhBuilder) lastRows(t ggml.Tensor, k int64) ggml.Tensor {
	return b.c.View2D(t, t.Ne[0], k, t.Nb[1], uintptr(t.Ne[1]-k)*t.Nb[1])
}

// down is w's product with x multiplied by nhScale[site], divided by it again.
func (b *nhBuilder) down(w, x ggml.Tensor, site int) ggml.Tensor {
	k := nhScale[site]
	if k == 1 {
		return b.c.MulMat(w, x)
	}
	return b.c.Scale(b.c.MulMat(w, b.c.Scale(x, k)), 1/k)
}

// relu2 is relu(x)².
func (b *nhBuilder) relu2(x ggml.Tensor) ggml.Tensor {
	r := b.c.ReLU(x)
	return b.c.Mul(r, r)
}

// build is the trunk: the logits of the last row (every row with all).
func (b *nhBuilder) build(all bool) ggml.Tensor {
	c, cfg, n := b.c, &b.m.Cfg, int64(b.n)
	E := int64(cfg.Hidden)
	b.inEmb = c.Input(c.New2D(ggml.F32, E, n))
	if cfg.Heads > 0 {
		b.inMask = c.Input(c.New2D(ggml.F16, int64(b.kv), n))
		b.inIdx = c.Input(c.New1D(ggml.I64, n))
	}
	x := b.inEmb
	for il, kind := range cfg.Kinds {
		cur := b.norm(x, b.wt(il, "attn_norm.weight"))
		switch kind {
		case nhMamba:
			cur = b.mamba(il, cur)
		case nhAttention:
			cur = b.attention(il, cur)
		default:
			cur = b.moe(il, cur)
		}
		if il == cfg.Layers-1 && !all && n > 1 {
			cur, x = b.lastRows(cur, 1), b.lastRows(x, 1)
		}
		x = c.Add(cur, x)
	}
	x = b.norm(x, b.top("output_norm.weight"))
	return c.MulMat(b.top("output.weight"), x)
}

// mamba is a Mamba-2 mixer (llama.cpp's build_mamba2_layer): in_proj to z, xBC and dt; the
// causal depthwise convolution of xBC (its last ConvK-1 rows kept) with its bias, silu; the
// selective scan; y + D x, gated by silu(z), its groups RMS-normed; out_proj.
func (b *nhBuilder) mamba(il int, x ggml.Tensor) ggml.Tensor {
	c, cfg := b.c, &b.m.Cfg
	n := x.Ne[1]
	inner, ch := int64(cfg.Inner), int64(cfg.ConvChannels())
	nh, hd, ng := int64(cfg.SSMHeads), int64(cfg.HeadDimSSM()), int64(cfg.Groups)

	zxbcdt := c.MulMat(b.wt(il, "ssm_in.weight"), x) // [inner + ch + nh, n]
	z := b.rowsOf(zxbcdt, 0, inner)
	xbc := c.Reshape3D(b.rowsOf(zxbcdt, inner, ch), ch, n, 1)
	dt := c.Add(b.rowsOf(zxbcdt, inner+ch, nh), b.wt(il, "ssm_dt.bias")) // [nh, n]
	if p := b.m.pend[il]; b.saveRows {
		b.side(c.Cpy(xbc, c.Reshape3D(c.View1D(p.xbc, ch*n, 0), ch, n, 1)))
		b.side(c.Cpy(dt, c.Reshape2D(c.View1D(p.dt, nh*n, 0), nh, n)))
	}

	xs, y := b.convScan(il, xbc, dt, n)
	y = c.Add(y, c.Mul(xs, b.wt(il, "ssm_d")))
	y = c.SwiGLU(c.Reshape4D(z, hd, nh, n, 1), y) // silu(z) y
	y = c.Reshape3D(y, inner/ng, ng, n)
	y = c.Mul(c.RMSNorm(y, cfg.Eps), b.wt(il, "ssm_norm.weight"))
	return b.down(b.wt(il, "ssm_out.weight"), c.Reshape2D(y, inner, n), nhSSMScale)
}

// convScan runs the layer's causal convolution over its window and xbc [ch, n, 1], then the
// scan from its state with dt [nh, n] (the window and the state moved past the n rows), and
// returns the scan's input x and its output y, each [hd, nh, n, 1].
func (b *nhBuilder) convScan(il int, xbc, dt ggml.Tensor, n int64) (xs, y ggml.Tensor) {
	c, cfg, l := b.c, &b.m.Cfg, b.m.l
	inner, ch, ck := int64(cfg.Inner), int64(cfg.ConvChannels()), int64(cfg.ConvK)
	nh, hd, ng, ds := int64(cfg.SSMHeads), int64(cfg.HeadDimSSM()), int64(cfg.Groups), int64(cfg.State)
	// the window and the scan's state read from the layer's (the replay: from those before the
	// check, bconv and bssm) and written to the layer's
	from, sfrom := b.m.conv[il], b.m.ssm[il]
	if b.replay {
		from, sfrom = b.m.bconv[il], b.m.bssm[il]
	}
	states := c.Reshape3D(from, ck-1, ch, 1)
	convIn := c.Concat(states, c.Transpose(xbc), 0) // [ck-1+n, ch, 1]
	tail := c.View3D(convIn, ck-1, ch, 1, convIn.Nb[1], convIn.Nb[2], uintptr(n)*convIn.Nb[0])
	b.side(c.Cpy(tail, c.Reshape3D(b.m.conv[il], ck-1, ch, 1)))
	conv := c.SSMConv(convIn, b.small(il, "ssm_conv1d.weight")) // [ch, n, 1]
	conv = c.SiLU(c.Add(conv, b.small(il, "ssm_conv1d.bias")))

	rs := func(k int64) uintptr { return l.RowSize(conv.Type, k) }
	xs = c.View4D(conv, hd, nh, n, 1, rs(hd), rs(ch), rs(ch)*uintptr(n), 0)
	B := c.View4D(conv, ds, ng, n, 1, rs(ds), rs(ch), rs(ch)*uintptr(n), rs(inner))
	C := c.View4D(conv, ds, ng, n, 1, rs(ds), rs(ch), rs(ch)*uintptr(n), rs(inner+ng*ds))

	s := c.Reshape4D(sfrom, ds, hd, nh, 1)
	res := c.SSMScan(s, xs, c.Reshape3D(dt, nh, n, 1), b.small(il, "ssm_a"), B, C, b.m.ids[il])
	f := l.RowSize(res.Type, 1)
	// y made contiguous: ggml-hexagon's lowering to f16 (GGML_HEXAGON_OPLOWER) read the view of
	// the scan's result wrong (NaN on HTP0, TestNemotronHTiny; right with the lowering off)
	y = c.Cont(c.View4D(res, hd, nh, n, 1, f*uintptr(hd), f*uintptr(hd*nh), f*uintptr(hd*nh*n), 0))
	b.side(c.Cpy(c.View1D(res, ds*hd*nh, f*uintptr(hd*nh*n)), b.m.ssm[il]))

	return xs, y
}

// attention is grouped-query attention without positions (NoPE), its keys and values written
// to the layer's cache at their positions.
func (b *nhBuilder) attention(il int, x ggml.Tensor) ggml.Tensor {
	c, cfg, l := b.c, &b.m.Cfg, b.m.l
	n := x.Ne[1]
	hd, nh, nkv := int64(cfg.HeadDim), int64(cfg.Heads), int64(cfg.KVHeads)
	q := c.Reshape3D(c.MulMat(b.wt(il, "attn_q.weight"), x), hd, nh, n)
	k := c.MulMat(b.wt(il, "attn_k.weight"), x)
	v := c.MulMat(b.wt(il, "attn_v.weight"), x)
	kc := c.SetRows(b.m.kc[il], k, b.inIdx)
	vc := c.SetRows(b.m.vc[il], v, b.inIdx)
	b.side(kc)
	b.side(vc)
	f16 := l.RowSize(ggml.F16, hd)
	kv := int64(b.kv)
	kview := c.View3D(kc, hd, nkv, kv, f16, f16*uintptr(nkv), 0)
	vview := c.View3D(vc, hd, nkv, kv, f16, f16*uintptr(nkv), 0)
	o := c.FlashAttn(c.Permute(q, 0, 2, 1, 3), c.Permute(kview, 0, 2, 1, 3), c.Permute(vview, 0, 2, 1, 3),
		b.inMask, float32(1/math.Sqrt(float64(hd))))
	return b.down(b.wt(il, "attn_output.weight"), c.Reshape2D(o, hd*nh, n), nhAttnScale)
}

// moe is a mixture of experts (llama.cpp's build_moe_ffn, sigmoid gating): the experts chosen
// by their sigmoid scores plus the bias exp_probs_b, weighted by their scores normed to sum 1
// times ExpertScale; relu² experts without a gate; plus the shared expert (relu² too).
func (b *nhBuilder) moe(il int, x ggml.Tensor) ggml.Tensor {
	c, cfg := b.c, &b.m.Cfg
	n, d, k := x.Ne[1], x.Ne[0], int64(cfg.ExpertsUsed)
	probs := c.Sigmoid(c.MulMat(b.wt(il, "ffn_gate_inp.weight"), x)) // [experts, n]
	sel := c.ArgsortTopK(c.Add(probs, b.wt(il, "exp_probs_b.bias")), cfg.ExpertsUsed)
	w := c.Reshape2D(c.GetRows(c.Reshape3D(probs, 1, int64(cfg.Experts), n), sel), k, n)
	// normed, times the scale, over nhScale (the down products' inputs times it)
	es := nhScale[nhExpertsScale]
	w = c.Scale(c.Div(w, c.SumRows(w)), cfg.ExpertScale/es)
	in := c.Reshape3D(x, d, 1, n)
	up := c.MulMatID(b.wt(il, "ffn_up_exps.weight"), in, sel) // [ff, k, n]
	act := b.relu2(up)
	if es != 1 {
		act = c.Scale(act, es)
	}
	out := c.MulMatID(b.wt(il, "ffn_down_exps.weight"), act, sel) // [d, k, n]
	out = c.Mul(out, c.Reshape3D(w, 1, k, n))
	sum := c.View2D(out, d, n, out.Nb[2], 0)
	for i := int64(1); i < k; i++ {
		sum = c.Add(sum, c.View2D(out, d, n, out.Nb[2], uintptr(i)*out.Nb[1]))
	}
	sh := b.down(b.wt(il, "ffn_down_shexp.weight"), b.relu2(c.MulMat(b.wt(il, "ffn_up_shexp.weight"), x)), nhSharedScale)
	return c.Add(sum, sh)
}
