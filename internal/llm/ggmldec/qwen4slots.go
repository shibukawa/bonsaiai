package ggmldec

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai/internal/ggml"
	"github.com/shibukawa/bonsaiai/internal/gguf"
)

// Expert slots on the HTP (docs/design/qualcomm-hexagon.md, "Expert slots on the HTP"): the HTP
// holds Slots of each layer's 256 routed experts, and the host writes the experts a token lacks
// into them. A token runs as Layers+1 graphs (segments): segment s runs layer s-1's experts (the
// slots' ids and weights the host set), layer s's mixer and its router, whose choice the host
// reads; the last segment the output layer. The residual streams, the experts' input and the
// streams' injection stay on the HTP between segments.
//
// The HTP repacks a weight in place at the first graph that uses it, once: the slots are filled
// raw once (the first Slots experts), and every later write is of repacked bytes through I8
// tensors over the slot. The repacked experts come from a file made once on the HTP
// (BuildQwen4Slots): each layer's 256 experts loaded, repacked by a graph, read out.

// q4routed are the names of a layer's routed experts' weights, gate, up and down.
var q4routed = [3]string{"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}

func isRouted(n string) bool {
	for _, s := range q4routed {
		if strings.HasSuffix(n, "."+s) {
			return true
		}
	}
	return false
}

// q4slotsMagic starts a file of repacked experts: then layers, experts, the three tensors'
// repacked bytes an expert (uint64 each), the key of the GGUF and the DSP's bundle, and the
// experts from offset 4096, a layer's after another, an expert's three tensors together (one
// read a miss), each expert padded to 4096 bytes.
const q4slotsMagic = "Q4SLOTS1"

// q4slotsKey is a GGUF's and the HTP library's: the size and time of the file, the DSP's folder
// (the bundle's key: the repacked layout is its).
func q4slotsKey(path, libDir string) (uint64, error) {
	st, err := os.Stat(path)
	if err != nil {
		return 0, err
	}
	h := fnv.New64a()
	fmt.Fprintf(h, "%d %d %s", st.Size(), st.ModTime().UnixNano(), libDir)
	return h.Sum64(), nil
}

type q4slotsHeader struct {
	layers, experts int
	strides         [3]int // a slot's repacked bytes of gate, up, down
	key             uint64
}

func (h q4slotsHeader) expertBytes() int {
	n := h.strides[0] + h.strides[1] + h.strides[2]
	return (n + 4095) &^ 4095
}

func (h q4slotsHeader) offset(il, e int) int64 {
	return 4096 + (int64(il)*int64(h.experts)+int64(e))*int64(h.expertBytes())
}

func readSlotsHeader(f *os.File) (q4slotsHeader, error) {
	b := make([]byte, 64)
	if _, err := f.ReadAt(b, 0); err != nil {
		return q4slotsHeader{}, err
	}
	if string(b[:8]) != q4slotsMagic {
		return q4slotsHeader{}, errors.New("ggmldec: not a file of repacked experts")
	}
	u := func(i int) int { return int(binary.LittleEndian.Uint64(b[8+8*i:])) }
	return q4slotsHeader{layers: u(0), experts: u(1), strides: [3]int{u(2), u(3), u(4)}, key: binary.LittleEndian.Uint64(b[48:])}, nil
}

// BuildQwen4Slots writes the repacked experts of a qwen4exp GGUF to out (about 16 GB for the Q3_K
// package), a layer at a time on the backend be (an HTP session: the layout is its), unless out
// is already the file's for this GGUF and bundle.
func BuildQwen4Slots(l *ggml.Lib, be ggml.Backend, path, out string) error {
	key, err := q4slotsKey(path, l.Dir)
	if err != nil {
		return err
	}
	if f, err := os.Open(out); err == nil {
		h, err := readSlotsHeader(f)
		f.Close()
		if err == nil && h.key == key {
			return nil
		}
	}
	m, err := openQwen4Meta(path)
	if err != nil {
		return err
	}
	defer m.file.Close()
	cd, err := l.DeviceByName("CPU")
	if err != nil {
		return err
	}
	cb, err := l.Open(cd)
	if err != nil {
		return err
	}
	defer l.Close(cb)
	cfg := &m.Cfg
	tmp := out + ".part"
	f, err := os.Create(tmp)
	if err != nil {
		return err
	}
	defer f.Close()
	var h q4slotsHeader
	h.layers, h.experts, h.key = cfg.Layers, cfg.Experts, key
	t0 := time.Now()
	for il := range cfg.Layers {
		names := make([]string, 3)
		for i, s := range q4routed {
			names[i] = fmt.Sprintf("blk.%d.%s", il, s)
		}
		wc, wb, w, err := loadTensors(l, be, m.file, names)
		if err != nil {
			return fmt.Errorf("ggmldec: layer %d's experts: %w", il, err)
		}
		gate, up, down := w[names[0]], w[names[1]], w[names[2]]
		// a graph over the three repacks them (graph-optimize's rt-repack)
		c, err := l.NewCtx(16, 64)
		if err != nil {
			return err
		}
		x := c.Input(c.New2D(ggml.F32, int64(cfg.Hidden), 1))
		ids := c.Input(c.New2D(ggml.I32, int64(cfg.ExpertsUsed), 1))
		in := c.Reshape3D(x, int64(cfg.Hidden), 1, 1)
		y := c.Output(c.MulMatID(down, c.SwiGLU(c.MulMatID(gate, in, ids), c.MulMatID(up, in, ids)), ids))
		g := c.Graph(64, y)
		s, err := l.NewScheduler([]ggml.Backend{be, cb}, 64)
		if err != nil {
			return err
		}
		if err := s.Alloc(g); err != nil {
			return err
		}
		ggml.Set(l, x, make([]float32, cfg.Hidden))
		idv := make([]int32, cfg.ExpertsUsed)
		for i := range idv {
			idv[i] = int32(i)
		}
		ggml.Set(l, ids, idv)
		if err := s.Compute(g); err != nil {
			return err
		}
		ts := []ggml.Tensor{gate, up, down}
		var st [3]int
		for i, t := range ts {
			st[i] = int(l.AllocSize(wb, t)) / cfg.Experts
		}
		if il == 0 {
			h.strides = st
			if err := writeSlotsHeader(f, h); err != nil {
				return err
			}
		} else if st != h.strides {
			return fmt.Errorf("ggmldec: layer %d's experts repack to %v bytes, layer 0's %v", il, st, h.strides)
		}
		ac, err := l.NewCtx(3*cfg.Experts, 1)
		if err != nil {
			return err
		}
		buf := make([]byte, h.expertBytes())
		for e := range cfg.Experts {
			o := 0
			for i, t := range ts {
				v, err := ac.Over(wb, t, uintptr(e*st[i]), st[i])
				if err != nil {
					return err
				}
				ggml.Get(l, v, buf[o:o+st[i]])
				o += st[i]
			}
			if _, err := f.WriteAt(buf, h.offset(il, e)); err != nil {
				return err
			}
		}
		ac.Free()
		s.Free()
		c.Free()
		l.FreeBuffer(wb)
		wc.Free()
		fmt.Fprintf(os.Stderr, "ggmldec: repacked layer %d's experts (%v)\n", il, time.Since(t0).Round(time.Second))
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(tmp, out)
}

func writeSlotsHeader(f *os.File, h q4slotsHeader) error {
	b := make([]byte, 4096)
	copy(b, q4slotsMagic)
	for i, v := range []int{h.layers, h.experts, h.strides[0], h.strides[1], h.strides[2]} {
		binary.LittleEndian.PutUint64(b[8+8*i:], uint64(v))
	}
	binary.LittleEndian.PutUint64(b[48:], h.key)
	_, err := f.WriteAt(b, 0)
	return err
}

// openQwen4Meta reads a GGUF's configuration alone.
func openQwen4Meta(path string) (*Qwen4, error) {
	m := &Qwen4{}
	var err error
	if m.file, err = gguf.Open(path); err != nil {
		return nil, err
	}
	if m.Cfg, err = readQwen4Config(m.file); err != nil {
		m.file.Close()
		return nil, err
	}
	return m, nil
}

// q4slots is a Qwen4's slots: a bank a layer on the HTP, the I8 tensors over each slot, which
// expert each slot holds, the segments' graphs.
type q4slots struct {
	n int // slots a layer
	// fused: a call is one graph, each layer choosing its top k among the experts in its slots
	// (the experts not in one left out, the next in a slot in their place), the host writing the
	// experts the true top k lacked after the call; else a token runs as segments, exact
	fused bool
	// async: the fused slots' loads go on during the next call (slotsAfter)
	async   bool
	pending []slotLoad
	done    chan error
	// perm[il][j] is the expert at layer il's place j of the graph's order (the slots' first:
	// place j < n is slot j), pos its inverse; mask[il][j] 0 for a slot's expert, -inf else
	perm [][]int32
	pos  [][]int
	mask [][]float32
	file *os.File
	hdr  q4slotsHeader

	// a layer's bank in a buffer of its own (one of all would be a multi-buffer, which the I8
	// tensors cannot be placed in)
	bctx  []*ggml.Ctx
	bbuf  []ggml.Buffer
	banks [][3]ggml.Tensor // by layer: gate, up, down [.., .., n]
	vctx  *ggml.Ctx
	views [][][3]ggml.Tensor // by layer, slot

	holds [][]int   // by layer, slot: the expert (-1 none)
	at    [][]int   // by layer, expert: its slot (-1 none)
	used  [][]int64 // by layer, slot: the tick it last ran
	tick  int64

	sctx          *ggml.Ctx
	sbuf          ggml.Buffer
	res, cur, inj ggml.Tensor // between segments, on the HTP

	segs []*q4seg
	cpu  ggml.Backend
	htp  ggml.Backend

	bufs [][]byte // read buffers, one a miss of a layer
	ids  []int32
	w    []float32
	sel  []int32
	prob []float32

	Stats SlotStats
}

// SlotStats are the slots' counts and times since the last ResetStats.
type SlotStats struct {
	Tokens, Runs, Misses int
	Loads                int // experts written into slots (fused: the misses of the calls before)
	Compute, Host        time.Duration
	Wait                 time.Duration // for the loads of the call before (async)
	Read, Write          time.Duration
}

type q4seg struct {
	s      int
	kv     int
	sparse bool
	c      *ggml.Ctx
	g      ggml.Graph
	sched  *ggml.Scheduler
	b      *q4builder
	ids, w ggml.Tensor
	sel    ggml.Tensor
	probs  ggml.Tensor
	logits ggml.Tensor
	// Compute is the segment's computations' time since the last ResetSlotStats, Splits its
	// graph's parts by backend
	Compute time.Duration
	Splits  int
}

// OpenQwen4Slots loads a qwen4exp GGUF onto an HTP session with slots experts a layer there,
// every layer on it, the repacked experts read from repacked (BuildQwen4Slots's), a cache of ctx
// positions. fused: a call is one graph (Forward), the experts not in a slot left out; else a
// token at a time as segments (SlotsForward), exact.
func OpenQwen4Slots(l *ggml.Lib, be ggml.Backend, path, repacked string, slots, ctx int, fused bool) (*Qwen4, error) {
	m, err := openQwen4(l, be, path, ctx, slots)
	if err != nil {
		return nil, err
	}
	sl := m.sl
	sl.fused = fused
	if sl.file, err = os.Open(repacked); err != nil {
		m.Close()
		return nil, err
	}
	if sl.hdr, err = readSlotsHeader(sl.file); err != nil {
		m.Close()
		return nil, err
	}
	key, err := q4slotsKey(path, l.Dir)
	if err != nil {
		m.Close()
		return nil, err
	}
	if sl.hdr.key != key || sl.hdr.layers != m.Cfg.Layers || sl.hdr.experts != m.Cfg.Experts {
		m.Close()
		return nil, fmt.Errorf("ggmldec: %s is not the repacked experts of %s on this bundle (BuildQwen4Slots)", repacked, path)
	}
	if err := m.slotsOpen(); err != nil {
		m.Close()
		return nil, err
	}
	return m, nil
}

// slotBytes is what the banks take on the HTP: n slots of each layer's three tensors, as the
// HTP repacks them (estimated from the file's sizes, Q3_K's 7/6 larger).
func (m *Qwen4) slotBytes(n int) int64 {
	var b int64
	for il := range m.Cfg.Layers {
		for _, s := range q4routed {
			t, ok := m.file.Lookup(fmt.Sprintf("blk.%d.%s", il, s))
			if !ok {
				continue
			}
			size := int64(gguf.Size(t.Type, t.Len())) / int64(m.Cfg.Experts) * int64(n)
			b += size * 7 / 6
		}
	}
	return b
}

// slotsOpen makes the banks (filled raw with the first n experts), the states between segments
// and the segments' graphs, then runs one token (the graphs' first use repacks the banks) and
// makes the I8 tensors over the slots.
func (m *Qwen4) slotsOpen() error {
	sl, cfg, l := m.sl, &m.Cfg, m.l
	dv := m.devs[len(m.devs)-1]
	if dv.cpu {
		return errors.New("ggmldec: the slots need an HTP session")
	}
	sl.htp, sl.cpu = dv.be, m.devs[0].be
	L, E, n := cfg.Layers, cfg.Experts, sl.n
	var err error
	sl.banks = make([][3]ggml.Tensor, L)
	sl.bctx, sl.bbuf = make([]*ggml.Ctx, L), make([]ggml.Buffer, L)
	for il := range L {
		if sl.bctx[il], err = l.NewCtx(4, 1); err != nil {
			return err
		}
		for i, s := range q4routed {
			t, _ := m.file.Lookup(fmt.Sprintf("blk.%d.%s", il, s))
			ne := make([]int64, len(t.Shape))
			for j, d := range t.Shape {
				ne[len(t.Shape)-1-j] = int64(d)
			}
			sl.banks[il][i] = sl.bctx[il].New3D(ggml.Type(t.Type), ne[0], ne[1], int64(n))
		}
		if sl.bbuf[il], err = sl.bctx[il].Alloc(sl.htp); err != nil {
			return fmt.Errorf("ggmldec: layer %d's bank of %d slots: %w", il, n, err)
		}
		l.MarkWeights(sl.bbuf[il])
	}
	sl.holds, sl.at, sl.used = make([][]int, L), make([][]int, L), make([][]int64, L)
	for il := range L {
		for i, s := range q4routed {
			b, err := m.file.Bytes(fmt.Sprintf("blk.%d.%s", il, s))
			if err != nil {
				return err
			}
			ggml.Set(l, sl.banks[il][i], b[:len(b)/E*n])
		}
		sl.holds[il], sl.at[il], sl.used[il] = make([]int, n), make([]int, E), make([]int64, n)
		for e := range E {
			sl.at[il][e] = -1
		}
		for s := range n {
			sl.holds[il][s], sl.at[il][s] = s, s
		}
	}
	if sl.sctx, err = l.NewCtx(4, 1); err != nil {
		return err
	}
	H, HC := int64(cfg.Hidden), int64(cfg.HC)
	sl.res = sl.sctx.New3D(ggml.F32, H, HC, 1)
	sl.cur = sl.sctx.New2D(ggml.F32, H, 1)
	sl.inj = sl.sctx.New2D(ggml.F32, HC, 1)
	if sl.sbuf, err = sl.sctx.Alloc(sl.htp); err != nil {
		return err
	}
	l.ClearBuffer(sl.sbuf, 0)
	sl.segs = make([]*q4seg, L+1)
	k := cfg.ExpertsUsed
	sl.ids, sl.w, sl.sel, sl.prob = make([]int32, k), make([]float32, k), make([]int32, k), make([]float32, E)
	sl.bufs = make([][]byte, k)
	for i := range sl.bufs {
		sl.bufs[i] = make([]byte, sl.hdr.expertBytes())
	}
	sl.perm, sl.pos, sl.mask = make([][]int32, L), make([][]int, L), make([][]float32, L)
	for il := range L {
		sl.perm[il], sl.pos[il], sl.mask[il] = make([]int32, E), make([]int, E), make([]float32, E)
		for e := range E {
			sl.perm[il][e], sl.pos[il][e] = int32(e), e // slot s holds expert s
			if e >= n {
				sl.mask[il][e] = float32(math.Inf(-1))
			}
		}
	}
	// the first token: the graphs made and allocated (the banks repacked)
	if sl.fused {
		var bes []ggml.Backend
		for _, d := range m.devs[1:] {
			bes = append(bes, d.be)
		}
		if m.sched, err = l.NewScheduler(append(bes, m.devs[0].be), graphNodes); err != nil {
			return err
		}
		if _, err := m.Forward([]int32{0}, false); err != nil {
			return err
		}
	} else if _, err := m.slotsForward([]int32{0}, true); err != nil {
		return err
	}
	// the I8 tensors over every slot
	if sl.vctx, err = l.NewCtx(3*L*n+1, 1); err != nil {
		return err
	}
	sl.views = make([][][3]ggml.Tensor, L)
	for il := range L {
		sl.views[il] = make([][3]ggml.Tensor, n)
		for i := range 3 {
			t := sl.banks[il][i]
			stride := int(l.AllocSize(sl.bbuf[il], t)) / n
			if stride != sl.hdr.strides[i] {
				return fmt.Errorf("ggmldec: a slot of layer %d's tensor %d is %d bytes, the repacked file's %d", il, i, stride, sl.hdr.strides[i])
			}
			for s := range n {
				if sl.views[il][s][i], err = sl.vctx.Over(sl.bbuf[il], t, uintptr(s*stride), stride); err != nil {
					return err
				}
			}
		}
	}
	m.Reset()
	m.Stats = Stats{}
	sl.Stats = SlotStats{}
	return nil
}

func (sl *q4slots) close(l *ggml.Lib) {
	if sl.done != nil {
		<-sl.done
	}
	for _, s := range sl.segs {
		if s != nil {
			s.sched.Free()
			s.c.Free()
		}
	}
	for _, b := range append(sl.bbuf, sl.sbuf) {
		if b != 0 {
			l.FreeBuffer(b)
		}
	}
	for _, c := range append(sl.bctx, sl.vctx, sl.sctx) {
		if c != nil {
			c.Free()
		}
	}
	if sl.file != nil {
		sl.file.Close()
	}
}

// segment returns segment s's graph for the cache's position, made anew when its attention's
// shape changed.
func (m *Qwen4) segment(s int) (*q4seg, error) {
	sl, cfg := m.sl, &m.Cfg
	kv := min(m.ctx, (m.pos+1+kvPad-1)/kvPad*kvPad)
	attn := s < cfg.Layers && !cfg.Recurrent[s]
	sparse := kv > cfg.IdxTopK || qwen4ForceSparse
	if g := sl.segs[s]; g != nil && (!attn || (g.kv == kv && g.sparse == sparse)) {
		return g, nil
	}
	if g := sl.segs[s]; g != nil {
		g.c.Free()
	} else {
		sched, err := m.l.NewScheduler([]ggml.Backend{sl.htp, sl.cpu}, 4096)
		if err != nil {
			return nil, err
		}
		sl.segs[s] = &q4seg{s: s, sched: sched}
	}
	g := sl.segs[s]
	c, err := m.l.NewCtx(4096, 4096)
	if err != nil {
		return nil, err
	}
	g.c, g.kv, g.sparse = c, kv, sparse
	g.g = c.Graph(4096)
	g.b = &q4builder{m: m, c: c, g: g.g, n: 1, kv: kv, sparse: sparse}
	g.b.segment(g)
	if err := g.sched.Alloc(g.g); err != nil {
		return nil, fmt.Errorf("ggmldec: segment %d: %w", s, err)
	}
	return g, nil
}

// segment builds segment g.s: layer s-1's experts from the slots, layer s's mixer and router (or
// the output layer).
func (b *q4builder) segment(g *q4seg) {
	c, cfg, sl := b.c, &b.m.Cfg, b.m.sl
	E, HC, k := int64(cfg.Hidden), int64(cfg.HC), int64(cfg.ExpertsUsed)
	s := g.s
	var res ggml.Tensor
	if s == 0 {
		b.inEmb = c.Input(c.New2D(ggml.F32, E, 1))
		res = c.Repeat(c.Reshape3D(b.inEmb, E, 1, 1), c.New3D(ggml.F32, E, HC, 1))
	} else {
		g.ids = c.Input(c.New2D(ggml.I32, k, 1))
		g.w = c.Input(c.New3D(ggml.F32, 1, k, 1))
		res = b.hcCombine(sl.res, b.slotMoE(s-1, sl.cur, g.ids, g.w), sl.inj)
	}
	if s == cfg.Layers {
		x, _ := b.hcMix(res, b.top("output_hc_norm.weight"), b.top("output_hc_down.weight"), b.top("output_hc_up.weight"), false)
		g.logits = c.Output(c.MulMat(b.top("output.weight"), x))
		c.Expand(b.g, g.logits)
		return
	}
	il := s
	if il == cfg.PLELayer {
		b.inPle = c.Input(c.New2D(ggml.F32, int64(cfg.PLEDim*cfg.PLEHeads), 1))
		res = b.ple(il, res)
	}
	if !cfg.Recurrent[il] {
		b.inPos = c.Input(c.New1D(ggml.I32, 4))
		if b.sparse {
			cp, P := int64(cfg.Compress), int64(b.kv/cfg.Compress)
			b.inPoolPos = c.Input(c.New1D(ggml.I32, 4*P))
			b.inPoolMask = c.Input(c.New2D(ggml.F16, P, 1))
			b.inPoolIdx = c.Input(c.New2D(ggml.I32, cp, P))
			b.inTail = c.Input(c.New2D(ggml.I32, cp-1, 1))
			b.inIW = c.Input(c.New2D(ggml.F32, int64(cfg.IdxHeads), 1))
		}
		b.inMask = c.Input(c.New2D(ggml.F16, int64(b.kv), 1))
		b.inIdx = c.Input(c.New1D(ggml.I64, 1))
	}
	cur, inj := b.hcMix(res, b.wt(il, "hc_attn_norm.weight"), b.wt(il, "hc_attn_down_inject.weight"), b.wt(il, "hc_attn_up.weight"), true)
	if cfg.Recurrent[il] {
		cur = b.linear(il, cur)
	} else {
		cur = b.attention(il, cur)
	}
	res = b.hcCombine(res, cur, inj)
	cur, inj = b.hcMix(res, b.wt(il, "hc_ffn_norm.weight"), b.wt(il, "hc_ffn_down_inject.weight"), b.wt(il, "hc_ffn_up.weight"), true)
	probs := c.SoftMax(c.MulMat(b.wt(il, "ffn_gate_inp.weight"), cur)) // [experts, 1]
	g.probs = c.Output(probs)
	g.sel = c.Output(c.ArgsortTopK(probs, cfg.ExpertsUsed))
	c.Expand(b.g, g.probs)
	c.Expand(b.g, g.sel)
	b.side(c.Cpy(res, sl.res))
	b.side(c.Cpy(cur, sl.cur))
	b.side(c.Cpy(inj, sl.inj))
}

// slotMoE is layer il's experts from its slots (ids, weights w [1, k, 1] set by the host) plus
// its shared expert, on the experts' input x [Hidden, 1].
func (b *q4builder) slotMoE(il int, x, ids, w ggml.Tensor) ggml.Tensor {
	c, cfg, bank := b.c, &b.m.Cfg, b.m.sl.banks[il]
	d, k := x.Ne[0], int64(cfg.ExpertsUsed)
	in := c.Reshape3D(x, d, 1, 1)
	up := c.MulMatID(bank[1], in, ids)
	gate := c.MulMatID(bank[0], in, ids)
	out := c.Mul(c.MulMatID(bank[2], c.SwiGLU(gate, up), ids), w) // [d, k, 1]
	sum := c.View2D(out, d, 1, out.Nb[2], 0)
	for i := int64(1); i < k; i++ {
		sum = c.Add(sum, c.View2D(out, d, 1, out.Nb[2], uintptr(i)*out.Nb[1]))
	}
	sh := c.MulMat(b.wt(il, "ffn_down_shexp.weight"),
		c.SwiGLU(c.MulMat(b.wt(il, "ffn_gate_shexp.weight"), x), c.MulMat(b.wt(il, "ffn_up_shexp.weight"), x)))
	sg := c.Sigmoid(c.MulMat(c.Reshape2D(b.wt(il, "ffn_gate_inp_shexp.weight"), d, 1), x))
	return c.Add(sum, c.Mul(sh, sg))
}

// slotsForward reads toks a token at a time and returns the logits after the last.
func (m *Qwen4) slotsForward(toks []int32, first bool) ([]float32, error) {
	var out []float32
	for i, t := range toks {
		lg, err := m.slotsStep(t, i == len(toks)-1, first)
		if err != nil {
			return nil, err
		}
		out = lg
	}
	return out, nil
}

// slotsStep runs one token through the segments; the logits when head.
func (m *Qwen4) slotsStep(tok int32, head, first bool) ([]float32, error) {
	sl, cfg, l := m.sl, &m.Cfg, m.l
	if m.pos+1 > m.ctx {
		return nil, fmt.Errorf("ggmldec: past the cache's %d positions", m.ctx)
	}
	emb, err := m.tok.get([]int32{tok})
	if err != nil {
		return nil, err
	}
	var ple []float32
	var prev []int32
	if cfg.PLELayer >= 0 {
		var rows []int32
		rows, prev = m.pleRows([]int32{tok})
		if ple, err = m.ple.get(rows); err != nil {
			return nil, err
		}
	}
	sl.tick++
	st := &sl.Stats
	st.Tokens++
	last := cfg.Layers
	if !head {
		last--
	}
	for s := 0; s <= last; s++ {
		th := time.Now()
		g, err := m.segment(s)
		if err != nil {
			return nil, err
		}
		b := g.b
		b.start = m.pos
		if s == 0 {
			ggml.Set(l, b.inEmb, emb)
		} else {
			ggml.Set(l, g.ids, sl.ids)
			ggml.Set(l, g.w, sl.w)
		}
		if b.inPle != nil {
			ggml.Set(l, b.inPle, ple)
		}
		if b.inPos != nil {
			ggml.Set(l, b.inPos, b.positions())
			ggml.Set(l, b.inMask, causalMask(1, b.kv, 0, b.start, 0, 0))
			ggml.Set(l, b.inIdx, b.indices())
			if b.sparse {
				b.setSparse()
			}
		}
		tc := time.Now()
		if err := g.sched.Compute(g.g); err != nil {
			return nil, fmt.Errorf("ggmldec: segment %d: %w", s, err)
		}
		td := time.Now()
		st.Compute += td.Sub(tc)
		g.Compute += td.Sub(tc)
		g.Splits = g.sched.Splits()
		st.Host += tc.Sub(th)
		if s == cfg.Layers {
			break
		}
		ggml.Get(l, g.sel, sl.sel)
		ggml.Get(l, g.probs, sl.prob)
		if err := m.slotsRoute(s, first); err != nil {
			return nil, err
		}
		st.Host += time.Since(td)
	}
	var out []float32
	if head {
		out = make([]float32, cfg.Vocab)
		ggml.Get(l, sl.segs[cfg.Layers].logits, out)
	}
	m.pos++
	if prev != nil {
		m.prev = prev
	}
	return out, nil
}

// slotsRoute maps layer il's chosen experts (sl.sel, sl.prob) to slots, writing the experts it
// lacks over the slots run longest ago (none the token chose), and sets the next segment's ids
// and weights. first: the slots' first token (their views not made yet): the misses go to slot 0
// of their own, a token that is forgotten.
func (m *Qwen4) slotsRoute(il int, first bool) error {
	sl := m.sl
	var sum float32
	for i, e := range sl.sel {
		sl.w[i] = sl.prob[e]
		sum += sl.w[i]
	}
	for i := range sl.w {
		sl.w[i] /= sum
	}
	at, holds, used := sl.at[il], sl.holds[il], sl.used[il]
	type miss struct{ i, e, s int }
	var misses []miss
	for i, e := range sl.sel {
		sl.Stats.Runs++
		if s := at[e]; s >= 0 {
			used[s] = sl.tick
			sl.ids[i] = int32(s)
			continue
		}
		if first {
			sl.ids[i] = 0
			continue
		}
		// the victim: the slot run longest ago, none of this token's (used[s] < tick)
		v := -1
		for s := range holds {
			if used[s] < sl.tick && (v < 0 || used[s] < used[v]) {
				v = s
			}
		}
		if v < 0 {
			return fmt.Errorf("ggmldec: no slot free in layer %d", il)
		}
		sl.assign(il, int(e), v)
		sl.ids[i] = int32(v)
		misses = append(misses, miss{i, int(e), v})
	}
	if len(misses) == 0 {
		return nil
	}
	sl.Stats.Misses += len(misses)
	t0 := time.Now()
	var wg sync.WaitGroup
	errs := make([]error, len(misses))
	for j, ms := range misses {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err := sl.file.ReadAt(sl.bufs[j], sl.hdr.offset(il, ms.e))
			if err != nil && err != io.EOF {
				errs[j] = err
			}
		}()
	}
	wg.Wait()
	t1 := time.Now()
	for j, ms := range misses {
		if errs[j] != nil {
			return errs[j]
		}
		o := 0
		for i, st := range sl.hdr.strides {
			ggml.Set(m.l, sl.views[il][ms.s][i], sl.bufs[j][o:o+st])
			o += st
		}
	}
	sl.Stats.Read += t1.Sub(t0)
	sl.Stats.Write += time.Since(t1)
	return nil
}

// SlotsForward reads toks after the cache's positions a token at a time and returns the logits
// after the last (a Qwen4 of OpenQwen4Slots).
func (m *Qwen4) SlotsForward(toks []int32) ([]float32, error) {
	if m.sl == nil {
		return nil, errors.New("ggmldec: not a Qwen4 of slots")
	}
	if m.sl.fused {
		var lg []float32
		for _, t := range toks {
			var err error
			if lg, err = m.Forward([]int32{t}, false); err != nil {
				return nil, err
			}
		}
		return lg, nil
	}
	return m.slotsForward(toks, false)
}

// fusedSlotMoE is layer il's experts from its slots in a graph of the whole call: the router's
// probabilities in the layer's order (perm: the slots' experts first), the experts not in a
// slot masked, the top k of the rest are slots; their weights normalized as moe's; plus the
// shared expert. The true top k is an output (slotsAfter brings in what it lacked).
func (b *q4builder) fusedSlotMoE(il int, x ggml.Tensor) ggml.Tensor {
	c, cfg, bank := b.c, &b.m.Cfg, b.m.sl.banks[il]
	n, d, k, E := x.Ne[1], x.Ne[0], int64(cfg.ExpertsUsed), int64(cfg.Experts)
	if b.slotPerm == nil {
		b.slotPerm, b.slotMask, b.slotTrue = make([]ggml.Tensor, cfg.Layers), make([]ggml.Tensor, cfg.Layers), make([]ggml.Tensor, cfg.Layers)
	}
	perm := c.Input(c.New1D(ggml.I32, E))
	mask := c.Input(c.New2D(ggml.F32, E, 1))
	b.slotPerm[il], b.slotMask[il] = perm, mask
	probs := c.SoftMax(c.MulMat(b.wt(il, "ffn_gate_inp.weight"), x)) // [E, n]
	b.slotTrue[il] = c.Output(c.ArgsortTopK(probs, cfg.ExpertsUsed))
	b.side(b.slotTrue[il])
	var pp ggml.Tensor // [E, n] in the layer's order
	if n == 1 {
		pp = c.Reshape2D(c.GetRows(c.Reshape2D(probs, 1, E), perm), E, 1)
	} else {
		pp = c.Cont(c.Transpose(c.GetRows(c.Cont(c.Transpose(probs)), perm)))
	}
	masked := c.Add(pp, mask)
	sel := c.ArgsortTopK(masked, cfg.ExpertsUsed) // [k, n]: slots
	w := c.Reshape2D(c.GetRows(c.Reshape3D(masked, 1, E, n), sel), k, n)
	w = c.Reshape3D(c.Div(w, c.SumRows(w)), 1, k, n)
	in := c.Reshape3D(x, d, 1, n)
	up := c.MulMatID(bank[1], in, sel)
	gate := c.MulMatID(bank[0], in, sel)
	out := c.Mul(c.MulMatID(bank[2], c.SwiGLU(gate, up), sel), w) // [d, k, n]
	sum := c.View2D(out, d, n, out.Nb[2], 0)
	for i := int64(1); i < k; i++ {
		sum = c.Add(sum, c.View2D(out, d, n, out.Nb[2], uintptr(i)*out.Nb[1]))
	}
	sh := c.MulMat(b.wt(il, "ffn_down_shexp.weight"),
		c.SwiGLU(c.MulMat(b.wt(il, "ffn_gate_shexp.weight"), x), c.MulMat(b.wt(il, "ffn_up_shexp.weight"), x)))
	sg := c.Sigmoid(c.MulMat(c.Reshape2D(b.wt(il, "ffn_gate_inp_shexp.weight"), d, 1), x))
	return c.Add(sum, c.Mul(sh, sg))
}

// setSlots sets each layer's order and mask (a call of the fused slots).
func (b *q4builder) setSlots() {
	sl := b.m.sl
	sl.tick++
	for il, t := range b.slotPerm {
		ggml.Set(b.m.l, t, sl.perm[il])
		ggml.Set(b.m.l, b.slotMask[il], sl.mask[il])
	}
}

// slotsAfter reads each layer's true top k of the call and writes the experts it lacked over the
// slots run longest ago (none this call ran), for the calls after: every layer's reads at once
// (slotReaders at a time). async: the reads and writes go on during the next call, their slots
// masked until they are written (the experts in them a call later).
func (m *Qwen4) slotsAfter(b *q4builder) error {
	sl, cfg := m.sl, &m.Cfg
	k := cfg.ExpertsUsed
	sel := make([]int32, k*b.n)
	st := &sl.Stats
	st.Tokens += b.n
	t0 := time.Now()
	if err := m.slotsFinish(); err != nil { // the last call's loads, before choosing again
		return err
	}
	var loads []slotLoad
	for il, t := range b.slotTrue {
		ggml.Get(m.l, t, sel)
		at, holds, used := sl.at[il], sl.holds[il], sl.used[il]
		var want []int
		seen := map[int32]bool{}
		for _, e := range sel {
			st.Runs++
			if s := at[e]; s >= 0 {
				used[s] = sl.tick
				continue
			}
			st.Misses++
			if !seen[e] {
				seen[e] = true
				want = append(want, int(e))
			}
		}
		if sl.views == nil {
			continue
		}
		for _, e := range want {
			v := -1
			for s := range holds {
				if used[s] < sl.tick && (v < 0 || used[s] < used[v]) {
					v = s
				}
			}
			if v < 0 {
				break // every slot ran this call
			}
			sl.assign(il, e, v)
			if sl.async {
				sl.mask[il][v] = float32(math.Inf(-1)) // until written
			}
			loads = append(loads, slotLoad{il, e, v})
		}
	}
	st.Loads += len(loads)
	if len(loads) > 0 {
		if sl.async {
			sl.pending = loads
			sl.done = make(chan error, 1)
			go func() { sl.done <- m.slotsRead(loads) }()
		} else {
			if err := m.slotsRead(loads); err != nil {
				return err
			}
			m.slotsWrite(loads)
		}
	}
	st.Host += time.Since(t0)
	return nil
}

// slotLoad is an expert to write into a slot.
type slotLoad struct{ il, e, s int }

// slotReaders are the reads of experts at once.
const slotReaders = 16

// slotsRead reads the experts of loads from the repacked file (slotReaders at a time) into
// sl.bufs. It may run beside a computation (async), slotsWrite not: ggml_backend_tensor_set
// beside a graph's computation on the HTP hung.
func (m *Qwen4) slotsRead(loads []slotLoad) error {
	sl := m.sl
	for len(sl.bufs) < len(loads) {
		sl.bufs = append(sl.bufs, make([]byte, sl.hdr.expertBytes()))
	}
	ta := time.Now()
	errs := make([]error, len(loads))
	next := make(chan int)
	var wg sync.WaitGroup
	for range min(slotReaders, len(loads)) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range next {
				if _, err := sl.file.ReadAt(sl.bufs[j], sl.hdr.offset(loads[j].il, loads[j].e)); err != nil && err != io.EOF {
					errs[j] = err
				}
			}
		}()
	}
	for j := range loads {
		next <- j
	}
	close(next)
	wg.Wait()
	sl.Stats.Read += time.Since(ta)
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}

// slotsWrite writes the experts slotsRead read into their slots.
func (m *Qwen4) slotsWrite(loads []slotLoad) {
	sl := m.sl
	tb := time.Now()
	for j, ld := range loads {
		o := 0
		for i, n := range sl.hdr.strides {
			ggml.Set(m.l, sl.views[ld.il][ld.s][i], sl.bufs[j][o:o+n])
			o += n
		}
	}
	sl.Stats.Write += time.Since(tb)
}

// slotsFinish waits for the last call's reads (async), writes them and unmasks their slots.
func (m *Qwen4) slotsFinish() error {
	sl := m.sl
	if sl.done == nil {
		return nil
	}
	t0 := time.Now()
	err := <-sl.done
	sl.Stats.Wait += time.Since(t0)
	sl.done = nil
	if err != nil {
		return err
	}
	m.slotsWrite(sl.pending)
	for _, ld := range sl.pending {
		if sl.holds[ld.il][ld.s] == ld.e {
			sl.mask[ld.il][ld.s] = 0
		}
	}
	sl.pending = nil
	return nil
}

// SlotStats are the slots' counts and times (OpenQwen4Slots); ResetSlotStats zeroes them.
func (m *Qwen4) SlotStats() SlotStats { return m.sl.Stats }
func (m *Qwen4) ResetSlotStats() {
	m.sl.Stats = SlotStats{}
	for _, g := range m.sl.segs {
		if g != nil {
			g.Compute = 0
		}
	}
}

// SlotSegments describes each segment: its layer's kind, its graph's splits and nodes, its
// computations' time a token since ResetSlotStats.
func (m *Qwen4) SlotSegments() []string {
	var out []string
	n := time.Duration(max(m.sl.Stats.Tokens, 1))
	for _, g := range m.sl.segs {
		if g == nil {
			continue
		}
		kind := "head"
		if g.s < m.Cfg.Layers {
			kind = "attention"
			if m.Cfg.Recurrent[g.s] {
				kind = "deltanet"
			}
		}
		out = append(out, fmt.Sprintf("%d %s: %d splits, %d nodes, %v", g.s, kind, g.Splits, m.l.Nodes(g.g), g.Compute/n))
	}
	return out
}

// assign puts expert e of layer il in slot v (its bytes written by the caller): the slots'
// records and the fused graphs' order (e to place v, the expert there before to e's place).
func (sl *q4slots) assign(il, e, v int) {
	at, holds := sl.at[il], sl.holds[il]
	old := holds[v]
	if old >= 0 {
		at[old] = -1
	}
	holds[v], at[e], sl.used[il][v] = e, v, sl.tick
	pe := sl.pos[il][e]
	sl.perm[il][v], sl.perm[il][pe] = int32(e), int32(old)
	sl.pos[il][e], sl.pos[il][old] = v, pe
	sl.mask[il][v] = 0
}
