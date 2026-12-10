package iron

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/shibukawa/bonsaiai"
	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec/overlay"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// flmState is Qwen4's decode steps on AMD FastFlowLM's overlay (internal/llm/flmdec) with the
// sequence's state the IRON model's own, where its prompt chunks read and write it: the n-gram
// rows from the model's tokens (fillContextRows' history), the n-gram block's convolution rows and
// each Gated DeltaNet layer's in their checkpoint slots (the ring's), each full attention layer's
// keys and values in its qsa store. A prompt and decode steps so take turns on one sequence with
// nothing copied between them.
type flmState struct {
	m   *Model
	fm  *flmdec.Model
	gdn map[int]*flmGDN
	ple *Checkpoint
	qsa map[int]*HostStep
	// a pass's arrays (kept between layers): a chain's passes run different layers' parts at the
	// same time, each with its own
	work  sync.Pool
	qsaMu sync.Mutex
	// a decode step's arrays of a Gated DeltaNet layer (Linear): the projection's row in bf16, in
	// the columns' order, the output in bf16 and in floats (the caller's until the next call)
	dec struct {
		y16, p, yb []byte
		o          []float32
	}
}

// flmWork is a pass's arrays of the state's parts: its Gated DeltaNet rows in the columns' order
// and z, the recurrence's arrays of a tile, the attention's.
type flmWork struct {
	gp, gz []byte
	gps    gdnPass
	qsa    qsaScratch
	attn   [6][]byte // the attention's rows in bf16: q, iq, k, v, ik, and its output
}

func (s *flmState) getWork() *flmWork {
	if w, ok := s.work.Get().(*flmWork); ok {
		return w
	}
	return &flmWork{}
}

// flmGDN is a Gated DeltaNet layer as GDN.runRow reads it: the shape, the projection's rows in
// iron_gdn's column order (from the release's: -1 a column's padding), the taps in that order.
type flmGDN struct {
	g     *GDN
	order []int32
	runs  []gdnRun // order as runs of values that follow each other in both rows
	taps  []float32
	ck    *Checkpoint
	// The overlay's steps read and write the state in the host's memory alone: the slot is made
	// visible to the device only before a call of the export's (toDevice), and read back from it
	// only after one. fresh is the slot whose host copy is current (-1: the device's is newer);
	// dirty the slots written and not yet flushed.
	fresh int
	dirty map[int]bool
}

// UseFLM makes the decode steps run on fm (FastFlowLM's overlay, its products from the same
// release), its host parts on this model's state; nil goes back to the export's decode version.
func (m *Model) UseFLM(fm *flmdec.Model) error {
	if fm == nil {
		err := m.flmToDevice()
		m.flm = nil
		return err
	}
	if m.ctxRows == nil {
		return errors.New("iron: FastFlowLM's decode reads the n-gram rows: none given (SetContextRows)")
	}
	s := &flmState{m: m, fm: fm, gdn: map[int]*flmGDN{}, qsa: map[int]*HostStep{}}
	for _, h := range m.qsaLayers() {
		s.qsa[h.Layer] = h
	}
	c := fm.C
	for i := range m.Manifest.Checkpoints {
		ck := &m.Manifest.Checkpoints[i]
		switch {
		case strings.Contains(ck.Buffer, ".ple.conv."):
			s.ple = ck
		case strings.HasSuffix(ck.Buffer, ".linear_attn.state.slots"):
			var layer int
			if _, err := fmt.Sscanf(ck.Buffer[strings.Index(ck.Buffer, "layers."):], "layers.%d.", &layer); err != nil {
				return fmt.Errorf("iron: the layer of %s: %w", ck.Buffer, err)
			}
			conv, A, dt, ok := fm.GDNWeights(layer)
			if !ok {
				return fmt.Errorf("iron: %s of no Gated DeltaNet layer of FastFlowLM's model", ck.Buffer)
			}
			p := m.decode.m.Buffers[ck.Buffer]
			g := &GDN{Heads: c.LinearValueHeads, KeyHeads: c.LinearKeyHeads, KeyDim: c.LinearKeyDim, ValueDim: c.LinearValueDim,
				Conv: c.ConvKernel, Eps: float32(c.NormEps), Gate: "sigmoid", DtBias: dt, A: A}
			// a slot is n (pair + the column's heads' blocks): n pair + H dv / 32 pairs in all
			slot := p.Bytes / ck.Slots / 4
			g.Columns = slot/g.pair() - g.Heads*g.ValueDim/(2*gdnSlice)
			if g.Columns <= 0 || g.Columns*g.run() != slot {
				return fmt.Errorf("iron: %s's slot of %d floats is no Gated DeltaNet state", ck.Buffer, slot)
			}
			if err := g.check(); err != nil {
				return fmt.Errorf("iron: layer %d: %w", layer, err)
			}
			s.gdn[layer] = newFLMGDN(g, conv, ck)
		}
	}
	if s.ple == nil || len(s.gdn) == 0 || len(s.qsa) == 0 {
		return fmt.Errorf("iron: the export's states (n-gram block %v, %d Gated DeltaNet layers, %d attention layers) are not Qwen4's",
			s.ple != nil, len(s.gdn), len(s.qsa))
	}
	fm.SetState(s)
	m.flm = s
	return nil
}

// gdnRun is n values of the columns' row from dst, the projection's row's from src (below 0:
// padding, zeros).
type gdnRun struct{ dst, src, n int32 }

func newFLMGDN(g *GDN, conv []float32, ck *Checkpoint) *flmGDN {
	n, seg, K := g.Columns, g.seg(), g.Conv
	KH, H, dk, dv := g.KeyHeads, g.Heads, g.KeyDim, g.ValueDim
	nqkv := 2*KH*dk + H*dv
	// the release's [q, k, v | z | a | b] (flmdec's row) at each of iron_gdn.gdn_layout's rows
	order := make([]int32, 0, n*seg)
	kh, vh := KH/n, H/n
	for c := 0; c < n; c++ {
		for k := c * kh; k < (c+1)*kh; k++ {
			for i := 0; i < dk; i++ {
				order = append(order, int32(k*dk+i))
			}
		}
		for k := c * kh; k < (c+1)*kh; k++ {
			for i := 0; i < dk; i++ {
				order = append(order, int32(KH*dk+k*dk+i))
			}
		}
		for h := c * vh; h < (c+1)*vh; h++ {
			for i := 0; i < dv; i++ {
				order = append(order, int32(2*KH*dk+h*dv+i))
			}
		}
		for h := c * vh; h < (c+1)*vh; h++ {
			order = append(order, int32(nqkv+H*dv+h), int32(nqkv+H*dv+H+h))
		}
		for len(order) < (c+1)*seg {
			order = append(order, -1)
		}
	}
	// the taps, K rows of the n seg channels: q, k, v's from the checkpoint's (channels, K); a and
	// b go through as they are (the last tap 1)
	taps := make([]float32, K*n*seg)
	for ch, src := range order {
		switch {
		case src < 0:
		case int(src) < nqkv:
			for k := 0; k < K; k++ {
				taps[k*n*seg+ch] = conv[int(src)*K+k]
			}
		default:
			taps[(K-1)*n*seg+ch] = 1
		}
	}
	var runs []gdnRun
	for r, src := range order {
		if k := len(runs) - 1; k >= 0 && (src < 0 && runs[k].src < 0 || src >= 0 && runs[k].src >= 0 && runs[k].src+runs[k].n == src) {
			runs[k].n++
			continue
		}
		runs = append(runs, gdnRun{int32(r), src, 1})
	}
	return &flmGDN{g: g, order: order, runs: runs, taps: taps, ck: ck, fresh: -1, dirty: map[int]bool{}}
}

// slot is a checkpoint's slot s: its bytes (the host's copy, synced from the device first when
// read) and its buffer's offset.
func (s *flmState) slot(ck *Checkpoint, slot int, read bool) ([]byte, int, error) {
	m := s.m
	p, ok := m.decode.m.Buffers[ck.Buffer]
	if !ok {
		return nil, 0, fmt.Errorf("iron: no buffer %s of a recurrent state", ck.Buffer)
	}
	size := p.Bytes / ck.Slots
	off := p.Offset + slot*size
	buf := m.buffer(m.decode, p.Argument)
	if read {
		if err := buf.SyncFromDevice(off, size); err != nil {
			return nil, 0, err
		}
	}
	return buf.Bytes()[off : off+size], off, nil
}

func (s *flmState) sync(ck *Checkpoint, off, n int) error {
	p := s.m.decode.m.Buffers[ck.Buffer]
	return s.m.buffer(s.m.decode, p.Argument).SyncToDevice(off, n)
}

func (s *flmState) NGram(dst []float32, token int32, pos int) error {
	m := s.m
	t := m.ctxRows
	if pos > m.known && m.History != nil {
		if h := m.History(); len(h) >= pos {
			copy(m.history[:pos], h[:pos])
			m.known = pos
		}
	}
	if pos > m.known {
		return fmt.Errorf("iron: the tokens before position %d are not known (History), which its n-gram rows read", pos)
	}
	if pos >= len(m.history) {
		return fmt.Errorf("iron: position %d past the context of %d", pos, len(m.history))
	}
	m.history[pos] = token
	m.known = pos + 1
	row := t.rows.Row(dst[:0], m.history[max(0, pos+1-contextBack):pos+1])
	if len(row) != len(dst) {
		return fmt.Errorf("iron: an n-gram row of %d values, not %d", len(row), len(dst))
	}
	return nil
}

func (s *flmState) PLEWindow(row []float32, pos int) ([]float32, error) {
	ck := s.ple
	rs, ws := stateSlot(*ck, pos), stateSlot(*ck, pos+1)
	in, _, err := s.slot(ck, rs, true)
	if err != nil {
		return nil, err
	}
	ND := len(row)
	if len(in)%(2*ND) != 0 {
		return nil, fmt.Errorf("iron: %s's slot of %d bytes is not rows of %d", ck.Buffer, len(in), ND)
	}
	T := len(in)/(2*ND) + 1
	win := make([]float32, T*ND)
	vecops.BF16ToF32(win[:(T-1)*ND], in)
	copy(win[(T-1)*ND:], row)
	out, off, err := s.slot(ck, ws, false)
	if err != nil {
		return nil, err
	}
	flmdec.PackBF16(u16view(out, (T-1)*ND), win[ND:]) // the rows ending with this one
	return win, s.sync(ck, off, len(out))
}

func (s *flmState) Linear(i int, y []float32, pos int) ([]float32, error) {
	l, ok := s.gdn[i]
	if !ok {
		return nil, fmt.Errorf("iron: layer %d is no Gated DeltaNet layer of the export", i)
	}
	g := l.g
	H, dv := g.Heads, g.ValueDim
	nqkv := 2*g.KeyHeads*g.KeyDim + H*dv
	// the row in bf16 once (the device's values: exact), then in the columns' order by runs; the
	// arrays are the step's, kept
	d := &s.dec
	yb16 := s.bytes(&d.y16, 2*len(y))
	y16 := u16view(yb16, len(y))
	flmdec.PackBF16(y16, y)
	p := s.bytes(&d.p, 2*len(l.order))
	pt := u16view(p, len(l.order))
	for _, r := range l.runs {
		if r.src >= 0 {
			copy(pt[r.dst:r.dst+r.n], y16[r.src:])
		} else {
			clear(pt[r.dst : r.dst+r.n])
		}
	}
	z := yb16[2*nqkv : 2*(nqkv+H*dv)]
	rs, ws := stateSlot(*l.ck, pos), stateSlot(*l.ck, pos+1)
	in, _, err := s.slot(l.ck, rs, l.fresh != rs && !l.dirty[rs])
	if err != nil {
		return nil, err
	}
	out, _, err := s.slot(l.ck, ws, false)
	if err != nil {
		return nil, err
	}
	f := func(b []byte) []float32 { return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4) }
	yb := s.bytes(&d.yb, 2*H*dv)
	g.runRow(&gdnCall{p: p, z: z, taps: l.taps, in: f(in), out: f(out), y: yb})
	l.fresh, l.dirty[ws] = ws, true
	if len(d.o) != H*dv {
		d.o = make([]float32, H*dv)
	}
	vecops.BF16ToF32(d.o, yb)
	return d.o, nil
}

func (s *flmState) Attend(i int, q, k, v, iq, ik []float32, pos int) ([]float32, error) {
	h, ok := s.qsa[i]
	if !ok {
		return nil, fmt.Errorf("iron: layer %d is no attention layer of the export", i)
	}
	q8 := func(x []float32) []byte {
		b := make([]byte, 2*len(x))
		flmdec.PackBF16(u16view(b, len(x)), x)
		return b
	}
	qs := h.QSA
	o := make([]byte, 2*qs.Heads*qs.HeadDim)
	m := s.m
	st := m.qsaLayer(i, qs)
	c := &qsaCall{start: pos, n: 1, q: q8(q), iq: q8(iq), k: q8(k), v: q8(v), ik: q8(ik), o: o, scratch: &m.qsaScratch}
	if err := qs.run(st, c); err != nil {
		return nil, fmt.Errorf("iron: attention of layer %d: %w", i, err)
	}
	out := make([]float32, qs.Heads*qs.HeadDim)
	vecops.BF16ToF32(out, o)
	return out, nil
}

// Reset: a new sequence starts at position 0, whose slot 0 the checkpoints never write and whose
// stores the qsa steps begin again.
func (s *flmState) Reset() {}

// flmStep is Step on FastFlowLM's overlay.
func (m *Model) flmStep(ctx context.Context, token int32, position int) ([]float32, error) {
	lg, err := m.flm.fm.StepAt(ctx, token, position)
	if err != nil {
		return nil, err
	}
	m.ringWrote(position)
	return lg, nil
}

// OpenFLM makes the decode steps run on FastFlowLM's overlay (flmdec, its xclbin the one
// overlay.Qwen4Decode holds) when the export holds the overlay's files (flmdec.ExportDir: its
// dense images and host tensors, WriteExport); the experts are the export's own tables (their
// format q4kf, the overlay's units). false: the export holds none.
func (m *Model) OpenFLM(ctx context.Context) (bool, error) {
	dir := filepath.Join(m.dir, flmdec.ExportDir)
	if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil || devenv.IsOff("iron.flm") {
		return false, nil // none, or BONSAIAI_DEV=iron.flm=0: the export's decode version
	}
	if err := flmdec.CheckExport(dir); err != nil {
		return false, err
	}
	cfg, err := flmdec.ReadConfig(dir)
	if err != nil {
		return false, err
	}
	if ok, err := flmdec.TakesExport(m.dir, cfg.NumExperts); err != nil || !ok {
		return false, fmt.Errorf("iron: %s holds FastFlowLM's files, but its experts' tables are not in the overlay's units (%v)", m.dir, err)
	}
	kr, err := m.dev.Kernel()
	if err != nil {
		return false, err
	}
	prog, err := kr.Load(ctx, bonsaiai.ProgramSource{Xclbin: overlay.Qwen4Decode})
	if err != nil {
		return false, fmt.Errorf("iron: FastFlowLM's overlay: %w", err)
	}
	names := prog.Kernels()
	if len(names) != 1 {
		prog.Close()
		return false, fmt.Errorf("iron: FastFlowLM's overlay has kernels %v", names)
	}
	k, err := prog.Kernel(names[0])
	if err != nil {
		prog.Close()
		return false, err
	}
	// the prompt's passes on the prefill overlay (BONSAIAI_DEV=iron.flm.prompt=0: the export's
	// prompt version)
	var pk *bonsaiai.Kernel
	if !devenv.IsOff("iron.flm.prompt") {
		pp, err := kr.Load(ctx, bonsaiai.ProgramSource{Xclbin: overlay.Qwen4Prefill})
		if err != nil {
			prog.Close()
			return false, fmt.Errorf("iron: FastFlowLM's prefill overlay: %w", err)
		}
		m.flmPre = pp
		if pk, err = pp.Kernel(pp.Kernels()[0]); err != nil {
			prog.Close()
			return false, err
		}
	}
	// a pass of up to 4 chunks: a pass streams each expert's weights once whatever its rows (31 us
	// an expert), which a longer pass shares among more of them; BONSAIAI_DEV=iron.flm.rows=N
	rows := 4 * m.Manifest.Config.PrefillChunk
	if n, err := strconv.Atoi(devenv.Value("iron.flm.rows")); err == nil && n > 0 {
		rows = n
	}
	// two passes at once (BONSAIAI_DEV=iron.flm.passes=1: one): each fills the other's waits for
	// the NPU and for the host
	passes := 2
	if n, err := strconv.Atoi(devenv.Value("iron.flm.passes")); err == nil && n > 0 {
		passes = n
	}
	fm, err := flmdec.LoadWith(ctx, m.dev, k, dir, flmdec.Options{Cache: dir, Experts: m.expertTables, Prefill: pk, PrefillRows: rows, PrefillPasses: passes})
	if err != nil {
		prog.Close()
		return false, err
	}
	if err := m.UseFLM(fm); err != nil {
		prog.Close()
		return false, err
	}
	m.flmProg = prog
	return true, nil
}

// expertTables is layer i's experts' tables (iron_qwen35's model.layers.N.mlp.gu and .down):
// their buffers and offsets.
func (m *Model) expertTables(i int) (gu, dn *bonsaiai.Buffer, guOff, dnOff int, err error) {
	g, ok1 := m.decode.m.Buffers[fmt.Sprintf("model.layers.%d.mlp.gu", i)]
	d, ok2 := m.decode.m.Buffers[fmt.Sprintf("model.layers.%d.mlp.down", i)]
	if !ok1 || !ok2 {
		return nil, nil, 0, 0, fmt.Errorf("iron: the export has no experts' tables of layer %d", i)
	}
	return m.buffer(m.decode, g.Argument), m.buffer(m.decode, d.Argument), g.Offset, d.Offset, nil
}

// closeFLM closes the overlay's model and program (OpenFLM's) and goes back to the export's
// decode version.
func (m *Model) closeFLM() error {
	var errs []error
	if m.flm != nil {
		if m.banks != nil { // not released: the states the overlay wrote, for the export's versions
			errs = append(errs, m.flmToDevice())
		}
		errs = append(errs, m.flm.fm.Close())
		m.flm = nil
	}
	for _, p := range []**bonsaiai.Program{&m.flmProg, &m.flmPre} {
		if *p != nil {
			errs = append(errs, (*p).Close())
			*p = nil
		}
	}
	return errors.Join(errs...)
}

// FLMProf is where the overlay's decode steps' time went so far (flmdec.Prof), zero without it.
func (m *Model) FLMProf() flmdec.Prof {
	if m.flm == nil {
		return flmdec.Prof{}
	}
	return m.flm.fm.Prof
}

// toDevice makes the Gated DeltaNet states the overlay's steps wrote visible to the device, before
// a call of the export's own versions (a prompt chunk, a decode step), which reads them and writes
// its own: the host's copies are stale after it.
func (s *flmState) toDevice() error {
	for _, l := range s.gdn {
		p := s.m.decode.m.Buffers[l.ck.Buffer]
		size := p.Bytes / l.ck.Slots
		for slot := range l.dirty {
			if err := s.sync(l.ck, p.Offset+slot*size, size); err != nil {
				return err
			}
			delete(l.dirty, slot)
		}
		l.fresh = -1
	}
	return nil
}

// flmToDevice is toDevice where the overlay runs the decode steps.
func (m *Model) flmToDevice() error {
	if m.flm == nil {
		return nil
	}
	return m.flm.toDevice()
}

// The prompt's passes on FastFlowLM's prefill overlay (flmdec.Model.PromptAt): the state's parts of
// a pass of T tokens, a call's rows as a prompt chunk's (the slots a chunk reads and writes, the
// qsa stores' rows of a call).

func (s *flmState) NGramRows(dst []float32, tokens []int32, pos int) error {
	m := s.m
	t := m.ctxRows
	if pos > m.known && m.History != nil {
		if h := m.History(); len(h) >= pos {
			copy(m.history[:pos], h[:pos])
			m.known = pos
		}
	}
	if pos > m.known {
		return fmt.Errorf("iron: the tokens before position %d are not known (History), which its n-gram rows read", pos)
	}
	if pos+len(tokens) > len(m.history) {
		return fmt.Errorf("iron: position %d past the context of %d", pos+len(tokens), len(m.history))
	}
	copy(m.history[pos:], tokens)
	m.known = pos + len(tokens)
	P := len(dst) / len(tokens)
	var bad atomic.Bool
	var wg sync.WaitGroup
	for i := range tokens {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			p := pos + i
			if row := t.rows.Row(dst[i*P:i*P], m.history[max(0, p+1-contextBack):p+1]); len(row) != P {
				bad.Store(true)
			}
		}(i)
	}
	wg.Wait()
	if bad.Load() {
		return fmt.Errorf("iron: an n-gram row not of %d values", P)
	}
	return nil
}

func (s *flmState) PLEPrev(rows []float32, T, pos int) ([]float32, error) {
	ck := s.ple
	in, _, err := s.slot(ck, stateSlot(*ck, pos), true)
	if err != nil {
		return nil, err
	}
	ND := len(rows) / T
	if len(in)%(2*ND) != 0 {
		return nil, fmt.Errorf("iron: %s's slot of %d bytes is not rows of %d", ck.Buffer, len(in), ND)
	}
	T0 := len(in) / (2 * ND)
	prev := make([]float32, T0*ND)
	vecops.BF16ToF32(prev, in)
	// at each chunk's end within the pass, the slot of the T0 rows ending there
	for _, end := range s.bounds(pos, T) {
		out, off, err := s.slot(ck, stateSlot(*ck, pos+end), false)
		if err != nil {
			return nil, err
		}
		for r := 0; r < T0; r++ {
			t := end - T0 + r
			src := rows
			if t < 0 {
				src, t = prev, T0+t
			}
			flmdec.PackBF16(u16view(out[2*r*ND:], ND), src[t*ND:(t+1)*ND])
		}
		if err := s.sync(ck, off, len(out)); err != nil {
			return nil, err
		}
	}
	return prev, nil
}

func (s *flmState) LinearChunk(i int, y []float32, T, pos int) ([]float32, error) {
	l, ok := s.gdn[i]
	if !ok {
		return nil, fmt.Errorf("iron: layer %d is no Gated DeltaNet layer of the export", i)
	}
	g := l.g
	H, dv := g.Heads, g.ValueDim
	nqkv := 2*g.KeyHeads*g.KeyDim + H*dv
	n := len(y) / T
	np := len(l.order)
	w := s.getWork()
	defer s.work.Put(w)
	p, z := s.bytes(&w.gp, 2*T*np), s.bytes(&w.gz, 2*T*H*dv)
	s.rows(T, func(t0, t1 int) {
		row := make([]float32, np) // the projection's row in the columns' order (the padding 0)
		for t := t0; t < t1; t++ {
			yt := y[t*n : (t+1)*n]
			for r, src := range l.order {
				if src >= 0 {
					row[r] = yt[src]
				}
			}
			flmdec.PackBF16(u16view(p[2*t*np:], np), row)
			flmdec.PackBF16(u16view(z[2*t*H*dv:], H*dv), yt[nqkv:nqkv+H*dv])
		}
	})
	yb := make([]byte, 2*T*H*dv)
	if err := s.linear(l, &w.gps, p, z, H*dv, T, pos, yb); err != nil {
		return nil, err
	}
	o := make([]float32, T*H*dv)
	vecops.BF16ToF32(o, yb)
	return o, nil
}

// LinearRows is LinearChunk on the prefill overlay's rows as they are (flmdec's linearRows): y T
// rows of pitch bf16, the output's T rows (heads dv bf16 each) into out. No value goes through
// float32 on the way in or out.
func (s *flmState) LinearRows(i int, y []byte, pitch, T, pos int, out []byte) error {
	l, ok := s.gdn[i]
	if !ok {
		return fmt.Errorf("iron: layer %d is no Gated DeltaNet layer of the export", i)
	}
	g := l.g
	H, dv := g.Heads, g.ValueDim
	nqkv := 2*g.KeyHeads*g.KeyDim + H*dv
	np := len(l.order)
	w := s.getWork()
	defer s.work.Put(w)
	p := s.bytes(&w.gp, 2*T*np)
	s.rows(T, func(t0, t1 int) {
		for t := t0; t < t1; t++ {
			yt, pt := u16view(y[2*t*pitch:], pitch), u16view(p[2*t*np:], np)
			for _, r := range l.runs {
				if r.src >= 0 {
					copy(pt[r.dst:r.dst+r.n], yt[r.src:])
				} else {
					clear(pt[r.dst : r.dst+r.n])
				}
			}
		}
	})
	// z where the device wrote it: after q, k and v in each row
	return s.linear(l, &w.gps, p, y[2*nqkv:], pitch, T, pos, out[:2*T*H*dv])
}

// bytes is *b with n bytes (kept between calls, not zeroed).
func (s *flmState) bytes(b *[]byte, n int) []byte {
	if cap(*b) < n {
		*b = make([]byte, n)
	}
	return (*b)[:n]
}

// rows runs f on the T rows in parts over the CPUs.
func (s *flmState) rows(T int, f func(t0, t1 int)) {
	var wg sync.WaitGroup
	per := (T + 15) / 16
	for t0 := 0; t0 < T; t0 += per {
		wg.Add(1)
		go func(t0, t1 int) {
			defer wg.Done()
			f(t0, t1)
		}(t0, min(T, t0+per))
	}
	wg.Wait()
}

// linear runs layer l on T rows from pos: p the projection's rows in the columns' order (bf16), z's
// row t at t zPitch values of z, the output's rows into yb (bf16).
func (s *flmState) linear(l *flmGDN, ps *gdnPass, p, z []byte, zPitch, T, pos int, yb []byte) error {
	g := l.g
	H, dv := g.Heads, g.ValueDim
	np := len(l.order)
	f := func(b []byte) []float32 { return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4) }
	// the pass's parts by chunk in turn, each from the slot it reads into the one its chunk writes
	t0 := 0
	for _, t1 := range s.bounds(pos, T) {
		rs, ws := stateSlot(*l.ck, pos+t0), stateSlot(*l.ck, pos+t1)
		in, _, err := s.slot(l.ck, rs, l.fresh != rs && !l.dirty[rs])
		if err != nil {
			return err
		}
		out, _, err := s.slot(l.ck, ws, false)
		if err != nil {
			return err
		}
		g.rowsRun(ps, t1-t0, p[2*t0*np:], z[2*t0*zPitch:], zPitch, l.taps, f(in), f(out), yb[2*t0*H*dv:])
		l.fresh, l.dirty[ws] = ws, true
		t0 = t1
	}
	return nil
}

func (s *flmState) AttendChunk(i int, q, k, v, iq, ik []float32, T, pos int) ([]float32, error) {
	h, ok := s.qsa[i]
	if !ok {
		return nil, fmt.Errorf("iron: layer %d is no attention layer of the export", i)
	}
	out := make([]float32, T*h.QSA.Heads*h.QSA.HeadDim)
	return out, s.AttendInto(i, q, k, v, iq, ik, T, pos, out)
}

// AttendInto is AttendChunk into out (flmdec's attendInto). The rows go to the qsa's call in bf16
// and its output comes back from it, by rows over the CPUs in arrays kept between calls (a layer's
// are 30 MB: packed on one core and made each call they were a third of its attention's time).
func (s *flmState) AttendInto(i int, q, k, v, iq, ik []float32, T, pos int, out []float32) error {
	h, ok := s.qsa[i]
	if !ok {
		return fmt.Errorf("iron: layer %d is no attention layer of the export", i)
	}
	qs := h.QSA
	m := s.m
	w := s.getWork()
	defer s.work.Put(w)
	b16 := func(slot int, x []float32) []byte {
		b := s.bytes(&w.attn[slot], 2*len(x))
		n := len(x) / T
		s.rows(T, func(t0, t1 int) { flmdec.PackBF16(u16view(b[2*t0*n:], (t1-t0)*n), x[t0*n:t1*n]) })
		return b
	}
	n := qs.Heads * qs.HeadDim
	o := s.bytes(&w.attn[5], 2*T*n)
	s.qsaMu.Lock() // a layer's state is made on its first call
	st := m.qsaLayer(i, qs)
	s.qsaMu.Unlock()
	c := &qsaCall{start: pos, n: T, q: b16(0, q), iq: b16(1, iq), k: b16(2, k), v: b16(3, v), ik: b16(4, ik), o: o, scratch: &w.qsa}
	if err := qs.run(st, c); err != nil {
		return fmt.Errorf("iron: attention of layer %d: %w", i, err)
	}
	s.rows(T, func(t0, t1 int) { vecops.BF16ToF32(out[t0*n:t1*n], o[2*t0*n:2*t1*n]) })
	return nil
}

// flmSplitRows is the tokens from which a prompt's part goes as two passes at once
// (flmdec.Model.PromptChain) and not one: below it the two passes' experts' runs (each expert's
// weights are streamed once a pass, whatever its rows) cost more than the waits they fill.
// BONSAIAI_DEV=iron.flm.split=N.
const flmSplitRows = 640

// flmStepRows is the tokens up to which a prompt's part goes as decode steps on the decode overlay
// and not as a pass: a pass streams every dense weight of a layer once whatever its rows (240 ms
// for one token, 270 for two), a step takes 85 ms.
const flmStepRows = 2

// flmSizes is the passes of the next part of a prompt of rest tokens on the prefill overlay.
func (m *Model) flmSizes(rest int) []int {
	fm := m.flm.fm
	R, split := fm.PromptRows(), flmSplitRows
	if n, err := strconv.Atoi(devenv.Value("iron.flm.split")); err == nil && n > 0 {
		split = n
	}
	if fm.PromptPasses() < 2 || rest < split {
		return []int{min(rest, R)}
	}
	// two passes, or as many full ones as run at once, the tokens shared evenly
	k := min(fm.PromptPasses(), max(2, (rest+R-1)/R))
	n := min(rest, k*R)
	sizes := make([]int, k)
	for i := range sizes {
		sizes[i] = n / k
		if i < n%k {
			sizes[i]++
		}
	}
	return sizes
}

// flmPrompt is a part of a prompt on the prefill overlay: ids from start in passes of sizes
// tokens at once, over the chunks' boundaries (the states' slots at them written within a pass:
// bounds).
func (m *Model) flmPrompt(ctx context.Context, ids []int32, start int, sizes []int) ([]float32, error) {
	if m.released {
		return nil, errReleased
	}
	if err := m.flushVerify(); err != nil {
		return nil, err
	}
	if err := m.ringCheck(start); err != nil {
		return nil, err
	}
	bounds := m.flm.bounds(start, len(ids))
	if m.ChunkStart != nil {
		for i, b := range bounds {
			from := start
			if i > 0 {
				from = start + bounds[i-1]
			}
			if err := m.ChunkStart(from, start+b-from); err != nil {
				return nil, err
			}
		}
	}
	lg, err := m.flm.fm.PromptChain(ctx, ids, start, sizes)
	if err != nil {
		return nil, err
	}
	from := start
	for _, b := range bounds {
		if m.ChunkDone != nil {
			if err := m.ChunkDone(from, start+b-from); err != nil {
				return nil, err
			}
		}
		m.ringWrote(start + b - 1)
		from = start + b
	}
	return lg, nil
}

// bounds is the ends (rows of the pass, ascending, the last T) of the parts of a pass of T rows
// from pos that each lie in one chunk: a state's slot is written at each.
func (s *flmState) bounds(pos, T int) []int {
	C := s.ple.Chunk
	var out []int
	for t := 0; t < T; {
		t = min(T, t+C-(pos+t)%C)
		out = append(out, t)
	}
	return out
}

// u16view is b's first n bf16 values in place (b a byte slice of a Go allocation or a device
// buffer: aligned for them).
func u16view(b []byte, n int) []uint16 { return unsafe.Slice((*uint16)(unsafe.Pointer(&b[0])), n) }
