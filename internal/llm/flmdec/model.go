package flmdec

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/f32"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen4"
	"github.com/shibukawa/bonsaiai/internal/xdna"
)

// Model is Qwen4-35B-A3B's decode step on the overlay: the products on the NPU (each layer's two
// gated-residual mixers, the token mixer's projections, the MoE; the final mixer and the LM head),
// the rest on the host in float32 (the norms, the mixes and injections, the n-gram embedding, the
// Gated DeltaNet's recurrence, the attention, the shared expert's gate), as AMD FastFlowLM's
// qwen4_moe engine splits them. One sequence; attention dense (up to the indexer's budget).
type Model struct {
	C      *qwen4.Config
	L      *Layout
	E      *Engine
	ck     *Checkpoint
	ngram  *qwen4.NGramTable
	layers []*layer
	head   struct {
		norm []float32 // 1 + w
		buf  *bonsaiai.Buffer
		addr uint64
	}
	lm     *bonsaiai.Buffer
	lmAddr uint64
	embed  []byte // bf16 rows, mapped

	ngCtx  qwen4.NGramContext
	ngRows []int64
	ple    *pleHost
	pos    int
	res    []float32 // the streams, N D
	Prof   Prof
	// State is the sequence's state the host parts read and write: the model's own (on the host)
	// unless the caller puts another (SetState)
	State State
	// ownExperts: the experts' tables are the model's own buffers (not Options.Experts')
	ownExperts bool
	xn, gate   []float32 // mix's streams normed and their gates, kept between calls
	// passes run a prompt's passes on the prefill overlay (Options.Prefill; PromptAt, PromptChain),
	// each of at most preRows tokens, their rows' places in a runner's buffers lay
	passes  []*pass
	preRows int
	lay     preLay
	profMu  sync.Mutex // Prof.Parts: a chain's passes add to it together
}

type layer struct {
	linear            bool
	buf, gu, dn       *bonsaiai.Buffer
	guOff, dnOff      int       // the tables' offsets in gu and dn (Options.Experts)
	router            []float32 // hidden rows of experts values (routerOf): a prompt's pass routes on the host
	addr, guA, dnA    uint64
	attnNorm, mlpNorm []float32   // 1 + w, N D
	attnInj, mlpInj   [][]float32 // N rows of N D, over N
	shGate            []float32
	moe               *MoE
	gdn               *gdnHost
	attn              *attnHost
}

func cachePath(dir, name string) string { return filepath.Join(dir, name) }

// image fills buf from the cache file, or makes it with mk and writes the file.
func image(buf *bonsaiai.Buffer, path string, mk func(b []byte) error) error {
	b := buf.Bytes()
	if f, err := os.Open(path); err == nil {
		defer f.Close()
		if st, _ := f.Stat(); st != nil && st.Size() == int64(len(b)) {
			if _, err := f.ReadAt(b, 0); err == nil {
				return buf.SyncToDevice(0, len(b))
			}
		}
	}
	clear(b)
	if err := mk(b); err != nil {
		return err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		return err
	}
	return buf.SyncToDevice(0, len(b))
}

// Load makes the model from a checkpoint (dir), its n-gram table and the overlay's kernel; the
// device images are cached in cache (made once, a few minutes, about 21 GB).
func Load(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, dir, ngramPath, cache string, log func(string, ...any)) (*Model, error) {
	return LoadWith(ctx, dev, k, dir, Options{NGram: ngramPath, Cache: cache, Log: log})
}

// Options are LoadWith's.
type Options struct {
	// NGram is the n-gram table's path; "": the caller puts the State (SetState)
	NGram string
	// Cache is where the device images are read, or made from the checkpoint and written: an
	// IRON export's ExportDir holds them (WriteExport)
	Cache string
	// Experts, where not nil, gives layer i's experts' tables in place of the model's own: the
	// buffers holding the gate | up's and the down's (GUUnit's and the down's units, every
	// expert's), and their offsets there (an IRON export's q4kf tables)
	Experts func(i int) (gu, dn *bonsaiai.Buffer, guOff, dnOff int, err error)
	// Prefill, where not nil, is the prefill overlay's kernel (overlay.Qwen4Prefill): prompts run
	// in passes of up to PrefillRows tokens on it (PromptAt; 0: promptRows)
	Prefill     *bonsaiai.Kernel
	PrefillRows int
	// PrefillPasses is the passes a prompt runs at once (PromptChain; 0: 1), each with buffers of
	// its own
	PrefillPasses int
	Log           func(string, ...any)
}

// LoadWith is Load with the Options.
func LoadWith(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, dir string, o Options) (*Model, error) {
	ngramPath, cache, log := o.NGram, o.Cache, o.Log
	ck, err := OpenCheckpoint(dir)
	if err != nil {
		return nil, err
	}
	c := ck.Config
	l, err := NewLayout(c)
	if err != nil {
		return nil, err
	}
	m := &Model{C: c, L: l, ck: ck, ownExperts: o.Experts == nil}
	own := &ownState{m: m, gdn: map[int]*gdnHost{}, attn: map[int]*attnKV{}}
	if ngramPath != "" { // none: the caller's State gives the n-gram rows
		if m.ngram, err = qwen4.OpenNGramTable(ngramPath, c); err != nil {
			return nil, err
		}
		m.ngCtx = m.ngram.NGram.NewContext()
		m.ngRows = make([]int64, m.ngram.NGram.Heads())
		m.State = own
	}
	if m.embed, err = ck.Bytes("embed_tokens.weight"); err != nil {
		return nil, err
	}
	if m.E, err = NewEngine(dev, k, 60000); err != nil {
		return nil, err
	}
	if err := os.MkdirAll(cache, 0o755); err != nil {
		return nil, err
	}
	D, N := c.HiddenSize, c.HCCount
	for i := 0; i < c.NumLayers; i++ {
		ly := &layer{linear: c.IsLinear(i)}
		size := l.AttnBytes
		if ly.linear {
			size = l.GDNBytes
		}
		if ly.buf, err = dev.AllocBuffer(size); err != nil {
			return nil, err
		}
		if err := image(ly.buf, cachePath(cache, fmt.Sprintf("layer%02d.bin", i)), func(b []byte) error { return l.LayerImage(ck, i, b) }); err != nil {
			return nil, err
		}
		if o.Experts != nil {
			gu, dn, gOff, dOff, err := o.Experts(i)
			if err != nil {
				return nil, err
			}
			if gOff+c.NumExperts*2*GUHalf > gu.Size() || dOff+c.NumExperts*2*DNHalf > dn.Size() {
				return nil, fmt.Errorf("flmdec: layer %d's experts' tables past their buffers", i)
			}
			a, err := m.E.Capture(ctx, ly.buf, gu, dn)
			if err != nil {
				return nil, err
			}
			ly.addr, ly.guA, ly.dnA = a[0], a[1]+uint64(gOff), a[2]+uint64(dOff)
			ly.gu, ly.dn, ly.guOff, ly.dnOff = gu, dn, gOff, dOff
			if err := m.hostLayer(i, ly); err != nil {
				return nil, err
			}
			ly.moe = &MoE{SHGU: l.SHGU, SHD: l.SHD, RouterOff: l.RouterOff}
			if ly.gdn != nil {
				own.gdn[i] = ly.gdn
			} else {
				own.attn[i] = &attnKV{}
			}
			m.layers = append(m.layers, ly)
			if log != nil {
				log("layer %d of %d", i+1, c.NumLayers)
			}
			continue
		}
		if ly.gu, err = dev.AllocBuffer(c.NumExperts * 2 * GUHalf); err != nil {
			return nil, err
		}
		if ly.dn, err = dev.AllocBuffer(c.NumExperts * 2 * DNHalf); err != nil {
			return nil, err
		}
		gp, dp := cachePath(cache, fmt.Sprintf("gu%02d.bin", i)), cachePath(cache, fmt.Sprintf("dn%02d.bin", i))
		var dnImg []byte
		if err := image(ly.gu, gp, func(b []byte) error {
			dnImg = make([]byte, ly.dn.Size())
			return l.ExpertImages(ck, i, b, dnImg)
		}); err != nil {
			return nil, err
		}
		if err := image(ly.dn, dp, func(b []byte) error {
			if dnImg == nil {
				gu := make([]byte, ly.gu.Size())
				return l.ExpertImages(ck, i, gu, b)
			}
			copy(b, dnImg)
			return nil
		}); err != nil {
			return nil, err
		}
		a, err := m.E.Capture(ctx, ly.buf, ly.gu, ly.dn)
		if err != nil {
			return nil, err
		}
		ly.addr, ly.guA, ly.dnA = a[0], a[1], a[2]
		if err := m.hostLayer(i, ly); err != nil {
			return nil, err
		}
		ly.moe = &MoE{SHGU: l.SHGU, SHD: l.SHD, RouterOff: l.RouterOff}
		if ly.gdn != nil {
			own.gdn[i] = ly.gdn
		} else {
			own.attn[i] = &attnKV{}
		}
		m.layers = append(m.layers, ly)
		if log != nil {
			log("layer %d of %d", i+1, c.NumLayers)
		}
	}
	if m.head.buf, err = dev.AllocBuffer(l.HeadBytes); err != nil {
		return nil, err
	}
	if m.lm, err = dev.AllocBuffer(l.LMBytes); err != nil {
		return nil, err
	}
	var lmImg []byte
	if err := image(m.head.buf, cachePath(cache, "head.bin"), func(b []byte) error {
		lmImg = make([]byte, m.lm.Size())
		return l.HeadImages(ck, b, lmImg)
	}); err != nil {
		return nil, err
	}
	if err := image(m.lm, cachePath(cache, "lm.bin"), func(b []byte) error {
		if lmImg == nil {
			h := make([]byte, m.head.buf.Size())
			return l.HeadImages(ck, h, b)
		}
		copy(b, lmImg)
		return nil
	}); err != nil {
		return nil, err
	}
	a, err := m.E.Capture(ctx, m.head.buf, m.lm, m.lm)
	if err != nil {
		return nil, err
	}
	m.head.addr, m.lmAddr = a[0], a[1]
	if m.head.norm, err = onePlus(ck, "hyper_connection_mixer.hc_norm.weight"); err != nil {
		return nil, err
	}
	if m.ple, err = newPLE(ck, c); err != nil {
		return nil, err
	}
	io := m.E.IO.Bytes()
	l.HcuA.WriteYXHeader(io, IoUHDR, l.HcdA, false)
	l.SHD.WriteYXHeader(io, IoVY, l.SHGU, true)
	xdna.FlushCPU(io[IoUHDR : IoUHDR+Unit])
	xdna.FlushCPU(io[IoVY : IoVY+Unit])
	m.res = make([]float32, N*D)
	if o.Prefill != nil {
		m.preRows = o.PrefillRows
		if m.preRows <= 0 {
			m.preRows = promptRows
		}
		if m.lay, err = newPreLay(c, l, m.preRows); err != nil {
			return nil, err
		}
		// the passes' runs take turns on the kernel
		turn := make(chan struct{}, 1)
		for range max(1, o.PrefillPasses) {
			pre, err := NewPrefillAB(dev, o.Prefill, m.lay.aBytes, m.lay.bBytes)
			if err != nil {
				return nil, err
			}
			pre.turn = turn
			m.passes = append(m.passes, &pass{m: m, pre: pre})
		}
		for _, ly := range m.layers {
			ly.router = routerOf(ly.buf.Bytes(), l.RouterOff, c.NumExperts, D)
		}
	}
	return m, nil
}

func onePlus(ck *Checkpoint, name string) ([]float32, error) {
	w, err := ck.F32(name)
	if err != nil {
		return nil, err
	}
	for i := range w {
		w[i]++
	}
	return w, nil
}

func (m *Model) hostLayer(i int, ly *layer) error {
	c, ck := m.C, m.ck
	p := fmt.Sprintf("layers.%d.", i)
	N, D := c.HCCount, c.HiddenSize
	var err error
	if ly.attnNorm, err = onePlus(ck, p+"attn_hyper_connection.hc_norm.weight"); err != nil {
		return err
	}
	if ly.mlpNorm, err = onePlus(ck, p+"mlp_hyper_connection.hc_norm.weight"); err != nil {
		return err
	}
	inj := func(name string) ([][]float32, error) {
		w, err := ck.F32(p + name)
		if err != nil {
			return nil, err
		}
		rows := make([][]float32, N)
		for s := range rows {
			rows[s] = w[s*N*D : (s+1)*N*D]
			for j := range rows[s] {
				rows[s][j] /= float32(N)
			}
		}
		return rows, nil
	}
	if ly.attnInj, err = inj("attn_hyper_connection.block_inject_weight.weight"); err != nil {
		return err
	}
	if ly.mlpInj, err = inj("mlp_hyper_connection.block_inject_weight.weight"); err != nil {
		return err
	}
	if ly.shGate, err = ck.F32(p + "mlp.shared_expert_gate.weight"); err != nil {
		return err
	}
	if ly.linear {
		ly.gdn, err = newGDNHost(ck, c, p+"linear_attn.")
	} else {
		ly.attn, err = newAttnHost(ck, c, p+"self_attn.")
	}
	return err
}

// Reset starts a new sequence (of the model's own State).
func (m *Model) Reset() {
	m.pos = 0
	if m.State != nil {
		m.State.Reset()
	}
}

// SetState puts the State the host parts read and write.
func (m *Model) SetState(s State) { m.State = s }

func sigmoid(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }

func silu(x float32) float32 { return x * sigmoid(x) }

// groupRMS writes each stream of x (N of D) RMS-normed times w into dst.
func groupRMS(dst, x, w []float32, N int, eps float32) {
	D := len(x) / N
	for s := 0; s < N; s++ {
		v := x[s*D : (s+1)*D]
		var ss float64
		for _, a := range v {
			ss += float64(a) * float64(a)
		}
		r := float32(1 / math.Sqrt(ss/float64(D)+float64(eps)))
		for j, a := range v {
			dst[s*D+j] = a * r * w[s*D+j]
		}
	}
}

func dot(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

// exec runs a product's phases on the resident run.
func (m *Model) exec(ctx context.Context, ps ...*Phase) error {
	t := time.Now()
	err := m.E.Exec(ctx, ps...)
	m.Prof.NPU += time.Since(t)
	return err
}

// Prof is where a step's time went: waiting for the NPU's phases, and the rest (the host), by
// part with FLMDEC_PROF=1 (Parts).
type Prof struct {
	NPU, Step time.Duration
	Prompt    time.Duration // PromptAt's passes
	Parts     map[string]time.Duration
}

var profOn = os.Getenv("FLMDEC_PROF") == "1"

// part adds the time since t to the host's part name (FLMDEC_PROF) and returns now.
func (m *Model) part(name string, t time.Time) time.Time {
	if !profOn {
		return t
	}
	now := time.Now()
	m.profMu.Lock()
	defer m.profMu.Unlock()
	if m.Prof.Parts == nil {
		m.Prof.Parts = map[string]time.Duration{}
	}
	m.Prof.Parts[name] += now.Sub(t)
	return now
}

func (m *Model) flushX(n int) { xdna.FlushCPU(m.E.IO.Bytes()[:n]) }

func (m *Model) readY(off, n int) []byte {
	b := m.E.IO.Bytes()[off : off+n]
	xdna.FlushCPU(b)
	return m.E.IO.Bytes()
}

// mix is a gated residual's mix of the streams (and with inj its injection weights): xn the
// streams normed; the NPU's gate (down, silu, up); mixed = mean_s sigmoid(gate_s) xn_s.
func (m *Model) mix(ctx context.Context, norm []float32, inj [][]float32, down, up *Round, wa uint64) (mixed, injW []float32, err error) {
	c := m.C
	N, D := c.HCCount, c.HiddenSize
	t := time.Now()
	if len(m.xn) != N*D {
		m.xn, m.gate = make([]float32, N*D), make([]float32, N*D)
	}
	xn, gate := m.xn, m.gate
	groupRMS(xn, m.res, norm, N, float32(c.NormEps))
	t = m.part("mix norm", t)
	io := m.E.IO.Bytes()
	down.WriteHeaders(io, IoHDR, xn)
	m.flushX(down.S * down.XU * Unit)
	t = m.part("mix x", t)
	// the injection weights read xn alone: while the NPU runs the gate
	var injDone chan struct{}
	if inj != nil {
		injW, injDone = make([]float32, N), make(chan struct{})
		go func() {
			for s := range injW {
				injW[s] = 2 * sigmoid(dot(inj[s], xn))
			}
			close(injDone)
		}()
		defer func() { <-injDone }()
	}
	if err = m.exec(ctx, m.E.HcPhases(down, up, wa)...); err != nil {
		return
	}
	t = m.part("npu mix", t)
	up.Gather(m.readY(IoYD, up.YBytes()), IoYD, up.G, gate)
	t = m.part("mix y", t)
	if checkOn {
		img := m.image(wa)
		lo := down.CPU(img, xn)
		for i := range lo {
			lo[i] = roundBF16(silu(lo[i]))
		}
		checkLog("hc", relDiff(gate, up.CPU(img, lo)))
	}
	f32.Sigmoid(gate, gate)
	mixed = make([]float32, D)
	for s := 0; s < N; s++ {
		g, x := gate[s*D:(s+1)*D], xn[s*D:(s+1)*D]
		for j := range mixed {
			mixed[j] += g[j] * x[j]
		}
	}
	r := 1 / float32(N)
	for j := range mixed {
		mixed[j] *= r
	}
	m.part("mix gate", t)
	return
}

func (m *Model) inject(injW, o []float32) {
	D := m.C.HiddenSize
	for s, w := range injW {
		for j := 0; j < D; j++ {
			m.res[s*D+j] += w * o[j]
		}
	}
}

// dense runs a round on x at device address wa (the layer's buffer): y (its N).
func (m *Model) dense(ctx context.Context, r *Round, wa uint64, x []float32) ([]float32, error) {
	t := time.Now()
	r.WriteHeaders(m.E.IO.Bytes(), IoHDR, x)
	m.flushX(r.S * r.XU * Unit)
	t = m.part("dense x", t)
	if err := m.exec(ctx, m.E.RoundPhase(r, wa, IoYD, 0, 0, 0)); err != nil {
		return nil, err
	}
	if profOn {
		t = m.part(fmt.Sprintf("npu dense %d x %d", r.N, r.K), t)
	}
	y := make([]float32, r.N)
	r.Gather(m.readY(IoYD, r.YBytes()), IoYD, r.G, y)
	m.part(fmt.Sprintf("dense y %d", r.N), t)
	if checkOn {
		checkLog(fmt.Sprintf("dense %dx%d", r.N, r.K), relDiff(y, r.CPU(m.image(wa), x)))
	}
	return y, nil
}

// image is the host's bytes of the buffer at device address wa (for the checks).
func (m *Model) image(wa uint64) []byte {
	if wa == m.lmAddr {
		return m.lm.Bytes()
	}
	if wa == m.head.addr {
		return m.head.buf.Bytes()
	}
	for _, ly := range m.layers {
		if ly.addr == wa {
			return ly.buf.Bytes()
		}
	}
	panic("flmdec: no buffer at that address")
}

// Step runs token at the sequence's next position (of the model's own count): the logits.
func (m *Model) Step(ctx context.Context, token int32) ([]float32, error) {
	lg, err := m.StepAt(ctx, token, m.pos)
	if err == nil {
		m.pos++
	}
	return lg, err
}

// StepAt runs token at position pos of the State's sequence: the logits.
func (m *Model) StepAt(ctx context.Context, token int32, pos int) ([]float32, error) {
	if m.State == nil {
		return nil, fmt.Errorf("flmdec: no State (no n-gram table, and none put)")
	}
	t0 := time.Now()
	defer func() { m.Prof.Step += time.Since(t0) }()
	c := m.C
	N, D := c.HCCount, c.HiddenSize
	row := m.embed[int(token)*D*2 : (int(token)+1)*D*2]
	for s := 0; s < N; s++ {
		for j := 0; j < D; j++ {
			m.res[s*D+j] = math.Float32frombits(uint32(row[2*j])<<16 | uint32(row[2*j+1])<<24)
		}
	}
	// the n-gram table's rows and the block's key and value of them read nothing of the layers
	// before the block's: beside them (the table's rows are page faults, the key 67 MB of weights)
	type pleKV struct {
		key, val []float32
		err      error
	}
	pleCh := make(chan pleKV, 1)
	go func() {
		ngram := make([]float32, c.PLEEmbedDim)
		if err := m.State.NGram(ngram, token, pos); err != nil {
			pleCh <- pleKV{err: err}
			return
		}
		key, val := m.ple.keyValue(ngram, N, float32(c.NormEps))
		pleCh <- pleKV{key: key, val: val}
	}()
	m.part("embed", t0)
	pleLayer := c.PLELayerIDs[0] - 1
	for i, ly := range m.layers {
		if i == pleLayer {
			tp := time.Now()
			kv := <-pleCh
			if kv.err != nil {
				return nil, kv.err
			}
			tp = m.part("ple wait", tp)
			if err := m.ple.apply(m.res, kv.key, kv.val, N, float32(c.NormEps), m.State, pos); err != nil {
				return nil, err
			}
			m.part("ple", tp)
		}
		mixed, inj, err := m.mix(ctx, ly.attnNorm, ly.attnInj, m.L.HcdA, m.L.HcuA, ly.addr)
		if err != nil {
			return nil, fmt.Errorf("flmdec: layer %d mixer: %w", i, err)
		}
		var o []float32
		if ly.linear {
			y, err := m.dense(ctx, m.L.InG, ly.addr, mixed)
			if err != nil {
				return nil, err
			}
			tl := time.Now()
			if o, err = m.State.Linear(i, y, pos); err != nil {
				return nil, err
			}
			m.part("gdn", tl)
		} else {
			y, err := m.dense(ctx, m.L.InA, ly.addr, mixed)
			if err != nil {
				return nil, err
			}
			ta := time.Now()
			iqn := c.IndexerHeads * c.IndexerHeadDim
			q, k, v, gate, iq, ik := ly.attn.split(y, pos, iqn, c.IndexerHeadDim)
			ta = m.part("attention split", ta)
			if o, err = m.State.Attend(i, q, k, v, iq, ik, pos); err != nil {
				return nil, err
			}
			for j := range o {
				o[j] *= sigmoid(gate[j])
			}
			m.part("attention", ta)
		}
		out, err := m.dense(ctx, m.L.Out, ly.addr, o)
		if err != nil {
			return nil, err
		}
		m.inject(inj, out)
		f, inj2, err := m.mix(ctx, ly.mlpNorm, ly.mlpInj, m.L.HcdF, m.L.HcuF, ly.addr)
		if err != nil {
			return nil, err
		}
		tm := time.Now()
		io := m.E.IO.Bytes()
		ly.moe.WriteX(io, f)
		m.flushX(IoRY)
		tm = m.part("moe x", tm)
		if err := m.exec(ctx, m.E.MoEPhases(ly.moe, ly.addr, ly.guA, ly.dnA)...); err != nil {
			return nil, fmt.Errorf("flmdec: layer %d moe: %w", i, err)
		}
		tm = m.part("npu moe", tm)
		m.readY(IoTY, YUnit*4)
		m.readY(IoMY, Channels*MYCU*YUnit*4)
		mo := make([]float32, D)
		sg := sigmoid(dot(ly.shGate, f))
		ids, _ := ly.moe.MoEResult(io, sg, mo)
		m.part("moe y", tm)
		if os.Getenv("FLMDEC_CHECK") == "2" {
			exact := m.exactMoE(i, f, ids, sg)
			checkLog(fmt.Sprintf("layer %d moe vs mxfp4", i), relDiff(mo, exact))
			fmt.Fprintf(os.Stderr, "layer %d moe vs the release's weights: %.3e\n", i, relDiff(mo, exact))
		}
		if checkOn {
			want, wids := ly.moe.CPU(ly.buf.Bytes(), ly.gu.Bytes()[ly.guOff:], ly.dn.Bytes()[ly.dnOff:], f, sg)
			if ids != wids {
				fmt.Fprintf(os.Stderr, "CHECK layer %d moe ids %v, host %v\n", i, ids, wids)
			}
			checkLog(fmt.Sprintf("layer %d moe", i), relDiff(mo, want))
		}
		for _, id := range ids {
			if id < 0 || int(id) >= c.NumExperts {
				return nil, fmt.Errorf("flmdec: layer %d routed to expert %d", i, id)
			}
		}
		if os.Getenv("FLMDEC_EXACT") == "1" { // the MoE from the release's weights (the quantization's share)
			mo = m.exactMoE(i, f, ids, sg)
		}
		m.inject(inj2, mo)
		if d := os.Getenv("FLMDEC_DUMP"); d != "" {
			fh, _ := os.OpenFile(d, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
			for _, v := range [][]float32{mixed, inj, out, f, inj2, mo, m.res} {
				binary.Write(fh, binary.LittleEndian, v)
			}
			fh.Close()
		}
		if os.Getenv("FLMDEC_TRACE") == "1" {
			var mx float32
			for _, v := range m.res {
				mx = max(mx, float32(math.Abs(float64(v))))
			}
			fmt.Fprintf(os.Stderr, "layer %d: |h| max %.4g\n", i, mx)
		}
	}
	head, _, err := m.mix(ctx, m.head.norm, nil, m.L.Head[0], m.L.Head[1], m.head.addr)
	if err != nil {
		return nil, err
	}
	logits, err := m.dense(ctx, m.L.LM, m.lmAddr, head)
	if err != nil {
		return nil, err
	}
	te := time.Now()
	if err := m.E.End(ctx); err != nil {
		return nil, err
	}
	m.part("npu end", te)
	return logits, nil
}

// exactMoE is layer i's MoE output from the release's weights (MXFP4 experts, bf16 shared expert)
// for the experts ids (the router's softmax over all, renormalized over them).
func (m *Model) exactMoE(i int, f []float32, ids [Top]int32, sg float32) []float32 {
	c, ck := m.C, m.ck
	D, I := c.HiddenSize, c.MoEIntermediate
	p := fmt.Sprintf("layers.%d.mlp.", i)
	router, _ := ck.F32(p + "gate.weight")
	lg := make([]float64, c.NumExperts)
	for e := range lg {
		lg[e] = float64(dot(router[e*D:(e+1)*D], f))
	}
	var w [Top]float64
	var sum float64
	for k, id := range ids {
		w[k] = math.Exp(lg[id] - lg[ids[0]])
		sum += w[k]
	}
	out := make([]float32, D)
	for k, id := range ids {
		gu, _ := ck.Expert(p+"experts.gate_up_proj", int(id), 2*I, D)
		dn, _ := ck.Expert(p+"experts.down_proj", int(id), D, I)
		h := make([]float32, I)
		for r := 0; r < I; r++ {
			h[r] = silu(dot(gu[r*D:(r+1)*D], f)) * dot(gu[(I+r)*D:(I+r+1)*D], f)
		}
		for r := 0; r < D; r++ {
			out[r] += float32(w[k]/sum) * dot(dn[r*I:(r+1)*I], h)
		}
	}
	g, _ := ck.F32(p + "shared_expert.gate_proj.weight")
	u, _ := ck.F32(p + "shared_expert.up_proj.weight")
	dw, _ := ck.F32(p + "shared_expert.down_proj.weight")
	SI := c.SharedIntermediate
	h := make([]float32, SI)
	for r := 0; r < SI; r++ {
		h[r] = silu(dot(g[r*D:(r+1)*D], f)) * dot(u[r*D:(r+1)*D], f)
	}
	for r := 0; r < D; r++ {
		out[r] += sg * dot(dw[r*SI:(r+1)*SI], h)
	}
	return out
}

// GDNWeights is Gated DeltaNet layer i's host weights: the short convolution's taps (the q, k, v
// channels in the release's order, the config's ConvKernel each), -exp(A_log) and dt_bias (a
// value head's each); ok false for another layer.
func (m *Model) GDNWeights(i int) (conv, A, dt []float32, ok bool) {
	if i < 0 || i >= len(m.layers) || m.layers[i].gdn == nil {
		return nil, nil, nil, false
	}
	g := m.layers[i].gdn
	return g.conv, g.A, g.dt, true
}

// OwnState puts the model's own State (on the host) with the n-gram table at ngramPath, a new
// sequence.
func (m *Model) OwnState(ngramPath string) error {
	var err error
	if m.ngram == nil {
		if m.ngram, err = qwen4.OpenNGramTable(ngramPath, m.C); err != nil {
			return err
		}
		m.ngRows = make([]int64, m.ngram.NGram.Heads())
	}
	own := &ownState{m: m, gdn: map[int]*gdnHost{}, attn: map[int]*attnKV{}}
	for i, ly := range m.layers {
		if ly.gdn != nil {
			own.gdn[i] = ly.gdn
		} else {
			own.attn[i] = &attnKV{}
		}
	}
	m.State = own
	own.Reset()
	m.pos = 0
	return nil
}

// Close frees the model's device buffers (not the experts' tables Options.Experts gave) and its
// engine's, and its checkpoint.
func (m *Model) Close() error {
	var errs []error
	for _, ly := range m.layers {
		errs = append(errs, ly.buf.Close())
		if m.ownExperts && ly.gu != nil {
			errs = append(errs, ly.gu.Close(), ly.dn.Close())
		}
	}
	for _, b := range []*bonsaiai.Buffer{m.head.buf, m.lm} {
		if b != nil {
			errs = append(errs, b.Close())
		}
	}
	if m.E != nil {
		errs = append(errs, m.E.Close())
	}
	for _, ps := range m.passes {
		errs = append(errs, ps.pre.Close())
	}
	m.passes = nil
	m.ck.Close()
	m.layers = nil
	return errors.Join(errs...)
}

// HasPrompt says whether the model runs prompts' passes on the prefill overlay (PromptAt), and
// PromptRows the tokens of a pass at most.
func (m *Model) HasPrompt() bool { return len(m.passes) > 0 }
func (m *Model) PromptRows() int { return m.preRows }

// PromptPasses is the passes PromptChain runs at once at most.
func (m *Model) PromptPasses() int { return len(m.passes) }
