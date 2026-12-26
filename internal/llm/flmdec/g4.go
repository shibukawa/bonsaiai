package flmdec

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"strconv"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec/overlay"
	"github.com/shibukawa/bonsaiai/internal/vecops"
	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// G4 is a Gemma 4 E4B's decode steps on AMD FastFlowLM's purpose-built Gemma 4 overlays
// (g4seq.go): a run a layer, the 42 in turn, then the head's run. The host looks up the token's
// embedding and per-layer embedding and the position's rotation; the device holds every layer's
// keys and values by position (a sliding layer attends to its window's rows). The layers past the first shared one read the keys and values of the last layer
// of their kind below them. Powered by FastFlowLM (https://github.com/ROCm/FastFlowLM).
type G4 struct {
	C      *G4Config
	S      G4Shape
	MaxL   int
	dev    *bonsaiai.Device
	kL, kH *bonsaiai.Kernel
	x      *bonsaiai.Buffer // the hidden state (D), the final norm's weight (D), the token's embedding (D)
	lmW    *bonsaiai.Buffer
	lg     *bonsaiai.Buffer
	lay    []*g4Layer
	instr  [4]*bonsaiai.Buffer // by kind: local, global; own keys, shared
	nInstr [4]int
	lmI    *bonsaiai.Buffer
	nLM    int
	lmRun  *bonsaiai.Run
	embed  []byte // the token embeddings (bf16 rows)
	ple    []byte // the per-layer embeddings (rows of layers x PLI: bf16, or int8 with pleS)
	pleS   []byte // int8's fp16 scales, one a layer's PLI of a row (safetensors.ScaleSuffix)
	inv    [2][]float64
	pos    int
	ck     *g4Checkpoint
	progs  []*bonsaiai.Program
	Prof   Prof
	pre    *g4Pre
	// preHidden, where not nil, gets a pass's hidden states after each layer (layers + 1 of the
	// pass's tokens x D; the first left alone)
	preHidden [][][]float32
	preAt     int
	kvSynced  map[int]int // the host's copy of a layer's keys and values: positions [0, n) read (kvRows)
	slideBase int         // the sliding layers' first row's position (slideTo)
}

type g4Layer struct {
	l              G4Layer
	kind           int
	proj, rms, aux *bonsaiai.Buffer
	kv             *bonsaiai.Buffer // its own, or the source layer's
	ownKV          bool
	run            *bonsaiai.Run
}

func g4Kind(l G4Layer) int {
	k := 0
	if !l.Local {
		k = 1
	}
	if l.Skip {
		k += 2
	}
	return k
}

// LoadG4 makes the model from the release in dir (its device images cached in cache) with the
// layer overlay's kernel kL and the LM head's kH, for maxL positions.
func LoadG4(ctx context.Context, dev *bonsaiai.Device, kL, kH *bonsaiai.Kernel, dir, cache string, maxL int) (*G4, error) {
	ck, c, err := openG4Checkpoint(dir)
	if err != nil {
		return nil, err
	}
	s := c.Shape()
	m := &G4{C: c, S: s, MaxL: maxL, dev: dev, kL: kL, kH: kH, ck: ck}
	fail := func(err error) (*G4, error) {
		m.Close()
		return nil, err
	}
	if m.embed, err = ck.Bytes("embed_tokens.weight"); err != nil {
		return fail(err)
	}
	if err := m.openPLE(); err != nil {
		return fail(err)
	}
	m.inv[0], m.inv[1] = c.InvFreq(true), c.InvFreq(false)
	if err := os.MkdirAll(cache, 0o755); err != nil {
		return fail(err)
	}
	D := s.D
	alloc := func(n int) (*bonsaiai.Buffer, error) { return dev.AllocBuffer(n) }
	if m.x, err = alloc(3 * D * 2); err != nil {
		return fail(err)
	}
	nw, err := ck.F32("norm.weight")
	if err != nil {
		return fail(err)
	}
	putBF16s(m.x.Bytes()[2*D:], nw)
	if err := m.x.SyncToDevice(0, m.x.Size()); err != nil {
		return fail(err)
	}
	for i := 0; i < s.Layers; i++ {
		// every layer's keys and values by position (a sliding layer's read from its window's
		// first row: going back to an earlier position finds them), 128 rows more for the
		// transfers' padding past the last (the prompt's attention reads blocks of 128)
		rows := maxL + 128
		if s.IsLocal(i) {
			rows = min(rows, g4SlideRows) // a window buffer (slideTo)
			if v, err := strconv.Atoi(os.Getenv("FLMDEC_SLIDE_ROWS")); err == nil && v > 0 {
				rows = min(rows, v) // a test's (compactions within short texts)
			}
		}
		l := s.Layer(i, rows)
		l.KVInter = true
		ly := &g4Layer{l: l, kind: g4Kind(l)}
		m.lay = append(m.lay, ly)
		if ly.proj, err = alloc(l.WBytes); err != nil {
			return fail(err)
		}
		if err := image(ly.proj, cachePath(cache, fmt.Sprintf("g4proj%02d.bin", i)), func(b []byte) error { return g4ProjImage(ck, s, l, b) }); err != nil {
			return fail(err)
		}
		if ly.rms, err = alloc(4 * D * 2); err != nil {
			return fail(err)
		}
		if err := g4NormImage(ck, s, l, ly.rms.Bytes()); err != nil {
			return fail(err)
		}
		if ly.aux, err = alloc(g4AuxBytes(s, l)); err != nil {
			return fail(err)
		}
		if err := g4AuxImage(ck, s, l, ly.aux.Bytes()); err != nil {
			return fail(err)
		}
		for _, b := range []*bonsaiai.Buffer{ly.rms, ly.aux} {
			if err := b.SyncToDevice(0, b.Size()); err != nil {
				return fail(err)
			}
		}
		if !l.Skip {
			if ly.kv, err = alloc(rows * 2 * l.DK * 2); err != nil {
				return fail(err)
			}
			ly.ownKV = true
			clear(ly.kv.Bytes())
			if err := ly.kv.SyncToDevice(0, ly.kv.Size()); err != nil {
				return fail(err)
			}
		} else {
			src := m.lay[s.KVSource(i)]
			ly.kv = src.kv
			ly.l.MaxL = src.l.MaxL
		}
	}
	vp := G4VocabPad(s.Vocab)
	if m.lmW, err = alloc(vp / 32 * (D / 256) * g4Q41); err != nil {
		return fail(err)
	}
	if err := image(m.lmW, cachePath(cache, "g4lm.bin"), func(b []byte) error { return g4HeadImage(ck, s, b) }); err != nil {
		return fail(err)
	}
	if m.lg, err = alloc(vp * 2); err != nil {
		return fail(err)
	}
	// the instruction buffers: a kind's rewritten every step
	for k := 0; k < 4; k++ {
		var ex *g4Layer
		for _, ly := range m.lay {
			if ly.kind == k {
				ex = ly
				break
			}
		}
		if ex == nil {
			continue
		}
		var q npuseq.Seq
		G4LayerSeq(&q, s, ex.l, 1, 0, 0)
		if m.instr[k], m.nInstr[k], err = instrBuffer(dev, &q); err != nil {
			return fail(err)
		}
	}
	var q npuseq.Seq
	G4LMHeadSeq(&q, D, vp, s.Softcap, G4LMHeadRTP)
	if m.lmI, m.nLM, err = instrBuffer(dev, &q); err != nil {
		return fail(err)
	}
	newRun := func(k *bonsaiai.Kernel, instr *bonsaiai.Buffer, n int, bufs ...*bonsaiai.Buffer) (*bonsaiai.Run, error) {
		r, err := k.NewRun()
		if err != nil {
			return nil, err
		}
		r.SetUint64(0, 3).SetBuffer(1, instr).SetUint32(2, uint32(n))
		for i, b := range bufs {
			r.SetBuffer(3+i, b)
		}
		return r, r.Err()
	}
	for _, ly := range m.lay {
		if ly.run, err = newRun(kL, m.instr[ly.kind], m.nInstr[ly.kind], m.x, ly.proj, ly.rms, ly.aux, ly.kv); err != nil {
			return fail(err)
		}
	}
	if m.lmRun, err = newRun(kH, m.lmI, m.nLM, m.lg, m.lmW, m.x); err != nil {
		return fail(err)
	}
	return m, nil
}

// OpenG4 loads the overlays onto dev and the model from dir: a release (its images made into
// cache, maxL positions) or an export (WriteG4Export: its images; its context where maxL is 0),
// with the prompt path's passes of rows tokens (0: the export's; a release's 512; -1: none, a
// prompt's tokens as decode steps).
func OpenG4(ctx context.Context, dev *bonsaiai.Device, dir, cache string, maxL, rows int) (*G4, error) {
	if rows == 0 {
		rows = 512
	}
	if e, ok, err := ReadG4Export(dir); err != nil {
		return nil, err
	} else if ok {
		if e.Version != G4ExportVersion {
			return nil, fmt.Errorf("flmdec: %s is an export of layout %d, not %d (its images not written?)", dir, e.Version, G4ExportVersion)
		}
		cache = dir
		if maxL == 0 {
			maxL = e.Context
		}
		if rows == 512 && e.Rows > 0 {
			rows = e.Rows
		}
	}
	kr, err := dev.Kernel()
	if err != nil {
		return nil, err
	}
	var progs []*bonsaiai.Program
	load := func(x []byte) (*bonsaiai.Kernel, error) {
		p, err := kr.Load(ctx, bonsaiai.ProgramSource{Xclbin: x})
		if err != nil {
			return nil, err
		}
		progs = append(progs, p)
		return p.Kernel(p.Kernels()[0])
	}
	closeAll := func() {
		for _, p := range progs {
			p.Close()
		}
	}
	kL, err := load(overlay.Gemma4E4BLayer)
	if err != nil {
		closeAll()
		return nil, err
	}
	kH, err := load(overlay.Gemma4E4BLMHead)
	if err != nil {
		closeAll()
		return nil, err
	}
	var kP, kF, kA512, kA256 *bonsaiai.Kernel
	if rows > 0 {
		if kP, err = load(overlay.Gemma4Prefill); err != nil {
			closeAll()
			return nil, err
		}
		if rows%512 == 0 {
			if kF, err = load(overlay.Gemma4E4BMM); err != nil {
				closeAll()
				return nil, err
			}
		}
		if kA512, err = load(overlay.Gemma4E4BAttn512); err != nil {
			closeAll()
			return nil, err
		}
		if kA256, err = load(overlay.Gemma4E4BAttn256); err != nil {
			closeAll()
			return nil, err
		}
	}
	m, err := LoadG4(ctx, dev, kL, kH, dir, cache, maxL)
	if err != nil {
		closeAll()
		return nil, err
	}
	m.progs = progs
	if kP != nil {
		if err := m.UsePrompt(kP, cache, rows); err != nil {
			m.Close()
			return nil, err
		}
		if kF != nil {
			if err := m.UseFastMM(kF, cache); err != nil {
				m.Close()
				return nil, err
			}
		}
		if kA512 != nil {
			if err := m.UseAttention(kA512, kA256); err != nil {
				m.Close()
				return nil, err
			}
		}
	}
	return m, nil
}

// Pos is the positions run so far.
func (m *G4) Pos() int { return m.pos }

// Reset starts a new sequence (the keys and values past the position are never read).
func (m *G4) Reset() {
	m.pos, m.kvSynced = 0, nil
	m.setSlideBase(0)
}

// g4SlideRows is a sliding layer's buffer of keys and values: the positions from Base, the
// window's and those of the passes and steps since (slideTo moves the rows still needed to the
// front when the next ones would not fit). Going back further than its first window's rows
// (SetState) starts the sequence over: 8192 rows keep about 7400 positions to go back over.
const g4SlideRows = 8192 + 256

func (m *G4) setSlideBase(base int) {
	m.slideBase = base
	for _, ly := range m.lay {
		if ly.l.Local {
			ly.l.Base = base
		}
	}
}

// slideTo makes the sliding layers' buffers hold the rows of positions [lo, hi) (lo the first a
// step or pass reads, hi past the last it reads or writes): when hi does not fit after Base, the
// rows of the positions written from lo (rounded down to 128) are moved to the front.
func (m *G4) slideTo(lo, hi int) error {
	var own []*g4Layer
	for _, ly := range m.lay {
		if ly.l.Local && ly.ownKV {
			own = append(own, ly)
		}
	}
	if len(own) == 0 || hi-m.slideBase <= own[0].l.MaxL {
		return nil
	}
	nb := lo / 128 * 128
	if nb < m.slideBase || hi-nb > own[0].l.MaxL {
		return fmt.Errorf("flmdec: the sliding layers' buffer of %d rows from %d cannot hold [%d, %d)", own[0].l.MaxL, m.slideBase, lo, hi)
	}
	end := max(nb, m.pos)
	for _, ly := range own {
		rb := 2 * ly.l.KVRowStride()
		from, to := (nb-m.slideBase)*rb, (end-m.slideBase)*rb
		if err := ly.kv.SyncFromDevice(from, to-from); err != nil {
			return err
		}
		b := ly.kv.Bytes()
		copy(b, b[from:to])
		if err := ly.kv.SyncToDevice(0, to-from); err != nil {
			return err
		}
	}
	m.setSlideBase(nb)
	return nil
}

// VocabSize is the logits' length.
func (m *G4) VocabSize() int { return m.C.VocabSize }

// Step runs token at the sequence's next position: the logits. hidden, where not nil, gets the
// hidden state entering each layer and after the last (layers + 1 rows of D).
func (m *G4) Step(ctx context.Context, token int32, hidden [][]float32) ([]float32, error) {
	s := m.S
	if m.pos >= m.MaxL {
		return nil, fmt.Errorf("flmdec: position %d past the %d the caches hold", m.pos, m.MaxL)
	}
	t0 := time.Now()
	defer func() { m.Prof.Step += time.Since(t0) }()
	D, pos := s.D, m.pos
	if err := m.slideTo(max(0, pos+1-s.Window), pos+16); err != nil {
		return nil, err
	}
	// the scaled embedding, at x and at the token's place
	emb := make([]float32, D)
	vecops.BF16ToF32(emb, m.embed[int(token)*2*D:(int(token)+1)*2*D])
	sc := float32(math.Sqrt(float64(D)))
	for i := range emb {
		emb[i] *= sc
	}
	xb := m.x.Bytes()
	putBF16s(xb, emb)
	putBF16s(xb[4*D:], emb)
	if err := m.x.SyncToDevice(0, 2*D); err != nil {
		return nil, err
	}
	if err := m.x.SyncToDevice(4*D, 2*D); err != nil {
		return nil, err
	}
	// the per-layer embeddings (scaled by sqrt(PLI)) and the rotation of the position
	nP := s.Layers * s.PLI
	ple := make([]float32, nP)
	m.pleRow(ple, token)
	ps := float32(math.Sqrt(float64(s.PLI)))
	var rope [2][]float32
	for k := 0; k < 2; k++ {
		inv := m.inv[k]
		cs := make([]float32, 2*len(inv))
		for j, f := range inv {
			sn, c := math.Sincos(f * float64(pos))
			cs[j], cs[len(inv)+j] = float32(c), float32(sn)
		}
		rope[k] = cs
	}
	for i, ly := range m.lay {
		ab := ly.aux.Bytes()
		k := 0
		if !ly.l.Local {
			k = 1
		}
		putBF16s(ab, rope[k])
		p := ple[i*s.PLI : (i+1)*s.PLI]
		for j := range p {
			p[j] *= ps
		}
		putBF16s(ab[2*3*ly.l.DH:], p)
		if err := ly.aux.SyncToDevice(0, 2*(3*ly.l.DH+s.PLI)); err != nil {
			return nil, err
		}
	}
	// the kinds' sequences for the position
	for k, b := range m.instr {
		if b == nil {
			continue
		}
		var ex *g4Layer
		for _, ly := range m.lay {
			if ly.kind == k {
				ex = ly
				break
			}
		}
		L := pos + 1
		if ex.l.Local {
			L = min(pos+1, s.Window)
		}
		var q npuseq.Seq
		G4LayerSeq(&q, s, ex.l, L, pos, pos+1-L)
		if _, err := writeWords(b, &q); err != nil {
			return nil, err
		}
	}
	tn := time.Now()
	var last bonsaiai.Fence
	var err error
	for i, ly := range m.lay {
		if hidden != nil {
			if i > 0 {
				if err := last.Wait(ctx); err != nil {
					return nil, err
				}
			}
			if err := m.readX(hidden[i]); err != nil {
				return nil, err
			}
		}
		if last, err = ly.run.Submit(); err != nil {
			return nil, fmt.Errorf("flmdec: layer %d: %w", i, err)
		}
	}
	if err := last.Wait(ctx); err != nil {
		return nil, err
	}
	if hidden != nil {
		if err := m.readX(hidden[s.Layers]); err != nil {
			return nil, err
		}
	}
	m.Prof.NPU += time.Since(tn)
	if err := m.lmRun.Run(ctx); err != nil {
		return nil, err
	}
	m.Prof.Prompt += time.Since(tn)
	if err := m.lg.SyncFromDevice(0, 2*s.Vocab); err != nil {
		return nil, err
	}
	out := make([]float32, s.Vocab)
	vecops.BF16ToF32(out, m.lg.Bytes()[:2*s.Vocab])
	m.pos++
	return out, nil
}

func (m *G4) readX(dst []float32) error {
	if err := m.x.SyncFromDevice(0, 2*m.S.D); err != nil {
		return err
	}
	for i := range dst[:m.S.D] {
		dst[i] = bf16f(binary.LittleEndian.Uint16(m.x.Bytes()[2*i:]))
	}
	return nil
}

// Close frees the model's buffers and runs.
func (m *G4) Close() error {
	var errs []error
	if m.pre != nil {
		errs = append(errs, m.pre.close()...)
	}
	if m.lmRun != nil {
		errs = append(errs, m.lmRun.Close())
	}
	for _, ly := range m.lay {
		if ly.run != nil {
			errs = append(errs, ly.run.Close())
		}
		bs := []*bonsaiai.Buffer{ly.proj, ly.rms, ly.aux}
		if ly.ownKV {
			bs = append(bs, ly.kv)
		}
		for _, b := range bs {
			if b != nil {
				errs = append(errs, b.Close())
			}
		}
	}
	for _, b := range append([]*bonsaiai.Buffer{m.x, m.lmW, m.lg, m.lmI}, m.instr[:]...) {
		if b != nil {
			errs = append(errs, b.Close())
		}
	}
	if m.ck != nil {
		m.ck.Close()
	}
	for _, p := range m.progs {
		errs = append(errs, p.Close())
	}
	return errors.Join(errs...)
}
