package flmdec

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"time"
	"unsafe"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec/overlay"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
	"github.com/shibukawa/bonsaiai/internal/vecops"
	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// F35 is a dense Qwen3.5-4B's decode steps on AMD FastFlowLM's purpose-built Qwen3.5-4B overlays (its
// dev kit's FLM_Xclbin/Qwen3_5/qwen3_5_decoding, every layer whole on the NPU: the norms, the
// projections, the Gated DeltaNet's convolution, recurrence and gated norm, the attention over its
// keys and values, the MLP; and Qwen3_5/lm_head_npu_bin built for q4_k, the final norm and the LM
// head), as its engine (FLM_DLL/detail/qwen3_5vl_npu) runs them: a run a layer (its sequence f35Seq's),
// the 32 in turn, then the head's run. The sequence's state is the device's: each attention layer's
// keys and values, each Gated DeltaNet layer's convolution rows and state. Powered by FastFlowLM
// (https://github.com/ROCm/FastFlowLM).
type F35 struct {
	C        *Q35Config
	S        F35Shape
	l        f35Layout
	gen      f35Seq
	dev      *bonsaiai.Device
	kL       *bonsaiai.Kernel // the layer overlay's
	kH       *bonsaiai.Kernel // the q4_k LM head's
	x        *bonsaiai.Buffer // the hidden state (D bf16), then the final norm's weight (D bf16)
	lmW      *bonsaiai.Buffer
	lg       *bonsaiai.Buffer // the logits (the padded vocabulary, bf16)
	lay      []*f35Layer
	embed    []byte // the token embeddings (bf16 rows)
	vocabPad int

	rtp, attn, linF, lin, lm      *bonsaiai.Buffer // instruction buffers
	nRTP, nAttn, nLinF, nLin, nLM int
	rtpRun, lmRun                 *bonsaiai.Run
	// the head as a guest of the layer overlay's context (UseSwitches): the switches' runs
	// (cold_layer, layer_then_lm, lm_then_layer) around the head's run on the layer's kernel
	window   []*bonsaiai.Run
	pre      *f35Pre     // the prompt path (UsePrompt)
	ver      *f35Verify  // the check of drafts (UseVerify)
	dr       *f35Drafter // the DFlash2 drafter (UseDrafter)
	taps     *f35Taps
	VerErr   error               // why OpenF35 has no check of drafts
	DraftErr error               // why OpenF35 has no drafter where the export has one
	progs    []*bonsaiai.Program // OpenF35's overlays
	swBufs   []*bonsaiai.Buffer
	pos      int
	invFreq  []float64
	Prof     Prof
	ck       *q35Checkpoint
	imp      map[string][]float32 // the linears' input columns' importance (LoadF35's imatrix)
}

type f35Layer struct {
	attn                  bool
	proj, rms, aux, state *bonsaiai.Buffer
	run                   *bonsaiai.Run
}

// LoadF35 makes the model from the release in dir (its device images cached in cache) with the
// layer overlay's kernel kL and the q4_k LM head's kH, for sequences of up to maxL positions.
//
// imatrix, where not "", is tools/ref/imatrix.py's file: the q4_k rounding weights each input
// column's error by its importance.
//
// dir is a release (its images made into cache, with maxL positions) or an export (WriteF35Export:
// its images, its context when maxL is 0).
func LoadF35(ctx context.Context, dev *bonsaiai.Device, kL, kH *bonsaiai.Kernel, dir, cache string, maxL int, imatrix string) (*F35, error) {
	var ck *q35Checkpoint
	var c *Q35Config
	var err error
	if isF35Export(dir) {
		e, _, err := ReadF35Export(dir)
		if err != nil {
			return nil, err
		}
		if e.Version != F35ExportVersion {
			return nil, fmt.Errorf("flmdec: %s is an export of layout %d, not %d (its images not written?)", dir, e.Version, F35ExportVersion)
		}
		if maxL == 0 {
			maxL = e.Context
		}
		cache = dir
		ck, c, err = openF35Export(dir)
	} else {
		ck, c, err = openQ35Checkpoint(dir)
	}
	if err != nil {
		return nil, err
	}
	m := &F35{C: c, S: F35ShapeOf(c, maxL), dev: dev, kL: kL, kH: kH, ck: ck}
	if imatrix != "" {
		if m.imp, err = readImatrix(imatrix); err != nil {
			return nil, err
		}
	}
	m.l = m.S.layout()
	m.gen = f35Seq{s: m.S, l: m.l}
	m.vocabPad = (c.VocabSize + 1023) / 1024 * 1024
	if m.embed, err = ck.Bytes("embed_tokens.weight"); err != nil {
		return nil, err
	}
	D := c.HiddenSize
	rot := c.RotaryDim()
	for j := 0; j < rot/2; j++ {
		m.invFreq = append(m.invFreq, math.Pow(c.theta(), -float64(2*j)/float64(rot)))
	}
	if err := os.MkdirAll(cache, 0o755); err != nil {
		return nil, err
	}
	alloc := func(n int) (*bonsaiai.Buffer, error) { return dev.AllocBuffer(n) }
	for i := 0; i < c.NumLayers; i++ {
		ly := &f35Layer{attn: !c.IsLinear(i)}
		proj, aux, state := m.l.linBytes, m.l.ssmBytes, (m.S.Conv-1)*(2*m.S.LinKH*m.S.LinQK+m.S.LinVH*m.S.LinV)*2+m.S.LinVH*m.S.LinV*m.S.LinQK*4
		if ly.attn {
			proj, aux, state = m.l.attnBytes, m.l.ropeBytes, maxL*2*m.S.KVHeads*m.S.DH*2
		}
		for _, b := range []struct {
			p **bonsaiai.Buffer
			n int
		}{{&ly.proj, proj}, {&ly.rms, m.l.rmsBytes}, {&ly.aux, aux}, {&ly.state, state}} {
			if *b.p, err = alloc(b.n); err != nil {
				return nil, err
			}
		}
		i := i
		if err := image(ly.proj, cachePath(cache, f35ProjFile(i)), func(b []byte) error { return m.projImage(i, b) }); err != nil {
			return nil, err
		}
		if err := m.smallImages(i, ly); err != nil {
			return nil, err
		}
		clear(ly.state.Bytes())
		if err := ly.state.SyncToDevice(0, ly.state.Size()); err != nil {
			return nil, err
		}
		m.lay = append(m.lay, ly)
	}
	if m.lmW, err = alloc(m.vocabPad / 32 * (D / 256) * f35Q4K); err != nil {
		return nil, err
	}
	if err := image(m.lmW, cachePath(cache, f35LMFile), func(b []byte) error {
		w, err := q35HeadWeights(ck, c)
		if err != nil {
			return err
		}
		f35PackHead(b, w, c.VocabSize, D, m.imp["lm_head.weight"])
		return nil
	}); err != nil {
		return nil, err
	}
	if m.x, err = alloc(2 * D * 2); err != nil {
		return nil, err
	}
	nw, err := ck.F32("norm.weight")
	if err != nil {
		return nil, err
	}
	putBF16s(m.x.Bytes()[2*D:], onePlusF(nw))
	if m.lg, err = alloc(m.vocabPad * 2); err != nil {
		return nil, err
	}
	// the instruction buffers: the attention's and the RTP's rewritten every step
	var q npuseq.Seq
	m.gen.Attention(&q, 1)
	if m.attn, m.nAttn, err = instrBuffer(dev, &q); err != nil {
		return nil, err
	}
	q.Reset()
	m.gen.SetContext(&q, 1)
	if m.rtp, m.nRTP, err = instrBuffer(dev, &q); err != nil {
		return nil, err
	}
	q.Reset()
	m.gen.Linear(&q, true)
	if m.linF, m.nLinF, err = instrBuffer(dev, &q); err != nil {
		return nil, err
	}
	q.Reset()
	m.gen.Linear(&q, false)
	if m.lin, m.nLin, err = instrBuffer(dev, &q); err != nil {
		return nil, err
	}
	q.Reset()
	m.gen.LMHead(&q, m.vocabPad)
	if m.lm, m.nLM, err = instrBuffer(dev, &q); err != nil {
		return nil, err
	}
	// the runs: the RTP's, a layer's each, the head's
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
	if m.rtpRun, err = newRun(kL, m.rtp, m.nRTP, m.x, m.lay[0].proj, m.lay[0].rms, m.lay[0].aux, m.lay[0].state); err != nil {
		return nil, err
	}
	for i, ly := range m.lay {
		instr, n := m.lin, m.nLin
		switch {
		case ly.attn:
			instr, n = m.attn, m.nAttn
		case i%4 == 0:
			instr, n = m.linF, m.nLinF
		}
		if ly.run, err = newRun(kL, instr, n, m.x, ly.proj, ly.rms, ly.aux, ly.state); err != nil {
			return nil, err
		}
	}
	if m.lmRun, err = newRun(kH, m.lm, m.nLM, m.lg, m.lmW, m.x); err != nil {
		return nil, err
	}
	return m, nil
}

// projImage writes layer i's projections (f35Layout's places) into b.
func (m *F35) projImage(i int, b []byte) error {
	c, l, ck := m.C, m.l, m.ck
	D, I := c.HiddenSize, c.Intermediate
	p := fmt.Sprintf("layers.%d.", i)
	get := func(n string) []float32 {
		w, err := ck.F32(p + n)
		if err != nil {
			panic(err)
		}
		return w
	}
	var err error
	func() {
		defer func() {
			if r := recover(); r != nil {
				err = fmt.Errorf("flmdec: layer %d: %v", i, r)
			}
		}()
		imp := func(n string) []float32 { return m.imp[p+n] }
		f35Pack4Imp(b[l.up:], f35UpGate(get("mlp.up_proj.weight"), get("mlp.gate_proj.weight"), D), 2*I, D, imp("mlp.up_proj.weight"))
		f35Pack4Imp(b[l.down:], get("mlp.down_proj.weight"), D, I, imp("mlp.down_proj.weight"))
		if c.IsLinear(i) {
			lq, lv := m.S.LinKH*m.S.LinQK, m.S.LinVH*m.S.LinV
			f35Pack4Imp(b[l.qkv:], get("linear_attn.in_proj_qkv.weight"), 2*lq+lv, D, imp("linear_attn.in_proj_qkv.weight"))
			f35Pack4Imp(b[l.z:], get("linear_attn.in_proj_z.weight"), lv, D, imp("linear_attn.in_proj_z.weight"))
			f35Pack4Imp(b[l.out:], get("linear_attn.out_proj.weight"), D, lv, imp("linear_attn.out_proj.weight"))
			return
		}
		DQ, DKV := c.NumHeads*c.HeadDim, c.NumKVHeads*c.HeadDim
		q, gate := f35QGate(get("self_attn.q_proj.weight"), c.NumHeads, c.HeadDim, D)
		f35Pack4Imp(b[l.q:], q, DQ, D, imp("self_attn.q_proj.weight"))
		f35Pack4Imp(b[l.k:], get("self_attn.k_proj.weight"), DKV, D, imp("self_attn.k_proj.weight"))
		f35Pack4Imp(b[l.k+q4kBytes(DKV, D):], get("self_attn.v_proj.weight"), DKV, D, imp("self_attn.v_proj.weight"))
		f35Pack4Imp(b[l.gate:], gate, DQ, D, imp("self_attn.q_proj.weight"))
		f35Pack4Imp(b[l.o:], get("self_attn.o_proj.weight"), D, DQ, imp("self_attn.o_proj.weight"))
	}()
	return err
}

// smallImages writes layer i's norms and its rope | q/k norms or its Gated DeltaNet's convolution,
// gated norm, decay and alpha | beta.
func (m *F35) smallImages(i int, ly *f35Layer) error {
	c, l, ck := m.C, m.l, m.ck
	D := c.HiddenSize
	p := fmt.Sprintf("layers.%d.", i)
	in, err := ck.F32(p + "input_layernorm.weight")
	if err != nil {
		return err
	}
	post, err := ck.F32(p + "post_attention_layernorm.weight")
	if err != nil {
		return err
	}
	putBF16s(ly.rms.Bytes(), onePlusF(in))
	putBF16s(ly.rms.Bytes()[2*D:], onePlusF(post))
	a := ly.aux.Bytes()
	clear(a)
	if ly.attn {
		qn, err := ck.F32(p + "self_attn.q_norm.weight")
		if err != nil {
			return err
		}
		kn, err := ck.F32(p + "self_attn.k_norm.weight")
		if err != nil {
			return err
		}
		r := c.HeadDim / 4
		putBF16s(a[2*r:], onePlusF(qn))
		putBF16s(a[2*(r+c.HeadDim):], onePlusF(kn))
	} else {
		lp := p + "linear_attn."
		conv, err := ck.F32(lp + "conv1d.weight") // [channels][1][K]
		if err != nil {
			return err
		}
		ch, K := len(conv)/m.S.Conv, m.S.Conv
		taps := make([]float32, K*ch)
		for cc := 0; cc < ch; cc++ {
			for k := 0; k < K; k++ {
				taps[k*ch+cc] = conv[cc*K+k]
			}
		}
		putBF16s(a[l.ssmConv:], taps)
		nw, err := ck.F32(lp + "norm.weight")
		if err != nil {
			return err
		}
		putBF16s(a[l.ssmNorm:], nw)
		alog, err := ck.F32(lp + "A_log")
		if err != nil {
			return err
		}
		dt, err := ck.F32(lp + "dt_bias")
		if err != nil {
			return err
		}
		for h := range alog {
			binary.LittleEndian.PutUint32(a[l.ssmA+4*h:], math.Float32bits(-float32(math.Exp(float64(alog[h])))))
			binary.LittleEndian.PutUint32(a[l.ssmDt+4*h:], math.Float32bits(dt[h]))
		}
		wa, err := ck.F32(lp + "in_proj_a.weight")
		if err != nil {
			return err
		}
		wb, err := ck.F32(lp + "in_proj_b.weight")
		if err != nil {
			return err
		}
		f35Pack8(a[l.ssmAlpha:], wa, m.S.LinVH, D)
		f35Pack8(a[l.ssmAlpha+q8Bytes(m.S.LinVH, D):], wb, m.S.LinVH, D)
	}
	if err := ly.rms.SyncToDevice(0, ly.rms.Size()); err != nil {
		return err
	}
	return ly.aux.SyncToDevice(0, ly.aux.Size())
}

func writeWords(b *bonsaiai.Buffer, q *npuseq.Seq) (int, error) {
	w := q.Words()
	if 4*len(w) > b.Size() {
		return 0, fmt.Errorf("flmdec: a sequence of %d words in a buffer of %d bytes", len(w), b.Size())
	}
	copy(unsafe.Slice((*uint32)(unsafe.Pointer(&b.Bytes()[0])), len(w)), w)
	return len(w), b.SyncToDevice(0, 4*len(w))
}

// Pos is the positions run so far.
func (m *F35) Pos() int { return m.pos }

// Reset starts a new sequence: the recurrent states zeroed (the keys and values past the position
// are never read).
func (m *F35) Reset() {
	m.pos = 0
	m.forgetTaps(0, true)
	for _, ly := range m.lay {
		if !ly.attn {
			clear(ly.state.Bytes())
			ly.state.SyncToDevice(0, ly.state.Size())
		}
	}
}

// VocabSize is the logits' length.
func (m *F35) VocabSize() int { return m.C.VocabSize }

// Step runs token at the sequence's next position: the logits.
func (m *F35) Step(ctx context.Context, token int32) ([]float32, error) {
	if m.pos >= m.S.MaxL {
		return nil, fmt.Errorf("flmdec: position %d past the %d the caches hold", m.pos, m.S.MaxL)
	}
	t0 := time.Now()
	defer func() { m.Prof.Step += time.Since(t0) }()
	D := m.S.D
	L := m.pos + 1
	copy(m.x.Bytes()[:2*D], m.embed[int(token)*2*D:(int(token)+1)*2*D])
	if err := m.x.SyncToDevice(0, 2*D); err != nil {
		return nil, err
	}
	// the rope of the position, the attention's sequence and the RTPs for L
	r := len(m.invFreq)
	cs := make([]float32, 2*r)
	for j, f := range m.invFreq {
		s, c := math.Sincos(f * float64(m.pos))
		cs[j], cs[r+j] = float32(c), float32(s)
	}
	for _, ly := range m.lay {
		if ly.attn {
			putBF16s(ly.aux.Bytes(), cs)
			if err := ly.aux.SyncToDevice(0, 4*r); err != nil {
				return nil, err
			}
		}
	}
	var q npuseq.Seq
	m.gen.SetContext(&q, L)
	if _, err := writeWords(m.rtp, &q); err != nil {
		return nil, err
	}
	q.Reset()
	m.gen.Attention(&q, L)
	if _, err := writeWords(m.attn, &q); err != nil {
		return nil, err
	}
	tn := time.Now()
	if err := m.rtpRun.Run(ctx); err != nil {
		return nil, err
	}
	var last bonsaiai.Fence
	var err error
	tap := 0 // with a drafter: the queue stops after each tap layer, its output kept
	for i, ly := range m.lay {
		if last, err = ly.run.Submit(); err != nil {
			return nil, fmt.Errorf("flmdec: layer %d: %w", i, err)
		}
		if m.taps != nil && tap < dfNTap && i == dfTapLayers[tap] {
			if err := last.Wait(ctx); err != nil {
				return nil, err
			}
			if err := m.x.SyncFromDevice(0, 2*D); err != nil {
				return nil, err
			}
			row := m.taps.row(m.pos)[tap*D : (tap+1)*D]
			copy(unsafe.Slice((*byte)(unsafe.Pointer(&row[0])), 2*D), m.x.Bytes()[:2*D])
			tap++
		}
	}
	if err := last.Wait(ctx); err != nil {
		return nil, err
	}
	m.Prof.NPU += time.Since(tn)
	if m.window != nil {
		var f bonsaiai.Fence
		for _, r := range m.window {
			if f, err = r.Submit(); err != nil {
				return nil, err
			}
		}
		if err := f.Wait(ctx); err != nil {
			return nil, err
		}
	} else if err := m.lmRun.Run(ctx); err != nil {
		return nil, err
	}
	m.Prof.Prompt += time.Since(tn) // the layers and the head
	if err := m.lg.SyncFromDevice(0, 2*m.C.VocabSize); err != nil {
		return nil, err
	}
	out := make([]float32, m.C.VocabSize)
	vecops.BF16ToF32(out, m.lg.Bytes()[:2*m.C.VocabSize])
	if t := m.taps; t != nil { // the step's taps continue the window
		if t.hi != m.pos {
			t.lo = m.pos
		}
		t.hi = m.pos + 1
		t.lo = max(t.lo, t.hi-dfTapWindow)
	}
	m.pos++
	if m.ver != nil {
		m.ver.warm = false
	}
	return out, nil
}

// Close frees the model's buffers and runs.
func (m *F35) Close() error {
	var errs []error
	if m.dr != nil {
		m.dr.close()
		m.dr = nil
	}
	if m.ver != nil {
		m.ver.close() // before the buffers its runs bind
		m.ver = nil
	}
	for _, r := range append([]*bonsaiai.Run{m.rtpRun, m.lmRun}, m.window...) {
		if r != nil {
			errs = append(errs, r.Close())
		}
	}
	for _, ly := range m.lay {
		if ly.run != nil {
			errs = append(errs, ly.run.Close())
		}
		for _, b := range []*bonsaiai.Buffer{ly.proj, ly.rms, ly.aux, ly.state} {
			errs = append(errs, b.Close())
		}
	}
	for _, b := range append([]*bonsaiai.Buffer{m.x, m.lmW, m.lg, m.rtp, m.attn, m.linF, m.lin, m.lm}, m.swBufs...) {
		if b != nil {
			errs = append(errs, b.Close())
		}
	}
	if m.pre != nil {
		for _, r := range m.pre.runs {
			errs = append(errs, r.Close())
		}
		for _, r := range m.pre.sw {
			errs = append(errs, r.Close())
		}
		for _, b := range m.pre.bufs {
			errs = append(errs, b.Close())
		}
	}
	m.ck.Close()
	for _, p := range m.progs {
		errs = append(errs, p.Close())
	}
	return errors.Join(errs...)
}

// readImatrix reads tools/ref/imatrix.py's file: each linear's input columns' importance.
func readImatrix(path string) (map[string][]float32, error) {
	f, err := safetensors.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	out := map[string][]float32{}
	for _, n := range f.Names() {
		v, err := f.Float32(n)
		if err != nil {
			return nil, err
		}
		out[n] = v
	}
	return out, nil
}

// UseSwitches runs the head as a guest of the layer overlay's hardware context (FastFlowLM's
// qwen3_5_decode.switches, its dev kit's Qwen3_5/decode_switches: aie2p-launchlib's control-packet
// switches): a step's head is then one window, cold_layer, layer_then_lm, the head's run on the
// layer's kernel, lm_then_layer, in place of two changes of context (about 2.7 ms each). The file
// is Q35SW1: a line "Q35SW1", a line "NAME PACKET_ARG TXN_BYTES PKT_BYTES" a switch, "END", then
// each switch's instruction stream and its control packets (bound at kernel argument 3 +
// PACKET_ARG).
func (m *F35) UseSwitches(file []byte) error {
	runs, bufs, err := loadSwitches(m.dev, m.kL, file, m.x)
	m.swBufs = append(m.swBufs, bufs...)
	if err != nil {
		return err
	}
	for _, n := range []string{"cold_layer", "layer_then_lm", "lm_then_layer"} {
		if runs[n] == nil {
			return fmt.Errorf("flmdec: switches: no %s", n)
		}
	}
	guest, err := m.kL.NewRun()
	if err != nil {
		return err
	}
	guest.SetUint64(0, 3).SetBuffer(1, m.lm).SetUint32(2, uint32(m.nLM)).SetBuffer(3, m.lg).SetBuffer(4, m.lmW).SetBuffer(5, m.x)
	if err := guest.Err(); err != nil {
		return err
	}
	m.window = []*bonsaiai.Run{runs["cold_layer"], runs["layer_then_lm"], guest, runs["lm_then_layer"]}
	return nil
}

// loadSwitches makes a run of kernel k for each switch of a Q35SW1 file (UseSwitches): its
// instruction stream, its control packets at kernel argument 3 + PACKET_ARG, dummy at the others.
func loadSwitches(dev *bonsaiai.Device, k *bonsaiai.Kernel, file []byte, dummy *bonsaiai.Buffer) (map[string]*bonsaiai.Run, []*bonsaiai.Buffer, error) {
	sws, bufs, err := readSwitches(dev, file)
	if err != nil {
		return nil, bufs, err
	}
	runs := map[string]*bonsaiai.Run{}
	for name, sw := range sws {
		r, err := sw.run(k, dummy)
		if err != nil {
			return nil, bufs, err
		}
		runs[name] = r
	}
	return runs, bufs, nil
}

// f35Switch is a switch of a Q35SW1 file on the device: its instruction stream and control packets.
type f35Switch struct {
	instr, pkt *bonsaiai.Buffer
	words, arg int
}

// run is a run of kernel k of the switch (a run is submitted once at a time: a window that
// switches to a kind several times takes a run each).
func (sw *f35Switch) run(k *bonsaiai.Kernel, dummy *bonsaiai.Buffer) (*bonsaiai.Run, error) {
	r, err := k.NewRun()
	if err != nil {
		return nil, err
	}
	r.SetUint64(0, 3).SetBuffer(1, sw.instr).SetUint32(2, uint32(sw.words))
	for i := 3; i < 8; i++ { // the arguments the switch does not read: bound all the same
		r.SetBuffer(i, dummy)
	}
	r.SetBuffer(3+sw.arg, sw.pkt)
	if err := r.Err(); err != nil {
		r.Close()
		return nil, err
	}
	return r, nil
}

// readSwitches puts each switch of a Q35SW1 file on the device.
func readSwitches(dev *bonsaiai.Device, file []byte) (map[string]*f35Switch, []*bonsaiai.Buffer, error) {
	lines := bytes.SplitN(file, []byte("\n"), 32)
	if len(lines) < 3 || string(lines[0]) != "Q35SW1" {
		return nil, nil, errors.New("flmdec: not a Q35SW1 switches file")
	}
	type ent struct {
		name           string
		arg, txn, pkts int
	}
	var ents []ent
	pos := len(lines[0]) + 1
	for _, l := range lines[1:] {
		pos += len(l) + 1
		if string(l) == "END" {
			break
		}
		var e ent
		if _, err := fmt.Sscan(string(l), &e.name, &e.arg, &e.txn, &e.pkts); err != nil {
			return nil, nil, fmt.Errorf("flmdec: switches: %q: %w", l, err)
		}
		ents = append(ents, e)
	}
	sws := map[string]*f35Switch{}
	var bufs []*bonsaiai.Buffer
	for _, e := range ents {
		if pos+e.txn+e.pkts > len(file) || e.arg < 0 || 3+e.arg > 7 {
			return nil, bufs, fmt.Errorf("flmdec: switches: %s truncated or of argument %d", e.name, e.arg)
		}
		instr, err := dev.AllocBuffer(e.txn, bonsaiai.WithBufferKind(bonsaiai.BufferInstructions))
		if err != nil {
			return nil, bufs, err
		}
		bufs = append(bufs, instr)
		copy(instr.Bytes(), file[pos:pos+e.txn])
		pkt, err := dev.AllocBuffer(e.pkts)
		if err != nil {
			return nil, bufs, err
		}
		bufs = append(bufs, pkt)
		copy(pkt.Bytes(), file[pos+e.txn:pos+e.txn+e.pkts])
		if err := instr.SyncToDevice(0, e.txn); err != nil {
			return nil, bufs, err
		}
		if err := pkt.SyncToDevice(0, e.pkts); err != nil {
			return nil, bufs, err
		}
		pos += e.txn + e.pkts
		sws[e.name] = &f35Switch{instr: instr, pkt: pkt, words: e.txn / 4, arg: e.arg}
	}
	return sws, bufs, nil
}

// OpenF35 loads the export in dir with the overlays bonsaiai holds (overlay's Qwen35*): the decode
// layer, the q4_k head as its guest, the prompt's acc16 matmul with its guests in passes of rows
// tokens (0: the export's). Its programs are closed with it (Close).
func OpenF35(ctx context.Context, dev *bonsaiai.Device, dir string, rows int) (*F35, error) {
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
	fail := func(err error) (*F35, error) {
		for _, p := range progs {
			p.Close()
		}
		return nil, err
	}
	kL, err := load(overlay.Qwen35Layer)
	if err != nil {
		return fail(err)
	}
	kH, err := load(overlay.Qwen35LMHead)
	if err != nil {
		return fail(err)
	}
	kM, err := load(overlay.Qwen35MM)
	if err != nil {
		return fail(err)
	}
	kV, err := load(overlay.Qwen35Verify)
	if err != nil {
		return fail(err)
	}
	m, err := LoadF35(ctx, dev, kL, kH, dir, "", 0, "")
	if err != nil {
		return fail(err)
	}
	m.progs = progs
	if err := m.UseSwitches(overlay.Qwen35DecodeSwitches); err != nil {
		m.Close()
		return nil, err
	}
	m.VerErr = m.UseVerify(kV, overlay.Qwen35VerifySwitches)
	if dd := filepath.Join(dir, DraftDir); m.VerErr == nil && fileExists(filepath.Join(dd, "config.json")) {
		m.DraftErr = m.UseDrafter(dd)
	}
	if rows == 0 {
		e, _, _ := ReadF35Export(dir)
		rows = e.Rows
	}
	if rows > 0 {
		if err := m.UsePrompt(kM, overlay.Qwen35PromptSwitches, rows); err != nil {
			m.Close()
			return nil, err
		}
	}
	return m, nil
}

func fileExists(p string) bool {
	_, err := os.Stat(p)
	return err == nil
}
