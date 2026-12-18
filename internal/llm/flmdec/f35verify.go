package flmdec

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"time"
	"unsafe"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// The check of drafts (speculative decoding) on AMD FastFlowLM's Qwen3.5-4B verify overlay
// (overlay.Qwen35Verify, its dev kit's FLM_Xclbin/Qwen3_5/verify_switches; the engine's
// FLM_DLL/detail/qwen3_5vl_npu/qwen3_5vl_speculate_impl.hpp): one pass runs 8 rows, the next token
// and up to 7 drafts, through the 32 layers on one hardware context, the 8-row Gated DeltaNet and
// attention layers in turn (switches between them), then the 8-row q4_k head. The layers bind the
// decode's own buffers: the projections, the norms, the attention layers' keys and values (the pass
// writes the 8 rows' at the positions), the Gated DeltaNet layers' state, which the pass only reads;
// Commit folds the kept rows into it on the host from what the pass left in the layer's verify
// buffer (the arena: each row's k, decay, v and beta a head) and puts the convolution rows of the
// kept length.

// the rows' slots (8 x D bf16 each) of the verify's x: S0 and S1 carry the layers, T0..T4 keep
// layers 1, 9, 16, 23 and 28's outputs (a drafter's taps)
const (
	vS0, vS1, vT3, vT0, vT1, vT2, vT4, vSlots = 0, 1, 2, 3, 4, 5, 6, 7
)

var (
	vLayerIn  = [32]int{vS0, vS1, vT0, vS0, vS1, vS0, vS1, vS0, vS1, vS0, vT1, vS0, vS1, vS0, vS1, vS0, vS1, vT2, vS1, vS0, vS1, vS0, vT3, vS1, vT3, vS0, vS1, vS0, vS1, vT4, vS1, vS0}
	vLayerOut = [32]int{vS1, vT0, vS0, vS1, vS0, vS1, vS0, vS1, vS0, vT1, vS0, vS1, vS0, vS1, vS0, vS1, vT2, vS1, vS0, vS1, vS0, vT3, vS1, vT3, vS0, vS1, vS0, vS1, vT4, vS1, vS0, vS1}
)

// f35Verify is F35's check of drafts (UseVerify).
type f35Verify struct {
	a      f35VAux
	x      *bonsaiai.Buffer   // the rows' slots
	aux    []*bonsaiai.Buffer // a Gated DeltaNet layer's verify buffer, an attention layer's rope rows
	gdn    map[[2]int]*bonsaiai.Buffer
	attn   [2]*bonsaiai.Buffer // the attention's sequence: S0 to S1, S1 to T3
	nAttn  [2]int
	lm, y  *bonsaiai.Buffer // the head's sequence, its logits
	xb     *bonsaiai.Buffer // the head's x
	runs   []*bonsaiai.Run  // a layer's each
	lmRun  *bonsaiai.Run
	w1, w2 []*bonsaiai.Run // the layers' window (cold_draft first), the head's
	bufs   []*bonsaiai.Buffer
	k      *bonsaiai.Kernel
	sws    map[string]*f35Switch
	cold   *bonsaiai.Run // cold_draft alone (before a draft)
	warm   bool          // the array is on the drafter's overlay (a draft ran just before)
	n      int           // the rows the last check ran (0: none to commit)
	pos    int           // its first position
	rounds int           // the head's rounds of 1024 rows
	x16    []uint16
	tmp    []float64
	Prof   VerifyProf
}

// VerifyProf is where the checks' time went.
type VerifyProf struct {
	Checks, Rows, Kept   int
	Layers, Head, Host   time.Duration
	Commit, Read, Replay time.Duration
}

// UseVerify makes the check of drafts on the verify overlay's kernel k with its switches
// (overlay.Qwen35VerifySwitches): Check, CheckRow, Commit. The overlay is Qwen3.5-4B's shapes.
func (m *F35) UseVerify(k *bonsaiai.Kernel, switches []byte) error {
	s := m.S
	if s.D != 2560 || s.LinVH != 32 || s.LinV != 128 || s.LinQK != 128 || s.KVHeads != 4 || s.DH != 256 || len(m.lay) != 32 {
		return errors.New("flmdec: the verify overlay is Qwen3.5-4B's")
	}
	for i, ly := range m.lay {
		if ly.attn != (i%4 == 3) {
			return errors.New("flmdec: the verify overlay's layers are 3 Gated DeltaNet then attention")
		}
	}
	rounds := m.vocabPad / 1024
	if m.lmW.Size() < rounds*8*4*(s.D/256)*f35Q4K {
		return errors.New("flmdec: the head is not the verify head's rounds")
	}
	v := &f35Verify{a: s.vaux(), gdn: map[[2]int]*bonsaiai.Buffer{}, rounds: rounds, k: k}
	fail := func(err error) error {
		v.close()
		return err
	}
	alloc := func(n int) (*bonsaiai.Buffer, error) {
		b, err := m.dev.AllocBuffer(n)
		if err == nil {
			v.bufs = append(v.bufs, b)
		}
		return b, err
	}
	instr := func(q *npuseq.Seq) (*bonsaiai.Buffer, int, error) {
		b, n, err := instrBuffer(m.dev, q)
		if err == nil {
			v.bufs = append(v.bufs, b)
		}
		return b, n, err
	}
	LD := f35VL * s.D
	var err error
	if v.x, err = alloc(vSlots * LD * 2); err != nil {
		return fail(err)
	}
	clear(v.x.Bytes())
	if err := v.x.SyncToDevice(0, v.x.Size()); err != nil {
		return fail(err)
	}
	a, l := v.a, m.l
	rot := s.DH / 4
	ab := q8Bytes(s.LinVH, s.D)
	gdnN := 0
	v.aux = make([]*bonsaiai.Buffer, len(m.lay))
	for i, ly := range m.lay {
		src := ly.aux.Bytes()
		if ly.attn {
			b, err := alloc((f35VL*rot + 2*s.DH) * 2)
			if err != nil {
				return fail(err)
			}
			clear(b.Bytes())
			copy(b.Bytes()[f35VL*rot*2:], src[2*rot:2*rot+2*s.DH*2]) // the q and k norms
			if err := b.SyncToDevice(0, b.Size()); err != nil {
				return fail(err)
			}
			v.aux[i] = b
			continue
		}
		b, err := alloc(a.words * 2)
		if err != nil {
			return fail(err)
		}
		d := b.Bytes()
		clear(d)
		copy(d, src[:2*a.convW]) // the taps, the gated norm
		copy(d[2*a.abBias:], src[l.ssmA:l.ssmA+4*s.LinVH])
		copy(d[2*a.abBias+4*s.LinVH:], src[l.ssmDt:l.ssmDt+4*s.LinVH])
		copy(d[2*a.abAlpha:], src[l.ssmAlpha:l.ssmAlpha+ab])
		copy(d[2*a.abBeta:], src[l.ssmAlpha+ab:l.ssmAlpha+2*ab])
		if err := b.SyncToDevice(0, b.Size()); err != nil {
			return fail(err)
		}
		v.aux[i] = b
		p := [2]int{vLayerIn[i], vLayerOut[i]}
		if v.gdn[p] == nil {
			var q npuseq.Seq
			m.gen.VerifyGDN(&q, p[0]*LD, p[1]*LD)
			if v.gdn[p], gdnN, err = instr(&q); err != nil {
				return fail(err)
			}
		}
	}
	for j, io := range [2][2]int{{vS0, vS1}, {vS1, vT3}} {
		var q npuseq.Seq
		m.gen.VerifyAttention(&q, 0, io[0]*LD, io[1]*LD)
		if v.attn[j], v.nAttn[j], err = instr(&q); err != nil {
			return fail(err)
		}
	}
	var q npuseq.Seq
	m.gen.VerifyLMHead(&q, rounds)
	var nLM int
	if v.lm, nLM, err = instr(&q); err != nil {
		return fail(err)
	}
	if v.y, err = alloc(rounds * f35L8Round * 2); err != nil {
		return fail(err)
	}
	if v.xb, err = alloc(f35L8X); err != nil {
		return fail(err)
	}
	clear(v.xb.Bytes())
	newRun := func(instr *bonsaiai.Buffer, n int, bufs ...*bonsaiai.Buffer) (*bonsaiai.Run, error) {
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
	sws, bufs, err := readSwitches(m.dev, switches)
	v.bufs = append(v.bufs, bufs...)
	v.sws = sws
	if err != nil {
		return fail(err)
	}
	for _, n := range []string{"cold_draft", "draft_then_gdn", "gdn_then_attn", "attn_then_gdn", "attn_then_lm8", "lm8_then_gdn"} {
		if sws[n] == nil {
			return fail(fmt.Errorf("flmdec: verify switches: no %s", n))
		}
	}
	// a run of a switch each time a window takes it
	var swErr error
	sw := func(name string) *bonsaiai.Run {
		r, err := sws[name].run(k, v.x)
		if err != nil {
			swErr = err
			return nil
		}
		v.runs = append(v.runs, r)
		return r
	}
	v.w1 = []*bonsaiai.Run{sw("cold_draft"), sw("draft_then_gdn")}
	attn := false
	for i, ly := range m.lay {
		var r *bonsaiai.Run
		if ly.attn {
			j := 0
			if vLayerIn[i] != vS0 {
				j = 1
			}
			r, err = newRun(v.attn[j], v.nAttn[j], v.x, ly.proj, ly.rms, v.aux[i], ly.state)
		} else {
			r, err = newRun(v.gdn[[2]int{vLayerIn[i], vLayerOut[i]}], gdnN, v.x, ly.proj, ly.rms, v.aux[i], ly.state)
		}
		if err != nil {
			return fail(err)
		}
		v.runs = append(v.runs, r)
		if ly.attn != attn {
			if ly.attn {
				v.w1 = append(v.w1, sw("gdn_then_attn"))
			} else {
				v.w1 = append(v.w1, sw("attn_then_gdn"))
			}
			attn = ly.attn
		}
		v.w1 = append(v.w1, r)
	}
	v.w1 = append(v.w1, sw("attn_then_lm8"))
	if v.lmRun, err = newRun(v.lm, nLM, v.y, m.lmW, v.xb); err != nil {
		return fail(err)
	}
	v.w2 = []*bonsaiai.Run{v.lmRun, sw("lm8_then_gdn")}
	if swErr != nil {
		return fail(swErr)
	}
	v.x16 = make([]uint16, f35VL*s.D)
	m.ver = v
	return nil
}

func (v *f35Verify) close() {
	seen := map[*bonsaiai.Run]bool{}
	for _, r := range append(append(append([]*bonsaiai.Run{v.lmRun}, v.runs...), v.w1...), v.w2...) {
		if r != nil && !seen[r] {
			seen[r] = true
			r.Close()
		}
	}
	for _, b := range v.bufs {
		b.Close()
	}
}

// VerifyProf is where the checks' time went so far (zero without UseVerify).
func (m *F35) VerifyProf() VerifyProf {
	if m.ver == nil {
		return VerifyProf{}
	}
	return m.ver.Prof
}

// CanCheck reports whether a check of drafts fits at the sequence's position (the verify overlay
// loaded, 8 rows after it in the caches, the replay's chunks).
func (m *F35) CanCheck() bool { return m.ver != nil && f35VFits(m.pos, m.S.MaxL) }

// CheckRows is the most tokens a check runs (the next and 7 drafts).
func (m *F35) CheckRows() int { return f35VL }

// Check runs toks, the next token and up to 7 drafts, at the sequence's next positions in one
// pass: CheckRow's logits after each; Commit keeps a prefix. The sequence's position stays until
// Commit.
func (m *F35) Check(ctx context.Context, toks []int32) error {
	v := m.ver
	if v == nil {
		return errors.New("flmdec: no verify overlay (UseVerify)")
	}
	if len(toks) == 0 || len(toks) > f35VL {
		return fmt.Errorf("flmdec: a check of %d tokens (1 to %d)", len(toks), f35VL)
	}
	if !f35VFits(m.pos, m.S.MaxL) {
		return fmt.Errorf("flmdec: no check at position %d of %d", m.pos, m.S.MaxL)
	}
	t0 := time.Now()
	s := m.S
	D := s.D
	xb := v.x.Bytes()
	for r := 0; r < f35VL; r++ {
		t := toks[min(r, len(toks)-1)]
		copy(xb[r*2*D:(r+1)*2*D], m.embed[int(t)*2*D:(int(t)+1)*2*D])
	}
	if err := v.x.SyncToDevice(0, f35VL*D*2); err != nil {
		return err
	}
	// the rows' rope, the attention's sequence at the position
	rot := s.DH / 4
	var r0 []byte
	for i, ly := range m.lay {
		if !ly.attn {
			continue
		}
		b := v.aux[i].Bytes()
		if r0 == nil {
			h := rot / 2
			for r := 0; r < f35VL; r++ {
				for j := 0; j < h; j++ {
					sn, cs := math.Sincos(m.invFreq[j] * float64(m.pos+r))
					binary.LittleEndian.PutUint16(b[2*(r*rot+j):], bf16(float32(cs)))
					binary.LittleEndian.PutUint16(b[2*(r*rot+h+j):], bf16(float32(sn)))
				}
			}
			r0 = b[:2*f35VL*rot]
		} else {
			copy(b, r0)
		}
		if err := v.aux[i].SyncToDevice(0, 2*f35VL*rot); err != nil {
			return err
		}
	}
	LD := f35VL * D
	for j, io := range [2][2]int{{vS0, vS1}, {vS1, vT3}} {
		var q npuseq.Seq
		m.gen.VerifyAttention(&q, m.pos, io[0]*LD, io[1]*LD)
		n, err := writeWords(v.attn[j], &q)
		if err != nil {
			return err
		}
		if n != v.nAttn[j] {
			return fmt.Errorf("flmdec: the verify attention's sequence of %d words, not %d", n, v.nAttn[j])
		}
	}
	t1 := time.Now()
	w1 := v.w1
	if v.warm { // after a draft: from draft_then_gdn
		w1 = w1[1:]
	}
	v.warm = false
	if err := submitAll(ctx, w1); err != nil {
		return fmt.Errorf("flmdec: the check's layers: %w", err)
	}
	t2 := time.Now()
	if err := v.x.SyncFromDevice(vS1*LD*2, LD*2); err != nil {
		return err
	}
	v.packHead(xb[vS1*LD*2:(vS1+1)*LD*2], len(toks), m.x.Bytes()[2*D:4*D], D)
	if err := v.xb.SyncToDevice(0, v.xb.Size()); err != nil {
		return err
	}
	t3 := time.Now()
	if err := submitAll(ctx, v.w2); err != nil {
		return fmt.Errorf("flmdec: the check's head: %w", err)
	}
	if err := v.y.SyncFromDevice(0, v.y.Size()); err != nil {
		return err
	}
	t4 := time.Now()
	v.n, v.pos = len(toks), m.pos
	v.Prof.Checks++
	v.Prof.Rows += len(toks)
	v.Prof.Host += t1.Sub(t0) + t3.Sub(t2)
	v.Prof.Layers += t2.Sub(t1)
	v.Prof.Head += t4.Sub(t3)
	return nil
}

func submitAll(ctx context.Context, runs []*bonsaiai.Run) error {
	var f bonsaiai.Fence
	var err error
	for _, r := range runs {
		if f, err = r.Submit(); err != nil {
			return err
		}
	}
	return f.Wait(ctx)
}

// CheckRow is the logits after row i of the last check.
func (m *F35) CheckRow(i int) []float32 {
	v := m.ver
	out := make([]float32, m.C.VocabSize)
	y := unsafe.Slice((*uint16)(unsafe.Pointer(&v.y.Bytes()[0])), v.y.Size()/2)
	for row := range out {
		out[row] = bf16Float(y[(row/8)*64+i*8+row%8])
	}
	return out
}

// Commit keeps the first n rows of the last check: the sequence moves on by n; the attention
// layers' rows past them are zeroed, the Gated DeltaNet layers' states folded over them.
func (m *F35) Commit(n int) error {
	v := m.ver
	if v == nil || v.n == 0 || v.pos != m.pos {
		return errors.New("flmdec: no check to commit")
	}
	if n < 1 || n > v.n {
		return fmt.Errorf("flmdec: %d rows kept of a check of %d", n, v.n)
	}
	t0 := time.Now()
	s, a := m.S, v.a
	if n < f35VL {
		if err := m.clearRows(m.pos+n, m.pos+f35VL); err != nil {
			return err
		}
	}
	var lins []int
	for i, ly := range m.lay {
		if !ly.attn {
			lins = append(lins, i)
		}
	}
	if err := m.commitTaps(m.pos, n); err != nil {
		return err
	}
	t1 := time.Now()
	errs := make([]error, len(lins))
	var wg sync.WaitGroup
	for j, i := range lins {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ly := m.lay[i]
			if err := v.aux[i].SyncFromDevice(2*a.convOut, 2*(a.words-a.convOut)); err != nil {
				errs[j] = err
				return
			}
			errs[j] = ly.state.SyncFromDevice(0, ly.state.Size())
		}()
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		return err
	}
	t2 := time.Now()
	type item struct{ layer, head int }
	work := make(chan item, len(lins)*(s.LinVH+1))
	for _, i := range lins {
		for h := 0; h <= s.LinVH; h++ {
			work <- item{i, h}
		}
	}
	close(work)
	for range runtime.GOMAXPROCS(0) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sc := make([]float32, 128*128+2*128)
			for it := range work {
				aux, st := v.aux[it.layer].Bytes(), m.lay[it.layer].state.Bytes()
				if it.head == s.LinVH { // the convolution rows of the kept length
					o := 2 * (a.convOut + (n-1)*(2*s.LinKH*s.LinQK+s.LinVH*s.LinV))
					copy(st[:2*a.conv], aux[o:o+2*a.conv])
					continue
				}
				arena := unsafe.Slice((*uint16)(unsafe.Pointer(&aux[2*(a.arena+it.head*f35VL*a.block)])), n*a.block)
				S := unsafe.Slice((*float32)(unsafe.Pointer(&st[2*a.sOff+it.head*128*128*4])), 128*128)
				foldHead(S, arena, n, a.block, sc)
			}
		}()
	}
	wg.Wait()
	t3 := time.Now()
	for j, i := range lins {
		ly := m.lay[i]
		errs[j] = ly.state.SyncToDevice(0, 2*(a.sOff+a.sWords))
	}
	if err := errors.Join(errs...); err != nil {
		return err
	}
	m.pos += n
	v.n = 0
	v.Prof.Kept += n
	v.Prof.Read += t2.Sub(t1)
	v.Prof.Replay += t3.Sub(t2)
	v.Prof.Commit += time.Since(t0)
	return nil
}

// Discard drops the last check: the sequence stays where it was, and the attention layers' rows
// the check wrote are zeroed (as Commit zeroes those past the rows it keeps: the verify
// attention reads whole chunks of rows).
func (m *F35) Discard() error {
	v := m.ver
	if v == nil || v.n == 0 || v.pos != m.pos {
		return errors.New("flmdec: no check to discard")
	}
	v.n = 0
	return m.clearRows(m.pos, m.pos+f35VL)
}

// clearRows zeroes the attention layers' keys and values of positions from to to, on the device.
func (m *F35) clearRows(from, to int) error {
	s := m.S
	dk := s.KVHeads * s.DH * 2 // bytes of a key row
	vOff := s.MaxL * dk
	from, to = from*dk, min(to, s.MaxL)*dk
	for _, ly := range m.lay {
		if !ly.attn {
			continue
		}
		kb := ly.state.Bytes()
		clear(kb[from:to])
		clear(kb[vOff+from : vOff+to])
		if err := ly.state.SyncToDevice(from, to-from); err != nil {
			return err
		}
		if err := ly.state.SyncToDevice(vOff+from, to-from); err != nil {
			return err
		}
	}
	return nil
}

// foldHead is gdn_replay's fold_head: a head's state S ([k 128][v 128] f32) over n rows of the
// arena (k bf16 | alpha f32 | v bf16 | beta f32 | q, a block of `block` elements), in place; sc is
// scratch of 128 x 128 + 256 floats.
func foldHead(S []float32, arena []uint16, n, block int, sc []float32) {
	const DK, DV, TS = 128, 128, 130
	u := sc[128*128 : 128*128+DV]
	w := sc[128*128+DV : 128*128+2*DV]
	if havePackAVX512 {
		var zero [DK]uint16
		// u = the state's rows by the first k (a row's alpha 1, its k 0: the state as it is)
		foldTokAVX512(&S[0], &zero[0], &arena[0], &u[0], &w[0], 1)
		copy(u, w)
		for t := 0; t < n; t++ {
			blk := arena[t*block:]
			vv := blk[TS:]
			alpha := math.Float32frombits(uint32(blk[DK]) | uint32(blk[DK+1])<<16)
			beta := math.Float32frombits(uint32(vv[DV]) | uint32(vv[DV+1])<<16)
			for j := 0; j < DV; j++ {
				u[j] = beta * (bf16Float(vv[j]) - alpha*u[j])
			}
			kn := &blk[0]
			if t+1 < n {
				kn = &arena[(t+1)*block]
			}
			foldTokAVX512(&S[0], &blk[0], kn, &u[0], &w[0], alpha)
			copy(u, w)
		}
		return
	}
	clear(u)
	k0 := arena[:DK]
	for i := 0; i < DK; i++ {
		kk := bf16Float(k0[i])
		R := S[i*DV : (i+1)*DV]
		for j, x := range R {
			u[j] += x * kk
		}
	}
	for t := 0; t < n; t++ {
		blk := arena[t*block:]
		vv := blk[TS:]
		alpha := math.Float32frombits(uint32(blk[DK]) | uint32(blk[DK+1])<<16)
		beta := math.Float32frombits(uint32(vv[DV]) | uint32(vv[DV+1])<<16)
		for j := 0; j < DV; j++ {
			u[j] = beta * (bf16Float(vv[j]) - alpha*u[j])
		}
		if t+1 < n {
			nb := arena[(t+1)*block:]
			clear(w)
			for i := 0; i < DK; i++ {
				kk, kn := bf16Float(blk[i]), bf16Float(nb[i])
				Sr := S[i*DV : (i+1)*DV]
				for j := range Sr {
					x := alpha*Sr[j] + kk*u[j]
					Sr[j] = x
					w[j] += x * kn
				}
			}
			copy(u, w)
		} else {
			for i := 0; i < DK; i++ {
				kk := bf16Float(blk[i])
				Sr := S[i*DV : (i+1)*DV]
				for j := range Sr {
					Sr[j] = alpha*Sr[j] + kk*u[j]
				}
			}
		}
	}
}

// packHead is lm8::pack: rows (T of 8, bf16) final-normed with nw (bf16) into the head's x, the
// rows past T zero: each value as a bfp16 pair (hi, lo = the rest), then per 256 values and row the
// 8 sums of 32 decoded values as a pair as well.
func (v *f35Verify) packHead(rows []byte, T int, nw []byte, D int) {
	x := v.x16
	clear(x)
	for t := 0; t < T; t++ {
		var ss float32
		r := rows[t*2*D:]
		for i := 0; i < D; i++ {
			f := bf16Float(binary.LittleEndian.Uint16(r[2*i:]))
			ss += f * f
		}
		dr := float32(1 / math.Sqrt(float64(ss/float32(D)+1e-6)))
		for i := 0; i < D; i++ {
			f := bf16Float(binary.LittleEndian.Uint16(r[2*i:]))
			w := bf16Float(binary.LittleEndian.Uint16(nw[2*i:]))
			x[t*D+i] = bf16(f * w * dr)
		}
	}
	if len(v.tmp) < f35VL*D {
		v.tmp = make([]float64, f35VL*D)
	}
	xe := v.tmp[:f35VL*D]
	out := v.xb.Bytes()
	var b [8]uint16
	var dh, dl [8]float32
	for kt := 0; kt < D/8; kt++ {
		for t := 0; t < f35VL; t++ {
			src := x[t*D+8*kt : t*D+8*kt+8]
			hi := out[kt*72+t*9:]
			lo := out[f35L8XT+kt*72+t*9:]
			bfpEnc8(hi, src)
			bfpDec8(dh[:], hi)
			for i := range 8 {
				b[i] = bf16(bf16Float(src[i]) - dh[i])
			}
			bfpEnc8(lo, b[:])
			bfpDec8(dl[:], lo)
			for i := range 8 {
				xe[t*D+8*kt+i] = float64(dh[i]) + float64(dl[i])
			}
		}
	}
	for blk := 0; blk < D/256; blk++ {
		for t := 0; t < f35VL; t++ {
			var sum [8]float64
			for g := range 8 {
				for k := range 32 {
					sum[g] += xe[t*D+blk*256+g*32+k]
				}
			}
			hi := out[2*f35L8XT+blk*72+t*9:]
			lo := out[2*f35L8XT+f35L8XST+blk*72+t*9:]
			for i := range 8 {
				b[i] = bf16(float32(sum[i]))
			}
			bfpEnc8(hi, b[:])
			bfpDec8(dh[:], hi)
			for i := range 8 {
				b[i] = bf16(float32(sum[i] - float64(dh[i])))
			}
			bfpEnc8(lo, b[:])
		}
	}
}

// bfpEnc8 is lm8's bfp_enc8: 8 bf16 values as their largest exponent and 8 int8 mantissas.
func bfpEnc8(out []byte, v []uint16) {
	var ex [8]int
	mx := 0
	for i := range 8 {
		ex[i] = int(v[i]>>7) & 0xFF
		mx = max(mx, ex[i])
	}
	out[0] = byte(mx)
	for i := range 8 {
		mag := int32(uint32(v[i])&0x7F) << 16
		if ex[i] != 0 {
			mag |= 0x800000
		}
		sg := mag
		if v[i]&0x8000 != 0 {
			sg = -mag
		}
		sh := min(17+mx-ex[i], 31)
		q := sg >> sh
		rem := sg - int32(uint32(q)<<sh)
		half := int32(1) << (sh - 1)
		if rem > half || (rem == half && q&1 != 0) {
			q++
		}
		q = min(q, 127)
		out[1+i] = byte(int8(q))
	}
}

// bfpDec8 is lm8's bfp_dec8.
func bfpDec8(d []float32, b []byte) {
	for i := range 8 {
		d[i] = float32(math.Ldexp(float64(int8(b[1+i])), int(b[0])-133))
	}
}
