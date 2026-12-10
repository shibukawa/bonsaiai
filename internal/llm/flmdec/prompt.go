package flmdec

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/f32"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen4"
	"github.com/shibukawa/bonsaiai/internal/sgemm"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// A prompt's pass on the prefill overlay, as AMD FastFlowLM's qwen4_moe engine splits it
// (qwen4_moe_prefill.cpp, qwen4_moe_forward.cpp): every large product of a layer is a run of the
// dequantizing product over the pass's T rows at once (the two gated residuals' down and up, the
// token mixer's in and out projections, the shared expert's gate | up and down, the routed
// experts' gate | up and down: 10 runs a layer), reading the decode overlay's own weight units; the
// rest is the host's, a row a token (the norms, the gates and injections, the n-gram block, the
// Gated DeltaNet's recurrence and the attention through the ChunkState, the router, the experts'
// combine). The last token's final mixer and LM head are the decode overlay's (Step's).

// promptRows is the tokens of a pass at most (Options.PrefillRows' default).
const promptRows = 256

// The host's parts go a row at a time, a row's work together: its streams (32 KB) and what is made
// of them stay in the core's cache from the block's output added to them to the bf16 row the NPU
// reads, and nothing a pass makes of every row is kept in float32 between the NPU's runs but the
// streams themselves. A pass's time on the host is memory traffic before arithmetic (1024 tokens:
// the streams are 33 MB, a layer read and wrote some 900 MB with an array a step).

// preLay is the places of a pass's rows in the prefill runner's two buffers. A product reads one
// and writes the other, so a run's stages follow each other without the host: A holds what the
// host writes (x: the normed streams, the gate's silu rows, a mixer's output, the token mixer's
// output, the experts' rows) and the MoE's results (the shared expert's down, the experts' down
// over their rows), B the products' outputs the host or the next stage reads.
type preLay struct {
	cov, exRows           int   // the rows a product of a pass computes at most, and the experts' rows
	X, Lo2, Mx, O, SD, EX Place // in A
	Lo, G, Yin, R, SH, EH Place // in B
	aBytes, bBytes        int
}

// dqDin is the in-features a product of k reads (whole tiles).
func dqDin(k int) int { return (k + dqKTile - 1) / dqKTile * dqKTile }

// dqPitch is the bf16 values a row of round r's output takes (its passes' columns).
func dqPitch(r *Round, glu bool) int {
	if glu {
		return (r.U/4 + 7) / 8 * 256
	}
	return ((r.U+3)/4 + 7) / 8 * 512
}

// newPreLay places a pass of at most T rows.
func newPreLay(c *qwen4.Config, l *Layout, T int) (preLay, error) {
	N, D, I := c.HCCount, c.HiddenSize, c.MoEIntermediate
	switch {
	case l.HcdA.K != N*D || l.HcdF.K != N*D || N*D%dqKTile != 0 || D%dqKTile != 0 || l.Out.K%dqKTile != 0 || I%dqKTile != 0:
		return preLay{}, fmt.Errorf("flmdec: the streams' %d, the hidden %d, the token mixer's %d or the experts' %d values are not whole tiles of %d", N*D, D, l.Out.K, I, dqKTile)
	case l.HcdA.N != l.HcuA.K || l.HcdF.N != l.HcuF.K || dqPitch(l.HcuA, false) < N*D || dqPitch(l.HcuF, false) < N*D:
		return preLay{}, fmt.Errorf("flmdec: the gated residuals' rounds do not follow each other")
	case dqPitch(l.SHGU, true) != dqDin(l.SHD.K) || l.SHGU.N != 2*l.SHD.K || dqPitch(l.SHD, false) < D || dqPitch(l.Out, false) < D:
		return preLay{}, fmt.Errorf("flmdec: the shared expert's down does not read its gate | up's rows")
	}
	y := preLay{cov: (T + 511) / 512 * 512}
	// each expert's own rows padded to what a job computes (under 64 more, 192 for one of over 320)
	y.exRows = Top*T + 64*min(c.NumExperts, Top*T) + 128*(Top*T/321+1)
	place := func(arg uint32, end *int, rows, values int) Place {
		p := Place{arg, *end}
		*end += (2*rows*values + 4095) &^ 4095
		return p
	}
	y.X = place(0, &y.aBytes, y.cov, N*D)
	y.Lo2 = place(0, &y.aBytes, y.cov, dqDin(l.HcuA.K))
	y.Mx = place(0, &y.aBytes, y.cov, D)
	y.O = place(0, &y.aBytes, y.cov, l.Out.K)
	y.SD = place(0, &y.aBytes, y.cov, dqPitch(l.SHD, false))
	y.EX = place(0, &y.aBytes, y.exRows, D)
	y.Lo = place(1, &y.bBytes, y.cov, dqPitch(l.HcdA, false))
	y.G = place(1, &y.bBytes, y.cov, dqPitch(l.HcuA, false))
	y.Yin = place(1, &y.bBytes, y.cov, max(dqPitch(l.InG, false), dqPitch(l.InA, false)))
	y.R = place(1, &y.bBytes, y.cov, dqPitch(l.Out, false))
	y.SH = place(1, &y.bBytes, y.cov, dqPitch(l.SHGU, true))
	y.EH = place(1, &y.bBytes, y.exRows, I)
	return y, nil
}

// pass is what a pass of a prompt has of its own: its runner on the prefill overlay (its two
// buffers), its arrays, and in a chain of passes (PromptChain) its place: the pass of the tokens
// before, and which of its own stages that read and write the sequence's state are over.
type pass struct {
	m       *Model
	pre     *Prefill
	scratch map[string][]float32 // the pass's arrays by role (sc)
	prev    *pass
	done    []chan struct{} // by layer its State's part over; then the n-gram block's, the n-gram rows'
	closed  []bool
}

// after waits until the pass before is past its stage i (a layer's State's part, or past the
// layers the n-gram block's and the n-gram rows'): this pass's reads the state it left.
func (ps *pass) after(ctx context.Context, i int) error {
	if ps.prev != nil {
		t0 := time.Now()
		select {
		case <-ps.prev.done[i]:
		case <-ctx.Done():
		}
		ps.m.part("prompt wait: the pass before", t0)
	}
	return ctx.Err()
}

// over says this pass's stage i is over (once).
func (ps *pass) over(i int) {
	if !ps.closed[i] {
		ps.closed[i] = true
		close(ps.done[i])
	}
}

// u16s is b's bf16 values in place (the device buffers are page aligned).
func u16s(b []byte, n int) []uint16 { return unsafe.Slice((*uint16)(unsafe.Pointer(&b[0])), n) }

// rowsOf is the runner's buffer from place pl on.
func (ps *pass) rowsOf(pl Place) []byte {
	if pl.Arg == 1 {
		return ps.pre.B.Bytes()[pl.Off:]
	}
	return ps.pre.A.Bytes()[pl.Off:]
}

// readRows is the n bytes the device wrote at pl, the host's to read.
func (ps *pass) readRows(pl Place, n int) []byte {
	b := ps.rowsOf(pl)[:n]
	flushBytes(b)
	return b
}

// putRows writes x (T rows of K) at pl as bf16 rows of din (zeros past K), the device's to read.
func (ps *pass) putRows(pl Place, x []float32, T, K, din int) {
	b := ps.rowsOf(pl)
	parallelRows(T, 0, func(t int, _ []float32) {
		row := u16s(b[2*t*din:], din)
		PackBF16(row[:K], x[t*K:(t+1)*K])
		clear(row[K:])
	})
	flushBytes(b[:2*T*din])
}

// getRows reads T rows' first N values of the rows of pitch bf16 the device wrote at pl (into into
// where it holds them).
func (ps *pass) getRows(pl Place, T, pitch, N int, into []float32) []float32 {
	b := ps.readRows(pl, 2*T*pitch)
	y := into
	if cap(y) < T*N {
		y = make([]float32, T*N)
	}
	y = y[:T*N]
	parallelRows(T, 0, func(t int, _ []float32) {
		vecops.BF16ToF32(y[t*N:(t+1)*N], b[2*t*pitch:])
	})
	return y
}

// sc is a pass's array of n floats by its role (kept between layers and passes, not zeroed).
func (ps *pass) sc(role string, n int) []float32 {
	if ps.scratch == nil {
		ps.scratch = map[string][]float32{}
	}
	b := ps.scratch[role]
	if cap(b) < n {
		b = make([]float32, n)
		ps.scratch[role] = b
	}
	return b[:n]
}

// product runs round r of the layer's buffer w on the T rows at x (bf16 rows of the round's
// in-features in whole tiles, flushed): the outputs' rows at y, pitch bf16 each. The rows past T
// that the product computes with them are what the buffers held, and not read.
func (ps *pass) product(ctx context.Context, r *Round, w *bonsaiai.Buffer, T int, x, y Place, glu bool) (pitch int, err error) {
	act := ActNone
	if glu {
		act = ActGLU
	}
	pitch = dqPitch(r, glu)
	t0 := time.Now()
	if err := ps.pre.Product(ctx, w, r.DQ(0), uint32(T), uint32(pitch), uint32(dqDin(r.K)), act, x, y); err != nil {
		return 0, fmt.Errorf("flmdec: the product %d x %d: %w", r.N, r.K, err)
	}
	if profOn {
		ps.m.part(fmt.Sprintf("npu prompt %d x %d", r.N, r.K), t0)
	}
	return pitch, nil
}

// groupRMSRows is groupRMS on the vector unit (the sum of squares in float32).
func groupRMSRows(dst, x, w []float32, N int, eps float32) {
	D := len(x) / N
	for s := 0; s < N; s++ {
		v := x[s*D : (s+1)*D]
		r := float32(1 / math.Sqrt(float64(Dot(v, v))/float64(D)+float64(eps)))
		mulScale(dst[s*D:(s+1)*D], v, w[s*D:(s+1)*D], r)
	}
}

// linearRows is a ChunkState's LinearChunk on the device's rows as they are, for a State that
// keeps them in bf16 itself (the IRON model's): y T rows of pitch bf16 (the projection's row first
// in each), the output's T rows of bf16 into out.
type linearRows interface {
	LinearRows(i int, y []byte, pitch, T, pos int, out []byte) error
}

// attendInto is a ChunkState's AttendChunk into the caller's array (out: T rows of heads hd), for
// a State that would make one of its own a call.
type attendInto interface {
	AttendInto(i int, q, k, v, iq, ik []float32, T, pos int, out []float32) error
}

// pending is a block's output not yet added to the streams: the gated residual after it adds each
// row's as it norms the row (normRows).
type pending struct {
	w   []float32                     // T rows of the N injection weights
	row func(t int, o, tmp []float32) // row t's output into o (D values; tmp D more of its own)
}

// add adds row t's output to its streams r.
func (p *pending) add(t int, r, o, tmp []float32, N, D int) {
	p.row(t, o, tmp)
	for s := 0; s < N; s++ {
		f32.Axpy(r[s*D:(s+1)*D], p.w[t*N+s], o)
	}
}

// normRows is a gated residual's first part on T rows of the streams: the block's output before
// it added (pend, or nil), the streams normed and written as the gate's down's x.
func (ps *pass) normRows(res []float32, T int, norm []float32, pend *pending) {
	m := ps.m
	c := m.C
	N, D := c.HCCount, c.HiddenSize
	ND := N * D
	eps := float32(c.NormEps)
	t0 := time.Now()
	xa := ps.rowsOf(m.lay.X)
	parallelRows(T, ND+2*D, func(t int, buf []float32) {
		r := res[t*ND : (t+1)*ND]
		if pend != nil {
			pend.add(t, r, buf[ND:ND+D], buf[ND+D:], N, D)
		}
		xn := buf[:ND]
		groupRMSRows(xn, r, norm, N, eps)
		PackBF16(u16s(xa[2*t*ND:], ND), xn)
	})
	flushBytes(xa[:2*T*ND])
	m.part("prompt norm", t0)
}

// gateRows is the rest of the gated residual normRows began: the NPU's gate (down, silu on the
// host, up), each row's mix = mean_s sigmoid(gate_s) xn_s written as the next product's x (and
// into f, T rows of D, where given), and with inj its injection weights (T of N). The streams are
// normed again for it, a row at a time: cheaper than an array of them kept from normRows.
func (ps *pass) gateRows(ctx context.Context, res []float32, T int, norm []float32, inj [][]float32, down, up *Round, w *bonsaiai.Buffer, f []float32) (injW []float32, err error) {
	m := ps.m
	c, lay := m.C, &m.lay
	N, D := c.HCCount, c.HiddenSize
	ND := N * D
	eps := float32(c.NormEps)
	pl, err := ps.product(ctx, down, w, T, lay.X, lay.Lo, false)
	if err != nil {
		return nil, err
	}
	t0 := time.Now()
	K, din := up.K, dqDin(up.K)
	lb, la := ps.readRows(lay.Lo, 2*T*pl), ps.rowsOf(lay.Lo2)
	parallelRows(T, 0, func(t int, _ []float32) {
		row := u16s(la[2*t*din:], din)
		SiLUBits(row[:K], u16s(lb[2*t*pl:], K))
		clear(row[K:])
	})
	flushBytes(la[:2*T*din])
	m.part("prompt silu", t0)
	pitch, err := ps.product(ctx, up, w, T, lay.Lo2, lay.G, false)
	if err != nil {
		return nil, err
	}
	t0 = time.Now()
	yb, xm := ps.readRows(lay.G, 2*T*pitch), ps.rowsOf(lay.Mx)
	if inj != nil {
		injW = make([]float32, T*N)
	}
	r := 1 / float32(N)
	parallelRows(T, 2*ND+D, func(t int, buf []float32) {
		g, x, mx := buf[:ND], buf[ND:2*ND], buf[2*ND:]
		groupRMSRows(x, res[t*ND:(t+1)*ND], norm, N, eps)
		SigmoidBF16(g, u16s(yb[2*t*pitch:], ND))
		clear(mx)
		for s := 0; s < N; s++ {
			mulAdd(mx, g[s*D:(s+1)*D], x[s*D:(s+1)*D])
		}
		for j := range mx {
			mx[j] *= r
		}
		for s := range inj {
			injW[t*N+s] = 2 * sigmoid(Dot(inj[s], x))
		}
		PackBF16(u16s(xm[2*t*D:], D), mx)
		if f != nil {
			copy(f[t*D:(t+1)*D], mx)
		}
	})
	flushBytes(xm[:2*T*D])
	m.part("prompt gate", t0)
	return injW, nil
}

// pleRows adds the n-gram block to T rows of the streams (pleHost.apply's, the products as
// matrix products on the host).
func (ps *pass) pleRows(res, e []float32, T, pos int, cs ChunkState) error {
	m := ps.m
	c, h := m.C, m.ple
	N, D, P := c.HCCount, c.HiddenSize, c.PLEEmbedDim
	ND := N * D
	eps := float32(c.NormEps)
	key, val := ps.sc("ple key", T*ND), ps.sc("ple val", T*D)
	clear(key)
	clear(val)
	sgemm.MulAdd(T, ND, P, sgemm.A{Data: e, Stride: P}, sgemm.Transposed{Data: h.key, Stride: P, N: ND}, key, ND, 0)
	sgemm.MulAdd(T, D, P, sgemm.A{Data: e, Stride: P}, sgemm.Transposed{Data: h.val, Stride: P, N: D}, val, D, 0)
	gv, normed := ps.sc("ple gv", T*ND), ps.sc("ple normed", T*ND)
	parallelRows(T, ND, func(t int, q []float32) {
		k := key[t*ND : (t+1)*ND]
		groupRMS(k, k, h.normKey, N, eps)
		groupRMS(q, res[t*ND:(t+1)*ND], h.normQ, N, eps)
		for s := 0; s < N; s++ {
			v := float64(dot(k[s*D:(s+1)*D], q[s*D:(s+1)*D])) / math.Sqrt(float64(D))
			sg := math.Sqrt(math.Max(math.Abs(v), 1e-6))
			if v < 0 {
				sg = -sg
			}
			g := float32(1 / (1 + math.Exp(-sg)))
			for j := 0; j < D; j++ {
				gv[(t*N+s)*D+j] = g * val[t*D+j]
			}
		}
		groupRMS(normed[t*ND:(t+1)*ND], gv[t*ND:(t+1)*ND], h.normC, N, eps)
	})
	prev, err := cs.PLEPrev(normed, T, pos)
	if err != nil {
		return err
	}
	T0 := len(prev) / ND
	row := func(t int) []float32 { // the convolution's row of token t of the pass (below 0: before it)
		if t < 0 {
			return prev[(T0+t)*ND : (T0+t+1)*ND]
		}
		return normed[t*ND : (t+1)*ND]
	}
	parallelRows(T, ND, func(t int, acc []float32) {
		clear(acc)
		for j := 0; j < h.K; j++ {
			r := row(t - (h.K-1-j)*h.dil)
			for ch := range acc {
				acc[ch] += h.conv[ch*h.K+j] * r[ch]
			}
		}
		f32.SiLU(acc, acc)
		o := res[t*ND : (t+1)*ND]
		for ch := range acc {
			o[ch] += gv[t*ND+ch] + acc[ch]
		}
	})
	return nil
}

// moeRows is a layer's MoE of T rows f (T of D, their bf16 rows at the mixer's place): the router
// and its top experts on the host, then one run of the overlay: the shared expert's gate | up and
// down, the routed experts' gate | up and down (each expert's rows together, padded to what a job
// computes). The rows' outputs are left on the device: pending's combine reads them a row at a time.
func (ps *pass) moeRows(ctx context.Context, ly *layer, f []float32, T int) (*pending, error) {
	m := ps.m
	c, p, lay := m.C, ps.pre, &m.lay
	D, E, I := c.HiddenSize, c.NumExperts, c.MoEIntermediate
	t0 := time.Now()
	logits := ps.sc("router", T*E)
	clear(logits)
	mulRows(T, E, D, f, sgemm.Matrix{Data: ly.router, Stride: E, N: E}, logits)
	ids := make([]int32, T*Top)
	wts := make([]float32, T*Top)
	sg := make([]float32, T)
	parallelRows(T, 0, func(t int, _ []float32) {
		lg := logits[t*E : (t+1)*E]
		var top [Top]int
		var used [4]uint64 // by expert: chosen already
		for k := range top {
			best := -1
			for e, v := range lg {
				if used[e>>6]>>(e&63)&1 == 0 && (best < 0 || v > lg[best]) {
					best = e
				}
			}
			top[k] = best
			used[best>>6] |= 1 << (best & 63)
		}
		var sum float64
		var w [Top]float64
		for k, e := range top {
			w[k] = math.Exp(float64(lg[e] - lg[top[0]]))
			sum += w[k]
		}
		for k, e := range top {
			ids[t*Top+k], wts[t*Top+k] = int32(e), float32(w[k]/sum)
		}
		sg[t] = sigmoid(dot(ly.shGate, f[t*D:(t+1)*D]))
	})
	t0 = m.part("prompt route", t0)
	// the routed experts: each one's rows from row0, the rows a job computes
	cnt := make([]int, E)
	for _, e := range ids {
		cnt[e]++
	}
	row0 := make([]int, E+1)
	for e, n := range cnt {
		row0[e+1] = row0[e]
		if n > 0 {
			row0[e+1] += DQRows(n)
		}
	}
	if row0[E] > lay.exRows {
		return nil, fmt.Errorf("flmdec: %d rows of the experts past the prefill buffers' %d", row0[E], lay.exRows)
	}
	slot := make([]int32, T*Top)
	next := append([]int(nil), row0[:E]...)
	for i, e := range ids {
		slot[i] = int32(next[e])
		next[e]++
	}
	// a token's row (the mixer wrote it in bf16) to its 8 experts' rows
	xm, xe := ps.rowsOf(lay.Mx), ps.rowsOf(lay.EX)
	parallelRows(T, 0, func(t int, _ []float32) {
		row := xm[2*t*D : 2*(t+1)*D]
		for k := 0; k < Top; k++ {
			copy(xe[2*int(slot[t*Top+k])*D:], row)
		}
	})
	pSH, pSD := dqPitch(m.L.SHGU, true), dqPitch(m.L.SHD, false)
	shared := []DQStage{
		{Y: lay.SH.Arg, X: lay.Mx.Arg, W: 2, Din: uint32(D), Fmt: FmtQ8, Act: ActGLU, Jobs: []DQJob{
			{Rows: uint32(T), XOff: lay.Mx.Off / 2, YOff: lay.SH.Off / 2, YPitch: uint32(pSH), W: m.L.SHGU.DQ(0)}}},
		{Y: lay.SD.Arg, X: lay.SH.Arg, W: 2, Din: uint32(pSH), Fmt: FmtQ8, Act: ActNone, Jobs: []DQJob{
			{Rows: uint32(T), XOff: lay.SH.Off / 2, YOff: lay.SD.Off / 2, YPitch: uint32(pSD), W: m.L.SHD.DQ(0)}}},
	}
	guB, dnB := 2*GUHalf, 2*DNHalf
	// the rows past an expert's own are what the buffer held: computed, and not read
	flushRows := func() {
		parallelRows(E, 0, func(e int, _ []float32) {
			if cnt[e] > 0 {
				flushBytes(xe[2*row0[e]*D : 2*(row0[e]+cnt[e])*D])
			}
		})
	}
	flushRows()
	// One run for the layer, also where two passes take turns on the NPU (PromptChain): in runs
	// of some experts each, so that the other pass's short products came between, a pass of 512
	// tokens was slower (the NPU is what the two wait for, and each run switches again).
	gu := DQStage{Y: lay.EH.Arg, X: lay.EX.Arg, W: 3, Din: uint32(D), Fmt: FmtQ4K, Act: ActGLU}
	dn := DQStage{Y: lay.EX.Arg, X: lay.EH.Arg, W: 4, Din: uint32(I), Fmt: FmtQ4K, Act: ActNone}
	for e, n := range cnt {
		if n == 0 {
			continue
		}
		gu.Jobs = append(gu.Jobs, DQJob{Row: uint32(row0[e]), Rows: uint32(n), Groups: 16, XOff: lay.EX.Off / 2, YOff: lay.EH.Off / 2, YPitch: uint32(I),
			W: DQWeights{Fmt: FmtQ4K, Base: ly.guOff + e*guB, GateUp: true}})
		dn.Jobs = append(dn.Jobs, DQJob{Row: uint32(row0[e]), Rows: uint32(n), Groups: 32, XOff: lay.EH.Off / 2, YOff: lay.EX.Off / 2, YPitch: uint32(D),
			W: DQWeights{Fmt: FmtQ4K, Base: ly.dnOff + e*dnB, GUnits: 4}})
	}
	run := DQRun{Switch: SwitchBlocks, Stages: append(shared, gu, dn)}
	t0 = m.part("prompt experts x", t0)
	if err := p.RunStages(ctx, &run, ly.buf, ly.gu, ly.dn); err != nil {
		return nil, fmt.Errorf("flmdec: the shared expert and the experts: %w", err)
	}
	m.part("npu prompt moe", t0)
	flushRows()
	sdb := ps.readRows(lay.SD, 2*T*pSD)
	return &pending{row: func(t int, o, tmp []float32) {
		clear(o)
		vecops.BF16ToF32(tmp, sdb[2*t*pSD:])
		f32.Axpy(o, sg[t], tmp)
		for k := 0; k < Top; k++ {
			vecops.BF16ToF32(tmp, xe[2*int(slot[t*Top+k])*D:])
			f32.Axpy(o, wts[t*Top+k], tmp)
		}
	}}, nil
}

// PromptAt runs tokens at the positions from pos in one pass on the prefill overlay (at most
// PromptRows of them) and returns the logits after the last.
func (m *Model) PromptAt(ctx context.Context, tokens []int32, pos int) ([]float32, error) {
	return m.PromptChain(ctx, tokens, pos, []int{len(tokens)})
}

// PromptChain runs tokens at the positions from pos in passes of sizes tokens each (at most
// PromptPasses passes of at most PromptRows), all at once, each a stage behind the one before, and
// returns the logits after the last token.
//
// A pass alone leaves the NPU idle while the host computes (the recurrence, the attention, the
// norms) and the host idle while the NPU runs (the experts above all): about half its time each.
// Two passes fill each other's waits. What orders them is the sequence's state alone: a pass runs
// a layer's State's part (and the n-gram block's, the n-gram rows') once the pass before has run
// its own. The State's parts of different layers so run at the same time (ChunkState).
func (m *Model) PromptChain(ctx context.Context, tokens []int32, pos int, sizes []int) ([]float32, error) {
	cs, ok := m.State.(ChunkState)
	total := 0
	for _, n := range sizes {
		if n <= 0 || n > m.preRows {
			return nil, fmt.Errorf("flmdec: a pass of %d tokens (at most %d)", n, m.preRows)
		}
		total += n
	}
	switch {
	case len(m.passes) == 0:
		return nil, fmt.Errorf("flmdec: no prefill overlay (Options.Prefill)")
	case !ok:
		return nil, fmt.Errorf("flmdec: the State takes no pass of several tokens")
	case len(sizes) == 0 || len(sizes) > len(m.passes) || total != len(tokens):
		return nil, fmt.Errorf("flmdec: %d passes of %d tokens for %d (at most %d passes)", len(sizes), total, len(tokens), len(m.passes))
	}
	tStep := time.Now()
	defer func() { m.Prof.Prompt += time.Since(tStep) }()
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stages := len(m.layers) + 2
	errs := make([]error, len(sizes))
	var wg sync.WaitGroup
	var prev *pass
	off := 0
	for j, n := range sizes {
		ps := m.passes[j]
		ps.prev, ps.done, ps.closed = prev, make([]chan struct{}, stages), make([]bool, stages)
		for i := range ps.done {
			ps.done[i] = make(chan struct{})
		}
		wg.Add(1)
		go func(j int, toks []int32, at int) {
			defer wg.Done()
			defer func() { // whatever happened, the pass after is not left waiting
				for i := range ps.done {
					ps.over(i)
				}
			}()
			if err := ps.run(ctx, cs, toks, at, j == len(sizes)-1); err != nil {
				errs[j] = err
				cancel()
			}
		}(j, tokens[off:off+n], pos+off)
		prev, off = ps, off+n
	}
	wg.Wait()
	for _, ps := range m.passes {
		ps.prev = nil
		if profOn && ps.pre.Waited > 0 {
			m.part("prompt wait: the NPU's turn", time.Now().Add(-ps.pre.Waited))
			ps.pre.Waited = 0
		}
	}
	for _, err := range errs {
		if err != nil && !errors.Is(err, context.Canceled) {
			return nil, err
		}
	}
	if err := errors.Join(errs...); err != nil {
		return nil, err
	}
	// the last token's final mixer and LM head: the decode overlay's
	t0 := time.Now()
	head, _, err := m.mix(ctx, m.head.norm, nil, m.L.Head[0], m.L.Head[1], m.head.addr)
	if err != nil {
		return nil, err
	}
	logits, err := m.dense(ctx, m.L.LM, m.lmAddr, head)
	if err != nil {
		return nil, err
	}
	if err := m.E.End(ctx); err != nil {
		return nil, err
	}
	m.part("prompt head", t0)
	return logits, nil
}

// run is the pass's layers on tokens at the positions from pos; the last pass of a chain leaves
// its last token's streams the model's (for the final mixer and the LM head).
func (ps *pass) run(ctx context.Context, cs ChunkState, tokens []int32, pos int, last bool) error {
	m := ps.m
	T := len(tokens)
	tStep := time.Now()
	c, lay := m.C, &m.lay
	N, D := c.HCCount, c.HiddenSize
	ND := N * D
	L := len(m.layers)
	res := ps.sc("res", T*ND)
	parallelRows(T, 0, func(t int, _ []float32) {
		row := m.embed[int(tokens[t])*D*2 : (int(tokens[t])+1)*D*2]
		r := res[t*ND : (t+1)*ND]
		vecops.BF16ToF32(r[:D], row)
		for s := 1; s < N; s++ {
			copy(r[s*D:(s+1)*D], r[:D])
		}
	})
	ngram := make([]float32, T*c.PLEEmbedDim)
	if err := ps.after(ctx, L+1); err != nil {
		return err
	}
	if err := cs.NGramRows(ngram, tokens, pos); err != nil {
		return err
	}
	ps.over(L + 1)
	m.part("prompt embed, ngram", tStep)
	pleLayer := c.PLELayerIDs[0] - 1
	var pend *pending // the block's output before, not yet in the streams
	for i, ly := range m.layers {
		if i == pleLayer {
			t0 := time.Now()
			if pend != nil {
				parallelRows(T, 2*D, func(t int, buf []float32) { pend.add(t, res[t*ND:(t+1)*ND], buf[:D], buf[D:], N, D) })
				pend = nil
			}
			if err := ps.after(ctx, L); err != nil {
				return err
			}
			if err := ps.pleRows(res, ngram, T, pos, cs); err != nil {
				return err
			}
			ps.over(L)
			m.part("prompt ple", t0)
		}
		ps.normRows(res, T, ly.attnNorm, pend)
		inj, err := ps.gateRows(ctx, res, T, ly.attnNorm, ly.attnInj, m.L.HcdA, m.L.HcuA, ly.buf, nil)
		if err != nil {
			return fmt.Errorf("flmdec: layer %d mixer: %w", i, err)
		}
		// the token mixer: the mixed rows' projection, the State's part (after the pass before's),
		// its output the out projection's x
		K := m.L.Out.K
		in := m.L.InA
		if ly.linear {
			in = m.L.InG
		}
		pitch, err := ps.product(ctx, in, ly.buf, T, lay.Mx, lay.Yin, false)
		if err != nil {
			return err
		}
		if err := ps.after(ctx, i); err != nil {
			return err
		}
		t0 := time.Now()
		if lr, ok := cs.(linearRows); ok && ly.linear {
			// the projection's rows and the recurrence's output stay bf16, the device's to the State's
			xo := ps.rowsOf(lay.O)[:2*T*K]
			if err := lr.LinearRows(i, ps.readRows(lay.Yin, 2*T*pitch), pitch, T, pos, xo); err != nil {
				return err
			}
			flushBytes(xo)
			m.part("prompt gdn", t0)
		} else if ly.linear {
			o, err := cs.LinearChunk(i, ps.getRows(lay.Yin, T, pitch, in.N, ps.sc("yin", T*in.N)), T, pos)
			if err != nil {
				return err
			}
			ps.putRows(lay.O, o, T, K, K)
			m.part("prompt gdn", t0)
		} else {
			n := in.N
			y := ps.getRows(lay.Yin, T, pitch, n, ps.sc("yin", T*n))
			H, G, hd := c.NumHeads, c.NumKVHeads, c.HeadDim
			iqn, ikn := c.IndexerHeads*c.IndexerHeadDim, c.IndexerHeadDim
			q, k, v := ps.sc("q", T*H*hd), ps.sc("k", T*G*hd), ps.sc("v", T*G*hd)
			gate, iq, ik := ps.sc("g", T*H*hd), ps.sc("iq", T*iqn), ps.sc("ik", T*ikn)
			parallelRows(T, 0, func(t int, _ []float32) {
				ly.attn.splitInto(y[t*n:(t+1)*n], pos+t, q[t*H*hd:(t+1)*H*hd], k[t*G*hd:(t+1)*G*hd], v[t*G*hd:(t+1)*G*hd],
					gate[t*H*hd:(t+1)*H*hd], iq[t*iqn:(t+1)*iqn], ik[t*ikn:(t+1)*ikn])
			})
			var o []float32
			if ai, ok := cs.(attendInto); ok {
				o = ps.sc("o", T*H*hd)
				err = ai.AttendInto(i, q, k, v, iq, ik, T, pos, o)
			} else {
				o, err = cs.AttendChunk(i, q, k, v, iq, ik, T, pos)
			}
			if err != nil {
				return err
			}
			// each head's output by its gate, as the out projection's x
			xo := ps.rowsOf(lay.O)
			parallelRows(T, 0, func(t int, _ []float32) {
				g, ot := gate[t*H*hd:(t+1)*H*hd], o[t*H*hd:(t+1)*H*hd]
				f32.Sigmoid(g, g)
				mulScale(ot, ot, g, 1)
				row := u16s(xo[2*t*K:], K)
				PackBF16(row[:H*hd], ot)
				clear(row[H*hd:])
			})
			flushBytes(xo[:2*T*K])
			m.part("prompt attention", t0)
		}
		ps.over(i)
		pitch, err = ps.product(ctx, m.L.Out, ly.buf, T, lay.O, lay.R, false)
		if err != nil {
			return err
		}
		rb := ps.readRows(lay.R, 2*T*pitch)
		pend = &pending{w: inj, row: func(t int, o, _ []float32) { vecops.BF16ToF32(o, rb[2*t*pitch:]) }}
		// the MoE
		ps.normRows(res, T, ly.mlpNorm, pend)
		f := ps.sc("f", T*D)
		inj2, err := ps.gateRows(ctx, res, T, ly.mlpNorm, ly.mlpInj, m.L.HcdF, m.L.HcuF, ly.buf, f)
		if err != nil {
			return err
		}
		if pend, err = ps.moeRows(ctx, ly, f, T); err != nil {
			return fmt.Errorf("flmdec: layer %d moe: %w", i, err)
		}
		pend.w = inj2
	}
	if last { // the other rows' streams are read by nothing after the last layer
		row := res[(T-1)*ND:]
		if pend != nil {
			pend.add(T-1, row, make([]float32, D), make([]float32, D), N, D)
		}
		copy(m.res, row)
	}
	return nil
}

// routerOf is a layer's router from its buffer's units (MoE.WriteRouter's bf16 rows, an expert a
// row), as the product of a pass's rows reads it: hidden rows of experts values (the experts'
// rows as columns, which sgemm packs by copying: packing the transpose took 0.5 ms a layer, more
// than the product itself for a pass of a few tokens).
func routerOf(lb []byte, off, E, D int) []float32 {
	r := make([]float32, D*E)
	for e := 0; e < E; e++ {
		u := lb[off+e*Unit:]
		for k := 0; k < D; k++ {
			r[k*E+e] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(u[2*k:])) << 16)
		}
	}
	return r
}

// mulRows adds a b to c (a m rows of k, b k x n, c m rows of n) over the CPUs by rows. sgemm
// splits a product's columns or, from 24 rows a goroutine, its rows: the router's of a pass under
// 480 tokens (256 experts: 16 panels of columns) ran on one core, 4 ms a layer at 256 tokens.
func mulRows(m, n, k int, a []float32, b sgemm.Source, c []float32) {
	workers := runtime.NumCPU()
	per := ((m+workers-1)/workers + sgemm.MR - 1) / sgemm.MR * sgemm.MR
	if m >= 2*sgemm.MR*workers || m < 8*sgemm.MR { // sgemm's own split, or too few rows to pack b for each
		sgemm.MulAdd(m, n, k, sgemm.A{Data: a, Stride: k}, b, c, n, 0)
		return
	}
	var wg sync.WaitGroup
	for i := 0; i < m; i += per {
		wg.Add(1)
		go func(i, rows int) {
			defer wg.Done()
			sgemm.MulAdd(rows, n, k, sgemm.A{Data: a[i*k:], Stride: k}, b, c[i*n:], n, 1)
		}(i, min(per, m-i))
	}
	wg.Wait()
}

// parallelRows runs f on the rows 0 to T - 1 over the CPUs, each goroutine with an array of n
// floats of its own (nil for 0): the rows handed out a few at a time from a counter.
func parallelRows(T, n int, f func(t int, buf []float32)) {
	workers := min(runtime.NumCPU(), T)
	grain := max(1, T/(8*workers))
	var next atomic.Int64
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var buf []float32
			if n > 0 {
				buf = make([]float32, n)
			}
			for {
				t1 := int(next.Add(int64(grain)))
				t0 := t1 - grain
				if t0 >= T {
					return
				}
				for t := t0; t < min(t1, T); t++ {
					f(t, buf)
				}
			}
		}()
	}
	wg.Wait()
}
