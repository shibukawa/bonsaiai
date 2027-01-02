package flmdec

import (
	"context"
	"fmt"
	"math"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/f32"
	"github.com/shibukawa/bonsaiai/internal/llm/nemotronh"
	"github.com/shibukawa/bonsaiai/internal/sgemm"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// NH's prompt passes on Qwen4's prefill overlay (as Qwen4's, prompt.go): every product of a layer
// over the pass's T rows at once, reading the decode overlay's weight units in place (the dense
// rounds, the shared expert's Sub, the experts' tables: their groups of 64 rows the prefill's),
// in-features padded to 512 by streaming a column block more (ExtraCB: x is zero there). A mixture
// is two runs: the shared expert's up and the experts' up, then (relu² on the host) their downs.
// The host does the rest a row at a time (the norms, the routing, the Mamba-2 convolution and scan
// a head at a time over the rows, the attention); the last row's head is the decode overlay's.

// nhPromptRows is a pass's tokens at most.
const nhPromptRows = 1024

type nhPrompt struct {
	pre    *Prefill
	rows   int // a pass's tokens at most
	exRows int
	// places: A the host's writes (x of the products), B the products' outputs
	X, O, EX, H, EH Place
	Y, SD, EU, ED   Place
}

// nhPitch is the bf16 values of a row of a product of U units of 16 rows (its passes' columns).
func nhPitch(U int) int { return ((U+3)/4 + 7) / 8 * 512 }

// DQ is the Sub's weights for the prefill overlay, in-features din.
func (s *Sub) DQ(din int) DQWeights {
	return DQWeights{Fmt: FmtQ8, Base: s.WOff, U: uint32(s.U), S: 1, NC: uint32(s.NC), NB: uint32(s.NB), G: uint32(s.G),
		WCh: s.WCh, Reps: 1, Ch: uint32(s.Ch), ExtraCB: uint32(din/256 - s.NC)}
}

func roundDQ(r *Round, din int) DQWeights {
	w := r.DQ(0)
	w.ExtraCB = uint32(din/256 - r.NC)
	return w
}

// NHPromptPasses is the passes a prompt runs at once (each its own runner and buffers, about
// 0.66 GB): a pass leaves the NPU idle while the host computes and the host idle while the NPU
// runs; two fill each other's waits.
var NHPromptPasses = 2

// UsePrompt runs prompts in passes of up to rows tokens on the prefill overlay's kernel k
// (overlay.Qwen4Prefill's; rows 0: nhPromptRows), NHPromptPasses of them at once.
func (m *NHModel) UsePrompt(dev *bonsaiai.Device, k *bonsaiai.Kernel, rows int) error {
	if rows <= 0 {
		rows = nhPromptRows
	}
	turn := make(chan struct{}, 1)
	for i := 0; i < NHPromptPasses; i++ {
		p, err := m.newPrompt(dev, k, rows)
		if err != nil {
			return err
		}
		p.pre.turn = turn
		m.pps = append(m.pps, p)
	}
	for _, ly := range m.layers {
		if r := ly.router; r != nil {
			D := len(r.W) / len(r.bias)
			r.Wt = make([]float32, len(r.W))
			for e := range r.bias {
				for j := 0; j < D; j++ {
					r.Wt[j*len(r.bias)+e] = r.W[e*D+j]
				}
			}
		}
	}
	return nil
}

// newPrompt is a pass's runner and its places.
func (m *NHModel) newPrompt(dev *bonsaiai.Device, k *bonsaiai.Kernel, rows int) (*nhPrompt, error) {
	l, c := m.L, m.L.C
	cov := (rows + 511) / 512 * 512
	E, K := c.NumExperts, c.TopK
	p := &nhPrompt{rows: rows, exRows: K*rows + 192*min(E, K*rows) + 64*(K*rows/512+1)}
	var a, b int
	place := func(arg uint32, end *int, n, values int) Place {
		pl := Place{arg, *end}
		*end += (2*n*values + 4095) &^ 4095
		return pl
	}
	yw := max(nhPitch(l.MIn.U), nhPitch(l.MOut.U), nhPitch(l.SHU.U))
	if l.AQKV != nil {
		yw = max(yw, nhPitch(l.AQKV.U), nhPitch(l.AO.U))
	}
	p.X = place(0, &a, cov, dqDin(l.KD))
	p.O = place(0, &a, cov, dqDin(max(l.Inner, c.NumHeads*c.HeadDim)))
	p.H = place(0, &a, cov, dqDin(l.KSF))
	p.EX = place(0, &a, p.exRows, dqDin(l.KD))
	p.EH = place(0, &a, p.exRows, dqDin(l.KFF))
	p.Y = place(1, &b, cov, yw)
	p.SD = place(1, &b, cov, nhPitch(l.SHD.U))
	p.EU = place(1, &b, p.exRows, nhExPitch(l.UpPairs))
	p.ED = place(1, &b, p.exRows, nhExPitch(l.D/64))
	var err error
	if p.pre, err = NewPrefillAB(dev, k, a, b); err != nil {
		return nil, err
	}
	return p, nil
}

// nhExPitch is an expert's product's y pitch: its groups in passes of 8.
func nhExPitch(groups int) int { return (groups + 7) / 8 * 512 }

// Prompt runs tokens at the next positions: the last one's logits. On the prefill overlay in
// passes (UsePrompt), else (and a token alone) as decode steps.
func (m *NHModel) Prompt(ctx context.Context, tokens []int32) ([]float32, error) {
	if len(m.pps) == 0 || len(tokens) < 2 {
		var lg []float32
		var err error
		for _, t := range tokens {
			if lg, err = m.Step(ctx, t); err != nil {
				return nil, err
			}
		}
		return lg, nil
	}
	if m.E != nil {
		if err := m.E.End(ctx); err != nil {
			return nil, err
		}
	}
	rows := m.pps[0].rows
	n := (len(tokens) + rows - 1) / rows
	L := len(m.layers)
	// pass k: runner k % R (free once pass k - R is over), each layer's state part after pass
	// k - 1's (done[k][i])
	done := make([][]chan struct{}, n)
	for k := range done {
		done[k] = make([]chan struct{}, L)
		for i := range done[k] {
			done[k][i] = make(chan struct{})
		}
	}
	over := make([]chan struct{}, n)
	errs := make([]error, n)
	var lg []float32
	pos := m.pos
	for k := 0; k < n; k++ {
		over[k] = make(chan struct{})
		go func(k int) {
			defer close(over[k])
			toks := tokens[k*rows : min(len(tokens), (k+1)*rows)]
			ch := nhChain{done: done[k]}
			if k > 0 {
				ch.prev = done[k-1]
			}
			defer ch.closeAll()
			if k >= len(m.pps) {
				<-over[k-len(m.pps)]
				if errs[k-len(m.pps)] != nil {
					errs[k] = errs[k-len(m.pps)]
					return
				}
			}
			var err error
			out, err := m.promptPass(ctx, m.pps[k%len(m.pps)], toks, pos+k*rows, &ch, k == n-1)
			if errs[k] = err; k == n-1 {
				lg = out
			}
		}(k)
	}
	for k := range over {
		<-over[k]
	}
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	m.pos = pos + len(tokens)
	return lg, nil
}

// nhChain orders a pass's layers' states after the pass before's; a check's pass keeps its
// Mamba-2 layers' in_proj rows (keep, by layer) and every row's logits (rows).
type nhChain struct {
	prev, done []chan struct{}
	closed     int
	keep       [][]float32
	rows       [][]float32
}

func (c *nhChain) wait(i int) {
	if c.prev != nil {
		<-c.prev[i]
	}
}

// over says the pass is past layer i's state (and every one before it).
func (c *nhChain) over(i int) {
	for ; c.closed <= i; c.closed++ {
		close(c.done[c.closed])
	}
}

func (c *nhChain) closeAll() { c.over(len(c.done) - 1) }

// PromptRows is a prompt call's tokens at most.
func (m *NHModel) PromptRows() int {
	if len(m.pps) > 0 {
		return m.pps[0].rows
	}
	return 256
}

func (p *nhPrompt) at(pl Place) []byte {
	if pl.Arg == 1 {
		return p.pre.B.Bytes()[pl.Off:]
	}
	return p.pre.A.Bytes()[pl.Off:]
}

// putRows writes x (T rows of K) at pl as bf16 rows of din (zeros past K), flushed.
func (p *nhPrompt) putRows(pl Place, x []float32, T, K, din int) {
	b := p.at(pl)
	parallelRows(T, 0, func(t int, _ []float32) {
		row := u16s(b[2*t*din:], din)
		PackBF16(row[:K], x[t*K:(t+1)*K])
		clear(row[K:])
	})
	flushBytes(b[:2*T*din])
}

// getRows reads T rows' first N values of pitch at pl.
func (p *nhPrompt) getRows(pl Place, T, pitch, N int) []float32 {
	b := p.at(pl)[:2*T*pitch]
	flushBytes(b)
	y := make([]float32, T*N)
	parallelRows(T, 0, func(t int, _ []float32) { vecops.BF16ToF32(y[t*N:(t+1)*N], b[2*t*pitch:]) })
	return y
}

// product runs round r (weights w) on the T rows at X: their outputs (N each).
func (m *NHModel) product(ctx context.Context, p *nhPrompt, r *Round, w *bonsaiai.Buffer, x []float32, T, K int, at Place) ([]float32, error) {
	din := dqDin(r.K)
	p.putRows(at, x, T, K, din)
	pitch := nhPitch(r.U)
	t0 := time.Now()
	if err := p.pre.Product(ctx, w, roundDQ(r, din), uint32(T), uint32(pitch), uint32(din), ActNone, at, p.Y); err != nil {
		return nil, fmt.Errorf("flmdec: the product %d x %d: %w", r.N, r.K, err)
	}
	m.part(fmt.Sprintf("npu prompt %d x %d", r.N, r.K), t0)
	return p.getRows(p.Y, T, pitch, r.N), nil
}

// productQ4 runs Q4_K product q (weights w) on the T rows x (K of each) at at: their outputs.
func (m *NHModel) productQ4(ctx context.Context, p *nhPrompt, q *Q4R, w *bonsaiai.Buffer, x []float32, T, K int, at Place) ([]float32, error) {
	din := dqDin(q.K)
	p.putRows(at, x, T, K, din)
	pitch := nhExPitch(q.Groups)
	t0 := time.Now()
	st := DQStage{Y: p.Y.Arg, X: at.Arg, W: 2, Din: uint32(din), Fmt: FmtQ4K, Act: ActNone, Jobs: []DQJob{
		{Rows: uint32(T), Groups: uint32(q.Groups), XOff: at.Off / 2, YOff: p.Y.Off / 2, YPitch: uint32(pitch), W: q.DQ(din)}}}
	if err := p.pre.RunStages(ctx, &DQRun{Switch: SwitchBlocks, Stages: []DQStage{st}}, w); err != nil {
		return nil, fmt.Errorf("flmdec: the Q4_K product %d x %d: %w", q.N, q.K, err)
	}
	m.part(fmt.Sprintf("npu prompt q4 %d x %d", q.N, q.K), t0)
	return p.getRows(p.Y, T, pitch, q.N), nil
}

// promptPass runs one pass of tokens at positions from pos on runner p, its layers' states
// after the pass before's (ch); the last pass's logits.
func (m *NHModel) promptPass(ctx context.Context, p *nhPrompt, tokens []int32, pos int, ch *nhChain, last bool) ([]float32, error) {
	l, c := m.L, m.L.C
	T, D := len(tokens), l.D
	t0 := time.Now()
	x := make([]float32, T*D)
	for t, tok := range tokens {
		if err := m.embed(tok, x[t*D:(t+1)*D]); err != nil {
			return nil, err
		}
	}
	xn := make([]float32, T*D)
	eps := float32(c.NormEps)
	for i, ly := range m.layers {
		parallelRows(T, 0, func(t int, _ []float32) { nhRMSNorm(xn[t*D:(t+1)*D], x[t*D:(t+1)*D], ly.norm, eps) })
		t0 = m.part("prompt norms", t0)
		var out []float32
		var err error
		switch ly.kind {
		case nemotronh.Mamba:
			var in []float32
			if l.MInQ != nil {
				in, err = m.productQ4(ctx, p, l.MInQ, ly.buf, xn, T, D, p.X)
			} else {
				in, err = m.product(ctx, p, l.MIn, ly.buf, xn, T, D, p.X)
			}
			if err != nil {
				return nil, err
			}
			t0 = m.part("prompt mamba in", t0)
			ch.wait(i)
			t0 = m.part("prompt wait", t0)
			if ch.keep != nil {
				ch.keep[i] = in // a check's: its rows replayed where fewer are kept (Commit)
			}
			y := ly.mamba.rows(in, T)
			ch.over(i)
			t0 = m.part("prompt mamba host", t0)
			if out, err = m.product(ctx, p, l.MOut, ly.buf, y, T, l.Inner, p.O); err != nil {
				return nil, err
			}
			t0 = m.part("prompt mamba out", t0)
		case nemotronh.Attention:
			var qkv []float32
			if qkv, err = m.product(ctx, p, l.AQKV, ly.buf, xn, T, D, p.X); err != nil {
				return nil, err
			}
			t0 = m.part("prompt attn qkv", t0)
			ch.wait(i)
			t0 = m.part("prompt wait", t0)
			o := ly.attn.rows(qkv, T, pos)
			ch.over(i)
			t0 = m.part("prompt attn host", t0)
			HD := c.NumHeads * c.HeadDim
			if out, err = m.product(ctx, p, l.AO, ly.buf, o, T, HD, p.O); err != nil {
				return nil, err
			}
			t0 = m.part("prompt attn o", t0)
		case nemotronh.MoELayer:
			ch.over(i) // no state
			if out, err = m.moeRows(ctx, p, ly, xn, T); err != nil {
				return nil, err
			}
			t0 = time.Now()
		}
		parallelRows(T, 0, func(t int, _ []float32) {
			f32.Axpy(x[t*D:(t+1)*D], 1, out[t*D:(t+1)*D])
		})
		t0 = m.part("prompt residual", t0)
		_ = i
	}
	if !last {
		return nil, nil
	}
	if ch.rows != nil {
		// a check: every row's logits (the head on the decode overlay, a row at a time)
		for t := 0; t < T; t++ {
			nhRMSNorm(m.xn[:D], x[t*D:(t+1)*D], m.outNorm, eps)
			lg, err := m.Dense(-1, "lm", m.xn)
			if err != nil {
				return nil, err
			}
			ch.rows[t] = lg[:c.VocabSize]
		}
		if err := m.E.End(ctx); err != nil {
			return nil, err
		}
		m.part("prompt head", t0)
		return ch.rows[T-1], nil
	}
	lastRow := x[(T-1)*D : T*D]
	nhRMSNorm(m.xn[:D], lastRow, m.outNorm, eps)
	lg, err := m.Dense(-1, "lm", m.xn)
	if err != nil {
		return nil, err
	}
	if err := m.E.End(ctx); err != nil {
		return nil, err
	}
	m.part("prompt head", t0)
	return lg[:c.VocabSize], nil
}

// moeRows is a mixture over the pass's rows xn: its output rows.
func (m *NHModel) moeRows(ctx context.Context, p *nhPrompt, ly *nhLayer, xn []float32, T int) ([]float32, error) {
	l, c := m.L, m.L.C
	D, E, K := l.D, c.NumExperts, c.TopK
	t0 := time.Now()
	r := ly.router
	logits := make([]float32, T*E)
	mulRows(T, E, D, xn, sgemm.Matrix{Data: r.Wt, Stride: E, N: E}, logits)
	ids := make([]int, T*K)
	wts := make([]float32, T*K)
	parallelRows(T, 0, func(t int, _ []float32) {
		id, w := r.pick(logits[t*E : (t+1)*E])
		copy(ids[t*K:], id)
		copy(wts[t*K:], w)
	})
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
	if row0[E] > p.exRows {
		return nil, fmt.Errorf("flmdec: %d rows of the experts past the prompt buffers' %d", row0[E], p.exRows)
	}
	slot := make([]int, T*K)
	next := append([]int(nil), row0[:E]...)
	for i, e := range ids {
		slot[i] = next[e]
		next[e]++
	}
	t0 = m.part("prompt route", t0)
	dinD, dinF, dinS := dqDin(l.KD), dqDin(l.KFF), dqDin(l.KSF)
	// x: the normed rows (for the shared expert) and each expert's rows
	p.putRows(p.X, xn, T, D, dinD)
	xa, xe := p.at(p.X), p.at(p.EX)
	parallelRows(T, 0, func(t int, _ []float32) {
		for k := 0; k < K; k++ {
			copy(xe[2*slot[t*K+k]*dinD:2*(slot[t*K+k]+1)*dinD], xa[2*t*dinD:])
		}
	})
	flushExperts := func(b []byte, din int) {
		parallelRows(E, 0, func(e int, _ []float32) {
			if cnt[e] > 0 {
				flushBytes(b[2*row0[e]*din : 2*(row0[e]+cnt[e])*din])
			}
		})
	}
	flushExperts(xe, dinD)
	pU, pD := nhExPitch(l.UpPairs), nhExPitch(l.D/64)
	pSU, pSD := nhPitch(l.SHU.U), nhPitch(l.SHD.U)
	up := DQStage{Y: p.EU.Arg, X: p.EX.Arg, W: 3, Din: uint32(dinD), Fmt: FmtQ4K, Act: ActNone}
	dn := DQStage{Y: p.ED.Arg, X: p.EH.Arg, W: 4, Din: uint32(dinF), Fmt: FmtQ4K, Act: ActNone}
	for e, n := range cnt {
		if n == 0 {
			continue
		}
		up.Jobs = append(up.Jobs, DQJob{Row: uint32(row0[e]), Rows: uint32(n), Groups: uint32(l.UpPairs), XOff: p.EX.Off / 2, YOff: p.EU.Off / 2,
			YPitch: uint32(pU), W: DQWeights{Fmt: FmtQ4K, Base: e * l.UpE, GUnits: uint32(2 * l.KD / 256), ExtraCB: uint32(dinD/256 - l.KD/256)}})
		dn.Jobs = append(dn.Jobs, DQJob{Row: uint32(row0[e]), Rows: uint32(n), Groups: uint32(l.D / 64), XOff: p.EH.Off / 2, YOff: p.ED.Off / 2,
			YPitch: uint32(pD), W: DQWeights{Fmt: FmtQ4K, Base: e * l.DnE, GUnits: uint32(2 * l.KFF / 256), ExtraCB: uint32(dinF/256 - l.KFF/256)}})
	}
	shU := DQStage{Y: p.Y.Arg, X: p.X.Arg, W: 2, Din: uint32(dinD), Fmt: FmtQ8, Act: ActNone, Jobs: []DQJob{
		{Rows: uint32(T), XOff: p.X.Off / 2, YOff: p.Y.Off / 2, YPitch: uint32(pSU), W: l.SHU.DQ(dinD)}}}
	shD := DQStage{Y: p.SD.Arg, X: p.H.Arg, W: 2, Din: uint32(dinS), Fmt: FmtQ8, Act: ActNone, Jobs: []DQJob{
		{Rows: uint32(T), XOff: p.H.Off / 2, YOff: p.SD.Off / 2, YPitch: uint32(pSD), W: l.SHD.DQ(dinS)}}}
	if l.SHUQ != nil {
		shU.Fmt, shU.Jobs[0].Groups, shU.Jobs[0].W = FmtQ4K, uint32(l.SHUQ.Groups), l.SHUQ.DQ(dinD)
		shD.Fmt, shD.Jobs[0].Groups, shD.Jobs[0].W = FmtQ4K, uint32(l.SHDQ.Groups), l.SHDQ.DQ(dinS)
	}
	t0 = m.part("prompt experts x", t0)
	if err := p.pre.RunStages(ctx, &DQRun{Switch: SwitchBlocks, Stages: []DQStage{shU, up}}, ly.buf, ly.up, ly.dn); err != nil {
		return nil, fmt.Errorf("flmdec: the experts' up: %w", err)
	}
	t0 = m.part("npu prompt moe up", t0)
	// relu² of the shared expert's rows and the experts' rows, as the downs' x
	sh := p.getRows(p.Y, T, pSU, l.SF)
	relu2(sh, sh)
	p.putRows(p.H, sh, T, l.SF, dinS)
	eu, eh := p.at(p.EU), p.at(p.EH)
	flushExperts(eu, pU)
	parallelRows(T*K, 2*dinF, func(i int, buf []float32) {
		s := slot[i]
		v := buf[:l.FF]
		vecops.BF16ToF32(v, eu[2*s*pU:])
		relu2(v, v)
		row := u16s(eh[2*s*dinF:], dinF)
		PackBF16(row[:l.FF], v)
		clear(row[l.FF:])
	})
	flushExperts(eh, dinF)
	t0 = m.part("prompt relu2", t0)
	if err := p.pre.RunStages(ctx, &DQRun{Switch: SwitchBlocks, Stages: []DQStage{shD, dn}}, ly.buf, ly.up, ly.dn); err != nil {
		return nil, fmt.Errorf("flmdec: the experts' down: %w", err)
	}
	t0 = m.part("npu prompt moe down", t0)
	out := p.getRows(p.SD, T, pSD, D)
	ed := p.at(p.ED)
	flushExperts(ed, pD)
	parallelRows(T, D, func(t int, buf []float32) {
		o := out[t*D : (t+1)*D]
		for k := 0; k < K; k++ {
			vecops.BF16ToF32(buf, ed[2*slot[t*K+k]*pD:])
			f32.Axpy(o, wts[t*K+k], buf)
		}
	})
	m.part("prompt experts sum", t0)
	return out, nil
}

// rows runs T tokens' in_proj rows (in: T x InProj): the normed, gated y rows (T x Inner).
func (mb *nhMamba) rows(in []float32, T int) []float32 {
	c := mb.c
	inner, cd, Kc, ip := NHInner(c), NHConvDim(c), c.ConvKernel, NHInProj(c)
	H, P, N := c.MambaHeads, c.MambaHeadDim, c.StateSize
	xc := make([]float32, T*cd)
	// the convolution, a row at a time: tap k of row t reads row t - (Kc-1) + k, the window's
	// before the pass
	src := func(r int) []float32 {
		if r < 0 {
			return mb.win[(r+Kc-1)*cd : (r+Kc)*cd]
		}
		return in[r*ip+inner : r*ip+inner+cd]
	}
	parallelRows(T, 0, func(t int, _ []float32) {
		o := xc[t*cd : (t+1)*cd]
		copy(o, mb.convB)
		for k := 0; k < Kc; k++ {
			r := src(t - (Kc - 1) + k)
			for ch := range o {
				o[ch] += mb.conv[ch*Kc+k] * r[ch]
			}
		}
	})
	// the window after the pass: the last Kc-1 rows (those of the window's still before them)
	nw := make([]float32, len(mb.win))
	for k := 0; k < Kc-1; k++ {
		copy(nw[k*cd:(k+1)*cd], src(T-(Kc-1)+k))
	}
	copy(mb.win, nw)
	parallelRows(T, 0, func(t int, _ []float32) { f32.SiLU(xc[t*cd:(t+1)*cd], xc[t*cd:(t+1)*cd]) })
	y := make([]float32, T*inner)
	per := H / c.NGroups
	// a head's step and decay by row, then the scan by (head, 8 of its rows) over the rows
	dt, dA := make([]float32, T*H), make([]float32, T*H)
	parallelRows(T, 0, func(t int, _ []float32) {
		for h := 0; h < H; h++ {
			d := softplus(in[t*ip+inner+cd+h] + mb.dtB[h])
			dt[t*H+h], dA[t*H+h] = d, float32(math.Exp(float64(d*mb.A[h])))
		}
	})
	const pb = 8
	parallelRows(H*P/pb, 0, func(i int, _ []float32) {
		h, p0 := i/(P/pb), i%(P/pb)*pb
		g := h / per
		for t := 0; t < T; t++ {
			d, a := dt[t*H+h], dA[t*H+h]
			row := xc[t*cd:]
			Bg, Cg := row[inner+g*N:inner+(g+1)*N], row[inner+c.NGroups*N+g*N:inner+c.NGroups*N+(g+1)*N]
			for p := p0; p < p0+pb; p++ {
				xv := row[h*P+p]
				S := mb.S[(h*P+p)*N : (h*P+p+1)*N]
				y[t*inner+h*P+p] = scanRow(S, Bg, Cg, a, d*xv) + mb.D[h]*xv
			}
		}
	})
	gs := inner / c.NGroups
	parallelRows(T, inner, func(t int, buf []float32) {
		yr := y[t*inner : (t+1)*inner]
		f32.SiLU(buf, in[t*ip:t*ip+inner])
		for j := range yr {
			yr[j] *= buf[j]
		}
		for g := 0; g < c.NGroups; g++ {
			nhRMSNorm(yr[g*gs:(g+1)*gs], yr[g*gs:(g+1)*gs], mb.norm[g*gs:(g+1)*gs], mb.eps)
		}
	})
	return y
}

// rows appends T positions' keys and values from pos (qkv: T rows of q, k, v) and attends each
// row causally: the rows' outputs (T x heads dim).
func (a *nhAttn) rows(qkv []float32, T, pos int) []float32 {
	c := a.c
	H, G, hd := c.NumHeads, c.NumKVHeads, c.HeadDim
	kvw, qw := G*hd, (H+2*G)*hd
	a.k, a.v = a.k[:pos*kvw], a.v[:pos*kvw]
	for t := 0; t < T; t++ {
		r := qkv[t*qw:]
		a.k = append(a.k, r[H*hd:H*hd+kvw]...)
		a.v = append(a.v, r[H*hd+kvw:H*hd+2*kvw]...)
	}
	a.n = pos + T
	o := make([]float32, T*H*hd)
	scale := float32(1 / math.Sqrt(float64(hd)))
	per := H / G
	n := pos + T
	const tb = 128 // the query rows a block: tb x per rows of scores
	q := make([]float32, tb*per*hd)
	sc := make([]float32, tb*per*((n+bfNR-1)/bfNR*bfNR))
	ob := make([]float32, tb*per*hd)
	sums := make([]float32, tb*per)
	ones := make([]float32, n)
	for j := range ones {
		ones[j] = 1
	}
	for g := 0; g < G; g++ {
		// the group's keys and values as the bf16 products' B (AVX512-BF16: twice fp32's products)
		kp := PanelsOfRowsT(a.k, n, hd, kvw, g*hd)
		vp := PanelsOfRows(a.v, n, hd, kvw, g*hd)
		for t0 := 0; t0 < T; t0 += tb {
			rows := min(tb, T-t0)
			nk := pos + t0 + rows // the block's keys
			// q scaled by 1/sqrt(hd) here, so the scores come out scaled
			for t := 0; t < rows; t++ {
				qs := q[t*per*hd : (t+1)*per*hd]
				copy(qs, qkv[(t0+t)*qw+g*per*hd:])
				for j := range qs {
					qs[j] *= scale
				}
			}
			m := rows * per
			ld := (nk + bfNR - 1) / bfNR * bfNR
			s := sc[:m*ld]
			clear(s)
			MulBF16Cols(m, hd, q, hd, kp, nk, s, ld)
			// each row's softmax on the vector unit, unnormed: its sum divides the row's output
			parallelRows(m, 0, func(i int, _ []float32) {
				t := t0 + i/per
				r := s[i*ld : i*ld+nk]
				lim := pos + t + 1
				clear(r[lim:])
				_, mx, _ := vecops.MinMax(r[:lim])
				vecops.AddScaled(r[:lim], ones[:lim], -mx)
				f32.Exp(r[:lim], r[:lim])
				sums[i] = Dot(r[:lim], ones[:lim])
			})
			clear(ob[:m*hd])
			MulBF16(m, nk, s, ld, vp, ob, hd)
			for i := 0; i < m; i++ {
				inv := 1 / sums[i]
				row := ob[i*hd : (i+1)*hd]
				for j := range row {
					row[j] *= inv
				}
			}
			for t := 0; t < rows; t++ {
				copy(o[(t0+t)*H*hd+g*per*hd:(t0+t)*H*hd+(g+1)*per*hd], ob[t*per*hd:])
			}
		}
	}
	return o
}
