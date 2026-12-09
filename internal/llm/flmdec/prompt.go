package flmdec

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"runtime"
	"sync"
	"time"
	"unsafe"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/f32"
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

// u16s is b's bf16 values in place (the device buffers are page aligned).
func u16s(b []byte, n int) []uint16 { return unsafe.Slice((*uint16)(unsafe.Pointer(&b[0])), n) }

// putRows writes x (T rows of K) into buf as bf16 rows of din (zeros past K) and zero rows up to
// covered, and makes them the device's.
func putRows(buf *bonsaiai.Buffer, x []float32, T, K, din, covered int) {
	b := buf.Bytes()
	parallel(covered, func(t int) {
		row := u16s(b[2*t*din:], din)
		if t >= T {
			clear(row)
			return
		}
		PackBF16(row[:K], x[t*K:(t+1)*K])
		clear(row[K:])
	})
	Flush(buf, 2*covered*din)
}

// getRows reads T rows' first N values of buf's rows of pitch bf16 (into into where it holds them).
func getRows(buf *bonsaiai.Buffer, T, pitch, N, covered int, into []float32) []float32 {
	b := Read(buf, 2*covered*pitch)
	y := into
	if cap(y) < T*N {
		y = make([]float32, T*N)
	}
	y = y[:T*N]
	parallel(T, func(t int) {
		vecops.BF16ToF32(y[t*N:(t+1)*N], b[2*t*pitch:])
	})
	return y
}

// sc is a pass's array of n floats by its role (kept between layers and passes, not zeroed).
func (m *Model) sc(role string, n int) []float32 {
	if m.scratch == nil {
		m.scratch = map[string][]float32{}
	}
	b := m.scratch[role]
	if cap(b) < n {
		b = make([]float32, n)
		m.scratch[role] = b
	}
	return b[:n]
}

// runRows runs round r of the buffer w on the T rows already in A (bf16 rows of din, zero past T up
// to the covered rows, flushed): the outputs' rows in B, pitch bf16 each.
func (m *Model) runRows(ctx context.Context, r *Round, w *bonsaiai.Buffer, T int, glu bool) (pitch int, err error) {
	p := m.pre
	din := (r.K + dqKTile - 1) / dqKTile * dqKTile
	act, groups, passCols := ActNone, (r.U+3)/4, 512
	if glu {
		act, groups, passCols = ActGLU, r.U/4, 256
	}
	pitch = (groups + 7) / 8 * passCols
	t0 := time.Now()
	if err := p.RunDense(ctx, p.B, p.A, w, r.DQ(0), uint32(T), uint32(pitch), uint32(din), act); err != nil {
		return 0, err
	}
	if profOn {
		m.part(fmt.Sprintf("npu prompt %d x %d", r.N, r.K), t0)
	}
	return pitch, nil
}

// denseRows runs round r of the buffer w on T rows of x: T rows of the round's outputs (the array
// of role), or with glu of silu(gate) up of its two halves.
func (m *Model) denseRows(ctx context.Context, r *Round, w *bonsaiai.Buffer, role string, x []float32, T int, glu bool) ([]float32, error) {
	p := m.pre
	din := (r.K + dqKTile - 1) / dqKTile * dqKTile
	covered := DQRows(T)
	t0 := time.Now()
	putRows(p.A, x, T, r.K, din, covered)
	m.part("prompt x", t0)
	pitch, err := m.runRows(ctx, r, w, T, glu)
	if err != nil {
		return nil, err
	}
	N := r.N
	if glu {
		N /= 2
	}
	t0 = time.Now()
	y := getRows(p.B, T, pitch, N, covered, m.sc(role, T*N))
	m.part("prompt y", t0)
	return y, nil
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

// mixRows is mix of T rows of the streams: each row's mix (T of D) and, with inj, its injection
// weights (T of N).
func (m *Model) mixRows(ctx context.Context, res []float32, T int, norm []float32, inj [][]float32, down, up *Round, w *bonsaiai.Buffer) (mixed, injW []float32, err error) {
	c := m.C
	N, D := c.HCCount, c.HiddenSize
	ND := N * D
	t0 := time.Now()
	xn := m.sc("xn", T*ND)
	parallel(T, func(t int) { groupRMSRows(xn[t*ND:(t+1)*ND], res[t*ND:(t+1)*ND], norm, N, float32(c.NormEps)) })
	m.part("prompt mix norm", t0)
	lo, err := m.denseRows(ctx, down, w, "lo", xn, T, false)
	if err != nil {
		return nil, nil, err
	}
	f32.SiLU(lo, lo)
	// the gates' rows straight from the device's (bf16), a row at a time: no array of them in
	// float32 (32 MB a pass of 1024 tokens, written and read back)
	p := m.pre
	covered := DQRows(T)
	t0 = time.Now()
	putRows(p.A, lo, T, up.K, (up.K+dqKTile-1)/dqKTile*dqKTile, covered)
	m.part("prompt x", t0)
	pitch, err := m.runRows(ctx, up, w, T, false)
	if err != nil {
		return nil, nil, err
	}
	t0 = time.Now()
	yb := Read(p.B, 2*covered*pitch)
	mixed = make([]float32, T*D)
	if inj != nil {
		injW = make([]float32, T*N)
	}
	r := 1 / float32(N)
	parallelBuf(T, ND, func(t int, g []float32) {
		x, mx := xn[t*ND:(t+1)*ND], mixed[t*D:(t+1)*D]
		vecops.BF16ToF32(g, yb[2*t*pitch:])
		f32.Sigmoid(g, g)
		for s := 0; s < N; s++ {
			mulAdd(mx, g[s*D:(s+1)*D], x[s*D:(s+1)*D])
		}
		for j := range mx {
			mx[j] *= r
		}
		for s := range inj {
			injW[t*N+s] = 2 * sigmoid(Dot(inj[s], x))
		}
	})
	m.part("prompt mix gate", t0)
	return mixed, injW, nil
}

// injectRows adds each row's block output o (T of D) to its streams by its weights.
func (m *Model) injectRows(res, injW, o []float32, T int) {
	N, D := m.C.HCCount, m.C.HiddenSize
	parallel(T, func(t int) {
		for s := 0; s < N; s++ {
			f32.Axpy(res[(t*N+s)*D:(t*N+s+1)*D], injW[t*N+s], o[t*D:(t+1)*D])
		}
	})
}

// pleRows adds the n-gram block to T rows of the streams (pleHost.apply's, the products as
// matrix products on the host).
func (m *Model) pleRows(res, e []float32, T, pos int, cs ChunkState) error {
	c, h := m.C, m.ple
	N, D, P := c.HCCount, c.HiddenSize, c.PLEEmbedDim
	ND := N * D
	eps := float32(c.NormEps)
	key, val := make([]float32, T*ND), make([]float32, T*D)
	sgemm.MulAdd(T, ND, P, sgemm.A{Data: e, Stride: P}, sgemm.Transposed{Data: h.key, Stride: P, N: ND}, key, ND, 0)
	sgemm.MulAdd(T, D, P, sgemm.A{Data: e, Stride: P}, sgemm.Transposed{Data: h.val, Stride: P, N: D}, val, D, 0)
	gv, normed := make([]float32, T*ND), make([]float32, T*ND)
	parallel(T, func(t int) {
		k := key[t*ND : (t+1)*ND]
		groupRMS(k, k, h.normKey, N, eps)
		q := make([]float32, ND)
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
	parallel(T, func(t int) {
		acc := make([]float32, ND)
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

// moeRows is a layer's MoE of T rows f (T of D): the router and its top experts on the host, the
// shared expert and the routed experts' gate | up and down on the overlay (each expert's rows
// together, padded to what a job computes), combined on the host.
func (m *Model) moeRows(ctx context.Context, ly *layer, f []float32, T int) ([]float32, error) {
	c, p := m.C, m.pre
	D, E, I := c.HiddenSize, c.NumExperts, c.MoEIntermediate
	t0 := time.Now()
	logits := make([]float32, T*E)
	sgemm.MulAdd(T, E, D, sgemm.A{Data: f, Stride: D}, sgemm.Transposed{Data: ly.router, Stride: D, N: E}, logits, E, 0)
	ids := make([]int32, T*Top)
	wts := make([]float32, T*Top)
	sg := make([]float32, T)
	parallel(T, func(t int) {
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
	m.part("prompt route", t0)
	// the shared expert
	a, err := m.denseRows(ctx, m.L.SHGU, ly.buf, "sh", f, T, true)
	if err != nil {
		return nil, err
	}
	sd, err := m.denseRows(ctx, m.L.SHD, ly.buf, "sd", a, T, false)
	if err != nil {
		return nil, err
	}
	// the routed experts: each one's rows from row0, the rows a job computes
	t0 = time.Now()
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
	RE := row0[E]
	if 2*RE*D > p.A.Size() || 2*RE*D > p.B.Size() {
		return nil, fmt.Errorf("flmdec: %d rows of the experts past the prefill buffers", RE)
	}
	slot := make([]int32, T*Top)
	next := append([]int(nil), row0[:E]...)
	for i, e := range ids {
		slot[i] = int32(next[e])
		next[e]++
	}
	fb := make([]uint16, T*D) // f in bf16 once: a token's row goes to 8 experts
	parallel(T, func(t int) { PackBF16(fb[t*D:(t+1)*D], f[t*D:(t+1)*D]) })
	xa := p.A.Bytes()
	parallel(T*Top, func(i int) {
		copy(u16s(xa[2*int(slot[i])*D:], D), fb[i/Top*D:(i/Top+1)*D])
	})
	var gu, dn []DQJob
	guB, dnB := 2*GUHalf, 2*DNHalf
	for e, n := range cnt {
		if n == 0 {
			continue
		}
		// the rows past the expert's own are what the buffer held: computed, and not read
		flushBytes(xa[2*row0[e]*D : 2*(row0[e]+n)*D])
		gu = append(gu, DQJob{Row: uint32(row0[e]), Rows: uint32(n), Groups: 16, YPitch: uint32(I),
			W: DQWeights{Fmt: FmtQ4K, Base: ly.guOff + e*guB, GateUp: true}})
		dn = append(dn, DQJob{Row: uint32(row0[e]), Rows: uint32(n), Groups: 32, YPitch: uint32(D),
			W: DQWeights{Fmt: FmtQ4K, Base: ly.dnOff + e*dnB, GUnits: 4}})
	}
	t0 = m.part("prompt experts x", t0)
	if err := p.Run(ctx, p.B, p.A, ly.gu, gu, uint32(D), FmtQ4K, ActGLU); err != nil {
		return nil, fmt.Errorf("flmdec: the experts' gate | up: %w", err)
	}
	t0 = m.part("npu prompt experts gate up", t0)
	if err := p.Run(ctx, p.A, p.B, ly.dn, dn, uint32(I), FmtQ4K, ActNone); err != nil {
		return nil, fmt.Errorf("flmdec: the experts' down: %w", err)
	}
	t0 = m.part("npu prompt experts down", t0)
	for e, n := range cnt {
		if n > 0 {
			flushBytes(xa[2*row0[e]*D : 2*(row0[e]+n)*D])
		}
	}
	out := make([]float32, T*D)
	parallel(T, func(t int) {
		o := out[t*D : (t+1)*D]
		f32.Axpy(o, sg[t], sd[t*D:(t+1)*D])
		y := make([]float32, D)
		for k := 0; k < Top; k++ {
			vecops.BF16ToF32(y, xa[2*int(slot[t*Top+k])*D:])
			f32.Axpy(o, wts[t*Top+k], y)
		}
	})
	m.part("prompt experts y", t0)
	return out, nil
}

// PromptAt runs tokens at the positions from pos in one pass on the prefill overlay (at most
// PromptRows of them) and returns the logits after the last.
func (m *Model) PromptAt(ctx context.Context, tokens []int32, pos int) ([]float32, error) {
	cs, ok := m.State.(ChunkState)
	T := len(tokens)
	switch {
	case m.pre == nil:
		return nil, fmt.Errorf("flmdec: no prefill overlay (Options.Prefill)")
	case !ok:
		return nil, fmt.Errorf("flmdec: the State takes no pass of several tokens")
	case T == 0 || T > m.preRows:
		return nil, fmt.Errorf("flmdec: a pass of %d tokens (at most %d)", T, m.preRows)
	}
	tStep := time.Now()
	defer func() { m.Prof.Prompt += time.Since(tStep) }()
	c := m.C
	N, D := c.HCCount, c.HiddenSize
	ND := N * D
	res := make([]float32, T*ND)
	parallel(T, func(t int) {
		row := m.embed[int(tokens[t])*D*2 : (int(tokens[t])+1)*D*2]
		r := res[t*ND : (t+1)*ND]
		vecops.BF16ToF32(r[:D], row)
		for s := 1; s < N; s++ {
			copy(r[s*D:(s+1)*D], r[:D])
		}
	})
	ngram := make([]float32, T*c.PLEEmbedDim)
	if err := cs.NGramRows(ngram, tokens, pos); err != nil {
		return nil, err
	}
	m.part("prompt embed, ngram", tStep)
	pleLayer := c.PLELayerIDs[0] - 1
	for i, ly := range m.layers {
		if i == pleLayer {
			t0 := time.Now()
			if err := m.pleRows(res, ngram, T, pos, cs); err != nil {
				return nil, err
			}
			m.part("prompt ple", t0)
		}
		mixed, inj, err := m.mixRows(ctx, res, T, ly.attnNorm, ly.attnInj, m.L.HcdA, m.L.HcuA, ly.buf)
		if err != nil {
			return nil, fmt.Errorf("flmdec: layer %d mixer: %w", i, err)
		}
		var o []float32
		oInA := false // o's rows are in A already (bf16, flushed)
		if lr, ok := cs.(linearRows); ok && ly.linear {
			// the projection's rows and the recurrence's output stay bf16, the device's to the State's
			p := m.pre
			covered := DQRows(T)
			t0 := time.Now()
			putRows(p.A, mixed, T, D, D, covered)
			m.part("prompt x", t0)
			pitch, err := m.runRows(ctx, m.L.InG, ly.buf, T, false)
			if err != nil {
				return nil, err
			}
			t0 = time.Now()
			K := m.L.Out.K
			xa := p.A.Bytes()[:2*covered*K]
			if err := lr.LinearRows(i, Read(p.B, 2*covered*pitch), pitch, T, pos, xa); err != nil {
				return nil, err
			}
			clear(xa[2*T*K:])
			Flush(p.A, len(xa))
			oInA = true
			m.part("prompt gdn", t0)
		} else if ly.linear {
			y, err := m.denseRows(ctx, m.L.InG, ly.buf, "yin", mixed, T, false)
			if err != nil {
				return nil, err
			}
			t0 := time.Now()
			if o, err = cs.LinearChunk(i, y, T, pos); err != nil {
				return nil, err
			}
			m.part("prompt gdn", t0)
		} else {
			y, err := m.denseRows(ctx, m.L.InA, ly.buf, "yin", mixed, T, false)
			if err != nil {
				return nil, err
			}
			t0 := time.Now()
			H, G, hd := c.NumHeads, c.NumKVHeads, c.HeadDim
			iqn, ikn := c.IndexerHeads*c.IndexerHeadDim, c.IndexerHeadDim
			n := m.L.InA.N
			q, k, v := m.sc("q", T*H*hd), m.sc("k", T*G*hd), m.sc("v", T*G*hd)
			gate, iq, ik := m.sc("g", T*H*hd), m.sc("iq", T*iqn), m.sc("ik", T*ikn)
			parallel(T, func(t int) {
				ly.attn.splitInto(y[t*n:(t+1)*n], pos+t, q[t*H*hd:(t+1)*H*hd], k[t*G*hd:(t+1)*G*hd], v[t*G*hd:(t+1)*G*hd],
					gate[t*H*hd:(t+1)*H*hd], iq[t*iqn:(t+1)*iqn], ik[t*ikn:(t+1)*ikn])
			})
			if o, err = cs.AttendChunk(i, q, k, v, iq, ik, T, pos); err != nil {
				return nil, err
			}
			f32.Sigmoid(gate, gate)
			for j := range o {
				o[j] *= gate[j]
			}
			m.part("prompt attention", t0)
		}
		var out []float32
		if oInA {
			pitch, err := m.runRows(ctx, m.L.Out, ly.buf, T, false)
			if err != nil {
				return nil, err
			}
			t0 := time.Now()
			out = getRows(m.pre.B, T, pitch, D, DQRows(T), m.sc("out", T*D))
			m.part("prompt y", t0)
		} else if out, err = m.denseRows(ctx, m.L.Out, ly.buf, "out", o, T, false); err != nil {
			return nil, err
		}
		m.injectRows(res, inj, out, T)
		f, inj2, err := m.mixRows(ctx, res, T, ly.mlpNorm, ly.mlpInj, m.L.HcdF, m.L.HcuF, ly.buf)
		if err != nil {
			return nil, err
		}
		mo, err := m.moeRows(ctx, ly, f, T)
		if err != nil {
			return nil, fmt.Errorf("flmdec: layer %d moe: %w", i, err)
		}
		m.injectRows(res, inj2, mo, T)
	}
	// the last token's final mixer and LM head: the decode overlay's
	t0 := time.Now()
	copy(m.res, res[(T-1)*ND:])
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

// routerOf is a layer's router (experts rows of hidden values) from its buffer's units
// (MoE.WriteRouter's bf16 rows).
func routerOf(lb []byte, off, E, D int) []float32 {
	r := make([]float32, E*D)
	for e := 0; e < E; e++ {
		u := lb[off+e*Unit:]
		for k := 0; k < D; k++ {
			r[e*D+k] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(u[2*k:])) << 16)
		}
	}
	return r
}

// parallelBuf is parallel with an array of n floats of its own for each goroutine.
func parallelBuf(count, n int, f func(i int, buf []float32)) {
	var wg sync.WaitGroup
	ch := make(chan int)
	for w := 0; w < runtime.NumCPU(); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]float32, n)
			for i := range ch {
				f(i, buf)
			}
		}()
	}
	for i := 0; i < count; i++ {
		ch <- i
	}
	close(ch)
	wg.Wait()
}
