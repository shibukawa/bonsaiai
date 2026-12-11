package flmdec

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"time"
	"unsafe"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/f32"
	"github.com/shibukawa/bonsaiai/internal/vecops"
	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// A prompt on AMD FastFlowLM's Qwen3.5-4B prompt path (its engine's _prefill_with_mm): every layer
// over the pass's rows at once in the acc16 matmul's context (FLM_Xclbin/dequant_mm_bfp16_acc16_512x1024,
// the weights read in place from the decode overlay's buffers, x as bfp16 rows the host packs), the
// short convolution, the Gated DeltaNet and the attention as guests of that context entered by
// aie2p-launchlib's switches (qwen3_5_acc16.switches); the norms, residuals, alpha and beta, the gated
// norm, the attention's q/k norms and rope and its gate on the host. It leaves the decode overlay's
// state as decode steps would: each attention layer's keys and values, each Gated DeltaNet layer's
// convolution rows and state. The last row's logits are the decode overlay's head's.

type f35Pre struct {
	k    *bonsaiai.Kernel
	sw   map[string]*bonsaiai.Run
	bufs []*bonsaiai.Buffer
	rows int // a pass's rows at most (a multiple of 512)

	xq, mixq, x, after, gate   *bonsaiai.Buffer
	qkvG, convQKV, ab, qkvA, g *bonsaiai.Buffer
	hidq                       *bonsaiai.Buffer
	instr                      map[string]*bonsaiai.Buffer
	nw                         map[string]int
	runs                       map[string]*bonsaiai.Run
	aW, bW                     map[int][]float32 // a Gated DeltaNet layer's in_proj_a, in_proj_b (32 x D)
	tmp16                      []uint16          // packRowsX's bf16 rows
}

// UsePrompt makes prompts run on the acc16 matmul's kernel k (its context) with the guests' switches
// (qwen3_5_acc16.switches), passes of up to rows tokens (a multiple of 512).
func (m *F35) UsePrompt(k *bonsaiai.Kernel, switches []byte, rows int) error {
	if rows%512 != 0 || rows <= 0 {
		return fmt.Errorf("flmdec: a prompt pass of %d rows (a multiple of 512)", rows)
	}
	p := &f35Pre{k: k, rows: rows, instr: map[string]*bonsaiai.Buffer{}, nw: map[string]int{}, runs: map[string]*bonsaiai.Run{},
		aW: map[int][]float32{}, bW: map[int][]float32{}}
	D, I := m.S.D, m.S.Inter
	lq, lv := m.S.LinKH*m.S.LinQK, m.S.LinVH*m.S.LinV
	DQ, DKV := m.S.Heads*m.S.DH, m.S.KVHeads*m.S.DH
	R := rows
	for _, b := range []struct {
		p **bonsaiai.Buffer
		n int
	}{
		{&p.xq, R * D * 9 / 8}, {&p.mixq, R * DQ * 9 / 8}, {&p.x, R * D * 2}, {&p.after, R * DQ * 2}, {&p.gate, R * lv * 2},
		{&p.qkvG, (R + 3) * (2*lq + lv) * 2}, {&p.convQKV, R * (2*lq + lv) * 2}, {&p.ab, R * 2 * m.S.LinVH * 4},
		{&p.qkvA, R * (DQ + 2*DKV) * 2}, {&p.g, R * DQ * 2}, {&p.hidq, R / 128 * (I / 256) * acc16Region},
	} {
		var err error
		if *b.p, err = m.dev.AllocBuffer(b.n); err != nil {
			return err
		}
		clear((*b.p).Bytes())
		if err := (*b.p).SyncToDevice(0, b.n); err != nil {
			return err
		}
		p.bufs = append(p.bufs, *b.p)
	}
	runs, bufs, err := loadSwitches(m.dev, k, switches, p.xq)
	p.bufs = append(p.bufs, bufs...)
	if err != nil {
		return err
	}
	for _, n := range []string{"cold_mm", "mm_then_conv", "conv_then_gdn", "gdn_then_mm", "mm_then_attn", "attn_then_mm"} {
		if runs[n] == nil {
			return fmt.Errorf("flmdec: prompt switches: no %s", n)
		}
	}
	p.sw = runs
	for i, ly := range m.lay {
		if ly.attn {
			continue
		}
		pre := fmt.Sprintf("layers.%d.linear_attn.", i)
		if p.aW[i], err = m.ck.F32(pre + "in_proj_a.weight"); err != nil {
			return err
		}
		if p.bW[i], err = m.ck.F32(pre + "in_proj_b.weight"); err != nil {
			return err
		}
	}
	m.pre = p
	return nil
}

// seq is op's instruction buffer for its key (made once).
func (p *f35Pre) seq(m *F35, key string, mk func(q *npuseq.Seq)) (*bonsaiai.Buffer, int, error) {
	if b, ok := p.instr[key]; ok {
		return b, p.nw[key], nil
	}
	var q npuseq.Seq
	mk(&q)
	b, n, err := instrBuffer(m.dev, &q)
	if err != nil {
		return nil, 0, err
	}
	p.instr[key], p.nw[key] = b, n
	p.bufs = append(p.bufs, b)
	return b, n, nil
}

// run is a run of the matmul's kernel named name (each its own, so that several are in flight) with
// instr and the buffers.
func (p *f35Pre) run(name string, instr *bonsaiai.Buffer, n int, bufs ...*bonsaiai.Buffer) (*bonsaiai.Run, error) {
	r, ok := p.runs[name]
	if !ok {
		var err error
		if r, err = p.k.NewRun(); err != nil {
			return nil, err
		}
		p.runs[name] = r
	}
	r.SetUint64(0, 3).SetBuffer(1, instr).SetUint32(2, uint32(n))
	for i, b := range bufs {
		r.SetBuffer(3+i, b)
	}
	return r, r.Err()
}

func bf16Bytes(b []byte, n int) []uint16 { return unsafe.Slice((*uint16)(unsafe.Pointer(&b[0])), n) }

// packRowsX packs T rows of x (float, rows of din) as bfp16 at dst (rows past T to ceil8 T zero, then
// up to P zeros), bf16 first.
func (p *f35Pre) packRowsX(dst *bonsaiai.Buffer, x []float32, T, P, din int) error {
	tmp := p.rows16(T, din)
	parallelRows(T, 0, func(t int, _ []float32) { PackBF16(tmp[t*din:(t+1)*din], x[t*din:(t+1)*din]) })
	return p.packRows16(dst, T, P, din)
}

// rows16 is the scratch of T bf16 rows of din that packRows16 packs.
func (p *f35Pre) rows16(T, din int) []uint16 {
	T8 := (T + 7) / 8 * 8
	if cap(p.tmp16) < T8*din {
		p.tmp16 = make([]uint16, p.rows*max(din, 4096))
	}
	return p.tmp16[:T8*din]
}

// packRows16 packs the T bf16 rows of din in rows16's scratch as bfp16 at dst (as packRowsX).
func (p *f35Pre) packRows16(dst *bonsaiai.Buffer, T, P, din int) error {
	T8 := (T + 7) / 8 * 8
	tmp := p.tmp16[:T8*din]
	clear(tmp[T*din:])
	packX(dst.Bytes(), tmp, T8, din)
	n := P * din * 9 / 8
	clear(dst.Bytes()[T8*din*9/8 : n])
	flushBytes(dst.Bytes()[:n])
	return nil
}

// readRows reads T rows of n bf16 (pitch elements apart) from b at element off into floats.
func readRows(b *bonsaiai.Buffer, off, T, n, pitch int, dst []float32) error {
	src := b.Bytes()
	flushBytes(src[2*off : 2*(off+(T-1)*pitch+n)])
	parallelRows(T, 0, func(t int, _ []float32) {
		vecops.BF16ToF32(dst[t*n:(t+1)*n], src[2*(off+t*pitch):2*(off+t*pitch+n)])
	})
	return nil
}

// prompt runs tokens (at most the pass's rows) at the sequence's next positions: the logits after
// the last.
func (m *F35) prompt(ctx context.Context, tokens []int32) ([]float32, error) {
	p := m.pre
	T := len(tokens)
	P := (T + 511) / 512 * 512
	P0 := m.pos
	if P > p.rows || P0+P > m.S.MaxL {
		return nil, fmt.Errorf("flmdec: a pass of %d tokens at %d (rows %d, the caches %d)", T, P0, p.rows, m.S.MaxL)
	}
	t0 := time.Now()
	defer func() { m.Prof.Prompt += time.Since(t0) }()
	tp := time.Now()
	part := func(name string) {
		if profOn {
			if m.Prof.Parts == nil {
				m.Prof.Parts = map[string]time.Duration{}
			}
			now := time.Now()
			m.Prof.Parts[name] += now.Sub(tp)
			tp = now
		}
	}
	S := m.S
	D, I := S.D, S.Inter
	lq, lv := S.LinKH*S.LinQK, S.LinVH*S.LinV
	nqkv := 2*lq + lv
	DQ, DKV, hd := S.Heads*S.DH, S.KVHeads*S.DH, S.DH
	eps := float32(m.C.NormEps)
	hidden := make([]float32, T*D)
	for t, tok := range tokens {
		vecops.BF16ToF32(hidden[t*D:(t+1)*D], m.embed[int(tok)*2*D:(int(tok)+1)*2*D])
	}
	xh := make([]float32, T*D)
	norm := func(w []float32) {
		parallelRows(T, 0, func(t int, _ []float32) { rmsNorm(xh[t*D:(t+1)*D], hidden[t*D:(t+1)*D], w, eps) })
	}
	rmsW := func(ly *f35Layer, post bool) []float32 {
		b := ly.rms.Bytes()
		if post {
			b = b[2*D:]
		}
		w := make([]float32, D)
		vecops.BF16ToF32(w, b[:2*D])
		return w
	}
	addRows := func() error {
		src := p.x.Bytes()
		flushBytes(src[:2*T*D])
		parallelRows(T, D, func(t int, row []float32) {
			vecops.BF16ToF32(row, src[2*t*D:2*(t+1)*D])
			h := hidden[t*D : (t+1)*D]
			for j := range h {
				h[j] += row[j]
			}
		})
		return nil
	}
	mm := func(name string, key string, mk func(q *npuseq.Seq), bufs ...*bonsaiai.Buffer) (bonsaiai.Fence, error) {
		instr, n, err := p.seq(m, fmt.Sprintf("%s/%d", key, P), mk)
		if err != nil {
			return nil, err
		}
		r, err := p.run(name, instr, n, bufs...)
		if err != nil {
			return nil, err
		}
		return r.Submit()
	}
	wait := func(f bonsaiai.Fence, err error) error {
		if err != nil {
			return err
		}
		part("host")
		tn := time.Now()
		err = f.Wait(ctx)
		m.Prof.NPU += time.Since(tn)
		part("npu wait")
		return err
	}
	window := func(runs ...*bonsaiai.Run) error {
		var f bonsaiai.Fence
		var err error
		for _, r := range runs {
			if f, err = r.Submit(); err != nil {
				return err
			}
		}
		return wait(f, nil)
	}
	for i, ly := range m.lay {
		part("host")
		norm(rmsW(ly, false))
		part("norm")
		if err := p.packRowsX(p.xq, xh, T, P, D); err != nil {
			return nil, err
		}
		part("pack")
		if !ly.attn {
			// the projection q k v (rows 3.. of qkvG), alpha and beta beside it
			f, err := mm("gqkv", "gqkv", func(q *npuseq.Seq) { genMM(q, P, D, []mmSeg{{nqkv, 3 * nqkv, 0}}, m.l.qkv, 0, 0, false) },
				p.qkvG, p.xq, ly.proj)
			if err != nil {
				return nil, err
			}
			part("host")
			if err := m.alphaBeta(i, ly, xh, T, P); err != nil {
				return nil, err
			}
			part("alphabeta")
			if err := wait(f, nil); err != nil {
				return nil, err
			}
			fz, err := mm("gz", "gz", func(q *npuseq.Seq) { genMM(q, P, D, []mmSeg{{lv, 0, 0}}, m.l.z, 1, 0, false) },
				p.gate, p.xq, ly.proj)
			if err != nil {
				return nil, err
			}
			// the convolution's rows: the state's before the pass in rows 0..2, the pass's last three
			// (before the convolution) the state's after it
			convB := 3 * nqkv * 2
			if err := ly.state.SyncFromDevice(0, convB); err != nil {
				return nil, err
			}
			if err := p.qkvG.SyncFromDevice(T*nqkv*2, convB); err != nil {
				return nil, err
			}
			qb, sb := p.qkvG.Bytes(), ly.state.Bytes()
			copy(qb[:convB], sb[:convB])
			copy(sb[:convB], qb[T*nqkv*2:T*nqkv*2+convB])
			if err := ly.state.SyncToDevice(0, convB); err != nil {
				return nil, err
			}
			if err := p.qkvG.SyncToDevice(0, convB); err != nil {
				return nil, err
			}
			if err := wait(fz, nil); err != nil {
				return nil, err
			}
			ci, cn, err := p.seq(m, fmt.Sprintf("conv/%d", P), func(q *npuseq.Seq) { genConv(q, P+3, nqkv, P, 0) })
			if err != nil {
				return nil, err
			}
			gi, gn, err := p.seq(m, fmt.Sprintf("gdn/%d", T), func(q *npuseq.Seq) { genGDN(q, T, 3*nqkv/2, P*S.LinVH) })
			if err != nil {
				return nil, err
			}
			conv, err := p.run("conv", ci, cn, p.convQKV, p.qkvG, ly.aux)
			if err != nil {
				return nil, err
			}
			gdn, err := p.run("gdn", gi, gn, ly.state, p.convQKV, p.ab, p.after)
			if err != nil {
				return nil, err
			}
			if err := window(p.sw["cold_mm"], p.sw["mm_then_conv"], conv, p.sw["conv_then_gdn"], gdn, p.sw["gdn_then_mm"]); err != nil {
				return nil, fmt.Errorf("flmdec: layer %d's Gated DeltaNet: %w", i, err)
			}
			part("host")
			m.gatedNorm(ly, T)
			part("gatednorm")
			if err := p.packRows16(p.mixq, T, P, lv); err != nil {
				return nil, err
			}
			part("pack")
			if err := wait(mm("gout", "gout", func(q *npuseq.Seq) { genMM(q, P, lv, []mmSeg{{D, 0, 0}}, m.l.out, 0, 0, false) },
				p.x, p.mixq, ly.proj)); err != nil {
				return nil, err
			}
		} else {
			if err := wait(mm("aqkv", "aqkv", func(q *npuseq.Seq) {
				genMM(q, P, D, []mmSeg{{DQ, 0, 0}, {DKV, DQ * P, 0}, {DKV, (DQ + DKV) * P, 0}}, m.l.q, 0, 0, false)
			}, p.qkvA, p.xq, ly.proj)); err != nil {
				return nil, err
			}
			fg, err := mm("agate", "agate", func(q *npuseq.Seq) { genMM(q, P, D, []mmSeg{{DQ, 0, 0}}, m.l.gate, 0, 0, false) },
				p.g, p.xq, ly.proj)
			if err != nil {
				return nil, err
			}
			part("host")
			if err := m.ropeRows(ly, T, P, P0); err != nil {
				return nil, err
			}
			part("rope")
			if err := wait(fg, nil); err != nil {
				return nil, err
			}
			flushBytes(p.g.Bytes()[:2*T*DQ])
			mi, mn, err := p.seq(m, fmt.Sprintf("mha/%d/%d", P0, P), func(q *npuseq.Seq) { genMHA(q, P0, P, S.Heads, S.KVHeads, hd, S.MaxL) })
			if err != nil {
				return nil, err
			}
			mha, err := p.run("mha", mi, mn, p.after, p.qkvA, ly.state)
			if err != nil {
				return nil, err
			}
			if err := window(p.sw["cold_mm"], p.sw["mm_then_attn"], mha, p.sw["attn_then_mm"]); err != nil {
				return nil, fmt.Errorf("flmdec: layer %d's attention: %w", i, err)
			}
			// o by sigmoid(the gate), as bf16 rows to pack
			flushBytes(p.after.Bytes()[:2*T*DQ])
			o16 := p.rows16(T, DQ)
			ob, gb := p.after.Bytes(), p.g.Bytes()
			parallelRows(T, 2*DQ, func(t int, buf []float32) {
				o, g := buf[:DQ], buf[DQ:]
				vecops.BF16ToF32(o, ob[2*t*DQ:2*(t+1)*DQ])
				vecops.BF16ToF32(g, gb[2*t*DQ:2*(t+1)*DQ])
				f32.Sigmoid(g, g)
				for j := range o {
					o[j] *= g[j]
				}
				PackBF16(o16[t*DQ:(t+1)*DQ], o)
			})
			if err := p.packRows16(p.mixq, T, P, DQ); err != nil {
				return nil, err
			}
			if err := wait(mm("ao", "ao", func(q *npuseq.Seq) { genMM(q, P, DQ, []mmSeg{{D, 0, 0}}, m.l.o, 0, 0, false) },
				p.x, p.mixq, ly.proj)); err != nil {
				return nil, err
			}
		}
		part("host")
		if err := addRows(); err != nil {
			return nil, err
		}
		part("add")
		norm(rmsW(ly, true))
		part("norm")
		if err := p.packRowsX(p.xq, xh, T, P, D); err != nil {
			return nil, err
		}
		part("pack")
		if _, err := mm("upgate", "upgate", func(q *npuseq.Seq) { genMM(q, P, D, []mmSeg{{2 * I, 0, 0}}, m.l.up, 5, 0, false) },
			p.hidq, p.xq, ly.proj); err != nil {
			return nil, err
		}
		if err := wait(mm("down", "down", func(q *npuseq.Seq) { genMM(q, P, I, []mmSeg{{D, 0, 0}}, m.l.down, 0, 0, true) },
			p.x, p.hidq, ly.proj)); err != nil {
			return nil, err
		}
		part("host")
		if err := addRows(); err != nil {
			return nil, err
		}
		part("add")
		m.promptTaps(i, hidden, T, P0)
	}
	if m.ver != nil {
		m.ver.warm = false
	}
	m.pos += T
	return m.head(ctx, hidden[(T-1)*D:T*D])
}

// alphaBeta writes a Gated DeltaNet layer's alpha (the decay, exp(A softplus(a + dt))) and beta
// (sigmoid(b)) of the pass's T rows of xh into ab: alpha [P][heads], then beta from P heads floats.
func (m *F35) alphaBeta(i int, ly *f35Layer, xh []float32, T, P int) error {
	p := m.pre
	S, D, H := m.S, m.S.D, m.S.LinVH
	aux := ly.aux.Bytes()
	ab := unsafe.Slice((*float32)(unsafe.Pointer(&p.ab.Bytes()[0])), 2*P*H)
	A, dt := make([]float32, H), make([]float32, H)
	for h := 0; h < H; h++ {
		A[h] = math.Float32frombits(binary.LittleEndian.Uint32(aux[m.l.ssmA+4*h:]))
		dt[h] = math.Float32frombits(binary.LittleEndian.Uint32(aux[m.l.ssmDt+4*h:]))
	}
	aW, bW := p.aW[i], p.bW[i]
	_ = S
	parallelRows(T, 0, func(t int, _ []float32) {
		x := xh[t*D : (t+1)*D]
		for h := 0; h < H; h++ {
			a, b := Dot(x, aW[h*D:(h+1)*D]), Dot(x, bW[h*D:(h+1)*D])
			sp := float64(a + dt[h])
			if sp < 20 {
				sp = math.Log1p(math.Exp(sp))
			}
			ab[t*H+h] = float32(math.Exp(float64(A[h]) * sp))
			ab[P*H+t*H+h] = sigmoid(b)
		}
	})
	flushBytes(p.ab.Bytes()[:2*P*H*4])
	return nil
}

// gatedNorm is the Gated DeltaNet's output rows: each value head's rms-normed output times its gated
// norm's weight and silu(z) (the NPU's, in gate), as bf16 rows in rows16's scratch.
func (m *F35) gatedNorm(ly *f35Layer, T int) {
	p := m.pre
	S := m.S
	lv, dv := S.LinVH*S.LinV, S.LinV
	flushBytes(p.after.Bytes()[:2*T*lv])
	flushBytes(p.gate.Bytes()[:2*T*lv])
	ab, gb := p.after.Bytes(), p.gate.Bytes()
	w := make([]float32, dv)
	vecops.BF16ToF32(w, ly.aux.Bytes()[m.l.ssmNorm:m.l.ssmNorm+2*dv])
	eps := float32(m.C.NormEps)
	out := p.rows16(T, lv)
	parallelRows(T, 2*lv, func(t int, buf []float32) {
		o, z := buf[:lv], buf[lv:]
		vecops.BF16ToF32(o, ab[2*t*lv:2*(t+1)*lv])
		vecops.BF16ToF32(z, gb[2*t*lv:2*(t+1)*lv])
		for h := 0; h < S.LinVH; h++ {
			oh := o[h*dv : (h+1)*dv]
			r := float32(1 / math.Sqrt(float64(Dot(oh, oh))/float64(dv)+float64(eps)))
			zh := z[h*dv:]
			for j := range oh {
				oh[j] *= r * w[j] * zh[j]
			}
		}
		PackBF16(out[t*lv:(t+1)*lv], o)
	})
}

// ropeRows normalizes and turns the pass's q and k (qkvA: q [P][DQ], k from DQ P, v from (DQ + DKV)
// P) for the positions from P0, writes q back for the attention, and the keys and values into the
// layer's cache rows P0 ...
func (m *F35) ropeRows(ly *f35Layer, T, P, P0 int) error {
	p := m.pre
	S := m.S
	DQ, DKV, hd := S.Heads*S.DH, S.KVHeads*S.DH, S.DH
	if err := p.qkvA.SyncFromDevice(0, 2*(DQ+2*DKV)*P); err != nil {
		return err
	}
	qa := bf16Bytes(p.qkvA.Bytes(), (DQ+2*DKV)*P)
	aux := ly.aux.Bytes()
	r := hd / 4
	qn, kn := make([]float32, hd), make([]float32, hd)
	vecops.BF16ToF32(qn, aux[2*r:2*(r+hd)])
	vecops.BF16ToF32(kn, aux[2*(r+hd):2*(r+2*hd)])
	eps := float32(m.C.NormEps)
	kv := bf16Bytes(ly.state.Bytes(), 2*S.MaxL*DKV)
	parallelRows(T, 0, func(t int, _ []float32) {
		pos := float64(P0 + t)
		half := len(m.invFreq)
		cs, sn := make([]float32, half), make([]float32, half)
		for j, f := range m.invFreq {
			s, c := math.Sincos(f * pos)
			cs[j], sn[j] = float32(c), float32(s)
		}
		row := make([]float32, hd)
		turn := func(src []uint16, w []float32, dst []uint16) {
			for j := range row {
				row[j] = math.Float32frombits(uint32(src[j]) << 16)
			}
			rr := float32(1 / math.Sqrt(float64(Dot(row, row))/float64(hd)+float64(eps)))
			for j := range row {
				row[j] *= rr * w[j]
			}
			for j := 0; j < half; j++ {
				x0, x1 := row[j], row[j+half]
				row[j], row[j+half] = x0*cs[j]-x1*sn[j], x1*cs[j]+x0*sn[j]
			}
			PackBF16(dst, row)
		}
		for h := 0; h < S.Heads; h++ {
			q := qa[t*DQ+h*hd : t*DQ+(h+1)*hd]
			turn(q, qn, q)
		}
		for h := 0; h < S.KVHeads; h++ {
			k := qa[DQ*P+t*DKV+h*hd : DQ*P+t*DKV+(h+1)*hd]
			turn(k, kn, kv[(P0+t)*DKV+h*hd:(P0+t)*DKV+(h+1)*hd])
		}
		copy(kv[S.MaxL*DKV+(P0+t)*DKV:S.MaxL*DKV+(P0+t+1)*DKV], qa[(DQ+DKV)*P+t*DKV:(DQ+DKV)*P+(t+1)*DKV])
	})
	if err := p.qkvA.SyncToDevice(0, 2*DQ*P); err != nil {
		return err
	}
	w := DKV * 2
	if err := ly.state.SyncToDevice(P0*w, T*w); err != nil {
		return err
	}
	return ly.state.SyncToDevice(S.MaxL*w+P0*w, T*w)
}

// head is the logits of the hidden state h (before the final norm): the decode overlay's head.
func (m *F35) head(ctx context.Context, h []float32) ([]float32, error) {
	D := m.S.D
	PackBF16(bf16Bytes(m.x.Bytes(), D), h)
	if err := m.x.SyncToDevice(0, 2*D); err != nil {
		return nil, err
	}
	if m.window != nil {
		var f bonsaiai.Fence
		var err error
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
	if err := m.lg.SyncFromDevice(0, 2*m.C.VocabSize); err != nil {
		return nil, err
	}
	out := make([]float32, m.C.VocabSize)
	vecops.BF16ToF32(out, m.lg.Bytes()[:2*m.C.VocabSize])
	return out, nil
}
