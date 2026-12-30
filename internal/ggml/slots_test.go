package ggml

import (
	"math/rand/v2"
	"os"
	"runtime"
	"sort"
	"strconv"
	"sync"
	"testing"
	"time"
)

// P0 of the expert slots (docs/design/qualcomm-hexagon.md, "Expert slots on the HTP"): instead of
// a layer's 256 experts, the HTP holds a bank of a few slots a layer and the host writes the
// experts it lacks into them. Measured with Qwen4's shapes and random Q2_K weights:
//
//   - TestExpertSlotsRoundTrip: a token through 40 MoE layers in one graph (the experts chosen on
//     the HTP, as now) against a graph a layer, the host reading each layer's choice and setting
//     the next layer's slots (the round trip a slot bank needs).
//   - TestExpertSlotsWrite: writing experts into slots after the bank has been computed. The HTP
//     repacks a weight in place at the first graph-optimize that uses it (GGML_HEXAGON_RT_REPACK,
//     on by default; off, MUL_MAT_ID of Q2_K falls back to the CPU), once a tensor: bytes written
//     through ggml_backend_tensor_set after that are read as repacked ones (NaN). The repacked
//     bytes of an expert are the same at any slot of any bank, so the host writes them as they are
//     through an I8 tensor over the slot (Ctx.Over; a slot is the tensor's allocation over its slots,
//     Lib.AllocSize: Q3_K's repacked larger than its file).
const (
	sHidden  = 2048
	sFF      = 512
	sExperts = 256
	sUsed    = 8
	sSlots   = 64
)

// slotType is the experts' type: Q2_K, or SLOTS_TYPE=q3k (repacked larger than its file).
func slotType() Type {
	if os.Getenv("SLOTS_TYPE") == "q3k" {
		return Q3_K
	}
	return Q2_K
}

func envIntT(name string, def int) int {
	if v, err := strconv.Atoi(os.Getenv(name)); err == nil && v > 0 {
		return v
	}
	return def
}

// q2kExperts quantizes n random experts' gate, up and down (Qwen4's shapes) to Q2_K, in parallel.
func q2kExperts(t *testing.T, l *Lib, n int, seed uint64) (gate, up, down [][]byte) {
	t.Helper()
	ty := slotType()
	gateB := int(l.RowSize(ty, sHidden)) * sFF
	downB := int(l.RowSize(ty, sFF)) * sHidden
	gate, up, down = make([][]byte, n), make([][]byte, n), make([][]byte, n)
	// one call first: the k-quants' tables are made on the first
	if _, err := l.Quantize(ty, make([]float32, 256), make([]byte, 256), 1, 256, nil); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	next := make(chan int)
	for w := 0; w < runtime.GOMAXPROCS(0); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			src := make([]float32, sHidden*sFF)
			for e := range next {
				r := rand.New(rand.NewPCG(seed, uint64(e)))
				q := func(rows, cols, size int) []byte {
					for i := range src {
						src[i] = float32(r.NormFloat64() * 0.02)
					}
					b := make([]byte, size)
					if _, err := l.Quantize(ty, src, b, rows, cols, nil); err != nil {
						panic(err)
					}
					return b
				}
				gate[e] = q(sFF, sHidden, gateB)
				up[e] = q(sFF, sHidden, gateB)
				down[e] = q(sHidden, sFF, downB)
			}
		}()
	}
	for e := range n {
		next <- e
	}
	close(next)
	wg.Wait()
	return gate, up, down
}

// bank is a layer's experts (or slots) as the HTP holds them, in one weights buffer.
type bank struct {
	c                *Ctx
	buf              Buffer
	gate, up, down   Tensor
	router           Tensor // [hidden, experts] f16; nil for a slot bank
	n                int
	gateB, downBytes int
}

func newBank(t *testing.T, l *Lib, be Backend, n int, router bool) *bank {
	t.Helper()
	c, err := l.NewCtx(8, 1)
	if err != nil {
		t.Fatal(err)
	}
	b := &bank{c: c, n: n,
		gate: c.New3D(slotType(), sHidden, sFF, int64(n)),
		up:   c.New3D(slotType(), sHidden, sFF, int64(n)),
		down: c.New3D(slotType(), sFF, sHidden, int64(n)),
	}
	if router {
		b.router = c.New2D(F16, sHidden, sExperts)
	}
	if b.buf, err = c.Alloc(be); err != nil {
		t.Fatal(err)
	}
	l.MarkWeights(b.buf)
	t.Cleanup(func() { l.FreeBuffer(b.buf); c.Free() })
	return b
}

// fill writes experts src[0..n) into the bank whole (one write a tensor).
func (b *bank) fill(l *Lib, gate, up, down [][]byte) {
	cat := func(xs [][]byte) []byte {
		var out []byte
		for _, x := range xs[:b.n] {
			out = append(out, x...)
		}
		return out
	}
	Set(l, b.gate, cat(gate))
	Set(l, b.up, cat(up))
	Set(l, b.down, cat(down))
}

// experts is the chosen experts of x [hidden, 1] weighted by w [1, k, 1] and summed (qwen4's moe
// without its shared expert).
func experts(c *Ctx, b *bank, x, ids, w Tensor) Tensor {
	in := c.Reshape3D(x, sHidden, 1, 1)
	up := c.MulMatID(b.up, in, ids)
	gate := c.MulMatID(b.gate, in, ids)
	out := c.Mul(c.MulMatID(b.down, c.SwiGLU(gate, up), ids), w) // [hidden, k, 1]
	sum := c.View2D(out, sHidden, 1, out.Nb[2], 0)
	for i := 1; i < sUsed; i++ {
		sum = c.Add(sum, c.View2D(out, sHidden, 1, out.Nb[2], uintptr(i)*out.Nb[1]))
	}
	return sum
}

// route is the router's top k and their weights, normalized, on the device.
func route(c *Ctx, router, x Tensor) (sel, w, probs Tensor) {
	probs = c.SoftMax(c.MulMat(router, x)) // [experts, 1]
	sel = c.ArgsortTopK(probs, sUsed)      // [k, 1]
	w = c.Reshape2D(c.GetRows(c.Reshape3D(probs, 1, sExperts, 1), sel), sUsed, 1)
	w = c.Reshape3D(c.Div(w, c.SumRows(w)), 1, sUsed, 1)
	return sel, w, probs
}

func randRouter(r *rand.Rand) []uint16 { return randF16(r, sHidden*sExperts, 0.05) }

// TestExpertSlotsRoundTrip times a token through layers of experts: one graph (the experts
// chosen on the HTP) against a graph a layer with the host between (the choice read, the slots'
// ids set). SLOTS_LAYERS (40), SLOTS_TOKENS (50).
func TestExpertSlotsRoundTrip(t *testing.T) {
	l, htp, cpu := devices(t)
	layers, tokens := envIntT("SLOTS_LAYERS", 40), envIntT("SLOTS_TOKENS", 50)
	r := rand.New(rand.NewPCG(1, 2))
	t0 := time.Now()
	gate, up, down := q2kExperts(t, l, sExperts, 3)
	t.Logf("quantized %d experts (%.2f MB each) in %v", sExperts, float64(len(gate[0])+len(up[0])+len(down[0]))/1e6, time.Since(t0))

	full := newBank(t, l, htp, sExperts, true)
	full.fill(l, gate, up, down)
	Set(l, full.router, randRouter(r))
	slots := newBank(t, l, htp, sSlots, true)
	slots.fill(l, gate, up, down)
	Set(l, slots.router, randRouter(r))
	x0 := randF32(r, sHidden, 1)

	// one graph: every layer's experts chosen on the HTP (the layers share one bank's weights)
	fused := func() time.Duration {
		c, err := l.NewCtx(64, 8192)
		if err != nil {
			t.Fatal(err)
		}
		defer c.Free()
		x := c.Input(c.New2D(F32, sHidden, 1))
		y := x
		for range layers {
			sel, w, _ := route(c, full.router, y)
			y = c.Add(y, experts(c, full, y, sel, w))
		}
		g := c.Graph(8192, c.Output(y))
		s, err := l.NewScheduler([]Backend{htp, cpu}, 8192)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Free()
		if err := s.Alloc(g); err != nil {
			t.Fatal(err)
		}
		t.Logf("one graph: %d nodes, %d splits", l.Nodes(g), s.Splits())
		out := make([]float32, sHidden)
		run := func() {
			Set(l, x, x0)
			if err := s.Compute(g); err != nil {
				t.Fatal(err)
			}
			Get(l, y, out)
		}
		run() // warm: the HTP's first graph
		t1 := time.Now()
		for range tokens {
			run()
		}
		return time.Since(t1) / time.Duration(tokens)
	}()

	// a graph a layer: the slots' ids and weights in, the next layer's choice out; the residual
	// stays on the HTP in two states, one graph reading s0 and writing s1, the other the reverse
	sctx, err := l.NewCtx(4, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer sctx.Free()
	st := [2]Tensor{sctx.New2D(F32, sHidden, 1), sctx.New2D(F32, sHidden, 1)}
	sbuf, err := sctx.Alloc(htp)
	if err != nil {
		t.Fatal(err)
	}
	defer l.FreeBuffer(sbuf)

	type seg struct {
		c          *Ctx
		g          Graph
		s          *Scheduler
		ids, w     Tensor
		sel, probs Tensor
	}
	mkSeg := func(from int) *seg {
		c, err := l.NewCtx(64, 512)
		if err != nil {
			t.Fatal(err)
		}
		sg := &seg{c: c}
		sg.ids = c.Input(c.New2D(I32, sUsed, 1))
		sg.w = c.Input(c.New3D(F32, 1, sUsed, 1))
		y := c.Add(st[from], experts(c, slots, st[from], sg.ids, sg.w))
		sel, _, probs := route(c, full.router, y)
		sg.sel, sg.probs = c.Output(sel), c.Output(probs)
		sg.g = c.Graph(512, sg.sel, sg.probs, c.Cpy(y, st[1-from]))
		if sg.s, err = l.NewScheduler([]Backend{htp, cpu}, 512); err != nil {
			t.Fatal(err)
		}
		if err := sg.s.Alloc(sg.g); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { sg.s.Free(); c.Free() })
		return sg
	}
	segs := [2]*seg{mkSeg(0), mkSeg(1)}
	t.Logf("a layer's graph: %d nodes, %d splits", l.Nodes(segs[0].g), segs[0].s.Splits())

	ids := make([]int32, sUsed)
	wts := make([]float32, sUsed)
	sel := make([]int32, sUsed)
	probs := make([]float32, sExperts)
	var tCompute, tHost time.Duration
	split := func() time.Duration {
		Set(l, st[0], x0)
		for i := range ids {
			ids[i], wts[i] = int32(i), 1.0/sUsed
		}
		t1 := time.Now()
		for il := range layers {
			sg := segs[il%2]
			ta := time.Now()
			Set(l, sg.ids, ids)
			Set(l, sg.w, wts)
			tb := time.Now()
			if err := sg.s.Compute(sg.g); err != nil {
				t.Fatal(err)
			}
			tc := time.Now()
			Get(l, sg.sel, sel)
			Get(l, sg.probs, probs)
			// the host's part: weights normalized, experts mapped to slots (all hits here)
			var sum float32
			for i, e := range sel {
				wts[i] = probs[e]
				sum += wts[i]
				ids[i] = e % sSlots
			}
			for i := range wts {
				wts[i] /= sum
			}
			td := time.Now()
			tCompute += tc.Sub(tb)
			tHost += tb.Sub(ta) + td.Sub(tc)
		}
		return time.Since(t1)
	}
	split() // warm
	tCompute, tHost = 0, 0
	var total time.Duration
	for range tokens {
		total += split()
	}
	perTok := total / time.Duration(tokens)
	n := time.Duration(tokens * layers)
	t.Logf("%d layers a token, %d tokens", layers, tokens)
	t.Logf("one graph:      %v a token (%v a layer)", fused, fused/time.Duration(layers))
	t.Logf("graph a layer:  %v a token (%v a layer: compute %v, host in/out %v)", perTok, perTok/time.Duration(layers), tCompute/n, tHost/n)
	t.Logf("round trip:     %v a layer more", (perTok-fused)/time.Duration(layers))
}

// slotView is a bank's slots as I8 tensors (gate, up, down a slot), made once.
type slotView [][3]Tensor

func view(t *testing.T, l *Lib, b *bank) slotView {
	t.Helper()
	c, err := l.NewCtx(3*b.n, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(c.Free)
	// a slot's repacked bytes: the tensor's allocation over its slots (Q3_K's larger than its file)
	v := make(slotView, b.n)
	for i, tt := range []Tensor{b.gate, b.up, b.down} {
		size := l.AllocSize(b.buf, tt)
		stride := size / uintptr(b.n)
		if i == 0 {
			t.Logf("bank of %d: a tensor %d bytes in the file, %d allocated (%d a slot)", b.n, tt.Nb[2]*uintptr(b.n), size, stride)
		}
		for s := range b.n {
			x, err := c.Over(b.buf, tt, uintptr(s)*stride, int(stride))
			if err != nil {
				t.Fatal(err)
			}
			v[s][i] = x
		}
	}
	return v
}

// read and write move a slot's repacked bytes.
func (v slotView) read(l *Lib, s int) [3][]byte {
	var out [3][]byte
	for i, x := range v[s] {
		out[i] = make([]byte, x.Ne[0])
		Get(l, x, out[i])
	}
	return out
}

func (v slotView) write(l *Lib, s int, b [3][]byte) {
	for i, x := range v[s] {
		Set(l, x, b[i])
	}
}

// TestExpertSlotsWrite checks writes into a slot bank after it has been computed against the
// full bank with the same experts (both on HTP0): repacked ones (from
// the full bank's repacked experts), a second graph over the written slots; then times writes.
// SLOTS_WRITES (256).
func TestExpertSlotsWrite(t *testing.T) {
	l, htp, cpu := devices(t)
	r := rand.New(rand.NewPCG(5, 6))
	gate, up, down := q2kExperts(t, l, sExperts, 7)
	full := newBank(t, l, htp, sExperts, false)
	full.fill(l, gate, up, down)
	slots := newBank(t, l, htp, sSlots, false)
	slots.fill(l, gate, up, down) // slot s holds expert s

	xv := randF32(r, sHidden, 1)
	wv := make([]float32, sUsed)
	for i := range wv {
		wv[i] = 1.0 / sUsed
	}
	// a graph of both banks' experts; ef the full bank's, es the slots'
	type pair struct {
		c                *Ctx
		s                *Scheduler
		g                Graph
		x, idsF, idsS, w Tensor
		yF, yS           Tensor
	}
	mk := func() *pair {
		c, err := l.NewCtx(64, 512)
		if err != nil {
			t.Fatal(err)
		}
		p := &pair{c: c}
		p.x = c.Input(c.New2D(F32, sHidden, 1))
		p.idsF = c.Input(c.New2D(I32, sUsed, 1))
		p.idsS = c.Input(c.New2D(I32, sUsed, 1))
		p.w = c.Input(c.New3D(F32, 1, sUsed, 1))
		p.yF = c.Output(experts(c, full, p.x, p.idsF, p.w))
		p.yS = c.Output(experts(c, slots, p.x, p.idsS, p.w))
		p.g = c.Graph(512, p.yF, p.yS)
		if p.s, err = l.NewScheduler([]Backend{htp, cpu}, 512); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { p.s.Free(); c.Free() })
		// allocated once: this graph allocated again on its scheduler ended the DSP's session at
		// the next computation (dspqueue_read 0xd), with or without the I8 tensors
		if err := p.s.Alloc(p.g); err != nil {
			t.Fatal(err)
		}
		return p
	}
	outF, outS := make([]float32, sHidden), make([]float32, sHidden)
	run := func(p *pair, ef, es []int32) float64 {
		Set(l, p.x, xv)
		Set(l, p.idsF, ef)
		Set(l, p.idsS, es)
		Set(l, p.w, wv)
		if err := p.s.Compute(p.g); err != nil {
			t.Fatal(err)
		}
		Get(l, p.yF, outF)
		Get(l, p.yS, outS)
		return relErr(outS, outF)
	}
	check := func(what string, e float64) {
		t.Helper()
		if !(e <= 1e-6) {
			t.Errorf("%s: relative error %.3g against the full bank", what, e)
		} else {
			t.Logf("%s: relative error %.3g", what, e)
		}
	}
	ids := func(es ...int32) []int32 { return es }
	same := func(e int32) []int32 {
		v := make([]int32, sUsed)
		for i := range v {
			v[i] = e
		}
		return v
	}
	p := mk()
	ids8 := ids(0, 1, 2, 3, 4, 5, 6, 7)
	check("as filled", run(p, ids8, ids8))
	// the I8 tensors over the banks' slots
	fv, sv := view(t, l, full), view(t, l, slots)

	// (raw bytes written after the repack are read as repacked ones: NaN, or the DSP's session
	// ended, dspqueue_read 0xd; not tried here)

	// repacked bytes: the same expert repacked in the full bank and in the slots
	for _, e := range []int{0, 5, 63} {
		a, b := fv.read(l, e), sv.read(l, e)
		for i := range a {
			if string(a[i]) != string(b[i]) {
				t.Errorf("expert %d's repacked tensor %d differs between the banks", e, i)
			}
		}
	}
	// the full bank's repacked experts 100..107 into slots 0..7, and 6 into slot 9
	ef := ids(100, 101, 102, 103, 104, 105, 106, 107)
	for i, e := range ef {
		sv.write(l, i, fv.read(l, int(e)))
	}
	sv.write(l, 9, fv.read(l, 6))
	check("repacked experts 100..107 in slots 0..7", run(p, ef, ids8))
	check("repacked expert 6 in slot 9", run(p, same(6), same(9)))
	check("slots mixed (written and filled)", run(p, ids(100, 11, 102, 13, 104, 15, 6, 17), ids(0, 11, 2, 13, 4, 15, 9, 17)))
	// a second graph over the written slots: its graph-optimize does not repack them again
	check("a second graph", run(mk(), ef, ids8))
	check("the first graph again", run(p, ef, ids8))

	// write speed: a layer's misses (8) at a time into random slots, from memory
	pool := make([][3][]byte, 32)
	for i := range pool {
		pool[i] = fv.read(l, 128+i)
	}
	writes := envIntT("SLOTS_WRITES", 256)
	ds := make([]time.Duration, writes/8)
	for i := range ds {
		t1 := time.Now()
		for range 8 {
			sv.write(l, 16+r.IntN(sSlots-16), pool[r.IntN(len(pool))])
		}
		ds[i] = time.Since(t1) / 8
	}
	sort.Slice(ds, func(i, j int) bool { return ds[i] < ds[j] })
	var sum time.Duration
	for _, d := range ds {
		sum += d
	}
	mb := float64(len(gate[0])+len(up[0])+len(down[0])) / 1e6
	mean := sum / time.Duration(len(ds))
	t.Logf("writing a repacked expert (%.2f MB) into a slot: mean %v, median %v, p90 %v (%.1f GB/s)",
		mb, mean, ds[len(ds)/2], ds[len(ds)*9/10], mb/1e3/mean.Seconds())
	for _, miss := range []int{1, 2, 4} {
		t.Logf("  %d misses a layer x 40 layers: %v a token", miss, mean*time.Duration(miss*40))
	}
	check("after the timed writes (slots 0..7 untouched)", run(p, ef, ids8))
}
