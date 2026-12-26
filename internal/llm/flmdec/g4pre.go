package flmdec

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"time"
	"unsafe"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/vecops"
	"github.com/shibukawa/bonsaiai/internal/xdna/npuseq"
)

// g4Pre is G4's prompt path on FastFlowLM's fused Gemma 4 prefill overlay (g4preseq.go): a pass of
// up to rows tokens runs each layer's projections (the layer's decode images: the same Q4_1 rows)
// and its attention on the NPU, over the decode layers' keys and values, which the host writes
// the pass's into; the norms, the rotation, the MLP's GELU, the per-layer input's product and the
// residuals on the host. The per-layer inputs' three bf16 matrices run on the overlay's bf16 mode
// (their images in pleW).
type g4Pre struct {
	k      *bonsaiai.Kernel
	rows   int
	xb, yb *bonsaiai.Buffer // a matmul's input and output (bf16)
	qb, ob *bonsaiai.Buffer // the attention's q and o (rows x heads x global head dim, bf16)
	pleW   *bonsaiai.Buffer // bf16: the per-layer model projection, then each layer's gate (padded to 384 rows) and projection
	instr  *bonsaiai.Buffer
	run    *bonsaiai.Run
	// the standalone attentions (UseAttention): head dim 512's, 256's runs and their instructions
	runA   [2]*bonsaiai.Run
	instrA *bonsaiai.Buffer
	// the 8-column GEMM (UseFastMM): its packed x, instructions and run
	kF         *bonsaiai.Kernel
	xf, instrF *bonsaiai.Buffer
	pleQ       *bonsaiai.Buffer // g4PleQImage
	runF       *bonsaiai.Run
	plpn       []float32 // per_layer_projection_norm
	norms      [][4][]float32
	qn, kn     [][]float32
	ppn        [][]float32 // post_per_layer_input_norm
	scal       []float32
}

const g4PleRows = 384 // the per-layer input gate's 256 rows padded to the matmul's least

func g4PleLayer(s G4Shape) int { return g4wStream(g4PleRows*s.D, true) + g4wStream(s.D*s.PLI, true) }

// g4PleBytes is the prefill's bf16 image (g4PleImage).
func g4PleBytes(s G4Shape) int { return g4wStream(s.Layers*s.PLI*s.D, true) + s.Layers*g4PleLayer(s) }

// g4PleOff is layer i's gate and projection in the image.
func g4PleOff(s G4Shape, i int) (gate, proj int) {
	base := g4wStream(s.Layers*s.PLI*s.D, true) + i*g4PleLayer(s)
	return base, base + g4wStream(g4PleRows*s.D, true)
}

func (m *G4) pleOff(i int) (gate, proj int) { return g4PleOff(m.S, i) }

// The per-layer inputs' matrices in Q4_1 for the 8-column GEMM (g4PleQImage): the model
// projection (layers PLI x D), then each layer's gate (PLI rows, padded with zero rows to 512)
// and projection (D x PLI, padded with zero columns to 512). The prompt's passes on the GEMM read
// them in place of the bf16 image (the fused overlay's bf16 mode and its changes of context);
// the decode steps keep the bf16.
const g4PleQFile = "g4pleq.bin"

const g4PleQPad = 512

func g4PleQLayer(s G4Shape) int { return 2 * g4PleQPad * s.D * 5 / 8 }

func g4PleQBytes(s G4Shape) int { return s.Layers*s.PLI*s.D*5/8 + s.Layers*g4PleQLayer(s) }

func g4PleQOff(s G4Shape, i int) (gate, proj int) {
	base := s.Layers*s.PLI*s.D*5/8 + i*g4PleQLayer(s)
	return base, base + g4PleQPad*s.D*5/8
}

// g4PleQImage writes the Q4_1 image of the per-layer inputs' matrices.
func g4PleQImage(ck *g4Checkpoint, s G4Shape, b []byte) error {
	w, err := ck.F32("per_layer_model_projection.weight")
	if err != nil {
		return err
	}
	putQ41(b, w, s.Layers*s.PLI, s.D, 2)
	for i := 0; i < s.Layers; i++ {
		g, pj := g4PleQOff(s, i)
		gw, err := ck.F32(fmt.Sprintf("layers.%d.per_layer_input_gate.weight", i))
		if err != nil {
			return err
		}
		putQ41(b[g:], append(gw, make([]float32, (g4PleQPad-s.PLI)*s.D)...), g4PleQPad, s.D, 2)
		pw, err := ck.F32(fmt.Sprintf("layers.%d.per_layer_projection.weight", i))
		if err != nil {
			return err
		}
		pad := make([]float32, s.D*g4PleQPad)
		for r := 0; r < s.D; r++ {
			copy(pad[r*g4PleQPad:], pw[r*s.PLI:(r+1)*s.PLI])
		}
		putQ41(b[pj:], pad, s.D, g4PleQPad, 2)
	}
	return nil
}

// UsePrompt makes the prompt path with the fused prefill overlay's kernel kP, passes of up to rows
// tokens (a multiple of 128).
func (m *G4) UsePrompt(kP *bonsaiai.Kernel, cache string, rows int) error {
	s := m.S
	if rows%128 != 0 || rows <= 0 {
		return fmt.Errorf("flmdec: prompt rows %d: a multiple of 128", rows)
	}
	p := &g4Pre{k: kP, rows: rows}
	m.pre = p
	alloc := func(n int) (*bonsaiai.Buffer, error) { return m.dev.AllocBuffer(n) }
	var err error
	maxIn := max(s.D, s.Heads*s.DHGlobal, s.Inter)
	maxOut := max(s.Heads*s.DHGlobal+2*s.KVHeads*s.DHGlobal, 2*s.Inter, s.Layers*s.PLI)
	if p.xb, err = alloc(rows * maxIn * 2); err != nil {
		return err
	}
	if p.yb, err = alloc(rows * maxOut * 2); err != nil {
		return err
	}
	if p.qb, err = alloc(rows * s.Heads * s.DHGlobal * 2); err != nil {
		return err
	}
	if p.ob, err = alloc(rows * s.Heads * s.DHGlobal * 2); err != nil {
		return err
	}
	if p.pleW, err = alloc(g4PleBytes(s)); err != nil {
		return err
	}
	if err := image(p.pleW, cachePath(cache, g4PleFile), func(b []byte) error { return g4PleImage(m.ck, s, b) }); err != nil {
		return err
	}
	// the instruction buffer: the longest sequence a pass writes (the MLP's up | gate)
	var q npuseq.Seq
	G4MMSeq(&q, rows, s.D, 2*s.Inter, 0, 0, 0, false, nil)
	n := len(q.Words())
	q.Reset()
	heads := make([]int, s.Heads)
	G4AttnSeq(&q, G4AttnFull, 0, rows, rows, heads, s.Heads, s.KVHeads, func(int) int { return 0 }, 2, 2)
	n = max(n, len(q.Words()))
	if p.instr, err = m.dev.AllocBuffer(4*n+4096, bonsaiai.WithBufferKind(bonsaiai.BufferInstructions)); err != nil {
		return err
	}
	if p.run, err = kP.NewRun(); err != nil {
		return err
	}
	// the host's weights
	get := func(n string) ([]float32, error) { return m.ck.F32(n) }
	if p.plpn, err = get("per_layer_projection_norm.weight"); err != nil {
		return err
	}
	for i := 0; i < s.Layers; i++ {
		pre := fmt.Sprintf("layers.%d.", i)
		var nm [4][]float32
		for j, n := range []string{"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"} {
			if nm[j], err = get(pre + n + ".weight"); err != nil {
				return err
			}
		}
		p.norms = append(p.norms, nm)
		qn, err := get(pre + "self_attn.q_norm.weight")
		if err != nil {
			return err
		}
		p.qn = append(p.qn, qn)
		var kn []float32
		if !s.IsSkip(i) {
			if kn, err = get(pre + "self_attn.k_norm.weight"); err != nil {
				return err
			}
		}
		p.kn = append(p.kn, kn)
		pp, err := get(pre + "post_per_layer_input_norm.weight")
		if err != nil {
			return err
		}
		p.ppn = append(p.ppn, pp)
		sc, err := get(pre + "layer_scalar")
		if err != nil {
			return err
		}
		p.scal = append(p.scal, sc[0])
	}
	return nil
}

const g4PleFile = "g4ple.bin"

// g4PleImage writes the prefill's bf16 image: the per-layer model projection (layers PLI x D),
// then each layer's input gate (PLI x D, padded with zero rows to g4PleRows) and projection (D x
// PLI), in packBF16MM's layout.
func g4PleImage(ck *g4Checkpoint, s G4Shape, b []byte) error {
	w, err := ck.F32("per_layer_model_projection.weight")
	if err != nil {
		return err
	}
	packBF16MM(b, w, s.Layers*s.PLI, s.D)
	for i := 0; i < s.Layers; i++ {
		g, pj := g4PleOff(s, i)
		gw, err := ck.F32(fmt.Sprintf("layers.%d.per_layer_input_gate.weight", i))
		if err != nil {
			return err
		}
		packBF16MM(b[g:], append(gw, make([]float32, (g4PleRows-s.PLI)*s.D)...), g4PleRows, s.D)
		pw, err := ck.F32(fmt.Sprintf("layers.%d.per_layer_projection.weight", i))
		if err != nil {
			return err
		}
		packBF16MM(b[pj:], pw, s.D, s.PLI)
	}
	return nil
}

// PromptRows is a pass's tokens at most (a decode step a token without the prompt path).
func (m *G4) PromptRows() int {
	if m.pre == nil {
		return 1
	}
	return m.pre.rows - 128
}

// Prompt runs tokens from the position: the logits after the last.
func (m *G4) Prompt(ctx context.Context, tokens []int32) ([]float32, error) {
	if m.pre == nil || len(tokens) < 8 {
		var out []float32
		var err error
		for _, t := range tokens {
			if out, err = m.Step(ctx, t, nil); err != nil {
				return nil, err
			}
		}
		return out, nil
	}
	if m.pos+len(tokens) > m.MaxL {
		return nil, fmt.Errorf("flmdec: %d tokens past %d, the caches hold %d", len(tokens), m.pos, m.MaxL)
	}
	if m.pos+len(tokens) > G4PromptMaxL { // past the prompt path's reach: decode steps
		var out []float32
		var err error
		for _, t := range tokens {
			if out, err = m.Step(ctx, t, nil); err != nil {
				return nil, err
			}
		}
		return out, nil
	}
	t0 := time.Now()
	defer func() { m.Prof.Prompt += time.Since(t0) }()
	var last []float32
	for len(tokens) > 0 {
		n := min(len(tokens), m.PromptRows())
		var err error
		if last, err = m.pass(ctx, tokens[:n]); err != nil {
			return nil, err
		}
		tokens = tokens[n:]
	}
	return last, nil
}

// mm runs the fused overlay's matmul: yb (R x dout from element yOff) = xb (R x din) times w's
// rows from byte wOff (slab: G4MMSeq's).
func (m *G4) mm(ctx context.Context, R, din, dout int, w *bonsaiai.Buffer, wOff, act int, bf bool) error {
	return m.mmAt(ctx, R, din, dout, w, wOff, 0, act, bf, nil)
}

func (m *G4) mmAt(ctx context.Context, R, din, dout int, w *bonsaiai.Buffer, wOff, yOff, act int, bf bool, slab func(int) int) error {
	p := m.pre
	var q npuseq.Seq
	G4MMSeq(&q, R, din, dout, wOff, yOff, act, bf, slab)
	return m.preRun(ctx, &q, p.yb, p.xb, w)
}

// g4PreNPU sums the prompt path's runs on the NPU (FLMDEC_PROF), g4PreT its parts by name.
var (
	g4PreNPU time.Duration
	g4PreT   = map[string]time.Duration{}
)

func g4T(name string) func() {
	if !profOn {
		return func() {}
	}
	t0 := time.Now()
	return func() { g4PreT[name] += time.Since(t0) }
}

// UseFastMM makes the passes of more than 256 rows run their Q4_1 projections on FastFlowLM's
// 8-column GEMM (kF, g4mmseq.go) in place of the fused overlay's (its rows to a multiple of 512),
// the per-layer inputs' matrices too (their Q4_1 image made into cache).
func (m *G4) UseFastMM(kF *bonsaiai.Kernel, cache string) error {
	s, p := m.S, m.pre
	if p.rows%512 != 0 {
		return fmt.Errorf("flmdec: prompt rows %d: the 8-column GEMM takes multiples of 512", p.rows)
	}
	var err error
	if p.xf, err = m.dev.AllocBuffer(g4XBFPBytes(p.rows, max(s.D, s.Heads*s.DHGlobal, s.Inter))); err != nil {
		return err
	}
	var q npuseq.Seq
	G4FastMMSeq(&q, p.rows, max(s.D, s.Inter), max(s.Inter, s.Layers*s.PLI), 0, 0, 0, nil) // the longest a pass writes
	if p.instrF, err = m.dev.AllocBuffer(4*len(q.Words())+4096, bonsaiai.WithBufferKind(bonsaiai.BufferInstructions)); err != nil {
		return err
	}
	if p.runF, err = kF.NewRun(); err != nil {
		return err
	}
	if p.pleQ, err = m.dev.AllocBuffer(g4PleQBytes(s)); err != nil {
		return err
	}
	if err := image(p.pleQ, cachePath(cache, g4PleQFile), func(b []byte) error { return g4PleQImage(m.ck, s, b) }); err != nil {
		return err
	}
	p.kF = kF
	return nil
}

// proj runs a Q4_1 projection of the layer's buffer w from byte wOff: yb (Rm x dout from element
// yOff) = act(src (Rm x din) W^T); phase 0 or 1, the up or the gate rows of the MLP's phases of
// 512 (-1: all rows). On the 8-column GEMM where it is in use and Rm a multiple of 512 (src nil:
// its x packed already, packBF16Rows).
func (m *G4) proj(ctx context.Context, src []float32, Rm, din, dout int, w *bonsaiai.Buffer, wOff, yOff, act, phase int) error {
	p := m.pre
	if p.kF != nil && Rm%512 == 0 {
		if phase != 1 && src != nil { // the gate rows read the up rows' x, packed already; nil: packed by the caller
			done := g4T("pack")
			packXBFP(p.xf.Bytes(), src, Rm, Rm, din)
			done()
			done = g4T("sync to")
			if err := p.xf.SyncToDevice(0, g4XBFPBytes(Rm, din)); err != nil {
				return err
			}
			done()
		}
		var slabs func(int) int
		if phase >= 0 {
			slabs = func(j int) int { return wOff + (j*1024+phase*512)*din*5/8 }
		}
		var q npuseq.Seq
		G4FastMMSeq(&q, Rm, din, dout, wOff, yOff, act, slabs)
		n, err := writeWords(p.instrF, &q)
		if err != nil {
			return err
		}
		if profOn {
			t0 := time.Now()
			defer func() { g4PreNPU += time.Since(t0) }()
		}
		p.runF.SetUint64(0, 3).SetBuffer(1, p.instrF).SetUint32(2, uint32(n)).SetBuffer(3, p.yb).SetBuffer(4, p.xf).SetBuffer(5, w)
		if err := p.runF.Err(); err != nil {
			return err
		}
		defer g4T("gemm run")()
		return p.runF.Run(ctx)
	}
	if err := putRows(p.xb, src, Rm, din); err != nil {
		return err
	}
	var slab func(int) int
	if phase >= 0 {
		slab = func(sl int) int { return sl/8*16 + 8*phase + sl%8 }
	}
	return m.mmAt(ctx, Rm, din, dout, w, wOff, yOff, act, false, slab)
}

// UseAttention makes the passes run their attention on FastFlowLM's standalone attentions
// (g4attnseq.go: k512 the full layers', k256 the sliding layers'), passes from multiples of 128.
func (m *G4) UseAttention(k512, k256 *bonsaiai.Kernel) error {
	p, s := m.pre, m.S
	var q npuseq.Seq
	l := s.Layer(s.Period-1, m.MaxL+128)
	l.KVInter = true
	G4Attn2Seq(&q, G4Attn512, 0, p.rows, 0, s.Heads, s.Heads/s.KVHeads, l.KVRowStride(), l.KVOff(0, true))
	var err error
	if p.instrA, err = m.dev.AllocBuffer(4*len(q.Words())+4096, bonsaiai.WithBufferKind(bonsaiai.BufferInstructions)); err != nil {
		return err
	}
	for i, k := range []*bonsaiai.Kernel{k512, k256} {
		if p.runA[i], err = k.NewRun(); err != nil {
			return err
		}
	}
	return nil
}

// fastRows is whether a pass of Rm rows runs its projections on the 8-column GEMM.
func (m *G4) fastRows(Rm int) bool { return m.pre.kF != nil && Rm%512 == 0 }

// packBF16Rows packs the GEMM's x (Rm x K) from the first valid rows of b's bf16 rows (after a
// sync), or with mul, the products of b's rows and the rows Rm x K elements on.
func (m *G4) packBF16Rows(b *bonsaiai.Buffer, valid, Rm, K int, mul bool) error {
	p := m.pre
	n := valid * K * 2
	if mul {
		n = (Rm*K + valid*K) * 2
	}
	done := g4T("sync from")
	if err := b.SyncFromDevice(0, n); err != nil {
		return err
	}
	done()
	done = g4T("bf16 pack")
	defer done()
	src := bf16s(b.Bytes())
	var g []uint16
	if mul {
		g = src[Rm*K:]
	}
	packXBFP16(p.xf.Bytes(), src[:Rm*K], g, valid, Rm, K)
	return p.xf.SyncToDevice(0, g4XBFPBytes(Rm, K))
}

func (m *G4) attnRun(ctx context.Context, run *bonsaiai.Run, q *npuseq.Seq, kv *bonsaiai.Buffer) error {
	p := m.pre
	if err := q.Err(); err != nil {
		return err
	}
	n, err := writeWords(p.instrA, q)
	if err != nil {
		return err
	}
	if profOn {
		t0 := time.Now()
		defer func() { g4PreNPU += time.Since(t0) }()
	}
	run.SetUint64(0, 3).SetBuffer(1, p.instrA).SetUint32(2, uint32(n)).SetBuffer(3, p.ob).SetBuffer(4, p.qb).SetBuffer(5, kv)
	if err := run.Err(); err != nil {
		return err
	}
	return run.Run(ctx)
}

func (m *G4) preRun(ctx context.Context, q *npuseq.Seq, a0, a1, a2 *bonsaiai.Buffer) error {
	p := m.pre
	if err := q.Err(); err != nil {
		return err
	}
	if profOn {
		t0 := time.Now()
		defer func() { g4PreNPU += time.Since(t0) }()
	}
	n, err := writeWords(p.instr, q)
	if err != nil {
		return err
	}
	p.run.SetUint64(0, 3).SetBuffer(1, p.instr).SetUint32(2, uint32(n)).SetBuffer(3, a0).SetBuffer(4, a1).SetBuffer(5, a2)
	if err := p.run.Err(); err != nil {
		return err
	}
	return p.run.Run(ctx)
}

// SetPreHidden makes the prompt passes write each layer's output for their tokens into h (layers
// + 1 rows, each of the tokens' D; h[0] left alone), the next pass's after the last's; nil stops.
func (m *G4) SetPreHidden(h [][][]float32) { m.preHidden, m.preAt = h, 0 }

func bf16s(b []byte) []uint16 { return unsafe.Slice((*uint16)(unsafe.Pointer(&b[0])), len(b)/2) }

// putRows writes rows x n of v (f32, row stride n) as bf16 into b and syncs them.
func putRows(b *bonsaiai.Buffer, v []float32, rows, n int) error {
	d := bf16s(b.Bytes())
	g4Parallel(rows, func(r int) {
		for j, x := range v[r*n : (r+1)*n] {
			d[r*n+j] = bf16(x)
		}
	})
	return b.SyncToDevice(0, rows*n*2)
}

// getRows reads rows x n bf16 of b (after a sync) as f32.
func getRows(b *bonsaiai.Buffer, dst []float32, rows, n int) error {
	done := g4T("sync from")
	if err := b.SyncFromDevice(0, rows*n*2); err != nil {
		return err
	}
	done()
	defer g4T("to f32")()
	src := b.Bytes()
	g4Parallel((rows+15)/16, func(c int) {
		lo, hi := c*16*n, min(rows, (c+1)*16)*n
		vecops.BF16ToF32(dst[lo:hi], src[2*lo:2*hi])
	})
	return nil
}

func rms(dst, x, w []float32, eps float32) {
	s := float64(Dot(x, x))
	r := float32(1 / math.Sqrt(s/float64(len(x))+float64(eps)))
	if w == nil {
		for i, v := range x {
			dst[i] = v * r
		}
		return
	}
	for i, v := range x {
		dst[i] = v * r * w[i]
	}
}

// geluTanh is the tanh GELU, 0.5 x (1 + tanh(u)) = x sigmoid(2 u), with expf32's exponent.
func geluTanh(x float32) float32 {
	z := 1.5957691216057308 * (x + 0.044715*x*x*x)
	return x / (1 + expf32(-z))
}

// expf32 is e^x in float32 (Cephes' expf: x = n ln 2 + r, a degree-5 polynomial of r; relative
// error about 2e-7), saturating past +-87.
func expf32(x float32) float32 {
	if x > 87 {
		return float32(math.Inf(1))
	}
	if x < -87 {
		return 0
	}
	n := float32(math.Floor(float64(x*1.4426950408889634 + 0.5)))
	r := x - n*0.693359375 + n*2.12194440e-4
	p := ((((1.9875691500e-4*r+1.3981999507e-3)*r+8.3334519073e-3)*r+4.1665795894e-2)*r+1.6666665459e-1)*r + 5.0000001201e-1
	e := p*r*r + r + 1
	return e * math.Float32frombits(uint32(int32(n)+127)<<23)
}

// pass runs one pass of tokens (at most PromptRows) from the position: the last one's logits.
func (m *G4) pass(ctx context.Context, tokens []int32) ([]float32, error) {
	s, p := m.S, m.pre
	D, n := s.D, len(tokens)
	// a pass starts at a multiple of the attention's q blocks: the standalone attentions' 128 for
	// a pass of more than 256 rows (a short one stays on the fused overlay, no change of context)
	alone := p.runA[0] != nil && m.pos%128+n > 256
	al := 64
	if alone {
		al = 128
	}
	a0 := m.pos / al * al
	lo := m.pos - a0 // the rows before the tokens': their keys and values kept
	R := (lo + n + al - 1) / al * al
	Rm := (R + 127) / 128 * 128 // the matmul's rows
	if p.kF != nil && R > 256 {
		Rm = (R + 511) / 512 * 512 // the 8-column GEMM's
	}
	eps := float32(m.C.NormEps)
	if eps == 0 {
		eps = 1e-6
	}
	tp := map[string]time.Duration{}
	tick := func(k string, t time.Time) { tp[k] += time.Since(t) }
	// the scaled embeddings
	X := make([]float32, Rm*D)
	sc := float32(math.Sqrt(float64(D)))
	for i, t := range tokens {
		row := X[(lo+i)*D : (lo+i+1)*D]
		vecops.BF16ToF32(row, m.embed[int(t)*2*D:(int(t)+1)*2*D])
		for j := range row {
			row[j] *= sc
		}
	}
	// the per-layer inputs: the model projection of the embeddings (D^-1/2), its norm, plus the
	// per-layer embeddings (sqrt(PLI)), times 2^-1/2
	t := time.Now()
	nP := s.Layers * s.PLI
	if m.fastRows(Rm) {
		if err := m.proj(ctx, X, Rm, D, nP, p.pleQ, 0, 0, 0, -1); err != nil {
			return nil, err
		}
	} else {
		if err := putRows(p.xb, X, Rm, D); err != nil {
			return nil, err
		}
		if err := m.mm(ctx, Rm, D, nP, p.pleW, 0, 0, true); err != nil {
			return nil, err
		}
	}
	pli := make([]float32, Rm*nP)
	if err := getRows(p.yb, pli, Rm, nP); err != nil {
		return nil, err
	}
	ps, s1, s2 := float32(math.Sqrt(float64(s.PLI))), float32(1/math.Sqrt(float64(D))), float32(1/math.Sqrt2)
	g4Parallel(n, func(i int) {
		r := lo + i
		e := make([]float32, nP)
		m.pleRow(e, tokens[i])
		for l := 0; l < s.Layers; l++ {
			v := pli[r*nP+l*s.PLI : r*nP+(l+1)*s.PLI]
			for j := range v {
				v[j] *= s1
			}
			rms(v, v, p.plpn, eps)
			for j := range v {
				v[j] = (v[j] + e[l*s.PLI+j]*ps) * s2
			}
		}
	})
	tick("ple", t)
	// the rotation of the pass's positions by layer kind: a row's cos then sin of each frequency
	var ropeTab [2][]float32
	for k := 0; k < 2; k++ {
		inv := m.inv[k]
		h := len(inv)
		t := make([]float32, 2*R*h)
		g4Parallel(R, func(r int) {
			for j, f := range inv {
				sn, c := math.Sincos(f * float64(a0+r))
				t[2*r*h+j], t[(2*r+1)*h+j] = float32(c), float32(sn)
			}
		})
		ropeTab[k] = t
	}
	A := make([]float32, Rm*max(D, 2*s.Inter, s.Heads*s.DHGlobal+2*s.KVHeads*s.DHGlobal))
	Y := make([]float32, Rm*max(2*s.Inter, s.Heads*s.DHGlobal+2*s.KVHeads*s.DHGlobal))
	for li, ly := range m.lay {
		l := ly.l
		nm := p.norms[li]
		// attention
		t = time.Now()
		g4Parallel(Rm, func(r int) { rms(A[r*D:(r+1)*D], X[r*D:(r+1)*D], nm[0], eps) })
		tick("host", t)
		t = time.Now()
		dqkv := l.DQ + 2*l.DK
		if l.Skip {
			dqkv = l.DQ
		}
		if err := m.proj(ctx, A, Rm, D, dqkv, ly.proj, 0, 0, 0, -1); err != nil {
			return nil, fmt.Errorf("flmdec: layer %d qkv: %w", li, err)
		}
		if err := getRows(p.yb, Y, Rm, dqkv); err != nil {
			return nil, err
		}
		tick("mm", t)
		t = time.Now()
		k := 0
		if !l.Local {
			k = 1
		}
		half := l.DH / 2
		cs := ropeTab[k]
		rope := func(v []float32, r int) {
			c, sn := cs[2*r*half:(2*r+1)*half], cs[(2*r+1)*half:(2*r+2)*half]
			for j := 0; j < half; j++ {
				a, b := v[j], v[j+half]
				v[j] = a*c[j] - b*sn[j]
				v[j+half] = b*c[j] + a*sn[j]
			}
		}
		qd := bf16s(p.qb.Bytes())
		kvb := bf16s(ly.kv.Bytes())
		g4Parallel(R, func(r int) {
			pos := a0 + r
			y := Y[r*dqkv : (r+1)*dqkv]
			for h := 0; h < s.Heads; h++ {
				v := y[h*l.DH : (h+1)*l.DH]
				rms(v, v, p.qn[li], eps)
				rope(v, r)
				for j, x := range v {
					qd[r*s.Heads*l.DH+h*l.DH+j] = bf16(x)
				}
			}
			if l.Skip || r < lo || r >= lo+n {
				return
			}
			for h := 0; h < s.KVHeads; h++ {
				kk := y[l.DQ+h*l.DH : l.DQ+(h+1)*l.DH]
				rms(kk, kk, p.kn[li], eps)
				rope(kk, r)
				vv := y[l.DQ+l.DK+h*l.DH : l.DQ+l.DK+(h+1)*l.DH]
				rms(vv, vv, nil, eps)
				ko, vo := l.KVOff(pos, false)+h*l.DH, l.KVOff(pos, true)+h*l.DH
				for j := 0; j < l.DH; j++ {
					kvb[ko+j] = bf16(kk[j])
					kvb[vo+j] = bf16(vv[j])
				}
			}
		})
		if err := p.qb.SyncToDevice(0, R*s.Heads*l.DH*2); err != nil {
			return nil, err
		}
		if !l.Skip {
			if l.KVInter {
				if err := ly.kv.SyncToDevice(2*l.KVOff(m.pos, false), 2*n*l.KVRowStride()); err != nil {
					return nil, err
				}
			} else {
				for _, v := range []bool{false, true} {
					if err := ly.kv.SyncToDevice(2*l.KVOff(m.pos, v), 2*n*l.DK); err != nil {
						return nil, err
					}
				}
			}
		}
		tick("host", t)
		t = time.Now()
		grp := s.Heads / s.KVHeads
		var q npuseq.Seq
		if alone {
			a, win, run := G4Attn512, 0, p.runA[0]
			if l.Local {
				a, win, run = G4Attn256, s.Window, p.runA[1]
			}
			G4Attn2Seq(&q, a, a0, a0+R, win, s.Heads, grp, l.KVRowStride(), l.KVOff(0, true))
			if err := m.attnRun(ctx, run, &q, ly.kv); err != nil {
				return nil, fmt.Errorf("flmdec: layer %d attention: %w", li, err)
			}
		} else {
			col, win := G4AttnFull, a0+R
			if l.Local {
				col, win = G4AttnSWA, s.Window
			}
			heads := make([]int, s.Heads)
			for h := range heads {
				heads[h] = h
			}
			G4AttnSeq(&q, col, a0, a0+R, win, heads, s.Heads, s.KVHeads, func(h int) int { return h / grp }, l.KVRowStride(), l.KVOff(0, true))
			if err := m.preRun(ctx, &q, p.ob, p.qb, ly.kv); err != nil {
				return nil, fmt.Errorf("flmdec: layer %d attention: %w", li, err)
			}
		}
		tick("attn", t)
		// o: the attention's rows as the matmul's input
		t = time.Now()
		if m.fastRows(Rm) {
			if err := m.packBF16Rows(p.ob, R, Rm, l.DQ, false); err != nil {
				return nil, err
			}
			if err := m.proj(ctx, nil, Rm, l.DQ, D, ly.proj, 2*l.wO, 0, 0, -1); err != nil {
				return nil, err
			}
		} else {
			if err := getRows(p.ob, A, R, l.DQ); err != nil {
				return nil, err
			}
			clear(A[R*l.DQ : Rm*l.DQ])
			if err := m.proj(ctx, A, Rm, l.DQ, D, ly.proj, 2*l.wO, 0, 0, -1); err != nil {
				return nil, err
			}
		}
		if err := getRows(p.yb, Y, Rm, D); err != nil {
			return nil, err
		}
		tick("mm", t)
		t = time.Now()
		g4Parallel(Rm, func(r int) {
			y := Y[r*D : (r+1)*D]
			rms(y, y, nm[1], eps)
			x := X[r*D : (r+1)*D]
			for j := range x {
				x[j] += y[j]
			}
			rms(A[r*D:(r+1)*D], x, nm[2], eps)
		})
		tick("host", t)
		// the MLP: the up rows, then the gate rows with the overlay's GELU (the weights' phases of
		// 512 rows each: 8 slabs of up, 8 of gate)
		t = time.Now()
		I := l.Inter
		if err := m.proj(ctx, A, Rm, D, I, ly.proj, 2*l.wUp, 0, 0, 0); err != nil {
			return nil, err
		}
		if err := m.proj(ctx, A, Rm, D, I, ly.proj, 2*l.wUp, Rm*I, 2, 1); err != nil {
			return nil, err
		}
		if m.fastRows(Rm) {
			// the down rows' x: up times gate's GELU, packed from the matmul's bf16 rows
			tick("mm", t)
			t = time.Now()
			if err := m.packBF16Rows(p.yb, Rm, Rm, I, true); err != nil {
				return nil, err
			}
			tick("host", t)
			t = time.Now()
			if err := m.proj(ctx, nil, Rm, I, D, ly.proj, 2*l.wDown, 0, 0, -1); err != nil {
				return nil, err
			}
		} else {
			if err := getRows(p.yb, Y, 2*Rm, I); err != nil {
				return nil, err
			}
			tick("mm", t)
			t = time.Now()
			g4Parallel(Rm, func(r int) {
				up, gt := Y[r*I:(r+1)*I], Y[(Rm+r)*I:(Rm+r+1)*I]
				a := A[r*I : (r+1)*I]
				for j := range a {
					a[j] = gt[j] * up[j]
				}
			})
			tick("host", t)
			t = time.Now()
			if err := m.proj(ctx, A, Rm, I, D, ly.proj, 2*l.wDown, 0, 0, -1); err != nil {
				return nil, err
			}
		}
		if err := getRows(p.yb, Y, Rm, D); err != nil {
			return nil, err
		}
		tick("mm", t)
		t = time.Now()
		g4Parallel(Rm, func(r int) {
			y := Y[r*D : (r+1)*D]
			rms(y, y, nm[3], eps)
			x := X[r*D : (r+1)*D]
			for j := range x {
				x[j] += y[j]
			}
		})
		if !m.fastRows(Rm) { // the fused overlay's gate reads x from xb
			if err := putRows(p.xb, X, Rm, D); err != nil {
				return nil, err
			}
		}
		tick("host", t)
		// the per-layer input: gelu(gate x) * pli, projected, normed, added; the layer scale
		t = time.Now()
		fast := m.fastRows(Rm)
		gRows, pIn := g4PleRows, s.PLI // the gate's rows, the projection's in-features
		if fast {
			gRows, pIn = g4PleQPad, g4PleQPad
			gOff, _ := g4PleQOff(s, li)
			if err := m.proj(ctx, X, Rm, D, gRows, p.pleQ, gOff, 0, 2, -1); err != nil {
				return nil, err
			}
		} else {
			gOff, _ := m.pleOff(li)
			if err := m.mm(ctx, Rm, D, gRows, p.pleW, gOff, 2, true); err != nil {
				return nil, err
			}
		}
		if err := getRows(p.yb, Y, Rm, gRows); err != nil {
			return nil, err
		}
		g4Parallel(Rm, func(r int) {
			a := A[r*pIn : (r+1)*pIn]
			pl := pli[r*nP+li*s.PLI:]
			for j := 0; j < s.PLI; j++ {
				a[j] = Y[r*gRows+j] * pl[j]
			}
			clear(a[s.PLI:])
		})
		if fast {
			_, pOff := g4PleQOff(s, li)
			if err := m.proj(ctx, A, Rm, pIn, D, p.pleQ, pOff, 0, 0, -1); err != nil {
				return nil, err
			}
		} else {
			_, pOff := m.pleOff(li)
			if err := putRows(p.xb, A, Rm, s.PLI); err != nil {
				return nil, err
			}
			if err := m.mm(ctx, Rm, s.PLI, D, p.pleW, pOff, 0, true); err != nil {
				return nil, err
			}
		}
		if err := getRows(p.yb, Y, Rm, D); err != nil {
			return nil, err
		}
		g4Parallel(Rm, func(r int) {
			y := Y[r*D : (r+1)*D]
			rms(y, y, p.ppn[li], eps)
			x := X[r*D : (r+1)*D]
			for j := range x {
				x[j] = (x[j] + y[j]) * p.scal[li]
			}
		})
		tick("ple", t)
		if m.preHidden != nil {
			for i := 0; i < n; i++ {
				copy(m.preHidden[li+1][m.preAt+i], X[(lo+i)*D:(lo+i+1)*D])
			}
		}
	}
	m.pos += n
	m.preAt += n
	if profOn {
		fmt.Printf("g4 pass %d rows: %v; npu runs %v\n  parts %v\n", n, tp, g4PreNPU, g4PreT)
		g4PreNPU = 0
		clear(g4PreT)
	}
	// the last token's logits: the decode head over its hidden state
	xb := m.x.Bytes()
	last := X[(lo+n-1)*D : (lo+n)*D]
	for j, v := range last {
		binary.LittleEndian.PutUint16(xb[2*j:], bf16(v))
	}
	if err := m.x.SyncToDevice(0, 2*D); err != nil {
		return nil, err
	}
	if err := m.lmRun.Run(ctx); err != nil {
		return nil, err
	}
	if err := m.lg.SyncFromDevice(0, 2*s.Vocab); err != nil {
		return nil, err
	}
	out := make([]float32, s.Vocab)
	vecops.BF16ToF32(out, m.lg.Bytes()[:2*s.Vocab])
	return out, nil
}

func (p *g4Pre) close() []error {
	var errs []error
	if p.run != nil {
		errs = append(errs, p.run.Close())
	}
	for _, r := range append([]*bonsaiai.Run{p.runF}, p.runA[:]...) {
		if r != nil {
			errs = append(errs, r.Close())
		}
	}
	for _, b := range []*bonsaiai.Buffer{p.xb, p.yb, p.qb, p.ob, p.pleW, p.instr, p.xf, p.instrF, p.instrA, p.pleQ} {
		if b != nil {
			errs = append(errs, b.Close())
		}
	}
	return errs
}
