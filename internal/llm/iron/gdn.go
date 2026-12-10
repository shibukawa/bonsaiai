package iron

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/llm/deltarule"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// GDN is the shape of a decode step's Gated DeltaNet run on the host (tools/amd's
// iron_qwen35.HOST_GDN, the host step "gdn"), as AMD's FastFlowLM runs it: the device projects the
// row (in_proj, in iron_gdn's column layout, before the short convolution) and z, the host runs
// the convolution, the recurrence and the gated norm, and the device's out_proj reads the result.
// The state stays in the layer's checkpoint slots in GatedDeltaRule's own layout (iron_gdn's
// state_order with the convolution's rows ahead of each column's run), so a prompt chunk and a
// check of drafts read and write it as before.
type GDN struct {
	Heads    int       `json:"heads"`     // value heads (H)
	KeyHeads int       `json:"key_heads"` // KH
	KeyDim   int       `json:"key_dim"`   // dk
	ValueDim int       `json:"value_dim"` // dv
	Columns  int       `json:"columns"`   // the operator's columns (n)
	Conv     int       `json:"conv"`      // the short convolution's taps (K)
	Eps      float32   `json:"eps"`       // the gated norm's
	Gate     string    `json:"gate"`      // z's activation: silu (Qwen3.5) or sigmoid (Qwen4)
	DtBias   []float32 `json:"dt_bias"`   // a value head's
	A        []float32 `json:"a"`         // -exp(A_log), a value head's
}

// gdnSlice is the value columns a block of the state holds (iron_gdn.SLICE).
const gdnSlice = deltarule.Slice

// gdnAlign is what a column's part of the row is rounded up to (iron_gdn.COLUMN_ALIGN).
const gdnAlign = 64

// seg is a column's part of the row (iron_gdn.column_widths).
func (g *GDN) seg() int {
	w := 2*g.KeyHeads/g.Columns*g.KeyDim + g.Heads/g.Columns*(g.ValueDim+2)
	return (w + gdnAlign - 1) / gdnAlign * gdnAlign
}

// pair is the floats of a state object pair (iron_gdn's 2 dk SLICE); run a column's floats.
func (g *GDN) pair() int { return 2 * g.KeyDim * gdnSlice }

func (g *GDN) run() int {
	hc := g.Heads / (2 * g.Columns)
	return (1 + hc*g.ValueDim/gdnSlice) * g.pair()
}

func (g *GDN) check() error {
	n := g.Columns
	switch {
	case n <= 0 || g.Heads%(2*n) != 0 || g.KeyHeads%n != 0 || g.Heads%g.KeyHeads != 0:
		return fmt.Errorf("%d heads, %d key heads on %d columns", g.Heads, g.KeyHeads, n)
	case g.ValueDim%gdnSlice != 0 || g.KeyDim <= 0:
		return fmt.Errorf("value dim %d, key dim %d", g.ValueDim, g.KeyDim)
	case g.Conv < 1 || (g.Conv-1)*g.seg() > 2*g.KeyDim*gdnSlice:
		return fmt.Errorf("%d taps of a %d-wide column", g.Conv, g.seg())
	case len(g.DtBias) != g.Heads || len(g.A) != g.Heads:
		return fmt.Errorf("%d dt_bias and %d A of %d heads", len(g.DtBias), len(g.A), g.Heads)
	case g.Gate != "silu" && g.Gate != "sigmoid":
		return fmt.Errorf("gate %q", g.Gate)
	}
	return nil
}

func sigmoid32(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }

func softplus32(x float32) float32 {
	if x > 20 {
		return x
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

// gdnCall is one decode row of a layer: the projection's row p (bf16, n seg), z (bf16, H dv), the
// taps (K rows of n seg), the slot read (in) and the one written (out: may be in), each a layer's
// state of run floats a column, and y (bf16, H dv).
type gdnCall struct {
	p, z    []byte
	taps    []float32
	in, out []float32
	y       []byte
}

// run runs the row, a column a goroutine.
func (g *GDN) runRow(c *gdnCall) {
	var wg sync.WaitGroup
	for col := 0; col < g.Columns; col++ {
		wg.Add(1)
		go func(col int) {
			defer wg.Done()
			g.column(c, col)
		}(col)
	}
	wg.Wait()
}

// gdnCol is a column's arrays of a row (column), kept between rows.
type gdnCol struct {
	win, u, qn, kn, yh, zh []float32
	tmp, half              []byte
}

var gdnCols sync.Pool

// column runs column col: its convolution (the rows before from the read slot's first pair, the
// rows ending with this one into the written one's), its value heads' recurrence on their state
// blocks, and their gated norm into y. The arithmetic is rowsRun's of one row (the same products
// in the same order), on the state a token at a time (deltarule.Block).
func (g *GDN) column(c *gdnCall, col int) {
	n, K, dk, dv := g.Columns, g.Conv, g.KeyDim, g.ValueDim
	seg, run, pair := g.seg(), g.run(), g.pair()
	kh, vh := g.KeyHeads/n, g.Heads/n
	hc, S := vh/2, dv/gdnSlice
	rep := vh / kh
	sc, _ := gdnCols.Get().(*gdnCol)
	if sc == nil || len(sc.win) != K*seg || len(sc.qn) != kh*dk || len(sc.yh) != dv {
		sc = &gdnCol{win: make([]float32, K*seg), u: make([]float32, seg), qn: make([]float32, kh*dk), kn: make([]float32, kh*dk),
			yh: make([]float32, dv), zh: make([]float32, dv), tmp: make([]byte, 2*max(seg, dv)), half: make([]byte, dk*gdnSlice*4)}
	}
	defer gdnCols.Put(sc)
	in, out := c.in[col*run:(col+1)*run], c.out[col*run:(col+1)*run]
	// the convolution's rows before the call: the first half of the pair, bf16 packed
	hist := unsafe.Slice((*byte)(unsafe.Pointer(&in[0])), dk*gdnSlice*4)
	base := col * seg
	pt := c.p[2*base : 2*(base+seg)]
	win, u, tmp := sc.win, sc.u, sc.tmp
	vecops.BF16ToF32(win[:(K-1)*seg], hist[:(K-1)*seg*2])
	vecops.BF16ToF32(win[(K-1)*seg:], pt)
	clear(u)
	for k := 0; k < K; k++ {
		flmdec.MulAdd(u, c.taps[k*n*seg+base:k*n*seg+base+seg], win[k*seg:(k+1)*seg])
	}
	// the rows ending with this one, into both halves of the written slot's pair (the read slot
	// may be the same memory: the rows are read above)
	half := sc.half
	clear(half)
	if K > 1 {
		copy(half, hist[seg*2:(K-1)*seg*2])
		copy(half[(K-2)*seg*2:], pt)
	}
	outPair := unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), pair*4)
	copy(outPair, half)
	copy(outPair[len(half):], half)
	// rounded to bf16; q, k and v then through the SiLU and rounded again (by table), a and b as
	// they are
	qk := 2 * kh * dk
	nq := qk + vh*dv
	flmdec.PackBF16(u16view(tmp, seg), u)
	flmdec.SiLURoundBF16(u[:nq], u16view(tmp, nq))
	vecops.BF16ToF32(u[nq:], tmp[2*nq:2*seg])
	q, kk, v := u[:kh*dk], u[kh*dk:qk], u[qk:nq]
	ab := u[nq:]
	qn, kn := sc.qn, sc.kn
	for h := 0; h < kh; h++ {
		var sq, sk float64
		for i := 0; i < dk; i++ {
			sq += float64(q[h*dk+i]) * float64(q[h*dk+i])
			sk += float64(kk[h*dk+i]) * float64(kk[h*dk+i])
		}
		rq := float32(1 / math.Sqrt(sq+1e-6) / math.Sqrt(float64(dk)))
		rk := float32(1 / math.Sqrt(sk+1e-6))
		for i := 0; i < dk; i++ {
			qn[h*dk+i] = q[h*dk+i] * rq
			kn[h*dk+i] = kk[h*dk+i] * rk
		}
	}
	yh, zh := sc.yh, sc.zh
	for lh := 0; lh < vh; lh++ {
		j, i := lh/hc, lh%hc
		h := col*vh + lh
		a, b := ab[2*lh], ab[2*lh+1]
		decay := float32(math.Exp(float64(g.A[h] * softplus32(a+g.DtBias[h]))))
		beta := sigmoid32(b)
		lk := lh / rep
		kv, qv := kn[lk*dk:(lk+1)*dk], qn[lk*dk:(lk+1)*dk]
		vv := v[lh*dv : (lh+1)*dv]
		for s := 0; s < S; s++ {
			off := pair + ((i*S+s)*2+j)*dk*gdnSlice
			blk := out[off : off+dk*gdnSlice]
			if &in[0] != &out[0] {
				copy(blk, in[off:off+dk*gdnSlice])
			}
			deltarule.Block(blk, kv, qv, vv[s*gdnSlice:(s+1)*gdnSlice], decay, beta, yh[s*gdnSlice:(s+1)*gdnSlice])
		}
		// the gated norm without its weight: y / rms(y) * act(z), y rounded to bf16 first
		flmdec.PackBF16(u16view(tmp, dv), yh)
		vecops.BF16ToF32(yh, tmp[:2*dv])
		var ss float64
		for e := range yh {
			ss += float64(yh[e]) * float64(yh[e])
		}
		r := float32(1 / math.Sqrt(ss/float64(dv)+float64(g.Eps)))
		zb := u16view(c.z[2*h*dv:], dv)
		if g.Gate == "sigmoid" {
			flmdec.SigmoidBF16(zh, zb)
		} else {
			flmdec.SiLUBF16(zh, zb)
		}
		for e := range yh {
			yh[e] *= r * zh[e]
		}
		flmdec.PackBF16(u16view(c.y[2*h*dv:], dv), yh)
	}
}

// gdnStep runs a decode step's host step gdn of layer h.Layer at position: its reads the
// projection's row, z and the taps, its writes y and the layer's state slots.
func (m *Model) gdnStep(v *version, h *HostStep, position int) error {
	g := h.GDN
	if g == nil || len(h.Reads) != 3 || len(h.Writes) != 2 {
		return fmt.Errorf("iron: gdn of layer %d: no shape, or %d reads and %d writes", h.Layer, len(h.Reads), len(h.Writes))
	}
	if err := g.check(); err != nil {
		return fmt.Errorf("iron: gdn of layer %d: %w", h.Layer, err)
	}
	if len(m.Manifest.Checkpoints) == 0 {
		return fmt.Errorf("iron: gdn of layer %d: no checkpoints", h.Layer)
	}
	n, seg, H, dv := g.Columns, g.seg(), g.Heads, g.ValueDim
	p, err := m.viewRegion(v, h.Reads[0], n*seg*2)
	if err != nil {
		return fmt.Errorf("iron: gdn of layer %d: %w", h.Layer, err)
	}
	z, err := m.viewRegion(v, h.Reads[1], H*dv*2)
	if err != nil {
		return fmt.Errorf("iron: gdn of layer %d: %w", h.Layer, err)
	}
	taps, err := m.gdnTaps(v, h)
	if err != nil {
		return err
	}
	slots := h.Writes[1]
	if len(slots.Shape) != 2 || slots.DType != "float32" || slots.Shape[1] != n*g.run() {
		return fmt.Errorf("iron: gdn of layer %d: slots %v %s, not of %d floats", h.Layer, slots.Shape, slots.DType, n*g.run())
	}
	all, err := m.region(v, slots)
	if err != nil {
		return err
	}
	size := slots.Shape[1] * 4
	c := m.Manifest.Checkpoints[0]
	rs, ws := stateSlot(c, position), stateSlot(c, position+1)
	if (max(rs, ws)+1)*size > len(all) {
		return fmt.Errorf("iron: gdn of layer %d: slot %d or %d past %d", h.Layer, rs, ws, slots.Shape[0])
	}
	t0 := time.Now()
	buf := m.buffer(v, slots.Argument)
	if err := buf.SyncFromDevice(slots.Offset+rs*size, size); err != nil {
		return err
	}
	t1 := time.Now()
	f32 := unsafe.Slice((*float32)(unsafe.Pointer(&all[0])), len(all)/4)
	fl := size / 4
	y, err := m.region(v, h.Writes[0])
	if err != nil {
		return err
	}
	if len(y) < H*dv*2 {
		return fmt.Errorf("iron: gdn of layer %d: %s holds fewer than %d values", h.Layer, h.Writes[0].Name, H*dv)
	}
	g.runRow(&gdnCall{p: p, z: z, taps: taps, in: f32[rs*fl : (rs+1)*fl], out: f32[ws*fl : (ws+1)*fl], y: y})
	t2 := time.Now()
	if err := buf.SyncToDevice(slots.Offset+ws*size, size); err != nil {
		return err
	}
	if err := m.buffer(v, h.Writes[0].Argument).SyncToDevice(h.Writes[0].Offset, H*dv*2); err != nil {
		return err
	}
	if devenv.On("iron.timing") {
		fmt.Fprintf(os.Stderr, "host gdn of layer %d: state in %.3f ms, row %.3f ms, out %.3f ms\n", h.Layer,
			t1.Sub(t0).Seconds()*1000, t2.Sub(t1).Seconds()*1000, time.Since(t2).Seconds()*1000)
	}
	return nil
}

// gdnTaps is the convolution's taps of h (a weight: read once a layer and kept).
func (m *Model) gdnTaps(v *version, h *HostStep) ([]float32, error) {
	m.gdnMu.Lock()
	defer m.gdnMu.Unlock()
	if t, ok := m.gdnTapsOf[h.Layer]; ok {
		return t, nil
	}
	g := h.GDN
	b, err := m.readRegion(v, h.Reads[2], g.Conv*g.Columns*g.seg()*2)
	if err != nil {
		return nil, fmt.Errorf("iron: gdn of layer %d: %w", h.Layer, err)
	}
	t := make([]float32, len(b)/2)
	vecops.BF16ToF32(t, b)
	if m.gdnTapsOf == nil {
		m.gdnTapsOf = map[int][]float32{}
	}
	m.gdnTapsOf[h.Layer] = t
	return t, nil
}

// gdnTile is the rows of a pass the recurrence takes at a time (rowsRun): a chunk's, so a part of
// a pass is one tile. Their keys, queries and values of every head (8 MB) stay in the cache
// between the two parts of a tile, and a head's own (0.5 MB) in its core's. A tile is two
// parallel parts, each of which waits some 0.2 ms for the CPUs to take it up: tiles of 128 rows
// and a third part for the norm were 24 such waits a layer, a third of the recurrence's time.
const gdnTile = 256

// gdnPass is a tile's arrays (rowsRun): by key head the normed keys and queries of its rows (a row
// of zeros after the last) and their products, by value head the values, decays and betas.
type gdnPass struct {
	kn, qn, kq []float32
	v, al, be  []float32
	rows       []gdnRows // by goroutine its arrays
}

// gdnRows is a goroutine's arrays (rowsRun): by column the convolution's window, a column's row, a
// row in bf16, and a head's outputs of a tile.
type gdnRows struct {
	win, u, y []float32
	tmp       []byte
}

// rowsRun is runRow for T rows in turn (a part of a prompt's pass on FastFlowLM's prefill overlay
// within one chunk): p holds T rows of the projection in the columns' order and y T rows of the
// output; z's row t is at t zPitch values (heads dv of it). in is the state the part reads, out
// the one it writes (which may be in).
//
// A tile of rows at a time, in two parts. The rows' own work first, over the rows: the
// convolution, the activation, the keys' and queries' norms, the decays (nothing of it reads the
// state). Then the recurrence, over the value heads: each head's blocks in turn through the
// tile's rows (deltarule.Run, a sweep of a block a token: the 16 value columns of a block are
// recurrences of their own), then the head's gated norm. A block (8 KB) so stays in the core's
// first cache through the tile, and the heads use every core: 32 heads, not 8 columns.
func (g *GDN) rowsRun(ps *gdnPass, T int, p, z []byte, zPitch int, taps []float32, in, out []float32, y []byte) {
	n, K, dk, dv := g.Columns, g.Conv, g.KeyDim, g.ValueDim
	seg, run, pair := g.seg(), g.run(), g.pair()
	kh, vh := g.KeyHeads/n, g.Heads/n
	hc, S := vh/2, dv/gdnSlice
	rep := vh / kh
	H, KH := g.Heads, g.KeyHeads
	np := n * seg
	qk := 2 * kh * dk
	if &in[0] != &out[0] {
		for col := 0; col < n; col++ {
			copy(out[col*run+pair:(col+1)*run], in[col*run+pair:(col+1)*run])
		}
	}
	// the convolution's row tau of the part (below 0: before it, from the read state's pair) of
	// column col, bf16 as it came
	rowOf := func(col, tau int) []byte {
		if tau >= 0 {
			return p[2*(tau*np+col*seg) : 2*(tau*np+(col+1)*seg)]
		}
		hist := unsafe.Slice((*byte)(unsafe.Pointer(&in[col*run])), (K-1)*seg*2)
		return hist[2*(K-1+tau)*seg : 2*(K+tau)*seg]
	}
	const Tt = gdnTile
	size := func(b *[]float32, n int) {
		if len(*b) != n {
			*b = make([]float32, n)
		}
	}
	size(&ps.kn, KH*(Tt+1)*dk)
	size(&ps.qn, KH*(Tt+1)*dk)
	size(&ps.kq, KH*Tt)
	size(&ps.v, H*Tt*dv)
	size(&ps.al, H*Tt)
	size(&ps.be, H*Tt)
	workers := runtime.NumCPU()
	if len(ps.rows) != workers || len(ps.rows[0].win) != n*K*seg {
		ps.rows = make([]gdnRows, workers)
		for w := range ps.rows {
			ps.rows[w] = gdnRows{win: make([]float32, n*K*seg), u: make([]float32, max(seg, dv)), y: make([]float32, Tt*dv),
				tmp: make([]byte, 2*max(seg, dv))}
		}
	}
	var wg sync.WaitGroup
	for t0 := 0; t0 < T; t0 += Tt {
		n1 := min(Tt, T-t0)
		// the rows' own work, the tile's rows in runs over the CPUs
		parts := min(workers, (n1+3)/4)
		for w := 0; w < parts; w++ {
			wg.Add(1)
			go func(w, a, b int) {
				defer wg.Done()
				// win: by column the window's K rows, the oldest first
				win, u, tmp := ps.rows[w].win, ps.rows[w].u, ps.rows[w].tmp
				for col := 0; col < n; col++ {
					for k := 0; k < K-1; k++ {
						vecops.BF16ToF32(win[(col*K+k)*seg:(col*K+k+1)*seg], rowOf(col, a-(K-1)+k))
					}
				}
				for t := a; t < b; t++ {
					tau := t - t0
					for col := 0; col < n; col++ {
						w := win[col*K*seg : (col+1)*K*seg]
						vecops.BF16ToF32(w[(K-1)*seg:], rowOf(col, t))
						clear(u)
						for k := 0; k < K; k++ {
							flmdec.MulAdd(u, taps[k*np+col*seg:k*np+(col+1)*seg], w[k*seg:(k+1)*seg])
						}
						// rounded to bf16; q, k and v then through the SiLU and rounded again (by
						// table), a and b as they are
						nq := qk + vh*dv
						flmdec.PackBF16(u16view(tmp, seg), u)
						flmdec.SiLURoundBF16(u[:nq], u16view(tmp, nq))
						vecops.BF16ToF32(u[nq:], tmp[2*nq:2*seg])
						copy(w, w[seg:]) // the window a row on
						q, kk, v := u[:kh*dk], u[kh*dk:qk], u[qk:qk+vh*dv]
						ab := u[qk+vh*dv:]
						for h := 0; h < kh; h++ {
							var sq, sk float64
							for i := 0; i < dk; i++ {
								sq += float64(q[h*dk+i]) * float64(q[h*dk+i])
								sk += float64(kk[h*dk+i]) * float64(kk[h*dk+i])
							}
							rq := float32(1 / math.Sqrt(sq+1e-6) / math.Sqrt(float64(dk)))
							rk := float32(1 / math.Sqrt(sk+1e-6))
							lk := col*kh + h
							qn, kn := ps.qn[(lk*(Tt+1)+tau)*dk:][:dk], ps.kn[(lk*(Tt+1)+tau)*dk:][:dk]
							for i := 0; i < dk; i++ {
								qn[i] = q[h*dk+i] * rq
								kn[i] = kk[h*dk+i] * rk
							}
							ps.kq[lk*Tt+tau] = flmdec.Dot(kn, qn)
						}
						for lh := 0; lh < vh; lh++ {
							h := col*vh + lh
							ps.al[h*Tt+tau] = float32(math.Exp(float64(g.A[h] * softplus32(ab[2*lh]+g.DtBias[h]))))
							ps.be[h*Tt+tau] = sigmoid32(ab[2*lh+1])
							copy(ps.v[(h*Tt+tau)*dv:(h*Tt+tau+1)*dv], v[lh*dv:(lh+1)*dv])
						}
					}
				}
			}(w, t0+w*n1/parts, t0+(w+1)*n1/parts)
		}
		wg.Wait()
		for lk := 0; lk < KH; lk++ { // the row after the tile's last: no token's
			clear(ps.kn[(lk*(Tt+1)+n1)*dk:][:dk])
			clear(ps.qn[(lk*(Tt+1)+n1)*dk:][:dk])
		}
		// the recurrence and the gated norm, a head at a time: its blocks in turn through the
		// tile's rows, then its rows' norms
		var next atomic.Int32
		for w := 0; w < min(workers, H); w++ {
			wg.Add(1)
			go func(w int) {
				defer wg.Done()
				yl, zh, tmp := ps.rows[w].y[:n1*dv], ps.rows[w].u[:dv], ps.rows[w].tmp[:2*dv]
				for {
					h := int(next.Add(1)) - 1
					if h >= H {
						return
					}
					col, lh := h/vh, h%vh
					j, i := lh/hc, lh%hc
					lk := col*kh + lh/rep
					kn, qn := ps.kn[lk*(Tt+1)*dk:][:(n1+1)*dk], ps.qn[lk*(Tt+1)*dk:][:(n1+1)*dk]
					for s := 0; s < S; s++ {
						off := col*run + pair + ((i*S+s)*2+j)*dk*gdnSlice
						blk := out[off : off+dk*gdnSlice]
						var ab [2 * gdnSlice]float32
						deltarule.Dots(blk, kn[:dk], qn[:dk], &ab)
						deltarule.Run(blk, dk, kn, qn, ps.v[h*Tt*dv+s*gdnSlice:], dv, ps.al[h*Tt:], ps.be[h*Tt:], ps.kq[lk*Tt:], &ab,
							yl[s*gdnSlice:], dv, n1)
					}
					// the gated norm without its weight: y / rms(y) * act(z), y rounded to bf16 first
					for tau := 0; tau < n1; tau++ {
						yh := yl[tau*dv : (tau+1)*dv]
						flmdec.PackBF16(u16view(tmp, dv), yh)
						vecops.BF16ToF32(yh, tmp)
						var ss float64
						for e := range yh {
							ss += float64(yh[e]) * float64(yh[e])
						}
						r := float32(1 / math.Sqrt(ss/float64(dv)+float64(g.Eps)))
						zb := u16view(z[2*((t0+tau)*zPitch+h*dv):], dv)
						if g.Gate == "sigmoid" {
							flmdec.SigmoidBF16(zh, zb)
						} else {
							flmdec.SiLUBF16(zh, zb)
						}
						for e := range yh {
							yh[e] *= r * zh[e]
						}
						flmdec.PackBF16(u16view(y[2*((t0+tau)*H+h)*dv:], dv), yh)
					}
				}
			}(w)
		}
		wg.Wait()
	}
	// the rows ending with the part's last, into both halves of the written state's pair (the
	// read state may be the same memory: a column's rows are gathered first)
	half := make([]byte, dk*gdnSlice*4)
	for col := 0; col < n; col++ {
		for k := 0; k < K-1; k++ {
			copy(half[2*k*seg:], rowOf(col, T-(K-1)+k))
		}
		outPair := unsafe.Slice((*byte)(unsafe.Pointer(&out[col*run])), pair*4)
		copy(outPair, half)
		copy(outPair[len(half):], half)
	}
}
