package flmdec

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"sync"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm/nemotronh"
	"github.com/shibukawa/bonsaiai/internal/xdna"
)

// NHModel is a Nemotron-H model's decode step: on the overlay (E), or with Ref its products on the
// host from the checkpoint's own weights (a reference of the same host code).
type NHModel struct {
	L      *NHLayout
	E      *Engine
	Ref    NHProducts // not nil: the products on the host (NHRef)
	layers []*nhLayer
	lm     *bonsaiai.Buffer
	lmA    uint64
	// embed gives a token's row (D)
	embed   func(tok int32, dst []float32) error
	outNorm []float32
	Prof    Prof
	// Context is the sequence's positions at most (an export's)
	Context int
	pos     int
	x, xn   []float32
	pps     []*nhPrompt // the prompt's passes' runners (UsePrompt)
	chk     *nhCheck    // the check of drafts not yet committed
	profMu  sync.Mutex
}

type nhLayer struct {
	kind        byte
	buf, up, dn *bonsaiai.Buffer
	a, upA, dnA uint64
	norm        []float32
	mamba       *nhMamba
	attn        *nhAttn
	router      *nhRouter
}

// NHProducts is the products NHModel's host code calls: the dense ones by layer (the head's is
// layer -1), a mixture's experts (the chosen ids and weights: the sum of the weighted experts and
// the shared one).
type NHProducts interface {
	Dense(i int, which string, x []float32) ([]float32, error)
	MoE(i int, xn []float32, ids []int, w []float32) ([]float32, error)
}

// NHOptions are LoadNH's.
type NHOptions struct {
	// Cache holds the device images (nh-layerNN.bin, nh-upNN.bin, nh-dnNN.bin, nh-lm.bin), made
	// from the weights where missing
	Cache string
	Log   func(string, ...any)
}

// NHEmbedQ8 is a token table of GGUF Q8_0 rows (32 values a block: an fp16 scale, 32 int8).
func NHEmbedQ8(tab []byte, D int) func(int32, []float32) error {
	row := D / 32 * 34
	return func(tok int32, dst []float32) error {
		if int(tok) < 0 || (int(tok)+1)*row > len(tab) {
			return fmt.Errorf("flmdec: token %d past the table", tok)
		}
		b := tab[int(tok)*row:]
		for k := 0; k < D/32; k++ {
			d := f16To32(binary.LittleEndian.Uint16(b[34*k:]))
			for j := 0; j < 32; j++ {
				dst[32*k+j] = d * float32(int8(b[34*k+2+j]))
			}
		}
		return nil
	}
}

func f16To32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	e := int(h>>10) & 31
	m := uint32(h & 1023)
	switch {
	case e == 0 && m == 0:
		return math.Float32frombits(sign)
	case e == 0:
		for m&1024 == 0 {
			m <<= 1
			e--
		}
		e++
		m &= 1023
	case e == 31:
		return math.Float32frombits(sign | 0xFF<<23 | m<<13)
	}
	return math.Float32frombits(sign | uint32(e+112)<<23 | m<<13)
}

// NewNHHost makes the model's host part (norms, Mamba-2, attention caches, routers) from the
// weights; LoadNH puts its products on the overlay, or set Ref.
func NewNHHost(c *nemotronh.Config, w NHWeights, embed func(int32, []float32) error) (*NHModel, error) {
	return NewNHHostQ(c, NHQuant{}, w, embed)
}

// NewNHHostQ is NewNHHost with the dense matrices q says in Q4_K.
func NewNHHostQ(c *nemotronh.Config, q NHQuant, w NHWeights, embed func(int32, []float32) error) (*NHModel, error) {
	l, err := NewNHLayoutQ(c, q)
	if err != nil {
		return nil, err
	}
	m := &NHModel{L: l, embed: embed}
	if m.outNorm, err = w.F32("output_norm.weight"); err != nil {
		return nil, err
	}
	for i := 0; i < c.NumLayers; i++ {
		ly := &nhLayer{kind: c.Kind(i)}
		if ly.norm, err = w.F32(nhName(i, "attn_norm.weight")); err != nil {
			return nil, err
		}
		switch ly.kind {
		case nemotronh.Mamba:
			if ly.mamba, err = newNHMamba(c, w, i); err != nil {
				return nil, err
			}
		case nemotronh.Attention:
			ly.attn = &nhAttn{c: c}
		case nemotronh.MoELayer:
			r := &nhRouter{k: c.TopK, scale: float32(c.RoutedScale)}
			if r.W, err = w.F32(nhName(i, "ffn_gate_inp.weight")); err != nil {
				return nil, err
			}
			if r.bias, err = w.F32(nhName(i, "exp_probs_b.bias")); err != nil {
				return nil, err
			}
			ly.router = r
		default:
			return nil, fmt.Errorf("flmdec: layer %d of kind %c", i, ly.kind)
		}
		m.layers = append(m.layers, ly)
	}
	m.x, m.xn = make([]float32, l.D), make([]float32, l.KD)
	return m, nil
}

// LoadNH puts the model's products on the overlay (k: overlay.Qwen4Decode's kernel), the device
// images read from o.Cache or made there from w (nil: they must be there, an export's).
func (m *NHModel) LoadNH(ctx context.Context, dev *bonsaiai.Device, k *bonsaiai.Kernel, w NHWeights, o NHOptions) error {
	l := m.L
	var err error
	if w == nil {
		w = nhNoWeights{}
	}
	if m.E, err = NewEngineIO(dev, k, 60000, NHIoSize); err != nil {
		return err
	}
	if err := os.MkdirAll(o.Cache, 0o755); err != nil {
		return err
	}
	for i, ly := range m.layers {
		t := time.Now()
		size := map[byte]int{nemotronh.Mamba: l.MBytes, nemotronh.Attention: l.ABytes, nemotronh.MoELayer: l.EBytes}[ly.kind]
		if ly.buf, err = dev.AllocBuffer(size); err != nil {
			return err
		}
		if err := image(ly.buf, cachePath(o.Cache, nhLayerFile(i)), func(b []byte) error { return l.LayerImage(w, i, b) }); err != nil {
			return err
		}
		up, dn := ly.buf, ly.buf
		if ly.kind == nemotronh.MoELayer {
			E := l.C.NumExperts
			if ly.up, err = dev.AllocBuffer(E*l.UpE + PkSlack); err != nil {
				return err
			}
			if ly.dn, err = dev.AllocBuffer(E*l.DnE + PkSlack); err != nil {
				return err
			}
			var dnImg []byte
			if err := image(ly.up, cachePath(o.Cache, nhUpFile(i)), func(b []byte) error {
				dnImg = make([]byte, ly.dn.Size())
				return l.ExpertImages(w, i, b, dnImg)
			}); err != nil {
				return err
			}
			if err := image(ly.dn, cachePath(o.Cache, nhDnFile(i)), func(b []byte) error {
				if dnImg == nil {
					up := make([]byte, ly.up.Size())
					return l.ExpertImages(w, i, up, b)
				}
				copy(b, dnImg)
				return nil
			}); err != nil {
				return err
			}
			up, dn = ly.up, ly.dn
		}
		a, err := m.E.Capture(ctx, ly.buf, up, dn)
		if err != nil {
			return err
		}
		ly.a, ly.upA, ly.dnA = a[0], a[1], a[2]
		if o.Log != nil {
			o.Log("layer %d of %d (%c) in %v", i+1, len(m.layers), ly.kind, time.Since(t).Round(time.Millisecond))
		}
	}
	if m.lm, err = dev.AllocBuffer(l.LMBytes()); err != nil {
		return err
	}
	if err := image(m.lm, cachePath(o.Cache, nhLMFile), func(b []byte) error { return l.HeadImage(w, b) }); err != nil {
		return err
	}
	a, err := m.E.Capture(ctx, m.lm, m.lm, m.lm)
	if err != nil {
		return err
	}
	m.lmA = a[0]
	return nil
}

// nhNoWeights is an export's: its images are all there.
type nhNoWeights struct{}

func (nhNoWeights) F32(name string) ([]float32, error) {
	return nil, fmt.Errorf("flmdec: an image of the export missing (%s)", name)
}
func (nhNoWeights) Expert(name string, e, rows, cols int) ([]float32, error) {
	return nil, fmt.Errorf("flmdec: an image of the export missing (%s)", name)
}

// Close frees the model's device parts.
func (m *NHModel) Close() error {
	if m.E != nil {
		m.E.End(context.Background())
		m.E.Close()
	}
	for _, ly := range m.layers {
		for _, b := range []*bonsaiai.Buffer{ly.buf, ly.up, ly.dn} {
			if b != nil {
				b.Close()
			}
		}
	}
	if m.lm != nil {
		m.lm.Close()
	}
	for _, p := range m.pps {
		p.pre.Close()
	}
	return nil
}

// Reset starts a new sequence.
func (m *NHModel) Reset() {
	m.pos = 0
	for _, ly := range m.layers {
		if ly.mamba != nil {
			ly.mamba.reset()
		}
		if ly.attn != nil {
			ly.attn.reset()
		}
	}
}

// Pos is the next position.
func (m *NHModel) Pos() int { return m.pos }

func (m *NHModel) exec(ctx context.Context, ps ...*Phase) error {
	t := time.Now()
	err := m.E.Exec(ctx, ps...)
	m.Prof.NPU += time.Since(t)
	return err
}

// part adds the time since t to the part name (FLMDEC_PROF=1) and returns now.
func (m *NHModel) part(name string, t time.Time) time.Time {
	if !profOn {
		return t
	}
	now := time.Now()
	m.profMu.Lock()
	defer m.profMu.Unlock()
	if m.Prof.Parts == nil {
		m.Prof.Parts = map[string]time.Duration{}
	}
	m.Prof.Parts[name] += now.Sub(t)
	return now
}

func (m *NHModel) flush(off, n int) { xdna.FlushCPU(m.E.IO.Bytes()[off : off+n]) }

// dense runs round r at device address wa on x (at least r.K values, zeros past the real ones).
func (m *NHModel) dense(ctx context.Context, r *Round, wa uint64, x []float32) ([]float32, error) {
	io := m.E.IO.Bytes()
	r.WriteHeaders(io, IoHDR, x)
	m.flush(IoHDR, r.S*r.XU*Unit)
	if err := m.exec(ctx, m.E.RoundPhase(r, wa, IoYD, 0, 0, 0)); err != nil {
		return nil, err
	}
	m.flush(IoYD, r.YBytes())
	y := make([]float32, r.N)
	r.Gather(io, IoYD, r.G, y)
	if checkOn {
		var buf []byte
		if wa == m.lmA {
			buf = m.lm.Bytes()
		} else {
			for _, ly := range m.layers {
				if ly.a == wa {
					buf = ly.buf.Bytes()
				}
			}
		}
		checkLog(fmt.Sprintf("nh dense %dx%d", r.N, r.K), relDiff(y, r.CPU(buf, x)))
	}
	return y, nil
}

// denseQ4 runs Q4_K product q at device address wa on x (at least q.K values).
func (m *NHModel) denseQ4(ctx context.Context, q *Q4R, wa uint64, buf []byte, x []float32) ([]float32, error) {
	io := m.E.IO.Bytes()
	q.headers(io, IoHDR, x)
	m.flush(IoHDR, q.HeaderBytes())
	y := func(j int) int { return IoYD + j*q.maxG()*yBytes }
	p := &Phase{}
	var s2mm []Entry
	q.phase(m.E, p, &s2mm, IoHDR, wa, y, func(rr int) int { return 12 + rr })
	p.E = append(p.E, s2mm...)
	if err := m.exec(ctx, p); err != nil {
		return nil, err
	}
	m.flush(IoYD, len(q.Chans)*q.maxG()*yBytes)
	out := make([]float32, q.N)
	q.gather(io, y, out)
	if checkOn {
		checkLog(fmt.Sprintf("nh dense q4 %dx%d", q.N, q.K), relDiff(out, q.cpu(buf, x)))
	}
	return out, nil
}

// Dense is the overlay's product (NHProducts).
func (m *NHModel) Dense(i int, which string, x []float32) ([]float32, error) {
	ctx := context.Background()
	if i < 0 {
		if q := m.L.LMQ; q != nil {
			return m.denseQ4(ctx, q, m.lmA, m.lm.Bytes(), x)
		}
		return m.dense(ctx, m.L.LM, m.lmA, x)
	}
	ly, l := m.layers[i], m.L
	if which == "in" && l.MInQ != nil {
		return m.denseQ4(ctx, l.MInQ, ly.a, ly.buf.Bytes(), x)
	}
	r := map[string]*Round{"in": l.MIn, "out": l.MOut, "qkv": l.AQKV, "o": l.AO}[which]
	if len(x) < r.K {
		x = append(append(make([]float32, 0, r.K), x...), make([]float32, r.K-len(x))...)
	}
	return m.dense(ctx, r, ly.a, x)
}

// split gives channel j of n its count of total (the first total % n one more) and start.
func split(total, n, j int) (start, cnt int) {
	q, r := total/n, total%n
	cnt = q
	if j < r {
		cnt++
	}
	start = j*q + min(j, r)
	return
}

func ctlOf(c int, bd int, flags uint32) uint32 { return pctl(c%8, c/8, uint32(bd), flags) }

// moePhases writes the mixture's phase A (its headers written here, x = xn) or B (the routed
// experts' inputs h, the shared one's hs): the routed experts on nhRouted, the shared on nhShared.
func (m *NHModel) moePhaseA(ly *nhLayer, ids []int) *Phase {
	l, e := m.L, m.E
	io := e.IO.Bytes()
	nr := len(nhRouted)
	total := len(ids) * l.UpPairs
	q := total / nr
	pu := (l.KD / 256) * nhUpNB * Unit // a pair's bytes
	xu := (XOff + l.KD*2 + Unit - 1) / Unit
	hdr := func(G int) int {
		if G == q {
			return nhHA + 2*Unit
		}
		return nhHA
	}
	writeHeader(io[nhHA:nhHA+xu*Unit], opGEMVQ4K, q+1, l.KD/256, nhUpNB, m.xn, l.KD)
	writeHeader(io[nhHA+2*Unit:nhHA+(2+xu)*Unit], opGEMVQ4K, q, l.KD/256, nhUpNB, m.xn, l.KD)
	if l.SHUQ != nil {
		l.SHUQ.headers(io, nhHA+4*Unit, m.xn)
	} else {
		l.SHU.WriteHeader(io, nhHA+4*Unit, m.xn)
	}
	m.flush(nhHA, 8*Unit)
	p := &Phase{}
	var s2mm []Entry
	for j, c := range nhRouted {
		st, cnt := split(total, nr, j)
		rr := c / 8
		p.E = append(p.E, Entry{ctlOf(c, 2*rr, 0), uint32(xu * Unit / 4), e.dIO + uint64(hdr(cnt))})
		bds := []int{12 + rr, 14 + rr}
		for v, s := st, 0; v < st+cnt; s++ {
			k, p0 := v/l.UpPairs, v%l.UpPairs
			n := min(st+cnt-v, l.UpPairs-p0)
			p.E = append(p.E, Entry{ctlOf(c, bds[s], 0), uint32(n * pu / 4), ly.upA + uint64(ids[k]*l.UpE+p0*pu)})
			v += n
		}
		y := nhYA + c*nhYSlot*yBytes
		s2mm = append(s2mm, Entry{ctlOf(c, 8+rr, eS2MM), uint32(cnt * YUnit), e.dIO + uint64(y)})
		p.Sent = append(p.Sent, y+(cnt-1)*yBytes+95*4)
	}
	if l.SHUQ != nil {
		l.SHUQ.phase(e, p, &s2mm, nhHA+4*Unit, ly.a, func(j int) int { return nhYA + nhShared[j]*nhYSlot*yBytes }, func(rr int) int { return 12 + rr })
	}
	for j, c := range nhShared {
		if l.SHUQ != nil {
			break
		}
		rr := c / 8
		p.E = append(p.E, Entry{ctlOf(c, 2*rr, 0), uint32(l.SHU.XU * Unit / 4), e.dIO + uint64(nhHA+4*Unit)},
			Entry{ctlOf(c, 2*rr+1, ePack), l.SHU.PkWords, ly.a + uint64(l.SHU.WOff+j*l.SHU.WCh)})
		y := nhYA + c*nhYSlot*yBytes
		s2mm = append(s2mm, Entry{ctlOf(c, 8+rr, eS2MM), uint32(l.SHU.G * YUnit), e.dIO + uint64(y)})
		p.Sent = append(p.Sent, y+(l.SHU.G-1)*yBytes+95*4)
	}
	p.E = append(p.E, s2mm...)
	return p
}

func (m *NHModel) moePhaseB(ly *nhLayer, ids []int, h [][]float32, hs []float32) *Phase {
	l, e := m.L, m.E
	io := e.IO.Bytes()
	nr := len(nhRouted)
	total := len(ids) * l.DnTrips
	nc := l.KFF / 256
	tu := nc * nhDnNB * Unit
	p := &Phase{}
	var s2mm []Entry
	for j, c := range nhRouted {
		st, cnt := split(total, nr, j)
		rr := c / 8
		bds := [2][2]int{{2 * rr, 12 + rr}, {4 + rr, 14 + rr}}
		for v, s := st, 0; v < st+cnt; s++ {
			k, t0 := v/l.DnTrips, v%l.DnTrips
			n := min(st+cnt-v, l.DnTrips-t0)
			at := nhHB + (2*j+s)*Unit
			writeHeader(io[at:at+Unit], opGEMVQ4K, n, nc, nhDnNB, h[k], l.KFF)
			p.E = append(p.E, Entry{ctlOf(c, bds[s][0], 0), Unit / 4, e.dIO + uint64(at)},
				Entry{ctlOf(c, bds[s][1], 0), uint32(n * tu / 4), ly.dnA + uint64(ids[k]*l.DnE+t0*tu)})
			v += n
		}
		y := nhYB + c*nhYSlot*yBytes
		s2mm = append(s2mm, Entry{ctlOf(c, 8+rr, eS2MM), uint32(cnt * YUnit), e.dIO + uint64(y)})
		p.Sent = append(p.Sent, y+(cnt-1)*yBytes+95*4)
	}
	sh := nhHB + 20*Unit
	if l.SHDQ != nil {
		l.SHDQ.headers(io, sh, hs)
		l.SHDQ.phase(e, p, &s2mm, sh, ly.a, func(j int) int { return nhYB + nhShared[j]*nhYSlot*yBytes }, func(rr int) int { return 12 + rr })
	} else {
		l.SHD.WriteHeader(io, sh, hs)
	}
	m.flush(nhHB, 24*Unit)
	for j, c := range nhShared {
		if l.SHDQ != nil {
			break
		}
		rr := c / 8
		p.E = append(p.E, Entry{ctlOf(c, 2*rr, 0), uint32(l.SHD.XU * Unit / 4), e.dIO + uint64(sh)},
			Entry{ctlOf(c, 2*rr+1, ePack), l.SHD.PkWords, ly.a + uint64(l.SHD.WOff+j*l.SHD.WCh)})
		y := nhYB + c*nhYSlot*yBytes
		s2mm = append(s2mm, Entry{ctlOf(c, 8+rr, eS2MM), uint32(l.SHD.G * YUnit), e.dIO + uint64(y)})
		p.Sent = append(p.Sent, y+(l.SHD.G-1)*yBytes+95*4)
	}
	p.E = append(p.E, s2mm...)
	return p
}

// MoE is the overlay's mixture (NHProducts): phase A, relu² on the host, phase B.
func (m *NHModel) MoE(i int, xn []float32, ids []int, w []float32) ([]float32, error) {
	ctx := context.Background()
	ly, l := m.layers[i], m.L
	if &xn[0] != &m.xn[0] {
		copy(m.xn, xn)
	}
	if err := m.exec(ctx, m.moePhaseA(ly, ids)); err != nil {
		return nil, err
	}
	io := m.E.IO.Bytes()
	m.flush(nhYA, Channels*nhYSlot*yBytes)
	nr := len(nhRouted)
	up := make([][]float32, len(ids))
	for k := range up {
		up[k] = make([]float32, l.KFF)
	}
	for j, c := range nhRouted {
		st, cnt := split(len(ids)*l.UpPairs, nr, j)
		y := nhYA + c*nhYSlot*yBytes
		for g := 0; g < cnt; g++ {
			k, pp := (st+g)/l.UpPairs, (st+g)%l.UpPairs
			copy(up[k][pp*64:pp*64+64], f32s(io, y+g*yBytes, 64))
		}
	}
	shu := make([]float32, l.KSF)
	if l.SHUQ != nil {
		l.SHUQ.gather(io, func(j int) int { return nhYA + nhShared[j]*nhYSlot*yBytes }, shu)
	} else {
		l.SHU.Gather(io, func(j int) int { return nhYA + nhShared[j]*nhYSlot*yBytes }, shu)
	}
	if checkOn {
		m.checkUp(ly, ids, up, shu)
	}
	for k := range up {
		relu2(up[k][:l.FF], up[k][:l.FF])
	}
	relu2(shu[:l.SF], shu[:l.SF])
	if err := m.exec(ctx, m.moePhaseB(ly, ids, up, shu)); err != nil {
		return nil, err
	}
	m.flush(nhYB, Channels*nhYSlot*yBytes)
	out := make([]float32, l.D)
	if l.SHDQ != nil {
		l.SHDQ.gather(io, func(j int) int { return nhYB + nhShared[j]*nhYSlot*yBytes }, out)
	} else {
		l.SHD.Gather(io, func(j int) int { return nhYB + nhShared[j]*nhYSlot*yBytes }, out)
	}
	var dn [][]float32
	if checkOn {
		dn = make([][]float32, len(ids))
		for k := range dn {
			dn[k] = make([]float32, l.D)
		}
	}
	for j, c := range nhRouted {
		st, cnt := split(len(ids)*l.DnTrips, nr, j)
		y := nhYB + c*nhYSlot*yBytes
		for g := 0; g < cnt; g++ {
			k, t := (st+g)/l.DnTrips, (st+g)%l.DnTrips
			v := f32s(io, y+g*yBytes, 32*nhDnNB)
			for r, f := range v {
				out[32*nhDnNB*t+r] += w[k] * f
			}
			if dn != nil {
				copy(dn[k][32*nhDnNB*t:], v)
			}
		}
	}
	if checkOn {
		m.checkDown(ly, ids, up, shu, dn)
	}
	return out, nil
}

// Step runs token at the next position: the logits.
func (m *NHModel) Step(ctx context.Context, token int32) ([]float32, error) {
	t0 := time.Now()
	npu0 := m.Prof.NPU
	p := NHProducts(m)
	if m.Ref != nil {
		p = m.Ref
	}
	l := m.L
	x := m.x
	if err := m.embed(token, x); err != nil {
		return nil, err
	}
	xn := m.xn
	t := time.Now()
	for i, ly := range m.layers {
		nhRMSNorm(xn[:l.D], x, ly.norm, float32(l.C.NormEps))
		var out []float32
		var err error
		switch ly.kind {
		case nemotronh.Mamba:
			var in []float32
			t = m.part("norms", t)
			if in, err = p.Dense(i, "in", xn); err == nil {
				t = m.part("mamba in", t)
				y := ly.mamba.step(in)
				t = m.part("mamba host", t)
				out, err = p.Dense(i, "out", y)
				t = m.part("mamba out", t)
			}
		case nemotronh.Attention:
			var qkv []float32
			t = m.part("norms", t)
			if qkv, err = p.Dense(i, "qkv", xn); err == nil {
				t = m.part("attn qkv", t)
				o := ly.attn.step(qkv, m.pos)
				t = m.part("attn host", t)
				out, err = p.Dense(i, "o", o)
				t = m.part("attn o", t)
			}
		case nemotronh.MoELayer:
			t = m.part("norms", t)
			ids, w := ly.router.route(xn)
			t = m.part("router", t)
			out, err = p.MoE(i, xn, ids, w)
			t = m.part("moe", t)
		}
		if err != nil {
			return nil, fmt.Errorf("flmdec: layer %d: %w", i, err)
		}
		for j := range x {
			x[j] += out[j]
		}
	}
	nhRMSNorm(xn[:l.D], x, m.outNorm, float32(l.C.NormEps))
	lg, err := p.Dense(-1, "lm", xn)
	if err != nil {
		return nil, err
	}
	t = m.part("head", t)
	if m.E != nil && m.Ref == nil {
		if err := m.E.End(ctx); err != nil {
			return nil, err
		}
	}
	m.pos++
	m.Prof.Step += time.Since(t0)
	_ = npu0
	return lg[:l.C.VocabSize], nil
}

// checkUp and checkDown recompute the mixture's products on the host from the same units.
func (m *NHModel) checkUp(ly *nhLayer, ids []int, up [][]float32, shu []float32) {
	l := m.L
	nc := l.KD / 256
	xb := make([]float32, l.KD)
	for j := range xb {
		xb[j] = roundBF16(m.xn[j])
	}
	var worst float64
	for k, e := range ids {
		want := make([]float32, l.FF)
		for row := 0; row < l.FF; row++ {
			p, b, r := row/64, (row%64)/32, row%32
			var acc float32
			for cb := 0; cb < nc; cb++ {
				u := ly.up.Bytes()[e*l.UpE+((p*nc+cb)*nhUpNB+b)*Unit:]
				for col := 0; col < 256; col++ {
					acc += Q4KWeight(u, r, col) * xb[256*cb+col]
				}
			}
			want[row] = acc
		}
		worst = max(worst, relDiff(up[k][:l.FF], want))
	}
	checkLog("nh experts up", worst)
	if l.SHUQ != nil {
		checkLog("nh shared up q4", relDiff(shu[:l.SF], l.SHUQ.cpu(ly.buf.Bytes(), m.xn)))
	} else {
		checkLog("nh shared up", relDiff(shu[:l.SF], subCPU(l.SHU, ly.buf.Bytes(), m.xn)))
	}
}

func (m *NHModel) checkDown(ly *nhLayer, ids []int, h [][]float32, hs []float32, dn [][]float32) {
	l := m.L
	nc := l.KFF / 256
	var worst float64
	for k, e := range ids {
		want := make([]float32, l.D)
		for row := 0; row < l.D; row++ {
			t, b, r := row/(32*nhDnNB), (row%(32*nhDnNB))/32, row%32
			var acc float32
			for cb := 0; cb < nc; cb++ {
				u := ly.dn.Bytes()[e*l.DnE+((t*nc+cb)*nhDnNB+b)*Unit:]
				for col := 0; col < 256; col++ {
					acc += Q4KWeight(u, r, col) * roundBF16(h[k][256*cb+col])
				}
			}
			want[row] = acc
		}
		worst = max(worst, relDiff(dn[k], want))
	}
	checkLog("nh experts down", worst)
	_ = hs
}

// subCPU is a Sub's product on the host from its units.
func subCPU(s *Sub, buf []byte, x []float32) []float32 {
	y := make([]float32, s.N)
	for j := 0; j < s.Ch; j++ {
		for g := 0; g < s.G; g++ {
			for cb := 0; cb < s.NC; cb++ {
				for b := 0; b < s.NB; b++ {
					u := (j*s.G+g)*s.NB + b
					if 16*u >= s.N {
						continue
					}
					unit := buf[s.WOff+j*s.WCh+((g*s.NC+cb)*s.NB+b)*Unit:]
					for row := 0; row < 16; row++ {
						hp, rr := row/8, row%8
						var acc float32
						for col := 0; col < 256; col++ {
							d := math.Float32frombits(uint32(binary.LittleEndian.Uint16(unit[2*(16*(col/32)+row):])) << 16)
							q := float32(int8(unit[256+2048*hp+64*(col/8)+8*rr+col%8]))
							acc += d * q * roundBF16(x[256*cb+col])
						}
						y[16*u+row] += acc
					}
				}
			}
		}
	}
	return y
}
