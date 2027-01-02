package flmdec

// NH: NVIDIA's Nemotron-H mixtures of experts (nemotron_h_moe: Nemotron-Labs-Cascade-3-30B-A3B)
// decoded on Qwen4's decode overlay as it is (no kernel of its own): the dense products as Q8
// rounds (OP_GEMV_Q8 on the 16 channels), the routed experts as Q4_K products (OP_GEMV_Q4K) on 10
// channels while the shared expert's Q8 rounds run on the other 6, two phases a mixture (the up
// projections, then the down ones: relu² between them on the host, as the routing). The host does
// the rest in float32: the norms, the Mamba-2 mixers' convolution, scan and gated norm, the
// attention, the router (sigmoid scores, the top k by the scores plus their bias) and the sums.
//
// Shapes: every in-feature count is padded to whole blocks of 256 (the rounds' units): the hidden
// 2688 to 2816, an expert's 1856 to 2048, the shared expert's 3712 to 3840; the padding's weights
// are zero and so are the inputs there.

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/shibukawa/bonsaiai/internal/llm/nemotronh"
)

// NH's io past Qwen4's (NewEngineIO): the mixtures' headers and their y, channel c's y at c
// nhYSlot units of its phase's area.
const (
	nhIoBase = (IoSize + 4095) / 4096 * 4096
	nhHA     = nhIoBase       // phase A's headers: the routed ups' two (by their groups), the shared up's two (Q4: by groups); 2 units each
	nhHB     = nhHA + 8*Unit  // phase B's: two a routed channel (its tasks), then the shared down's (Q4: two; 2 units each)
	nhYSlot  = 64             // y units a channel's slot
	nhYA     = nhHB + 24*Unit // phase A's y
	nhYB     = nhYA + Channels*nhYSlot*yBytes
	NHIoSize = nhYB + Channels*nhYSlot*yBytes

	opGEMVQ4K = 2
	// the experts' units a group (64 rows: the prompt overlay's group of a column, which reads
	// the same tables), and the dense rounds' (4 of 16 rows)
	nhUpNB    = 2
	nhDnNB    = 2
	nhDenseNB = 4
	// nhSlack is past a dense buffer's last round: the packed BD's reads past it (PkSlack), and a
	// prompt's Q8 group of in-features padded to 512 (a column block of 4 units more)
	nhSlack = 4 * Unit
)

// nhRouted and nhShared are the channels of a mixture's routed experts and of its shared expert:
// columns 0-4 and 5-7, both channels of each.
var (
	nhRouted = []int{0, 1, 2, 3, 4, 8, 9, 10, 11, 12}
	nhShared = []int{5, 6, 7, 13, 14, 15}
)

func pad256(n int) int { return (n + 255) / 256 * 256 }

// NHLayout is the model's shapes and its products' plans.
type NHLayout struct {
	C                     *nemotronh.Config
	D, KD                 int // hidden, padded
	FF, KFF               int // an expert's width, padded
	SF, KSF               int // the shared expert's, padded
	Inner, ConvDim, InRow int // Mamba-2: values, convolution channels, in_proj's rows
	QKV                   int // an attention layer's q | k | v rows

	// the layers' rounds: Mamba-2's in and out, attention's qkv and o; the shared expert's up and
	// down on nhShared (Sub); the head
	MIn, MOut, AQKV, AO *Round
	SHU, SHD            *Sub
	LM                  *Round
	// Q is which dense matrices are in Q4_K (NHQuant): their products then these (in place of
	// MIn, SHU and SHD, LM)
	Q                     NHQuant
	MInQ, SHUQ, SHDQ, LMQ *Q4R
	// the bytes of a layer's buffer by kind (Mamba-2, attention, MoE)
	MBytes, ABytes, EBytes int
	// an expert's units: up and down [pair][cb][2]; its bytes in each table
	UpPairs, DnTrips int
	UpE, DnE         int
}

// NewNHLayout plans the model's products, the dense matrices in Q8.
func NewNHLayout(c *nemotronh.Config) (*NHLayout, error) { return NewNHLayoutQ(c, NHQuant{}) }

// NewNHLayoutQ plans the model's products, the dense matrices q says in Q4_K.
func NewNHLayoutQ(c *nemotronh.Config, q NHQuant) (*NHLayout, error) {
	l := &NHLayout{C: c, Q: q, D: c.HiddenSize, FF: c.MoEIntermediate, SF: c.SharedIntermediate, Inner: NHInner(c), ConvDim: NHConvDim(c), InRow: NHInProj(c)}
	l.KD, l.KFF, l.KSF = pad256(l.D), pad256(l.FF), pad256(l.SF)
	l.QKV = (c.NumHeads + 2*c.NumKVHeads) * c.HeadDim
	var err error
	if l.MIn, err = Plan(l.InRow, l.KD, 0, nhDenseNB, true); err != nil {
		return nil, err
	}
	inBytes := l.MIn.Bytes()
	if q.In {
		if l.MInQ, err = PlanQ4(l.InRow, l.KD, 0, allChannels); err != nil {
			return nil, err
		}
		inBytes = l.MInQ.Bytes()
	}
	if l.MOut, err = Plan(l.D, l.Inner, inBytes, nhDenseNB, true); err != nil {
		return nil, err
	}
	l.MBytes = l.MOut.WOff + l.MOut.Bytes() + nhSlack
	if NHHas(c, nemotronh.Attention) {
		if l.AQKV, err = Plan(l.QKV, l.KD, 0, nhDenseNB, true); err != nil {
			return nil, err
		}
		if l.AO, err = Plan(l.D, c.NumHeads*c.HeadDim, l.AQKV.Bytes(), nhDenseNB, true); err != nil {
			return nil, err
		}
		l.ABytes = l.AO.WOff + l.AO.Bytes() + nhSlack
	}
	if l.SHU, err = PlanSub(l.SF, l.KD, 0, len(nhShared), nhDenseNB); err != nil {
		return nil, err
	}
	if l.SHD, err = PlanSub(l.D, l.KSF, l.SHU.Bytes(), len(nhShared), nhDenseNB); err != nil {
		return nil, err
	}
	l.EBytes = l.SHD.WOff + l.SHD.Bytes() + nhSlack
	if q.Shared {
		if l.SHUQ, err = PlanQ4(l.SF, l.KD, 0, nhShared); err != nil {
			return nil, err
		}
		if l.SHDQ, err = PlanQ4(l.D, l.KSF, l.SHUQ.Bytes(), nhShared); err != nil {
			return nil, err
		}
		l.EBytes = l.SHDQ.WOff + l.SHDQ.Bytes() + nhSlack
	}
	if l.LM, err = Plan(c.VocabSize, l.KD, 0, 0, true); err != nil {
		return nil, err
	}
	if q.Head {
		if l.LMQ, err = PlanQ4(c.VocabSize, l.KD, 0, allChannels); err != nil {
			return nil, err
		}
	}
	if l.FF%(32*nhUpNB) != 0 || l.D%(32*nhDnNB) != 0 {
		return nil, fmt.Errorf("flmdec: experts of %d x %d are not whole groups of %d and %d rows", l.FF, l.D, 32*nhUpNB, 32*nhDnNB)
	}
	if l.KD > 16*256 || l.KFF > 16*256 || l.KSF > 16*256 {
		return nil, fmt.Errorf("flmdec: in-features past 4096 (%d, %d, %d)", l.KD, l.KFF, l.KSF)
	}
	l.UpPairs, l.DnTrips = l.FF/(32*nhUpNB), l.D/(32*nhDnNB)
	l.UpE = l.UpPairs * (l.KD / 256) * nhUpNB * Unit
	l.DnE = l.DnTrips * (l.KFF / 256) * nhDnNB * Unit
	return l, nil
}

// LMBytes is the head's buffer's bytes.
func (l *NHLayout) LMBytes() int {
	if l.LMQ != nil {
		return l.LMQ.Bytes() + nhSlack
	}
	return l.LM.Bytes() + PkSlack
}

var allChannels = []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}

// Sub is a Q8 product on a few channels (the shared expert's, beside the routed experts): one
// split (K at most 4096), channel j's units u = (j G + g) NB + b, its weights at WOff + j WCh,
// packed.
type Sub struct {
	N, K, U, NC, NB, G, XU, WCh, WOff, Ch int
	PkWords                               uint32
}

// PlanSub plans an N x K product on ch channels at wOff of its buffer (as Plan's groups).
func PlanSub(N, K, wOff, ch, forceNB int) (*Sub, error) {
	if N%32 != 0 || K%256 != 0 || K > 4096 {
		return nil, fmt.Errorf("flmdec: %d x %d is not 32 x 256 blocks of at most 4096 in-features", N, K)
	}
	s := &Sub{N: N, K: K, U: N / 16, NC: K / 256, WOff: wOff, Ch: ch}
	per := (s.U + ch - 1) / ch
	best := -1
	for nb := 1; nb <= 6; nb++ {
		g := (per + nb - 1) / nb
		if c := g * (nb + 1); best < 0 || c <= best {
			best, s.NB, s.G = c, nb, g
		}
	}
	if forceNB > 0 {
		s.NB, s.G = forceNB, (per+forceNB-1)/forceNB
	}
	s.XU = (XOff + s.NC*512 + Unit - 1) / Unit
	s.WCh = s.G * s.NC * s.NB * Unit
	s.PkWords = uint32((s.G*s.NC*s.NB*halfQ8/4 + Unit/4 - 1) / (Unit / 4) * (Unit / 4))
	return s, nil
}

// Bytes is the product's weights' bytes.
func (s *Sub) Bytes() int { return s.Ch * s.WCh }

// Pack lays the q8 blocks (QuantizeQ8's) of the N x K matrix out in buf at the product's place.
func (s *Sub) Pack(buf, q []byte) {
	for j := 0; j < s.Ch; j++ {
		for g := 0; g < s.G; g++ {
			for cb := 0; cb < s.NC; cb++ {
				for b := 0; b < s.NB; b++ {
					u := (j*s.G+g)*s.NB + b
					dst := buf[s.WOff+j*s.WCh+((g*s.NC+cb)*s.NB+b)*Unit:][:Unit]
					if 16*u >= s.N {
						clear(dst)
						continue
					}
					unitOf(dst, q8BlockAt(q, s.N, s.K, u/2, cb), u%2, 1)
				}
			}
		}
	}
}

// WriteHeader writes the product's header at io[at:], x its K in-features (past len(x) zero).
func (s *Sub) WriteHeader(io []byte, at int, x []float32) {
	writeHeader(io[at:at+s.XU*Unit], opGEMVQ8|packed, s.G, s.NC, s.NB, x, s.K)
}

// Gather writes the product's rows from the y of channel j at io[y(j):].
func (s *Sub) Gather(io []byte, y func(j int) int, out []float32) {
	for j := 0; j < s.Ch; j++ {
		for g := 0; g < s.G; g++ {
			for b := 0; b < s.NB; b++ {
				u := (j*s.G+g)*s.NB + b
				if 16*u >= s.N {
					continue
				}
				copy(out[16*u:16*u+16], f32s(io, y(j)+(g*YUnit+16*b)*4, 16))
			}
		}
	}
}

func writeHeader(h []byte, w0 uint32, G, nc, nb int, x []float32, K int) {
	clear(h)
	for i, w := range []uint32{w0, uint32(G), uint32(nc), uint32(nb)} {
		binary.LittleEndian.PutUint32(h[4*i:], w)
	}
	for i := 0; i < K && i < len(x); i++ {
		binary.LittleEndian.PutUint16(h[XOff+2*i:], bf16(x[i]))
	}
}

func f32s(b []byte, off, n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[off+4*i:]))
	}
	return out
}

// padRows copies an N x K matrix to N x KP (zeros after each row's K).
func padRows(w []float32, N, K, KP int) []float32 {
	if K == KP {
		return w
	}
	out := make([]float32, N*KP)
	for r := 0; r < N; r++ {
		copy(out[r*KP:r*KP+K], w[r*K:(r+1)*K])
	}
	return out
}

// NHWeights gives the checkpoint's tensors by their GGUF names (llama.cpp's nemotron_h_moe):
// float32, row-major, matrices [out][in]; Expert one expert's rows of a table.
type NHWeights interface {
	F32(name string) ([]float32, error)
	Expert(name string, e, rows, cols int) ([]float32, error)
}

func nhName(i int, n string) string { return fmt.Sprintf("blk.%d.%s", i, n) }

// NHImportance is NHWeights with an importance matrix: matrix name's mean square input of each
// in-feature for expert e (0 for a dense matrix), nil where it has none.
type NHImportance interface {
	Importance(name string, e int) []float32
}

// impOf is w's importance of expert e's matrix name padded to KP in-features (nil: none).
func impOf(w NHWeights, name string, e, KP int) []float32 {
	im, ok := w.(NHImportance)
	if !ok {
		return nil
	}
	v := im.Importance(name, e)
	if v == nil {
		return nil
	}
	out := make([]float32, KP)
	copy(out, v)
	return out
}

// q8Of is the q8 blocks of an N x K matrix padded to KP in-features.
func q8Of(w []float32, N, K, KP int) []byte { return quantizeQ8P(padRows(w, N, K, KP), N, KP) }

// LayerImage writes layer i's dense buffer (Mamba-2: in, out; attention: qkv, o; MoE: the shared
// expert's up and down).
func (l *NHLayout) LayerImage(w NHWeights, i int, buf []byte) error {
	c := l.C
	get := func(n string) ([]float32, error) { return w.F32(nhName(i, n)) }
	switch c.Kind(i) {
	case nemotronh.Mamba:
		in, err := get("ssm_in.weight")
		if err != nil {
			return err
		}
		out, err := get("ssm_out.weight")
		if err != nil {
			return err
		}
		if l.MInQ != nil {
			l.MInQ.Pack(buf, in, l.D, impOf(w, nhName(i, "ssm_in.weight"), 0, l.KD))
		} else if err := l.MIn.Pack(buf, Part{Q: q8Of(in, l.InRow, l.D, l.KD), N: l.InRow}); err != nil {
			return err
		}
		return l.MOut.Pack(buf, Part{Q: q8Of(out, l.D, l.Inner, l.Inner), N: l.D})
	case nemotronh.Attention:
		var parts []Part
		for _, n := range []string{"attn_q.weight", "attn_k.weight", "attn_v.weight"} {
			m, err := get(n)
			if err != nil {
				return err
			}
			rows := len(m) / l.D
			parts = append(parts, Part{Q: q8Of(m, rows, l.D, l.KD), N: rows})
		}
		if err := l.AQKV.Pack(buf, parts...); err != nil {
			return err
		}
		o, err := get("attn_output.weight")
		if err != nil {
			return err
		}
		K := c.NumHeads * c.HeadDim
		return l.AO.Pack(buf, Part{Q: q8Of(o, l.D, K, K), N: l.D})
	case nemotronh.MoELayer:
		up, err := get("ffn_up_shexp.weight")
		if err != nil {
			return err
		}
		dn, err := get("ffn_down_shexp.weight")
		if err != nil {
			return err
		}
		if l.SHUQ != nil {
			l.SHUQ.Pack(buf, up, l.D, impOf(w, nhName(i, "ffn_up_shexp.weight"), 0, l.KD))
			l.SHDQ.Pack(buf, dn, l.SF, impOf(w, nhName(i, "ffn_down_shexp.weight"), 0, l.KSF))
			return nil
		}
		l.SHU.Pack(buf, q8Of(up, l.SF, l.D, l.KD))
		l.SHD.Pack(buf, q8Of(dn, l.D, l.SF, l.KSF))
		return nil
	}
	return fmt.Errorf("flmdec: layer %d of kind %c", i, c.Kind(i))
}

// ExpertImages writes MoE layer i's routed experts' tables: up (UpE bytes an expert: [pair][cb]
// [2] Q4_K units of 32 rows x 256) and down (DnE: likewise).
func (l *NHLayout) ExpertImages(w NHWeights, i int, up, dn []byte) error {
	E := l.C.NumExperts
	errs := make([]error, E)
	parallel(E, func(e int) {
		u, err := w.Expert(nhName(i, "ffn_up_exps.weight"), e, l.FF, l.D)
		if err != nil {
			errs[e] = err
			return
		}
		u = padRows(u, l.FF, l.D, l.KD)
		iu := impOf(w, nhName(i, "ffn_up_exps.weight"), e, l.KD)
		nc := l.KD / 256
		for p := 0; p < l.UpPairs; p++ {
			for cb := 0; cb < nc; cb++ {
				for b := 0; b < nhUpNB; b++ {
					row := (p*nhUpNB + b) * 32
					QuantizeQ4KUnitImp(up[e*l.UpE+((p*nc+cb)*nhUpNB+b)*Unit:], u[row*l.KD+256*cb:], l.KD, sub256(iu, cb))
				}
			}
		}
		d, err := w.Expert(nhName(i, "ffn_down_exps.weight"), e, l.D, l.FF)
		if err != nil {
			errs[e] = err
			return
		}
		d = padRows(d, l.D, l.FF, l.KFF)
		id := impOf(w, nhName(i, "ffn_down_exps.weight"), e, l.KFF)
		nc = l.KFF / 256
		for t := 0; t < l.DnTrips; t++ {
			for cb := 0; cb < nc; cb++ {
				for b := 0; b < nhDnNB; b++ {
					row := (t*nhDnNB + b) * 32
					QuantizeQ4KUnitImp(dn[e*l.DnE+((t*nc+cb)*nhDnNB+b)*Unit:], d[row*l.KFF+256*cb:], l.KFF, sub256(id, cb))
				}
			}
		}
	})
	for _, err := range errs {
		if err != nil {
			return err
		}
	}
	return nil
}

func sub256(v []float32, cb int) []float32 {
	if v == nil {
		return nil
	}
	return v[256*cb : 256*cb+256]
}

// HeadImage writes the head's buffer.
func (l *NHLayout) HeadImage(w NHWeights, buf []byte) error {
	o, err := w.F32("output.weight")
	if err != nil {
		return err
	}
	V := l.C.VocabSize
	if l.LMQ != nil {
		l.LMQ.Pack(buf, o, l.D, impOf(w, "output.weight", 0, l.KD))
		return nil
	}
	return l.LM.Pack(buf, Part{Q: q8Of(o, V, l.D, l.KD), N: V})
}
