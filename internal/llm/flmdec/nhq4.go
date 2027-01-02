package flmdec

import (
	"fmt"
	"strings"
)

// Q4R is a dense product in Q4_K units (OP_GEMV_Q4K), laid out as the experts' tables: groups of
// 64 rows (2 units of 32) in order, a group's units [cb][2]; channel j of Ch takes a contiguous
// range of the groups (the first groups % Ch one more). The prompt's overlay reads the same units
// (a group the 2 NC units from its place: DQWeights.GUnits).
type Q4R struct {
	N, K, NC, Groups int
	Chans            []int // the channels (c = col + 8 r)
	WOff             int   // its place in its buffer
}

// PlanQ4 plans an N x K product (N a multiple of 64, K of 256, at most 4096) on chans at wOff.
func PlanQ4(N, K, wOff int, chans []int) (*Q4R, error) {
	if N%64 != 0 || K%256 != 0 || K > 4096 {
		return nil, fmt.Errorf("flmdec: a Q4_K product of %d x %d (rows of 64, in-features of 256 up to 4096)", N, K)
	}
	return &Q4R{N: N, K: K, NC: K / 256, Groups: N / 64, Chans: chans, WOff: wOff}, nil
}

func (q *Q4R) groupBytes() int { return q.NC * 2 * Unit }

// Bytes is the product's units' bytes.
func (q *Q4R) Bytes() int { return q.Groups * q.groupBytes() }

// span is channel j's groups: from st, cnt of them.
func (q *Q4R) span(j int) (st, cnt int) { return split(q.Groups, len(q.Chans), j) }

// maxG is a channel's groups at most.
func (q *Q4R) maxG() int { return (q.Groups + len(q.Chans) - 1) / len(q.Chans) }

// Pack writes w (N x K0 float32, K0 <= K: zeros past it) at the product's place, each in-feature's
// error weighed by imp (K values, nil: alike).
func (q *Q4R) Pack(buf []byte, w []float32, K0 int, imp []float32) {
	w = padRows(w, q.N, K0, q.K)
	parallel(q.Groups, func(g int) {
		for cb := 0; cb < q.NC; cb++ {
			for b := 0; b < 2; b++ {
				row := 64*g + 32*b
				QuantizeQ4KUnitImp(buf[q.WOff+g*q.groupBytes()+(cb*2+b)*Unit:], w[row*q.K+256*cb:], q.K, sub256(imp, cb))
			}
		}
	})
}

// headers writes the product's two headers (channels of maxG groups, and of one fewer) at
// io[at:] and io[at+xu Unit:]: x its K in-features.
func (q *Q4R) headers(io []byte, at int, x []float32) (xu int) {
	xu = (XOff + q.K*2 + Unit - 1) / Unit
	writeHeader(io[at:at+xu*Unit], opGEMVQ4K, q.maxG(), q.NC, 2, x, q.K)
	writeHeader(io[at+xu*Unit:at+2*xu*Unit], opGEMVQ4K, q.maxG()-1, q.NC, 2, x, q.K)
	return xu
}

// HeaderBytes is the room headers take.
func (q *Q4R) HeaderBytes() int { return 2 * ((XOff + q.K*2 + Unit - 1) / Unit) * Unit }

// phase appends the product's entries to p: headers at io[hdr:] (headers' two), weights at device
// address wa, channel j's y at io[y(j):] (maxG units of room); wBD the weights' BD of channel
// rank rr (12 + rr where free).
func (q *Q4R) phase(e *Engine, p *Phase, s2mm *[]Entry, hdr int, wa uint64, y func(j int) int, wBD func(rr int) int) {
	xu := (XOff + q.K*2 + Unit - 1) / Unit
	for j, c := range q.Chans {
		st, cnt := q.span(j)
		if cnt == 0 {
			continue
		}
		rr := c / 8
		h := hdr
		if cnt != q.maxG() {
			h += xu * Unit
		}
		p.E = append(p.E, Entry{ctlOf(c, 2*rr, 0), uint32(xu * Unit / 4), e.dIO + uint64(h)},
			Entry{ctlOf(c, wBD(rr), 0), uint32(cnt * q.groupBytes() / 4), wa + uint64(q.WOff+st*q.groupBytes())})
		*s2mm = append(*s2mm, Entry{ctlOf(c, 8+rr, eS2MM), uint32(cnt * YUnit), e.dIO + uint64(y(j))})
		p.Sent = append(p.Sent, y(j)+(cnt-1)*yBytes+95*4)
	}
}

// gather writes the product's rows from channel j's y at io[y(j):].
func (q *Q4R) gather(io []byte, y func(j int) int, out []float32) {
	for j := range q.Chans {
		st, cnt := q.span(j)
		for g := 0; g < cnt; g++ {
			copy(out[64*(st+g):64*(st+g)+64], f32s(io, y(j)+g*yBytes, 64))
		}
	}
}

// cpu is the product on the host from its units in buf (the check).
func (q *Q4R) cpu(buf []byte, x []float32) []float32 {
	y := make([]float32, q.N)
	parallel(q.N, func(row int) {
		g, b, r := row/64, (row%64)/32, row%32
		var acc float32
		for cb := 0; cb < q.NC; cb++ {
			u := buf[q.WOff+g*q.groupBytes()+(cb*2+b)*Unit:]
			for col := 0; col < 256; col++ {
				acc += Q4KWeight(u, r, col) * roundBF16(x[256*cb+col])
			}
		}
		y[row] = acc
	})
	return y
}

// DQ is the product's weights for the prompt's overlay, in-features din.
func (q *Q4R) DQ(din int) DQWeights {
	return DQWeights{Fmt: FmtQ4K, Base: q.WOff, GUnits: uint32(2 * q.NC), ExtraCB: uint32(din/256 - q.NC)}
}

// NHQuant is which of the dense matrices an export holds in Q4_K (the rest in Q8): ssm_in
// (in), the head (head), the shared expert's up and down (shared).
type NHQuant struct{ In, Head, Shared bool }

// ParseNHQuant reads a list of in, head, shared ("" none).
func ParseNHQuant(s string) (NHQuant, error) {
	var q NHQuant
	for _, f := range strings.FieldsFunc(s, func(r rune) bool { return r == ',' || r == ' ' }) {
		switch f {
		case "in":
			q.In = true
		case "head":
			q.Head = true
		case "shared":
			q.Shared = true
		default:
			return q, fmt.Errorf("flmdec: dense4 %q (in, head, shared)", f)
		}
	}
	return q, nil
}

// String is ParseNHQuant's form.
func (q NHQuant) String() string {
	var s []string
	for _, x := range []struct {
		on   bool
		name string
	}{{q.In, "in"}, {q.Head, "head"}, {q.Shared, "shared"}} {
		if x.on {
			s = append(s, x.name)
		}
	}
	return strings.Join(s, ",")
}
