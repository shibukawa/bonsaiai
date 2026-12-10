package flmdec

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
)

// checkOn is FLMDEC_CHECK=1: each NPU product recomputed on the host from the same device image
// (the units decoded), the relative difference printed (the engine's Q4M_NPU_CHECK).
var checkOn = os.Getenv("FLMDEC_CHECK") == "1"

// CPU is the round's product on the host from its units in buf (the device image) for x (bf16 as
// the headers carry it).
func (r *Round) CPU(buf []byte, x []float32) []float32 {
	y := make([]float32, r.N)
	for c := 0; c < Channels; c++ {
		s := c / r.CPS
		for g := 0; g < r.G; g++ {
			for cb := 0; cb < r.NC; cb++ {
				for b := 0; b < r.NB; b++ {
					u := ((c%r.CPS)*r.G+g)*r.NB + b
					if 16*u >= r.N {
						continue
					}
					unit := buf[r.WOff+c*r.WCh+((g*r.NC+cb)*r.NB+b)*Unit:]
					xs := x[(s*r.NC+cb)*256:]
					for row := 0; row < 16; row++ {
						hp, rr := row/8, row%8
						var acc float32
						for col := 0; col < 256; col++ {
							d := math.Float32frombits(uint32(binary.LittleEndian.Uint16(unit[2*(16*(col/32)+row):])) << 16)
							q := float32(int8(unit[256+2048*hp+64*(col/8)+8*rr+col%8]))
							acc += d * q * roundBF16(xs[col])
						}
						y[16*u+row] += acc
					}
				}
			}
		}
	}
	return y
}

func relDiff(got, want []float32) float64 {
	var e2, r2 float64
	for i := range want {
		d := float64(got[i] - want[i])
		e2 += d * d
		r2 += float64(want[i]) * float64(want[i])
	}
	return math.Sqrt(e2 / max(r2, 1e-30))
}

func checkLog(what string, d float64) {
	if d > 1e-3 {
		fmt.Fprintf(os.Stderr, "CHECK %s: rel diff %.3e\n", what, d)
	}
}

// CPU is the layer's MoE on the host from the device images (layer buffer lb, experts gu and dn)
// for x: the experts' output weighted plus sg times the shared expert's, and the routing.
func (m *MoE) CPU(lb, gu, dn []byte, x []float32, sg float32) ([]float32, [Top]int32) {
	logits := make([]float32, Experts)
	for e := range logits {
		u := lb[m.RouterOff+e*Unit:]
		for k := 0; k < Hidden; k++ {
			logits[e] += math.Float32frombits(uint32(binary.LittleEndian.Uint16(u[2*k:]))<<16) * x[k]
		}
	}
	var ids [Top]int32
	used := make([]bool, Experts)
	for k := 0; k < Top; k++ {
		best := -1
		for e := range logits {
			if !used[e] && (best < 0 || logits[e] > logits[best]) {
				best = e
			}
		}
		used[best], ids[k] = true, int32(best)
	}
	var w [Top]float64
	var sum float64
	for k, id := range ids {
		w[k] = math.Exp(float64(logits[id] - logits[ids[0]]))
		sum += w[k]
	}
	out := make([]float32, Hidden)
	xb := make([]float32, Hidden)
	for i, v := range x {
		xb[i] = roundBF16(v)
	}
	for k, id := range ids {
		h := make([]float32, Inter)
		for row := 0; row < Inter; row++ {
			hh, gg, i := row/256, (row%256)/32, row%32
			var ga, ua float32
			for cb := 0; cb < 8; cb++ {
				gb, ub := GUUnit(int(id), hh, gg, cb, 0)*Unit, GUUnit(int(id), hh, gg, cb, 1)*Unit
				for col := 0; col < 256; col++ {
					ga += Q4KWeight(gu[gb:], i, col) * xb[256*cb+col]
					ua += Q4KWeight(gu[ub:], i, col) * xb[256*cb+col]
				}
			}
			h[row] = roundBF16(silu(ga) * ua)
		}
		for row := 0; row < Hidden; row++ {
			hh, rem := row/1024, row%1024
			gg, b, i := rem/64, (rem%64)/32, rem%32
			var y float32
			for cb := 0; cb < 2; cb++ {
				base := ((((int(id)*2+hh)*16+gg)*2+cb)*2 + b) * Unit
				for col := 0; col < 256; col++ {
					y += Q4KWeight(dn[base:], i, col) * h[256*cb+col]
				}
			}
			out[row] += float32(w[k]/sum) * y
		}
	}
	a := m.SHGU.CPU(lb, x)
	I := len(a) / 2
	hs := make([]float32, I)
	for i := range hs {
		hs[i] = roundBF16(silu(a[i]) * a[I+i])
	}
	sd := m.SHD.CPU(lb, hs)
	for d := range out {
		out[d] += sg * sd[d]
	}
	return out, ids
}
