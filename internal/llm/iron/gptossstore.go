package iron

import (
	"math"
	"runtime"
	"strconv"
	"time"
	"unsafe"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/f32"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
)

// gptossStore is a full layer's keys and values on the host: the keys in bf16 as the device
// wrote them, the values in int8 (a scale a position and a group, max |x| / 127). gpt-oss's keys
// have channels up to 100 times their row's median: int8 a row crushes the rest (the prompt's
// attention ten times as far off as with the values in int8), so they stay bf16. Laid out for
// the AVX-512 kernels: a group's keys in blocks of 16 positions, pairs of dims major
// ([block][Dim/2][16][2]: a block's scores of 8 heads in one pass of VDPBF16PS, a pair a lane,
// without sums across lanes), its values by position ([position][Dim]). Pages of gptossPage positions.
type gptossStore struct {
	groups, dim int
	n           int         // the positions put so far (a prompt or an import makes it less)
	k           [][]uint16  // [page]: [group][gptossPage x dim]
	v           [][]int8    // [page]: [group][gptossPage x dim]
	vs          [][]float32 // [page]: [group][gptossPage]
	mem         [][]byte    // the pages' memory (hostAlloc's)
}

const gptossPage = 1024

func newGptossStore(groups, dim int) *gptossStore { return &gptossStore{groups: groups, dim: dim} }

func (s *gptossStore) page(pg int) {
	for len(s.k) <= pg {
		n := s.groups * gptossPage * s.dim
		b := hostAlloc(2*n + n + 4*s.groups*gptossPage) // keys, values, the values' scales
		s.mem = append(s.mem, b)
		s.k = append(s.k, unsafe.Slice((*uint16)(unsafe.Pointer(&b[0])), n))
		s.v = append(s.v, unsafe.Slice((*int8)(unsafe.Pointer(&b[2*n])), n))
		s.vs = append(s.vs, unsafe.Slice((*float32)(unsafe.Pointer(&b[3*n])), s.groups*gptossPage))
	}
}

// free gives the pages back.
func (s *gptossStore) free() {
	for _, b := range s.mem {
		hostFree(b)
	}
	*s = gptossStore{groups: s.groups, dim: s.dim}
}

// Bytes is the memory the store holds.
func (s *gptossStore) Bytes() int64 {
	return int64(len(s.k)) * int64(s.groups*gptossPage) * int64(3*s.dim+4)
}

// put writes position p's keys and values (bf16, groups x dim each); tmp holds dim floats.
func (s *gptossStore) put(p int, keys, vals []uint16, tmp []float32) {
	pg, r := p/gptossPage, p%gptossPage
	s.page(pg)
	D := s.dim
	for g := range s.groups {
		blk := s.k[pg][g*gptossPage*D+(r/16)*D*16+(r%16)*2:]
		for d := range D {
			blk[(d>>1)*32+d&1] = keys[g*D+d]
		}
		sc := quantRow(tmp, vals[g*D:g*D+D])
		s.vs[pg][g*gptossPage+r] = sc
		row := s.v[pg][g*gptossPage*D+r*D : g*gptossPage*D+r*D+D]
		for d := range D {
			row[d] = int8(tmp[d])
		}
	}
}

// quantRow puts x's values (bf16) into tmp as int8 levels (as floats) and returns their scale.
func quantRow(tmp []float32, x []uint16) float32 {
	var m float32
	for i, u := range x {
		f := math.Float32frombits(uint32(u) << 16)
		tmp[i] = f
		m = max(m, float32(math.Abs(float64(f))))
	}
	if m == 0 {
		clear(tmp[:len(x)])
		return 0
	}
	sc := m / 127
	inv := 1 / sc
	for i := range x {
		tmp[i] = float32(math.Round(float64(tmp[i] * inv)))
	}
	return sc
}

// attendI8 is attend over the store st, a task a group's page of positions in one pass: the
// scores a block of 16 positions at a time (gptossScoresBF16), the
// page's own maximum, weights and sum, the weighted values 4 heads a pass (gptossValuesI8, the
// weights times the values' scales); the pages are joined at the end (each at the heads' largest
// maximum, the sink in it).
func (s *gptossAttnScratch) attendI8(a *GptOssAttn, qv []uint16, st *gptossStore, n int) {
	H, G, D := a.Heads, a.Groups, a.Dim
	HG := H / G
	t0 := time.Now()
	qf := gptossScaledQ(qv, D)
	pages := (n + gptossPage - 1) / gptossPage
	tasks := G * pages
	s.part = grow(s.part, tasks*HG*D) // [task][head of the group][D]
	s.mx = grow(s.mx, tasks*HG)
	s.sum = grow(s.sum, tasks*HG)
	clear(s.part)
	parallel(gptossThreads(), tasks, 1, func(lo, hi int) {
		wt := make([]float32, HG*gptossPage)
		for t := lo; t < hi; t++ {
			g, pg := t/pages, t%pages
			p0 := pg * gptossPage
			L := min(n, p0+gptossPage) - p0
			vs := st.vs[pg][g*gptossPage:]
			kb := st.k[pg][g*gptossPage*D:]
			Lp := (L + 15) &^ 15 // the rows' stride: whole blocks, the last's lanes past L -Inf
			for b := 0; b*16 < L; b++ {
				scoresBF16(qf[g*HG*D:], kb[b*D*16:], wt[b*16:], Lp)
			}
			for j := range HG {
				w := wt[j*Lp : j*Lp+Lp]
				for r := L; r < Lp; r++ {
					w[r] = float32(math.Inf(-1))
				}
				m := rowMax(w)
				rowShift(w, m)
				f32.Exp(w, w)
				s.mx[t*HG+j], s.sum[t*HG+j] = m, rowSumScale(w, vs[:Lp]) // weights times the values' scales
			}
			acc := s.part[t*HG*D : (t+1)*HG*D]
			vb := st.v[pg][g*gptossPage*D:]
			for h0 := 0; h0 < HG; h0 += 4 {
				valuesI8(acc[h0*D:], wt[h0*Lp:], vb, L, Lp)
			}
		}
	})
	t1 := time.Now()
	// the heads' outputs: the pages at the heads' largest maximum (the sink's among them)
	block := 2 * HG * D
	s.out = grow(s.out, G*block)
	clear(s.out)
	o := make([]float32, D)
	for g := range G {
		for j := range HG {
			hd := g*HG + j
			top := a.Sinks[hd]
			for pg := range pages {
				top = max(top, s.mx[(g*pages+pg)*HG+j])
			}
			sum := float32(math.Exp(float64(a.Sinks[hd] - top)))
			clear(o)
			for pg := range pages {
				t := g*pages + pg
				f := float32(math.Exp(float64(s.mx[t*HG+j] - top)))
				sum += f * s.sum[t*HG+j]
				f32.Axpy(o, f, s.part[(t*HG+j)*D:(t*HG+j)*D+D])
			}
			inv := 1 / sum
			for d := range o {
				o[d] *= inv
			}
			flmdec.PackBF16(s.out[g*block+j*D:g*block+j*D+D], o)
		}
	}
	s.prof[0] += t1.Sub(t0)
	s.prof[2] += time.Since(t1)
}

// gptossScaledQ is the queries qv times 1/sqrt(dim), rounded to bf16 (as the device reads them).
func gptossScaledQ(qv []uint16, dim int) []uint16 {
	q := make([]uint16, len(qv))
	scale := float32(1 / math.Sqrt(float64(dim)))
	for i, u := range qv {
		q[i] = bf16Bits32(math.Float32frombits(uint32(u)<<16) * scale)
	}
	return q
}

// gptossChunkQueries is a prompt task's queries: a page's keys and values (192 KiB) read from
// L2 by as many queries in turn, not from memory by each.
const gptossChunkQueries = 32

// attendChunk is attendI8 for a prompt chunk's rows queries from position start (qv: rows x H
// x D), query i over the keys up to start+i (causal), its heads' outputs into out (rows x H x
// D, bf16). A task a group and gptossChunkQueries queries: the pages in turn, each query's
// softmax kept running over them (from the sink's: its maximum, a sum of 1).
func attendChunk(a *GptOssAttn, qv []uint16, st *gptossStore, start, rows int, out []uint16) {
	H, G, D := a.Heads, a.Groups, a.Dim
	HG := H / G
	qf := gptossScaledQ(qv, D)
	Q := gptossChunkQueries
	blocks := (rows + Q - 1) / Q
	parallel(gptossThreads(), G*blocks, 1, func(lo, hi int) {
		wt := make([]float32, HG*gptossPage)
		acc := make([]float32, Q*HG*D)
		mx := make([]float32, Q*HG)
		sum := make([]float32, Q*HG)
		o := make([]float32, D)
		for t := lo; t < hi; t++ {
			g, qb := t/blocks, t%blocks
			i0, i1 := qb*Q, min(rows, qb*Q+Q)
			clear(acc)
			for i := range i1 - i0 {
				for j := range HG {
					mx[i*HG+j], sum[i*HG+j] = a.Sinks[g*HG+j], 1
				}
			}
			end := start + i1 // the block's last query sees keys up to end-1
			for pg := 0; pg*gptossPage < end; pg++ {
				p0 := pg * gptossPage
				kb := st.k[pg][g*gptossPage*D:]
				vb := st.v[pg][g*gptossPage*D:]
				vs := st.vs[pg][g*gptossPage:]
				for i := i0; i < i1; i++ {
					L := min(start+i+1, p0+gptossPage) - p0
					if L <= 0 {
						continue
					}
					q := qf[(i*H+g*HG)*D:]
					Lp := (L + 15) &^ 15 // as attendI8's
					for b := 0; b*16 < L; b++ {
						scoresBF16(q, kb[b*D*16:], wt[b*16:], Lp)
					}
					ai := (i - i0) * HG
					for j := range HG {
						w := wt[j*Lp : j*Lp+Lp]
						for r := L; r < Lp; r++ {
							w[r] = float32(math.Inf(-1))
						}
						m := max(mx[ai+j], rowMax(w))
						if m > mx[ai+j] { // the running sum and values at the new maximum
							f := float32(math.Exp(float64(mx[ai+j] - m)))
							sum[ai+j] *= f
							for d := range D {
								acc[(ai+j)*D+d] *= f
							}
							mx[ai+j] = m
						}
						rowShift(w, m)
						f32.Exp(w, w)
						sum[ai+j] += rowSumScale(w, vs[:Lp])
					}
					for h0 := 0; h0 < HG; h0 += 4 {
						valuesI8(acc[(ai+h0)*D:], wt[h0*Lp:], vb, L, Lp)
					}
				}
			}
			for i := i0; i < i1; i++ {
				ai := (i - i0) * HG
				for j := range HG {
					inv := 1 / sum[ai+j]
					for d := range o {
						o[d] = acc[(ai+j)*D+d] * inv
					}
					hd := g*HG + j
					flmdec.PackBF16(out[(i*H+hd)*D:(i*H+hd)*D+D], o)
				}
			}
		}
	})
}

// gptossThreads is the goroutines of the host attention: BONSAIAI_DEV=iron.gptoss.threads, else
// GOMAXPROCS.
func gptossThreads() int {
	if v := devenv.Value("iron.gptoss.threads"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return runtime.GOMAXPROCS(0)
}

// scoresBF16Go is gptossScoresBF16 in Go.
func scoresBF16Go(q, k []uint16, out []float32, stride int) {
	for h := range 8 {
		for t := range 16 {
			var sum float32
			for d := range 64 {
				sum += math.Float32frombits(uint32(q[h*64+d])<<16) * math.Float32frombits(uint32(k[(d>>1)*32+t*2+d&1])<<16)
			}
			out[h*stride+t] = sum
		}
	}
}

func rowMaxGo(w []float32) float32 {
	m := w[0]
	for _, x := range w {
		m = max(m, x)
	}
	return m
}

func rowShiftGo(w []float32, m float32) {
	for i := range w {
		w[i] = max(w[i]-m, -80)
	}
}

func rowSumScaleGo(w, vs []float32) float32 {
	var sum float32
	for i, x := range w {
		sum += x
		w[i] = x * vs[i]
	}
	return sum
}

// valuesI8Go is gptossValuesI8 in Go.
func valuesI8Go(acc, w []float32, v []int8, n, stride int) {
	for h := range 4 {
		for p := range n {
			wp := w[h*stride+p]
			for d := range 64 {
				acc[h*64+d] += wp * float32(v[p*64+d])
			}
		}
	}
}

// get writes position p's keys and values (dequantized, bf16) into keys and vals (groups x dim each).
func (s *gptossStore) get(p int, keys, vals []uint16) {
	pg, r := p/gptossPage, p%gptossPage
	D := s.dim
	if pg >= len(s.k) {
		clear(keys)
		clear(vals)
		return
	}
	for g := range s.groups {
		vs := s.vs[pg][g*gptossPage+r]
		blk := s.k[pg][g*gptossPage*D+(r/16)*D*16+(r%16)*2:]
		row := s.v[pg][g*gptossPage*D+r*D:]
		for d := range D {
			keys[g*D+d] = blk[(d>>1)*32+d&1]
			vals[g*D+d] = bf16Bits32(float32(row[d]) * vs)
		}
	}
}

// bf16Bits32 is f in bf16 (to nearest, ties to even).
func bf16Bits32(f float32) uint16 {
	b := math.Float32bits(f)
	return uint16((b + 0x7fff + (b>>16)&1) >> 16)
}
