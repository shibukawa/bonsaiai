package iron

import (
	"math"
	"runtime"
	"strconv"
	"time"

	devenv "github.com/shibukawa/bonsaiai/internal/dev"
	"github.com/shibukawa/bonsaiai/internal/f32"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
)

// gptossStore is a full layer's keys and values on the host in int8 (a scale a position and a
// group, max |x| / 127), laid out for the AVX-512 kernels: a group's keys in blocks of 16
// positions, dims-major ([block][Dim][16]: a block's scores of 8 heads in one pass without sums
// across lanes), its values by position ([position][Dim]). Pages of gptossPage positions.
type gptossStore struct {
	groups, dim int
	n           int         // the positions put so far (a prompt or an import makes it less)
	k, v        [][]int8    // [page]: [group][gptossPage x dim]
	ks, vs      [][]float32 // [page]: [group][gptossPage]
}

const gptossPage = 1024

func newGptossStore(groups, dim int) *gptossStore { return &gptossStore{groups: groups, dim: dim} }

func (s *gptossStore) page(pg int) {
	for len(s.k) <= pg {
		n := s.groups * gptossPage * s.dim
		s.k, s.v = append(s.k, make([]int8, n)), append(s.v, make([]int8, n))
		s.ks = append(s.ks, make([]float32, s.groups*gptossPage))
		s.vs = append(s.vs, make([]float32, s.groups*gptossPage))
	}
}

// Bytes is the memory the store holds.
func (s *gptossStore) Bytes() int64 {
	return int64(len(s.k)) * int64(s.groups*gptossPage) * int64(2*s.dim+8)
}

// put writes position p's keys and values (bf16, groups x dim each); tmp holds dim floats.
func (s *gptossStore) put(p int, keys, vals []uint16, tmp []float32) {
	pg, r := p/gptossPage, p%gptossPage
	s.page(pg)
	D := s.dim
	for g := range s.groups {
		sc := quantRow(tmp, keys[g*D:g*D+D])
		s.ks[pg][g*gptossPage+r] = sc
		blk := s.k[pg][g*gptossPage*D+(r/16)*D*16:]
		for d := range D {
			blk[d*16+r%16] = int8(tmp[d])
		}
		sc = quantRow(tmp, vals[g*D:g*D+D])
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

// attendI8 is attend over the int8 store st, a task a group's page of positions in one pass:
// the scores a block of 16 positions at a time (gptossScoresI8, times the keys' scales), the
// page's own maximum, weights and sum, the weighted values 4 heads a pass (gptossValuesI8, the
// weights times the values' scales); the pages are joined at the end (each at the heads' largest
// maximum, the sink in it).
func (s *gptossAttnScratch) attendI8(a *GptOssAttn, qv []uint16, st *gptossStore, n int) {
	H, G, D := a.Heads, a.Groups, a.Dim
	HG := H / G
	t0 := time.Now()
	qf := make([]float32, H*D)
	scale := float32(1 / math.Sqrt(float64(D)))
	for i := range qf { // times 1/sqrt(D), rounded to bf16 as the device reads it
		b := math.Float32bits(math.Float32frombits(uint32(qv[i])<<16) * scale)
		qf[i] = math.Float32frombits((b + 0x7fff + (b>>16)&1) &^ 0xffff)
	}
	pages := (n + gptossPage - 1) / gptossPage
	tasks := G * pages
	s.part = grow(s.part, tasks*HG*D) // [task][head of the group][D]
	s.mx = grow(s.mx, tasks*HG)
	s.sum = grow(s.sum, tasks*HG)
	clear(s.part)
	parallel(gptossThreads(), tasks, 1, func(lo, hi int) {
		out := make([]float32, HG*16)
		wt := make([]float32, HG*gptossPage)
		for t := lo; t < hi; t++ {
			g, pg := t/pages, t%pages
			p0 := pg * gptossPage
			L := min(n, p0+gptossPage) - p0
			ks, vs := st.ks[pg][g*gptossPage:], st.vs[pg][g*gptossPage:]
			kb := st.k[pg][g*gptossPage*D:]
			for b := 0; b*16 < L; b++ {
				scoresI8(qf[g*HG*D:], kb[b*D*16:], out)
				for lane := range min(16, L-b*16) {
					r := b*16 + lane
					for j := range HG {
						wt[j*L+r] = out[j*16+lane] * ks[r]
					}
				}
			}
			for j := range HG {
				w := wt[j*L : j*L+L]
				m := float32(math.Inf(-1))
				for _, x := range w {
					m = max(m, x)
				}
				for r := range w {
					w[r] = max(w[r]-m, -80)
				}
				f32.Exp(w, w)
				var sum float32
				for r, x := range w {
					sum += x
					w[r] = x * vs[r] // the weight times the value's scale
				}
				s.mx[t*HG+j], s.sum[t*HG+j] = m, sum
			}
			acc := s.part[t*HG*D : (t+1)*HG*D]
			vb := st.v[pg][g*gptossPage*D:]
			for h0 := 0; h0 < HG; h0 += 4 {
				valuesI8(acc[h0*D:], wt[h0*L:], vb, L, L)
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

// scoresI8Go is gptossScoresI8 in Go.
func scoresI8Go(q []float32, k []int8, out []float32) {
	for h := range 8 {
		for t := range 16 {
			var sum float32
			for d := range 64 {
				sum += q[h*64+d] * float32(k[d*16+t])
			}
			out[h*16+t] = sum
		}
	}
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
