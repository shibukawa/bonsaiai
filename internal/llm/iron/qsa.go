package iron

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"

	"github.com/shibukawa/bonsaiai/internal/f32"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/sgemm"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// The sparse attention of Qwen4-MoE's full attention layers ("Qwen Sparse Attention",
// transformers' Qwen4MoeTextQSAIndexer and select_compression_indices; tools/amd/iron_qwen4.py's
// IndexedAttention), the host step "qsa". The device projects the layer's queries, keys and
// values (q normed and turned) and the indexer's queries and key, a call's rows into states; the
// host keeps the keys, the values and the indexer's keys by position (qsakv.go), chooses each
// row's keys and attends over them, and writes the heads' output, which the device's o_proj reads.
//
// The indexer: the keys of each Compress positions (a group) are averaged, normed (KNorm) and
// turned by RoPE at the group's first position. A row at position p scores each complete group
// (those wholly at or before p) by sum over its IndexHeads heads of relu(q_h . k_g) / sqrt(IndexDim),
// q its indexer query normed (QNorm) and turned at p, and attends to the Budget / Compress best
// groups' positions and those of the unfinished group, up to p. Up to (Budget / Compress) complete
// groups every one is chosen: the dense causal attention (QSA.dense).
//
// The groups' keys are kept by layer (qsaState) and computed as their last position is run; a
// call from start forgets those reaching start or past it, as ImportRows does from its first row.

// QSA is a "qsa" host step's shape (HostStep.QSA). Its reads are the call's rows of q (rows,
// Heads HeadDim), of the indexer's queries (rows, IndexHeads IndexDim), of the keys and of the
// values (rows, KVHeads HeadDim) and of the indexer's key (rows, IndexDim), all bf16; its write
// the heads' output (rows, Heads HeadDim).
type QSA struct {
	Heads      int     `json:"heads"`
	KVHeads    int     `json:"kv_heads"`
	HeadDim    int     `json:"head_dim"`
	IndexHeads int     `json:"index_heads"`
	IndexDim   int     `json:"index_dim"`
	Budget     int     `json:"budget"`   // tokens of complete groups a row attends to
	Compress   int     `json:"compress"` // positions a group
	Rotary     int     `json:"rotary"`   // the leading dimensions of an indexer head RoPE turns
	Theta      float64 `json:"theta"`
	Eps        float64 `json:"eps"`
	Scale      float64 `json:"scale"` // the attention's logits' scale
	// QNorm and KNorm are the indexer's query and key norms' weights as multiplied: 1 + w
	QNorm []float32 `json:"q_norm"`
	KNorm []float32 `json:"k_norm"`

	invOnce sync.Once
	inv     []float32 // RoPE's inverse frequencies, as transformers computes them (float32)
}

func (s *QSA) check() error {
	switch {
	case s.Heads <= 0 || s.KVHeads <= 0 || s.Heads%s.KVHeads != 0 || s.HeadDim <= 0:
		return fmt.Errorf("%d heads over %d kv heads of %d", s.Heads, s.KVHeads, s.HeadDim)
	case s.IndexHeads <= 0 || s.IndexDim <= 0 || len(s.QNorm) != s.IndexDim || len(s.KNorm) != s.IndexDim:
		return fmt.Errorf("an indexer of %d heads of %d, norms of %d and %d", s.IndexHeads, s.IndexDim, len(s.QNorm), len(s.KNorm))
	case s.Compress <= 0 || s.Budget < s.Compress || s.Budget%s.Compress != 0:
		return fmt.Errorf("a budget of %d in groups of %d", s.Budget, s.Compress)
	case s.Rotary < 0 || s.Rotary%2 != 0 || s.Rotary > s.IndexDim || s.Rotary > 0 && s.Theta <= 0:
		return fmt.Errorf("RoPE on %d of %d (theta %g)", s.Rotary, s.IndexDim, s.Theta)
	case s.Scale <= 0:
		return fmt.Errorf("the logits' scale %g", s.Scale)
	}
	return nil
}

// dense reports whether the row at position p attends to every position up to it.
func (s *QSA) dense(p int) bool { return (p+1)/s.Compress <= s.Budget/s.Compress }

// rope turns x's first Rotary values (pairs i and i + Rotary/2, transformers' rotate_half) to
// position p, the angles in float32 as transformers' rotary embedding computes them.
func (s *QSA) rope(x []float32, p int) {
	s.invOnce.Do(func() {
		s.inv = make([]float32, s.Rotary/2)
		for i := range s.inv {
			e := float32(2*i) / float32(s.Rotary)
			s.inv[i] = float32(1 / math.Pow(s.Theta, float64(e)))
		}
	})
	half := s.Rotary / 2
	for i, f := range s.inv {
		a := float64(float32(p) * f)
		c, sn := float32(math.Cos(a)), float32(math.Sin(a))
		x1, x2 := x[i], x[i+half]
		x[i] = x1*c - x2*sn
		x[i+half] = x2*c + x1*sn
	}
}

// norm RMS-normalizes x times w (Qwen4MoeTextRMSNorm, w as 1 + weight), rounded to bf16 as the
// model's dtype keeps it.
func (s *QSA) norm(x, w []float32) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	r := float32(1 / math.Sqrt(ss/float64(len(x))+s.Eps))
	for i, v := range x {
		x[i] = roundBF16(roundBF16(v*r) * w[i])
	}
}

// qsaMaxUnion is the most positions a call's keys and values are decoded at once for (128 MB of
// f32 at Qwen4's 512 values a position); a call reading more decodes each block's (qsa.run).
var qsaMaxUnion = 32768

// qsaState is a layer's rows kept on the host (k, v, ik: the keys, the values and the indexer's
// keys by position) and its groups' keys: n of them, each IndexDim values.
type qsaState struct {
	k, v, ik *qsaStore
	groups   []float32
	n        int
	compress int // positions a group
}

// forget drops the groups that reach position from or past it.
func (st *qsaState) forget(from int) {
	if st.compress > 0 {
		st.n = min(st.n, max(from, 0)/st.compress)
	}
}

// qsaOneLeast is the least weight a position has in runOne before its head's weights are scaled
// to sum to 1 (the best's is 1): e^-30.
const qsaOneLeast = 9.357623e-14

// runOne is run for one dense row (a decode step below the budget: every position up to its own)
// on stores in bf16, whose rows it reads as they are kept: each head's scores as bf16 dot
// products with the positions' keys (flmdec.DotBF16: AVX512-BF16), its output the values'
// weighted sum (AxpyBF16). run decodes every position to f32 for a call, each step and layer
// again, and packs them for a matrix product of 8 rows a kv head: at 1900 positions a step's 10
// layers spent 14 ms on it.
//
// A head is one goroutine's from its scores to its output (a few heads' where the positions are
// few): nothing it computes is another core's, and the heads of a kv head read the same rows. A
// position whose score is 30 or more under the head's best takes no part (its weight is under
// 1e-13 of the best's: nothing of a float32 sum, and the weights far down are subnormal numbers,
// slow to compute with), and its value is not read.
func (s *QSA) runOne(st *qsaState, c *qsaCall, threads int) {
	H, G, D := s.Heads, s.KVHeads, s.HeadDim
	K := c.start + 1
	HG := H / G
	scale := float32(s.Scale)
	row := func(x *qsaStore, p, g int) []uint16 {
		data, _, r := x.at(p)
		return u16view(data[r*x.bytes+2*g*D:], D)
	}
	parallel(threads, H, max(1, (1<<19)/(K*D)), func(lo, hi int) {
		w, om := make([]float32, K), make([]float32, D)
		for h := lo; h < hi; h++ {
			g := h / HG
			q := u16view(c.q[h*D*2:], D)
			mx := float32(math.Inf(-1))
			for p := range w {
				w[p] = scale * flmdec.DotBF16(q, row(st.k, p, g))
				mx = max(mx, w[p])
			}
			for p := range w {
				w[p] = max(w[p]-mx, -60)
			}
			f32.Exp(w, w)
			var sum float32
			for p, e := range w {
				if e < qsaOneLeast {
					w[p] = 0
				} else {
					sum += e
				}
			}
			inv := 1 / sum
			clear(om)
			for p, e := range w {
				if e != 0 {
					flmdec.AxpyBF16(om, e*inv, row(st.v, p, g))
				}
			}
			flmdec.PackBF16(u16view(c.o[h*D*2:], D), om)
		}
	})
}

// qsaCall is a call's rows of a qsa step: n rows from position start; q, iq, k, v and ik the
// rows' (bf16), o the output's rows.
type qsaCall struct {
	start, n int
	q, iq    []byte
	k, v, ik []byte
	o        []byte
	threads  int // 0: GOMAXPROCS
	scratch  *qsaScratch
}

// qsaScratch is a model's buffers for qsa steps, reused from call to call.
type qsaScratch struct {
	qi, sidx []float32 // the sparse rows' indexer queries and their scores of the groups
	kf, vf   []float32 // the call's keys and values in f32, a row a position of the union
	at       []int32   // by position: its row in kf and vf
}

// grow returns b with length n, reallocated where its capacity is less.
func grow[T any](b []T, n int) []T {
	if cap(b) < n {
		return make([]T, n)
	}
	return b[:n]
}

func (c *qsaCall) threadsOr() int {
	if c.threads > 0 {
		return c.threads
	}
	return runtime.GOMAXPROCS(0)
}

// group computes group g's key into dst (IndexDim): its positions' indexer keys averaged
// (rounded to bf16), normed and turned to its first position.
func (s *QSA) group(dst []float32, ik *qsaStore, g int, tmp []float32) {
	C := s.Compress
	clear(dst)
	for t := range C {
		ik.get(g*C+t, tmp)
		for i, v := range tmp {
			dst[i] += v
		}
	}
	for i := range dst {
		dst[i] = roundBF16(dst[i] / float32(C))
	}
	s.norm(dst, s.KNorm)
	s.rope(dst, g*C)
}

// run computes the call's output rows (qsaCall), updating st's groups.
func (s *QSA) run(st *qsaState, c *qsaCall) error {
	H, G, D := s.Heads, s.KVHeads, s.HeadDim
	IH, ID, C := s.IndexHeads, s.IndexDim, s.Compress
	end := c.start + c.n
	switch {
	case c.n <= 0 || c.start < 0:
		return fmt.Errorf("%d rows from %d", c.n, c.start)
	case len(c.q) < c.n*H*D*2 || len(c.iq) < c.n*IH*ID*2 || len(c.o) < c.n*H*D*2:
		return errors.New("rows shorter than the call's")
	case len(c.k) < c.n*G*D*2 || len(c.v) < c.n*G*D*2 || len(c.ik) < c.n*ID*2:
		return errors.New("keys shorter than the call's")
	case st.k == nil || st.v == nil || st.ik == nil:
		return errors.New("no stores")
	}
	sc := c.scratch
	if sc == nil {
		sc = &qsaScratch{}
	}
	threads := c.threadsOr()

	// the call's keys, values and indexer keys into the stores
	tmpW := make([]float32, max(G*D, ID))
	for r := range c.n {
		st.k.put(c.start+r, c.k[r*G*D*2:], tmpW)
		st.v.put(c.start+r, c.v[r*G*D*2:], tmpW)
		st.ik.put(c.start+r, c.ik[r*ID*2:], tmpW)
	}

	// the complete groups up to the last row
	if st.compress != C {
		st.n, st.compress = 0, C
	}
	st.forget(c.start)
	need := end / C
	if cap(st.groups) < need*ID {
		st.groups = append(st.groups[:st.n*ID], make([]float32, need*ID-st.n*ID, max(need, 2*st.n)*ID)...)
	}
	st.groups = st.groups[:need*ID]
	tmp := make([]float32, ID)
	for g := st.n; g < need; g++ {
		s.group(st.groups[g*ID:(g+1)*ID], st.ik, g, tmp)
	}
	st.n = need

	// each row's positions: nil for a dense row (all up to it)
	sel := make([][]int32, c.n)
	var sparse []int
	for r := range c.n {
		if !s.dense(c.start + r) {
			sparse = append(sparse, r)
		}
	}
	if len(sparse) > 0 {
		s.choose(sc, st, c, sparse, sel)
	} else if c.n == 1 && st.k.f == KVBF16 && st.v.f == KVBF16 {
		s.runOne(st, c, threads)
		return nil
	}

	// each row's positions: a dense row's every one up to it
	cols := make([][]int32, c.n)
	var upto []int32 // 0, 1, ...: the dense rows' positions
	for r := range c.n {
		if sel[r] != nil {
			cols[r] = sel[r]
			continue
		}
		for p := len(upto); p <= c.start+r; p++ {
			upto = append(upto, int32(p))
		}
		cols[r] = upto[:c.start+r+1]
	}

	// blocks of up to maxRows rows whose positions together are at most maxKeys, each attended
	// for every kv head over its positions' keys and values (in f32, the block's own copy)
	type block struct {
		rows []int
		keys []int32 // positions, ascending
	}
	const maxRows, maxKeys = 16, 8192
	var blocks []block
	mark := make([]bool, end)
	var cur block
	flush := func() {
		for _, p := range cur.keys {
			mark[p] = false
		}
		slices.Sort(cur.keys)
		blocks = append(blocks, cur)
		cur = block{}
	}
	for r := range c.n {
		fresh := 0
		for _, p := range cols[r] {
			if !mark[p] {
				fresh++
			}
		}
		if len(cur.rows) > 0 && (len(cur.rows) == maxRows || len(cur.keys)+fresh > maxKeys) {
			flush()
		}
		for _, p := range cols[r] {
			if !mark[p] {
				mark[p] = true
				cur.keys = append(cur.keys, p)
			}
		}
		cur.rows = append(cur.rows, r)
	}
	if len(cur.rows) > 0 {
		flush()
	}

	// the union of the blocks' positions in f32 once, where it is at most maxUnion positions (its
	// rows then copied, not decoded again, by each block that reads them); past it each block
	// decodes its own (a long context's chunk: memory bounded whatever the context)
	W := G * D
	var union []int32
	clear(mark)
	for _, b := range blocks {
		for _, p := range b.keys {
			if !mark[p] {
				mark[p] = true
				union = append(union, p)
			}
		}
	}
	var at []int32 // by position: its row in kf, vf
	if len(union) <= qsaMaxUnion {
		at = grow(sc.at, end)
		sc.at = at
		sc.kf, sc.vf = grow(sc.kf, len(union)*W), grow(sc.vf, len(union)*W)
		parallel(threads, len(union), 256, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				p := int(union[i])
				at[p] = int32(i)
				st.k.get(p, sc.kf[i*W:(i+1)*W])
				st.v.get(p, sc.vf[i*W:(i+1)*W])
			}
		})
	}

	type task struct{ b, g int }
	tasks := make([]task, 0, len(blocks)*G)
	for b := range blocks {
		for g := range G {
			tasks = append(tasks, task{b, g})
		}
	}
	HG := H / G
	scale := float32(s.Scale)
	// a call of few rows (a decode step: one block, a task a kv head) leaves most threads idle:
	// each task's products then split their columns over the rest (a step at 2600 tokens, 10
	// layers: 20.7 ms of attention on 2 threads)
	inner := max(1, threads/len(tasks))
	parallel(threads, len(tasks), 1, func(lo, hi int) {
		var qg, sm, om, ex, kb, vb []float32
		var idx []int32
		local := make([]int32, end) // a position's column in the block's product
		for t := lo; t < hi; t++ {
			b, g := blocks[tasks[t].b], tasks[t].g
			K := len(b.keys)
			m := len(b.rows) * HG
			// the block's keys and values of kv head g, a row a position
			// B of the two products: the union's rows read in place, or the block's own decoded
			var kB, vB sgemm.Source
			if at != nil {
				idx = grow(idx, K)
				for j, p := range b.keys {
					idx[j] = at[p]
					local[p] = int32(j)
				}
				kB = gatherT{data: sc.kf, stride: W, off: g * D, idx: idx}
				vB = gatherRows{data: sc.vf, stride: W, off: g * D, idx: idx, n: D}
			} else {
				kb, vb = grow(kb, K*D), grow(vb, K*D)
				for j, p := range b.keys {
					st.k.getRange(int(p), g*D, D, kb[j*D:(j+1)*D])
					st.v.getRange(int(p), g*D, D, vb[j*D:(j+1)*D])
					local[p] = int32(j)
				}
				kB = sgemm.Transposed{Data: kb, Stride: D, N: K}
				vB = sgemm.Matrix{Data: vb, Stride: D, N: D}
			}
			qg = grow(qg, m*D)
			for i, r := range b.rows {
				for hh := range HG {
					vecops.BF16ToF32(qg[(i*HG+hh)*D:(i*HG+hh+1)*D], c.q[((r*H)+g*HG+hh)*D*2:])
				}
			}
			for i := range qg {
				qg[i] *= scale
			}
			sm = grow(sm, m*K)
			clear(sm)
			// the positions in parts over the idle threads (sgemm keeps a product this small on
			// one: its MinWork): each part its own keys' scores, and below its own share of the
			// heads' output, summed
			parts := 1
			if inner > 1 {
				parts = min(inner, K/qsaPart)
			}
			per := K
			if parts > 1 {
				per = ((K+parts-1)/parts + sgemm.NR - 1) / sgemm.NR * sgemm.NR
			}
			kSub := func(lo, hi int) sgemm.Source {
				if at != nil {
					return gatherT{data: sc.kf, stride: W, off: g * D, idx: idx[lo:hi]}
				}
				return sgemm.Transposed{Data: kb[lo*D:], Stride: D, N: hi - lo}
			}
			vSub := func(lo, hi int) sgemm.Source {
				if at != nil {
					return gatherRows{data: sc.vf, stride: W, off: g * D, idx: idx[lo:hi], n: D}
				}
				return sgemm.Matrix{Data: vb[lo*D:], Stride: D, N: D}
			}
			if parts > 1 {
				var wg sync.WaitGroup
				for lo := 0; lo < K; lo += per {
					wg.Add(1)
					go func(lo, hi int) {
						defer wg.Done()
						sgemm.MulAdd(m, hi-lo, D, sgemm.A{Data: qg, Stride: D}, kSub(lo, hi), sm[lo:], K, 1)
					}(lo, min(K, lo+per))
				}
				wg.Wait()
			} else {
				sgemm.MulAdd(m, K, D, sgemm.A{Data: qg, Stride: D}, kB, sm, K, 1)
			}
			// each row's softmax over its positions, the block's others zero
			for i, r := range b.rows {
				cs := cols[r]
				ex = grow(ex, len(cs))
				for hh := range HG {
					srow := sm[(i*HG+hh)*K : (i*HG+hh+1)*K]
					mx := float32(math.Inf(-1))
					for k, p := range cs {
						v := srow[local[p]]
						ex[k] = v
						mx = max(mx, v)
					}
					for k := range ex {
						ex[k] -= mx
					}
					f32.Exp(ex, ex)
					var sum float32
					for _, e := range ex {
						sum += e
					}
					clear(srow)
					inv := 1 / sum
					for k, p := range cs {
						srow[local[p]] = ex[k] * inv
					}
				}
			}
			om = grow(om, m*D)
			clear(om)
			if parts > 1 {
				n := (K + per - 1) / per
				omp := make([]float32, n*m*D)
				var wg sync.WaitGroup
				for i := 0; i < n; i++ {
					wg.Add(1)
					go func(i, lo, hi int) {
						defer wg.Done()
						sgemm.MulAdd(m, D, hi-lo, sgemm.A{Data: sm[lo:], Stride: K}, vSub(lo, hi), omp[i*m*D:(i+1)*m*D], D, 1)
					}(i, i*per, min(K, (i+1)*per))
				}
				wg.Wait()
				for i := 0; i < n; i++ {
					f32.Axpy(om, 1, omp[i*m*D:(i+1)*m*D])
				}
			} else {
				sgemm.MulAdd(m, D, K, sgemm.A{Data: sm, Stride: K}, vB, om, D, 1)
			}
			for i, r := range b.rows {
				for hh := range HG {
					flmdec.PackBF16(u16view(c.o[((r*H)+g*HG+hh)*D*2:], D), om[(i*HG+hh)*D:(i*HG+hh+1)*D])
				}
			}
		}
	})
	return nil
}

// choose fills sel[r] for each of the sparse rows: the positions of its best groups (ascending)
// and of the unfinished group up to it.
func (s *QSA) choose(sc *qsaScratch, st *qsaState, c *qsaCall, sparse []int, sel [][]int32) {
	IH, ID, C := s.IndexHeads, s.IndexDim, s.Compress
	n := st.n
	m := len(sparse) * IH
	sc.qi = grow(sc.qi, m*ID)
	for i, r := range sparse {
		p := c.start + r
		for h := range IH {
			x := sc.qi[(i*IH+h)*ID : (i*IH+h+1)*ID]
			vecops.BF16ToF32(x, c.iq[(r*IH+h)*ID*2:])
			s.norm(x, s.QNorm)
			s.rope(x, p)
			for k := range x {
				x[k] = roundBF16(x[k])
			}
		}
	}
	sc.sidx = grow(sc.sidx, m*n)
	clear(sc.sidx)
	sgemm.MulAdd(m, n, ID, sgemm.A{Data: sc.qi, Stride: ID},
		sgemm.Transposed{Data: st.groups, Stride: ID, N: n}, sc.sidx, n, c.threadsOr())
	top := s.Budget / C
	inv := float32(1 / math.Sqrt(float64(ID)))
	parallel(c.threadsOr(), len(sparse), 4, func(lo, hi int) {
		score := make([]float32, n)
		order := make([]int32, n)
		for i := lo; i < hi; i++ {
			r := sparse[i]
			p := c.start + r
			cg := (p + 1) / C // the complete groups
			sv := score[:cg]
			clear(sv)
			for h := range IH {
				row := sc.sidx[(i*IH+h)*n : (i*IH+h+1)*n]
				for g := range cg {
					sv[g] += max(row[g], 0)
				}
			}
			for g := range sv {
				sv[g] *= inv
			}
			od := order[:cg]
			for g := range od {
				od[g] = int32(g)
			}
			best := selectTop(od, sv, top)
			slices.Sort(best)
			out := make([]int32, 0, top*C+C-1)
			for _, g := range best {
				for t := range C {
					out = append(out, g*int32(C)+int32(t))
				}
			}
			for q := cg * C; q <= p; q++ { // the unfinished group
				out = append(out, int32(q))
			}
			sel[r] = out
		}
	})
}

// selectTop reorders idx so that its first k are the indices of the k largest scores (ties to
// the lower index, as a stable sort's first k), and returns them.
func selectTop(idx []int32, score []float32, k int) []int32 {
	if k >= len(idx) {
		return idx
	}
	better := func(a, b int32) bool { // a before b
		if score[a] != score[b] {
			return score[a] > score[b]
		}
		return a < b
	}
	lo, hi := 0, len(idx)-1
	for lo < hi {
		// median of three as the pivot
		mid := lo + (hi-lo)/2
		if better(idx[mid], idx[lo]) {
			idx[lo], idx[mid] = idx[mid], idx[lo]
		}
		if better(idx[hi], idx[lo]) {
			idx[lo], idx[hi] = idx[hi], idx[lo]
		}
		if better(idx[hi], idx[mid]) {
			idx[mid], idx[hi] = idx[hi], idx[mid]
		}
		pivot := idx[mid]
		i, j := lo, hi
		for i <= j {
			for better(idx[i], pivot) {
				i++
			}
			for better(pivot, idx[j]) {
				j--
			}
			if i <= j {
				idx[i], idx[j] = idx[j], idx[i]
				i++
				j--
			}
		}
		switch {
		case k-1 <= j:
			hi = j
		case k-1 >= i:
			lo = i
		default:
			return idx[:k]
		}
	}
	return idx[:k]
}

// parallel runs f over [0, n) in pieces of about grain or more, on up to threads goroutines.
func parallel(threads, n, grain int, f func(lo, hi int)) {
	if n <= 0 {
		return
	}
	parts := min(threads, (n+grain-1)/grain)
	if parts <= 1 {
		f(0, n)
		return
	}
	step := max(grain, n/(4*parts))
	var mu sync.Mutex
	var wg sync.WaitGroup
	at := 0
	for range parts {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				mu.Lock()
				lo := at
				at += step
				mu.Unlock()
				if lo >= n {
					return
				}
				f(lo, min(n, lo+step))
			}
		}()
	}
	wg.Wait()
}

// qsaPart is the fewest positions of a part of a call of few rows' keys (run's parts).
const qsaPart = 256

// qsaStep runs a qsa host step of v for the call's n rows from position start: the rows the
// call's commands wrote (q, the indexer's queries, k, v, the indexer's key) read, the output
// rows written for the next command.
func (m *Model) qsaStep(v *version, h *HostStep, start, n int) error {
	s := h.QSA
	if s == nil || len(h.Reads) != 5 || len(h.Writes) != 1 {
		return fmt.Errorf("iron: qsa of layer %d: no shape, or %d reads and %d writes", h.Layer, len(h.Reads), len(h.Writes))
	}
	if err := s.check(); err != nil {
		return fmt.Errorf("iron: qsa of layer %d: %w", h.Layer, err)
	}
	H, G, D, IH, ID := s.Heads, s.KVHeads, s.HeadDim, s.IndexHeads, s.IndexDim
	var rows [5][]byte
	for i, w := range [5]int{H * D, IH * ID, G * D, G * D, ID} {
		b, err := m.viewRegion(v, h.Reads[i], n*w*2)
		if err != nil {
			return fmt.Errorf("iron: qsa of layer %d: %w", h.Layer, err)
		}
		rows[i] = b
	}
	o, err := m.region(v, h.Writes[0])
	if err != nil {
		return err
	}
	if len(o) < n*H*D*2 {
		return fmt.Errorf("iron: qsa of layer %d: %s holds fewer than %d rows", h.Layer, h.Writes[0].Name, n)
	}
	st := m.qsaLayer(h.Layer, s)
	c := &qsaCall{start: start, n: n, q: rows[0], iq: rows[1], k: rows[2], v: rows[3], ik: rows[4],
		o: o[:n*H*D*2], scratch: &m.qsaScratch}
	if err := s.run(st, c); err != nil {
		return fmt.Errorf("iron: qsa of layer %d: %w", h.Layer, err)
	}
	return m.buffer(v, h.Writes[0].Argument).SyncToDevice(h.Writes[0].Offset, n*H*D*2)
}

// qsaForget drops every layer's groups' keys that reach position from or past it (rows written
// there by the host: ImportRows).
func (m *Model) qsaForget(from int) {
	for _, st := range m.qsa {
		st.forget(from)
	}
}

// gatherT is a product's B whose column c is row idx[c] of data (stride apart, from off): the
// keys a block of rows reads, transposed.
type gatherT struct {
	data        []float32
	stride, off int
	idx         []int32
}

func (t gatherT) Pack(dst []float32, k0, kc, j0, nc int) {
	const NR = sgemm.NR
	n := len(t.idx)
	for p := 0; p*NR < nc; p++ {
		d := dst[p*kc*NR:][:kc*NR]
		c0 := j0 + p*NR
		w := min(NR, n-c0)
		for c := range w {
			col := t.data[int(t.idx[c0+c])*t.stride+t.off+k0:][:kc]
			for kk, v := range col {
				d[kk*NR+c] = v
			}
		}
		if w < NR {
			for kk := range kc {
				clear(d[kk*NR+w : kk*NR+NR])
			}
		}
	}
}

// gatherRows is a product's B (k x n) whose row r is row idx[r] of data (stride apart, from
// off): the values a block of rows reads.
type gatherRows struct {
	data        []float32
	stride, off int
	idx         []int32
	n           int
}

func (g gatherRows) Pack(dst []float32, k0, kc, j0, nc int) {
	const NR = sgemm.NR
	for p := 0; p*NR < nc; p++ {
		d := dst[p*kc*NR:][:kc*NR]
		c0 := j0 + p*NR
		w := min(NR, g.n-c0)
		for kk := range kc {
			row := g.data[int(g.idx[k0+kk])*g.stride+g.off+c0:]
			o := d[kk*NR : kk*NR+NR]
			copy(o, row[:w])
			clear(o[w:])
		}
	}
}
