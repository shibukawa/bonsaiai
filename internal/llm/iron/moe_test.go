package iron

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"sort"
	"testing"
)

func TestTopK(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for trial := 0; trial < 200; trial++ {
		vals := make([]float32, 256)
		for i := range vals {
			vals[i] = float32(r.Intn(40)) // ties
		}
		order := make([]int, len(vals))
		for i := range order {
			order[i] = i
		}
		sort.SliceStable(order, func(a, b int) bool { return vals[order[a]] > vals[order[b]] })
		best := make([]int, 8)
		topK(best, vals)
		for k := range best {
			if best[k] != order[k] {
				t.Fatalf("trial %d: top %v, a stable sort's %v", trial, best, order[:8])
			}
		}
	}
}

// TestSigmoidRouter checks LFM2-MoE's routing against its definition: the top of sigmoid + bias
// (a bias can choose an expert with a smaller score), the weights the chosen's scores over their
// sum times the scale, in bf16.
func TestSigmoidRouter(t *testing.T) {
	const E, L, top = 32, 64, 4
	r := rand.New(rand.NewSource(2))
	h := &HostStep{Experts: E, Top: top, Bias: make([]float32, E), Scale: 1.5}
	for i := range h.Bias {
		h.Bias[i] = float32(r.NormFloat64()) * 0.2
	}
	rt := newSigmoidRouter(h)
	const rows = 50
	logits := make([]byte, 2*rows*L)
	for i := 0; i < rows*L; i++ {
		putBF16(logits, i, float32(r.NormFloat64())*2)
	}
	biased := 0
	for row := 0; row < rows; row++ {
		s, pick := make([]float64, E), make([]float32, E)
		for i := range s {
			s[i] = 1 / (1 + math.Exp(-float64(bf16At(logits, row*L+i))))
			pick[i] = float32(s[i]) + h.Bias[i]
		}
		order := make([]int, E)
		for i := range order {
			order[i] = i
		}
		sort.SliceStable(order, func(a, b int) bool { return pick[order[a]] > pick[order[b]] })
		byScore := make([]int, E)
		copy(byScore, order)
		sort.SliceStable(byScore, func(a, b int) bool { return s[byScore[a]] > s[byScore[b]] })
		var sum float64
		for _, e := range order[:top] {
			sum += s[e]
		}
		rt.route(logits, row, L)
		var wsum float64
		for k, e := range rt.best {
			if e != order[k] {
				t.Fatalf("row %d: experts %v, by score + bias %v", row, rt.best, order[:top])
			}
			if e != byScore[k] {
				biased++
			}
			want := s[e] / sum * 1.5
			if d := math.Abs(float64(rt.w[k]) - want); d > want/128 {
				t.Fatalf("row %d: expert %d's weight %g, want %g", row, e, rt.w[k], want)
			}
			if rt.w[k] != roundBF16(rt.w[k]) {
				t.Fatalf("row %d: weight %g is no bf16", row, rt.w[k])
			}
			wsum += float64(rt.w[k])
		}
		if math.Abs(wsum-1.5) > 0.02 {
			t.Fatalf("row %d: the weights sum to %g", row, wsum)
		}
	}
	if biased == 0 {
		t.Fatal("the bias changed no choice: the test does not cover it")
	}
	// no scale in the step: 1
	h.Scale = 0
	rt = newSigmoidRouter(h)
	rt.route(logits, 0, L)
	var wsum float32
	for _, w := range rt.w {
		wsum += w
	}
	if math.Abs(float64(wsum)-1) > 0.02 {
		t.Fatalf("without a scale the weights sum to %g", wsum)
	}
}

// TestGatherSlots checks the slots of a chunk's rows by expert: every choice in one slot of its
// expert, at the row among the slots' rows that at names, no slot over its rows, an expert's
// rows in the chunk's order.
func TestGatherSlots(t *testing.T) {
	const E, top, R = 32, 4, 16
	r := rand.New(rand.NewSource(3))
	for _, n := range []int{1, 5, 97, 300} {
		ids := make([]int32, n*top)
		for tok := 0; tok < n; tok++ {
			// a few experts take most rows, so that some need several slots; a row's are distinct
			p, q := r.Perm(8), r.Perm(E-8)
			for k := 0; k < top; k++ {
				ids[tok*top+k] = int32(p[k])
				if r.Intn(4) == 0 {
					ids[tok*top+k] = int32(8 + q[k])
				}
			}
		}
		slots, at := gatherSlots(ids, E, top, R)
		rows := 0
		for i, s := range slots {
			if len(s.rows) == 0 || len(s.rows) > R || s.first != rows {
				t.Fatalf("n %d: slot %d of %d rows from %d, after %d rows", n, i, len(s.rows), s.first, rows)
			}
			if i > 0 && slots[i-1].expert == s.expert && len(slots[i-1].rows) != R {
				t.Fatalf("n %d: expert %d has a further slot after one of %d rows", n, s.expert, len(slots[i-1].rows))
			}
			if i > 0 && slots[i-1].expert > s.expert {
				t.Fatalf("n %d: the slots are not in order of the experts", n)
			}
			for j := 1; j < len(s.rows); j++ {
				if s.rows[j] <= s.rows[j-1] {
					t.Fatalf("n %d: slot %d's rows %v are not in order", n, i, s.rows)
				}
			}
			rows += len(s.rows)
		}
		if rows != n*top {
			t.Fatalf("n %d: %d rows in the slots, %d choices", n, rows, n*top)
		}
		seen := make([]bool, rows)
		for c, a := range at {
			if seen[a] {
				t.Fatalf("n %d: two choices at row %d", n, a)
			}
			seen[a] = true
			var s gatherSlot
			for _, x := range slots {
				if int(a) >= x.first && int(a) < x.first+len(x.rows) {
					s = x
				}
			}
			if int32(s.expert) != ids[c] || s.rows[int(a)-s.first] != int32(c/top) {
				t.Fatalf("n %d: choice %d (row %d, expert %d) at %d, in expert %d's slot", n, c, c/top, ids[c], a, s.expert)
			}
		}
	}
}

// TestSoftmaxRouter checks softmaxRouter (and routeRows) bit for bit against the loop
// moeHostRoute and moeHostRouteMX4 ran before they shared it: the top of the first E logits,
// ties to the lower index, weights exp(l - l_top) over their sum in float64, rounded to bf16.
func TestSoftmaxRouter(t *testing.T) {
	const E, L, top, n = 256, 320, 8, 64
	r := rand.New(rand.NewSource(4))
	logits := make([]byte, 2*n*L)
	for i := 0; i < n*L; i++ {
		putBF16(logits, i, float32(r.Intn(64)-32)/8) // ties
	}
	sr := newSoftmaxRouter(E, top)
	var shared []float32
	ids, w := routeRows(sr, logits, n, L, func(t int) { shared = append(shared, sr.vals[E]) })
	order := make([]int, top)
	vals := make([]float32, L)
	for row := 0; row < n; row++ {
		for i := range vals {
			vals[i] = bf16At(logits, row*L+i)
		}
		topK(order, vals[:E])
		var sum float64
		e := make([]float64, top)
		for k := 0; k < top; k++ {
			e[k] = math.Exp(float64(vals[order[k]] - vals[order[0]]))
			sum += e[k]
		}
		for k := 0; k < top; k++ {
			if ids[row*top+k] != int32(order[k]) || math.Float32bits(w[row*top+k]) != math.Float32bits(roundBF16(float32(e[k]/sum))) {
				t.Fatalf("row %d rank %d: expert %d weight %g, the loop's %d %g", row, k, ids[row*top+k], w[row*top+k], order[k], roundBF16(float32(e[k]/sum)))
			}
		}
		if shared[row] != vals[E] {
			t.Fatalf("row %d: vals[E] %g, want %g", row, shared[row], vals[E])
		}
	}
}

// TestCombineRows checks combineRows bit for bit against the loops moe_combine (with a shared
// expert's row and gate) and moe_gather_combine (without) ran before they shared it.
func TestCombineRows(t *testing.T) {
	const n, K, top = 37, 128, 4
	r := rand.New(rand.NewSource(5))
	bf := func(m int) []byte {
		b := make([]byte, 2*m)
		for i := 0; i < m; i++ {
			putBF16(b, i, float32(r.NormFloat64()))
		}
		return b
	}
	resid, sh, ys := bf(n*K), bf(n*K), bf(n*top*K)
	gate, w := make([]float32, n), make([]float32, n*top)
	for i := range gate {
		gate[i] = roundBF16(r.Float32())
	}
	for i := range w {
		w[i] = roundBF16(r.Float32())
	}
	at := r.Perm(n * top)
	row := func(c int) []byte { return ys[2*at[c]*K : 2*(at[c]+1)*K] }
	for _, withShared := range []bool{true, false} {
		got := make([]byte, 2*n*K)
		if withShared {
			combineRows(got, resid, sh, gate, w, n, K, top, row)
		} else {
			combineRows(got, resid, nil, nil, w, n, K, top, row)
		}
		want := make([]byte, 2*n*K)
		acc := make([]float32, K)
		for tok := 0; tok < n; tok++ {
			for i := range acc {
				acc[i] = bf16At(resid[2*tok*K:], i)
				if withShared {
					acc[i] = bf16At(resid[2*tok*K:], i) + gate[tok]*bf16At(sh[2*tok*K:], i)
				}
			}
			for k := 0; k < top; k++ {
				c := tok*top + k
				for i := range acc {
					acc[i] += w[c] * bf16At(row(c), i)
				}
			}
			for i, x := range acc {
				putBF16(want[2*tok*K:], i, x)
			}
		}
		if string(got) != string(want) {
			t.Fatalf("shared %v: combineRows differs from the loop", withShared)
		}
	}
}

// TestByExpert checks byExpert against the loop moe_route's passes grouped their choices by:
// each expert's choices (row × top + rank) of a run of rows, in the rows' order.
func TestByExpert(t *testing.T) {
	const E, top, n, size = 64, 8, 50, 256
	r := rand.New(rand.NewSource(6))
	ids := make([]int32, n*top)
	for i := range ids {
		ids[i] = int32(r.Intn(E))
	}
	lo, hi := 7, 31 // a pass's rows
	got := byExpert(ids[lo*top:hi*top], size, lo*top)
	want := make([][]int, size)
	for tok := lo; tok < hi; tok++ {
		for k := 0; k < top; k++ {
			e := ids[tok*top+k]
			want[e] = append(want[e], tok*top+k)
		}
	}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("byExpert %v, the loop's %v", got, want)
	}
}

// TestSigmoidRouterGroups checks Ling's group-limited routing (BailingMoeV2Gate's
// group_limited_topk) against a plain reading of it: groups scored by their two largest score +
// bias, the best GroupTop kept, the top of score + bias among their experts.
func TestSigmoidRouterGroups(t *testing.T) {
	const E, L, top, groups, groupTop = 256, 256, 8, 8, 4
	r := rand.New(rand.NewSource(3))
	h := &HostStep{Experts: E, Top: top, Bias: make([]float32, E), Scale: 2.5, Groups: groups, GroupTop: groupTop, Eps: 1e-20}
	for i := range h.Bias {
		h.Bias[i] = float32(r.NormFloat64()) * 0.05
	}
	rt := newSigmoidRouter(h)
	const rows = 40
	logits := make([]byte, 2*rows*L)
	for i := 0; i < rows*L; i++ {
		putBF16(logits, i, float32(r.NormFloat64())*2)
	}
	limited := 0
	for row := 0; row < rows; row++ {
		s, pick := make([]float32, E), make([]float32, E)
		for i := range s {
			s[i] = float32(1 / (1 + math.Exp(-float64(bf16At(logits, row*L+i)))))
			pick[i] = s[i] + h.Bias[i]
		}
		n := E / groups
		score := make([]float32, groups)
		for g := range score {
			v := append([]float32(nil), pick[g*n:(g+1)*n]...)
			sort.Slice(v, func(a, b int) bool { return v[a] > v[b] })
			score[g] = v[0] + v[1]
		}
		gs := make([]int, groups)
		for i := range gs {
			gs[i] = i
		}
		sort.SliceStable(gs, func(a, b int) bool { return score[gs[a]] > score[gs[b]] })
		var cand []int
		for _, g := range gs[:groupTop] {
			for i := g * n; i < (g+1)*n; i++ {
				cand = append(cand, i)
			}
		}
		sort.SliceStable(cand, func(a, b int) bool {
			if pick[cand[a]] != pick[cand[b]] {
				return pick[cand[a]] > pick[cand[b]]
			}
			return cand[a] < cand[b]
		})
		all := make([]int, E)
		for i := range all {
			all[i] = i
		}
		sort.SliceStable(all, func(a, b int) bool { return pick[all[a]] > pick[all[b]] })
		if !slices.Equal(all[:top], cand[:top]) {
			limited++
		}
		var sum float32
		for _, e := range cand[:top] {
			sum += s[e]
		}
		rt.route(logits, row, L)
		for k, e := range rt.best {
			if e != cand[k] {
				t.Fatalf("row %d: experts %v, want %v", row, rt.best, cand[:top])
			}
			if want := roundBF16(s[e] * (2.5 / (sum + 1e-20))); rt.w[k] != want {
				t.Fatalf("row %d: weight %d %v, want %v", row, k, rt.w[k], want)
			}
		}
	}
	if limited == 0 {
		t.Fatal("no row's choice changed by the groups: the test does not test them")
	}
}

// TestSharedSlots checks that the shared expert's slots take every row once, in order, after the
// routed experts' rows.
func TestSharedSlots(t *testing.T) {
	ids := []int32{0, 1, 1, 2, 0, 2} // 3 rows of 2
	slots, at := gatherSlots(ids, 3, 2, 256)
	first := len(ids)
	slots = sharedSlots(slots, first, 600, 256)
	var shared []gatherSlot
	for _, s := range slots {
		if s.expert == sharedExpert {
			shared = append(shared, s)
		}
	}
	if len(shared) != 3 || len(shared[0].rows) != 256 || len(shared[2].rows) != 88 {
		t.Fatalf("shared slots %d, rows %d .. %d", len(shared), len(shared[0].rows), len(shared[len(shared)-1].rows))
	}
	for _, s := range shared {
		for r, row := range s.rows {
			if s.first+r != first+int(row) {
				t.Fatalf("shared row %d at %d, want %d", row, s.first+r, first+int(row))
			}
		}
	}
	if len(at) != len(ids) {
		t.Fatalf("%d choices' rows", len(at))
	}
}

// TestImageRouter: the rows ImageRows marks take the image router (its logits from ImageAt, its
// bias), the others the text router; one choice for routeRows either way.
func TestImageRouter(t *testing.T) {
	const E, L, top = 8, 16, 2
	h := &HostStep{Layer: 1, Experts: E, Top: top, Score: "sigmoid", Bias: make([]float32, E), ImageBias: make([]float32, E), ImageAt: E, Scale: 1}
	h.ImageBias[3] = 10 // the image router's bias alone picks expert 3
	logits := make([]byte, 2*3*L)
	for row := 0; row < 3; row++ {
		putBF16(logits, row*L+0, 4) // text: 0 and 1
		putBF16(logits, row*L+1, 3)
		putBF16(logits, row*L+E+6, 4) // image: 6, and 3 by its bias
	}
	text, err := newRouter(h)
	if err != nil {
		t.Fatal(err)
	}
	r, err := newImageRouter(h, text, L, 10, func(pos int) bool { return pos == 11 })
	if err != nil {
		t.Fatal(err)
	}
	ids, _ := routeRows(r, logits, 3, L, nil)
	want := []int32{0, 1, 3, 6, 0, 1}
	if !slices.Equal(ids, want) {
		t.Fatalf("ids %v, want %v", ids, want)
	}
	h.ImageAt = 12 // past the row
	if _, err := newImageRouter(h, text, L, 0, func(int) bool { return false }); err == nil {
		t.Fatal("an image router past the logits' row was taken")
	}
}

// TestRowsPassTiles checks x's stream in objects of sb rows (iron_moep's stream_x_tiles): each
// expert's rows by k-block and object, zeros past its count (over a stale buffer), gate then up,
// and the counts' padding and tail words.
func TestRowsPassTiles(t *testing.T) {
	const K, top, sb, a = 2 * moeKT, 2, 4, 16
	rows := make([]byte, 2*3*K) // 3 tokens, value t*K + i (as bf16 bits)
	for i := 0; i < 3*K; i++ {
		rows[2*i], rows[2*i+1] = byte(i), byte(i>>8)
	}
	groups := [][]int{{0, 2, 3, 5, 4}, nil, {1}} // choices: token = choice / top
	buf := make([]byte, 1<<16)
	for i := range buf {
		buf[i] = 0xff
	}
	rt := &moeRoute{pass: make([]int32, 6), row: make([]int32, 6)}
	objs := 2 * (K / moeKT) * 4 // the stream's
	ps := rowsPass(rt, 0, groups, rows, a, K, top, moeTiles{sb: sb, objs: objs, passes: 2}, &buf)
	word := func(e int) int { return int(int32(binary.LittleEndian.Uint32(ps.counts[4*e:]))) }
	if word(0) != 5 || word(1) != 0 || word(2) != 1 || word(moePad) != a-6 || word(moeTail) != objs-2*2*3 {
		t.Fatalf("counts %d %d %d pad %d tail %d", word(0), word(1), word(2), word(moePad), word(moeTail))
	}
	if rt.row[4] != 4 || rt.row[1] != 5 {
		t.Fatalf("rows %v", rt.row)
	}
	val := func(x int) int { return int(binary.LittleEndian.Uint16(ps.xs[2*x:])) }
	x := 0
	for _, list := range groups {
		n := (len(list) + sb - 1) / sb * sb
		for g := 0; g < 2; g++ {
			for kb := 0; kb < K/moeKT; kb++ {
				for i := 0; i < n; i++ {
					for j := 0; j < moeKT; j++ {
						want := 0
						if i < len(list) {
							want = list[i]/top*K + kb*moeKT + j
						}
						if got := val(x); got != want {
							t.Fatalf("x[%d] (row %d k-block %d) = %d, want %d", x, i, kb, got, want)
						}
						x++
					}
				}
			}
		}
	}
	if 2*x != len(ps.xs) {
		t.Fatalf("stream of %d bytes, want %d", len(ps.xs), 2*x)
	}
}
