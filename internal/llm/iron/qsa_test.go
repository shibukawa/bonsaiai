package iron

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"sort"
	"testing"
)

// qsaData is a sequence's rows of a qsa step's inputs, by position (bf16).
type qsaData struct {
	q, iq, keys, values, ikeys []byte
}

func randBF16(rng *rand.Rand, n int, s float64) []byte {
	b := make([]byte, 2*n)
	for i := range n {
		putBF16(b, i, float32(rng.NormFloat64()*s))
	}
	return b
}

func newQSAData(s *QSA, T int, seed uint64) *qsaData {
	rng := rand.New(rand.NewPCG(seed, 7))
	return &qsaData{
		q:      randBF16(rng, T*s.Heads*s.HeadDim, 1),
		iq:     randBF16(rng, T*s.IndexHeads*s.IndexDim, 1),
		keys:   randBF16(rng, T*s.KVHeads*s.HeadDim, 1),
		values: randBF16(rng, T*s.KVHeads*s.HeadDim, 1),
		ikeys:  randBF16(rng, T*s.IndexDim, 1),
	}
}

func testQSA(budget int) *QSA {
	s := &QSA{Heads: 4, KVHeads: 2, HeadDim: 64, IndexHeads: 2, IndexDim: 32, Budget: budget, Compress: 4,
		Rotary: 16, Theta: 10000, Eps: 1e-6, Scale: 0.125}
	rng := rand.New(rand.NewPCG(3, 3))
	for range s.IndexDim {
		s.QNorm = append(s.QNorm, float32(1+0.1*rng.NormFloat64()))
		s.KNorm = append(s.KNorm, float32(1+0.1*rng.NormFloat64()))
	}
	return s
}

// qsaReference is the output of the row at position p, from scratch: transformers' indexer (every
// group's key, the scores, a stable sort's best) and the attention over the chosen in float64.
func qsaReference(s *QSA, d *qsaData, p int) []float64 {
	H, G, D, IH, ID, C := s.Heads, s.KVHeads, s.HeadDim, s.IndexHeads, s.IndexDim, s.Compress
	bf := func(b []byte, i int) float64 { return float64(bf16At(b, i)) }
	var chosen []int
	cg := (p + 1) / C
	if cg <= s.Budget/C {
		for t := 0; t <= p; t++ {
			chosen = append(chosen, t)
		}
	} else {
		keys := make([][]float32, cg)
		for g := range cg {
			k := make([]float32, ID)
			for i := range ID {
				var sum float32
				for t := range C {
					sum += bf16At(d.ikeys, (g*C+t)*ID+i)
				}
				k[i] = roundBF16(sum / float32(C))
			}
			s.norm(k, s.KNorm)
			s.rope(k, g*C)
			keys[g] = k
		}
		qs := make([][]float32, IH)
		for h := range IH {
			x := make([]float32, ID)
			for i := range ID {
				x[i] = bf16At(d.iq, (p*IH+h)*ID+i)
			}
			s.norm(x, s.QNorm)
			s.rope(x, p)
			for i := range x {
				x[i] = roundBF16(x[i])
			}
			qs[h] = x
		}
		score := make([]float64, cg)
		for g := range cg {
			for h := range IH {
				var dot float64
				for i := range ID {
					dot += float64(qs[h][i]) * float64(keys[g][i])
				}
				score[g] += math.Max(dot, 0)
			}
			score[g] /= math.Sqrt(float64(ID))
		}
		order := make([]int, cg)
		for g := range order {
			order[g] = g
		}
		sort.SliceStable(order, func(a, b int) bool { return score[order[a]] > score[order[b]] })
		for _, g := range order[:s.Budget/C] {
			for t := range C {
				chosen = append(chosen, g*C+t)
			}
		}
		for t := cg * C; t <= p; t++ {
			chosen = append(chosen, t)
		}
	}
	out := make([]float64, H*D)
	for h := range H {
		g := h / (H / G)
		logits := make([]float64, len(chosen))
		mx := math.Inf(-1)
		for j, t := range chosen {
			var dot float64
			for i := range D {
				dot += bf(d.q, (p*H+h)*D+i) * bf(d.keys, (t*G+g)*D+i)
			}
			logits[j] = dot * s.Scale
			mx = math.Max(mx, logits[j])
		}
		var sum float64
		for j := range logits {
			logits[j] = math.Exp(logits[j] - mx)
			sum += logits[j]
		}
		for j, t := range chosen {
			for i := range D {
				out[h*D+i] += logits[j] / sum * bf(d.values, (t*G+g)*D+i)
			}
		}
	}
	return out
}

// qsaRun runs rows [start, start+n) of d through s.run.
func qsaRun(t testing.TB, s *QSA, st *qsaState, sc *qsaScratch, d *qsaData, start, n int) []byte {
	t.Helper()
	H, G, D, IH, ID := s.Heads, s.KVHeads, s.HeadDim, s.IndexHeads, s.IndexDim
	o := make([]byte, n*H*D*2)
	cut := func(b []byte, w int) []byte { return b[start*w*2 : (start+n)*w*2] }
	c := &qsaCall{start: start, n: n, q: cut(d.q, H*D), iq: cut(d.iq, IH*ID),
		k: cut(d.keys, G*D), v: cut(d.values, G*D), ik: cut(d.ikeys, ID), o: o, scratch: sc, threads: 3}
	if _, bench := t.(*testing.B); bench {
		c.threads = 0 // all of them
	}
	if err := s.run(st, c); err != nil {
		t.Fatal(err)
	}
	return o
}

// newQSAState is a layer's state in format f.
func newQSAState(s *QSA, f KVFormat) *qsaState {
	W := s.KVHeads * s.HeadDim
	return &qsaState{k: newQSAStore(f, W, s.HeadDim), v: newQSAStore(f, W, s.HeadDim), ik: newQSAStore(f, s.IndexDim, s.IndexDim)}
}

// quantized is d with its keys, values and indexer keys through format f and back (rounded to
// bf16): what the step reads of them.
func quantized(s *QSA, d *qsaData, f KVFormat, T int) *qsaData {
	out := *d
	W := s.KVHeads * s.HeadDim
	for _, x := range []struct {
		b    *[]byte
		w, h int
	}{{&out.keys, W, s.HeadDim}, {&out.values, W, s.HeadDim}, {&out.ikeys, s.IndexDim, s.IndexDim}} {
		st := newQSAStore(f, x.w, x.h)
		src := *x.b
		dst := make([]byte, len(src))
		tmp := make([]float32, x.w)
		for p := range T {
			st.put(p, src[p*x.w*2:], tmp)
			st.getBF16(p, dst[p*x.w*2:], tmp)
		}
		*x.b = dst
	}
	return &out
}

func checkQSARows(t *testing.T, s *QSA, d *qsaData, o []byte, start, n int, what string) {
	t.Helper()
	W := s.Heads * s.HeadDim
	for r := range n {
		ref := qsaReference(s, d, start+r)
		var worst, top float64
		for i, v := range ref {
			worst = math.Max(worst, math.Abs(float64(bf16At(o, r*W+i))-v))
			top = math.Max(top, math.Abs(v))
		}
		if worst > 0.01*top+1e-3 {
			t.Fatalf("%s: row at %d: off by %.4g of %.4g", what, start+r, worst, top)
		}
	}
}

func TestQSAAgainstReference(t *testing.T) {
	for _, f := range []KVFormat{KVBF16, KVInt8, KVInt4} {
		t.Run(f.String(), func(t *testing.T) { testQSAAgainstReference(t, f) })
	}
	// each block's keys decoded on its own (a call reading more than qsaMaxUnion positions)
	defer func(n int) { qsaMaxUnion = n }(qsaMaxUnion)
	qsaMaxUnion = 8
	for _, f := range []KVFormat{KVBF16, KVInt4} {
		t.Run(f.String()+"-blocks", func(t *testing.T) { testQSAAgainstReference(t, f) })
	}
}

// testQSAAgainstReference runs the step in format f against the reference on the keys and
// values as f keeps them.
func testQSAAgainstReference(t *testing.T, f KVFormat) {
	s := testQSA(16) // dense up to position 18
	if err := s.check(); err != nil {
		t.Fatal(err)
	}
	const T = 120
	d := newQSAData(s, T, 1)
	ref := quantized(s, d, f, T)
	st, sc := newQSAState(s, f), &qsaScratch{}
	// a prompt of two chunks, decode steps, a check of three rows
	o := qsaRun(t, s, st, sc, d, 0, 64)
	checkQSARows(t, s, ref, o, 0, 64, "chunk 0")
	o = qsaRun(t, s, st, sc, d, 64, 40)
	checkQSARows(t, s, ref, o, 64, 40, "chunk 1")
	for p := 104; p < 110; p++ {
		o = qsaRun(t, s, st, sc, d, p, 1)
		checkQSARows(t, s, ref, o, p, 1, "step")
	}
	o = qsaRun(t, s, st, sc, d, 110, 3)
	checkQSARows(t, s, ref, o, 110, 3, "check")

	// back to position 50 with other rows from there: the groups past it are computed again
	d2 := newQSAData(s, T, 2)
	for _, b := range [][2][]byte{{d.q, d2.q}, {d.iq, d2.iq}, {d.keys, d2.keys}, {d.values, d2.values}} {
		W := len(b[0]) / T
		copy(b[0][50*W:], b[1][50*W:])
	}
	copy(d.ikeys[50*s.IndexDim*2:], d2.ikeys[50*s.IndexDim*2:])
	ref = quantized(s, d, f, T)
	o = qsaRun(t, s, st, sc, d, 50, 30)
	checkQSARows(t, s, ref, o, 50, 30, "rewound")
	o = qsaRun(t, s, st, sc, d, 80, 1)
	checkQSARows(t, s, ref, o, 80, 1, "step after the rewind")
}

func TestQSADenseIsCausal(t *testing.T) {
	s := testQSA(2048)
	d := newQSAData(s, 300, 5)
	st := newQSAState(s, KVBF16)
	o := qsaRun(t, s, st, &qsaScratch{}, d, 0, 300)
	checkQSARows(t, s, d, o, 0, 300, "dense")
	if st.n != 300/4 {
		t.Fatalf("%d groups kept, want %d", st.n, 300/4)
	}
}

func TestSelectTop(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 9))
	for trial := range 200 {
		n := 1 + rng.IntN(300)
		k := 1 + rng.IntN(n)
		score := make([]float32, n)
		for i := range score {
			score[i] = float32(rng.IntN(7)) // many ties
		}
		idx := make([]int32, n)
		for i := range idx {
			idx[i] = int32(i)
		}
		got := slices.Clone(selectTop(idx, score, k))
		slices.Sort(got)
		want := make([]int32, n)
		for i := range want {
			want[i] = int32(i)
		}
		sort.SliceStable(want, func(a, b int) bool { return score[want[a]] > score[want[b]] })
		want = want[:k]
		slices.Sort(want)
		if !slices.Equal(got, want) {
			t.Fatalf("trial %d (n %d, k %d): %v, want %v", trial, n, k, got, want)
		}
	}
}

// BenchmarkQSA times a layer's qsa step at Qwen4-35B-A3B's shapes: a prompt chunk of 256 rows
// and a decode step, at the end of a context of 32768 (the groups' keys already kept).
func BenchmarkQSA(b *testing.B) {
	s := &QSA{Heads: 16, KVHeads: 2, HeadDim: 256, IndexHeads: 4, IndexDim: 128, Budget: 2048, Compress: 4,
		Rotary: 64, Theta: 1e7, Eps: 1e-6, Scale: 0.0625}
	for range s.IndexDim {
		s.QNorm, s.KNorm = append(s.QNorm, 1), append(s.KNorm, 1)
	}
	T := 32768
	if testing.Short() {
		T = 4096
	}
	if os.Getenv("QSA_BENCH_128K") != "" { // a context of 128K (2 GB of random rows)
		T = 131072
	}
	d := newQSAData(s, T, 1)
	for _, c := range []struct {
		name     string
		start, n int
	}{{fmt.Sprintf("chunk256@%d", T-256), T - 256, 256}, {fmt.Sprintf("step@%d", T-1), T - 1, 1}, {"chunk256@1792", 1792, 256}} {
		b.Run(c.name, func(b *testing.B) {
			st, sc := newQSAState(s, KVInt8), &qsaScratch{}
			for p := 0; p < c.start; p += 4096 { // the rows and groups before the call
				qsaRun(b, s, st, sc, d, p, min(4096, c.start-p))
			}
			b.ResetTimer()
			for range b.N {
				qsaRun(b, s, st, sc, d, c.start, c.n)
			}
		})
	}
}

// TestQSARowsExportImport: the host's rows go out as bf16 (ExportRows' layout) and come back
// into a model of another format, the groups from the first imported row forgotten.
func TestQSARowsExportImport(t *testing.T) {
	s := testQSA(16)
	mk := func(f KVFormat) *Model {
		m := &Model{decode: &version{m: &Version{Host: []HostStep{{Kind: "qsa", Layer: 3, QSA: s}}}}, KVFormat: f,
			logf: func(string, ...any) {}}
		return m
	}
	const T = 40
	d := newQSAData(s, T, 4)
	a := mk(KVBF16)
	st := a.qsaLayer(3, s)
	qsaRun(t, s, st, &qsaScratch{}, d, 0, T)
	rb := a.qsaRowBytes()
	if want := 2 * (2*s.KVHeads*s.HeadDim + s.IndexDim); rb != want {
		t.Fatalf("%d bytes a position, want %d", rb, want)
	}
	out := make([]byte, T*rb)
	a.qsaExport(out, rb, 0, 0, T)
	for _, f := range []KVFormat{KVBF16, KVInt8} {
		b := mk(f)
		b.qsaImport(out, rb, 0, 0, T)
		got := make([]byte, T*rb)
		b.qsaExport(got, rb, 0, 0, T)
		var worst float64
		for i := 0; i < T*rb/2; i++ {
			worst = math.Max(worst, math.Abs(float64(bf16At(got, i)-bf16At(out, i))))
		}
		if f == KVBF16 && worst != 0 || worst > 0.05 {
			t.Fatalf("%s: back off by %g", f, worst)
		}
	}
	st.n = 10
	a.qsaImport(out[20*rb:], rb, 0, 20, 5)
	if st.n != 5 {
		t.Fatalf("%d groups kept after rows from 20, want 5", st.n)
	}
}

// TestQSAOneRow checks a decode step's dense row (runOne on bf16 stores, run on the others)
// against the reference: after a prompt's chunk, and after going back with other rows from a
// position.
func TestQSAOneRow(t *testing.T) {
	for _, f := range []KVFormat{KVBF16, KVInt8} {
		s := testQSA(2048) // dense throughout
		if err := s.check(); err != nil {
			t.Fatal(err)
		}
		const T = 90
		d := newQSAData(s, T, 3)
		ref := quantized(s, d, f, T)
		st, sc := newQSAState(s, f), &qsaScratch{}
		o := qsaRun(t, s, st, sc, d, 0, 40)
		checkQSARows(t, s, ref, o, 0, 40, "chunk")
		for p := 40; p < 70; p++ {
			o = qsaRun(t, s, st, sc, d, p, 1)
			checkQSARows(t, s, ref, o, p, 1, "step")
		}
		d2 := newQSAData(s, T, 4)
		for _, b := range [][2][]byte{{d.q, d2.q}, {d.iq, d2.iq}, {d.keys, d2.keys}, {d.values, d2.values}} {
			W := len(b[0]) / T
			copy(b[0][50*W:], b[1][50*W:])
		}
		copy(d.ikeys[50*s.IndexDim*2:], d2.ikeys[50*s.IndexDim*2:])
		ref = quantized(s, d, f, T)
		for p := 50; p < 60; p++ {
			o = qsaRun(t, s, st, sc, d, p, 1)
			checkQSARows(t, s, ref, o, p, 1, "step after going back")
		}
		o = qsaRun(t, s, st, sc, d, 60, 20)
		checkQSARows(t, s, ref, o, 60, 20, "chunk after the steps")
		o = qsaRun(t, s, st, sc, d, 80, 1)
		checkQSARows(t, s, ref, o, 80, 1, "step after the chunk")
	}
}
