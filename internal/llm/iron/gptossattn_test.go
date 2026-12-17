package iron

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"time"
)

func bf16Bits(f float32) uint16 {
	b := math.Float32bits(f)
	return uint16((b + 0x7fff + (b>>16)&1) >> 16) // round to nearest even
}

func bf16Val(u uint16) float64 { return float64(math.Float32frombits(uint32(u) << 16)) }

// gptOssShape is gpt-oss-20b's attention: 64 heads over 8 groups of 64.
func gptOssShape(r *rand.Rand) *GptOssAttn {
	a := &GptOssAttn{Heads: 64, Groups: 8, Dim: 64, Row: 2 * 8 * 64, Hidden: 3072, Sinks: make([]float32, 64)}
	for i := range a.Sinks {
		a.Sinks[i] = float32(r.NormFloat64())
	}
	return a
}

func randRows(r *rand.Rand, n int, scale float64) []uint16 {
	u := make([]uint16, n)
	for i := range u {
		u[i] = bf16Bits(float32(r.NormFloat64() * scale))
	}
	return u
}

// attend matches the attention in float64 (q scaled and rounded to bf16 as the device does; the
// sink in the softmax's maximum and sum), the output in ya's layout with zeros after each group.
func TestGptOssAttend(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	a := gptOssShape(r)
	H, G, D, R := a.Heads, a.Groups, a.Dim, a.Row
	HG := H / G
	for _, n := range []int{1, 7, 1500, 2600} {
		q := randRows(r, H*D, 3)
		kv := randRows(r, n*R, 1)
		s := &gptossAttnScratch{}
		s.attend(a, q, kv, n)
		var worst float64
		for hd := range H {
			g := hd / HG
			qs := make([]float64, D)
			for d := range D {
				qs[d] = bf16Val(bf16Bits(float32(bf16Val(q[hd*D+d]) * 0.125)))
			}
			sc := make([]float64, n)
			mx := float64(a.Sinks[hd])
			for p := range n {
				for d := range D {
					sc[p] += qs[d] * bf16Val(kv[p*R+g*D+d])
				}
				mx = math.Max(mx, sc[p])
			}
			sum := math.Exp(float64(a.Sinks[hd]) - mx)
			for p := range sc {
				sc[p] = math.Exp(sc[p] - mx)
				sum += sc[p]
			}
			for d := range D {
				var o float64
				for p := range n {
					o += sc[p] * bf16Val(kv[p*R+G*D+g*D+d])
				}
				o /= sum
				got := bf16Val(s.out[g*2*HG*D+(hd%HG)*D+d])
				worst = math.Max(worst, math.Abs(got-o))
			}
		}
		for g := range G {
			for i := HG * D; i < 2*HG*D; i++ {
				if s.out[g*2*HG*D+i] != 0 {
					t.Fatalf("n %d: group %d's unused half not zero", n, g)
				}
			}
		}
		if worst > 0.02 {
			t.Errorf("n %d: an output %.4f off", n, worst)
		}
	}
}

// BenchmarkGptOssAttend32K is a full layer's decode attention at 32768 positions, by phase.
func BenchmarkGptOssAttend32K(b *testing.B) {
	r := rand.New(rand.NewPCG(3, 4))
	a := gptOssShape(r)
	n := 32768
	q := randRows(r, a.Heads*a.Dim, 3)
	kv := randRows(r, n*a.Row, 1)
	s := &gptossAttnScratch{}
	s.attend(a, q, kv, n)
	s.prof = [3]time.Duration{}
	b.ResetTimer()
	for b.Loop() {
		s.attend(a, q, kv, n)
	}
	per := func(i int) float64 { return float64(s.prof[i].Microseconds()) / 1000 / float64(b.N) }
	b.ReportMetric(per(0), "scores-ms")
	b.ReportMetric(per(1), "softmax-ms")
	b.ReportMetric(per(2), "values-ms")
}

// attendStore over bf16 copies is attend's attention; int8's and int4's distance on random rows
// (no structure: a stress case, not a model's) is logged, their effect on a model measured by its
// logits against a float32 reference (tools/ref).
func TestGptOssAttendStore(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	a := gptOssShape(r)
	H, D, R, n := a.Heads, a.Dim, a.Row, 2600
	q := randRows(r, H*D, 3)
	kv := randRows(r, n*R, 1)
	ref := &gptossAttnScratch{}
	ref.attend(a, q, kv, n)
	for _, c := range []struct {
		f   KVFormat
		tol float64
	}{{KVBF16, 0.002}, {KVInt8, -1}, {KVInt4, -1}} {
		s := &gptossAttnScratch{synced: map[int]int{}}
		st := s.store(1, c.f, a)
		tmp := make([]float32, a.Groups*D)
		for p := range n {
			row := u16bytes(kv[p*R : p*R+R])
			st[0].put(p, row[:2*a.Groups*D], tmp)
			st[1].put(p, row[2*a.Groups*D:], tmp)
		}
		s.attendStore(a, q, st, n)
		var worst float64
		for i := range ref.out {
			worst = math.Max(worst, math.Abs(bf16Val(ref.out[i])-bf16Val(s.out[i])))
		}
		if c.tol >= 0 && worst > c.tol {
			t.Errorf("%v: an output %.4f off attend's", c.f, worst)
		}
		t.Logf("%v: at most %.4f off attend's", c.f, worst)
	}
}

// The kernels are their Go forms; attendI8 is attendStore over bf16 keys and int8 values (the
// same quantization: a scale a position and a group).
func TestGptOssI8(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 8))
	q := make([]uint16, 8*64)
	for i := range q {
		q[i] = bf16Bits32(float32(r.NormFloat64()))
	}
	k := make([]uint16, 64*16)
	for i := range k {
		k[i] = bf16Bits32(float32(r.NormFloat64() * 4))
	}
	a, b := make([]float32, 8*16), make([]float32, 8*16)
	scoresBF16(q, k, a, 16)
	scoresBF16Go(q, k, b, 16)
	for i := range a {
		if math.Abs(float64(a[i]-b[i])) > 1e-3*math.Max(1, math.Abs(float64(b[i]))) {
			t.Fatalf("scores %d: %g, Go %g", i, a[i], b[i])
		}
	}
	n := 37
	v := make([]int8, n*64)
	for i := range v {
		v[i] = int8(r.IntN(255) - 127)
	}
	w := make([]float32, 4*n)
	for i := range w {
		w[i] = float32(r.Float64())
	}
	x, y := make([]float32, 4*64), make([]float32, 4*64)
	for i := range x {
		x[i] = float32(i)
		y[i] = float32(i)
	}
	valuesI8(x, w, v, n, n)
	valuesI8Go(y, w, v, n, n)
	for i := range x {
		if math.Abs(float64(x[i]-y[i])) > 1e-3*math.Max(1, math.Abs(float64(y[i]))) {
			t.Fatalf("values %d: %g, Go %g", i, x[i], y[i])
		}
	}

	ga := gptOssShape(r)
	H, D, R := ga.Heads, ga.Dim, ga.Row
	for _, N := range []int{5, 1500, 2600} {
		qv := randRows(r, H*D, 3)
		kv := randRows(r, N*R, 1)
		s1 := &gptossAttnScratch{synced: map[int]int{}}
		st := s1.store(1, KVInt8, ga)
		st[0] = newQSAStore(KVBF16, ga.Groups*D, D) // the keys stay bf16 in gptossStore
		tmp := make([]float32, ga.Groups*D)
		s2 := &gptossAttnScratch{}
		st8 := newGptossStore(ga.Groups, D)
		t8 := make([]float32, D)
		for p := range N {
			row := kv[p*R : p*R+R]
			st[0].put(p, u16bytes(row[:ga.Groups*D]), tmp)
			st[1].put(p, u16bytes(row[ga.Groups*D:]), tmp)
			st8.put(p, row[:ga.Groups*D], row[ga.Groups*D:], t8)
		}
		s1.attendStore(ga, qv, st, N)
		s2.attendI8(ga, qv, st8, N)
		// attendStore rounds the dequantized values to bf16 (and its levels to even), attendI8
		// keeps them in f32: an int8 level or so apart, which few positions show the most
		var worst float64
		for i := range s1.out {
			ref := bf16Val(s1.out[i])
			worst = math.Max(worst, math.Abs(ref-bf16Val(s2.out[i]))/math.Max(1, math.Abs(ref)))
		}
		if worst > 0.02 {
			t.Errorf("n %d: attendI8 %.4f (relative) off attendStore's", N, worst)
		}
	}
}

// rowMax, rowShift and rowSumScale are their Go forms.
func TestGptOssRowKernels(t *testing.T) {
	r := rand.New(rand.NewPCG(11, 12))
	for _, n := range []int{16, 48, 1024} {
		w, vs := make([]float32, n), make([]float32, n)
		for i := range w {
			w[i], vs[i] = float32(r.NormFloat64()*30), float32(r.Float64())
		}
		w[r.IntN(n)] = 1e4
		if m, g := rowMax(w), rowMaxGo(w); m != g || m != 1e4 {
			t.Fatalf("n %d: rowMax %g, Go %g", n, m, g)
		}
		a, b := slices.Clone(w), slices.Clone(w)
		rowShift(a, 7)
		rowShiftGo(b, 7)
		if !slices.Equal(a, b) {
			t.Fatalf("n %d: rowShift differs", n)
		}
		sa, sb := rowSumScale(a, vs), rowSumScaleGo(b, vs)
		if math.Abs(float64(sa-sb)) > 1e-4*math.Abs(float64(sb)) || !slices.Equal(a, b) {
			t.Fatalf("n %d: rowSumScale %g, Go %g", n, sa, sb)
		}
	}
}

// A store's rows read back (as ExportRows does) and put into another (ImportRows) are the same
// rows: the keys as they were, the values requantized to the same levels.
func TestGptOssStoreRows(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	G, D, n := 8, 64, 1100
	a, b := newGptossStore(G, D), newGptossStore(G, D)
	tmp := make([]float32, D)
	kv := randRows(r, n*2*G*D, 2)
	for p := range n {
		a.put(p, kv[p*2*G*D:p*2*G*D+G*D], kv[p*2*G*D+G*D:(p+1)*2*G*D], tmp)
	}
	k1, v1 := make([]uint16, G*D), make([]uint16, G*D)
	k2, v2 := make([]uint16, G*D), make([]uint16, G*D)
	for p := range n {
		a.get(p, k1, v1)
		if !slices.Equal(k1, kv[p*2*G*D:p*2*G*D+G*D]) {
			t.Fatalf("position %d: keys changed", p)
		}
		b.put(p, k1, v1, tmp)
		b.get(p, k2, v2)
		if !slices.Equal(k1, k2) || !slices.Equal(v1, v2) {
			t.Fatalf("position %d: rows differ after a round trip", p)
		}
	}
}

// attendChunk's rows are attendI8's for each query over the keys up to its own (chunks across
// pages, a last block short of gptossChunkQueries).
func TestGptOssAttendChunk(t *testing.T) {
	r := rand.New(rand.NewPCG(9, 10))
	a := gptOssShape(r)
	H, G, D, R := a.Heads, a.Groups, a.Dim, a.Row
	for _, c := range []struct{ start, rows int }{{0, 45}, {1000, 70}, {2030, 33}} {
		n := c.start + c.rows
		kv := randRows(r, n*R, 1)
		st := newGptossStore(G, D)
		tmp := make([]float32, D)
		for p := range n {
			st.put(p, kv[p*R:p*R+G*D], kv[p*R+G*D:p*R+R], tmp)
		}
		qv := randRows(r, c.rows*H*D, 3)
		out := make([]uint16, c.rows*H*D)
		attendChunk(a, qv, st, c.start, c.rows, out)
		s := &gptossAttnScratch{}
		var worst float64
		for i := range c.rows {
			s.attendI8(a, qv[i*H*D:(i+1)*H*D], st, c.start+i+1)
			for g := range G {
				HG := H / G
				for x := range HG * D {
					ref := bf16Val(s.out[g*2*HG*D+x])
					got := bf16Val(out[(i*H+g*HG)*D+x])
					worst = math.Max(worst, math.Abs(ref-got)/math.Max(1, math.Abs(ref)))
				}
			}
		}
		if worst > 0.01 {
			t.Errorf("start %d rows %d: attendChunk %.4f (relative) off attendI8", c.start, c.rows, worst)
		}
	}
}

// BenchmarkGptOssAttendChunk is a full layer's prompt attention of a 256-row chunk from 32000.
func BenchmarkGptOssAttendChunk(b *testing.B) {
	r := rand.New(rand.NewPCG(3, 4))
	a := gptOssShape(r)
	start, rows, D, R := 32000, 256, a.Dim, a.Row
	n := start + rows
	kv := randRows(r, n*R, 1)
	st := newGptossStore(a.Groups, D)
	tmp := make([]float32, D)
	for p := range n {
		st.put(p, kv[p*R:p*R+a.Groups*D], kv[p*R+a.Groups*D:p*R+R], tmp)
	}
	q := randRows(r, rows*a.Heads*D, 3)
	out := make([]uint16, rows*a.Heads*D)
	for b.Loop() {
		attendChunk(a, q, st, start, rows, out)
	}
}

// BenchmarkGptOssAttendI8 is a full layer's decode attention at 32768 positions over int8 copies.
func BenchmarkGptOssAttendI8(b *testing.B) {
	r := rand.New(rand.NewPCG(3, 4))
	a := gptOssShape(r)
	n, D, R := 32768, a.Dim, a.Row
	q := randRows(r, a.Heads*D, 3)
	kv := randRows(r, n*R, 1)
	st := newGptossStore(a.Groups, D)
	tmp := make([]float32, D)
	for p := range n {
		row := kv[p*R : p*R+R]
		st.put(p, row[:a.Groups*D], row[a.Groups*D:], tmp)
	}
	s := &gptossAttnScratch{}
	s.attendI8(a, q, st, n)
	s.prof = [3]time.Duration{}
	b.ResetTimer()
	for b.Loop() {
		s.attendI8(a, q, st, n)
	}
	per := func(i int) float64 { return float64(s.prof[i].Microseconds()) / 1000 / float64(b.N) }
	b.ReportMetric(per(0), "scores-ms")
	b.ReportMetric(per(1), "softmax-ms")
	b.ReportMetric(per(2), "values-ms")
}
