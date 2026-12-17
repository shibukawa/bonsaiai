package iron

import (
	"math"
	"math/rand/v2"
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

// The int8 kernels are their Go forms; attendI8 is attendStore over int8 copies (the same
// quantization: a scale a position and a group).
func TestGptOssI8(t *testing.T) {
	r := rand.New(rand.NewPCG(7, 8))
	q := make([]float32, 8*64)
	for i := range q {
		q[i] = float32(r.NormFloat64())
	}
	k := make([]int8, 64*16)
	for i := range k {
		k[i] = int8(r.IntN(255) - 127)
	}
	a, b := make([]float32, 8*16), make([]float32, 8*16)
	scoresI8(q, k, a)
	scoresI8Go(q, k, b)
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
			t.Errorf("n %d: attendI8 %.4f (relative) off attendStore's int8", N, worst)
		}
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
