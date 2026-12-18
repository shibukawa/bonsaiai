package decode

import (
	"bytes"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// The kernels decode as the Go code does, bit for bit, and a row comes back within half a step
// of its group's scale.
func TestKVRowFormats(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	const d = 256
	v := make([]float32, d)
	for i := range v {
		v[i] = float32(r.NormFloat64()) * float32(math.Pow(10, float64(r.IntN(5)-3)))
	}
	v[3], v[40] = 0, 300 // a zero and an outlier
	for i := 64; i < 96; i++ {
		v[i] = 0 // a group of zeros: scale 0
	}
	src := make([]byte, 2*d)
	vecops.F32ToF16(src, v)
	vecops.F16ToF32(v, src)
	for _, f := range []KVFormat{KVF16, KVInt8, KVInt4} {
		s, err := newRowStore(f, 2, d)
		if err != nil {
			t.Fatal(err)
		}
		s.put(5000, 1, src)
		got := make([]byte, 2*d)
		s.get(got, 5000, 1)
		if f == KVF16 {
			if !bytes.Equal(got, src) {
				t.Error("f16 changed the row")
			}
			continue
		}
		want := make([]byte, 2*d)
		row := s.at(5000, 1, false)
		if f == KVInt8 {
			decodeI8Go(want, row, d/kvGroup)
		} else {
			decodeI4Go(want, row, d/kvGroup)
		}
		if !bytes.Equal(got, want) {
			t.Errorf("%s: the kernel's row is not the Go code's", f)
		}
		back := make([]float32, d)
		vecops.F16ToF32(back, got)
		top := float64(127)
		if f == KVInt4 {
			top = 7
		}
		for g := 0; g < d/kvGroup; g++ {
			var a float64
			for _, x := range v[g*kvGroup : (g+1)*kvGroup] {
				a = max(a, math.Abs(float64(x)))
			}
			step := a / top
			for i := g * kvGroup; i < (g+1)*kvGroup; i++ {
				if e := math.Abs(float64(back[i] - v[i])); e > step*0.5+a*2e-3+1e-7 {
					t.Fatalf("%s: value %d %g came back %g (step %g)", f, i, v[i], back[i], step)
				}
			}
		}
		if s.at(0, 0, false) != nil || s.at(6000, 0, false) != nil {
			t.Errorf("%s: slabs not written are there", f)
		}
		clear(got)
		s.get(got, 6000, 0)
		if !bytes.Equal(got, make([]byte, 2*d)) {
			t.Errorf("%s: a row never written is not zeros", f)
		}
	}
	if KVInt8.RowBytes(256) != 272 || KVInt4.RowBytes(256) != 144 || KVF16.RowBytes(256) != 512 {
		t.Error("row bytes")
	}
}

func BenchmarkDecodeKVRow(b *testing.B) {
	const d = 256
	v := make([]float32, d)
	for i := range v {
		v[i] = float32(i%17) - 8
	}
	for _, f := range []KVFormat{KVInt8, KVInt4} {
		row := make([]byte, f.RowBytes(d))
		encodeKVRow(row, v, f)
		dst := make([]byte, 2*d)
		b.Run(f.String(), func(b *testing.B) {
			b.SetBytes(2 * d)
			for b.Loop() {
				decodeKVRow(dst, row, f, d)
			}
		})
	}
}

// fakeIndexer keeps, past 40 positions, those not 1 mod 3 and the last 3; it checks that the raw
// keys it is given are the positions' (the fake program writes position/64 in each).
type fakeIndexer struct {
	t   *testing.T
	bad bool
}

func (x *fakeIndexer) Update(key func(pos int) []byte, from, to int) {
	for p := from; p < to; p++ {
		v := make([]float32, fD)
		vecops.F16ToF32(v, key(p))
		if math.Abs(float64(v[0])-float64(p)/64) > float64(p)/64/100+1e-3 {
			x.bad = true
		}
	}
}

func (x *fakeIndexer) Choose(q []byte, count int, keep []bool) bool {
	if count <= 40 {
		return false
	}
	for k := range count {
		keep[k] = k%3 != 1 || k >= count-3
	}
	return true
}

func fakeKeep(pos int) []bool {
	keep := make([]bool, pos+1)
	if !(&fakeIndexer{}).Choose(nil, pos+1, keep) {
		return nil
	}
	return keep
}

// idxProgram is fakeProgram with the indexer's outputs (kv_idx_1_new, idx_q_1), attention
// programs over chunks of fChunk and the shorter ones, and, with lastRow, the layer's query of
// the token its input last picks alone (llm.Options.LastRow).
func idxProgram(q, n int, lastRow bool, tab **tables, out *[]float32, smaller ...int) Program {
	qa := q
	if lastRow {
		qa = 1
	}
	p := Program{
		In:      map[string][]byte{"x": make([]byte, 2*q), "attn_o_1": make([]byte, 2*fH*qa*fD)},
		InShape: map[string][]int{"x": {1, q, 1}, "attn_o_1": {1, fH, qa, fD}},
		Out: map[string][]byte{"y": make([]byte, 2*qa), "attn_q_1": make([]byte, 2*fH*qa*fD),
			"kv_k_1_new": make([]byte, 2*fG*q*fD), "kv_v_1_new": make([]byte, 2*fG*q*fD),
			"kv_idx_1_new": make([]byte, 2*q*fD), "idx_q_1": make([]byte, 2*q*fD)},
		OutShape: map[string][]int{"y": {1, qa, 1}, "attn_q_1": {1, fH, qa, fD},
			"kv_k_1_new": {1, fG, q, fD}, "kv_v_1_new": {1, fG, q, fD},
			"kv_idx_1_new": {1, 1, q, fD}, "idx_q_1": {1, q, 1, fD}},
		Attend: []int{1}, Context: n,
	}
	if lastRow {
		p.In["last"], p.InShape["last"] = make([]byte, 2*q), []int{1, 1, q}
	}
	x := make([]float32, q)
	p.RunPart = func(i int) error {
		if i == 1 {
			*out = dec(p.In["attn_o_1"])
			return nil
		}
		bonsaiai.DecodeF16(x, p.In["x"])
		put := func(name string, heads int, rows [][]float32, which []int) {
			r := len(which)
			vals := make([]float32, heads*r*fD)
			for t, at := range which {
				row := rows[int(x[at])]
				for h := range heads {
					copy(vals[(h*r+t)*fD:(h*r+t+1)*fD], row[h*fD:(h+1)*fD])
				}
			}
			bonsaiai.EncodeF16(p.Out[name], vals)
		}
		every := make([]int, q)
		for t := range q {
			every[t] = t
		}
		qrows := every
		if lastRow {
			l := dec(p.In["last"])
			qrows = []int{slices.Index(l, slices.Max(l))}
		}
		put("attn_q_1", fH, (*tab).q, qrows)
		put("kv_k_1_new", fG, (*tab).k, every)
		put("kv_v_1_new", fG, (*tab).v, every)
		ik := make([]float32, q*fD)
		for t := range q {
			ik[t*fD] = x[t] / 64
		}
		bonsaiai.EncodeF16(p.Out["kv_idx_1_new"], ik)
		return nil
	}
	p.Attn = fakeAttentionOf(q, fChunk, false)
	for _, c := range smaller {
		p.Smaller = append(p.Smaller, fakeAttentionOf(q, c, false))
	}
	return p
}

// refAttention is the attention of position pos's query over the positions up to it (those keep
// holds when it is not nil), the keys and values through fp16 and the format f, a head's row at a
// time: heads × fD.
func refAttention(tab *tables, pos int, keep []bool, f KVFormat) []float32 {
	return refAttentionSinks(tab, pos, keep, f, nil)
}

// refAttentionSinks is refAttention with each head's sink (gpt-oss) in the softmax, nil for none.
func refAttentionSinks(tab *tables, pos int, keep []bool, f KVFormat, sinks []float32) []float32 {
	r16 := func(x []float32) []float32 {
		b := make([]byte, 2*len(x))
		bonsaiai.EncodeF16(b, x)
		return dec(b)
	}
	rf := func(x []float32) []float32 {
		x = r16(x)
		if f == KVChunks || f == KVF16 {
			return x
		}
		out := make([]float32, len(x))
		for h := 0; h < len(x)/fD; h++ {
			row, back := make([]byte, f.RowBytes(fD)), make([]byte, 2*fD)
			encodeKVRow(row, x[h*fD:(h+1)*fD], f)
			decodeKVRow(back, row, f, fD)
			copy(out[h*fD:], dec(back))
		}
		return out
	}
	o := make([]float32, fH*fD)
	qs := r16(tab.q[pos])
	for h := range fH {
		g := h / (fH / fG)
		var sc []float64
		var js []int
		for j := 0; j <= pos; j++ {
			if keep != nil && !keep[j] {
				continue
			}
			k := rf(tab.k[j])
			var dot float64
			for i := range fD {
				dot += float64(qs[h*fD+i]) * float64(k[g*fD+i])
			}
			sc, js = append(sc, dot/math.Sqrt(fD)), append(js, j)
		}
		top := slices.Max(sc)
		var sum float64
		acc := make([]float64, fD)
		for c, s := range sc {
			e := math.Exp(s - top)
			sum += e
			v := rf(tab.v[js[c]])
			for i := range fD {
				acc[i] += e * float64(v[g*fD+i])
			}
		}
		if sinks != nil {
			sum += math.Exp(float64(sinks[h]) - top)
		}
		for i := range fD {
			o[h*fD+i] = float32(acc[i] / sum)
		}
	}
	return o
}

// A session that holds its rows on the host attends as the reference, and as the one that
// holds them in the programs' chunks: a prompt of 4 tokens a call past several chunks (the
// gathered positions in several calls, merged) with the indexer narrowing past 40, a layer of the
// last row alone, then tokens one at a time; the prompt store's rows come back the same.
func TestKVFormatSessions(t *testing.T) {
	defer func(m int) { gatherMin = m }(gatherMin)
	gatherMin = 8 // the rows read by several goroutines
	const n, prompt, gen = 200, 150, 20
	tab := newTables(n, 7)
	for _, lastRow := range []bool{false, true} {
		for _, f := range []KVFormat{KVChunks, KVF16, KVInt8, KVInt4} {
			if lastRow && f == KVChunks {
				continue // a layer of the last row alone with its indexer narrowing: the host's rows only (Qwen4's layers attend for every row)
			}
			var out []float32
			p1 := idxProgram(1, n, false, &tab, &out, 16, 32)
			p4 := idxProgram(4, n, lastRow, &tab, &out, 16, 32)
			s, err := New(p1, fakeModel{})
			if err != nil {
				t.Fatal(err)
			}
			if err := s.Add(p4); err != nil {
				t.Fatal(err)
			}
			ix := &fakeIndexer{t: t}
			s.SetIndexers(map[int]llm.Indexer{1: ix})
			if err := s.SetKVFormat(f); err != nil {
				t.Fatal(err)
			}
			const tol = 4e-3 // the attention's output in fp16
			var worst float64
			check := func(pos, row, rows int) {
				want := refAttention(tab, pos, fakeKeep(pos), f)
				for h := range fH {
					for i := range fD {
						e := math.Abs(float64(out[(h*rows+row)*fD+i] - want[h*fD+i]))
						worst = max(worst, e)
					}
				}
			}
			for pos := 0; pos < prompt+gen; {
				k := 1
				if pos < prompt {
					k = min(4, prompt-pos)
				}
				emb := make([][]float32, k)
				for i := range emb {
					emb[i] = []float32{float32(pos + i)}
				}
				if _, err := s.Step(emb); err != nil {
					t.Fatalf("%s at %d: %v", f, pos, err)
				}
				switch {
				case k == 1 && pos >= prompt:
					check(pos, 0, 1)
				case lastRow && k == 4:
					check(pos+3, 0, 1)
				case k == 4:
					for r := range 4 {
						check(pos+r, r, 4)
					}
				}
				pos += k
			}
			if worst > tol {
				t.Errorf("last row %v, %s: off the reference by %g (tolerance %g)", lastRow, f, worst, tol)
			}
			if ix.bad {
				t.Errorf("last row %v, %s: the indexer was given wrong raw keys", lastRow, f)
			}
			rows, err := s.ExportRows(0, s.Pos())
			if err != nil {
				t.Fatal(err)
			}
			s2, _ := New(idxProgram(1, n, false, &tab, &out), fakeModel{})
			s2.SetIndexers(map[int]llm.Indexer{1: &fakeIndexer{t: t}})
			if err := s2.SetKVFormat(f); err != nil {
				t.Fatal(err)
			}
			if err := s2.ImportRows(0, rows); err != nil {
				t.Fatal(err)
			}
			again, _ := s2.ExportRows(0, s.Pos())
			if !bytes.Equal(rows, again) {
				t.Errorf("%s: the rows imported do not export the same", f)
			}
			// a Save comes back after another sequence wrote over the rows
			saved := s.Save()
			s.Reset()
			for pos := 0; pos < 60; pos += 4 {
				emb := make([][]float32, 4)
				for i := range emb {
					emb[i] = []float32{float32(n - 1 - pos - i)}
				}
				if _, err := s.Step(emb); err != nil {
					t.Fatal(err)
				}
			}
			s.Rewind(saved)
			if back, _ := s.ExportRows(0, s.Pos()); !bytes.Equal(back, rows) {
				t.Errorf("%s: a saved sequence does not come back", f)
			}
			if f != KVChunks && saved.Bytes() >= int64(len(rows)) && f != KVF16 {
				t.Errorf("%s: the saved rows take %d bytes, fp16's %d", f, saved.Bytes(), len(rows))
			}
			held := s.HeldBytes()
			t.Logf("last row %v, %s: off by %.3g, %d bytes held", lastRow, f, worst, held)
		}
	}
}

// A layer with sinks (gpt-oss: attn_sink_N) attends over the host's rows as the reference with the
// sinks, and as over the programs' chunks: a prompt of 4 tokens a call past several chunks (the
// gathered positions in several calls) and one call of a shorter program, then tokens one at a
// time.
func TestKVFormatSinks(t *testing.T) {
	defer func(m int) { gatherMin = m }(gatherMin)
	gatherMin = 8
	const n, prompt, gen = 200, 150, 20
	tab := newTables(n, 11)
	sinks := []float32{0.5, -1, 2, 0} // a head's: 2 weighs as much as a few keys
	for _, f := range []KVFormat{KVChunks, KVF16, KVInt8, KVInt4} {
		var out []float32
		withSinks := func(p Program) Program {
			p.Out["attn_sink_1"], p.OutShape["attn_sink_1"] = make([]byte, 2*fH), []int{1, fH}
			bonsaiai.EncodeF16(p.Out["attn_sink_1"], sinks)
			return p
		}
		s, err := New(withSinks(idxProgram(1, n, false, &tab, &out, 16, 32)), fakeModel{})
		if err != nil {
			t.Fatal(err)
		}
		if err := s.Add(withSinks(idxProgram(4, n, false, &tab, &out, 16, 32))); err != nil {
			t.Fatal(err)
		}
		if err := s.SetKVFormat(f); err != nil {
			t.Fatal(err)
		}
		var worst float64
		check := func(pos, row, rows int) {
			want := refAttentionSinks(tab, pos, nil, f, sinks)
			for h := range fH {
				for i := range fD {
					worst = max(worst, math.Abs(float64(out[(h*rows+row)*fD+i]-want[h*fD+i])))
				}
			}
		}
		for pos := 0; pos < prompt+gen; {
			k := 1
			if pos < prompt {
				k = min(4, prompt-pos)
			}
			emb := make([][]float32, k)
			for i := range emb {
				emb[i] = []float32{float32(pos + i)}
			}
			if _, err := s.Step(emb); err != nil {
				t.Fatalf("%s at %d: %v", f, pos, err)
			}
			if k == 1 {
				check(pos, 0, 1)
			} else if k == 4 {
				for r := range 4 {
					check(pos+r, r, 4)
				}
			}
			pos += k
		}
		if worst > 4e-3 {
			t.Errorf("%s: off the reference by %g", f, worst)
		}
		t.Logf("%s: off by %.3g", f, worst)
	}
}

// A centred store gives the first centreRows positions back as written and the rows after them,
// whose channels carry offsets far larger than their spread (as gpt-oss's keys), closer than a
// store that is not centred; rows before centreRows written again (a sequence from the start)
// have the means taken again from them.
func TestCentredRows(t *testing.T) {
	const d, heads, n = 64, 2, 400
	rows := func(seed int64, off float32) [][]byte {
		rng := rand.New(rand.NewPCG(uint64(seed), 7))
		out := make([][]byte, n*heads)
		for i := range out {
			v := make([]float32, d)
			for c := range v {
				v[c] = float32(rng.NormFloat64())
			}
			v[3] += off // the offsets
			v[40] -= off * 0.7
			out[i] = make([]byte, 2*d)
			bonsaiai.EncodeF16(out[i], v)
		}
		return out
	}
	errOf := func(r *rowStore, want [][]byte, from int) float64 {
		var e float64
		got := make([]byte, 2*d)
		for pos := from; pos < n; pos++ {
			for h := range heads {
				r.get(got, pos, h)
				w, g := dec(want[pos*heads+h]), dec(got)
				for c := range w {
					e += math.Abs(float64(g[c] - w[c]))
				}
			}
		}
		return e / float64((n-from)*heads*d)
	}
	write := func(r *rowStore, rs [][]byte) {
		for pos := range n {
			for h := range heads {
				r.put(pos, h, rs[pos*heads+h])
			}
		}
	}
	a := rows(1, 40)
	plain, _ := newRowStore(KVInt4, heads, d)
	write(plain, a)
	centred, _ := newRowStore(KVInt4, heads, d)
	centred.centred = true
	write(centred, a)
	if e := errOf(centred, a, 0); e >= errOf(plain, a, 0)/2 {
		t.Errorf("centred rows off by %g, plain ones by %g", e, errOf(plain, a, 0))
	}
	got := make([]byte, 2*d)
	for pos := range centreRows {
		centred.get(got, pos, 1)
		if !bytes.Equal(got, a[pos*heads+1]) {
			t.Fatalf("position %d not as written", pos)
		}
	}
	t.Logf("int4, mean error: plain %.4f, centred %.4f", errOf(plain, a, 0), errOf(centred, a, 0))
	// another sequence over it, of other offsets: the means its own
	b := rows(2, -25)
	write(centred, b)
	if e := errOf(centred, b, 0); e >= errOf(plain, a, 0)/2 {
		t.Errorf("the second sequence off by %g", e)
	}
}
