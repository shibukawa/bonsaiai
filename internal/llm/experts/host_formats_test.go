package experts

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/mxfp4"
	"github.com/shibukawa/bonsaiai/internal/safetensors"
)

// writeFormats writes a checkpoint of two layers of experts as Inkling 2's are held: layer 0 in
// NVFP4 (random values, FP8 scales around 2^-6 and a factor an expert), layer 1 in Q8 (random
// rows made Q8), and returns its record.
func writeFormats(t testing.TB, sh Shape) *HostRecord {
	t.Helper()
	r := rand.New(rand.NewPCG(9, 10))
	E, H, I := sh.Experts, sh.Hidden, sh.Inter
	path := filepath.Join(t.TempDir(), "model.safetensors")
	rec := &HostRecord{Checkpoint: path, Act: Act{Kind: ActSoftcap, GateCap: 4, UpCap: 25}, Layers: map[int]MXFP4{}}
	var outs []safetensors.Out
	add := func(name, dtype string, shape []int, b []byte) {
		outs = append(outs, safetensors.Out{Name: name, DType: dtype, Shape: shape, Size: int64(len(b)), Data: bytes.NewReader(b)})
	}
	random := func(n int, lo, span int) []byte {
		b := make([]byte, n)
		for i := range b {
			b[i] = byte(lo + r.IntN(span))
		}
		return b
	}
	factors := func() []byte {
		b := make([]byte, 4*E)
		for e := range E {
			binary.LittleEndian.PutUint32(b[4*e:], math.Float32bits(float32(0.5+r.Float64())))
		}
		return b
	}
	nv := MXFP4{Format: FormatNVFP4, GateUpBlocks: "layers.0.gu", GateUpScales: "layers.0.gu_scales", DownBlocks: "layers.0.dn", DownScales: "layers.0.dn_scales",
		GateUpFactor: "layers.0.gu_factor", DownFactor: "layers.0.dn_factor"}
	add(nv.GateUpBlocks, "U8", []int{E, 2 * I, H / 2}, random(E*2*I*H/2, 0, 256))
	add(nv.GateUpScales, "U8", []int{E, 2 * I, H / 16}, random(E*2*I*H/16, 0x18, 8)) // 2^-4 .. 2^-3
	add(nv.DownBlocks, "U8", []int{E, H, I / 2}, random(E*H*I/2, 0, 256))
	add(nv.DownScales, "U8", []int{E, H, I / 16}, random(E*H*I/16, 0x18, 8))
	add(nv.GateUpFactor, "F32", []int{E}, factors())
	add(nv.DownFactor, "F32", []int{E}, factors())
	rec.Layers[0] = nv
	q8 := func(rows, cols int) ([]byte, []byte) {
		w, s := make([]byte, rows*cols), make([]byte, rows*cols/16)
		x := make([]float32, cols)
		for i := range rows {
			for j := range x {
				x[j] = float32(r.NormFloat64() * 0.05)
			}
			mxfp4.QuantizeQ8(w[i*cols:(i+1)*cols], s[i*cols/16:(i+1)*cols/16], x)
		}
		return w, s
	}
	q := MXFP4{Format: FormatQ8, GateUpBlocks: "layers.1.gu", GateUpScales: "layers.1.gu_scales", DownBlocks: "layers.1.dn", DownScales: "layers.1.dn_scales"}
	gw, gs := q8(E*2*I, H)
	dw, ds := q8(E*H, I)
	add(q.GateUpBlocks, "I8", []int{E, 2 * I, H}, gw)
	add(q.GateUpScales, "U8", []int{E, 2 * I, H / 16}, gs)
	add(q.DownBlocks, "I8", []int{E, H, I}, dw)
	add(q.DownScales, "U8", []int{E, H, I / 16}, ds)
	rec.Layers[1] = q
	// each layer's router and the norm before it, which the record does not name
	// (TestHostColdReads names them for the prefetcher)
	f32s := func(n int, scale float64) []byte {
		b := make([]byte, 4*n)
		for i := range n {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(float32(r.NormFloat64()*scale)))
		}
		return b
	}
	// MXFP4 experts (gpt-oss's and Qwen3.6's form: e2m1 blocks of 32 with an E8M0 scale), which
	// the record does not name either (TestHostColdReads takes them as a third layer)
	add("layers.2.gu", "U8", []int{E, 2 * I, H / 32, 16}, random(E*2*I*H/2, 0, 256))
	add("layers.2.gu_scales", "U8", []int{E, 2 * I, H / 32}, random(E*2*I*H/32, 119, 4))
	add("layers.2.dn", "U8", []int{E, H, I / 32, 16}, random(E*H*I/2, 0, 256))
	add("layers.2.dn_scales", "U8", []int{E, H, I / 32}, random(E*H*I/32, 119, 4))
	for l := range 3 {
		add(fmt.Sprintf("layers.%d.router", l), "F32", []int{E, H}, f32s(E*H, 0.1))
		add(fmt.Sprintf("layers.%d.norm", l), "F32", []int{H}, f32s(H, 1))
	}
	if err := safetensors.Write(path, outs, nil); err != nil {
		t.Fatal(err)
	}
	return rec
}

// The host runs NVFP4 and Q8 experts with the soft capped SwiGLU: a row's and three rows' outputs
// are those of the experts dequantized (mxfp4.DequantizeNV, DequantizeQ8) in float64, to the
// int8 rounding of the vectors.
func TestHostFormats(t *testing.T) {
	sh := Shape{Hidden: 256, Inter: 128, Experts: 8, TopK: 2}
	E, H, I := sh.Experts, sh.Hidden, sh.Inter
	rec := writeFormats(t, sh)
	h, err := OpenHost(rec, sh)
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	r := rand.New(rand.NewPCG(11, 12))
	rows := make([][]float32, 3)
	for i := range rows {
		rows[i] = make([]float32, H)
		for j := range rows[i] {
			rows[i][j] = float32(r.NormFloat64())
		}
	}
	idx := [][]int{{1, 5}, {5, 2}, {7, 0}}
	w := [][]float32{{0.6, 0.4}, {3, 5}, {1, 0.5}}
	for layer := range 2 {
		hl := h.layers[layer]
		dequant := func(dst []float32, gate bool, e, row, cols int) {
			sz := hl.sizes(sh)
			wb, sb := hl.dw, hl.de
			nw, ns := sz[2]/H, sz[3]/H // bytes a row
			g := float32(0)
			if gate {
				wb, sb = hl.gw, hl.ge
				nw, ns = sz[0]/(2*I), sz[1]/(2*I)
			}
			rr := e*(len(wb)/E/nw) + row
			if hl.format == FormatNVFP4 {
				g = hl.df[e]
				if gate {
					g = hl.gf[e]
				}
				mxfp4.DequantizeNV(dst[:cols], wb[rr*nw:(rr+1)*nw], sb[rr*ns:(rr+1)*ns], g)
			} else {
				mxfp4.DequantizeQ8(dst[:cols], wb[rr*nw:(rr+1)*nw], sb[rr*ns:(rr+1)*ns])
			}
		}
		want := func(x []float32, idx []int, wt []float32) []float64 {
			out := make([]float64, H)
			row := make([]float32, H)
			for k, e := range idx {
				act := make([]float64, I)
				for j := range I {
					var gu [2]float64
					for c := range 2 {
						dequant(row, true, e, 2*j+c, H)
						for m := range H {
							gu[c] += float64(row[m]) * float64(x[m])
						}
					}
					act[j] = 4 * math.Tanh(gu[0]/4) / (1 + math.Exp(-gu[0])) * 25 * math.Tanh(gu[1]/25)
				}
				for c := range H {
					dequant(row, false, e, c, I)
					var y float64
					for m := range I {
						y += float64(row[m]) * act[m]
					}
					out[c] += float64(wt[k]) * y
				}
			}
			return out
		}
		for _, n := range []int{1, 3} {
			out := make([][]float32, n)
			for i := range out {
				out[i] = make([]float32, H)
			}
			if err := h.Run(layer, rows[:n], idx[:n], w[:n], out); err != nil {
				t.Fatal(err)
			}
			for i := range n {
				ref := want(rows[i], idx[i], w[i])
				var dot, na, nb float64
				for c := range H {
					dot += ref[c] * float64(out[i][c])
					na += ref[c] * ref[c]
					nb += float64(out[i][c]) * float64(out[i][c])
				}
				cos := dot / math.Sqrt(na*nb)
				if cos < 0.9995 || math.Abs(math.Sqrt(nb/na)-1) > 0.01 {
					t.Errorf("layer %d (%s), %d rows, row %d: cos %.6f, norms %.4g and %.4g", layer, fmt.Sprint(hl.format), n, i, cos, math.Sqrt(na), math.Sqrt(nb))
				}
			}
		}
	}
}

// The passes of a looped model name the same tensors (Inkling 2's layers 6 to 17, three times):
// the host holds them once, counts their bytes once, and counts their usage under the first.
func TestHostSharedPasses(t *testing.T) {
	sh := Shape{Hidden: 256, Inter: 128, Experts: 8, TopK: 2}
	rec := writeFormats(t, sh)
	rec.Layers[2], rec.Layers[3] = rec.Layers[0], rec.Layers[1] // a second pass over layers 0 and 1
	h, err := OpenHost(rec, sh)
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	one := formatSizes(FormatNVFP4, sh)
	two := formatSizes(FormatQ8, sh)
	want := int64(sh.Experts * (one[0] + one[1] + one[2] + one[3] + two[0] + two[1] + two[2] + two[3]))
	if got := h.bytes(); got != want {
		t.Errorf("the experts' bytes %d, want %d (each layer's once)", got, want)
	}
	if h.layers[2] != h.layers[0] || h.canon[2] != 0 || h.canon[3] != 1 || h.canon[1] != 1 {
		t.Errorf("layers 2 and 3 are not layers 0 and 1's: canon %v", h.canon)
	}
	x := make([]float32, sh.Hidden)
	for i := range x {
		x[i] = float32(i%7) - 3
	}
	run := func(l int) []float32 {
		out := [][]float32{make([]float32, sh.Hidden)}
		if err := h.Run(l, [][]float32{x}, [][]int{{1, 4}}, [][]float32{{0.5, 0.5}}, out); err != nil {
			t.Fatal(err)
		}
		return out[0]
	}
	a, b := run(0), run(2)
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("layer 2 gives %g at %d, layer 0 %g", b[i], i, a[i])
		}
	}
	if h.usage.Count(0, 1) != 2 || h.usage.Count(2, 1) != 0 {
		t.Errorf("usage of expert 1: layer 0 %d, layer 2 %d; want 2 and 0", h.usage.Count(0, 1), h.usage.Count(2, 1))
	}
}

// A pack of a looped model's record holds each tensor once, and runs as the checkpoint.
func TestPackSharedPasses(t *testing.T) {
	sh := Shape{Hidden: 256, Inter: 128, Experts: 8, TopK: 2}
	rec := writeFormats(t, sh)
	rec.Layers[2] = rec.Layers[0]
	dir := t.TempDir()
	if err := WritePack(rec, dir); err != nil {
		t.Fatal(err)
	}
	packed := *rec
	packed.Checkpoint = filepath.Join(dir, PackFile)
	h, err := OpenHost(&packed, sh)
	if err != nil {
		t.Fatal(err)
	}
	h.Close()
}

// With RouterSigmoid the guess scores an expert by the sigmoid of its logit plus the bias, as
// Inkling 2's routing chooses: the bias outweighs a logit's lead it would not outweigh before
// the sigmoid.
func TestRouterSigmoid(t *testing.T) {
	r := &router{w: []float32{3, 0, 0, 0}, b: []float32{0, 0.5}, sigmoid: true} // two experts of hidden 2
	got := make([]float32, 2)
	r.logits(got, []float32{1, 0}, make([]float32, 2))
	want0, want1 := float32(1/(1+math.Exp(-3))), float32(0.5+0.5)
	if math.Abs(float64(got[0]-want0)) > 1e-6 || math.Abs(float64(got[1]-want1)) > 1e-6 || got[1] <= got[0] {
		t.Errorf("scores %v, want [%g %g]", got, want0, want1)
	}
}

// The soft capped SwiGLU in float32 (by sigmoids) is its float64 form's within float32's rounding.
func TestSoftcapAct(t *testing.T) {
	a := Act{Kind: ActSoftcap, GateCap: 4, UpCap: 25}
	n := 1152
	gu := make([]float32, 2*n)
	for i := range gu {
		gu[i] = float32(i%97)/8 - 6
	}
	dst := make([]float32, n)
	a.apply(dst, gu)
	for j := range dst {
		g, u := float64(gu[2*j]), float64(gu[2*j+1])
		want := 4 * math.Tanh(g/4) / (1 + math.Exp(-g)) * 25 * math.Tanh(u/25)
		if math.Abs(float64(dst[j])-want) > 1e-5*math.Max(math.Abs(want), 1) {
			t.Fatalf("%d (gate %g, up %g): %g, want %g", j, g, u, dst[j], want)
		}
	}
}

// With nothing in memory (probe), a row's experts are read while the cores run the others
// (startSingleRowReads: F_NOCACHE for those used little, the page cache's readers for the rest),
// and the prefetcher reads the next layer's guess beside them: the outputs are those of a host
// that reads nothing, every row's, for an NVFP4 layer, a Q8 one and an MXFP4 one (gpt-oss's and
// Qwen3.6's form), over rows enough to take both kinds of reads. Run with -race, it is the readers' and the prefetcher's check.
func TestHostColdReads(t *testing.T) {
	sh := Shape{Hidden: 256, Inter: 128, Experts: 8, TopK: 2}
	rec := writeFormats(t, sh)
	rec.Layers[2] = MXFP4{GateUpBlocks: "layers.2.gu", GateUpScales: "layers.2.gu_scales", DownBlocks: "layers.2.dn", DownScales: "layers.2.dn_scales"}
	for l := range 3 {
		n := rec.Layers[l]
		n.Router, n.Norm = fmt.Sprintf("layers.%d.router", l), fmt.Sprintf("layers.%d.norm", l)
		rec.Layers[l] = n
	}
	warm, err := OpenHost(rec, sh) // wired whole: nothing read
	if err != nil {
		t.Fatal(err)
	}
	defer warm.Close()
	old := probe
	probe = func([]byte, int) (bool, bool) { return false, true }
	defer func() { probe = old }()
	cold, err := OpenHostWith(rec, sh, Placement{Unwired: true})
	if err != nil {
		t.Fatal(err)
	}
	defer cold.Close()
	if !cold.reads || cold.pre == nil {
		t.Fatalf("the host reads %v, prefetches %v: the test takes both", cold.reads, cold.pre != nil)
	}
	r := rand.New(rand.NewPCG(13, 14))
	before := cold.dbgRead.Load()
	var readBy [3]int64 // the bytes read during each layer's runs
	for i := range 40 {
		x := make([]float32, sh.Hidden)
		for j := range x {
			x[j] = float32(r.NormFloat64())
		}
		for layer := range 3 {
			a, b := r.IntN(sh.Experts), r.IntN(sh.Experts-1)
			if b >= a {
				b++
			}
			idx, w := [][]int{{a, b}}, [][]float32{{0.7, 0.3}}
			for _, hl := range cold.distinct() {
				for e := range hl.seen {
					hl.seen[e].Store(0) // not taken to be in memory: read again
				}
			}
			want, got := [][]float32{make([]float32, sh.Hidden)}, [][]float32{make([]float32, sh.Hidden)}
			if err := warm.Run(layer, [][]float32{x}, idx, w, want); err != nil {
				t.Fatal(err)
			}
			b0 := cold.dbgRead.Load()
			if err := cold.Run(layer, [][]float32{x}, idx, w, got); err != nil {
				t.Fatal(err)
			}
			readBy[layer] += cold.dbgRead.Load() - b0
			for c := range want[0] {
				if got[0][c] != want[0][c] {
					t.Fatalf("row %d, layer %d, experts %v: %g at %d, without reads %g", i, layer, idx[0], got[0][c], c, want[0][c])
				}
			}
		}
	}
	// calls of several rows (a prompt's steps), the prefetcher guessing the next layer from
	// all of them (ranMany) while the readers read this layer's
	for i := range 6 {
		n := 2 + 3*i
		var rows [][]float32
		var idx [][]int
		var w [][]float32
		for range n {
			x := make([]float32, sh.Hidden)
			for j := range x {
				x[j] = float32(r.NormFloat64())
			}
			a, b := r.IntN(sh.Experts), r.IntN(sh.Experts-1)
			if b >= a {
				b++
			}
			rows, idx, w = append(rows, x), append(idx, []int{a, b}), append(w, []float32{0.6, 0.4})
		}
		for layer := range 3 {
			for _, hl := range cold.distinct() {
				for e := range hl.seen {
					hl.seen[e].Store(0)
				}
			}
			want, got := make([][]float32, n), make([][]float32, n)
			for k := range n {
				want[k], got[k] = make([]float32, sh.Hidden), make([]float32, sh.Hidden)
			}
			if err := warm.Run(layer, rows, idx, w, want); err != nil {
				t.Fatal(err)
			}
			if err := cold.Run(layer, rows, idx, w, got); err != nil {
				t.Fatal(err)
			}
			for k := range n {
				for c := range want[k] {
					if got[k][c] != want[k][c] {
						t.Fatalf("%d rows, layer %d, row %d: %g at %d, without reads %g", n, layer, k, got[k][c], c, want[k][c])
					}
				}
			}
		}
	}
	if n := cold.dbgRead.Load() - before; n == 0 {
		t.Errorf("nothing read")
	}
	for l, n := range readBy {
		if n == 0 {
			t.Errorf("layer %d (%q) read nothing in its runs", l, cold.layers[l].format)
		}
	}
	if cold.usage.Count(0, 0) <= cold.noCacheMax && cold.usage.Count(0, 1) <= cold.noCacheMax {
		t.Errorf("no expert used past noCacheMax (%d): the page cache's readers not taken", cold.noCacheMax)
	}
}
