package experts

import (
	"fmt"
	"math"
	"math/rand/v2"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/mxfp4"
)

// roundMXFP4 is v (rows of n) encoded in MXFP4 and decoded back.
func roundMXFP4(v []float32, n int) []float32 {
	out := make([]float32, len(v))
	w, e := make([]byte, n/2), make([]byte, n/mxfp4.Block)
	for r := 0; r < len(v)/n; r++ {
		mxfp4.Encode(w, e, v[r*n:(r+1)*n])
		for i := range n {
			b := w[i/2] >> (4 * (i % 2)) & 15
			out[r*n+i] = mxfp4.Values[b] * float32(math.Ldexp(1, int(e[i/mxfp4.Block])-127))
		}
	}
	return out
}

// The experts WriteMXFP4File writes run on the host (OpenHost, ActSiLU) as a SwiGLU (down(silu(gate
// x) · up x)) of their weights in MXFP4 does in float64, but for the host's int8 activations, and
// the choice bias is read back.
func TestWriteMXFP4File(t *testing.T) {
	sh := Shape{Hidden: 64, Inter: 96, Experts: 4, TopK: 2}
	H, I, E := sh.Hidden, sh.Inter, sh.Experts
	r := rand.New(rand.NewPCG(5, 6))
	vals := map[string][]float32{}
	rnd := func(n int, s float64) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64() * s)
		}
		return v
	}
	names := func(l int) Names {
		return Names{
			Gate: func(e int) string { return fmt.Sprintf("%d.%d.w1", l, e) },
			Up:   func(e int) string { return fmt.Sprintf("%d.%d.w3", l, e) },
			Down: func(e int) string { return fmt.Sprintf("%d.%d.w2", l, e) },
			Bias: fmt.Sprintf("%d.bias", l),
		}
	}
	layers := []int{1, 2}
	for _, l := range layers {
		n := names(l)
		for e := range E {
			vals[n.Gate(e)], vals[n.Up(e)], vals[n.Down(e)] = rnd(I*H, 0.2), rnd(I*H, 0.2), rnd(H*I, 0.2)
		}
		vals[n.Bias] = rnd(E, 1)
	}
	path := filepath.Join(t.TempDir(), "experts.safetensors")
	recs, err := WriteMXFP4File(path, sh, layers, names, func(name string) ([]float32, error) { return vals[name], nil })
	if err != nil {
		t.Fatal(err)
	}
	h, err := OpenHostWith(&HostRecord{Checkpoint: path, Layers: recs, Act: Act{Kind: ActSiLU}}, sh, Placement{Unwired: true})
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	for _, l := range layers {
		if got, want := h.ChoiceBias(l), vals[names(l).Bias]; len(got) != E || got[1] != want[1] {
			t.Fatalf("layer %d: choice bias %v, want %v", l, got, want)
		}
		x := rnd(H, 1)
		idx, w := []int{3, 1}, []float32{0.7, 0.3}
		out := [][]float32{make([]float32, H)}
		if err := h.Run(l, [][]float32{x}, [][]int{idx}, [][]float32{w}, out); err != nil {
			t.Fatal(err)
		}
		want := make([]float64, H)
		n := names(l)
		for k, e := range idx {
			// against the weights as MXFP4 holds them: what is left is the host's int8 activations
			g, u, d := roundMXFP4(vals[n.Gate(e)], H), roundMXFP4(vals[n.Up(e)], H), roundMXFP4(vals[n.Down(e)], I)
			a := make([]float64, I)
			for j := range I {
				var gs, us float64
				for c := range H {
					gs += float64(g[j*H+c]) * float64(x[c])
					us += float64(u[j*H+c]) * float64(x[c])
				}
				a[j] = gs / (1 + math.Exp(-gs)) * us
			}
			for j := range H {
				var s float64
				for c := range I {
					s += float64(d[j*I+c]) * a[c]
				}
				want[j] += float64(w[k]) * s
			}
		}
		var num, den float64
		for j := range H {
			dv := float64(out[0][j]) - want[j]
			num, den = num+dv*dv, den+want[j]*want[j]
		}
		if rel := math.Sqrt(num / den); rel > 0.03 {
			t.Errorf("layer %d: relative error %.3f against MXFP4 in float64", l, rel)
		} else {
			t.Logf("layer %d: relative error %.4f against MXFP4 in float64", l, rel)
		}
	}
}

// Experts without a gate (Names.Gate nil: Nemotron-H's) are written as their up projection's rows
// alone and run on the host as relu² (ActReLU2): down(relu(up x)²) of their weights in MXFP4, one
// row (a generated token, runRow) and several (a prompt, runExpertsCPU) alike.
func TestWriteMXFP4FileReLU2(t *testing.T) {
	sh := Shape{Hidden: 64, Inter: 96, Experts: 4, TopK: 2}
	H, I, E := sh.Hidden, sh.Inter, sh.Experts
	r := rand.New(rand.NewPCG(7, 8))
	vals := map[string][]float32{}
	rnd := func(n int, s float64) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64() * s)
		}
		return v
	}
	names := func(l int) Names {
		return Names{
			Up:   func(e int) string { return fmt.Sprintf("%d.%d.up", l, e) },
			Down: func(e int) string { return fmt.Sprintf("%d.%d.down", l, e) },
		}
	}
	layers := []int{0, 3}
	for _, l := range layers {
		n := names(l)
		for e := range E {
			vals[n.Up(e)], vals[n.Down(e)] = rnd(I*H, 0.2), rnd(H*I, 0.2)
		}
	}
	path := filepath.Join(t.TempDir(), "experts.safetensors")
	recs, err := WriteMXFP4File(path, sh, layers, names, func(name string) ([]float32, error) { return vals[name], nil })
	if err != nil {
		t.Fatal(err)
	}
	h, err := OpenHostWith(&HostRecord{Checkpoint: path, Layers: recs, Act: Act{Kind: ActReLU2}}, sh, Placement{Unwired: true})
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	if got := h.expertBytes(); got != int64(I*H/2+I*H/32+H*I/2+H*I/32) {
		t.Errorf("an expert of %d bytes", got)
	}
	ref := func(l int, x []float32, idx []int, w []float32) []float64 {
		n := names(l)
		want := make([]float64, H)
		for k, e := range idx {
			u, d := roundMXFP4(vals[n.Up(e)], H), roundMXFP4(vals[n.Down(e)], I)
			a := make([]float64, I)
			for j := range I {
				var us float64
				for c := range H {
					us += float64(u[j*H+c]) * float64(x[c])
				}
				a[j] = math.Pow(math.Max(us, 0), 2)
			}
			for j := range H {
				var s float64
				for c := range I {
					s += float64(d[j*I+c]) * a[c]
				}
				want[j] += float64(w[k]) * s
			}
		}
		return want
	}
	for _, l := range layers {
		for _, rows := range []int{1, 5} {
			xs, idx, w, out := make([][]float32, rows), make([][]int, rows), make([][]float32, rows), make([][]float32, rows)
			for i := range rows {
				xs[i], idx[i], w[i], out[i] = rnd(H, 1), []int{(i + 3) % E, i % 3}, []float32{0.6, 0.4}, make([]float32, H)
			}
			if err := h.Run(l, xs, idx, w, out); err != nil {
				t.Fatal(err)
			}
			for i := range rows {
				want := ref(l, xs[i], idx[i], w[i])
				var num, den float64
				for j := range H {
					dv := float64(out[i][j]) - want[j]
					num, den = num+dv*dv, den+want[j]*want[j]
				}
				if rel := math.Sqrt(num / den); rel > 0.03 {
					t.Errorf("layer %d, %d rows, row %d: relative error %.3f against MXFP4 in float64", l, rows, i, rel)
				}
			}
		}
	}
}
