package experts

import (
	"math"
	"math/rand/v2"
	"path/filepath"
	"testing"
)

func TestCollectStats(t *testing.T) {
	const E = 4
	h := fakeHost(1, E)
	h.act = Act{Kind: ActSiLU}
	H, I := h.shape.Hidden, h.shape.Inter
	r := rand.New(rand.NewPCG(41, 42))
	hl := h.layers[0]
	for _, b := range [][]byte{hl.gw, hl.dw} {
		for i := range b {
			b[i] = byte(r.IntN(256))
		}
	}
	for _, b := range [][]byte{hl.ge, hl.de} {
		for i := range b {
			b[i] = byte(118 + r.IntN(6))
		}
	}
	s := h.CollectStats()
	rows, idx, w, out := make([][]float32, 3), [][]int{{0, 1}, {1, 2}, {1, 3}}, make([][]float32, 3), make([][]float32, 3)
	want := make([]float64, H)
	for i := range rows {
		rows[i], out[i], w[i] = make([]float32, H), make([]float32, H), []float32{0.5, 0.5}
		for j := range rows[i] {
			rows[i][j] = float32(r.NormFloat64())
			want[j] += float64(rows[i][j]) * float64(rows[i][j])
		}
	}
	if err := h.Run(0, rows, idx, w, out); err != nil {
		t.Fatal(err)
	}
	ls := s.Layer(0)
	if ls.N[0] != 1 || ls.N[1] != 3 || ls.N[2] != 1 || ls.N[3] != 1 {
		t.Fatalf("rows by expert %v", ls.N)
	}
	for j := range H {
		if math.Abs(ls.In[1*H+j]-want[j]) > 1e-9*want[j]+1e-12 {
			t.Fatalf("expert 1's column %d: %v, want %v", j, ls.In[H+j], want[j])
		}
	}
	var act float64
	for _, v := range ls.Act[1*I : 2*I] {
		act += v
	}
	if act == 0 {
		t.Fatal("no activations summed")
	}
	path := filepath.Join(t.TempDir(), "stats.safetensors")
	if err := s.Save(path); err != nil {
		t.Fatal(err)
	}
	got, err := LoadStats(path)
	if err != nil {
		t.Fatal(err)
	}
	g, d := got.Layer(0).Weights(1)
	g0, d0 := ls.Weights(1)
	if err := got.Add(s); err != nil {
		t.Fatal(err)
	}
	if len(g) != H || len(d) != I || g[5] != g0[5] || d[7] != d0[7] || got.Layer(0).N[1] != 6 {
		t.Errorf("loaded and added: %v %v, %v", g[5], g0[5], got.Layer(0).N)
	}
	if g, _ := ls.Weights(0); g == nil {
		t.Error("expert 0 ran but has no weights")
	}
}
