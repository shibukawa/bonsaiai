package experts

import (
	"bytes"
	"errors"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

func TestParseLowbitPlan(t *testing.T) {
	p, err := ParseLowbitPlan("0-23:q2k/q3k, 24-38:q3k/q3k,39:mxfp4/q3k")
	if err != nil {
		t.Fatal(err)
	}
	if len(p) != 40 || p[23][0].Name != "q2k" || p[24][0].Name != "q3k" || p[39][0] != nil || p[39][1].Name != "q3k" {
		t.Errorf("parsed %v", p)
	}
	if got := p.String(); got != "0-23:q2k/q3k,24-38:q3k/q3k,39-39:mxfp4/q3k" {
		t.Errorf("String %q", got)
	}
	for _, bad := range []string{"0-3", "3-1:q2k/q2k", "0:q5/q2k", "x:q2k/q2k"} {
		if _, err := ParseLowbitPlan(bad); err == nil {
			t.Errorf("%q parsed", bad)
		}
	}
}

// A pack with layer 0 in q3k from layer 1's MXFP4 kept: the host runs layer 1 as the
// checkpoint's bit for bit, layer 0 near it.
func TestWriteLowbitPack(t *testing.T) {
	for _, c := range []struct {
		plan string
		cos  float64
	}{{"0:q3k/q3k", 0.95}, {"0:q2i/q3k", 0.85}} {
		t.Run(c.plan, func(t *testing.T) { testWriteLowbitPack(t, c.plan, c.cos) })
	}
}

func testWriteLowbitPack(t *testing.T, planText string, minCos float64) {
	sh := Shape{Hidden: 256, Inter: 256, Experts: 4, TopK: 2}
	rec := writeHost(t, sh, 2, Act{Kind: ActSiLU}, false)
	src, err := OpenHostWith(rec, sh, Placement{Unwired: true})
	if err != nil {
		t.Fatal(err)
	}
	defer src.Close()
	plan, _ := ParseLowbitPlan(planText)
	dir := t.TempDir()
	stats := src.CollectStats()
	r := rand.New(rand.NewPCG(5, 6))
	rows, idx, w := make([][]float32, 6), make([][]int, 6), make([][]float32, 6)
	for i := range rows {
		rows[i] = make([]float32, sh.Hidden)
		for j := range rows[i] {
			rows[i][j] = float32(r.NormFloat64())
		}
		idx[i], w[i] = r.Perm(sh.Experts)[:2], []float32{0.5, 0.5}
	}
	run := func(h *Host, l int) [][]float32 {
		out := make([][]float32, len(rows))
		for i := range out {
			out[i] = make([]float32, sh.Hidden)
		}
		if err := h.Run(l, rows, idx, w, out); err != nil {
			t.Fatal(err)
		}
		return out
	}
	run(src, 0)
	run(src, 1)
	src.stats = nil
	for _, hl := range src.layers {
		hl.st = nil
	}
	want0, want1 := run(src, 0), run(src, 1)
	if err := WriteLowbitPack(rec, sh, MXFP4Rows(src), plan, stats, dir, nil); err != nil {
		t.Fatal(err)
	}
	h, err := OpenHostWith(&HostRecord{Checkpoint: filepath.Join(dir, PackFile), Act: rec.Act, Layers: rec.Layers}, sh, Placement{Unwired: true})
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	// written again with the first as a pack to reuse, from rows it must not read: the same bytes
	dir2 := t.TempDir()
	if err := WriteLowbitPack(rec, sh, failRows{}, plan, stats, dir2, nil, filepath.Join(dir, PackFile)); err != nil {
		t.Fatal(err)
	}
	// a pack of the same sizes in another format (q2k for q2i) is not taken
	if plan[0][0].Name == "q2i" {
		other, _ := ParseLowbitPlan("0:q2k/q3k")
		dir3 := t.TempDir()
		if err := WriteLowbitPack(rec, sh, MXFP4Rows(src), other, stats, dir3, nil); err != nil {
			t.Fatal(err)
		}
		if err := WriteLowbitPack(rec, sh, failRows{}, plan, stats, t.TempDir(), nil, filepath.Join(dir3, PackFile)); err == nil {
			t.Error("q2i's matrices taken from a pack of q2k's")
		}
	}
	a, _ := os.ReadFile(filepath.Join(dir, PackFile))
	b, _ := os.ReadFile(filepath.Join(dir2, PackFile))
	if !bytes.Equal(a, b) {
		t.Error("the pack written from the first differs from it")
	}
	if h.layers[0].gf == nil || h.layers[0].gf.Name != plan[0][0].Name || h.layers[0].df == nil || h.layers[1].gf != nil {
		t.Fatalf("formats %v %v %v", h.layers[0].gf, h.layers[0].df, h.layers[1].gf)
	}
	got0, got1 := run(h, 0), run(h, 1)
	for i := range rows {
		for c := range got1[i] {
			if got1[i][c] != want1[i][c] {
				t.Fatalf("layer 1, row %d: %v, want %v", i, got1[i][c], want1[i][c])
			}
		}
		var dot, na, nb float64
		for c := range got0[i] {
			dot += float64(got0[i][c]) * float64(want0[i][c])
			na += float64(want0[i][c]) * float64(want0[i][c])
			nb += float64(got0[i][c]) * float64(got0[i][c])
		}
		if cos := dot / math.Sqrt(na*nb); cos < minCos {
			t.Errorf("layer 0, row %d: cos %.4f", i, cos)
		}
	}
}

type failRows struct{}

func (failRows) GateUp(int, int, []float32) error { return errors.New("read") }
func (failRows) Down(int, int, []float32) error   { return errors.New("read") }
