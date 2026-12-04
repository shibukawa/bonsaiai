package paged

import (
	"math"
	"math/rand/v2"
	"path/filepath"
	"testing"

	"github.com/shibukawa/bonsaiai/internal/milcpu"
)

// BuildSingleSink's o is the grouped form's merged with the heads' sinks (Merge.AddSink), on the
// CPU interpreter, for a causal mask over part of the chunk: the attention with the sinks inside.
func TestSingleSinkForm(t *testing.T) {
	sh := Shape{Heads: 8, KVHeads: 2, HeadDim: 16}
	const s, c = 4, 32
	rng := rand.New(rand.NewPCG(5, 5))
	gen := func(n int, sd float64) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * sd)
		}
		return x
	}
	q, k, v := gen(sh.Heads*s*sh.HeadDim, 1), gen(sh.KVHeads*c*sh.HeadDim, 1), gen(sh.KVHeads*c*sh.HeadDim, 1)
	sinks := gen(sh.Heads, 2)
	mask := make([]float32, s*c)
	for r := range s {
		for j := range c {
			if j > 20+r {
				mask[r*c+j] = -1e4
			}
		}
	}
	sinkIn := make([]float32, sh.Heads*s*SinkWidth) // a row's head's sink, head after head, then zeros (decode.putSinks)
	for i := 0; i < len(sinkIn); i += SinkWidth {
		sinkIn[i] = sinks[i/SinkWidth/s]
	}
	run := func(path string, extra map[string]milcpu.Tensor) map[string]milcpu.Tensor {
		p, f, err := milcpu.OpenPackage(path)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		in := map[string]milcpu.Tensor{
			"q": {Shape: []int{1, sh.Heads, s, sh.HeadDim}, Data: q}, "k": {Shape: []int{1, sh.KVHeads, c, sh.HeadDim}, Data: k},
			"v": {Shape: []int{1, sh.KVHeads, c, sh.HeadDim}, Data: v}, "mask": {Shape: []int{1, 1, s, c}, Data: mask},
		}
		for n, x := range extra {
			in[n] = x
		}
		res, err := p.Run(in, milcpu.Options{})
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	dir := t.TempDir()
	gp := filepath.Join(dir, "grouped.mlpackage")
	if _, _, err := Write(gp, sh, "grouped", s, c, ""); err != nil {
		t.Fatal(err)
	}
	g := run(gp, nil)
	m := NewMerge(sh.Heads*s, sh.HeadDim)
	m.Add(g["o"].Data, g["m"].Data, g["l"].Data)
	m.AddSink(sinks, s)
	want := make([]float32, sh.Heads*s*sh.HeadDim)
	m.Result(want)
	sp := filepath.Join(dir, "sink.mlpackage")
	if _, _, err := WriteSingleSink(sp, sh, s, c, ""); err != nil {
		t.Fatal(err)
	}
	got := run(sp, map[string]milcpu.Tensor{"sink": {Shape: []int{1, sh.Heads, s, SinkWidth}, Data: sinkIn}})["o"].Data
	var num, den float64
	for i, a := range want {
		d := float64(a - got[i])
		num, den = num+d*d, den+float64(a)*float64(a)
	}
	if r := math.Sqrt(num / den); r > 1e-3 {
		t.Errorf("o with the sinks inside off the grouped form's merged with them by %.2g", r)
	}
}
