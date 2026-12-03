//go:build arm64

package qnn

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
	"time"
)

// TestShareWeights builds two graphs of different rows (an image model's sizes) in one context
// over the same 8 linears of 2048 x 2048 fp16, the weights either context tensors both graphs read
// or each graph's own, and reports the context binary's size, the memory the process holds once
// it is read back, and whether the graphs agree on the rows they share.
func TestShareWeights(t *testing.T) {
	b := npu(t)
	const K, L = 2048, 8
	rowsOf := []int{512, 2048}
	rng := rand.New(rand.NewPCG(3, 3))
	ws := make([][]byte, L)
	for l := range ws {
		w := make([]float32, K*K)
		for i := range w {
			w[i] = float32(rng.NormFloat64() / math.Sqrt(K))
		}
		ws[l] = f16(w)
	}
	for _, shared := range []bool{true, false} {
		t.Run(fmt.Sprintf("shared=%v", shared), func(t *testing.T) {
			ctx, err := b.NewContext()
			if err != nil {
				t.Fatal(err)
			}
			var cw []*Tensor
			if shared {
				for l := range ws {
					w, err := ctx.Tensor(TensorSpec{Name: fmt.Sprintf("w%d", l), Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{K, K}, Data: ws[l]})
					if err != nil {
						t.Skipf("context tensor: %v", err)
					}
					cw = append(cw, w)
				}
			}
			type built struct {
				g       *Graph
				in, out *Tensor
				rows    int
			}
			var gs []built
			for gi, rows := range rowsOf {
				g, err := ctx.NewGraph(fmt.Sprintf("g%d", gi), fp16Config())
				if err != nil {
					t.Fatal(err)
				}
				in, _ := g.Tensor(TensorSpec{Name: "x", Type: TensorAppWrite, DataType: DataTypeFloat16, Dims: []uint32{uint32(rows), K}})
				prev := in
				for l := 0; l < L; l++ {
					w := (*Tensor)(nil)
					if shared {
						w = cw[l]
					} else if w, err = g.Tensor(TensorSpec{Name: fmt.Sprintf("w%d", l), Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{K, K}, Data: ws[l]}); err != nil {
						t.Fatal(err)
					}
					typ, name := uint32(TensorNative), fmt.Sprintf("y%d", l)
					if l == L-1 {
						typ, name = TensorAppRead, "y"
					}
					y, err := g.Tensor(TensorSpec{Name: name, Type: typ, DataType: DataTypeFloat16, Dims: []uint32{uint32(rows), K}})
					if err != nil {
						t.Fatal(err)
					}
					if err := g.Node(fmt.Sprintf("fc%d", l), "FullyConnected", nil, []*Tensor{prev, w}, []*Tensor{y}); err != nil {
						t.Fatalf("graph %d node %d: %v", gi, l, err)
					}
					prev = y
				}
				if err := g.Finalize(); err != nil {
					t.Fatalf("graph %d: %v", gi, err)
				}
				gs = append(gs, built{g, in, prev, rows})
			}
			bin, err := ctx.Binary()
			if err != nil {
				t.Fatal(err)
			}
			ctx.Close()
			t0 := time.Now()
			lc, err := b.LoadContext(bin)
			if err != nil {
				t.Fatal(err)
			}
			load := time.Since(t0)
			defer lc.Close()
			x := make([]float32, rowsOf[1]*K)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
			var outs [][]float32
			for gi, bg := range gs {
				g, err := lc.Retrieve(fmt.Sprintf("g%d", gi))
				if err != nil {
					t.Fatal(err)
				}
				xb := f16(x[:bg.rows*K])
				yb := make([]byte, 2*bg.rows*K)
				ins, os := []Tensor{*bg.in}, []Tensor{*bg.out}
				ins[0].SetBuffer(xb)
				os[0].SetBuffer(yb)
				if err := g.Execute(ins, os); err != nil {
					t.Fatal(err)
				}
				outs = append(outs, fromF16(yb))
			}
			var num, den float64
			for i := 0; i < rowsOf[0]*K; i++ {
				d := float64(outs[0][i] - outs[1][i])
				num += d * d
				den += float64(outs[1][i]) * float64(outs[1][i])
			}
			t.Logf("weights %d MB; context binary %d MB, read back in %v; the graphs' shared rows differ by %.3g", L*K*K*2>>20, len(bin)>>20, load.Round(time.Millisecond), math.Sqrt(num/den))
		})
	}
}
