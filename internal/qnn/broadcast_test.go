//go:build arm64

package qnn

import (
	"fmt"
	"math/rand/v2"
	"testing"
	"time"
)

// TestBroadcastMul times x (1, 64, 64, 2048) times a row of 2048 broadcast over it, the row a
// static tensor, an input, or computed in the graph (an input times 2), and as LayerNorm's gamma
// and beta (BONSAIAI_TEST_NPU).
func TestBroadcastMul(t *testing.T) {
	b := npu(t)
	const H, W, C = 64, 64, 2048
	rng := rand.New(rand.NewPCG(5, 5))
	xs := make([]float32, H*W*C)
	for i := range xs {
		xs[i] = float32(rng.NormFloat64())
	}
	row := make([]float32, C)
	for i := range row {
		row[i] = 1 + float32(rng.NormFloat64()*0.1)
	}
	for _, form := range []string{"static", "input", "computed", "computed-1d", "ln-static", "ln-computed"} {
		t.Run(form, func(t *testing.T) {
			ctx, err := b.NewContext()
			if err != nil {
				t.Fatal(err)
			}
			defer ctx.Close()
			g, _ := ctx.NewGraph("g", fp16Config())
			x, _ := g.Tensor(TensorSpec{Name: "x", Type: TensorAppWrite, DataType: DataTypeFloat16, Dims: []uint32{1, H, W, C}})
			r, _ := g.Tensor(TensorSpec{Name: "r", Type: TensorAppWrite, DataType: DataTypeFloat16, Dims: []uint32{1, 1, 1, C}})
			y, _ := g.Tensor(TensorSpec{Name: "y", Type: TensorAppRead, DataType: DataTypeFloat16, Dims: []uint32{1, H, W, C}})
			two, _ := g.Tensor(TensorSpec{Name: "two", Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{1, 1, 1, 1}, Data: f16([]float32{2})})
			computed := func(dims []uint32) *Tensor {
				v, _ := g.Tensor(TensorSpec{Name: "v", Type: TensorNative, DataType: DataTypeFloat16, Dims: []uint32{1, 1, 1, C}})
				if err := g.Node("m2", "ElementWiseMultiply", nil, []*Tensor{r, two}, []*Tensor{v}); err != nil {
					t.Fatal(err)
				}
				if len(dims) == 4 {
					return v
				}
				v1, _ := g.Tensor(TensorSpec{Name: "v1", Type: TensorNative, DataType: DataTypeFloat16, Dims: dims})
				if err := g.Node("rs", "Reshape", nil, []*Tensor{v}, []*Tensor{v1}); err != nil {
					t.Fatal(err)
				}
				return v1
			}
			var node error
			switch form {
			case "static":
				s, _ := g.Tensor(TensorSpec{Name: "s", Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{1, 1, 1, C}, Data: f16(row)})
				node = g.Node("mul", "ElementWiseMultiply", nil, []*Tensor{x, s}, []*Tensor{y})
			case "input":
				node = g.Node("mul", "ElementWiseMultiply", nil, []*Tensor{x, r}, []*Tensor{y})
			case "computed":
				node = g.Node("mul", "ElementWiseMultiply", nil, []*Tensor{x, computed([]uint32{1, 1, 1, C})}, []*Tensor{y})
			case "computed-1d":
				node = g.Node("mul", "ElementWiseMultiply", nil, []*Tensor{x, computed([]uint32{C})}, []*Tensor{y})
			case "ln-static", "ln-computed":
				var gm, bt *Tensor
				if form == "ln-static" {
					gm, _ = g.Tensor(TensorSpec{Name: "gm", Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{C}, Data: f16(row)})
					bt, _ = g.Tensor(TensorSpec{Name: "bt", Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{C}, Data: f16(row)})
				} else {
					gm = computed([]uint32{C})
					bt = gm
				}
				ax, _ := g.ParamU32s("axes", "axes", []uint32{3})
				node = g.Node("ln", "LayerNorm", []Param{g.ParamF32("epsilon", 1e-6), ax}, []*Tensor{x, gm, bt}, []*Tensor{y})
			}
			if node != nil {
				t.Skipf("node: %v", node)
			}
			if err := g.Finalize(); err != nil {
				t.Skipf("finalize: %v", err)
			}
			xb, rb, yb := f16(xs), f16(row), make([]byte, 2*H*W*C)
			run := func() {
				ins := []Tensor{*x, *r}
				ins[0].SetBuffer(xb)
				ins[1].SetBuffer(rb)
				outs := []Tensor{*y}
				outs[0].SetBuffer(yb)
				if err := g.Execute(ins, outs); err != nil {
					t.Fatal(err)
				}
			}
			run()
			t0 := time.Now()
			for range 10 {
				run()
			}
			got := fromF16(yb)
			t.Logf("%-12s %v a run; y[1] %.4f (x %.4f, row %.4f)", form, (time.Since(t0) / 10).Round(10*time.Microsecond), got[1], xs[1], row[1])
			_ = fmt.Sprint
		})
	}
}
