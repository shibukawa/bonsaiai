//go:build arm64

package qnn

import (
	"fmt"
	"testing"
	"time"
)

// TestElementwiseShapes times a chain of 16 fp16 ElementWiseMultiply of 128 × 7680 values (a
// prompt call's MLP of LFM3-1.7B) laid out in tensors of different ranks and shapes: the HTP
// runs its elementwise operations at speeds that depend on the layout.
func TestElementwiseShapes(t *testing.T) {
	b := npu(t)
	const L = 16
	for _, dims := range [][]uint32{{128, 7680}, {1, 128, 1, 7680}, {1, 16, 8, 7680}, {1, 8, 16, 7680}, {1, 128, 60, 128}, {128, 2048}, {1, 128, 1, 2048}, {1, 16, 8, 2048}} {
		wrap := len(dims) == 3 && dims[2] == 0 // [128, 7680] reshaped to [1, 128, 60, 128] around each op
		if wrap {
			dims = dims[:2]
		}
		t.Run(fmt.Sprint(dims, wrap), func(t *testing.T) {
			ctx, err := b.NewContext()
			if err != nil {
				t.Fatal(err)
			}
			defer ctx.Close()
			g, err := ctx.NewGraph("e", fp16Config())
			if err != nil {
				t.Fatal(err)
			}
			n := 1
			for _, d := range dims {
				n *= int(d)
			}
			x, _ := g.Tensor(TensorSpec{Name: "x", Type: TensorAppWrite, DataType: DataTypeFloat16, Dims: dims})
			y, _ := g.Tensor(TensorSpec{Name: "y", Type: TensorAppWrite, DataType: DataTypeFloat16, Dims: dims})
			prev := x
			var out *Tensor
			for i := range L {
				typ := uint32(TensorNative)
				if i == L-1 {
					typ = TensorAppRead
				}
				o, err := g.Tensor(TensorSpec{Name: fmt.Sprintf("o%d", i), Type: typ, DataType: DataTypeFloat16, Dims: dims})
				if err != nil {
					t.Fatal(err)
				}
				if wrap {
					four := []uint32{1, 128, 60, 128}
					a, _ := g.Tensor(TensorSpec{Name: fmt.Sprintf("a%d", i), Type: TensorNative, DataType: DataTypeFloat16, Dims: four})
					c, _ := g.Tensor(TensorSpec{Name: fmt.Sprintf("c%d", i), Type: TensorNative, DataType: DataTypeFloat16, Dims: four})
					yy, _ := g.Tensor(TensorSpec{Name: fmt.Sprintf("yy%d", i), Type: TensorNative, DataType: DataTypeFloat16, Dims: four})
					for _, e := range []error{
						g.Node(fmt.Sprintf("r%d", i), "Reshape", nil, []*Tensor{prev}, []*Tensor{a}),
						g.Node(fmt.Sprintf("ry%d", i), "Reshape", nil, []*Tensor{y}, []*Tensor{yy}),
						g.Node(fmt.Sprintf("m%d", i), "ElementWiseMultiply", nil, []*Tensor{a, yy}, []*Tensor{c}),
						g.Node(fmt.Sprintf("b%d", i), "Reshape", nil, []*Tensor{c}, []*Tensor{o}),
					} {
						if e != nil {
							t.Fatal(e)
						}
					}
				} else if err := g.Node(fmt.Sprintf("m%d", i), "ElementWiseMultiply", nil, []*Tensor{prev, y}, []*Tensor{o}); err != nil {
					t.Fatal(err)
				}
				prev, out = o, o
			}
			if err := g.Finalize(); err != nil {
				t.Fatal(err)
			}
			ins, outs := []Tensor{*x, *y}, []Tensor{*out}
			ins[0].SetBuffer(make([]byte, 2*n))
			ins[1].SetBuffer(make([]byte, 2*n))
			outs[0].SetBuffer(make([]byte, 2*n))
			if err := g.Execute(ins, outs); err != nil {
				t.Fatal(err)
			}
			start := time.Now()
			for range 20 {
				if err := g.Execute(ins, outs); err != nil {
					t.Fatal(err)
				}
			}
			per := time.Since(start) / 20
			t.Logf("%-18v %d multiplies of %.1f MB: %v a call, %v an op, %.1f GB/s", dims, L, float64(2*n)/1e6, per, per/L, float64(3*2*n*L)/per.Seconds()/1e9)
		})
	}
}
