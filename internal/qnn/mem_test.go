//go:build arm64

package qnn

import (
	"math"
	"os"
	"strconv"
	"testing"
	"time"
)

// TestShared runs y = x · 2 over N fp16 values with the input and output as client buffers
// (copied in and out of each call) and as shared memory (QnnMem_register), and checks and times
// both.
func TestShared(t *testing.T) {
	b := npu(t)
	N := 4 << 20 // 8 MB of fp16
	if v := os.Getenv("QV_N"); v != "" {
		N, _ = strconv.Atoi(v)
	}
	if v := os.Getenv("QV_FLAGS"); v != "" {
		f, _ := strconv.Atoi(v)
		RPCMemFlags = uint32(f)
	}
	ctx, err := b.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	g, err := ctx.NewGraph("scale", fp16Config())
	if err != nil {
		t.Fatal(err)
	}
	dims := []uint32{1, uint32(N)}
	x, err := g.Tensor(TensorSpec{Name: "x", Type: TensorAppWrite, DataType: DataTypeFloat16, Dims: dims})
	if err != nil {
		t.Fatal(err)
	}
	two, err := g.Tensor(TensorSpec{Name: "two", Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{1, 1}, Data: f16([]float32{2})})
	if err != nil {
		t.Fatal(err)
	}
	y, err := g.Tensor(TensorSpec{Name: "y", Type: TensorAppRead, DataType: DataTypeFloat16, Dims: dims})
	if err != nil {
		t.Fatal(err)
	}
	if err := g.Node("mul", "ElementWiseMultiply", nil, []*Tensor{x, two}, []*Tensor{y}); err != nil {
		t.Fatal(err)
	}
	if err := g.Finalize(); err != nil {
		t.Fatal(err)
	}
	in := make([]float32, N)
	for i := range in {
		in[i] = float32(i%1000) / 100
	}
	check := func(name string, out []byte) {
		got := fromF16(out)
		for _, i := range []int{0, 1, 999, N / 2, N - 1} {
			if math.Abs(float64(got[i]-2*in[i])) > 0.02 {
				t.Fatalf("%s: y[%d] = %v, want %v", name, i, got[i], 2*in[i])
			}
		}
	}
	time1 := func(run func() error) time.Duration {
		if err := run(); err != nil {
			t.Fatal(err)
		}
		start := time.Now()
		for range 20 {
			if err := run(); err != nil {
				t.Fatal(err)
			}
		}
		return time.Since(start) / 20
	}
	// client buffers
	xb, yb := f16(in), make([]byte, 2*N)
	ins, outs := []Tensor{*x}, []Tensor{*y}
	ins[0].SetBuffer(xb)
	outs[0].SetBuffer(yb)
	dc := time1(func() error { return g.Execute(ins, outs) })
	check("client", yb)
	// shared memory
	xs, err := ctx.NewShared(DataTypeFloat16, dims)
	if err != nil {
		t.Fatal(err)
	}
	defer xs.Close()
	ys, err := ctx.NewShared(DataTypeFloat16, dims)
	if err != nil {
		t.Fatal(err)
	}
	defer ys.Close()
	copy(xs.Bytes(), xb)
	ins[0].SetShared(xs)
	outs[0].SetShared(ys)
	ds := time1(func() error { return g.Execute(ins, outs) })
	check("shared", ys.Bytes())
	// the host writes the input between calls: seen by the next
	in[5] = 7
	copy(xs.Bytes()[10:12], f16([]float32{7}))
	if err := g.Execute(ins, outs); err != nil {
		t.Fatal(err)
	}
	check("shared after a write", ys.Bytes())
	t.Logf("%d KB in and out: client buffers %v a call, shared memory %v", 2*N/1024, dc, ds)
}

// TestSharedInput times a graph that reads N fp16 values but uses 64 of them (StridedSlice):
// the cost of a large input alone, as a client buffer and as shared memory.
func TestSharedInput(t *testing.T) {
	b := npu(t)
	N := 4 << 20
	if v := os.Getenv("QV_N"); v != "" {
		N, _ = strconv.Atoi(v)
	}
	ctx, err := b.NewContext()
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.Close()
	g, err := ctx.NewGraph("slice", fp16Config())
	if err != nil {
		t.Fatal(err)
	}
	dims := []uint32{1, uint32(N)}
	x, _ := g.Tensor(TensorSpec{Name: "x", Type: TensorAppWrite, DataType: DataTypeFloat16, Dims: dims})
	y, _ := g.Tensor(TensorSpec{Name: "y", Type: TensorAppRead, DataType: DataTypeFloat16, Dims: []uint32{1, 64}})
	p, err := g.ParamI32s("ranges", "ranges", []uint32{2, 3}, []int32{0, 1, 1, 0, 64, 1})
	if err != nil {
		t.Fatal(err)
	}
	if err := g.Node("s", "StridedSlice", []Param{p}, []*Tensor{x}, []*Tensor{y}); err != nil {
		t.Fatal(err)
	}
	if err := g.Finalize(); err != nil {
		t.Fatal(err)
	}
	time1 := func(run func() error) time.Duration {
		run()
		start := time.Now()
		for range 20 {
			if err := run(); err != nil {
				t.Fatal(err)
			}
		}
		return time.Since(start) / 20
	}
	xb, yb := make([]byte, 2*N), make([]byte, 128)
	ins, outs := []Tensor{*x}, []Tensor{*y}
	ins[0].SetBuffer(xb)
	outs[0].SetBuffer(yb)
	dc := time1(func() error { return g.Execute(ins, outs) })
	xs, err := ctx.NewShared(DataTypeFloat16, dims)
	if err != nil {
		t.Fatal(err)
	}
	defer xs.Close()
	ins[0].SetShared(xs)
	ds := time1(func() error { return g.Execute(ins, outs) })
	t.Logf("%d KB in: client buffer %v a call, shared memory %v", 2*N/1024, dc, ds)
}
