//go:build arm64

package qnn

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"testing"
	"time"
)

// TestMLPPaths times L layers of an MLP of LFM3-1.7B's (x [1, M, 2048] fp16; w1, w3 2048 → 7680
// and w2 7680 → 2048 int8 a scale a row; y = w2(silu(w1 x) · w3 x)) on the HTP's integer path in
// two ways: "fp16", as qnnlower builds a linear (Quantize, FullyConnected, Dequantize; the
// gate in fp16 between), and "int", the gate on 16 bit integers (Sigmoid and products of
// UFIXED_POINT_16), dequantized once at the end (QV_ROWS=128 QV_LAYERS=4).
func TestMLPPaths(t *testing.T) {
	b := npu(t)
	M := 128
	if v := os.Getenv("QV_ROWS"); v != "" {
		M, _ = strconv.Atoi(v)
	}
	L := 4
	if v := os.Getenv("QV_LAYERS"); v != "" {
		L, _ = strconv.Atoi(v)
	}
	const K, N = 2048, 7680
	u16 := func(r float32) *BlockQuant {
		return &BlockQuant{Encoding: EncodingScaleOffset, Scales: []float32{2 * r / 65536}, Offset: -32768}
	}
	u16pos := func(r float32) *BlockQuant { // [0, r)
		return &BlockQuant{Encoding: EncodingScaleOffset, Scales: []float32{r / 65536}, Offset: 0}
	}
	for _, path := range []string{"fp16", "int"} {
		t.Run(path, func(t *testing.T) {
			ctx, err := b.NewContext()
			if err != nil {
				t.Fatal(err)
			}
			defer ctx.Close()
			g, err := ctx.NewGraph("mlp", fp16Config())
			if err != nil {
				t.Fatal(err)
			}
			n := 0
			ten := func(typ, dt uint32, q *BlockQuant, dims ...uint32) *Tensor {
				n++
				x, err := g.Tensor(TensorSpec{Name: fmt.Sprintf("t%d", n), Type: typ, DataType: dt, Dims: dims, Block: q})
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			node := func(typ string, in []*Tensor, out *Tensor) {
				n++
				if err := g.Node(fmt.Sprintf("n%d", n), typ, nil, in, []*Tensor{out}); err != nil {
					t.Fatal(err)
				}
			}
			rng := rand.New(rand.NewPCG(9, 9))
			weight := func(out, in int) *Tensor {
				q := &BlockQuant{Encoding: EncodingAxis, Bits: 8, Scales: make([]float32, out)}
				for i := range q.Scales {
					q.Scales[i] = float32(1.5/math.Sqrt(float64(in))) / 127
				}
				data := make([]byte, out*in)
				for i := range data {
					data[i] = byte(int8(rng.IntN(255) - 127))
				}
				n++
				w, err := g.Tensor(TensorSpec{Name: fmt.Sprintf("w%d", n), Type: TensorStatic, DataType: DataTypeSFixed8, Dims: []uint32{uint32(out), uint32(in)}, Data: data, Block: q})
				if err != nil {
					t.Fatal(err)
				}
				return w
			}
			m, k, nn := uint32(M), uint32(K), uint32(N)
			x := ten(TensorAppWrite, DataTypeFloat16, nil, 1, m, k)
			cur := x
			for range L {
				x2 := ten(TensorNative, DataTypeFloat16, nil, m, k)
				node("Reshape", []*Tensor{cur}, x2)
				xq := ten(TensorNative, DataTypeUFix16, u16(8), m, k)
				node("Quantize", []*Tensor{x2}, xq)
				w1, w3, w2 := weight(N, K), weight(N, K), weight(K, N)
				var hq *Tensor
				switch path {
				case "fp16":
					fc := func(w *Tensor) *Tensor {
						yq := ten(TensorNative, DataTypeUFix16, u16(8), m, nn)
						node("FullyConnected", []*Tensor{xq, w}, yq)
						y := ten(TensorNative, DataTypeFloat16, nil, m, nn)
						node("Dequantize", []*Tensor{yq}, y)
						y3 := ten(TensorNative, DataTypeFloat16, nil, 1, m, nn)
						node("Reshape", []*Tensor{y}, y3)
						return y3
					}
					a, c := fc(w1), fc(w3)
					s := ten(TensorNative, DataTypeFloat16, nil, 1, m, nn)
					node("Sigmoid", []*Tensor{a}, s)
					si := ten(TensorNative, DataTypeFloat16, nil, 1, m, nn)
					node("ElementWiseMultiply", []*Tensor{a, s}, si)
					h := ten(TensorNative, DataTypeFloat16, nil, 1, m, nn)
					node("ElementWiseMultiply", []*Tensor{si, c}, h)
					h2 := ten(TensorNative, DataTypeFloat16, nil, m, nn)
					node("Reshape", []*Tensor{h}, h2)
					hq = ten(TensorNative, DataTypeUFix16, u16(16), m, nn)
					node("Quantize", []*Tensor{h2}, hq)
				case "int":
					a := ten(TensorNative, DataTypeUFix16, u16(8), m, nn)
					node("FullyConnected", []*Tensor{xq, w1}, a)
					c := ten(TensorNative, DataTypeUFix16, u16(8), m, nn)
					node("FullyConnected", []*Tensor{xq, w3}, c)
					s := ten(TensorNative, DataTypeUFix16, u16pos(1), m, nn)
					node("Sigmoid", []*Tensor{a}, s)
					si := ten(TensorNative, DataTypeUFix16, u16(8), m, nn)
					node("ElementWiseMultiply", []*Tensor{a, s}, si)
					hq = ten(TensorNative, DataTypeUFix16, u16(16), m, nn)
					node("ElementWiseMultiply", []*Tensor{si, c}, hq)
				}
				yq := ten(TensorNative, DataTypeUFix16, u16(8), m, k)
				node("FullyConnected", []*Tensor{hq, w2}, yq)
				y := ten(TensorNative, DataTypeFloat16, nil, m, k)
				node("Dequantize", []*Tensor{yq}, y)
				y3 := ten(TensorNative, DataTypeFloat16, nil, 1, m, k)
				node("Reshape", []*Tensor{y}, y3)
				cur = y3
			}
			out := ten(TensorAppRead, DataTypeFloat16, nil, 1, m, k)
			node("Reshape", []*Tensor{cur}, out)
			if err := g.Finalize(); err != nil {
				t.Fatal(err)
			}
			ins, outs := []Tensor{*x}, []Tensor{*out}
			ins[0].SetBuffer(make([]byte, 2*M*K))
			outs[0].SetBuffer(make([]byte, 2*M*K))
			if err := g.Execute(ins, outs); err != nil {
				t.Fatal(err)
			}
			start := time.Now()
			for range 10 {
				if err := g.Execute(ins, outs); err != nil {
					t.Fatal(err)
				}
			}
			per := time.Since(start) / 10
			t.Logf("%-5s %d layers of %d rows: %v a call, %v a layer", path, L, M, per, per/time.Duration(L))
		})
	}
}
