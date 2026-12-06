//go:build arm64

package qnn

import (
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"
)

// TestLinearForms times a linear of 4096 rows from 2048 to 8192 (Anima's MLP at 1024 x 1024,
// 137 GFLOP) in fp16 as FullyConnected (rows x K), MatMul against the weight as (K, N), and a 1 x
// 1 Conv2d over (1, 64, 64, K) (BONSAIAI_TEST_NPU; QV_OPT sets the optimization level).
func TestLinearForms(t *testing.T) {
	b := npu(t)
	const R, K, N = 4096, 2048, 8192
	opt, _ := strconv.Atoi(os.Getenv("QV_OPT"))
	if p := os.Getenv("QV_PERF"); p != "" {
		b.SetPerf(Perf(p))
	}
	rng := rand.New(rand.NewPCG(8, 8))
	w := make([]float32, N*K)
	for i := range w {
		w[i] = float32(rng.NormFloat64() / math.Sqrt(K))
	}
	wt := make([]float32, K*N) // (K, N)
	for n := 0; n < N; n++ {
		for k := 0; k < K; k++ {
			wt[k*N+n] = w[n*K+k]
		}
	}
	x := make([]float32, R*K)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	cfgs := []HTPGraphConfig{fp16Config()}
	if opt != 0 {
		c := HTPGraphConfig{Option: HTPGraphOptimization}
		c.U[0] = 3 | uint64(math.Float32bits(float32(opt)))<<32
		cfgs = append(cfgs, c)
	}
	var ref []float32
	forms := []string{"fc", "matmul", "conv", "conv-w8", "conv-a16w8", "conv-a8w8"}
	if v := os.Getenv("QV_FORMS"); v != "" {
		forms = strings.Split(v, ",")
	}
	for _, form := range forms {
		t.Run(form, func(t *testing.T) {
			ctx, _ := b.NewContext()
			defer ctx.Close()
			g, err := ctx.NewGraph("g", cfgs...)
			if err != nil {
				t.Fatal(err)
			}
			xd, yd := []uint32{R, K}, []uint32{R, N}
			if strings.HasPrefix(form, "conv") {
				xd, yd = []uint32{1, 64, 64, K}, []uint32{1, 64, 64, N}
			}
			in, _ := g.Tensor(TensorSpec{Name: "x", Type: TensorAppWrite, DataType: DataTypeFloat16, Dims: xd})
			out, _ := g.Tensor(TensorSpec{Name: "y", Type: TensorAppRead, DataType: DataTypeFloat16, Dims: yd})
			// the int8 weight: a scale a column of (K, N) (an output channel)
			w8 := func() *Tensor {
				scales := make([]float32, N)
				data := make([]byte, K*N)
				for n := 0; n < N; n++ {
					var m float64
					for k := 0; k < K; k++ {
						m = math.Max(m, math.Abs(float64(wt[k*N+n])))
					}
					scales[n] = float32(m / 127)
					for k := 0; k < K; k++ {
						data[k*N+n] = byte(int8(math.Round(float64(wt[k*N+n]) / float64(scales[n]))))
					}
				}
				w, err := g.Tensor(TensorSpec{Name: "w8", Type: TensorStatic, DataType: DataTypeSFixed8, Dims: []uint32{1, 1, K, N}, Data: data,
					Block: &BlockQuant{Encoding: EncodingAxis, Bits: 8, Scales: scales, Axis: 3}})
				if err != nil {
					t.Skipf("weight: %v", err)
				}
				return w
			}
			// an activation of bits over ±r, quantized from or to fp16
			act := func(name string, dims []uint32, bits int, r float32) *Tensor {
				dt, off := uint32(DataTypeUFix16), int32(-32768)
				levels := float32(65536)
				if bits == 8 {
					dt, off, levels = DataTypeUFixed8, -128, 256
				}
				a, err := g.Tensor(TensorSpec{Name: name, Type: TensorNative, DataType: dt, Dims: dims,
					Block: &BlockQuant{Encoding: EncodingScaleOffset, Scales: []float32{2 * r / levels}, Offset: off}})
				if err != nil {
					t.Skipf("activation: %v", err)
				}
				return a
			}
			switch form {
			case "fc":
				wtn, _ := g.Tensor(TensorSpec{Name: "w", Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{N, K}, Data: f16(w)})
				err = g.Node("fc", "FullyConnected", nil, []*Tensor{in, wtn}, []*Tensor{out})
			case "matmul":
				wtn, _ := g.Tensor(TensorSpec{Name: "w", Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{K, N}, Data: f16(wt)})
				err = g.Node("mm", "MatMul", []Param{g.ParamBool("transpose_in0", false), g.ParamBool("transpose_in1", false)}, []*Tensor{in, wtn}, []*Tensor{out})
			case "conv", "conv-w8":
				var wtn *Tensor
				if form == "conv" {
					wtn, _ = g.Tensor(TensorSpec{Name: "w", Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{1, 1, K, N}, Data: f16(wt)})
				} else {
					wtn = w8()
				}
				st, _ := g.ParamU32s("stride", "st", []uint32{1, 1})
				pd, _ := g.ParamU32sShaped("pad_amount", "pd", []uint32{2, 2}, []uint32{0, 0, 0, 0})
				err = g.Node("conv", "Conv2d", []Param{st, pd}, []*Tensor{in, wtn}, []*Tensor{out})
			case "conv-a16w8", "conv-a8w8", "conv-a8w8o16":
				bits, obits := 16, 16
				if form == "conv-a8w8" {
					bits, obits = 8, 8
				}
				if form == "conv-a8w8o16" {
					bits = 8
				}
				xq := act("xq", xd, bits, 5)
				yq := act("yq", yd, obits, 6)
				st, _ := g.ParamU32s("stride", "st", []uint32{1, 1})
				pd, _ := g.ParamU32sShaped("pad_amount", "pd", []uint32{2, 2}, []uint32{0, 0, 0, 0})
				if err = g.Node("q", "Quantize", nil, []*Tensor{in}, []*Tensor{xq}); err == nil {
					if err = g.Node("conv", "Conv2d", []Param{st, pd}, []*Tensor{xq, w8()}, []*Tensor{yq}); err == nil {
						err = g.Node("dq", "Dequantize", nil, []*Tensor{yq}, []*Tensor{out})
					}
				}
			}
			if err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			if err := g.Finalize(); err != nil {
				t.Skipf("finalize: %v", err)
			}
			fin := time.Since(t0)
			xb, yb := f16(x), make([]byte, 2*R*N)
			run := func() {
				ins, outs := []Tensor{*in}, []Tensor{*out}
				ins[0].SetBuffer(xb)
				outs[0].SetBuffer(yb)
				if err := g.Execute(ins, outs); err != nil {
					t.Fatal(err)
				}
			}
			run()
			t0 = time.Now()
			for range 10 {
				run()
			}
			per := time.Since(t0) / 10
			y := fromF16(yb)
			if ref == nil {
				ref = y
			}
			var num, den float64
			for i := range y {
				d := float64(y[i] - ref[i])
				num += d * d
				den += float64(ref[i]) * float64(ref[i])
			}
			t.Logf("%-7s %v a run (%.1f TFLOP/s with the copies), finalize %v, against fc %.2g", form, per.Round(10*time.Microsecond), 2*R*K*N/per.Seconds()/1e12, fin.Round(time.Millisecond), math.Sqrt(num/den))
		})
	}
}
