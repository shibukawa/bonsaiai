//go:build arm64

package qnn

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"
)

// TestA16Weights times L FullyConnected layers (K → N, N → K, ...) whose activations are 16 bit
// integers (UFIXED_POINT_16, one scale a tensor) and weights int8 or int4 a scale a row: the
// HTP's integer path, against fp16 activations (BONSAIAI_TEST_NPU; QV_KN, QV_OPT, QV_PERF).
func TestA16Weights(t *testing.T) {
	b := npu(t)
	const L, runs = 8, 20
	K, N := 4096, 4096
	if v := os.Getenv("QV_KN"); v != "" {
		fmt.Sscanf(v, "%dx%d", &K, &N)
	}
	opt, _ := strconv.Atoi(os.Getenv("QV_OPT"))
	if p := os.Getenv("QV_PERF"); p != "" {
		if err := b.SetPerf(Perf(p)); err != nil {
			t.Fatal(err)
		}
	}
	const actRange = 16.0 // activations in [-16, 16)
	u16 := func() *BlockQuant {
		return &BlockQuant{Encoding: EncodingScaleOffset, Scales: []float32{2 * actRange / 65536}, Offset: -32768}
	}
	ms := []int{1, 8}
	if v := os.Getenv("QV_ROWS"); v != "" {
		ms = nil
		for _, f := range strings.Split(v, ",") {
			n, _ := strconv.Atoi(f)
			ms = append(ms, n)
		}
	}
	for _, M := range ms {
		for _, wf := range []struct {
			name  string
			bits  uint32
			dtype uint32
			uns   bool
			enc   uint32
		}{
			{"a16w8", 8, DataTypeSFixed8, false, EncodingAxis},
			{"a16w8u", 8, DataTypeUFixed8, true, EncodingAxis},
			{"a16w4", 4, DataTypeSFixed8, false, EncodingBwAxis},
		} {
			if os.Getenv("QV_ONLY") != "" && os.Getenv("QV_ONLY") != wf.name {
				continue
			}
			t.Run(fmt.Sprintf("%s/M%d", wf.name, M), func(t *testing.T) {
				rng := rand.New(rand.NewPCG(7, 8))
				x := make([]float32, M*K)
				for i := range x {
					x[i] = float32(rng.NormFloat64())
				}
				x = fromF16(f16(x))
				ctx, err := b.NewContext()
				if err != nil {
					t.Fatal(err)
				}
				defer ctx.Close()
				cfgs := []HTPGraphConfig{fp16Config()}
				if opt != 0 {
					c := HTPGraphConfig{Option: HTPGraphOptimization}
					c.U[0] = 3 | uint64(math.Float32bits(float32(opt)))<<32
					cfgs = append(cfgs, c)
				}
				g, err := ctx.NewGraph("chain", cfgs...)
				if err != nil {
					t.Fatal(err)
				}
				in, err := g.Tensor(TensorSpec{Name: "x", Type: TensorAppWrite, DataType: DataTypeFloat16, Dims: []uint32{uint32(M), uint32(K)}})
				if err != nil {
					t.Fatal(err)
				}
				xq, err := g.Tensor(TensorSpec{Name: "xq", Type: TensorNative, DataType: DataTypeUFix16, Dims: []uint32{uint32(M), uint32(K)}, Block: u16()})
				if err != nil {
					t.Fatal(err)
				}
				if err := g.Node("q", "Quantize", nil, []*Tensor{in}, []*Tensor{xq}); err != nil {
					t.Skipf("quantize: %v", err)
				}
				prev := xq
				var first []float64
				var y0 *Tensor
				for l := 0; l < L; l++ {
					kin, kout := K, N
					if l%2 == 1 {
						kin, kout = N, K
					}
					qmax := int(1)<<(wf.bits-1) - 1
					q := &BlockQuant{Encoding: wf.enc, Bits: wf.bits, Scales: make([]float32, kout)}
					// a row's sum over kin inputs of N(0,1): the output's spread stays about 1
					for i := range q.Scales {
						q.Scales[i] = float32(1.7/math.Sqrt(float64(kin))) / float32(qmax)
					}
					if wf.uns {
						q.Offset = -128
					}
					data := make([]byte, kout*kin)
					w := make([]float64, kout*kin)
					for i := range w {
						v := rng.IntN(2*qmax+1) - qmax
						if wf.uns {
							data[i] = byte(v + 128)
						} else {
							data[i] = byte(int8(v))
						}
						w[i] = float64(v) * float64(q.Scales[i/kin])
					}
					if l == 0 {
						first = make([]float64, M*kout)
						for m := 0; m < M; m++ {
							for n := 0; n < kout; n++ {
								var s float64
								for k := 0; k < kin; k++ {
									s += float64(x[m*K+k]) * w[n*kin+k]
								}
								first[m*kout+n] = s
							}
						}
					}
					wt, err := g.Tensor(TensorSpec{Name: fmt.Sprintf("w%d", l), Type: TensorStatic, DataType: wf.dtype, Dims: []uint32{uint32(kout), uint32(kin)}, Data: data, Block: q})
					if err != nil {
						t.Skipf("weight: %v", err)
					}
					var y *Tensor
					if os.Getenv("QV_OUTF16") != "" {
						yf, err := g.Tensor(TensorSpec{Name: fmt.Sprintf("yf%d", l), Type: TensorNative, DataType: DataTypeFloat16, Dims: []uint32{uint32(M), uint32(kout)}})
						if err != nil {
							t.Fatal(err)
						}
						if err := g.Node(fmt.Sprintf("fc%d", l), "FullyConnected", nil, []*Tensor{prev, wt}, []*Tensor{yf}); err != nil {
							t.Skipf("node: %v", err)
						}
						y, err = g.Tensor(TensorSpec{Name: fmt.Sprintf("y%d", l), Type: TensorNative, DataType: DataTypeUFix16, Dims: []uint32{uint32(M), uint32(kout)}, Block: u16()})
						if err != nil {
							t.Fatal(err)
						}
						if err := g.Node(fmt.Sprintf("q%d", l), "Quantize", nil, []*Tensor{yf}, []*Tensor{y}); err != nil {
							t.Skipf("node: %v", err)
						}
					} else {
						var err error
						y, err = g.Tensor(TensorSpec{Name: fmt.Sprintf("y%d", l), Type: TensorNative, DataType: DataTypeUFix16, Dims: []uint32{uint32(M), uint32(kout)}, Block: u16()})
						if err != nil {
							t.Fatal(err)
						}
						if err := g.Node(fmt.Sprintf("fc%d", l), "FullyConnected", nil, []*Tensor{prev, wt}, []*Tensor{y}); err != nil {
							t.Skipf("node: %v", err)
						}
					}
					if l == 0 {
						y0 = y
					}
					prev = y
				}
				out, _ := g.Tensor(TensorSpec{Name: "out", Type: TensorAppRead, DataType: DataTypeFloat16, Dims: []uint32{uint32(M), uint32(K)}})
				out0, _ := g.Tensor(TensorSpec{Name: "out0", Type: TensorAppRead, DataType: DataTypeFloat16, Dims: []uint32{uint32(M), uint32(N)}})
				if err := g.Node("dq", "Dequantize", nil, []*Tensor{prev}, []*Tensor{out}); err != nil {
					t.Skipf("dequantize: %v", err)
				}
				if err := g.Node("dq0", "Dequantize", nil, []*Tensor{y0}, []*Tensor{out0}); err != nil {
					t.Skipf("dequantize: %v", err)
				}
				start := time.Now()
				if err := g.Finalize(); err != nil {
					t.Skipf("finalize: %v", err)
				}
				fin := time.Since(start)
				xb, yb, y0b := f16(x), make([]byte, 2*M*K), make([]byte, 2*M*N)
				ins, outs := []Tensor{*in}, []Tensor{*out, *out0}
				ins[0].SetBuffer(xb)
				outs[0].SetBuffer(yb)
				outs[1].SetBuffer(y0b)
				if err := g.Execute(ins, outs); err != nil {
					t.Fatal(err)
				}
				start = time.Now()
				for i := 0; i < runs; i++ {
					if err := g.Execute(ins, outs); err != nil {
						t.Fatal(err)
					}
				}
				per := time.Since(start) / runs
				got := fromF16(y0b)
				var num, den float64
				for i := range first {
					d := float64(got[i]) - first[i]
					num, den = num+d*d, den+first[i]*first[i]
				}
				bytes := L * K * N * int(wf.bits) / 8
				t.Logf("%-7s M%-2d %4.0f MB: %8v a run, %6.1f Gweights/s, rel err %.2g (finalize %v)", wf.name, M, float64(bytes)/1e6, per, float64(L*K*N)/per.Seconds()/1e9, math.Sqrt(num/den), fin.Round(time.Millisecond))
			})
		}
	}
}
