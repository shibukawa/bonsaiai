//go:build arm64

package qnn

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/shibukawa/bonsaiai/internal/vecops"
)

// TestQuantVariants times a chain of L FullyConnected layers of K × K weights with M rows in
// each weight encoding (BONSAIAI_TEST_NPU; QV_ROWS=1,8 QV_OPT=3 QV_PERF=burst QV_ONLY=name).
func TestQuantVariants(t *testing.T) {
	b := npu(t)
	const L, runs = 8, 20
	K, N := 4096, 4096
	if v := os.Getenv("QV_KN"); v != "" {
		fmt.Sscanf(v, "%dx%d", &K, &N)
	}
	rowsList := []int{1, 8}
	if v := os.Getenv("QV_ROWS"); v != "" {
		rowsList = nil
		for _, s := range strings.Split(v, ",") {
			n, _ := strconv.Atoi(s)
			rowsList = append(rowsList, n)
		}
	}
	opt, _ := strconv.Atoi(os.Getenv("QV_OPT"))
	if p := os.Getenv("QV_PERF"); p != "" {
		if err := b.SetPerf(Perf(p)); err != nil {
			t.Fatal(err)
		}
	}
	type variant struct {
		name      string
		enc, bits uint32 // bits 0: fp16
		dtype     uint32
		size      uint32 // block size (Block, Expansion)
		unsigned  bool   // values stored as uint8 with offset −128
		perTensor bool
		op        string
	}
	variants := []variant{
		{name: "fp16"},
		{name: "fp16 matmul", op: "MatMul"},
		{name: "q8 axis", enc: EncodingAxis, bits: 8, dtype: DataTypeSFixed8},
		{name: "q8 axis u8", enc: EncodingAxis, bits: 8, dtype: DataTypeUFixed8, unsigned: true},
		{name: "q8 axis matmul", enc: EncodingAxis, bits: 8, dtype: DataTypeSFixed8, op: "MatMul"},
		{name: "q4 bw-axis matmul", enc: EncodingBwAxis, bits: 4, dtype: DataTypeSFixed8, op: "MatMul"},
		{name: "q4 bw-axis", enc: EncodingBwAxis, bits: 4, dtype: DataTypeSFixed8},
		{name: "q4 bw-axis s4", enc: EncodingBwAxis, bits: 4, dtype: DataTypeSFixed4},
		{name: "q4 lpbq 64", enc: EncodingExpansion, bits: 4, dtype: DataTypeSFixed8, size: 64},
		{name: "q4 lpbq 64 s4", enc: EncodingExpansion, bits: 4, dtype: DataTypeSFixed4, size: 64},
		{name: "q4 lpbq 128", enc: EncodingExpansion, bits: 4, dtype: DataTypeSFixed8, size: 128},
		{name: "q8 lpbq 64", enc: EncodingExpansion, bits: 8, dtype: DataTypeSFixed8, size: 64},
	}
	only := os.Getenv("QV_ONLY")
	for _, M := range rowsList {
		for _, f := range variants {
			if only != "" && !strings.Contains(f.name, only) {
				continue
			}
			t.Run(fmt.Sprintf("%s/M%d", f.name, M), func(t *testing.T) {
				rng := rand.New(rand.NewPCG(7, 8))
				x := make([]float32, M*K)
				for i := range x {
					x[i] = float32(rng.NormFloat64())
				}
				if v := os.Getenv("QV_OUTLIER"); v != "" {
					o, _ := strconv.ParseFloat(v, 64)
					for m := 0; m < M; m++ {
						x[m*K+5] *= float32(o)
						x[m*K+77] *= float32(o)
					}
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
				prev := in
				var out, y0 *Tensor
				var first []float64
				bytes := 0
				for l := 0; l < L; l++ {
					kin, kout := K, N
					if l%2 == 1 {
						kin, kout = N, K
					}
					spec := TensorSpec{Name: fmt.Sprintf("w%d", l), Type: TensorStatic, Dims: []uint32{uint32(kout), uint32(kin)}}
					w := make([]float64, kout*kin) // [out, in]
					if f.bits == 0 {
						spec.DataType, spec.Data = DataTypeFloat16, make([]byte, 2*kout*kin)
						for i := range w {
							v := vecops.F16Value(vecops.F16Bits(float32(rng.NormFloat64()) / 64))
							w[i] = float64(v)
						}
						for o := 0; o < kout; o++ {
							for i := 0; i < kin; i++ {
								j := o*kin + i // FullyConnected: [out, in]
								if f.op == "MatMul" {
									j = i*kout + o // MatMul: [in, out]
								}
								binary.LittleEndian.PutUint16(spec.Data[2*j:], vecops.F16Bits(float32(w[o*kin+i])))
							}
						}
						bytes += 2 * kout * kin
					} else {
						qmax := int(1)<<(f.bits-1) - 1
						q := &BlockQuant{Encoding: f.enc, Bits: f.bits}
						nScales := kout
						if f.perTensor {
							nScales = 1
						}
						q.Scales = make([]float32, nScales)
						for i := range q.Scales {
							q.Scales[i] = float32(0.5+rng.Float64()) / 64 / float32(qmax)
						}
						var nb int
						if f.enc == EncodingExpansion {
							nb = kin / int(f.size)
							q.Size, q.BlockBits = f.size, 4
							q.BlockScales = make([]uint8, kout*nb)
							for i := range q.BlockScales {
								q.BlockScales[i] = uint8(1 + rng.IntN(15))
							}
							for i := range q.Scales {
								q.Scales[i] /= 8
							}
						}
						if f.unsigned {
							q.Offset = -128
						}
						spec.DataType, spec.Data, spec.Block = f.dtype, make([]byte, kout*kin), q
						if f.op == "MatMul" {
							q.Axis = 1
						}
						for i := range w {
							v := rng.IntN(2*qmax+1) - qmax
							j := i
							if f.op == "MatMul" {
								j = (i%kin)*kout + i/kin
							}
							if f.unsigned {
								spec.Data[j] = byte(v + 128)
							} else {
								spec.Data[j] = byte(int8(v))
							}
							o := i / kin
							sc := float64(q.Scales[0])
							if !f.perTensor {
								sc = float64(q.Scales[o])
							}
							if f.enc == EncodingExpansion {
								sc *= float64(q.BlockScales[o*nb+(i%kin)/int(f.size)])
							}
							w[i] = float64(v) * sc
						}
						bytes += kout * kin * int(f.bits) / 8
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
					wt, err := g.Tensor(spec)
					if err != nil {
						t.Skipf("tensor: %v", err)
					}
					typ := uint32(TensorNative)
					if l == 0 || l == L-1 {
						typ = TensorAppRead
					}
					y, err := g.Tensor(TensorSpec{Name: fmt.Sprintf("y%d", l), Type: typ, DataType: DataTypeFloat16, Dims: []uint32{uint32(M), uint32(kout)}})
					if err != nil {
						t.Fatal(err)
					}
					op := "FullyConnected"
					if f.op != "" {
						op = f.op
					}
					if err := g.Node(fmt.Sprintf("fc%d", l), op, nil, []*Tensor{prev, wt}, []*Tensor{y}); err != nil {
						t.Skipf("node: %v", err)
					}
					if l == 0 {
						y0 = y
					}
					prev, out = y, y
				}
				start := time.Now()
				if err := g.Finalize(); err != nil {
					t.Skipf("finalize: %v", err)
				}
				fin := time.Since(start)
				xb, yb, y0b := f16(x), make([]byte, 2*M*K), make([]byte, 2*M*N)
				ins, outs := []Tensor{*in}, []Tensor{*out, *y0}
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
				t.Logf("%-14s M%-2d %4.0f MB: %8v a run, %6.1f GB/s, %6.1f Gweights/s, rel err %.2g (finalize %v)", f.name, M, float64(bytes)/1e6, per, float64(bytes)/per.Seconds()/1e9, float64(L*K*N)/per.Seconds()/1e9, math.Sqrt(num/den), fin.Round(time.Millisecond))
			})
		}
	}
}
