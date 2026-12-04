//go:build arm64

package qnn

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

// TestDynamicExperts times K experts of a mixture of experts layer (SwiGLU, hidden H, inner I:
// LFM2-8B-A1B's 4 of 2048 x 1792) on M rows with their weights given at run time, as the host's
// choice of experts needs (no gather on the weights), against the same weights held static in the
// graph. Dynamic weights are shared memory (QnnMem_register), read in place. Variants:
// static-f16, static-i8 (int8 a scale a row, fp16 activations), dyn-f16 (fp16 weights as inputs),
// dyn-i8 (int8 inputs, one scale a tensor, fp16 activations), dyn-i8-dq (int8 inputs dequantized
// to fp16 first), dyn-a16w8 (16 bit activations × int8 inputs), gather-i8 and gather-a16w8 (every
// expert of the layer held in the graph, the chosen one picked by Gather: fp16 or 16 bit
// activations), static-a16w8 (static-i8's weights, 16 bit activations). QV_HIK=2048x1792x32
// QV_ROWS=128 times a prompt's call over every expert of a layer. Results in
// docs/design/qualcomm.md, section 4. BONSAIAI_TEST_NPU; QV_ROWS=1,16
// QV_OPT=3 QV_PERF=burst QV_ONLY=name QV_HIK=2048x1792x4.
func TestDynamicExperts(t *testing.T) {
	b := npu(t)
	H, I, K := 2048, 1792, 4
	if v := os.Getenv("QV_HIK"); v != "" {
		fmt.Sscanf(v, "%dx%dx%d", &H, &I, &K)
	}
	opt := 3
	if v := os.Getenv("QV_OPT"); v != "" {
		opt, _ = strconv.Atoi(v)
	}
	if p := os.Getenv("QV_PERF"); p != "" {
		if err := b.SetPerf(Perf(p)); err != nil {
			t.Fatal(err)
		}
	}
	ms := []int{1, 16}
	if v := os.Getenv("QV_ROWS"); v != "" {
		ms = nil
		for _, f := range strings.Split(v, ",") {
			n, _ := strconv.Atoi(f)
			ms = append(ms, n)
		}
	}
	variants := []string{"static-f16", "static-i8", "dyn-f16", "dyn-i8", "dyn-i8-dq", "dyn-a16w8"}
	if v := os.Getenv("QV_ONLY"); v != "" {
		variants = strings.Split(v, ",")
	}
	const actRange = 32.0
	u16 := func(r float32) *BlockQuant {
		return &BlockQuant{Encoding: EncodingScaleOffset, Scales: []float32{2 * r / 65536}, Offset: -32768}
	}
	for _, M := range ms {
		for _, variant := range variants {
			t.Run(fmt.Sprintf("%s/M%d", variant, M), func(t *testing.T) {
				rng := rand.New(rand.NewPCG(3, 4))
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
				g, err := ctx.NewGraph("experts", cfgs...)
				if err != nil {
					t.Fatal(err)
				}
				n := 0
				name := func(p string) string { n++; return fmt.Sprintf("%s%d", p, n) }
				ten := func(s TensorSpec) *Tensor {
					s.Name = name(s.Name)
					x, err := g.Tensor(s)
					if err != nil {
						t.Skipf("tensor %s: %v", s.Name, err)
					}
					return x
				}
				node := func(typ string, params []Param, in []*Tensor, out *Tensor) {
					if err := g.Node(name("n"), typ, params, in, []*Tensor{out}); err != nil {
						t.Skipf("%s: %v", typ, err)
					}
				}
				f16t := func(typ uint32, dims ...uint32) *Tensor {
					return ten(TensorSpec{Name: "t", Type: typ, DataType: DataTypeFloat16, Dims: dims})
				}
				m, h, i := uint32(M), uint32(H), uint32(I)
				x := f16t(TensorAppWrite, m, h)
				var ins []*Tensor
				var shared []*Shared
				var gathered []*Tensor // the experts' numbers of the gather variants
				ins = append(ins, x)
				var xq *Tensor
				if strings.HasSuffix(variant, "a16w8") {
					xq = ten(TensorSpec{Name: "xq", Type: TensorNative, DataType: DataTypeUFix16, Dims: []uint32{m, h}, Block: u16(actRange)})
					node("Quantize", nil, []*Tensor{x}, xq)
				}
				var bytes int
				weight := func(out, in uint32) *Tensor {
					switch variant {
					case "static-f16":
						v := make([]float32, out*in)
						for j := range v {
							v[j] = float32(rng.NormFloat64()) / float32(math.Sqrt(float64(in)))
						}
						bytes += 2 * len(v)
						return ten(TensorSpec{Name: "w", Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{out, in}, Data: f16(v)})
					case "static-i8", "static-a16w8":
						data := make([]byte, out*in)
						for j := range data {
							data[j] = byte(int8(rng.IntN(255) - 127))
						}
						q := &BlockQuant{Encoding: EncodingAxis, Bits: 8, Scales: make([]float32, out)}
						for j := range q.Scales {
							q.Scales[j] = 1.7 / float32(math.Sqrt(float64(in))) / 127
						}
						bytes += len(data)
						return ten(TensorSpec{Name: "w", Type: TensorStatic, DataType: DataTypeSFixed8, Dims: []uint32{out, in}, Data: data, Block: q})
					case "gather-i8", "gather-a16w8":
						// every expert of the layer held in the graph (one scale a tensor), the
						// chosen one picked with Gather by its number, an input
						const E = 32
						data := make([]byte, E*int(out*in))
						for j := range data {
							data[j] = byte(int8(rng.IntN(255) - 127))
						}
						q := &BlockQuant{Encoding: EncodingScaleOffset, Scales: []float32{1.7 / float32(math.Sqrt(float64(in))) / 127}}
						all := ten(TensorSpec{Name: "all", Type: TensorStatic, DataType: DataTypeSFixed8, Dims: []uint32{E, out, in}, Data: data, Block: q})
						idx := ten(TensorSpec{Name: "idx", Type: TensorAppWrite, DataType: DataTypeInt32, Dims: []uint32{1}})
						gathered = append(gathered, idx)
						ins = append(ins, idx)
						q2 := *q
						gw := ten(TensorSpec{Name: "g", Type: TensorNative, DataType: DataTypeSFixed8, Dims: []uint32{1, out, in}, Block: &q2})
						axis := g.param("axis", ParamScalar)
						axis.U[0] = DataTypeInt32 // axis 0
						node("Gather", []Param{axis}, []*Tensor{all, idx}, gw)
						q3 := *q
						w := ten(TensorSpec{Name: "gr", Type: TensorNative, DataType: DataTypeSFixed8, Dims: []uint32{out, in}, Block: &q3})
						node("Reshape", nil, []*Tensor{gw}, w)
						bytes += int(out * in)
						return w
					}
					dt, size := uint32(DataTypeSFixed8), 1
					var q *BlockQuant
					if variant == "dyn-f16" {
						dt, size = DataTypeFloat16, 2
					} else {
						q = &BlockQuant{Encoding: EncodingScaleOffset, Scales: []float32{1.7 / float32(math.Sqrt(float64(in))) / 127}}
					}
					w := ten(TensorSpec{Name: "w", Type: TensorAppWrite, DataType: dt, Dims: []uint32{out, in}, Block: q})
					s, err := ctx.NewShared(dt, []uint32{out, in})
					if err != nil {
						t.Fatal(err)
					}
					buf := s.Bytes()
					if size == 2 {
						v := make([]float32, out*in)
						for j := range v {
							v[j] = float32(rng.NormFloat64()) / float32(math.Sqrt(float64(in)))
						}
						copy(buf, f16(v))
					} else {
						for j := range buf {
							buf[j] = byte(int8(rng.IntN(255) - 127))
						}
					}
					bytes += len(buf)
					shared = append(shared, s)
					ins = append(ins, w)
					if variant == "dyn-i8-dq" {
						d := f16t(TensorNative, out, in)
						node("Dequantize", nil, []*Tensor{w}, d)
						return d
					}
					return w
				}
				fc := func(a *Tensor, w *Tensor, out uint32) *Tensor {
					if strings.HasSuffix(variant, "a16w8") {
						y := ten(TensorSpec{Name: "yq", Type: TensorNative, DataType: DataTypeUFix16, Dims: []uint32{m, out}, Block: u16(actRange)})
						node("FullyConnected", nil, []*Tensor{a, w}, y)
						yf := f16t(TensorNative, m, out)
						node("Dequantize", nil, []*Tensor{y}, yf)
						return yf
					}
					y := f16t(TensorNative, m, out)
					node("FullyConnected", nil, []*Tensor{a, w}, y)
					return y
				}
				slice := func(a *Tensor, lo, hi uint32) *Tensor {
					p, err := g.ParamI32s("ranges", name("r"), []uint32{2, 3}, []int32{0, int32(m), 1, int32(lo), int32(hi), 1})
					if err != nil {
						t.Fatal(err)
					}
					y := f16t(TensorNative, m, hi-lo)
					node("StridedSlice", []Param{p}, []*Tensor{a}, y)
					return y
				}
				r := f16t(TensorAppWrite, 1, uint32(K))
				ins = append(ins, r)
				var acc *Tensor
				for k := 0; k < K; k++ {
					in := x
					if xq != nil {
						in = xq
					}
					gu := fc(in, weight(2*i, h), 2*i)
					gate, up := slice(gu, 0, i), slice(gu, i, 2*i)
					sg := f16t(TensorNative, m, i)
					node("Sigmoid", nil, []*Tensor{gate}, sg)
					a := f16t(TensorNative, m, i)
					node("ElementWiseMultiply", nil, []*Tensor{gate, sg}, a)
					a2 := f16t(TensorNative, m, i)
					node("ElementWiseMultiply", nil, []*Tensor{a, up}, a2)
					if strings.HasSuffix(variant, "a16w8") {
						aq := ten(TensorSpec{Name: "aq", Type: TensorNative, DataType: DataTypeUFix16, Dims: []uint32{m, i}, Block: u16(actRange)})
						node("Quantize", nil, []*Tensor{a2}, aq)
						a2 = aq
					}
					d := fc(a2, weight(h, i), h)
					p, _ := g.ParamI32s("ranges", name("r"), []uint32{2, 3}, []int32{0, 1, 1, int32(k), int32(k + 1), 1})
					rk := f16t(TensorNative, 1, 1)
					node("StridedSlice", []Param{p}, []*Tensor{r}, rk)
					y := f16t(TensorNative, m, h)
					node("ElementWiseMultiply", nil, []*Tensor{d, rk}, y)
					if acc == nil {
						acc = y
					} else {
						s := f16t(TensorNative, m, h)
						node("ElementWiseAdd", nil, []*Tensor{acc, y}, s)
						acc = s
					}
				}
				res := f16t(TensorAppWrite, m, h)
				ins = append(ins, res)
				out := f16t(TensorAppRead, m, h)
				node("ElementWiseAdd", nil, []*Tensor{acc, res}, out)
				start := time.Now()
				if err := g.Finalize(); err != nil {
					t.Skipf("finalize: %v", err)
				}
				fin := time.Since(start)
				// inputs: client buffers for x, r and the residual, shared memory for the weights
				var execIns []Tensor
				si := 0
				for _, in := range ins {
					c := *in
					switch {
					case in == x || in == res:
						v := make([]float32, M*H)
						for j := range v {
							v[j] = float32(rng.NormFloat64())
						}
						c.SetBuffer(f16(v))
					case slices.Contains(gathered, in):
						b := make([]byte, 4)
						b[0] = byte(rng.IntN(32))
						c.SetBuffer(b)
					case in == r:
						v := make([]float32, K)
						for j := range v {
							v[j] = 1 / float32(K)
						}
						c.SetBuffer(f16(v))
					default:
						c.SetShared(shared[si])
						si++
					}
					execIns = append(execIns, c)
				}
				oc := *out
				ob := make([]byte, 2*M*H)
				oc.SetBuffer(ob)
				outs := []Tensor{oc}
				if err := g.Execute(execIns, outs); err != nil {
					t.Fatal(err)
				}
				const runs = 20
				start = time.Now()
				for range runs {
					if err := g.Execute(execIns, outs); err != nil {
						t.Fatal(err)
					}
				}
				per := time.Since(start) / runs
				nan := 0
				for _, v := range fromF16(ob) {
					if v != v {
						nan++
					}
				}
				t.Logf("%-10s M%-3d %3.0f MB of weights: %8v a call, %5.1f GB/s (finalize %v, NaN %d)", variant, M, float64(bytes)/1e6, per, float64(bytes)/per.Seconds()/1e9, fin.Round(time.Millisecond), nan)
				for _, s := range shared {
					s.Close()
				}
			})
		}
	}
}
