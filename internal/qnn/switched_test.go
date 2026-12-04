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
)

// HTP graph config options of QAIRT 2.52 (QnnHtpGraph_ConfigOption_t): predication, and switched
// ops, "a set of candidate ops that share the same topology, shape, and quantization but differ
// only in their const inputs (e.g. per-expert weights) can be grouped so that only one candidate
// is selected and executed at runtime" (htp_backend.html), both a bool.
const (
	htpGraphPredication = 19
	htpGraphSwitchedOps = 23
)

// TestSwitchedExperts asks whether the HTP runs one of E experts held in the graph, picked at
// run time, at the cost of one: each expert a SwiGLU (hidden H, inner I, int8 weights a scale a
// row, fp16 activations) of the same input, their outputs chosen by ElementWiseSelect on
// ElementWiseEqual(i, e) of the expert's number i (an input), under the graph options switched
// ops and predication (QAIRT 2.52) or neither. Against one expert alone (one) and the sum of all E
// (sum: every expert read). BONSAIAI_TEST_NPU;
// QV_E=8 QV_HI=2048x1792 QV_ONLY=off,switched,predication,both QV_OPT=3.
func TestSwitchedExperts(t *testing.T) {
	b := npu(t)
	E, H, I := 8, 2048, 1792
	if v := os.Getenv("QV_E"); v != "" {
		E, _ = strconv.Atoi(v)
	}
	if v := os.Getenv("QV_HI"); v != "" {
		fmt.Sscanf(v, "%dx%d", &H, &I)
	}
	opt := 3
	if v := os.Getenv("QV_OPT"); v != "" {
		opt, _ = strconv.Atoi(v)
	}
	variants := []string{"one", "sum", "off", "switched", "predication", "both"}
	if v := os.Getenv("QV_ONLY"); v != "" {
		variants = strings.Split(v, ",")
	}
	for _, variant := range variants {
		t.Run(variant, func(t *testing.T) {
			rng := rand.New(rand.NewPCG(9, 10))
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
			if variant == "switched" || variant == "both" {
				c := HTPGraphConfig{Option: htpGraphSwitchedOps}
				c.U[0] = 1
				cfgs = append(cfgs, c)
			}
			if variant == "predication" || variant == "both" {
				c := HTPGraphConfig{Option: htpGraphPredication}
				c.U[0] = 1
				cfgs = append(cfgs, c)
			}
			g, err := ctx.NewGraph("switched", cfgs...)
			if err != nil {
				t.Skipf("graph options: %v", err)
			}
			n := 0
			name := func(p string) string { n++; return fmt.Sprintf("%s%d", p, n) }
			ten := func(s TensorSpec) *Tensor {
				s.Name = name(s.Name)
				x, err := g.Tensor(s)
				if err != nil {
					t.Fatalf("tensor %s: %v", s.Name, err)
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
			h, i := uint32(H), uint32(I)
			weight := func(out, in uint32) *Tensor {
				data := make([]byte, out*in)
				for j := range data {
					data[j] = byte(int8(rng.IntN(255) - 127))
				}
				q := &BlockQuant{Encoding: EncodingAxis, Bits: 8, Scales: make([]float32, out)}
				for j := range q.Scales {
					q.Scales[j] = 1.7 / float32(math.Sqrt(float64(in))) / 127
				}
				return ten(TensorSpec{Name: "w", Type: TensorStatic, DataType: DataTypeSFixed8, Dims: []uint32{out, in}, Data: data, Block: q})
			}
			slice := func(a *Tensor, lo, hi uint32) *Tensor {
				p, err := g.ParamI32s("ranges", name("r"), []uint32{2, 3}, []int32{0, 1, 1, int32(lo), int32(hi), 1})
				if err != nil {
					t.Fatal(err)
				}
				y := f16t(TensorNative, 1, hi-lo)
				node("StridedSlice", []Param{p}, []*Tensor{a}, y)
				return y
			}
			x := f16t(TensorAppWrite, 1, h)
			var idx *Tensor
			if variant != "one" && variant != "sum" {
				idx = ten(TensorSpec{Name: "i", Type: TensorAppWrite, DataType: DataTypeInt32, Dims: []uint32{1, 1}})
			}
			expert := func() *Tensor {
				gu := f16t(TensorNative, 1, 2*i)
				node("FullyConnected", nil, []*Tensor{x, weight(2*i, h)}, gu)
				gate, up := slice(gu, 0, i), slice(gu, i, 2*i)
				sg := f16t(TensorNative, 1, i)
				node("Sigmoid", nil, []*Tensor{gate}, sg)
				a := f16t(TensorNative, 1, i)
				node("ElementWiseMultiply", nil, []*Tensor{gate, sg}, a)
				a2 := f16t(TensorNative, 1, i)
				node("ElementWiseMultiply", nil, []*Tensor{a, up}, a2)
				d := f16t(TensorNative, 1, h)
				node("FullyConnected", nil, []*Tensor{a2, weight(h, i)}, d)
				return d
			}
			experts := E
			if variant == "one" {
				experts = 1
			}
			var acc *Tensor
			for e := 0; e < experts; e++ {
				y := expert()
				if acc == nil {
					acc = y
					continue
				}
				if variant == "sum" { // every expert read: the cost of all of them
					s := f16t(TensorNative, 1, h)
					node("ElementWiseAdd", nil, []*Tensor{acc, y}, s)
					acc = s
					continue
				}
				num := ten(TensorSpec{Name: "e", Type: TensorStatic, DataType: DataTypeInt32, Dims: []uint32{1, 1}, Data: binary.LittleEndian.AppendUint32(nil, uint32(e))})
				cond := ten(TensorSpec{Name: "c", Type: TensorNative, DataType: DataTypeBool8, Dims: []uint32{1, 1}})
				node("ElementWiseEqual", nil, []*Tensor{idx, num}, cond)
				s := f16t(TensorNative, 1, h)
				node("ElementWiseSelect", nil, []*Tensor{cond, y, acc}, s)
				acc = s
			}
			out := f16t(TensorAppRead, 1, h)
			node("ElementWiseAdd", nil, []*Tensor{acc, x}, out)
			start := time.Now()
			if err := g.Finalize(); err != nil {
				t.Skipf("finalize: %v", err)
			}
			fin := time.Since(start)
			xv := make([]float32, H)
			for j := range xv {
				xv[j] = float32(rng.NormFloat64())
			}
			xc, oc := *x, *out
			ib := make([]byte, 4)
			xc.SetBuffer(f16(xv))
			ob := make([]byte, 2*H)
			oc.SetBuffer(ob)
			ins, outs := []Tensor{xc}, []Tensor{oc}
			if idx != nil {
				ic := *idx
				ic.SetBuffer(ib)
				ins = append(ins, ic)
			}
			const runs = 20
			var first []float32
			for _, pick := range []int{0, E - 1} {
				binary.LittleEndian.PutUint32(ib, uint32(pick))
				if err := g.Execute(ins, outs); err != nil {
					t.Fatal(err)
				}
				if first == nil {
					first = fromF16(ob)
				}
			}
			same := idx != nil && fromF16(ob)[0] == first[0] && fromF16(ob)[1] == first[1]
			start = time.Now()
			for r := range runs {
				binary.LittleEndian.PutUint32(ib, uint32(r%experts))
				if err := g.Execute(ins, outs); err != nil {
					t.Fatal(err)
				}
			}
			per := time.Since(start) / runs
			bytes := experts * 3 * H * I
			t.Logf("%-11s %d experts in the graph (%.0f MB): %8v a call, an expert's %.1f MB at %.1f GB/s; experts 0 and %d gave the same output: %v (finalize %v)",
				variant, experts, float64(bytes)/1e6, per, float64(3*H*I)/1e6, float64(3*H*I)/per.Seconds()/1e9, E-1, same, fin.Round(time.Millisecond))
		})
	}
}
