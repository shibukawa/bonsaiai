//go:build arm64

package qnn

import (
	"fmt"
	"os"
	"strings"
	"testing"
	"time"
)

// TestAttentionParts times pieces of a grouped attention on the HTP (fp16; 4 kv heads of 128,
// 4 query heads each, R rows over C keys: QV_RC=128x8192), to find what its time goes to:
// the two matrix products alone, with Softmax between, and with the scores' elementwise passes
// (mask, max, subtract, exp, sum) as the paged program has them. QV_SPLIT=N splits the keys into
// N blocks, each attended alone.
func TestAttentionParts(t *testing.T) {
	b := npu(t)
	R, C := 128, 8192
	if v := os.Getenv("QV_RC"); v != "" {
		fmt.Sscanf(v, "%dx%d", &R, &C)
	}
	if p := os.Getenv("QV_PERF"); p != "" {
		if err := b.SetPerf(Perf(p)); err != nil {
			t.Fatal(err)
		}
	}
	const kv, rep, d = 4, 4, 128
	rows := rep * R
	variants := []string{"matmuls", "softmax", "elementwise"}
	if v := os.Getenv("QV_ONLY"); v != "" {
		variants = strings.Split(v, ",")
	}
	for _, variant := range variants {
		t.Run(variant, func(t *testing.T) {
			ctx, err := b.NewContext()
			if err != nil {
				t.Fatal(err)
			}
			defer ctx.Close()
			g, err := ctx.NewGraph("a", fp16Config())
			if err != nil {
				t.Fatal(err)
			}
			n := 0
			var ins, outs []Tensor
			ten := func(typ uint32, dims ...uint32) *Tensor {
				n++
				x, err := g.Tensor(TensorSpec{Name: fmt.Sprintf("t%d", n), Type: typ, DataType: DataTypeFloat16, Dims: dims})
				if err != nil {
					t.Fatal(err)
				}
				size := 2
				for _, d := range dims {
					size *= int(d)
				}
				c := *x
				c.SetBuffer(make([]byte, size))
				switch typ {
				case TensorAppWrite:
					ins = append(ins, c)
				case TensorAppRead:
					outs = append(outs, c)
				}
				return x
			}
			node := func(typ string, params []Param, in []*Tensor, out *Tensor) {
				n++
				if err := g.Node(fmt.Sprintf("n%d", n), typ, params, in, []*Tensor{out}); err != nil {
					t.Fatal(err)
				}
			}
			axes := func() Param {
				n++
				p, err := g.ParamU32s("axes", fmt.Sprintf("axes%d", n), []uint32{3})
				if err != nil {
					t.Fatal(err)
				}
				return p
			}
			S, rw, cc := uint32(rows), uint32(rows), uint32(C)
			q := ten(TensorAppWrite, 1, kv, rw, d)
			k := ten(TensorAppWrite, 1, kv, cc, d)
			v := ten(TensorAppWrite, 1, kv, cc, d)
			s := ten(TensorNative, 1, kv, S, cc)
			node("MatMul", []Param{g.ParamBool("transpose_in0", false), g.ParamBool("transpose_in1", true)}, []*Tensor{q, k}, s)
			p := s
			switch variant {
			case "softmax":
				p = ten(TensorNative, 1, kv, S, cc)
				node("Softmax", []Param{g.ParamU32("axis", 3), g.ParamF32("beta", 1)}, []*Tensor{s}, p)
			case "sink-slice", "sink-concat", "sink-vpad":
				// the heads' sinks as 32 columns beside the scores (paged.BuildSingleSink): the
				// concat alone, then the softmax and a slice back to the keys, or the values
				// padded with 32 rows of zeros in place of the slice
				const w = 32
				sk := ten(TensorAppWrite, 1, kv, S, w)
				sc := ten(TensorNative, 1, kv, S, cc+w)
				n++
				node("Concat", []Param{g.ParamU32("axis", 3)}, []*Tensor{s, sk}, sc)
				pw := ten(TensorNative, 1, kv, S, cc+w)
				node("Softmax", []Param{g.ParamU32("axis", 3), g.ParamF32("beta", 1)}, []*Tensor{sc}, pw)
				switch variant {
				case "sink-concat":
					p = s
				case "sink-slice":
					n++
					rg, _ := g.ParamI32s("ranges", fmt.Sprintf("r%d", n), []uint32{4, 3}, []int32{0, 1, 1, 0, kv, 1, 0, int32(S), 1, 0, int32(cc), 1})
					p = ten(TensorNative, 1, kv, S, cc)
					node("StridedSlice", []Param{rg}, []*Tensor{pw}, p)
				case "sink-vpad":
					vz := ten(TensorAppWrite, 1, kv, w, d)
					vp := ten(TensorNative, 1, kv, cc+w, d)
					node("Concat", []Param{g.ParamU32("axis", 2)}, []*Tensor{v, vz}, vp)
					o := ten(TensorAppRead, 1, kv, S, d)
					node("MatMul", []Param{g.ParamBool("transpose_in0", false), g.ParamBool("transpose_in1", false)}, []*Tensor{pw, vp}, o)
					p = nil
				}
			case "masksoftmax", "masksoftmax-add":
				// the mask with the softmax: QNN's MaskedSoftmax (LLMs'), or the add then Softmax
				mask := ten(TensorAppWrite, 1, 1, S, cc)
				p = ten(TensorNative, 1, kv, S, cc)
				if variant == "masksoftmax" {
					node("MaskedSoftmax", nil, []*Tensor{s, mask}, p)
				} else {
					s2 := ten(TensorNative, 1, kv, S, cc)
					node("ElementWiseAdd", nil, []*Tensor{s, mask}, s2)
					node("Softmax", []Param{g.ParamU32("axis", 3), g.ParamF32("beta", 1)}, []*Tensor{s2}, p)
				}
			case "logsoftmax":
				// mask, LogSoftmax, exp for the weights; lse from the first key: s0 - logp0
				mask := ten(TensorAppWrite, 1, 1, S, cc)
				s2 := ten(TensorNative, 1, kv, S, cc)
				node("ElementWiseAdd", nil, []*Tensor{s, mask}, s2)
				lp := ten(TensorNative, 1, kv, S, cc)
				node("LogSoftmax", []Param{g.ParamU32("axis", 3), g.ParamF32("beta", 1)}, []*Tensor{s2}, lp)
				p = ten(TensorNative, 1, kv, S, cc)
				node("ElementWiseExp", nil, []*Tensor{lp}, p)
				n++
				rg, _ := g.ParamI32s("ranges", fmt.Sprintf("r%d", n), []uint32{4, 3}, []int32{0, 1, 1, 0, kv, 1, 0, int32(S), 1, 0, 1, 1})
				s0 := ten(TensorNative, 1, kv, S, 1)
				node("StridedSlice", []Param{rg}, []*Tensor{s2}, s0)
				n++
				rg2, _ := g.ParamI32s("ranges", fmt.Sprintf("r%d", n), []uint32{4, 3}, []int32{0, 1, 1, 0, kv, 1, 0, int32(S), 1, 0, 1, 1})
				l0 := ten(TensorNative, 1, kv, S, 1)
				node("StridedSlice", []Param{rg2}, []*Tensor{lp}, l0)
				lse := ten(TensorAppRead, 1, kv, S, 1)
				node("ElementWiseSubtract", nil, []*Tensor{s0, l0}, lse)
			case "softmax-max":
				// softmax and the max of the scores, l from the largest weight (1/l)
				p = ten(TensorNative, 1, kv, S, cc)
				node("Softmax", []Param{g.ParamU32("axis", 3), g.ParamF32("beta", 1)}, []*Tensor{s}, p)
				m := ten(TensorAppRead, 1, kv, S, 1)
				node("ReduceMax", []Param{axes(), g.ParamBool("keep_dims", true)}, []*Tensor{s}, m)
				pm := ten(TensorAppRead, 1, kv, S, 1)
				node("ReduceMax", []Param{axes(), g.ParamBool("keep_dims", true)}, []*Tensor{p}, pm)
			case "max2":
				// the max in two stages over blocks of 64 keys, and Softmax
				r1 := ten(TensorNative, 1, kv*S, cc/64, 64)
				node("Reshape", nil, []*Tensor{s}, r1)
				m1 := ten(TensorNative, 1, kv*S, cc/64, 1)
				node("ReduceMax", []Param{axes(), g.ParamBool("keep_dims", true)}, []*Tensor{r1}, m1)
				m2 := ten(TensorNative, 1, kv*S, cc/64)
				node("Reshape", nil, []*Tensor{m1}, m2)
				m := ten(TensorAppRead, 1, kv*S, 1)
				n++
				ax2, _ := g.ParamU32s("axes", fmt.Sprintf("axes%d", n), []uint32{2})
				node("ReduceMax", []Param{ax2, g.ParamBool("keep_dims", true)}, []*Tensor{m2}, m)
				p = ten(TensorNative, 1, kv, S, cc)
				node("Softmax", []Param{g.ParamU32("axis", 3), g.ParamF32("beta", 1)}, []*Tensor{s}, p)
			case "maxT":
				// the max over the keys with the rows as channels: transpose then ReduceMax
				st := ten(TensorNative, 1, kv, cc, S)
				n++
				perm, _ := g.ParamU32s("perm", fmt.Sprintf("perm%d", n), []uint32{0, 1, 3, 2})
				node("Transpose", []Param{perm}, []*Tensor{s}, st)
				m := ten(TensorAppRead, 1, kv, 1, S)
				n++
				ax2, _ := g.ParamU32s("axes", fmt.Sprintf("axes%d", n), []uint32{2})
				node("ReduceMax", []Param{ax2, g.ParamBool("keep_dims", true)}, []*Tensor{st}, m)
				p = ten(TensorNative, 1, kv, S, cc)
				node("Softmax", []Param{g.ParamU32("axis", 3), g.ParamF32("beta", 1)}, []*Tensor{s}, p)
			case "lse":
				// Softmax, and log-sum-exp from it: Σ p·s − Σ p·log p, the sums as products
				// with ones
				p = ten(TensorNative, 1, kv, S, cc)
				node("Softmax", []Param{g.ParamU32("axis", 3), g.ParamF32("beta", 1)}, []*Tensor{s}, p)
				ps := ten(TensorNative, 1, kv, S, cc)
				node("ElementWiseMultiply", nil, []*Tensor{p, s}, ps)
				lp := ten(TensorNative, 1, kv, S, cc)
				node("ElementWiseLog", nil, []*Tensor{p}, lp)
				plp := ten(TensorNative, 1, kv, S, cc)
				node("ElementWiseMultiply", nil, []*Tensor{p, lp}, plp)
				diff := ten(TensorNative, 1, kv, S, cc)
				node("ElementWiseSubtract", nil, []*Tensor{ps, plp}, diff)
				ones := make([]byte, 2*C)
				for i := 0; i < C; i++ {
					ones[2*i], ones[2*i+1] = 0x00, 0x3c
				}
				n++
				one, err := g.Tensor(TensorSpec{Name: fmt.Sprintf("ones%d", n), Type: TensorStatic, DataType: DataTypeFloat16, Dims: []uint32{cc, 1}, Data: ones})
				if err != nil {
					t.Fatal(err)
				}
				lse := ten(TensorAppRead, 1, kv, S, 1)
				node("MatMul", []Param{g.ParamBool("transpose_in0", false), g.ParamBool("transpose_in1", false)}, []*Tensor{diff, one}, lse)
			case "elementwise":
				mask := ten(TensorAppWrite, 1, 1, S, cc)
				s2 := ten(TensorNative, 1, kv, S, cc)
				node("ElementWiseAdd", nil, []*Tensor{s, mask}, s2)
				m := ten(TensorAppRead, 1, kv, S, 1)
				node("ReduceMax", []Param{axes(), g.ParamBool("keep_dims", true)}, []*Tensor{s2}, m)
				s3 := ten(TensorNative, 1, kv, S, cc)
				node("ElementWiseSubtract", nil, []*Tensor{s2, m}, s3)
				e := ten(TensorNative, 1, kv, S, cc)
				node("ElementWiseExp", nil, []*Tensor{s3}, e)
				l := ten(TensorAppRead, 1, kv, S, 1)
				node("ReduceSum", []Param{axes(), g.ParamBool("keep_dims", true)}, []*Tensor{e}, l)
				p = e
			}
			if p != nil {
				o := ten(TensorAppRead, 1, kv, S, d)
				node("MatMul", []Param{g.ParamBool("transpose_in0", false), g.ParamBool("transpose_in1", false)}, []*Tensor{p, v}, o)
			}
			if err := g.Finalize(); err != nil {
				t.Fatal(err)
			}
			if err := g.Execute(ins, outs); err != nil {
				t.Fatal(err)
			}
			start := time.Now()
			for range 10 {
				if err := g.Execute(ins, outs); err != nil {
					t.Fatal(err)
				}
			}
			t.Logf("%-12s %d rows over %d keys: %v a call", variant, R, C, time.Since(start)/10)
		})
	}
}
