package paged

import (
	"fmt"
	"math"

	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// SingleSinkVersion is the version of the programs BuildSingleSink writes, in their files' names.
// 3: the sink as a key of its own (the queries and keys SinkWidth wider), not columns
// concatenated to the scores.
const SingleSinkVersion = 3

// SinkWidth is the columns the queries take beside their head_dim: the head's sink, then zeros
// (head_dim 64 becomes 96, a multiple of 32 the HTP's products take).
const SinkWidth = 32

// BuildSingleSink writes the program of form Single for a model whose heads have sinks (gpt-oss: a
// logit each head's softmax takes besides the keys', which weighs no value). The sink is one more
// key: the queries are [q·scale | sink | 0...] (the input sink, (1, heads, tokens, SinkWidth): a
// row's head's sink then zeros), the keys [k | 0...] and a last one [0... | 1 | 0...], whose score
// is then the sink, its value zeros and its mask 0. The one softmax runs over the keys and the
// sink, and o is the attention with the sinks, m 0 and l 1, as Single's: the session adds no sink
// to it. The scores come out of the product c+1 wide, nothing copied over them: the sink as
// columns concatenated to the scores and sliced away after broke the HTP's fusion of the mask,
// the softmax and the product (128 rows over 2048 keys 18 ms against Single's 3.1). The grouped
// form gives the m and l the session adds a sink with, but its reduce_max costs on the Hexagon
// NPU (50.6 ms; docs/design/qualcomm.md). Apart from paged.go, which the Core AI versions hash.
func BuildSingleSink(b *mlpackage.Builder, sh Shape, tokens, chunk int) (ins, outs []mlpackage.Feature, err error) {
	nh, nkv, d := sh.Heads, sh.KVHeads, sh.HeadDim
	if tokens < 1 || chunk < 1 || nh < 1 || nkv < 1 || d < 1 || nh%nkv != 0 {
		return nil, nil, fmt.Errorf("paged: %d tokens over a chunk of %d with %d heads on %d kv heads of %d", tokens, chunk, nh, nkv, d)
	}
	op := func(typ string, in map[string]any, shape ...int) *mlpackage.Var {
		return b.Op(typ, in, mlpackage.Float16, shape...)
	}
	reshape := func(v *mlpackage.Var, sh ...int) *mlpackage.Var {
		s := make([]int32, len(sh))
		for i, n := range sh {
			s[i] = int32(n)
		}
		return op("reshape", map[string]any{"x": v, "shape": b.Ints(s...)}, sh...)
	}
	matmul := func(x, y *mlpackage.Var, ty bool, sh ...int) *mlpackage.Var {
		return op("matmul", map[string]any{"x": x, "y": y, "transpose_x": b.ScalarBool(false), "transpose_y": b.ScalarBool(ty)}, sh...)
	}
	concat := func(axis int, shape []int, xs ...*mlpackage.Var) *mlpackage.Var {
		return op("concat", map[string]any{"values": xs, "axis": b.ScalarI32(int32(axis)), "interleave": b.ScalarBool(false)}, shape...)
	}
	zeros := func(name string, shape ...int) (*mlpackage.Var, error) {
		n := 1
		for _, x := range shape {
			n *= x
		}
		return b.F16s(name, shape, make([]float32, n))
	}
	rep, s, c, w := nh/nkv, tokens, chunk, SinkWidth
	input := func(name string, sh ...int) *mlpackage.Var {
		ins = append(ins, mlpackage.Feature{Name: name, DType: mlpackage.Float16, Shape: sh})
		return b.Input(name, mlpackage.Float16, sh...)
	}
	q := input("q", 1, nh, s, d)
	k := input("k", 1, nkv, c, d)
	v := input("v", 1, nkv, c, d)
	mask := input("mask", 1, 1, s, c)
	sink := input("sink", 1, nh, s, w)
	scale := b.ScalarF16(float32(1 / math.Sqrt(float64(d))))
	if sh.Scale != 0 {
		scale = b.ScalarF16(float32(sh.Scale))
	}
	kz, err := zeros("k_pad", 1, nkv, c, w)
	if err != nil {
		return nil, nil, err
	}
	slot := make([]float32, nkv*(d+w))
	for g := range nkv {
		slot[g*(d+w)+d] = 1
	}
	ks, err := b.F16s("k_sink", []int{1, nkv, 1, d + w}, slot)
	if err != nil {
		return nil, nil, err
	}
	vz, err := zeros("v_sink", 1, nkv, 1, d)
	if err != nil {
		return nil, nil, err
	}
	mz, err := zeros("mask_sink", 1, 1, s, 1)
	if err != nil {
		return nil, nil, err
	}
	qx := concat(3, []int{1, nh, s, d + w}, op("mul", map[string]any{"x": q, "y": scale}, 1, nh, s, d), sink)
	qs := reshape(qx, 1, nkv, rep*s, d+w)
	kx := concat(2, []int{1, nkv, c + 1, d + w}, concat(3, []int{1, nkv, c, d + w}, k, kz), ks)
	vx := concat(2, []int{1, nkv, c + 1, d}, v, vz)
	mx := concat(3, []int{1, 1, s, c + 1}, mask, mz)
	sc := matmul(qs, kx, true, 1, nkv, rep*s, c+1)
	mk := mx
	if rep > 1 {
		ms := make([]*mlpackage.Var, rep)
		for i := range ms {
			ms[i] = mx
		}
		mk = concat(2, []int{1, 1, rep * s, c + 1}, ms...)
	}
	sc = op("add", map[string]any{"x": sc, "y": mk}, 1, nkv, rep*s, c+1)
	p := op("softmax", map[string]any{"x": sc, "axis": b.ScalarI32(-1)}, 1, nkv, rep*s, c+1)
	o := reshape(matmul(p, vx, false, 1, nkv, rep*s, d), 1, nh, s, d)
	rows := []int{1, nh, s, 1}
	zs, os := make([]float32, nh*s), make([]float32, nh*s)
	for i := range os {
		os[i] = 1
	}
	m, err := b.F16s("m0", rows, zs)
	if err != nil {
		return nil, nil, err
	}
	l, err := b.F16s("l1", rows, os)
	if err != nil {
		return nil, nil, err
	}
	for _, x := range []struct {
		name string
		v    *mlpackage.Var
	}{{"o", o}, {"m", m}, {"l", l}} {
		out := b.NamedOp("identity", x.name, map[string]any{"x": x.v}, mlpackage.Float16, x.v.Shape...)
		outs = append(outs, mlpackage.Feature{Name: out.Name, DType: mlpackage.Float16, Shape: out.Shape})
	}
	return ins, outs, nil
}

// WriteSingleSink writes BuildSingleSink's program as the package at path.
func WriteSingleSink(path string, sh Shape, tokens, chunk int, description string) (ins, outs []mlpackage.Feature, err error) {
	pkg, err := mlpackage.Create(path)
	if err != nil {
		return nil, nil, err
	}
	pkg.Description = description
	bl := mlpackage.NewBuilder("CoreML8", pkg.Blobs)
	if ins, outs, err = BuildSingleSink(bl, sh, tokens, chunk); err != nil {
		return nil, nil, err
	}
	var vars []*mlpackage.Var
	for _, f := range outs {
		vars = append(vars, &mlpackage.Var{Name: f.Name})
	}
	return ins, outs, pkg.Finish(bl.Finish(vars...), 9, ins, outs)
}
