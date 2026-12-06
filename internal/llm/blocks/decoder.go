package blocks

// The steps the decoders' attention and norms share (qwen3, plamo3, gemma4, lfm3). Each writes
// the operations and constants in the order the architectures wrote them themselves, so that
// moving to them left the programs byte for byte the same (their TestBuildDigests).

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// RMSNormScaled is an RMS norm over the last axis of x with x scaled down by scale before its
// squares, which overflow fp16 past 256: the scaled input is what is normalized, so the norm does
// not change (with eps scaled to match), and the weight w is used as it is (RMSNorm's inScale
// divides the weight instead, which makes small weights fp16 subnormals). A scale of 1 takes x as
// it is; a nil w multiplies by no weight (with_scale=False). The weight's constant is called name.
func (g *Graph) RMSNormScaled(x *mlpackage.Var, name string, w []float32, eps, scale float64) *mlpackage.Var {
	msShape := append(append([]int{}, x.Shape[:len(x.Shape)-1]...), 1)
	xs := x
	if scale != 1 {
		xs = g.Op("mul", map[string]any{"x": x, "y": g.B.ScalarF16(float32(1 / scale))}, x.Shape...)
	}
	sq := g.Op("mul", map[string]any{"x": xs, "y": xs}, x.Shape...)
	ms := g.Op("reduce_mean", map[string]any{"x": sq, "axes": g.B.Ints(-1), "keep_dims": g.B.ScalarBool(true)}, msShape...)
	r := g.Op("rsqrt", map[string]any{"x": ms, "epsilon": g.B.ScalarF16(float32(eps / (scale * scale)))}, msShape...)
	y := g.Op("mul", map[string]any{"x": xs, "y": r}, x.Shape...)
	if w == nil {
		return y
	}
	wshape := make([]int, len(x.Shape))
	for i := range wshape {
		wshape[i] = 1
	}
	wshape[len(wshape)-1] = len(w)
	return g.Op("mul", map[string]any{"x": y, "y": g.F16s(name, wshape, w)}, x.Shape...)
}

// SplitHeads reshapes a projection (1, rows, n*hd) to (1, rows, n, hd).
func (g *Graph) SplitHeads(x *mlpackage.Var, n, hd int) *mlpackage.Var {
	rows := x.Shape[1]
	return g.Op("reshape", map[string]any{"x": x, "shape": g.B.Ints(1, int32(rows), int32(n), int32(hd))}, 1, rows, n, hd)
}

// ToHeads transposes (1, rows, n, hd) to (1, n, rows, hd), the heads first.
func (g *Graph) ToHeads(x *mlpackage.Var) *mlpackage.Var {
	sh := x.Shape
	return g.Op("transpose", map[string]any{"x": x, "perm": g.B.Ints(0, 2, 1, 3)}, sh[0], sh[2], sh[1], sh[3])
}

// FromHeads is the attention's output o (1, heads, rows, hd) with the tokens first, (1, rows,
// heads*hd), as o_proj takes it.
func (g *Graph) FromHeads(o *mlpackage.Var) *mlpackage.Var {
	nh, rows, hd := o.Shape[1], o.Shape[2], o.Shape[3]
	o = g.Op("transpose", map[string]any{"x": o, "perm": g.B.Ints(0, 2, 1, 3)}, 1, rows, nh, hd)
	return g.Op("reshape", map[string]any{"x": o, "shape": g.B.Ints(1, int32(rows), int32(nh*hd))}, 1, rows, nh*hd)
}

// OutputKV makes layer i's keys and values of the step's tokens the outputs kv_k_N_new and
// kv_v_N_new (llm.Cached), which the host writes into its cache.
func (g *Graph) OutputKV(i int, k, v *mlpackage.Var) {
	g.Output(k, fmt.Sprintf("kv_k_%d_new", i))
	g.Output(v, fmt.Sprintf("kv_v_%d_new", i))
}

// AppendKV outputs layer i's keys and values of the step (OutputKV) and returns them after the
// cached ones, the inputs kv_k_N and kv_v_N (1, kv heads, cache, hd) of cache positions: (1, kv
// heads, cache+rows, hd).
func (g *Graph) AppendKV(i int, k, v *mlpackage.Var, cache int) (*mlpackage.Var, *mlpackage.Var) {
	g.OutputKV(i, k, v)
	nkv, rows, hd := k.Shape[1], k.Shape[2], k.Shape[3]
	cat := func(name string, x *mlpackage.Var) *mlpackage.Var {
		in := g.Input(name, 1, nkv, cache, hd)
		return g.Op("concat", map[string]any{"values": []*mlpackage.Var{in, x}, "axis": g.B.ScalarI32(2), "interleave": g.B.ScalarBool(false)}, 1, nkv, cache+rows, hd)
	}
	k = cat(fmt.Sprintf("kv_k_%d", i), k)
	v = cat(fmt.Sprintf("kv_v_%d", i), v)
	return k, v
}
