package paged

import (
	"fmt"
	"math"

	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// The two-level attention (decode.Sparse) reads a long cache in two ways: the keys of the buckets
// that weigh most exactly, and every other bucket of S keys as one summary key, their mean, with
// log S added to its score (the bucket's S keys taken as equal), whose value is their values'
// mean. The buckets to read exactly are chosen by their weight over the call's queries: the
// softmax of each query row over the summaries, summed over the rows and query heads of a kv
// head. The mass program gives that weight for one chunk of summaries, the rows' normalizers
// computed beforehand by the attention program over all of them (Merge.Norm).
//
// Its inputs are q (1, heads, tokens, head_dim) as the attention program's; k (1, kv_heads,
// chunk, head_dim), the summaries' keys; mask (1, 1, tokens, chunk), log S for the summaries
// counted and -1e4 for the others; and r (1, heads, tokens, 1), minus each row's log of its sum
// of exps over all the summaries (-1e4 for a row not counted). Its output w (1, kv_heads, 1,
// chunk) is each summary's softmax summed over the rows of its kv head.

// MassVersion is the form of the mass program of fewer than massMatmulRows rows, in its file's
// name (MassName) so that one written before it is written again (llm.AddMass). 1: the rows
// summed with reduce_sum, which keeps gpt-oss-20b's q1 on the Neural Engine.
const MassVersion = 1

// MassName is the name the mass program of tokens query rows over heads on kvHeads takes after its
// manifest's base, before its extension: ".mass", or with MassVersion (".mass1") when it has fewer
// rows than massMatmulRows, whose form changed with it.
func MassName(heads, kvHeads, tokens int) string {
	if kvHeads > 0 && heads/kvHeads*tokens < massMatmulRows {
		return fmt.Sprintf(".mass%d", MassVersion)
	}
	return ".mass"
}

// massMatmulRows is the fewest rows (query heads of a kv head times tokens) the sum over the rows
// is a matrix product with ones for: with fewer, Core AI's Neural Engine compiler takes no
// program of it and the whole program runs on the GPU (gpt-oss-20b's q1: 8 rows; 16 and more
// stay on the Neural Engine, M3, 2026-12-07), so they are summed with reduce_sum.
const massMatmulRows = 16

// BuildMass writes the mass program for tokens query rows over a chunk of summaries into b and
// returns its inputs and outputs. The form is the attention program's (Build), grouped for Heads.
func BuildMass(b *mlpackage.Builder, sh Shape, form string, tokens, chunk int) (ins, outs []mlpackage.Feature, err error) {
	nh, nkv, d := sh.Heads, sh.KVHeads, sh.HeadDim
	if form == Heads {
		form = "grouped"
	}
	if form != "grouped" {
		return nil, nil, fmt.Errorf("paged: attention form %q is not grouped or %s", form, Heads)
	}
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
	rep, s, c := nh/nkv, tokens, chunk
	input := func(name string, sh ...int) *mlpackage.Var {
		ins = append(ins, mlpackage.Feature{Name: name, DType: mlpackage.Float16, Shape: sh})
		return b.Input(name, mlpackage.Float16, sh...)
	}
	q := input("q", 1, nh, s, d)
	k := input("k", 1, nkv, c, d)
	mask := input("mask", 1, 1, s, c)
	r := input("r", 1, nh, s, 1)
	scale := b.ScalarF16(float32(1 / math.Sqrt(float64(d))))
	if sh.Scale != 0 {
		scale = b.ScalarF16(float32(sh.Scale))
	}
	var sc *mlpackage.Var
	if form == "grouped" && rep > 1 {
		sc = reshape(matmul(reshape(q, 1, nkv, rep*s, d), k, true, 1, nkv, rep*s, c), 1, nh, s, c)
	} else { // a query head a kv head
		sc = matmul(q, k, true, 1, nh, s, c)
	}
	sc = op("add", map[string]any{"x": op("mul", map[string]any{"x": sc, "y": scale}, 1, nh, s, c), "y": mask}, 1, nh, s, c)
	e := op("exp", map[string]any{"x": op("add", map[string]any{"x": sc, "y": r}, 1, nh, s, c)}, 1, nh, s, c)
	var w *mlpackage.Var
	if rep*s < massMatmulRows {
		w = op("reduce_sum", map[string]any{"x": reshape(e, 1, nkv, rep*s, c), "axes": b.Ints(2), "keep_dims": b.ScalarBool(true)}, 1, nkv, 1, c)
	} else {
		ones := make([]float32, rep*s)
		for i := range ones {
			ones[i] = 1
		}
		// the sum over the rows is a matrix product with ones, as the attention program's sum of exps,
		// the ones on the right (e transposed times a column): with them on the left, the M1 could not
		// finish coreai-build's h13g program ("Kernel evaluation failed" on the ones, failedToSpecialize;
		// the same speed either way on the device, 2026-11-26)
		one, err := b.F16s("ones", []int{rep * s, 1}, ones)
		if err != nil {
			return nil, nil, err
		}
		w = reshape(op("matmul", map[string]any{"x": reshape(e, 1, nkv, rep*s, c), "y": one, "transpose_x": b.ScalarBool(true), "transpose_y": b.ScalarBool(false)}, 1, nkv, c, 1), 1, nkv, 1, c)
	}
	out := b.NamedOp("identity", "w", map[string]any{"x": w}, mlpackage.Float16, w.Shape...)
	outs = append(outs, mlpackage.Feature{Name: out.Name, DType: mlpackage.Float16, Shape: out.Shape})
	return ins, outs, nil
}

// WriteMass writes the mass program as the package at path.
func WriteMass(path string, sh Shape, form string, tokens, chunk int, description string) (ins, outs []mlpackage.Feature, err error) {
	pkg, err := mlpackage.Create(path)
	if err != nil {
		return nil, nil, err
	}
	pkg.Description = description
	b := mlpackage.NewBuilder("CoreML8", pkg.Blobs)
	if ins, outs, err = BuildMass(b, sh, form, tokens, chunk); err != nil {
		return nil, nil, err
	}
	var vars []*mlpackage.Var
	for _, f := range outs {
		vars = append(vars, &mlpackage.Var{Name: f.Name})
	}
	return ins, outs, pkg.Finish(b.Finish(vars...), 9, ins, outs)
}
