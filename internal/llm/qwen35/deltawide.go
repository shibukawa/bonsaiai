package qwen35

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// deltaRuleWide is deltaRuleChunks for an NPU of long chunks (llm.GraphNPU.DeltaChunk: the
// Hexagon NPU's), in the form of Qualcomm AI Hub's Qwen3.5 (qai_hub_models' qwen3_5
// model_adaptations.py, BSD-3-Clause): the chunks of a call in the batch axis, (1, heads x
// chunks, c, ·), a reshape of the rows, so that what does not depend on the state is computed for
// all of them at once,
//
//	N = (K K^T) .* exp(G_t - G_j) [j < t] .* beta_t,  T = (I + N)^-1  (solveBanded)
//	Uv = T diag(beta) V,  Wk = T diag(beta Γ) K
//
// and only the state goes chunk by chunk: a chunk's U = Uv - Wk S0, its rows' Γ q S0, and the
// state after it. The rows within a chunk attend to its U in one product over every chunk. With
// chunks of 64 a prompt program of 128 rows is 2 steps of the state a layer, where
// deltaRuleChunks's chunks of 8 (the Neural Engine's) were 16 (FrogNano-4B's part of 4 layers:
// 2742 operations, 672 matmuls).
func (m *builder) deltaRuleWide(q, k, v, g, beta, state *mlpackage.Var, chunk int) (o, st *mlpackage.Var) {
	hv, s, dk, dv := q.Shape[1], q.Shape[2], q.Shape[3], v.Shape[3]
	// the largest chunk up to chunk that divides the rows (128: 64; a step of 4: 4)
	c := min(chunk, s)
	for s%c != 0 {
		c--
	}
	nb := hv * (s / c)
	mm := func(x, y *mlpackage.Var, tx, ty bool, shape ...int) *mlpackage.Var {
		return m.Op("matmul", map[string]any{"x": x, "y": y, "transpose_x": m.B.ScalarBool(tx), "transpose_y": m.B.ScalarBool(ty)}, shape...)
	}
	op := func(typ string, x, y *mlpackage.Var, shape ...int) *mlpackage.Var {
		return m.Op(typ, map[string]any{"x": x, "y": y}, shape...)
	}
	in := func(x *mlpackage.Var) *mlpackage.Var { return m.reshape(x, 1, nb, c, x.Shape[3]) }
	out := func(x *mlpackage.Var) *mlpackage.Var { return m.reshape(x, 1, hv, s, x.Shape[3]) }
	// the masks of a chunk (j < t, j <= t) and the identity
	mask := func(name string, keep func(t, j int) bool) *mlpackage.Var {
		vals := make([]float32, c*c)
		for t := range c {
			for j := range c {
				if keep(t, j) {
					vals[t*c+j] = 1
				}
			}
		}
		return m.const16(fmt.Sprintf("deltaw_%s_%d", name, c), []int{1, 1, c, c}, vals)
	}
	strict := mask("strict", func(t, j int) bool { return j < t })
	incl := mask("incl", func(t, j int) bool { return j <= t })
	kb, bb := in(k), in(beta)
	// G: the prefix sums within each chunk, a linear over the row of g (its weight incl's
	// matrix), and D_tj = G_t - G_j broadcast over the rows and the columns
	gRow := m.reshape(in(g), 1, nb, 1, c)
	gRow = m.Op("linear", map[string]any{"x": gRow, "weight": m.reshape(incl, c, c)}, 1, nb, 1, c)
	gCol := m.reshape(gRow, 1, nb, c, 1)
	d := op("minimum", op("sub", gCol, gRow, 1, nb, c, c), m.B.ScalarF16(0), 1, nb, c, c)
	e := m.Op("exp", map[string]any{"x": d}, 1, nb, c, c)
	gammaB := m.Op("exp", map[string]any{"x": gCol}, 1, nb, c, 1)
	gamma := out(gammaB)
	n := op("mul", op("mul", mm(kb, kb, false, true, 1, nb, c, c), op("mul", e, strict, 1, nb, c, c), 1, nb, c, c), bb, 1, nb, c, c)
	ei := op("mul", e, incl, 1, nb, c, c)
	t := m.solveBanded(n, c)

	uv := out(mm(t, op("mul", in(v), bb, 1, nb, c, dv), false, false, 1, nb, c, dv))
	var wk *mlpackage.Var
	if state != nil || s > c {
		wk = out(mm(t, op("mul", kb, op("mul", bb, gammaB, 1, nb, c, 1), 1, nb, c, dk), false, false, 1, nb, c, dk))
	}
	// exp(G_c - G_j) of each row j, G_c its chunk's last: the chunks' last rows of ei, (1, hv, s, 1)
	dls := m.reshape(m.slice(ei, 2, c-1, c), 1, hv, s, 1)

	// chunk by chunk: U, the rows' Γ q S0, the state after the chunk
	var us, inter []*mlpackage.Var
	first := state == nil
	for a := 0; a < s; a += c {
		b := a + c
		u := m.slice(uv, 2, a, b)
		if state != nil {
			// one product with the state a chunk, its Wk and Γ q rows stacked
			gq := op("mul", m.slice(gamma, 2, a, b), m.slice(q, 2, a, b), 1, hv, c, dk)
			both := m.Op("concat", map[string]any{"values": []*mlpackage.Var{m.slice(wk, 2, a, b), gq}, "axis": m.B.ScalarI32(2), "interleave": m.B.ScalarBool(false)}, 1, hv, 2*c, dk)
			ws := mm(both, state, false, false, 1, hv, 2*c, dv)
			u = op("sub", u, m.slice(ws, 2, 0, c), 1, hv, c, dv)
			inter = append(inter, m.slice(ws, 2, c, 2*c))
		}
		us = append(us, u)
		upd := mm(m.slice(k, 2, a, b), op("mul", u, m.slice(dls, 2, a, b), 1, hv, c, dv), true, false, 1, hv, dk, dv)
		if state == nil {
			state = upd
		} else {
			state = op("add", op("mul", state, m.slice(gamma, 2, b-1, b), 1, hv, dk, dv), upd, 1, hv, dk, dv)
		}
	}
	cat := func(xs []*mlpackage.Var, rows int) *mlpackage.Var {
		if len(xs) == 1 {
			return xs[0]
		}
		return m.Op("concat", map[string]any{"values": xs, "axis": m.B.ScalarI32(2), "interleave": m.B.ScalarBool(false)}, 1, hv, rows, dv)
	}
	qk := op("mul", mm(in(q), kb, false, true, 1, nb, c, c), ei, 1, nb, c, c)
	o = out(mm(qk, in(cat(us, s)), false, false, 1, nb, c, dv))
	if len(inter) > 0 {
		// without a state before the call the first chunk has none of S0 (Γ q S0 = 0)
		from := 0
		if first {
			from = c
		}
		x := cat(inter, s-from)
		if from > 0 {
			zero := m.const16(fmt.Sprintf("deltaw_zero_%d_%d_%d", hv, from, dv), []int{1, hv, from, dv}, make([]float32, hv*from*dv))
			x = m.Op("concat", map[string]any{"values": []*mlpackage.Var{zero, x}, "axis": m.B.ScalarI32(2), "interleave": m.B.ScalarBool(false)}, 1, hv, s, dv)
		}
		o = op("add", o, x, 1, hv, s, dv)
	}
	return o, state
}

// solveBanded is (I + N)^-1 for strictly lower triangular N (1, b, c, c), c <= 64, as Qualcomm
// AI Hub's Qwen3.5 solves it (_solve_triangular): with A = -N, a seed M0 = I + A + ... + A^4
// masked to the band t - j <= 4 (exact inside it), refined as M0 (I + E)(I + E^2)(I + E^4)(I + E^8)
// with E = I - (I + N) M0, E zero within the band, so the product holds the series up to
// distances of 64. About 11 products. Without the band's mask the doubling's powers cancel
// (they grow like binomials): FrogNano-4B's values were lost even in fp32.
func (m *builder) solveBanded(n *mlpackage.Var, c int) *mlpackage.Var {
	b := n.Shape[1]
	mm := func(x, y *mlpackage.Var) *mlpackage.Var {
		return m.Op("matmul", map[string]any{"x": x, "y": y, "transpose_x": m.B.ScalarBool(false), "transpose_y": m.B.ScalarBool(false)}, 1, b, c, c)
	}
	op := func(typ string, x, y *mlpackage.Var) *mlpackage.Var {
		return m.Op(typ, map[string]any{"x": x, "y": y}, 1, b, c, c)
	}
	const order = 4
	eyeVals, bandVals := make([]float32, c*c), make([]float32, c*c)
	for t := range c {
		eyeVals[t*c+t] = 1
		for j := range c {
			if t-j <= order {
				bandVals[t*c+j] = 1
			}
		}
	}
	eye := m.const16(fmt.Sprintf("deltaw_eye_%d", c), []int{1, 1, c, c}, eyeVals)
	band := m.const16(fmt.Sprintf("deltaw_band%d_%d", order, c), []int{1, 1, c, c}, bandVals)
	// the seed: I - N + N^2 - N^3 + N^4, masked to the band
	acc := op("sub", eye, n)
	pw := n
	for i := 2; i <= order && i < c; i++ {
		pw = mm(pw, n)
		if i%2 == 0 {
			acc = op("add", acc, pw)
		} else {
			acc = op("sub", acc, pw)
		}
	}
	m0 := op("mul", band, acc)
	if c <= order+1 {
		return m0 // N^c = 0: the seed is the inverse
	}
	e := op("sub", eye, op("add", m0, mm(n, m0))) // I - (I + N) M0
	x := m0
	for span := order + 1; span < c; span *= 2 {
		x = mm(x, op("add", eye, e))
		if span*2 < c {
			e = mm(e, e)
		}
	}
	return x
}
