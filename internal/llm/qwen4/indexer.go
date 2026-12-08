package qwen4

import (
	"fmt"
	"math"

	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// The sparse attention's indexer (Qwen4MoeTextQSAIndexer, select_compression_indices), in the
// program: past DenseContext a query attends to the tokens of the indexer_budget/compress groups
// of compress tokens its indexer scores highest among the complete ones, and to those of its own
// unfinished group (the tail). Its keys are each position's raw key, kept in a cache as the
// attention's are (kv_idx_N); a group's key is the mean of its compress raw keys, normed and
// rotated at the group's first position. A token's score is its group's: the sum over the
// indexer's heads of relu(q·k), over sqrt(head_dim).
//
// The budget's threshold is found by bisection, as the Neural Engine has no top-k and the
// programs' lowering no comparison: the tokens of a score at least θ counted with
// clip((s - θ) K + 1, 0, 1) (1 from θ on, 0 below θ - 1/K), θ halved toward the budget's
// idxRounds times; the selection is then the tokens at least 1/K under the last θ that kept the
// budget (all the complete groups when they are within it): the count takes a token within 1/K
// under θ in part, and the bisection may settle where such a part keeps the budget. Groups' scores that tie at the threshold
// are all taken, where torch.topk would take some.
//
// The keys of a step are the cache (positions 0.. of the cache's rows) and then the step's rows
// (positions pos..): the groups over them are of positions, which the host's inputs map
// (idxInputs): the cache's groups are whole rows of four, but the one the step begins in, which
// takes up to compress-1 of the cache's last rows (idx_pick) beside the step's (idx_align, the
// positions from that group's start), and the masks of the eligible tokens (complete groups) and
// of the tail are a query's by position.

// idxRounds are the bisection's halvings: fp16's 11 bits over the scores' range and more.
const idxRounds = 20

// idxSharp is K of the count's step: a score within 1/K under θ counts in part.
const idxSharp = 4096

// idxAlign is the rows of the positions from the step's first group's start: the compress-1 of
// the cache before the step and the step's q, in whole groups.
func (c *Config) idxAlign(q int) int {
	g := c.IndexerCompress
	return (q + g - 1 + g - 1) / g * g
}

// idxInputs are the indexer's inputs of a step of valid tokens from pos with q rows and a cache
// of cache positions (StepInputs; a program without a cache takes them as constants, pos 0):
//
//   - idx_pick (1, compress-1, cache): row k picks the cache's row of position base+k, base the
//     step's first group's start, where it is before pos (none without a cache)
//   - idx_align (1, A, compress-1+q): row a is position base+a: the picked row a while a < pos -
//     base, then the step's row a - (pos - base)
//   - idx_rope_cos, idx_rope_sin (1, A/compress, 1, rot): the rotary tables of those groups'
//     first positions
//   - idx_back (1, q, A): the step's row i is aligned row pos - base + i
//   - mask_idx_eligible, mask_idx_tail (1, 1, q, cache+q): 1 where a query's key is in a complete
//     group, or in its unfinished one up to itself; the keys the cache's rows then the step's
func (c *Config) idxInputs(pos, valid, q, cache int) map[string][]float32 {
	g := c.IndexerCompress
	base := pos / g * g
	r := pos - base
	a := c.idxAlign(q)
	in := map[string][]float32{}
	if cache > 0 {
		pick := make([]float32, (g-1)*cache)
		for k := range r {
			pick[k*cache+base+k] = 1
		}
		in["idx_pick"] = pick
	}
	align := make([]float32, a*(g-1+q))
	for i := range a {
		switch {
		case i < r:
			align[i*(g-1+q)+i] = 1
		case i-r < q:
			align[i*(g-1+q)+g-1+i-r] = 1
		}
	}
	in["idx_align"] = align
	groups := a / g
	rot := c.RotaryDim()
	cos, sin := make([]float32, groups*rot), make([]float32, groups*rot)
	for k := range groups {
		cs, sn := blocks.RopeValues(c.RopeInvFreq(), base+k*g, 1, rot)
		copy(cos[k*rot:], cs)
		copy(sin[k*rot:], sn)
	}
	in["idx_rope_cos"], in["idx_rope_sin"] = cos, sin
	back := make([]float32, q*a)
	for i := range q {
		if r+i < a {
			back[i*a+r+i] = 1
		}
	}
	in["idx_back"] = back
	keys := cache + q
	elig, tail := make([]float32, q*keys), make([]float32, q*keys)
	for t := range q {
		count := pos + t + 1
		for j := range keys {
			p := j
			if j >= cache {
				p = pos + j - cache
			} else if j >= pos {
				continue // not written
			}
			if p >= count {
				continue
			}
			if (p/g+1)*g <= count {
				elig[t*keys+j] = 1
			} else {
				tail[t*keys+j] = 1
			}
		}
	}
	in["mask_idx_eligible"], in["mask_idx_tail"] = elig, tail
	_ = valid
	return in
}

// idxIn is an indexer input: the program's input with a cache, else the values of a sequence from
// position 0 as a constant.
func (m *builder) idxIn(name string, shape ...int) *mlpackage.Var {
	if m.opts.Cache > 0 {
		return m.Input(name, shape...)
	}
	if m.idxConst == nil {
		m.idxConst = m.cfg.idxInputs(0, m.seq, m.seq, 0)
	}
	return m.F16s(name, shape, m.idxConst[name])
}

// indexer is layer i's indexer on the attention's input h: the attention's additive mask (1, 1,
// seq, cache+seq), 0 for the tokens chosen and the tail, -1e4 elsewhere.
func (m *builder) indexer(i int, h *mlpackage.Var) *mlpackage.Var {
	c := m.cfg
	p := c.layer(i) + "self_attn.indexer."
	s, nh, D, g, T := m.seq, c.IndexerHeads, c.IndexerHeadDim, c.IndexerCompress, m.opts.Cache
	rot := c.RotaryDim()
	A := c.idxAlign(s)
	keys := T + s
	mm := func(x, y *mlpackage.Var, tx, ty bool, shape ...int) *mlpackage.Var {
		return m.Op("matmul", map[string]any{"x": x, "y": y, "transpose_x": m.B.ScalarBool(tx), "transpose_y": m.B.ScalarBool(ty)}, shape...)
	}
	op := func(typ string, x, y any, shape ...int) *mlpackage.Var {
		return m.Op(typ, map[string]any{"x": x, "y": y}, shape...)
	}
	// rope over the first rot dimensions of the last axis of x (1, n, heads, D)
	rope := func(x, cos, sin *mlpackage.Var) *mlpackage.Var {
		if rot == D {
			return m.ApplyRope(x, cos, sin)
		}
		r := m.ApplyRope(m.slice(x, 3, 0, rot), cos, sin)
		return m.Op("concat", map[string]any{"values": []*mlpackage.Var{r, m.slice(x, 3, rot, D)}, "axis": m.B.ScalarI32(3), "interleave": m.B.ScalarBool(false)}, x.Shape...)
	}
	// group keys of x (1, n*g, D), n groups: their means normed, rotated, each repeated over its g
	// rows
	groupKeys := func(x *mlpackage.Var, n int, cos, sin *mlpackage.Var) *mlpackage.Var {
		mean := m.Op("reduce_mean", map[string]any{"x": m.reshape(x, 1, n, g, D), "axes": m.B.Ints(2), "keep_dims": m.B.ScalarBool(true)}, 1, n, 1, D)
		k := rope(m.norm(mean, p+"k_layernorm.weight"), cos, sin)
		k = m.Op("tile", map[string]any{"x": k, "reps": m.B.Ints(1, 1, int32(g), 1)}, 1, n, g, D)
		return m.reshape(k, 1, n*g, D)
	}

	qk := m.Linear(h, p+"index_qk_proj.weight", "", (nh+1)*D)
	q := m.reshape(m.slice(qk, 2, 0, nh*D), 1, s, nh, D)
	var cos, sin *mlpackage.Var
	if T > 0 {
		cos, sin = m.Input("rope_cos_full_attention", 1, s, 1, rot), m.Input("rope_sin_full_attention", 1, s, 1, rot)
	} else {
		cos, sin = m.RopeTables("full_attention", c.RopeInvFreq(), s, rot)
	}
	q = m.swap12(rope(m.norm(q, p+"q_layernorm.weight"), cos, sin)) // (1, nh, s, D)
	knew := m.reshape(m.slice(qk, 2, nh*D, (nh+1)*D), 1, s, D)

	// the step's groups: the cache's rows of the group the step begins in, then the step's
	var tail *mlpackage.Var
	var cache, pick *mlpackage.Var
	if T > 0 {
		m.Output(m.reshape(knew, 1, 1, s, D), fmt.Sprintf("kv_idx_%d_new", i))
		cache = m.reshape(m.Input(fmt.Sprintf("kv_idx_%d", i), 1, 1, T, D), 1, T, D)
		pick = m.Input("idx_pick", 1, g-1, T)
		tail = m.Op("concat", map[string]any{"values": []*mlpackage.Var{mm(pick, cache, false, false, 1, g-1, D), knew}, "axis": m.B.ScalarI32(1), "interleave": m.B.ScalarBool(false)}, 1, g-1+s, D)
	} else {
		tail = m.Op("concat", map[string]any{"values": []*mlpackage.Var{m.F16s(fmt.Sprintf("idx_zeros_%d", g-1), []int{1, g - 1, D}, make([]float32, (g-1)*D)), knew}, "axis": m.B.ScalarI32(1), "interleave": m.B.ScalarBool(false)}, 1, g-1+s, D)
	}
	aligned := mm(m.idxIn("idx_align", 1, A, g-1+s), tail, false, false, 1, A, D)
	stepKeys := groupKeys(aligned, A/g, m.idxIn("idx_rope_cos", 1, A/g, 1, rot), m.idxIn("idx_rope_sin", 1, A/g, 1, rot))
	ktok := mm(m.idxIn("idx_back", 1, s, A), stepKeys, false, false, 1, s, D)
	if T > 0 {
		// the cache's groups, their rotary tables constants of their first positions; the rows of
		// the group the step begins in replaced by its key
		n := T / g
		cs, sn := make([]float32, n*rot), make([]float32, n*rot)
		for k := range n {
			a, b := blocks.RopeValues(c.RopeInvFreq(), k*g, 1, rot)
			copy(cs[k*rot:], a)
			copy(sn[k*rot:], b)
		}
		ck := groupKeys(cache, n, m.F16s(fmt.Sprintf("idx_rope_cos_c%d", T), []int{1, n, 1, rot}, cs), m.F16s(fmt.Sprintf("idx_rope_sin_c%d", T), []int{1, n, 1, rot}, sn))
		ones := make([]float32, g-1)
		for k := range ones {
			ones[k] = 1
		}
		picked := mm(pick, m.F16s(fmt.Sprintf("idx_ones_%d", g-1), []int{1, g - 1, 1}, ones), true, false, 1, T, 1)
		keep := op("sub", m.B.ScalarF16(1), picked, 1, T, 1)
		ck = op("add", op("mul", ck, keep, 1, T, D), mm(pick, m.slice(stepKeys, 1, 0, g-1), true, false, 1, T, D), 1, T, D)
		ktok = m.Op("concat", map[string]any{"values": []*mlpackage.Var{ck, ktok}, "axis": m.B.ScalarI32(1), "interleave": m.B.ScalarBool(false)}, 1, keys, D)
	}

	// the scores (1, 1, s, keys): the heads' relu(q·k) summed, over sqrt(D)
	sc := mm(m.reshape(q, 1, 1, nh*s, D), m.reshape(ktok, 1, 1, keys, D), false, true, 1, 1, nh*s, keys)
	sc = m.reshape(m.Op("relu", map[string]any{"x": sc}, sc.Shape...), 1, nh, s, keys)
	sc = m.Op("reduce_sum", map[string]any{"x": sc, "axes": m.B.Ints(1), "keep_dims": m.B.ScalarBool(true)}, 1, 1, s, keys)
	sc = op("mul", sc, m.B.ScalarF16(float32(1/math.Sqrt(float64(D)))), 1, 1, s, keys)
	elig := m.idxIn("mask_idx_eligible", 1, 1, s, keys)
	tl := m.idxIn("mask_idx_tail", 1, 1, s, keys)
	// the tokens not eligible far below any score (the scores are at least 0)
	sc = op("add", op("mul", sc, elig, sc.Shape...), op("mul", op("sub", elig, m.B.ScalarF16(1), sc.Shape...), m.B.ScalarF16(1e4), sc.Shape...), sc.Shape...)

	at := func(theta *mlpackage.Var) *mlpackage.Var { // 1 for the scores at least theta
		d := op("mul", op("sub", sc, theta, sc.Shape...), m.B.ScalarF16(idxSharp), sc.Shape...)
		d = op("add", d, m.B.ScalarF16(1), sc.Shape...)
		return m.Op("clip", map[string]any{"x": d, "alpha": m.B.ScalarF16(0), "beta": m.B.ScalarF16(1)}, sc.Shape...)
	}
	row := []int{1, 1, s, 1}
	lo := m.F16s(fmt.Sprintf("idx_lo_%d", s), row, make([]float32, s))
	hi := m.Op("reduce_max", map[string]any{"x": sc, "axes": m.B.Ints(-1), "keep_dims": m.B.ScalarBool(true)}, row...)
	hi = op("add", hi, m.B.ScalarF16(1), row...)
	budget := float32(c.IndexerBudget)
	for range idxRounds {
		theta := op("mul", op("add", lo, hi, row...), m.B.ScalarF16(0.5), row...)
		n := m.Op("reduce_sum", map[string]any{"x": at(theta), "axes": m.B.Ints(-1), "keep_dims": m.B.ScalarBool(true)}, row...)
		// 1 when the budget is kept (the count a whole number: exact against budget - 1/2)
		kept := op("mul", op("sub", n, m.B.ScalarF16(budget-0.5), row...), m.B.ScalarF16(2), row...)
		kept = m.Op("clip", map[string]any{"x": kept, "alpha": m.B.ScalarF16(0), "beta": m.B.ScalarF16(1)}, row...)
		lo = op("add", lo, op("mul", kept, op("sub", theta, lo, row...), row...), row...)
		hi = op("add", theta, op("mul", kept, op("sub", hi, theta, row...), row...), row...)
	}
	// the selection from 1/K under lo: a token the count took in part (within 1/K under θ), which
	// the bisection may settle on, is taken whole
	sel := op("mul", at(op("sub", lo, m.B.ScalarF16(1.0/idxSharp), row...)), elig, sc.Shape...)
	keep := op("maximum", sel, tl, sc.Shape...)
	return op("mul", op("sub", keep, m.B.ScalarF16(1), sc.Shape...), m.B.ScalarF16(1e4), sc.Shape...)
}

// indexerKeys is the indexer's raw keys of the step in a program with a cache but no indexer (its
// positions within DenseContext): written to the cache all the same (kv_idx_N_new, its input
// kv_idx_N not read), so that a longer cache's program that a conversation moves to (a tier,
// decode.Session.Migrate) finds the keys of every position before it.
func (m *builder) indexerKeys(i int, h *mlpackage.Var) {
	c := m.cfg
	p := c.layer(i) + "self_attn.indexer."
	s, nh, D := m.seq, c.IndexerHeads, c.IndexerHeadDim
	m.Input(fmt.Sprintf("kv_idx_%d", i), 1, 1, m.opts.Cache, D)
	k := m.LinearRows(h, p+"index_qk_proj.weight", nh*D, (nh+1)*D)
	m.Output(m.reshape(k, 1, 1, s, D), fmt.Sprintf("kv_idx_%d_new", i))
}

// indexerQK is the indexer's queries of the step, q_layernorm'd and rotated, (1, seq, heads, dim),
// and its raw keys (1, seq, dim): what the host's indexer reads (llm.Indexed).
func (m *builder) indexerQK(i int, h *mlpackage.Var) (q, k *mlpackage.Var) {
	c := m.cfg
	p := c.layer(i) + "self_attn.indexer."
	s, nh, D := m.seq, c.IndexerHeads, c.IndexerHeadDim
	rot := c.RotaryDim()
	qk := m.Linear(h, p+"index_qk_proj.weight", "", (nh+1)*D)
	q = m.norm(m.reshape(m.slice(qk, 2, 0, nh*D), 1, s, nh, D), p+"q_layernorm.weight")
	cos, sin := m.Input("rope_cos_full_attention", 1, s, 1, rot), m.Input("rope_sin_full_attention", 1, s, 1, rot)
	if rot == D {
		q = m.ApplyRope(q, cos, sin)
	} else {
		r := m.ApplyRope(m.slice(q, 3, 0, rot), cos, sin)
		q = m.Op("concat", map[string]any{"values": []*mlpackage.Var{r, m.slice(q, 3, rot, D)}, "axis": m.B.ScalarI32(3), "interleave": m.B.ScalarBool(false)}, q.Shape...)
	}
	return q, m.slice(qk, 2, nh*D, (nh+1)*D)
}
