package mil

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// ExpertsPart is a probe of a MoE layer's routed experts on the Neural Engine (docs/design/moe.md):
// every expert's weights constants of the program in lut4 (a 16 entry table a block of 16 rows),
// a slot of rows rows an expert, each expert its own two linears (one batched matmul over every
// expert failed the M1's compiler: "Dram legalizer internal error"). Input x (Experts, rows,
// hidden): each expert's rows (the host gathers them; zeros past an expert's own); output
// (Experts, rows, hidden), each expert's output, which the host weighs and adds. gateUp is every
// expert's gate rows then its up rows (Experts x 2 inter, hidden), down every expert's (Experts x
// hidden, inter).
func ExpertsPart(l Ling, layer, rows int, gateUp, down []float32) *Part {
	return part(fmt.Sprintf("experts_%02d_r%d", layer, rows), func(g *graph) {
		E, H, I := l.Experts, l.Hidden, l.Inter
		x := g.Input("x", E, rows, H)
		var outs []*mlpackage.Var
		for e := range E {
			xe := g.Slice(x, 0, e, e+1)
			gu := g.Matrix(fmt.Sprintf("experts.%d.%d.gate_up", layer, e), gateUp[e*2*I*H:(e+1)*2*I*H], 2*I, H)
			h := g.Op("linear", map[string]any{"x": xe, "weight": gu}, 1, rows, 2*I)
			a := g.Mul(g.SiLU(g.Slice(h, 2, 0, I)), g.Slice(h, 2, I, 2*I))
			dn := g.Matrix(fmt.Sprintf("experts.%d.%d.down", layer, e), down[e*H*I:(e+1)*H*I], H, I)
			outs = append(outs, g.Op("linear", map[string]any{"x": a, "weight": dn}, 1, rows, H))
		}
		g.Output(g.Concat(0, outs...))
	})
}
