package nemotronh

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// buildRouted is blocks.BuildRouted for Nemotron-H, whose layers are a block each: a part that
// starts with an MoE layer's experts goes on through the Mamba layers after it (every layer of the
// other models has experts, so their parts there are one layer), and a part may start at an
// attention layer without experts the host attended for. A copy rather than a change of
// internal/llm/blocks, which every model's recipe hashes (model-recipes.yaml's code).
func buildRouted(m *builder, first, afterAttn bool, seq, hidden, numLayers, vocab int, head string) (ins, outs []mlpackage.Feature, err error) {
	g := m.GraphRef()
	opts := g.Opts
	start, end := opts.Start, opts.Start+opts.Layers
	err = blocks.Run(func() {
		x := g.B.Input("x", mlpackage.Float16, 1, seq, hidden)
		h := x
		var y *mlpackage.Var
		switch {
		case opts.Layers == llm.SharedExpert:
			f := g.Input(fmt.Sprintf("moe_x_%d", start), 1, seq, hidden)
			y = g.IdentityY(g.Op("add", map[string]any{"x": h, "y": m.SharedExpert(start, f)}, h.Shape...))
		case first:
			y = g.IdentityY(m.MoEHead(0, m.Mixer(0, h)))
		case afterAttn:
			h = g.Op("add", map[string]any{"x": m.AfterAttention(start), "y": h}, h.Shape...)
			y = g.IdentityY(m.MoEHead(start, h))
		default:
			i := start
			if m.IsRouted(start) {
				// the layer's experts' output, then the layers without experts after it
				h = g.Op("add", map[string]any{"x": h, "y": g.Input(fmt.Sprintf("moe_o_%d", start), 1, seq, hidden)}, h.Shape...)
				i++
			} else if start > 0 && m.IsPaged(start) {
				// an attention layer (no experts) the host attended for: its output projection
				h = g.Op("add", map[string]any{"x": m.AfterAttention(start), "y": h}, h.Shape...)
				h = m.DenseFFN(start, h)
				i++
			}
			for ; i < end; i++ {
				if m.IsRouted(i) || m.IsPaged(i) {
					g.Fail("layer %d's experts or attention are inside the part of layers %d to %d: a part ends where they begin (llm.PlanRouted)", i, start, end-1)
				}
				h = m.DenseFFN(i, m.Mixer(i, h))
			}
			switch {
			case end < numLayers && m.IsPaged(end):
				m.BeforeAttention(end, h)
				y = g.IdentityY(h)
			case end < numLayers:
				if !m.IsRouted(end) {
					g.Fail("the part of layers %d to %d ends at a dense layer", start, end-1)
				}
				y = g.IdentityY(m.MoEHead(end, m.Mixer(end, h)))
			case opts.NoHead:
				y = g.IdentityY(h)
			default:
				if opts.LastRow {
					h = g.LastRow(h, g.Input("last", 1, 1, seq))
				}
				h = m.FinalNorm(h)
				if opts.Hidden {
					y = g.IdentityY(h)
				} else {
					y = g.Linear(h, head, "y", vocab)
				}
			}
		}
		ins, outs = g.Features(x, y)
	})
	return ins, outs, err
}
