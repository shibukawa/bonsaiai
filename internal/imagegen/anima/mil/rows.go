package mil

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// The DiT over a fixed number of rows, whatever the picture's size: what an NPU that cannot share
// a weight between the graphs of several sizes runs (Qualcomm's Hexagon NPU: one set of the DiT's
// programs for every size of about a megapixel, 3995 to 4096 patches, at the cost of the rows past
// a picture's patches). Its blocks and its final layer work row by row but for the
// self-attention, whose keys of those rows a mask takes out, and the positions are the RoPE's
// tables, which the host gives (RopeValues) with the rows past the patches zero.

// BlocksRows is Blocks over rows rows: inputs x (1, rows, 2048) (for the first group the patches
// (1, rows, 64), which it embeds), t and ctx as Blocks', cos and sin (1, rows, 1, 128) (the rows
// of RopeValues of the picture, zeros past its patches) and mask (1, 1, 1, rows), 0 for a patch
// and -10000 past them, added to the self-attention's scores. The self-attention scores qchunk
// queries at a time with the heads together. Output y, the residual stream after them.
func BlocksRows(rows, first, count, qchunk int) *Part {
	return part(fmt.Sprintf("dit_blocks_%d_r%d", first, rows), func(g *graph) {
		var x *mlpackage.Var
		if first == 0 {
			x = patchEmbed(g, g.Input("x", 1, rows, PatchDim))
		} else {
			x = g.Input("x", 1, rows, DitHidden)
		}
		t := g.Input("t", 1, 1, TimeDim)
		ctx := g.Input("ctx", 1, TextRows, textHidden)
		cos := g.Input("cos", 1, rows, 1, ditHeadDim)
		sin := g.Input("sin", 1, rows, 1, ditHeadDim)
		mask := g.Input("mask", 1, 1, 1, rows)
		temb := g.Slice(t, -1, 0, 3*DitHidden)
		act := g.SiLU(g.Slice(t, -1, 3*DitHidden, TimeDim))
		for i := first; i < first+count; i++ {
			x = ditBlock(g, i, x, act, temb, ctx, cos, sin, mask, qchunk, nil)
		}
		g.Output(x)
	})
}

// FinalRows is Final over rows rows.
func FinalRows(rows int) *Part { return final(fmt.Sprintf("dit_final_r%d", rows), rows) }

// RowsFor is the fewest of rows (ascending) that hold the patches of a picture of w x h, 0 when
// none does.
func RowsFor(rows []int, w, h int) int {
	gh, gw := Grid(w, h)
	for _, r := range rows {
		if r >= gh*gw {
			return r
		}
	}
	return 0
}
