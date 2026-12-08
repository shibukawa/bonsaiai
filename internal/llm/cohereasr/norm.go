package cohereasr

import (
	"fmt"
	"math"
	"strconv"

	"github.com/shibukawa/bonsaiai/internal/llm/blocks"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// normScaleUsage is the norm-scale parameter of the encoder and the decoder.
const normScaleUsage = "Cohere Transcribe: how the input of each RMSNorm of the residual stream is scaled before its squares, which overflow fp16 past 256: max divides each row by its largest magnitude (the stream of cohere-transcribe-2.0 reaches 6948 in its encoder, while its first blocks and the decoder's token embeddings stay under 6, which a fixed power of two would push under fp16's normals); a power of two divides by it, 1 not at all"

// NormScale parses the norm-scale parameter: 0 for max, else a power of two of 1 or more.
func NormScale(param string) (float64, error) {
	if param == "max" {
		return 0, nil
	}
	s, err := strconv.ParseFloat(param, 64)
	if err != nil || s < 1 || math.Exp2(math.Round(math.Log2(s))) != s {
		return 0, fmt.Errorf("cohereasr: norm-scale %q is neither max nor a power of two of 1 or more", param)
	}
	return s, nil
}

// residualNorm is CohereAsrV2RMSNorm of the residual stream over the last axis, weight w, its
// input scaled as NormScale says (0: by each row's largest magnitude). The norm does not depend
// on the input's scale, so neither does its result; the model's eps (2^-32) is under fp16's
// smallest subnormal and adds nothing in fp16.
func residualNorm(g *blocks.Graph, x *mlpackage.Var, name string, w []float32, eps, scale float64) *mlpackage.Var {
	if scale > 0 {
		return g.RMSNormScaled(x, name, w, eps, scale)
	}
	// blocks.MaxAbsRMSNorm's prescaling, with an epsilon of the rsqrt that stays far under the
	// smallest mean square (1/width, when one channel is the row's largest by far, as the
	// encoder's outlier channel): its 2^-14 is 1.3% of 1/1280
	const floor = float32(1.0 / 16384.0) // 2^-14, which keeps a zero row from dividing by zero
	msShape := append(append([]int{}, x.Shape[:len(x.Shape)-1]...), 1)
	abs := g.Op("abs", map[string]any{"x": x}, x.Shape...)
	top := g.Op("reduce_max", map[string]any{"x": abs, "axes": g.B.Ints(-1), "keep_dims": g.B.ScalarBool(true)}, msShape...)
	top = g.Op("add", map[string]any{"x": top, "y": g.B.ScalarF16(floor)}, msShape...)
	xs := g.Op("real_div", map[string]any{"x": x, "y": top}, x.Shape...)
	sq := g.Op("mul", map[string]any{"x": xs, "y": xs}, x.Shape...)
	ms := g.Op("reduce_mean", map[string]any{"x": sq, "axes": g.B.Ints(-1), "keep_dims": g.B.ScalarBool(true)}, msShape...)
	r := g.Op("rsqrt", map[string]any{"x": ms, "epsilon": g.B.ScalarF16(1.0 / (1 << 23))}, msShape...)
	y := g.Op("mul", map[string]any{"x": xs, "y": r}, x.Shape...)
	wshape := make([]int, len(x.Shape))
	for i := range wshape {
		wshape[i] = 1
	}
	wshape[len(wshape)-1] = len(w)
	return g.Op("mul", map[string]any{"x": y, "y": g.F16s(name, wshape, w)}, x.Shape...)
}

// headNorm is the attention's RMSNorm of each head of queries or keys (n wide). The projections
// are small (|q| under 0.5 in both checkpoints) and some heads' smaller still, whose squares
// underflow fp16 to a mean square of 0 (a NaN after rsqrt): with norm-scale max they are scaled
// by their largest magnitude as residualNorm does, else taken as they are.
func headNorm(g *blocks.Graph, x *mlpackage.Var, name string, n int, eps, scale float64) *mlpackage.Var {
	if scale == 0 {
		return residualNorm(g, x, name, g.Get(name, n), eps, 0)
	}
	return g.RMSNorm(x, name, n, eps, 1)
}
