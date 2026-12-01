package mil

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"

	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// VitScale divides the vision tower's residual stream in its programs: the patch embedding and
// every block's output projections carry it (in their weights and biases: the down projection's
// own output reaches 8e4 in the last blocks, past fp16), the norms do not see it. The stream
// reaches 1.05e4 from block 17 and 9.2e4 after block 31 (the fox at 672 x 672).
const VitScale = 16

// Vision is Ming's vision tower (mllm/config.json vision_config: Qwen2.5-VL's
// Qwen2_5_VisionTransformer) over one grid of patches, and linear_proj to Ling's width: an image
// of GH x GW patches of 14 pixels (two equal frames, temporal_patch_size 2), attention within
// windows of Window x Window patches but in FullAtt's blocks, 2 x 2 patches merged at the end.
type Vision struct {
	Hidden, Depth, Heads, MLP, Out int
	Patch, Temporal, Merge, Window int
	FullAtt                        []int
	GH, GW                         int
	LLM                            int // linear_proj's width (Ling's hidden)
}

// HeadDim is a head's width.
func (v Vision) HeadDim() int { return v.Hidden / v.Heads }

// Tokens is the patches; Merged the rows after the merger (Ling's image tokens).
func (v Vision) Tokens() int { return v.GH * v.GW }
func (v Vision) Merged() int { return v.Tokens() / (v.Merge * v.Merge) }

// PatchDim is a patch's values (channels x temporal x patch x patch: patch_embed's input).
func (v Vision) PatchDim() int { return 3 * v.Temporal * v.Patch * v.Patch }

// WindowTokens is a window's patches.
func (v Vision) WindowTokens() int { return v.Window * v.Window }

// ReadVision reads root/mllm/config.json's vision_config for an image of gh x gw patches.
func ReadVision(root string, gh, gw int) (Vision, error) {
	b, err := os.ReadFile(filepath.Join(root, "mllm", "config.json"))
	if err != nil {
		return Vision{}, err
	}
	var cfg struct {
		V struct {
			Type     string `json:"model_type"`
			Hidden   int    `json:"hidden_size"`
			MLP      int    `json:"intermediate_size"`
			Heads    int    `json:"num_heads"`
			Depth    int    `json:"depth"`
			Out      int    `json:"out_hidden_size"`
			Window   int    `json:"window_size"`
			FullAtt  []int  `json:"fullatt_block_indexes"`
			Act      string `json:"hidden_act"`
			Patch    int    `json:"patch_size"`
			Temporal int    `json:"temporal_patch_size"`
			Merge    int    `json:"spatial_merge_size"`
			In       int    `json:"in_chans"`
		} `json:"vision_config"`
		L struct {
			Hidden int `json:"hidden_size"`
		} `json:"llm_config"`
		MLPDepth int `json:"mlp_depth"`
	}
	if err := json.Unmarshal(b, &cfg); err != nil {
		return Vision{}, fmt.Errorf("ming: mllm/config.json: %w", err)
	}
	c := cfg.V
	v := Vision{Hidden: c.Hidden, Depth: c.Depth, Heads: c.Heads, MLP: c.MLP, Out: c.Out, Patch: c.Patch, Temporal: c.Temporal,
		Merge: c.Merge, FullAtt: c.FullAtt, GH: gh, GW: gw, LLM: cfg.L.Hidden}
	if c.Patch > 0 && c.Merge > 0 {
		v.Window = c.Window / c.Patch // in patches
	}
	switch {
	case c.Type != "qwen2_5_vit" || c.Act != "silu" || c.In != 3:
		return Vision{}, fmt.Errorf("ming: the vision tower is %s (%s, %d channels), not Qwen2.5-VL's", c.Type, c.Act, c.In)
	case cfg.MLPDepth != 2:
		return Vision{}, fmt.Errorf("ming: linear_proj of depth %d (2 supported)", cfg.MLPDepth)
	case v.Window <= 0 || gh%v.Window != 0 || gw%v.Window != 0:
		return Vision{}, fmt.Errorf("ming: %d x %d patches are not whole windows of %d", gh, gw, v.Window)
	}
	return v, nil
}

// VisionGroups splits the tower's blocks into programs of at most per each.
func VisionGroups(v Vision, per int) [][2]int {
	var out [][2]int
	for first := 0; first < v.Depth; first += per {
		out = append(out, [2]int{first, min(per, v.Depth-first)})
	}
	return out
}

// VisionPart is the tower's blocks first..first+count-1 over the patches in window order (each
// window's patches together, in Qwen2.5-VL's get_window_index order, merged 2 x 2 units
// contiguous): input x (1, Tokens, Hidden) divided by VitScale; for the first group x is the
// patches' values (1, Tokens, PatchDim), which patch_embed embeds; cos, sin (1, Tokens, 1,
// head_dim) the patches' rotary embedding (VisionRope). The last group ends with the merger and
// linear_proj, normalized: output (1, Merged, LLM), the image's rows for Ling in window order
// (the host puts them back in raster order); else the residual.
func VisionPart(v Vision, first, count int) *Part {
	return part(fmt.Sprintf("vit_%02d", first), func(g *graph) {
		N, E := v.Tokens(), v.Hidden
		var x *mlpackage.Var
		if first == 0 {
			p := g.Input("x", 1, N, v.PatchDim())
			w := g.Get("vis.vision.patch_embed.proj.weight", E, 3, v.Temporal, v.Patch, v.Patch) // (E, C, T, P, P): patch_embed's input order
			x = g.Scale(g.Op("linear", map[string]any{"x": p, "weight": g.Matrix("vis.vision.patch_embed.proj.weight", w, E, v.PatchDim())}, 1, N, E), 1.0/VitScale)
		} else {
			x = g.Input("x", 1, N, E)
		}
		cos := g.Input("cos", 1, N, 1, v.HeadDim())
		sin := g.Input("sin", 1, N, 1, v.HeadDim())
		for i := first; i < first+count; i++ {
			x = vitBlock(g, v, i, x, cos, sin)
		}
		if first+count == v.Depth {
			p := "vis.vision.merger."
			h := g.ScaledRMSNorm(x, p+"ln_q.weight", 1e-6)
			M := v.Merge * v.Merge
			h = g.Reshape(h, 1, v.Merged(), M*E)
			h = g.LinearBias(h, p+"mlp.0.weight", p+"mlp.0.bias", "", M*E)
			h = g.Activation(h, "gelu")
			h = g.LinearBias(h, p+"mlp.2.weight", p+"mlp.2.bias", "", v.Out)
			h = g.LinearBias(h, "vis.linear_proj.0.weight", "vis.linear_proj.0.bias", "", v.LLM)
			h = g.Activation(h, "gelu")
			h = g.LinearBias(h, "vis.linear_proj.2.weight", "vis.linear_proj.2.bias", "", v.LLM)
			// F.normalize: the RMS norm with every weight 1/sqrt(width)
			ones := make([]float32, v.LLM)
			for j := range ones {
				ones[j] = float32(1 / math.Sqrt(float64(v.LLM)))
			}
			x = g.RMSNormWith(g.AbsScaled(h, -1), "vis.normalize", ones, 1e-12, 1)
		}
		g.Output(x)
	})
}

// vitBlock is Qwen2_5_VLVisionBlock i: attention within windows (all the patches in FullAtt's
// blocks), then the SwiGLU MLP, both pre-normed (RMSNorm, eps 1e-6), biases on every projection.
func vitBlock(g *graph, v Vision, i int, x, cos, sin *mlpackage.Var) *mlpackage.Var {
	p := fmt.Sprintf("vis.vision.blocks.%d.", i)
	N, E, H, D := v.Tokens(), v.Hidden, v.Heads, v.HeadDim()
	h := g.ScaledRMSNorm(x, p+"norm1.weight", 1e-6)
	qkv := g.LinearBias(h, p+"attn.qkv.weight", p+"attn.qkv.bias", "", 3*E)
	part := func(j int, rope bool) *mlpackage.Var {
		y := g.Reshape(g.Slice(qkv, 2, j*E, (j+1)*E), 1, N, H, D)
		if rope {
			y = g.ApplyRope(y, cos, sin)
		}
		return y
	}
	q, k, val := part(0, true), part(1, true), part(2, false)
	scale := 1 / math.Sqrt(float64(D))
	var o *mlpackage.Var
	if slices.Contains(v.FullAtt, i) {
		t := func(y *mlpackage.Var) *mlpackage.Var { return g.Transpose(y, 0, 2, 1, 3) } // (1, H, N, D)
		o = g.Transpose(g.QChunkAttention(t(q), t(k), t(val), scale, nil, 768), 0, 2, 1, 3)
	} else {
		// (windows, W, H, D) -> (windows, H, W, D): each window's patches attend among themselves
		W := v.WindowTokens()
		nw := N / W
		t := func(y *mlpackage.Var) *mlpackage.Var { return g.Transpose(g.Reshape(y, nw, W, H, D), 0, 2, 1, 3) }
		s := g.Scale(g.MatMul(t(q), t(k), false, true), float32(scale))
		a := g.Op("softmax", map[string]any{"x": s, "axis": g.B.ScalarI32(-1)}, s.Shape...)
		o = g.Reshape(g.Transpose(g.MatMul(a, t(val), false, false), 0, 2, 1, 3), 1, N, H, D)
	}
	o = g.Reshape(o, 1, N, E)
	x = g.Add(x, scaledLinear(g, o, p+"attn.proj", E))
	h = g.ScaledRMSNorm(x, p+"norm2.weight", 1e-6)
	gt := g.SiLU(g.LinearBias(h, p+"mlp.gate_proj.weight", p+"mlp.gate_proj.bias", "", v.MLP))
	up := g.LinearBias(h, p+"mlp.up_proj.weight", p+"mlp.up_proj.bias", "", v.MLP)
	return g.Add(x, scaledLinear(g, g.Mul(gt, up), p+"mlp.down_proj", E))
}

// scaledLinear is the linear path (.weight, .bias) of x divided by VitScale, the scale in its
// weights and bias, so that its output never passes fp16.
func scaledLinear(g *graph, x *mlpackage.Var, path string, out int) *mlpackage.Var {
	b := append([]float32(nil), g.Get(path+".bias", out)...)
	for i := range b {
		b[i] /= VitScale
	}
	shape := append(append([]int(nil), x.Shape[:len(x.Shape)-1]...), 1)
	shape[len(shape)-1] = out
	return g.Add(g.LinearS(x, path+".weight", "", out, 1.0/VitScale), g.F16s(path+".bias.scaled", []int{out}, b))
}

// VisionOrder is get_window_index's order of the patches: the i-th patch of window order is
// patch out[i] of raster order (row-major over GH x GW), each merged 2 x 2 unit's four together
// (Qwen2.5-VL's processor already lays a unit's four patches contiguously: its pixel rows are in
// unit order, unit (r, c) then its (dy, dx)).
func VisionOrder(v Vision) []int {
	mh, mw := v.GH/v.Merge, v.GW/v.Merge // merged units
	ws := v.Window / v.Merge             // a window's units a side
	M := v.Merge * v.Merge
	var out []int
	for wy := 0; wy < mh/ws; wy++ {
		for wx := 0; wx < mw/ws; wx++ {
			for y := 0; y < ws; y++ {
				for x := 0; x < ws; x++ {
					unit := (wy*ws+y)*mw + wx*ws + x
					for k := range M {
						out = append(out, unit*M+k)
					}
				}
			}
		}
	}
	return out
}

// VisionRope is the patches' rotary embedding in the processor's order (unit order, as
// VisionOrder indexes): rot_pos_emb's (row, column) frequencies, 20 each over head_dim/4, then
// the two halves repeated, as cos and sin (Tokens, head_dim).
func VisionRope(v Vision) (cos, sin []float32) {
	D := v.HeadDim()
	nf := D / 4 // frequencies an axis
	inv := make([]float64, nf)
	for k := range inv {
		inv[k] = 1 / math.Pow(10000, float64(2*k)/float64(D/2))
	}
	mw := v.GW / v.Merge
	N := v.Tokens()
	cos, sin = make([]float32, N*D), make([]float32, N*D)
	for i := range N {
		unit, k := i/(v.Merge*v.Merge), i%(v.Merge*v.Merge)
		row := (unit/mw)*v.Merge + k/v.Merge
		col := (unit%mw)*v.Merge + k%v.Merge
		for j := range nf {
			for a, pos := range []int{row, col} {
				ang := float64(float32(float64(pos) * float64(float32(inv[j]))))
				d := a*nf + j
				c, s := float32(math.Cos(ang)), float32(math.Sin(ang))
				cos[i*D+d], cos[i*D+d+D/2] = c, c
				sin[i*D+d], sin[i*D+d+D/2] = s, s
			}
		}
	}
	return cos, sin
}
