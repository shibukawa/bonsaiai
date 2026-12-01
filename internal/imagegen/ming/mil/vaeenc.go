package mil

import (
	"fmt"
	"math"

	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// VaeEncStage is a stage of the VAE's encoder: the down_blocks it runs (by index; a resample is
// the downsample), whether it begins with conv_in and ends with the middle and the head, and its
// input's shape.
type VaeEncStage struct {
	Blocks   []int
	In, Head bool
	C, H, W  int
}

// vaeEncBlock is a down_block of the encoder (AutoencoderKLQwenImage's QwenImageEncoder3d with
// base 96, dim_mult 1, 2, 4, 4 and 2 residual blocks a level): a residual block from In to Out
// channels, or (Down) a downsample (zero pad right and bottom, 3 x 3 convolution of stride 2).
type vaeEncBlock struct {
	In, Out int
	Down    bool
}

var vaeEncBlocks = []vaeEncBlock{
	{96, 96, false}, {96, 96, false}, {96, 96, true},
	{96, 192, false}, {192, 192, false}, {192, 192, true},
	{192, 384, false}, {384, 384, false}, {384, 384, true},
	{384, 384, false}, {384, 384, false},
}

// VaeEncStages is the encoder of a w x h image in stages, a resolution level each: conv_in and
// the first residual block at the image's size, then each level's rest down to an eighth, the last
// with the middle (a residual block, the attention, a residual block), norm_out, conv_out and
// quant_conv.
func VaeEncStages(w, h int) []VaeEncStage {
	return []VaeEncStage{
		{Blocks: []int{0}, In: true, C: VaeChannels, H: h, W: w},
		{Blocks: []int{1, 2}, C: 96, H: h, W: w},
		{Blocks: []int{3, 4, 5}, C: 96, H: h / 2, W: w / 2},
		{Blocks: []int{6, 7, 8}, C: 192, H: h / 4, W: w / 4},
		{Blocks: []int{9, 10}, Head: true, C: 384, H: h / 8, W: w / 8},
	}
}

// VaeEnc is stage i of VaeEncStages(w, h): input x (1, C, H, W), for the first the image (RGBA in
// [-1, 1]); output the next stage's input, or for the last the latents' means (1, 16, h/8, w/8)
// times VaeScale (the DiT's latents: the reference Ming's pipeline encodes with the posterior's
// mode).
func VaeEnc(w, h, i, qchunk int) *Part {
	st := VaeEncStages(w, h)[i]
	return part(fmt.Sprintf("vae_enc_s%d", i), func(g *graph) {
		x := g.Input("x", 1, st.C, st.H, st.W)
		d := "vae.encoder."
		if st.In {
			x = lastTapConv(g, x, d+"conv_in", 96)
		}
		for _, b := range st.Blocks {
			blk := vaeEncBlocks[b]
			p := fmt.Sprintf("%sdown_blocks.%d", d, b)
			if blk.Down {
				x = downsample(g, x, p+".resample.1", blk.Out)
			} else {
				x = vaeResBlock(g, x, p, blk.Out)
			}
		}
		if st.Head {
			x = vaeResBlock(g, x, d+"mid_block.resnets.0", 384)
			x = vaeAttention(g, x, d+"mid_block.attentions.0", qchunk)
			x = vaeResBlock(g, x, d+"mid_block.resnets.1", 384)
			x = g.SiLU(chanNorm(g, x, d+"norm_out.gamma"))
			x = lastTapConv(g, x, d+"conv_out", 32)
			// quant_conv's means alone (its first 16 output channels), times VaeScale
			qw := g.Get("vae.quant_conv.weight", 32, 32, 1, 1, 1)
			qb := g.Get("vae.quant_conv.bias", 32)
			wt, bias := make([]float32, 16*32), make([]float32, 16)
			for o := range 16 {
				for c := range 32 {
					wt[o*32+c] = qw[o*32+c] * VaeScale
				}
				bias[o] = qb[o] * VaeScale
			}
			x = g.Conv2D(x, "vae.quant_conv.mean", wt, bias, 16, 1, 1)
		}
		g.Output(x)
	})
}

// vaeResBlock is QwenImageResidualBlock of one frame: norm, silu, conv, norm, silu, conv, plus x
// (through conv_shortcut when the channels change); silu in the exp form (anima/mil's vaeRes).
func vaeResBlock(g *graph, x *mlpackage.Var, path string, cout int) *mlpackage.Var {
	h := x
	if x.Shape[1] != cout {
		h = lastTapConv(g, x, path+".conv_shortcut", cout)
	}
	a := g.SiLU(chanNorm(g, x, path+".norm1.gamma"))
	a = lastTapConv(g, a, path+".conv1", cout)
	a = g.SiLU(chanNorm(g, a, path+".norm2.gamma"))
	a = lastTapConv(g, a, path+".conv2", cout)
	return g.Add(a, h)
}

// downsample is the resample of a level: zero padding of one column on the right and one row at
// the bottom, then the 3 x 3 convolution of stride 2 (its time_conv only runs on later frames).
func downsample(g *graph, x *mlpackage.Var, path string, cout int) *mlpackage.Var {
	cin := x.Shape[1]
	wt := g.Get(path+".weight", cout, cin, 3, 3)
	return g.Conv2DPad(x, path, wt, g.Get(path+".bias", cout), cout, 3, 1, 2, [4]int{0, 1, 0, 1})
}

// vaeAttention is the middle attention: one head over the pixels (anima/mil's vaeAttn).
func vaeAttention(g *graph, x *mlpackage.Var, path string, qchunk int) *mlpackage.Var {
	C, H, W := x.Shape[1], x.Shape[2], x.Shape[3]
	n := H * W
	h := chanNorm(g, x, path+".norm.gamma")
	qkvw := g.Get(path+".to_qkv.weight", 3*C, C, 1, 1)
	qkvb := g.Get(path+".to_qkv.bias", 3*C)
	part := func(j int) *mlpackage.Var {
		y := g.Conv2D(h, fmt.Sprintf("%s.to_qkv.%d", path, j), qkvw[j*C*C:(j+1)*C*C], qkvb[j*C:(j+1)*C], C, 1, 1)
		return g.Reshape(g.Transpose(g.Reshape(y, 1, C, n), 0, 2, 1), 1, 1, n, C)
	}
	o := g.QChunkAttention(part(0), part(1), part(2), 1/math.Sqrt(float64(C)), nil, qchunk)
	o = g.Reshape(g.Transpose(g.Reshape(o, 1, n, C), 0, 2, 1), 1, C, H, W)
	return g.Add(x, g.Conv2D(o, path+".proj", g.Get(path+".proj.weight", C, C, 1, 1), g.Get(path+".proj.bias", C), C, 1, 1))
}
