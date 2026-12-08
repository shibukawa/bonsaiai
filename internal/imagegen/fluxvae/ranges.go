package fluxvae

import (
	"fmt"

	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// The decoder's and the encoder's stages from..to-1 as one program: what an NPU whose programs
// cost a load each (Qualcomm's Hexagon NPU: a context takes about a second to make, whatever is in
// it) runs in place of a program a stage. The Core AI versions do not hash this file
// (model-recipes.yaml apple.code): their exports write a program a stage (VaeProgram,
// VaeEncProgram).

// VaeRange is stages from..to-1 of VaeStages(v, w, h) as one program: input x as stage from's,
// output as stage to-1's.
func VaeRange(v Vae, w, h, from, to int) *Part {
	st := VaeStages(v, w, h)
	if from < 0 || to > len(st) || from >= to {
		panic(fmt.Sprintf("fluxvae: stages %d to %d of %d", from, to, len(st)))
	}
	return part(fmt.Sprintf("vae_s%d_%d", from, to), func(g *graph) {
		x := g.Input("x", 1, st[from].C, st[from].H, st[from].W)
		for _, s := range st[from:to] {
			for _, op := range s.Ops {
				x = decoderOp(g, v, x, op)
			}
		}
		g.Output(x)
	})
}

// VaeEncRange is stages from..to-1 of VaeEncStages(v, w, h) as one program.
func VaeEncRange(v Vae, w, h, from, to int) *Part {
	st := VaeEncStages(v, w, h)
	if from < 0 || to > len(st) || from >= to {
		panic(fmt.Sprintf("fluxvae: encoder stages %d to %d of %d", from, to, len(st)))
	}
	return part(fmt.Sprintf("vae_enc_s%d_%d", from, to), func(g *graph) {
		x := g.Input("x", 1, st[from].C, st[from].H, st[from].W)
		for _, s := range st[from:to] {
			for _, op := range s.Ops {
				x = encoderOp(g, v, x, op)
			}
		}
		g.Output(x)
	})
}

// decoderOp is op of a decoder's stage over x, as VaeProgram runs it.
func decoderOp(g *graph, v Vae, x *mlpackage.Var, op VaeOp) *mlpackage.Var {
	switch op.Kind {
	case "in":
		if v.PostQuant {
			x = conv(g, x, "vae.post_quant_conv", v.Latent, 1)
		} else {
			x = g.AddScalar(g.Scale(x, float32(1/v.Scaling)), float32(v.Shift))
		}
		return conv(g, x, "vae.decoder.conv_in", op.Out, 3)
	case "res":
		return vaeRes(g, x, op.Path, op.Out, v.Groups)
	case "attn":
		return vaeAttn(g, x, op.Path, v.Groups)
	case "up":
		C, H, W := x.Shape[1], x.Shape[2], x.Shape[3]
		u := g.Op("upsample_nearest_neighbor", map[string]any{"x": x, "scale_factor_height": g.B.ScalarI32(2),
			"scale_factor_width": g.B.ScalarI32(2)}, 1, C, 2*H, 2*W)
		return conv(g, u, op.Path, op.Out, 3)
	case "head":
		x = g.SiLU(GroupNorm(g, x, "vae.decoder.conv_norm_out", v.Groups, 1e-6))
		return conv(g, x, "vae.decoder.conv_out", 3, 3)
	}
	panic("fluxvae: decoder op " + op.Kind)
}

// encoderOp is op of an encoder's stage over x, as VaeEncProgram runs it.
func encoderOp(g *graph, v Vae, x *mlpackage.Var, op VaeOp) *mlpackage.Var {
	switch op.Kind {
	case "in":
		return conv(g, x, op.Path, op.Out, 3)
	case "res":
		return vaeRes(g, x, op.Path, op.Out, v.Groups)
	case "down":
		C := x.Shape[1]
		return g.Conv2DPad(x, op.Path, g.Get(op.Path+".weight", op.Out, C, 3, 3), g.Get(op.Path+".bias", op.Out), op.Out, 3, 1, 2, [4]int{0, 1, 0, 1})
	case "attn":
		return vaeAttn(g, x, op.Path, v.Groups)
	case "head":
		x = g.SiLU(GroupNorm(g, x, "vae.encoder.conv_norm_out", v.Groups, 1e-6))
		wt, b := encoderMeans(g, v, x.Shape[1])
		return g.Conv2D(x, "vae.encoder.conv_out#mean", wt, b, v.Latent, 3, 1)
	}
	panic("fluxvae: encoder op " + op.Kind)
}
