package mil

import (
	"fmt"

	animamil "github.com/shibukawa/bonsaiai/internal/imagegen/anima/mil"
	"github.com/shibukawa/bonsaiai/internal/mlpackage"
)

// VaeScale is the latents' scaling_factor (vae/config.json; shift_factor 0): the DiT's latents
// are the VAE's times it.
const VaeScale = 8.0064

// VaeChannels is the image's channels: Ming-Image's VAE (AutoencoderKLQwenImage with
// input_channels 4) draws RGBA.
const VaeChannels = 4

// VaeStages is the decoder's stages for a w x h image: Anima's (the same Wan 2.1 decoder,
// diffusers' names), the last ending with a conv_out of VaeChannels.
func VaeStages(w, h int) []animamil.VaeStage { return animamil.VaeStages(w, h) }

// Vae is stage i of VaeStages(w, h): input x (1, C, H, W), the DiT's latents (16 channels) for the
// first; output the next stage's input, or the image (1, 4, h, w) in [-1, 1] roughly (the host
// clamps).
func Vae(w, h, i, qchunk int) *Part {
	st := VaeStages(w, h)
	if i < len(st)-1 {
		mean, std := make([]float64, 16), make([]float64, 16)
		for c := range std {
			std[c] = 1 / VaeScale
		}
		p := animamil.Vae(w, h, i, mean, std, qchunk)
		p.Model = "ming"
		return p
	}
	s := st[i]
	return part(fmt.Sprintf("vae_s%d", i), func(g *graph) {
		x := g.Input("x", 1, s.C, s.H, s.W)
		x = g.SiLU(chanNorm(g, x, "vae.decoder.norm_out.gamma"))
		g.Output(lastTapConv(g, x, "vae.decoder.conv_out", VaeChannels))
	})
}

// NormScaled are the program formats whose chanNorm divides x by a value first (the norm is the
// same): those of an NPU that squares it in fp16 (Qualcomm's Hexagon NPU, set in qnn.go: an
// edit's encoder's mid block reached 394, whose square is past fp16's largest, then NaN). The
// Core AI versions do not hash the file that sets them.
var NormScaled = map[string]float32{}

// chanNorm is the VAE's RMS_norm over the channels (anima/mil's): x / rms(x) * gamma.
func chanNorm(g *graph, x *mlpackage.Var, gamma string) *mlpackage.Var {
	C, H, W := x.Shape[1], x.Shape[2], x.Shape[3]
	gm := g.F16s(gamma, []int{1, C, 1, 1}, g.Get(gamma))
	if k := NormScaled[g.Opts.Backend]; k > 0 {
		x = g.Scale(x, 1/k)
	}
	ms := g.Op("reduce_mean", map[string]any{"x": g.Mul(x, x), "axes": g.B.Ints(1), "keep_dims": g.B.ScalarBool(true)}, 1, 1, H, W)
	r := g.Op("rsqrt", map[string]any{"x": ms, "epsilon": g.B.ScalarF16(1e-6)}, 1, 1, H, W)
	return g.Mul(g.Mul(x, r), gm)
}

// lastTapConv is a causal 3 x 3 x 3 convolution's last temporal tap (the frames before the
// first are zeros), named path (.weight, .bias), zero padded to the same size.
func lastTapConv(g *graph, x *mlpackage.Var, path string, cout int) *mlpackage.Var {
	raw, shape, err := g.W.Get(path + ".weight")
	if err != nil {
		g.Fail("%v", err)
	}
	cin := x.Shape[1]
	if len(shape) != 5 || shape[0] != cout || shape[1] != cin {
		g.Fail("%s: weight %v for %d to %d channels", path, shape, cin, cout)
	}
	kt, k := shape[2], shape[3]
	wt := make([]float32, cout*cin*k*k)
	for o := 0; o < cout*cin; o++ {
		copy(wt[o*k*k:(o+1)*k*k], raw[(o*kt+kt-1)*k*k:][:k*k])
	}
	return g.Conv2D(x, path, wt, g.Get(path+".bias", cout), cout, k, 1)
}
