package mil

import "github.com/shibukawa/bonsaiai/internal/imagegen/fluxvae"

// The VAE's stages as one program (fluxvae.VaeRange): Qualcomm's Hexagon NPU's export, where a
// program costs a load each. The Core AI versions do not hash this file (model-recipes.yaml
// apple.code).

// VaeRange is stages from..to-1 of VaeStages(v, w, h) as one program.
func VaeRange(v Vae, w, h, from, to int) *Part {
	p := fluxvae.VaeRange(flux1(v), w, h, from, to)
	p.Model = "flux2klein"
	return p
}

// VaeEncRange is stages from..to-1 of VaeEncStages(v, w, h) as one program.
func VaeEncRange(v Vae, w, h, from, to int) *Part {
	p := fluxvae.VaeEncRange(flux1(v), w, h, from, to)
	p.Model = "flux2klein"
	return p
}
