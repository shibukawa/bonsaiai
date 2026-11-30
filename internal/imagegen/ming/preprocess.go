package ming

import (
	"image"
	"image/color"
	"math"

	"github.com/shibukawa/hwnpu/internal/imagegen/ming/mil"
	"github.com/shibukawa/hwnpu/internal/pixels"
)

// smartResize is Qwen2.5-VL's smart_resize: the sides rounded to multiples of factor, scaled
// into [minPixels, maxPixels] keeping the aspect.
func smartResize(h, w, factor, minPixels, maxPixels int) (int, int) {
	round := func(x float64) int { return int(math.RoundToEven(x/float64(factor))) * factor }
	hb, wb := max(factor, round(float64(h))), max(factor, round(float64(w)))
	switch {
	case hb*wb > maxPixels:
		beta := math.Sqrt(float64(h*w) / float64(maxPixels))
		hb = int(math.Floor(float64(h)/beta/float64(factor))) * factor
		wb = int(math.Floor(float64(w)/beta/float64(factor))) * factor
	case hb*wb < minPixels:
		beta := math.Sqrt(float64(minPixels) / float64(h*w))
		hb = int(math.Ceil(float64(h)*beta/float64(factor))) * factor
		wb = int(math.Ceil(float64(w)*beta/float64(factor))) * factor
	}
	return hb, wb
}

// The processor's sizes (bailingmm_utils.fetch_image, mllm/preprocessor_config.json) and CLIP's
// normalization.
const (
	fetchMinPixels = 4 * 28 * 28
	fetchMaxPixels = 1024 * 28 * 28
	visionPixels   = 451584 // min_pixels = max_pixels: 672 x 672 for a square
)

var (
	clipMean = [3]float32{0.48145466, 0.4578275, 0.40821073}
	clipStd  = [3]float32{0.26862954, 0.26130258, 0.27577711}
)

// VisionGrid is the vision tower's grid of patches (rows, columns) for an image of w x h, as
// Ming's processor resizes it.
func VisionGrid(w, h int) (gh, gw int) {
	fh, fw := smartResize(h, w, 28, fetchMinPixels, fetchMaxPixels)
	vh, vw := smartResize(fh, fw, 28, visionPixels, visionPixels)
	return vh / 14, vw / 14
}

// VisionPixels is img as the vision tower's patches (VisionGrid's, each of PatchDim values: two
// equal frames, channels first), as Ming's processor makes them: fetch_image's bicubic resize,
// then the image processor's bicubic resize to visionPixels, rescaled to [0, 1] and normalized by
// CLIP's mean and std; the patches in merged-unit order (a unit's 2 x 2 together).
func VisionPixels(img image.Image, v mil.Vision) []float32 {
	b := img.Bounds()
	fh, fw := smartResize(b.Dy(), b.Dx(), 28, fetchMinPixels, fetchMaxPixels)
	rgb := pixels.ResizeRGB(pixels.RGB(img), b.Dx(), b.Dy(), fw, fh, "bicubic")
	H, W := v.GH*v.Patch, v.GW*v.Patch
	rgb = pixels.ResizeRGB(rgb, fw, fh, W, H, "bicubic")
	P, T, M := v.Patch, v.Temporal, v.Merge
	out := make([]float32, v.Tokens()*v.PatchDim())
	i := 0
	for uy := 0; uy < v.GH/M; uy++ {
		for ux := 0; ux < v.GW/M; ux++ {
			for my := range M {
				for mx := range M {
					py, px := uy*M+my, ux*M+mx
					for c := range 3 {
						for range T {
							for y := range P {
								for x := range P {
									val := float32(rgb[((py*P+y)*W+px*P+x)*3+c]) / 255
									out[i] = (val - clipMean[c]) / clipStd[c]
									i++
								}
							}
						}
					}
				}
			}
		}
	}
	return out
}

// RefPixels is img as an edit's reference for the VAE's encoder: RGBA (an image without alpha
// opaque) resized bilinearly to w x h (torchvision's resize of the PIL image), in [-1, 1], (4, h,
// w).
func RefPixels(img image.Image, w, h int) []float32 {
	b := img.Bounds()
	sw, sh := b.Dx(), b.Dy()
	rgb := pixels.ResizeRGB(pixels.RGB(img), sw, sh, w, h, "bilinear")
	// the alpha as a gray picture of its own (PIL resizes each band by itself)
	a := make([]uint8, sw*sh*3)
	for y := range sh {
		for x := range sw {
			_, _, _, al := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).RGBA()
			v := uint8(al >> 8)
			o := (y*sw + x) * 3
			a[o], a[o+1], a[o+2] = v, v, v
		}
	}
	a = pixels.ResizeRGB(a, sw, sh, w, h, "bilinear")
	n := w * h
	out := make([]float32, 4*n)
	for i := range n {
		for c := range 3 {
			out[c*n+i] = float32(rgb[i*3+c])/255*2 - 1
		}
		out[3*n+i] = float32(a[i*3])/255*2 - 1
	}
	return out
}

// CenterSquare is the largest centered square of img (the edits are square for now).
func CenterSquare(img image.Image) image.Image {
	b := img.Bounds()
	s := min(b.Dx(), b.Dy())
	x0, y0 := b.Min.X+(b.Dx()-s)/2, b.Min.Y+(b.Dy()-s)/2
	dst := image.NewNRGBA(image.Rect(0, 0, s, s))
	for y := range s {
		for x := range s {
			dst.Set(x, y, img.At(x0+x, y0+y))
		}
	}
	return dst
}
