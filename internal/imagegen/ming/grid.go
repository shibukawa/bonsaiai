package ming

import "math"

// What the conversion takes from the processor and the export's layout, kept out of the files
// model-recipes.yaml leaves out of Ming's CodeHash (preprocess.go, vision.go, ming.go: what only a
// run reads): ConvertImage sizes the vision tower by VisionGrid, Prepare writes the text encoder
// into TextDir.

// TextDir is the text encoder's directory in the export.
const TextDir = "text"

// The processor's sizes (bailingmm_utils.fetch_image, mllm/preprocessor_config.json); CLIP's
// normalization (clipMean, clipStd) is vision.go's.
const (
	fetchMinPixels = 4 * 28 * 28
	fetchMaxPixels = 1024 * 28 * 28
	visionPixels   = 451584 // min_pixels = max_pixels: 672 x 672 for a square
)

// VisionGrid is the vision tower's grid of patches (rows, columns) for an image of w x h, as
// Ming's processor resizes it.
func VisionGrid(w, h int) (gh, gw int) {
	fh, fw := smartResize(h, w, 28, fetchMinPixels, fetchMaxPixels)
	vh, vw := smartResize(fh, fw, 28, visionPixels, visionPixels)
	return vh / 14, vw / 14
}

// smartResize is Ming's smart_resize (bailingmm_utils.py's, Qwen2-VL's): h x w to sides of
// whole factors, the aspect kept, its pixels within minPixels and maxPixels.
func smartResize(h, w, factor, minPixels, maxPixels int) (int, int) {
	f := float64(factor)
	round := func(x float64) int { return max(factor, int(math.RoundToEven(x/f))*factor) }
	hb, wb := round(float64(h)), round(float64(w))
	switch {
	case hb*wb > maxPixels:
		beta := math.Sqrt(float64(h*w) / float64(maxPixels))
		hb, wb = max(factor, int(math.Floor(float64(h)/beta/f))*factor), max(factor, int(math.Floor(float64(w)/beta/f))*factor)
	case hb*wb < minPixels:
		beta := math.Sqrt(float64(minPixels) / float64(h*w))
		hb, wb = int(math.Ceil(float64(h)*beta/f))*factor, int(math.Ceil(float64(w)*beta/f))*factor
	}
	return hb, wb
}
