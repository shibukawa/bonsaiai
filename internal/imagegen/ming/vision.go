package ming

import (
	"context"
	"encoding/json"
	"fmt"
	"image"
	"math"
	"path/filepath"
	"strings"

	"github.com/shibukawa/hwnpu/internal/llm/iron"
	"github.com/shibukawa/hwnpu/internal/pixels"
)

// An edit's reference as the text encoder's image tokens (Ming's vision tower: Qwen2.5-VL's ViT,
// tools/amd/iron_ming_dit.py's vision part): the picture resized to a grid of 14-pixel patches
// (the ~451584 pixels of Ming's processor, its sides whole windows of 8 patches, 112 pixels, as
// the graphs take them; Ming's own rounds to 28), each merged unit of 2 x 2 patches one token of
// the prompt.

// VisionDir is the export's vision tower (its first ~1 MP size's; another size's in
// sizes/WxH/vision).
const VisionDir = "vision"

// Ming's tokens around an image (BailingMM2's image_start_token, image_patch_token,
// image_end_token) and the image's place in the template.
const (
	imageStart = 157158
	imagePatch = 157157
	imageEnd   = 157159
	imageMark  = "<IMAGE>"
)

// Ling's RoPE (BailingMoeV2's): theta, and the rotated features of a head (partial_rotary_factor
// 0.5 of 128); video_rope's frequencies below ropeHW alternate height and width, the others time.
const (
	ropeTheta = 600000
	ropeWidth = 64
	ropeHW    = 24
)

// vitConfig is iron_ming_dit.py's VitConfig (vision/vit_blocks's config).
type vitConfig struct {
	GH      int     `json:"gh"`
	GW      int     `json:"gw"`
	Hidden  int     `json:"hidden"`
	Heads   int     `json:"heads"`
	HeadDim int     `json:"head_dim"`
	Depth   int     `json:"depth"`
	Group   int     `json:"group"`
	PatchIn int     `json:"patch_in"`
	Text    int     `json:"text"`
	Theta   float64 `json:"theta"`
}

const vitPadDim = 128 // iron_ming_dit.py's VIT_PAD_DIM

func (c vitConfig) rows() int   { return c.GH * c.GW }
func (c vitConfig) tokens() int { return c.rows() / 4 }

// CLIP's mean and std (Ming's processor's image_mean, image_std).
var clipMean, clipStd = [3]float32{0.48145466, 0.4578275, 0.40821073}, [3]float32{0.26862954, 0.26130258, 0.27577711}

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

// vitPatches are img's patches as Ming's processor gives them: process_vision_info's resize
// (fetch_image: sides of whole 28s, 3136 to 802816 pixels), then to gw x gh patches of 14 (the
// image processor's, its sides those of the graphs), both bicubic as PIL's; rescaled and
// normalized by CLIP's mean and std; a row a patch of (channel, the 2 frames of one picture, 14 x
// 14), the rows by merged unit (row-major), each unit's 2 x 2 patches row-major.
func vitPatches(img image.Image, c vitConfig) []float32 {
	W, H := 14*c.GW, 14*c.GH
	b := img.Bounds()
	h1, w1 := smartResize(b.Dy(), b.Dx(), 28, 4*28*28, 1024*28*28)
	rgb := pixels.ResizeRGB(pixels.Resize(img, w1, h1, "bicubic"), w1, h1, W, H, "bicubic")
	out := make([]float32, c.rows()*c.PatchIn)
	r := 0
	for ui := 0; ui < c.GH/2; ui++ {
		for uj := 0; uj < c.GW/2; uj++ {
			for d := 0; d < 4; d++ {
				py, px := 2*ui+d/2, 2*uj+d%2
				row := out[r*c.PatchIn : (r+1)*c.PatchIn]
				for ch := 0; ch < 3; ch++ {
					for t := 0; t < 2; t++ { // temporal_patch_size: the picture twice
						for y := 0; y < 14; y++ {
							for x := 0; x < 14; x++ {
								v := float32(rgb[3*((14*py+y)*W+14*px+x)+ch]) / 255
								row[((ch*2+t)*14+y)*14+x] = (v - clipMean[ch]) / clipStd[ch]
							}
						}
					}
				}
				r++
			}
		}
	}
	return out
}

// vitWindows is the merged units in window order (Qwen2.5-VL's get_window_index): windows of 4 x
// 4 units row-major, each's units row-major.
func vitWindows(c vitConfig) []int {
	uh, uw := c.GH/2, c.GW/2
	out := make([]int, 0, uh*uw)
	for wi := 0; wi < uh/4; wi++ {
		for wj := 0; wj < uw/4; wj++ {
			for a := 0; a < 4; a++ {
				for b := 0; b < 4; b++ {
					out = append(out, (wi*4+a)*uw+wj*4+b)
				}
			}
		}
	}
	return out
}

// vitAngles is the blocks' RoPE table (rows, 128) of the patches in window order (iron_ming_dit's
// vit_angles): frequency j < 20 of the patch's row, j < 40 of its column, the padded pairs
// angle 0; cos and sin interleaved.
func vitAngles(c vitConfig, win []int) []float32 {
	half := c.HeadDim / 2
	inv := make([]float64, half/2)
	for j := range inv {
		inv[j] = 1 / math.Pow(c.Theta, float64(2*j)/float64(half))
	}
	out := make([]float32, c.rows()*vitPadDim)
	uw := c.GW / 2
	for k, u := range win {
		for d := 0; d < 4; d++ {
			py, px := float64(2*(u/uw)+d/2), float64(2*(u%uw)+d%2)
			row := out[(4*k+d)*vitPadDim : (4*k+d+1)*vitPadDim]
			for j := 0; j < vitPadDim/2; j++ {
				a := 0.0
				switch {
				case j < half/2:
					a = py * inv[j]
				case j < half:
					a = px * inv[j-half/2]
				}
				row[2*j], row[2*j+1] = float32(math.Cos(a)), float32(math.Sin(a))
			}
		}
	}
	return out
}

func (p *Pipeline) vitConfig() (vitConfig, error) {
	gm, err := iron.ReadGraphManifest(filepath.Join(p.dir, p.parts["vision"], "vit_blocks"))
	if err != nil {
		return vitConfig{}, err
	}
	var x struct {
		Config vitConfig `json:"config"`
	}
	if err := json.Unmarshal(gm.Meta, &x); err != nil {
		return vitConfig{}, fmt.Errorf("ming: vit_blocks: %w", err)
	}
	c := x.Config
	if c.GH%8 != 0 || c.GW%8 != 0 || c.Group < 1 || c.Depth%c.Group != 0 || c.PatchIn > c.Hidden || c.Theta <= 0 {
		return vitConfig{}, fmt.Errorf("ming: vit_blocks's config %+v", c)
	}
	return c, nil
}

// Vision is a reference's image tokens for the text encoder: GH x GW merged units (row-major),
// each a row of Ming's language model's hidden size, L2-normalized (extract_image_feature).
type Vision struct {
	GH, GW int
	rows   []float32
}

// CanSee reports whether the export has a vision tower for the pipeline's size: an edit's
// reference as image tokens too (else the text encoder reads the prompt alone).
func (p *Pipeline) CanSee() bool {
	_, ok := p.parts["vision"]
	return ok
}

// SeeImage runs the vision tower over img: its image tokens for EncodeEdit.
func (p *Pipeline) SeeImage(ctx context.Context, img image.Image) (*Vision, error) {
	if !p.CanSee() {
		return nil, fmt.Errorf("ming: the export has no vision tower at %dx%d", p.W, p.H)
	}
	c, err := p.vitConfig()
	if err != nil {
		return nil, err
	}
	win := vitWindows(c)
	px := vitPatches(img, c)
	x := make([]float32, c.rows()*c.Hidden) // the patches in window order, zeros after their 1176
	for k, u := range win {
		for d := 0; d < 4; d++ {
			copy(x[(4*k+d)*c.Hidden:], px[(4*u+d)*c.PatchIn:(4*u+d+1)*c.PatchIn])
		}
	}
	dir := filepath.Join(p.dir, p.parts["vision"])
	h, err := p.runGraph(ctx, filepath.Join(dir, "vit_in"), false, map[string][]byte{"x": toBF16(x)})
	if err != nil {
		return nil, fmt.Errorf("ming: vit_in: %w", err)
	}
	bg, err := iron.OpenGraphWith(ctx, p.dev, filepath.Join(dir, "vit_blocks"), iron.GraphOptions{SwapVariants: true, Barrier: true})
	if err != nil {
		return nil, fmt.Errorf("ming: vit_blocks: %w", err)
	}
	ang := toBF16(vitAngles(c, win))
	for gi := 0; gi < max(bg.Variants(), 1); gi++ {
		if bg.Variants() > 0 {
			if err = bg.Use(gi); err != nil {
				break
			}
		}
		if h, err = run(ctx, bg, map[string][]byte{"x": h, "angles": ang}, nil); err != nil {
			break
		}
	}
	bg.Close()
	if err != nil {
		return nil, fmt.Errorf("ming: vit_blocks: %w", err)
	}
	if bg.Variants()*c.Group != c.Depth && !(bg.Variants() == 0 && c.Group == c.Depth) {
		return nil, fmt.Errorf("ming: vit_blocks has %d groups of %d blocks for %d", bg.Variants(), c.Group, c.Depth)
	}
	o, err := p.runGraph(ctx, filepath.Join(dir, "vit_out"), false, map[string][]byte{"x": h})
	if err != nil {
		return nil, fmt.Errorf("ming: vit_out: %w", err)
	}
	z := fromBF16(o)
	if len(z) < c.tokens()*c.Text {
		return nil, fmt.Errorf("ming: vit_out gave %d values for %d x %d", len(z), c.tokens(), c.Text)
	}
	v := &Vision{GH: c.GH / 2, GW: c.GW / 2, rows: make([]float32, c.tokens()*c.Text)}
	for k, u := range win { // back in the units' order, each normalized
		src, dst := z[k*c.Text:(k+1)*c.Text], v.rows[u*c.Text:(u+1)*c.Text]
		var ss float64
		for _, a := range src {
			ss += float64(a) * float64(a)
		}
		s := float32(1 / max(math.Sqrt(ss), 1e-12))
		for i, a := range src {
			dst[i] = a * s
		}
	}
	return v, nil
}

func (p *Pipeline) runGraph(ctx context.Context, dir string, swap bool, in map[string][]byte) ([]byte, error) {
	g, err := iron.OpenGraphWith(ctx, p.dev, dir, iron.GraphOptions{SwapVariants: swap, Barrier: true})
	if err != nil {
		return nil, err
	}
	defer g.Close()
	return run(ctx, g, in, nil)
}

// EditTokens are the prompt's ids in Ming's template with an image of v's units before it, as
// Ming's processor puts a message's image ahead of its text: the image's start, a patch token a
// unit, its end and a newline; and the position of the first patch token.
func (p *Pipeline) EditTokens(prompt string, v *Vision) ([]int32, int) {
	full := fmt.Sprintf(Template, imageMark+prompt)
	i := strings.Index(full, imageMark)
	ids := append([]int32(nil), p.tok.Encode(full[:i])...)
	ids = append(ids, imageStart)
	first := len(ids)
	for k := 0; k < v.GH*v.GW; k++ {
		ids = append(ids, imagePatch)
	}
	ids = append(ids, imageEnd)
	ids = append(ids, p.tok.Encode("\n"+full[i+len(imageMark):])...)
	return ids, first
}

// ropePositions are Ming's 3D positions (get_t_scale_rope_index) of n tokens with an image of v's
// units from token first (none: v nil): a text token its index on the three axes; the image's
// units time first, height first + row - (GH - 1) / 2, width first + column - (GW - 1) / 2; the
// text after it from first + 1 on.
func ropePositions(n, first int, v *Vision) [][3]int {
	pos := make([][3]int, n)
	for t := range pos {
		pos[t] = [3]int{t, t, t}
	}
	if v == nil {
		return pos
	}
	for k := 0; k < v.GH*v.GW; k++ {
		i, j := k/v.GW, k%v.GW
		pos[first+k] = [3]int{first, first + i - (v.GH-1)/2, first + j - (v.GW-1)/2}
	}
	for t := first + v.GH*v.GW; t < n; t++ {
		q := first + 1 + t - (first + v.GH*v.GW)
		pos[t] = [3]int{q, q, q}
	}
	return pos
}

// ropeRows are the text encoder's RoPE rows of pos (iron.lm's rope_angles: cos and sin
// interleaved, a frequency's angle rounded to float32 as its table's), video_rope's axes by
// frequency (iron_bailing.py's module docstring).
func ropeRows(pos [][3]int) []float32 {
	inv := make([]float32, ropeWidth/2)
	for f := range inv {
		inv[f] = float32(1 / math.Pow(ropeTheta, float64(float32(2*f)/float32(ropeWidth))))
	}
	out := make([]float32, len(pos)*ropeWidth)
	for r, ps := range pos {
		for f := range inv {
			axis := 0 // time
			if f < ropeHW {
				axis = 1 + f%2 // height where even, width where odd
			}
			a := float64(float32(ps[axis]) * inv[f])
			out[r*ropeWidth+2*f], out[r*ropeWidth+2*f+1] = float32(math.Cos(a)), float32(math.Sin(a))
		}
	}
	return out
}
