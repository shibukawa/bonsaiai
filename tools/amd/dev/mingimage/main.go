// Command mingimage draws a picture with Ming-Image's DiT and VAE exported by
// tools/amd/iron_ming_dit.py, on an AMD NPU through bonsaiai, from given conditions: for checking the
// export against Ming's own pipeline (the same conditions and noise).
//
//	go run ./tools/amd/dev/mingimage -dit DIR -conn conn.f32 -hidden PREFIX -tokens N -noise noise.f32 -out pic.png
//
// conn.f32 is the connector's 256 rows (256 x 2560 float32); PREFIX<i>.f32 the text encoder's hidden
// states 5, 12 and 20 of the prompt's N tokens (N x 2048 each: tools/amd/dev/minghidden's p<k>-hidden);
// noise.f32 the initial latents (16 x H/8 x W/8 float32, Ming's randn at the seed).
package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"image/png"
	"log"
	"math"
	"os"
	"path/filepath"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/imagegen/anima"
	"github.com/shibukawa/bonsaiai/internal/llm/iron"
)

type config struct {
	Width       int     `json:"width"`
	Height      int     `json:"height"`
	CaptionSlot int     `json:"caption_slot"`
	Connector   int     `json:"connector"`
	Hidden      int     `json:"hidden"`
	HeadDim     int     `json:"head_dim"`
	Latent      int     `json:"latent"`
	CapDim      int     `json:"cap_dim"`
	VlmDim      int     `json:"vlm_dim"`
	Axes        []int   `json:"axes"`
	Theta       float64 `json:"theta"`
	ImageRows   int     `json:"image_rows"`
	Tokens      int     `json:"tokens"`
	Refiners    int     `json:"refiners"`
	Layers      int     `json:"layers"`
	Group       int     `json:"group"`
}

type model struct {
	Steps int `json:"steps"`
	Time  struct {
		Sigmas []float64 `json:"sigmas"`
		Mods   []int     `json:"mods"`
		Final  []int     `json:"final"`
	} `json:"time"`
}

func readF32(path string) []float32 {
	b, err := os.ReadFile(path)
	if err != nil {
		log.Fatal(err)
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

func bf16(x float32) uint16 {
	b := math.Float32bits(x)
	if b&0x7fffffff > 0x7f800000 {
		return uint16(b>>16) | 0x40
	}
	return uint16((b + 0x7fff + (b>>16)&1) >> 16)
}

func toBF16(xs []float32) []byte {
	b := make([]byte, 2*len(xs))
	for i, x := range xs {
		binary.LittleEndian.PutUint16(b[2*i:], bf16(x))
	}
	return b
}

func fromBF16(b []byte) []float32 {
	out := make([]float32, len(b)/2)
	for i := range out {
		out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[2*i:])) << 16)
	}
	return out
}

// angles is IRON's RoPE table (rows x head_dim, cos and sin interleaved) of positions pos (rows x 3):
// each axis's frequencies theta^(-2k / d) (iron_dit.rope_angles).
func (c config) angles(pos [][3]float64) []float32 {
	var freqs []float64
	var axis []int
	for a, d := range c.Axes {
		for k := 0; k < d; k += 2 {
			freqs = append(freqs, 1/math.Pow(c.Theta, float64(k)/float64(d)))
			axis = append(axis, a)
		}
	}
	out := make([]float32, len(pos)*c.HeadDim)
	for r, p := range pos {
		for i, f := range freqs {
			a := p[axis[i]] * f
			out[r*c.HeadDim+2*i] = float32(math.Cos(a))
			out[r*c.HeadDim+2*i+1] = float32(math.Sin(a))
		}
	}
	return out
}

// positions: the caption slot's rows (1 + i, 0, 0) and the image's (L + 1, h, w), L the caption's
// real rows rounded up to 32, the image's pads at 0 (iron_ming_dit's).
func (c config) positions(caption int) (img, cap [][3]float64) {
	L := (caption + 31) / 32 * 32
	gw := c.Width / 16
	img = make([][3]float64, c.ImageRows)
	for r := 0; r < c.Tokens; r++ {
		img[r] = [3]float64{float64(L + 1), float64(r / gw), float64(r % gw)}
	}
	cap = make([][3]float64, c.CaptionSlot)
	for i := range cap {
		cap[i] = [3]float64{float64(1 + i), 0, 0}
	}
	return img, cap
}

func run(ctx context.Context, g *iron.Graph, in map[string][]byte, values map[string]int64) []byte {
	for k, v := range in {
		if err := g.SetInput(k, v); err != nil {
			log.Fatalf("%s: %v", k, err)
		}
	}
	if err := g.Run(ctx, values); err != nil {
		log.Fatal(err)
	}
	outs := g.Outputs()
	b, err := g.Output(outs[len(outs)-1].Name)
	if err != nil {
		log.Fatal(err)
	}
	return append([]byte(nil), b...)
}

func main() {
	dir := flag.String("dit", "", "the export of tools/amd/iron_ming_dit.py")
	connPath := flag.String("conn", "", "the connector's rows (256 x 2560 float32; default the export's connector.f32)")
	size := flag.String("size", "", "the picture's size WxH (default the export's first)")
	hidden := flag.String("hidden", "", "the text encoder's hidden states: PREFIX5.f32, PREFIX12.f32, PREFIX20.f32")
	tokens := flag.Int("tokens", 0, "the prompt's tokens (the hidden states' rows)")
	noisePath := flag.String("noise", "", "the initial latents (16 x H/8 x W/8 float32)")
	outPath := flag.String("out", "ming.png", "the picture")
	dump := flag.String("dump", "", "write the final latents (float32) here")
	flag.Parse()
	ctx := context.Background()

	// part is the directory of a graph for the size: sizes/WxH/name where the export has it, else
	// the first size's (dit_in, noise and dit_out of as many padded rows)
	part := func(name string) string {
		if *size == "" {
			return name
		}
		sized := filepath.Join("sizes", *size, name)
		if _, err := os.Stat(filepath.Join(*dir, sized, "manifest.json")); err == nil {
			return sized
		}
		return name
	}
	if *connPath == "" {
		*connPath = filepath.Join(*dir, "connector.f32")
	}
	var mf struct {
		Config config `json:"config"`
	}
	gm, err := iron.ReadGraphManifest(filepath.Join(*dir, part("blocks")))
	if err != nil {
		log.Fatal(err)
	}
	if err := json.Unmarshal(gm.Meta, &mf); err != nil {
		log.Fatal(err)
	}
	c := mf.Config
	var md model
	b, err := os.ReadFile(filepath.Join(*dir, "model.json"))
	if err != nil {
		log.Fatal(err)
	}
	if err := json.Unmarshal(b, &md); err != nil {
		log.Fatal(err)
	}
	E, N, P, T, L := c.Hidden, c.Tokens, c.ImageRows, c.CaptionSlot, c.Latent
	nTok := *tokens
	if nTok > T-c.Connector {
		log.Fatalf("%d tokens: the caption slot takes %d", nTok, T-c.Connector)
	}
	tf := readF32(filepath.Join(*dir, "time.f32"))
	steps, nb := md.Time.Mods[0], md.Time.Mods[1]
	modsAt := func(step, blk int) []float32 { // block blk's four rows at step
		o := ((step*nb + blk) * 4) * E
		return tf[o : o+4*E]
	}
	finalAt := func(step int) []float32 {
		o := steps*nb*4*E + step*E
		return tf[o : o+E]
	}

	dev, err := bonsaiai.Open(ctx, bonsaiai.WithVendor(bonsaiai.VendorAMD))
	if err != nil {
		log.Fatal(err)
	}
	defer dev.Close()
	open := func(name string, swap bool) *iron.Graph {
		g, err := iron.OpenGraphWith(ctx, dev, filepath.Join(*dir, name), iron.GraphOptions{SwapVariants: swap, Barrier: true})
		if err != nil {
			log.Fatalf("%s: %v", name, err)
		}
		return g
	}

	// the caption, once
	t0 := time.Now()
	conn := readF32(*connPath)
	h := make([]float32, (T-c.Connector)*c.VlmDim)
	for j, layer := range []int{5, 12, 20} {
		hs := readF32(fmt.Sprintf("%s%d.f32", *hidden, layer))
		D := len(hs) / nTok
		for r := 0; r < nTok; r++ {
			copy(h[r*c.VlmDim+j*D:r*c.VlmDim+(j+1)*D], hs[r*D:(r+1)*D])
		}
	}
	nCap := c.Connector + nTok
	imgPos, capPos := c.positions(nCap)
	cg := open("caption", false)
	capRows := run(ctx, cg, map[string][]byte{"conn": toBF16(conn), "h": toBF16(h), "angles": toBF16(c.angles(capPos))},
		map[string]int64{"nk": int64(nCap)})
	cg.Close()
	log.Printf("caption: %d rows in %.2f s", nCap, time.Since(t0).Seconds())

	// the steps
	in, noise, blocks, out := open(part("dit_in"), false), open(part("noise"), true), open(part("blocks"), true), open(part("dit_out"), false)
	closeDit := func() { // before the VAE: its stages' buffers are the peak with the DiT's beside them
		for _, g := range []*iron.Graph{in, noise, blocks, out} {
			g.Close()
		}
	}
	imgAng := toBF16(c.angles(imgPos))
	jointAng := toBF16(c.angles(append(append([][3]float64{}, imgPos...), capPos...)))
	gw, gh := c.Width/16, c.Height/16
	Hl, Wl := 2*gh, 2*gw
	x := readF32(*noisePath) // (16, Hl, Wl)
	if len(x) != 16*Hl*Wl {
		log.Fatalf("noise: %d values for 16 x %d x %d", len(x), Hl, Wl)
	}
	patchify := func(lat []float32) []float32 { // (N, 64): token (h, w), feature (ph * 2 + pw) * 16 + ch
		pt := make([]float32, P*L)
		for t := 0; t < N; t++ {
			hh, ww := t/gw, t%gw
			for ph := 0; ph < 2; ph++ {
				for pw := 0; pw < 2; pw++ {
					for ch := 0; ch < 16; ch++ {
						pt[t*L+(ph*2+pw)*16+ch] = lat[(ch*Hl+2*hh+ph)*Wl+2*ww+pw]
					}
				}
			}
		}
		return pt
	}
	unpatch := func(v []float32, lat []float32) { // into (16, Hl, Wl)
		for t := 0; t < N; t++ {
			hh, ww := t/gw, t%gw
			for ph := 0; ph < 2; ph++ {
				for pw := 0; pw < 2; pw++ {
					for ch := 0; ch < 16; ch++ {
						lat[(ch*Hl+2*hh+ph)*Wl+2*ww+pw] = v[t*L+(ph*2+pw)*16+ch]
					}
				}
			}
		}
	}
	group := func(g *iron.Graph, x []byte, first, n int, ang []byte, nk, step int) []byte {
		for gi := 0; gi < max(g.Variants(), 1); gi++ {
			if g.Variants() > 0 {
				if err := g.Use(gi); err != nil {
					log.Fatal(err)
				}
			}
			var m []float32
			for j := 0; j < n; j++ {
				m = append(m, modsAt(step, first+gi*n+j)...)
			}
			x = run(ctx, g, map[string][]byte{"x": x, "mods": toBF16(m), "angles": ang}, map[string]int64{"nk": int64(nk)})
		}
		return x
	}
	sig := md.Time.Sigmas
	v := make([]float32, len(x))
	for i := 0; i+1 < len(sig); i++ {
		if sig[i+1] == sig[i] { // Ming's last step: from 0 to 0
			continue
		}
		ts := time.Now()
		img := run(ctx, in, map[string][]byte{"x": toBF16(patchify(x))}, nil)
		img = group(noise, img, 0, c.Refiners, imgAng, N, i)
		joint := append(img, capRows...)
		joint = group(blocks, joint, c.Refiners, c.Group, jointAng, N+nCap, i)
		vb := run(ctx, out, map[string][]byte{"x": joint[:2*P*E], "scale": toBF16(finalAt(i))}, nil)
		unpatch(fromBF16(vb), v)
		dt := float32(sig[i+1] - sig[i])
		for j := range x { // the pipeline's step on -output
			x[j] -= dt * v[j]
		}
		log.Printf("step %d: sigma %.4f -> %.4f in %.2f s", i, sig[i], sig[i+1], time.Since(ts).Seconds())
	}
	if *dump != "" {
		bs := make([]byte, 4*len(x))
		for i, f := range x {
			binary.LittleEndian.PutUint32(bs[4*i:], math.Float32bits(f))
		}
		os.WriteFile(*dump, bs, 0o644)
	}
	closeDit()
	tv := time.Now()
	vae, err := anima.OpenVAE(ctx, dev, filepath.Join(*dir, part("vae")))
	if err != nil {
		log.Fatal(err)
	}
	pic, err := vae.Decode(ctx, x)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("vae: %.2f s; all %.1f s", time.Since(tv).Seconds(), time.Since(t0).Seconds())
	f, err := os.Create(*outPath)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	if err := png.Encode(f, pic); err != nil {
		log.Fatal(err)
	}
}
