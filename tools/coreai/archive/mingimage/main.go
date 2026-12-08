// Command mingimage draws with Ming-Image-0.2-Design's DiT and VAE on Apple's Neural Engine
// (internal/imagegen/ming), for comparing each part with tools/ref/ref_ming_image.py's float32
// reference:
//
//	go run ./tools/coreai/archive/mingimage convert [-sizes 512x512,1024x1024] [-format lut8] MING_DIR EXPORT
//	go run ./tools/coreai/archive/mingimage decode MING_DIR EXPORT LATENTS.f32 OUT.png
//	go run ./tools/coreai/archive/mingimage run [-size 512] [-steps 12] [-noise noise.f32] [-text DERIVED,TEXT_EXPORT] MING_DIR EXPORT COND OUT
//
// COND is a directory of the reference's cond (scale_embeds.f32, the connector's rows, and
// directvlm.f32 or hidden5/12/20.f32 of the text's rows). With -text the text's rows come from
// the prompt's ids (COND/ids.json) through the text encoder (tools/coreai/archive/minghidden's export) and
// proj_directvlm on the Neural Engine. OUT gets step<i>.f32, latents.f32 and image.png.
package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/png"
	"log"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming"
	"github.com/shibukawa/bonsaiai/internal/llm"
)

func main() {
	log.SetFlags(0)
	if len(os.Args) < 2 {
		usage()
	}
	ctx := context.Background()
	switch os.Args[1] {
	case "convert":
		fs := flag.NewFlagSet("convert", flag.ExitOnError)
		sizes := fs.String("sizes", "512x512", "picture sizes, comma separated")
		caps := fs.String("caps", "512", "caption buckets, comma separated")
		format := fs.String("format", "lut8", "the DiT's format")
		group := fs.Int("group", 0, "the DiT's blocks a program (mil.DitGroups; 0: ImageOptions' default)")
		edits := fs.String("edits", "", "edit sizes, comma separated (WxH)")
		only := fs.String("only", "", "write only the programs whose names hold this (a check of one part)")
		stats := fs.String("stats", "", "the DiT's activation statistics (ref_ming_image.py dit --stats): lut8 tables fitted to them")
		fs.Parse(os.Args[2:])
		if fs.NArg() != 2 {
			usage()
		}
		o := ming.ImageOptions{DitFormat: *format, Group: *group, Stats: *stats, Only: *only}
		for _, s := range strings.Split(*sizes, ",") {
			var w, h int
			if _, err := fmt.Sscanf(s, "%dx%d", &w, &h); err != nil {
				log.Fatalf("size %q", s)
			}
			o.Sizes = append(o.Sizes, [2]int{w, h})
		}
		for _, s := range strings.Split(*edits, ",") {
			var w, h int
			if _, err := fmt.Sscanf(s, "%dx%d", &w, &h); err == nil {
				o.Edits = append(o.Edits, [2]int{w, h})
			}
		}
		for _, s := range strings.Split(*caps, ",") {
			var c int
			if _, err := fmt.Sscan(s, &c); err == nil {
				o.CapRows = append(o.CapRows, c)
			}
		}
		t := time.Now()
		if err := ming.ConvertImage(fs.Arg(0), fs.Arg(1), o, os.Stderr); err != nil {
			log.Fatal(err)
		}
		log.Printf("converted in %.0f s", time.Since(t).Seconds())
	case "check-edit": // the vision tower and the VAE's encoder against an edit's reference (ref_ming_image.py cond --image, dit)
		if len(os.Args) != 6 {
			usage()
		}
		root, export, ref := os.Args[2], os.Args[3], os.Args[4]
		var size int
		fmt.Sscan(os.Args[5], &size)
		p := open(ctx, root, export)
		f, err := os.Open(filepath.Join(ref, "input.png"))
		if err != nil {
			log.Fatal(err)
		}
		img, err := png.Decode(f)
		f.Close()
		if err != nil {
			log.Fatal(err)
		}
		rel := func(name string, got []float32) {
			want, _ := read(filepath.Join(ref, name))
			var num, den float64
			for i := range want {
				d := float64(got[i] - want[i])
				num += d * d
				den += float64(want[i]) * float64(want[i])
			}
			log.Printf("%s: rel %.4f (%d values)", name, math.Sqrt(num/den), len(want))
		}
		t := time.Now()
		in, err := p.Vision(ctx, ming.CenterSquare(img))
		if err != nil {
			log.Fatal(err)
		}
		log.Printf("the vision tower in %.2f s", time.Since(t).Seconds())
		rel("image_embeds.f32", in.Rows)
		t = time.Now()
		z, err := p.EncodeRef(ctx, ming.RefPixels(ming.CenterSquare(img), size, size), size, size)
		if err != nil {
			log.Fatal(err)
		}
		log.Printf("the VAE's encoder in %.2f s", time.Since(t).Seconds())
		rel("ref_latents.f32", z)
	case "vit-cpu": // the vision tower's first programs as Core ML packages on the CPU interpreter (float32), each output dumped
		if len(os.Args) != 6 {
			usage()
		}
		root, dir, ref := os.Args[2], os.Args[3], os.Args[4]
		var n int
		fmt.Sscan(os.Args[5], &n)
		f, err := os.Open(filepath.Join(ref, "input.png"))
		if err != nil {
			log.Fatal(err)
		}
		img, err := png.Decode(f)
		f.Close()
		if err != nil {
			log.Fatal(err)
		}
		if err := ming.VisionCPU(ctx, root, dir, ming.CenterSquare(img), n); err != nil {
			log.Fatal(err)
		}
	case "decode":
		if len(os.Args) != 6 {
			usage()
		}
		p := open(ctx, os.Args[2], os.Args[3])
		lat, shape := read(os.Args[4])
		w, h := 8*shape[len(shape)-1], 8*shape[len(shape)-2]
		img, err := p.Decode(ctx, lat, w, h)
		if err != nil {
			log.Fatal(err)
		}
		writePNG(os.Args[5], ming.Picture(img, w, h))
	case "run":
		fs := flag.NewFlagSet("run", flag.ExitOnError)
		size := fs.Int("size", 512, "the picture's side")
		steps := fs.Int("steps", 12, "steps")
		noisePath := fs.String("noise", "", "the starting latents (float32 16 x h/8 x w/8); else Gaussian of -seed")
		seed := fs.Uint64("seed", 42, "the noise's seed")
		text := fs.String("text", "", "DERIVED,TEXT_EXPORT: the caption from the text encoder and the connector")
		edit := fs.String("edit", "", "with -text: an edit of this image (COND/ids.json then holds its patch tokens)")
		hostExperts := fs.Bool("host-experts", false, "with -text, Ling's experts on the CPU even where the text export has their programs")
		refCaption := fs.Bool("ref-c1", false, "with -text, the connector's rows from COND (the text's rows alone from the text encoder)")
		fs.Parse(os.Args[2:])
		if fs.NArg() != 4 {
			usage()
		}
		root, export, cond, out := fs.Arg(0), fs.Arg(1), fs.Arg(2), fs.Arg(3)
		var editImage image.Image
		if err := os.MkdirAll(out, 0o755); err != nil {
			log.Fatal(err)
		}
		dev := device(ctx)
		defer dev.Close()
		p, err := ming.OpenImage(dev, export, root, os.Stderr)
		if err != nil {
			log.Fatal(err)
		}
		c1, _ := read(filepath.Join(cond, "scale_embeds.f32"))
		var c ming.NECond
		c.C1 = c1
		switch {
		case *text != "":
			derived, te, _ := strings.Cut(*text, ",")
			var ids []int32
			b, err := os.ReadFile(filepath.Join(cond, "ids.json"))
			if err == nil {
				err = json.Unmarshal(b, &ids)
			}
			if err != nil {
				log.Fatal(err)
			}
			enc, err := ming.OpenText(dev, te, derived, os.Stderr)
			if err != nil {
				log.Fatal(err)
			}
			enc.HostExperts = *hostExperts
			queries, err := p.LearnedQueries()
			if err != nil {
				log.Fatal(err)
			}
			t := time.Now()
			var in *ming.InputImage
			if *edit != "" {
				f, err := os.Open(*edit)
				if err != nil {
					log.Fatal(err)
				}
				img, err := png.Decode(f)
				f.Close()
				if err != nil {
					log.Fatal(err)
				}
				editImage = ming.CenterSquare(img)
				if in, err = p.Vision(ctx, editImage); err != nil {
					log.Fatal(err)
				}
			}
			h, last, err := enc.EncodeImage(ctx, ids, queries, in)
			enc.Close()
			if err != nil {
				log.Fatal(err)
			}
			log.Printf("the text encoder: %d tokens and %d queries in %.2f s", len(ids), ming.Queries, time.Since(t).Seconds())
			if !*refCaption {
				t = time.Now()
				if c.C1, err = p.Connector(ctx, last); err != nil {
					log.Fatal(err)
				}
				log.Printf("the connector in %.2f s", time.Since(t).Seconds())
				write(filepath.Join(out, "scale_embeds.f32"), c.C1)
			}
			if c.C2, err = p.Directvlm(ctx, h, len(ids)); err != nil {
				log.Fatal(err)
			}
			c.N = len(ids)
			write(filepath.Join(out, "directvlm.f32"), c.C2)
		default:
			c2, shape := read(filepath.Join(cond, "directvlm.f32"))
			c.C2, c.N = c2, shape[0]
		}
		H8 := *size / 8
		var noise []float32
		if *noisePath != "" {
			noise, _ = read(*noisePath)
		} else {
			r := rand.New(rand.NewPCG(*seed, 0x6d696e67))
			noise = make([]float32, 16*H8*H8)
			for i := range noise {
				noise[i] = float32(r.NormFloat64())
			}
		}
		write(filepath.Join(out, "noise.f32"), noise)
		var ref []float32
		if editImage != nil {
			if ref, err = p.EncodeRef(ctx, ming.RefPixels(editImage, *size, *size), *size, *size); err != nil {
				log.Fatal(err)
			}
			write(filepath.Join(out, "ref_latents.f32"), ref)
		}
		lat, err := p.GenerateEdit(ctx, c, *size, *size, noise, ref, *steps, func(i int, l []float32) {
			write(filepath.Join(out, fmt.Sprintf("step%d.f32", i)), l)
		})
		if err != nil {
			log.Fatal(err)
		}
		write(filepath.Join(out, "latents.f32"), lat)
		img, err := p.Decode(ctx, lat, *size, *size)
		if err != nil {
			log.Fatal(err)
		}
		writePNG(filepath.Join(out, "image.png"), ming.Picture(img, *size, *size))
	default:
		usage()
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: mingimage convert [-sizes WxH,...] [-format lut8] MING_DIR EXPORT | decode MING_DIR EXPORT LATENTS.f32 OUT.png | run [-size 512] [-steps 12] [-noise F] [-text DERIVED,TEXT_EXPORT] MING_DIR EXPORT COND OUT")
	os.Exit(2)
}

func device(ctx context.Context) *bonsaiai.Device {
	dev, _, err := llm.OpenDevice(ctx, llm.BackendCoreAI, cache.Root(), bonsaiai.WithPlacement(bonsaiai.PlacementStrict))
	if err != nil {
		log.Fatal(err)
	}
	return dev
}

func open(ctx context.Context, root, export string) *ming.NEPipeline {
	p, err := ming.OpenImage(device(ctx), export, root, os.Stderr)
	if err != nil {
		log.Fatal(err)
	}
	return p
}

// read reads a float32 file and its shape (NAME.json beside it, as the reference writes).
func read(path string) ([]float32, []int) {
	b, err := os.ReadFile(path)
	if err != nil {
		log.Fatal(err)
	}
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	var shape []int
	if sb, err := os.ReadFile(strings.TrimSuffix(path, ".f32") + ".json"); err == nil {
		json.Unmarshal(sb, &shape)
	}
	return v, shape
}

func write(path string, v []float32) {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		log.Fatal(err)
	}
}

func writePNG(path string, img *image.RGBA) {
	f, err := os.Create(path)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	if err := png.Encode(f, img); err != nil {
		log.Fatal(err)
	}
	log.Printf("wrote %s", path)
}
