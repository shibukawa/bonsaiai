// Command minghidden runs Ming-Image's language model (Ling) as its text encoder on Apple's
// Neural Engine through Core AI (internal/imagegen/ming), and writes the hidden states the image
// model reads for comparing with Ming's own code: the Mac's counterpart of tools/amd/dev/minghidden.
//
//	go run ./tools/coreai/archive/minghidden derive MING_MLLM DERIVED   # experts to MXFP4 (34 GB read, 9 GB written)
//	go run ./tools/coreai/archive/minghidden convert DERIVED EXPORT     # the programs (text.json)
//	go run ./tools/coreai/archive/minghidden run [-cpu] DERIVED EXPORT IDS.json OUT
//
// MING_MLLM is Ming-Image-0.2-Design's mllm/ folder, or hf:inclusionAI/Ming-Image-0.2-Design[@REV]
// to read it from Hugging Face a layer at a time. IDS.json is a list of prompts' token ids; OUT
// gets p<k>-hidden<i>.f32 (rows x hidden float32) for each prompt k and hidden state i. -cpu runs
// the programs with the CPU interpreter in float32 (slow) in place of the Neural Engine.
package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/palette"
)

func main() {
	log.SetFlags(0)
	if len(os.Args) < 2 {
		usage()
	}
	ctx := context.Background()
	switch os.Args[1] {
	case "derive":
		if len(os.Args) != 4 {
			usage()
		}
		src, from := source(ctx, os.Args[2])
		if err := ming.DeriveMXFP4(src, from, os.Args[3], os.Stderr); err != nil {
			log.Fatal(err)
		}
	case "lut4": // experts palettized for tools/ref/ref_ming_ling.py --lut4
		if len(os.Args) != 5 {
			usage()
		}
		modes := map[string]palette.Mode{"uniform": palette.Uniform, "kmeans": palette.KMeansMinMax}
		mode, ok := modes[os.Args[4]]
		if !ok {
			log.Fatal("lut4 MING_MLLM OUT uniform|kmeans")
		}
		src, _ := source(ctx, os.Args[2])
		if err := ming.ExpertsLUT4(src, os.Args[3], mode, os.Stderr); err != nil {
			log.Fatal(err)
		}
	case "convert":
		fs := flag.NewFlagSet("convert", flag.ExitOnError)
		rows := fs.String("rows", "", "prompt lengths, comma separated (default 128,512,2048)")
		format := fs.String("format", "lut8", "the projections' format")
		backend := fs.String("backend", "coreai", "coreai, or coreml for run -cpu")
		expertsFrom := fs.String("experts", "", "Ming's mllm/ (or its folder): the routed experts as programs of the Neural Engine in lut4")
		fs.Parse(os.Args[2:])
		if fs.NArg() != 2 {
			usage()
		}
		o := ming.TextOptions{Format: *format, Backend: *backend}
		if *expertsFrom != "" {
			o.Experts, _ = source(context.Background(), *expertsFrom)
		}
		for _, s := range strings.Split(*rows, ",") {
			var r int
			if _, err := fmt.Sscan(s, &r); err == nil {
				o.Rows = append(o.Rows, r)
			}
		}
		t := time.Now()
		if err := ming.ConvertText(fs.Arg(0), fs.Arg(1), o, os.Stderr); err != nil {
			log.Fatal(err)
		}
		log.Printf("converted in %.0f s", time.Since(t).Seconds())
	case "run":
		fs := flag.NewFlagSet("run", flag.ExitOnError)
		cpu := fs.Bool("cpu", false, "the CPU interpreter in float32 in place of the Neural Engine")
		fs.Parse(os.Args[2:])
		if fs.NArg() != 4 {
			usage()
		}
		run(ctx, fs.Arg(0), fs.Arg(1), fs.Arg(2), fs.Arg(3), *cpu)
	default:
		usage()
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: minghidden derive MING_MLLM DERIVED | convert [-rows 128,512,2048] [-backend coreml] [-experts MING] DERIVED EXPORT | run [-cpu] DERIVED EXPORT IDS.json OUT")
	os.Exit(2)
}

// source is Ming's mllm/ as a directory, or on Hugging Face (hf:OWNER/NAME[@REV]).
func source(ctx context.Context, s string) (ming.Source, string) {
	if repo, ok := strings.CutPrefix(s, "hf:"); ok {
		base, rev, _ := strings.Cut(repo, "@")
		src := qwen35.NewHTTPSource(ctx, base)
		src.Revision = rev
		return ming.Sub(src, "mllm"), s
	}
	abs, err := filepath.Abs(s)
	if err != nil {
		log.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(abs, "mllm", "config.json")); err == nil {
		abs = filepath.Join(abs, "mllm")
	}
	return qwen35.DirSource(abs), abs
}

func run(ctx context.Context, derived, export, idsPath, out string, cpu bool) {
	var prompts [][]int32
	b, err := os.ReadFile(idsPath)
	if err != nil {
		log.Fatal(err)
	}
	if err := json.Unmarshal(b, &prompts); err != nil {
		log.Fatal(err)
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		log.Fatal(err)
	}
	var dev *bonsaiai.Device
	if !cpu {
		if dev, _, err = llm.OpenDevice(ctx, llm.BackendCoreAI, cache.Root(), bonsaiai.WithPlacement(bonsaiai.PlacementStrict)); err != nil {
			log.Fatal(err)
		}
		defer dev.Close()
	}
	t0 := time.Now()
	t, err := ming.OpenText(dev, export, derived, os.Stderr)
	if err != nil {
		log.Fatal(err)
	}
	defer t.Close()
	log.Printf("opened in %.1f s", time.Since(t0).Seconds())
	for k, ids := range prompts {
		t1 := time.Now()
		h, err := t.Encode(ctx, ids)
		if err != nil {
			log.Fatal(err)
		}
		el := time.Since(t1)
		var keys []int
		for i := range h {
			keys = append(keys, i)
		}
		sort.Ints(keys)
		for _, i := range keys {
			bs := make([]byte, 4*len(h[i]))
			for j, x := range h[i] {
				binary.LittleEndian.PutUint32(bs[4*j:], math.Float32bits(x))
			}
			if err := os.WriteFile(filepath.Join(out, fmt.Sprintf("p%d-hidden%d.f32", k, i)), bs, 0o644); err != nil {
				log.Fatal(err)
			}
		}
		log.Printf("prompt %d: %d tokens in %.2f s (programs %.2f s, experts %.2f s)", k, len(ids), el.Seconds(), t.Programs.Seconds(), t.Experts.Seconds())
	}
}
