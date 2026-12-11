package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"log"
	"math"
	"os"
	"sort"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/finish"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// f35Run runs a dense Qwen3.5-4B (the release in dir) on FastFlowLM's Qwen3.5-4B decode overlays
// (layer.xclbin and lm_head_q4k.xclbin in xdir) over the text at path, a decode step a token: the
// logits after the first split tokens and each one more to out (ids to out.ids), then the steps'
// times.
func f35Run(ctx context.Context, dev *bonsaiai.Device, xdir, dir, path, out string, bos int32, split, max int) {
	kr, err := dev.Kernel()
	if err != nil {
		log.Fatal(err)
	}
	load := func(name string) *bonsaiai.Kernel {
		p, err := kr.Load(ctx, bonsaiai.ProgramSource{Path: xdir + "/" + name})
		if err != nil {
			log.Fatal(err)
		}
		k, err := p.Kernel(p.Kernels()[0])
		if err != nil {
			log.Fatal(err)
		}
		return k
	}
	kL, kH := load("layer.xclbin"), load("lm_head_q4k.xclbin")
	t0 := time.Now()
	m, err := flmdec.LoadF35(ctx, dev, kL, kH, dir, *cacheDir, 4096, os.Getenv("FLMDEC_IMATRIX"))
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()
	if sw := os.Getenv("FLMDEC_SWITCHES"); sw != "" {
		b, err := os.ReadFile(sw)
		if err != nil {
			log.Fatal(err)
		}
		if err := m.UseSwitches(b); err != nil {
			log.Fatal(err)
		}
		fmt.Println("the head as a guest of the layer's context")
	}
	if os.Getenv("FLMDEC_PREFILL") != "" {
		km := load("mm_acc16.xclbin")
		sw, err := os.ReadFile(xdir + "/qwen3_5_acc16.switches")
		if err != nil {
			log.Fatal(err)
		}
		if err := m.UsePrompt(km, sw, 2048); err != nil {
			log.Fatal(err)
		}
		fmt.Println("prompts on the acc16 prompt path")
	}
	fmt.Printf("loaded in %.1f s\n", time.Since(t0).Seconds())
	tok, err := tokenizer.Load(dir + "/tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	text, err := os.ReadFile(path)
	if err != nil {
		log.Fatal(err)
	}
	ids := append([]int32{bos}, tok.Encode(string(text))...)
	ids = ids[:min(len(ids), split+max)]
	var f *os.File
	if out != "" {
		f, _ = os.Create(out)
		defer f.Close()
		idf, _ := os.Create(out + ".ids")
		binary.Write(idf, binary.LittleEndian, ids)
		idf.Close()
	}
	var nll float64
	var times []time.Duration
	start := 0
	var lgP []float32
	if os.Getenv("FLMDEC_PREFILL") != "" {
		tp := time.Now()
		if lgP, err = m.Prompt(ctx, ids[:split]); err != nil {
			log.Fatalf("prompt: %v", err)
		}
		d := time.Since(tp)
		fmt.Printf("prompt of %d tokens in %.3f s (%.0f tokens/s)\n", split, d.Seconds(), float64(split)/d.Seconds())
		for k, v := range m.Prof.Parts {
			fmt.Printf("  %-10s %.3f s\n", k, v.Seconds())
		}
		start = split - 1
	}
	for p := start; p < len(ids)-1; p++ {
		t := time.Now()
		var lg []float32
		var err error
		if p == split-1 && lgP != nil {
			lg = lgP
		} else {
			lg, err = m.Step(ctx, ids[p])
		}
		if err != nil {
			log.Fatalf("step %d: %v", p, err)
		}
		times = append(times, time.Since(t))
		if p == 0 {
			top := 0
			for i := range lg {
				if lg[i] > lg[top] {
					top = i
				}
			}
			fmt.Printf("step 0: top %d (%q) %.3f\n", top, tok.Decode([]int32{int32(top)}, false), lg[top])
		}
		if p+1 < split {
			continue
		}
		if f != nil {
			binary.Write(f, binary.LittleEndian, lg)
		}
		top := lg[0]
		for _, v := range lg {
			top = float32(math.Max(float64(top), float64(v)))
		}
		var sum float64
		for _, v := range lg {
			sum += math.Exp(float64(v - top))
		}
		nll += math.Log(sum) - float64(lg[ids[p+1]]-top)
	}
	n := len(ids) - split
	fmt.Printf("perplexity %.4f over %d next tokens\n", math.Exp(nll/float64(n)), n)
	sort.Slice(times, func(i, j int) bool { return times[i] < times[j] })
	fmt.Printf("%d steps: median %.1f ms, p10 %.1f, p90 %.1f; layers %.1f ms, layers+head %.1f ms a step\n", len(times),
		ms(times[len(times)/2]), ms(times[len(times)/10]), ms(times[len(times)*9/10]),
		ms(m.Prof.NPU)/float64(len(times)), ms(m.Prof.Prompt)/float64(len(times)))
}

// f35Export makes a dense Qwen3.5-4B's export for FastFlowLM's overlays from the release in ckpt into
// out as its recipe does (tools/amd/flm_prepare.py's files given: run it first), the finish steps after.
func f35Export(out, ckpt string) {
	steps := []recipe.Step{{Tokenizer: recipe.Strings{"tokenizer.json"}}, {Remove: recipe.Strings{"tokenizer_config.json"}}, {FLM: "qwen35"}}
	t0 := time.Now()
	if err := finish.Run(out, steps, ckpt); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%s finished in %.1f s\n", out, time.Since(t0).Seconds())
}
func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }
