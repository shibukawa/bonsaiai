// Command mingexperts probes a MoE layer of Ming-Image's Ling with its routed experts on the
// Neural Engine as constants in lut4 (mil.ExpertsPart): the program's size, its load, a call's
// time at each slot size, and its outputs against float32 with the checkpoint's bf16 weights.
//
//	go run ./tools/coreai/archive/mingexperts MING_MLLM DERIVED LAYER OUT [ROWS...]
package main

import (
	"context"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/cache"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming"
	"github.com/shibukawa/bonsaiai/internal/imagegen/ming/mil"
	"github.com/shibukawa/bonsaiai/internal/llm"
	"github.com/shibukawa/bonsaiai/internal/llm/qwen35"
	"github.com/shibukawa/bonsaiai/internal/llm/runner"
)

// evicted times a load of path#r16 after the programs of others (another export's, held open
// together) have pushed it out of the Neural Engine.
func evicted(ctx context.Context, dev *bonsaiai.Device, path string, others []string) {
	var held []runner.Program
	for _, o := range others {
		p, err := runner.Open(ctx, dev, o)
		if err != nil {
			log.Printf("%s: %v", o, err)
			continue
		}
		held = append(held, p)
	}
	t := time.Now()
	p, err := runner.Open(ctx, dev, path+"#r16")
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("load after %d other programs: %.2f s", len(held), time.Since(t).Seconds())
	p.Close()
	for _, h := range held {
		h.Close()
	}
}

func main() {
	log.SetFlags(0)
	if len(os.Args) < 5 {
		log.Fatal("usage: mingexperts MING_MLLM DERIVED LAYER OUT [ROWS...]")
	}
	mllm, derived, out := os.Args[1], os.Args[2], os.Args[4]
	layer, _ := strconv.Atoi(os.Args[3])
	rowsList := []int{8, 16, 32}
	if len(os.Args) > 5 {
		rowsList = nil
		for _, a := range os.Args[5:] {
			r, _ := strconv.Atoi(a)
			rowsList = append(rowsList, r)
		}
	}
	raw, err := os.ReadFile(filepath.Join(derived, "config.json"))
	if err != nil {
		log.Fatal(err)
	}
	l, err := mil.ParseLing(raw)
	if err != nil {
		log.Fatal(err)
	}
	src := qwen35.DirSource(mllm)
	t := time.Now()
	gu, dn, err := ming.LayerExperts(src, layer)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("read layer %d's experts in %.1f s", layer, time.Since(t).Seconds())
	path := filepath.Join(out, fmt.Sprintf("experts_%02d.aimodel", layer))
	if _, err := os.Stat(path); err != nil {
		os.MkdirAll(out, 0o755)
		w, err := llm.OpenWeights(filepath.Join(derived, "model.safetensors.index.json"), &llm.Arch{Name: "ming"})
		if err != nil {
			log.Fatal(err)
		}
		var fns []llm.AIFunction
		for _, r := range rowsList {
			fns = append(fns, llm.AIFunction{Name: fmt.Sprintf("r%d", r), Model: mil.ExpertsPart(l, layer, r, gu, dn),
				Options: llm.Options{Backend: llm.BackendCoreAI, Format: "lut4", Group: 16, Quant: "kmeans-minmax"}})
		}
		t = time.Now()
		if _, err := llm.WriteAIFunctions(path, w, fns); err != nil {
			log.Fatal(err)
		}
		w.Close()
		log.Printf("wrote %s in %.0f s (%.2f GB)", path, time.Since(t).Seconds(), float64(llm.PartBytes(path))/1e9)
	}
	ctx := context.Background()
	dev, _, err := llm.OpenDevice(ctx, llm.BackendCoreAI, cache.Root(), bonsaiai.WithPlacement(bonsaiai.PlacementStrict))
	if err != nil {
		log.Fatal(err)
	}
	defer dev.Close()
	if ev := os.Getenv("MINGEXPERTS_EVICT"); ev != "" {
		var others []string
		for _, n := range []string{"dit_00", "dit_05", "dit_10", "dit_15"} {
			others = append(others, filepath.Join(ev, n+".aimodel#s512x512_c384"))
		}
		evicted(ctx, dev, path, others)
		return
	}
	E, H, I := l.Experts, l.Hidden, l.Inter
	r := rand.New(rand.NewPCG(1, 2))
	for _, rows := range rowsList {
		t = time.Now()
		p, err := runner.Open(ctx, dev, path+fmt.Sprintf("#r%d", rows))
		if err != nil {
			log.Fatal(err)
		}
		load := time.Since(t)
		x := make([]float32, E*rows*H)
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		var y []float32
		var best time.Duration
		for k := range 5 {
			t = time.Now()
			if y, err = p.Run(ctx, map[string][]float32{"x": x}); err != nil {
				log.Fatal(err)
			}
			if d := time.Since(t); k == 0 || d < best {
				best = d
			}
		}
		onNPU := p.OnNPU()
		// against float32 with the bf16 weights, a few experts
		var num, den float64
		for _, e := range []int{0, 99, 255} {
			for j := range rows {
				xr := x[(e*rows+j)*H : (e*rows+j+1)*H]
				a := make([]float64, I)
				for i := range I {
					var g, u float64
					for c, v := range xr {
						g += float64(gu[(e*2*I+i)*H+c]) * float64(v)
						u += float64(gu[(e*2*I+I+i)*H+c]) * float64(v)
					}
					a[i] = g / (1 + math.Exp(-g)) * u
				}
				for h := range H {
					var s float64
					for i := range I {
						s += float64(dn[(e*H+h)*I+i]) * a[i]
					}
					d := float64(y[(e*rows+j)*H+h]) - s
					num += d * d
					den += s * s
				}
			}
		}
		p.Close()
		_ = onNPU
		log.Printf("rows %d: load %.2f s, a call %.2f ms (%.2f ms a row a layer with every slot full), on the NPU %v, rel. error %.4f",
			rows, load.Seconds(), float64(best.Microseconds())/1e3, float64(best.Microseconds())/1e3/float64(rows*E/l.TopK), onNPU, math.Sqrt(num/den))
	}
}
