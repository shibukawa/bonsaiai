package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"runtime/pprof"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// f35Draft checks the DFlash2 drafter on the export in dir with the drafter in drafter: its device
// paths against the host (DrafterSelfCheck), then a greedy answer to the chat turn of the text at
// path, n tokens by decode steps, and the same by drafts and checks: the tokens' agreement, the
// tokens a check, the times.
func f35Draft(ctx context.Context, dev *bonsaiai.Device, dir, drafter, path string, n int) {
	t0 := time.Now()
	m, err := flmdec.OpenF35(ctx, dev, dir, 0)
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()
	if m.VerErr != nil {
		log.Fatalf("verify: %v", m.VerErr)
	}
	if err := m.UseDrafter(drafter); err != nil {
		log.Fatalf("drafter: %v", err)
	}
	fmt.Printf("loaded in %.1f s\n", time.Since(t0).Seconds())
	if os.Getenv("FLMDEC_NOCHECK") == "" {
		rep, err := m.DrafterSelfCheck(ctx)
		if err != nil {
			log.Fatalf("self check: %v", err)
		}
		fmt.Print(rep)
	}
	tok, err := tokenizer.Load(dir + "/tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	text, err := os.ReadFile(path)
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode("<|im_start|>user\n" + string(text) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
	lg, err := m.Prompt(ctx, ids)
	if err != nil {
		log.Fatal(err)
	}
	first := argmax(lg)
	ref := []int32{first}
	ts := time.Now()
	for len(ref) < n+1 {
		l, err := m.Step(ctx, ref[len(ref)-1])
		if err != nil {
			log.Fatal(err)
		}
		ref = append(ref, argmax(l))
	}
	step := time.Since(ts) / time.Duration(n)
	fmt.Printf("decode: %.1f ms a step\n", float64(step.Microseconds())/1000)
	// the prompt again for its taps
	m.Reset()
	if _, err := m.Prompt(ctx, ids); err != nil {
		log.Fatal(err)
	}
	gen := []int32{first}
	cycles := 0
	var td, tc time.Duration
	tstart := time.Now()
	if f := os.Getenv("FLMDEC_CPUPROF"); f != "" {
		pf, _ := os.Create(f)
		pprof.StartCPUProfile(pf)
		defer pprof.StopCPUProfile()
	}
	for len(gen) < n+1 {
		next := gen[len(gen)-1]
		t1 := time.Now()
		drafts, err := m.Draft(ctx, next)
		if err != nil {
			log.Fatalf("draft: %v", err)
		}
		t2 := time.Now()
		blk := append([]int32{next}, drafts...)
		if err := m.Check(ctx, blk); err != nil {
			log.Fatalf("check: %v", err)
		}
		kept := 0
		for r := 0; r < len(blk); r++ {
			pick := argmax(m.CheckRow(r))
			kept = r + 1
			gen = append(gen, pick)
			if r == len(blk)-1 || pick != blk[r+1] {
				break
			}
		}
		if err := m.Commit(kept); err != nil {
			log.Fatal(err)
		}
		td += t2.Sub(t1)
		tc += time.Since(t2)
		cycles++
		if cycles <= 3 {
			fmt.Printf("  cycle %d: drafts %q, kept %d\n", cycles, tok.Decode(drafts, false), kept-1)
		}
	}
	total := time.Since(tstart)
	same := 0
	for same < min(len(gen), len(ref)) && gen[same] == ref[same] {
		same++
	}
	g := len(gen) - 1
	fmt.Printf("drafts: %d tokens in %d cycles (%.2f a cycle), %.1f tokens/s; the same as decode for the first %d\n", g, cycles, float64(g)/float64(cycles), float64(g)/total.Seconds(), same)
	fmt.Printf("  a cycle: draft %.1f ms (catch-up and block), check+commit %.1f ms\n", ms(td)/float64(cycles), ms(tc)/float64(cycles))
	dp, vp := m.DraftProf(), m.VerifyProf()
	fmt.Printf("  drafter: %d drafts %.1f ms each, extend %.1f ms (%d rows), device runs %d (%.1f ms in them)\n", dp.Drafts, ms(dp.Draft)/float64(dp.Drafts), ms(dp.Extend), dp.Extended, dp.Runs, ms(dp.NPU))
	c := float64(vp.Checks)
	fmt.Printf("  checks: host %.1f, layers %.1f, head %.1f, commit %.1f ms\n", ms(vp.Host)/c, ms(vp.Layers)/c, ms(vp.Head)/c, ms(vp.Commit)/c)
	fmt.Printf("decode: %q\ndrafts: %q\n", tok.Decode(ref, false), tok.Decode(gen, false))
}
