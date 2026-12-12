package main

import (
	"context"
	"fmt"
	"log"
	"math"
	"os"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

func argmax(v []float32) int32 {
	b := 0
	for i := range v {
		if v[i] > v[b] {
			b = i
		}
	}
	return int32(b)
}

// f35Verify checks the verify overlay against decode steps on the export in dir: the prompt (a
// chat turn of the text at path) read, n tokens generated greedily by decode steps; then from the
// prompt again, checks of 8 rows with those tokens as drafts (all kept), and with every check's
// fourth draft wrong (3 kept): the rows' picks against the decode's, the logits' differences, the
// times.
func f35Verify(ctx context.Context, dev *bonsaiai.Device, dir, path string, n int) {
	t0 := time.Now()
	m, err := flmdec.OpenF35(ctx, dev, dir, 0)
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()
	if m.VerErr != nil {
		log.Fatalf("verify: %v", m.VerErr)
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
	prompt := "<|im_start|>user\n" + string(text) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
	ids := tok.Encode(prompt)
	lg, err := m.Prompt(ctx, ids)
	if err != nil {
		log.Fatal(err)
	}
	st, err := m.State()
	if err != nil {
		log.Fatal(err)
	}
	p0 := m.Pos()
	// the reference: decode steps
	ref := []int32{argmax(lg)}
	var refLg [][]float32
	ts := time.Now()
	for len(ref) < n+8 {
		l, err := m.Step(ctx, ref[len(ref)-1])
		if err != nil {
			log.Fatal(err)
		}
		refLg = append(refLg, l)
		ref = append(ref, argmax(l))
	}
	step := time.Since(ts) / time.Duration(len(refLg))
	fmt.Printf("decode: %.1f ms a step: %q\n", float64(step.Microseconds())/1000, tok.Decode(ref[:n], false))
	for _, wrong := range []int{-1, 3} {
		if err := m.SetState(p0, st); err != nil {
			log.Fatal(err)
		}
		p0f := m.VerifyProf()
		i := 0 // ref[i] is the next token, not in the cache
		agree, rows, cycles := 0, 0, 0
		var maxd float64
		var tc time.Duration
		for i < n {
			blk := append([]int32(nil), ref[i:i+8]...)
			if wrong >= 0 {
				blk[1+wrong] = (blk[1+wrong] + 1) % 1000
			}
			tt := time.Now()
			if err := m.Check(ctx, blk); err != nil {
				log.Fatalf("check at %d: %v", i, err)
			}
			kept := 0
			for r := 0; r < 8; r++ {
				row := m.CheckRow(r)
				pick := argmax(row)
				want := ref[i+r+1]
				d := 0.0
				for j, v := range refLg[i+r] {
					d = math.Max(d, math.Abs(float64(v-row[j])))
				}
				maxd = math.Max(maxd, d)
				rows++
				if pick == want {
					agree++
				} else if cycles < 3 || r == 0 {
					fmt.Printf("  cycle %d row %d: picked %d %q, decode %d %q (max |dlogit| %.3f)\n", cycles, r, pick, tok.Decode([]int32{pick}, false), want, tok.Decode([]int32{want}, false), d)
				}
				kept = r + 1
				if r == 7 || pick != blk[r+1] {
					break
				}
			}
			if err := m.Commit(kept); err != nil {
				log.Fatal(err)
			}
			tc += time.Since(tt)
			i += kept
			cycles++
		}
		pr := m.VerifyProf()
		name := "right drafts"
		if wrong >= 0 {
			name = fmt.Sprintf("draft %d wrong", wrong+1)
		}
		fmt.Printf("%s: %d tokens in %d checks (%.2f a check), %.1f ms a check (%.1f tokens/s); rows agreeing with decode %d of %d, max |dlogit| %.3f\n",
			name, i, cycles, float64(i)/float64(cycles), ms(tc)/float64(cycles), float64(i)/tc.Seconds(), agree, rows, maxd)
		c := float64(pr.Checks - p0f.Checks)
		fmt.Printf("  a check: host %.1f ms, layers %.1f, head %.1f; commit %.1f (read %.1f, replay %.1f)\n",
			ms(pr.Host-p0f.Host)/c, ms(pr.Layers-p0f.Layers)/c, ms(pr.Head-p0f.Head)/c, ms(pr.Commit-p0f.Commit)/c, ms(pr.Read-p0f.Read)/c, ms(pr.Replay-p0f.Replay)/c)
	}
}
