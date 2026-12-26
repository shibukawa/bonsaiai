package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"log"
	"math"
	"os"
	"runtime/pprof"
	"sort"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/finish"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/recipe"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

// g4Run runs Gemma 4 E4B (the release in dir) on FastFlowLM's Gemma 4 overlays (flmdec.G4) over
// the tokens of tools/ref/ref_gemma4.py's run at ref (REF.ids.bin, REF.hidden.bin, REF.logits.bin):
// each layer's hidden state against Hugging Face's (cosine), the logits' top 1 and KL, then n
// greedy steps more and their times.
func g4Run(ctx context.Context, dev *bonsaiai.Device, dir, ref, cache string, maxL, n, rows int) {
	m, err := flmdec.OpenG4(ctx, dev, dir, cache, maxL, rows)
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()
	s := m.S
	ids := readI32(ref + ".ids.bin")
	hid := readF32(ref + ".hidden.bin")
	lg := readF32(ref + ".logits.bin")
	T, D, V := len(ids), s.D, s.Vocab
	if rows >= 0 {
		g4PromptCheck(ctx, m, ids, hid, lg)
		m.Reset()
		if n < 0 {
			return
		}
	}
	cos := make([][]float64, s.Layers+1)
	hidden := make([][]float32, s.Layers+1)
	for i := range hidden {
		hidden[i] = make([]float32, D)
	}
	var kls []float64
	top := 0
	for t, id := range ids {
		out, err := m.Step(ctx, id, hidden)
		if err != nil {
			log.Fatal(err)
		}
		for l := 0; l <= s.Layers; l++ {
			r := hid[(l*T+t)*D : (l*T+t+1)*D]
			cos[l] = append(cos[l], cosine(hidden[l], r))
		}
		rl := lg[t*V : (t+1)*V]
		if t < 2 {
			mx, nz := float32(0), 0
			for _, v := range out {
				mx = max(mx, float32(math.Abs(float64(v))))
				if v != 0 {
					nz++
				}
			}
			fmt.Printf("t %d: npu logits max|.| %g nonzero %d, first %v; ref first %v\n", t, mx, nz, out[:6], rl[:6])
		}
		if argmaxOf(out) == argmaxOf(rl) {
			top++
		}
		kls = append(kls, kl(rl, out))
	}
	for _, l := range []int{12, 17, 18, 19, 24} {
		if T > 32 {
			break
		}
		fmt.Printf("layer %d in by token:", l)
		for _, v := range cos[l] {
			fmt.Printf(" %.3f", v)
		}
		fmt.Println()
	}
	for l, c := range cos {
		mn, mean := 1.0, 0.0
		for _, v := range c {
			mn = min(mn, v)
			mean += v
		}
		fmt.Printf("layer %2d in: cos mean %.5f min %.5f\n", l, mean/float64(len(c)), mn)
	}
	if len(kls) > 512 {
		for _, r := range [][2]int{{0, 512}, {512, len(kls)}} {
			var m float64
			for _, v := range kls[r[0]:r[1]] {
				m += v
			}
			fmt.Printf("positions %d-%d: KL mean %.4f\n", r[0], r[1]-1, m/float64(r[1]-r[0]))
		}
	}
	sort.Float64s(kls)
	mean := 0.0
	for _, v := range kls {
		mean += v
	}
	fmt.Printf("logits: top-1 %d/%d, KL mean %.4f median %.4f max %.4f\n", top, T, mean/float64(len(kls)), kls[len(kls)/2], kls[len(kls)-1])
	// greedy steps
	tok := ids[len(ids)-1]
	var toks []int32
	var times []time.Duration
	out, _ := m.Step(ctx, tok, nil)
	for i := 0; i < n; i++ {
		tok = int32(argmaxOf(out))
		toks = append(toks, tok)
		t0 := time.Now()
		if out, err = m.Step(ctx, tok, nil); err != nil {
			log.Fatal(err)
		}
		times = append(times, time.Since(t0))
	}
	fmt.Println("greedy:", toks)
	if len(times) > 0 {
		sort.Slice(times, func(i, j int) bool { return times[i] < times[j] })
		var sum time.Duration
		for _, d := range times {
			sum += d
		}
		fmt.Printf("step: median %v mean %v (%.1f tokens/s); npu %v host %v\n", times[len(times)/2], sum/time.Duration(len(times)),
			float64(len(times))/sum.Seconds(), m.Prof.NPU/time.Duration(m.Pos()), (m.Prof.Step-m.Prof.Prompt)/time.Duration(m.Pos()))
	}
}

func readI32(p string) []int32 {
	b, err := os.ReadFile(p)
	if err != nil {
		log.Fatal(err)
	}
	v := make([]int32, len(b)/4)
	for i := range v {
		v[i] = int32(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

func readF32(p string) []float32 {
	b, err := os.ReadFile(p)
	if err != nil {
		log.Fatal(err)
	}
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

func cosine(a, b []float32) float64 {
	var ab, aa, bb float64
	for i := range a {
		ab += float64(a[i]) * float64(b[i])
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
	}
	return ab / math.Sqrt(aa*bb+1e-30)
}

// kl is KL(p || q) of the logits' softmaxes.
func kl(p, q []float32) float64 {
	ls := func(x []float32) []float64 {
		mx := float64(x[0])
		for _, v := range x {
			mx = max(mx, float64(v))
		}
		var s float64
		for _, v := range x {
			s += math.Exp(float64(v) - mx)
		}
		o := make([]float64, len(x))
		for i, v := range x {
			o[i] = float64(v) - mx - math.Log(s)
		}
		return o
	}
	a, b := ls(p), ls(q)
	var k float64
	for i := range a {
		k += math.Exp(a[i]) * (a[i] - b[i])
	}
	return k
}

// g4Export finishes the export out (begun by tools/amd/flm_gemma4_prepare.py) from the release
// ckpt as the recipe's finish steps do.
func g4Export(out, ckpt string) {
	steps := []recipe.Step{{Tokenizer: recipe.Strings{"tokenizer.json"}}, {Remove: recipe.Strings{"tokenizer_config.json"}}, {FLM: "gemma4"}}
	t0 := time.Now()
	if err := finish.Run(out, steps, ckpt); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%s finished in %.1f s\n", out, time.Since(t0).Seconds())
}

// g4PromptCheck runs ids through the prompt path in two calls (a pass then the rest, as a
// conversation's turns), each layer's hidden states against Hugging Face's, the last logits, and
// the time of a pass of all of them.
func g4PromptCheck(ctx context.Context, m *flmdec.G4, ids []int32, hid, lg []float32) {
	s := m.S
	T, D, V := len(ids), s.D, s.Vocab
	hs := make([][][]float32, s.Layers+1)
	for l := range hs {
		hs[l] = make([][]float32, T)
		for t := range hs[l] {
			hs[l][t] = make([]float32, D)
		}
	}
	split := T / 3
	m.Reset()
	for _, part := range [][2]int{{0, split}, {split, T}} {
		sub := make([][][]float32, s.Layers+1)
		for l := range hs {
			sub[l] = hs[l][part[0]:part[1]]
		}
		m.SetPreHidden(sub)
		out, err := m.Prompt(ctx, ids[part[0]:part[1]])
		if err != nil {
			log.Fatal(err)
		}
		t := part[1] - 1
		rl := lg[t*V : (t+1)*V]
		fmt.Printf("prompt %d-%d: last logits top-1 %v, KL %.4f\n", part[0], part[1]-1, argmaxOf(out) == argmaxOf(rl), kl(rl, out))
	}
	m.SetPreHidden(nil)
	for l := 1; l <= s.Layers; l++ {
		mn, mean := 1.0, 0.0
		for t := 0; t < T; t++ {
			c := cosine(hs[l][t], hid[(l*T+t)*D:(l*T+t+1)*D])
			mn = min(mn, c)
			mean += c
		}
		if l%6 == 0 || l == s.Layers || l < 3 {
			fmt.Printf("prompt layer %2d out: cos mean %.5f min %.5f\n", l, mean/float64(T), mn)
		}
	}
	if p := os.Getenv("G4_CPUPROF"); p != "" {
		f, _ := os.Create(p)
		pprof.StartCPUProfile(f)
		defer pprof.StopCPUProfile()
	}
	for i := 0; i < 2; i++ {
		m.Reset()
		t0 := time.Now()
		if _, err := m.Prompt(ctx, ids); err != nil {
			log.Fatal(err)
		}
		d := time.Since(t0)
		fmt.Printf("prompt of %d tokens: %v (%.0f tokens/s)\n", T, d, float64(T)/d.Seconds())
	}
}

// g4Bench times prompts of n tokens (the text's tokens repeated) from position 0 with passes of
// rows, then a decode step.
func g4Bench(ctx context.Context, dev *bonsaiai.Device, dir, ref string, n, rows int) {
	m, err := flmdec.OpenG4(ctx, dev, dir, "", 0, rows)
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()
	src := readI32(ref + ".ids.bin")
	ids := make([]int32, n)
	for i := range ids {
		ids[i] = src[i%len(src)]
	}
	if p := os.Getenv("G4_CPUPROF"); p != "" {
		f, _ := os.Create(p)
		pprof.StartCPUProfile(f)
		defer pprof.StopCPUProfile()
	}
	for i := 0; i < 3; i++ {
		m.Reset()
		t0 := time.Now()
		if _, err := m.Prompt(ctx, ids); err != nil {
			log.Fatal(err)
		}
		d := time.Since(t0)
		fmt.Printf("rows %d: prompt of %d tokens %v (%.0f tokens/s)\n", rows, n, d, float64(n)/d.Seconds())
	}
	// decode steps after the prompt
	t0 := time.Now()
	for i := 0; i < 20; i++ {
		if _, err := m.Step(ctx, ids[i], nil); err != nil {
			log.Fatal(err)
		}
	}
	fmt.Printf("decode after %d tokens: %.1f tokens/s\n", n, 20/time.Since(t0).Seconds())
}

// g4AL measures the Gemma 4 assistant's acceptance (assistant in adir) on greedy answers to the
// prompts: at each step k drafts from the target's final hidden state, against the tokens the
// target then picks: the mean tokens a verify of them would give (1 + the drafts accepted).
func g4AL(ctx context.Context, dev *bonsaiai.Device, dir, adir string, n, k int) {
	m, err := flmdec.OpenG4(ctx, dev, dir, "", 0, 0)
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()
	a, err := flmdec.LoadG4Assistant(adir, m)
	if err != nil {
		log.Fatal(err)
	}
	defer a.Close()
	tk, err := tokenizer.Load(dir + "/tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	prompts := []string{"灯台守の短い物語を書いてください。", "Write a short story about a lighthouse keeper.",
		"Write a Go function that parses a CSV line with quoted fields, and a table test for it."}
	var all []float64
	for _, p := range prompts {
		ids := append([]int32{2}, tk.Encode("<|turn>user\n"+p+"<turn|>\n<|turn>model\n")...)
		m.Reset()
		out, err := m.Prompt(ctx, ids)
		if err != nil {
			log.Fatal(err)
		}
		var gen []int32
		var drafts [][]int32
		var dt time.Duration
		for i := 0; i < n; i++ {
			next := int32(argmaxOf(out))
			h, err := m.FinalHidden()
			if err != nil {
				log.Fatal(err)
			}
			t0 := time.Now()
			d, err := a.Draft(m, next, h, m.Pos(), k)
			if err != nil {
				log.Fatal(err)
			}
			dt += time.Since(t0)
			drafts = append(drafts, d)
			gen = append(gen, next)
			if out, err = m.Step(ctx, next, nil); err != nil {
				log.Fatal(err)
			}
		}
		var sum float64
		cnt := 0
		for i, d := range drafts {
			acc := 0
			for j, t := range d {
				if i+1+j < len(gen) && gen[i+1+j] == t {
					acc++
				} else {
					break
				}
			}
			if i+k < len(gen) {
				sum += float64(1 + acc)
				cnt++
				all = append(all, float64(1+acc))
			}
		}
		fmt.Printf("%q: tokens a verify %.2f (%d steps), drafting %v a round\n", p, sum/float64(cnt), cnt, dt/time.Duration(len(drafts)))
		fmt.Println("  ", tk.Decode(gen[:min(40, len(gen))], false))
	}
	var s float64
	for _, v := range all {
		s += v
	}
	fmt.Printf("mean tokens a verify %.2f\n", s/float64(len(all)))
}
