package main

// Nemotron-H (nemotron_h_moe) on the Qwen4 decode overlay: flmdec's NH.
//
//	go run ./tools/amd/flmdec nhref GGUF DIR TEXT N OUT       the host reference's logits (no NPU)
//	go run ./tools/amd/flmdec nh GGUF DIR TEXT N [REF]         the overlay's, against REF's (KL, top-1)
//	go run ./tools/amd/flmdec nhgen GGUF DIR "QUESTION" GEN    greedy answer, no thinking
//
// DIR holds the release's config.json and tokenizer.json; -cache the device images.

import (
	"context"
	"encoding/binary"
	"fmt"
	"log"
	"math"
	"os"
	"runtime/pprof"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/shibukawa/bonsaiai"
	"github.com/shibukawa/bonsaiai/internal/chat"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec"
	"github.com/shibukawa/bonsaiai/internal/llm/flmdec/overlay"
	"github.com/shibukawa/bonsaiai/internal/llm/nemotronh"
	"github.com/shibukawa/bonsaiai/internal/tokenizer"
)

func nhHost(ggPath, dir string) (*flmdec.NHGGUF, *flmdec.NHModel, *tokenizer.Tokenizer) {
	raw, err := os.ReadFile(dir + "/config.json")
	if err != nil {
		log.Fatal(err)
	}
	c, err := nemotronh.ParseConfig(raw)
	if err != nil {
		log.Fatal(err)
	}
	g, err := flmdec.OpenNHGGUF(ggPath)
	if err != nil {
		log.Fatal(err)
	}
	if *imatrix != "" {
		if err := g.UseImportance(*imatrix); err != nil {
			log.Fatal(err)
		}
	}
	emb, err := g.Embed(c.HiddenSize)
	if err != nil {
		log.Fatal(err)
	}
	q, err := flmdec.ParseNHQuant(os.Getenv("NH_Q4"))
	if err != nil {
		log.Fatal(err)
	}
	m, err := flmdec.NewNHHostQ(c, q, g, emb)
	if err != nil {
		log.Fatal(err)
	}
	tok, err := tokenizer.Load(dir + "/tokenizer.json")
	if err != nil {
		log.Fatal(err)
	}
	return g, m, tok
}

func nhTokens(tok *tokenizer.Tokenizer, path string, n int) []int32 {
	text, err := os.ReadFile(path)
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode(string(text))
	return ids[:min(len(ids), n)]
}

func nhLoad(ctx context.Context, dev *bonsaiai.Device, g *flmdec.NHGGUF, m *flmdec.NHModel) {
	kr, err := dev.Kernel()
	if err != nil {
		log.Fatal(err)
	}
	prog, err := kr.Load(ctx, bonsaiai.ProgramSource{Xclbin: overlay.Qwen4Decode})
	if err != nil {
		log.Fatal(err)
	}
	k, err := prog.Kernel(prog.Kernels()[0])
	if err != nil {
		log.Fatal(err)
	}
	t := time.Now()
	if err := m.LoadNH(ctx, dev, k, g, flmdec.NHOptions{Cache: *cacheDir, Log: func(f string, a ...any) { log.Printf(f, a...) }}); err != nil {
		log.Fatal(err)
	}
	log.Printf("loaded in %.1f s", time.Since(t).Seconds())
	if v, err := strconv.Atoi(os.Getenv("NH_PASSES")); err == nil {
		flmdec.NHPromptPasses = v
	}
	if os.Getenv("NH_NOPREFILL") == "" {
		pp, err := kr.Load(ctx, bonsaiai.ProgramSource{Xclbin: overlay.Qwen4Prefill})
		if err != nil {
			log.Fatal(err)
		}
		pk, err := pp.Kernel(pp.Kernels()[0])
		if err != nil {
			log.Fatal(err)
		}
		rows, _ := strconv.Atoi(os.Getenv("NH_ROWS"))
		if err := m.UsePrompt(dev, pk, rows); err != nil {
			log.Fatal(err)
		}
	}
}

func logSoftmax(lg []float32) []float64 {
	top := lg[0]
	for _, v := range lg {
		top = max(top, v)
	}
	var sum float64
	for _, v := range lg {
		sum += math.Exp(float64(v - top))
	}
	ls := math.Log(sum)
	out := make([]float64, len(lg))
	for i, v := range lg {
		out[i] = float64(v-top) - ls
	}
	return out
}

// nhForced steps through ids: each position's logits to each (and their NLL of the next token).
func nhForced(ctx context.Context, m *flmdec.NHModel, ids []int32, each func(p int, lg []float32)) float64 {
	var nll float64
	counted := 0
	t0 := time.Now()
	P := 0
	if v, err := strconv.Atoi(os.Getenv("NH_PROMPT")); err == nil && v > 1 && m.Ref == nil {
		P = min(v, len(ids)-1)
	}
	for p := 0; p < len(ids)-1; p++ {
		var lg []float32
		var err error
		if P > 0 && p < P-1 {
			each(p, nil)
			continue
		}
		if P > 0 && p == P-1 {
			tp := time.Now()
			if f := os.Getenv("NH_PPROF"); f != "" {
				fh, _ := os.Create(f)
				pprof.StartCPUProfile(fh)
			}
			lg, err = m.Prompt(ctx, ids[:P])
			if f := os.Getenv("NH_DUMP"); f != "" && err == nil {
				fh, _ := os.Create(f)
				binary.Write(fh, binary.LittleEndian, lg)
				fh.Close()
			}
			if os.Getenv("NH_PPROF") != "" {
				pprof.StopCPUProfile()
			}
			d := time.Since(tp)
			log.Printf("prompt of %d tokens in %.3f s (%.0f tokens/s)", P, d.Seconds(), float64(P)/d.Seconds())
			for k, v := range m.Prof.Parts {
				if strings.HasPrefix(k, "prompt") || strings.HasPrefix(k, "npu prompt") {
					log.Printf("  %-28s %.3f s", k, v.Seconds())
				}
			}
			t0 = time.Now()
		} else {
			lg, err = m.Step(ctx, ids[p])
		}
		if err != nil {
			log.Fatalf("step %d: %v", p, err)
		}
		nll -= logSoftmax(lg)[ids[p+1]]
		counted++
		each(p, lg)
		if p%16 == 15 {
			log.Printf("%d tokens, %.1f ms a step", p+1, float64(time.Since(t0).Microseconds())/1000/float64(max(1, p+1-max(P, 0))))
		}
	}
	return math.Exp(nll / float64(counted))
}

func nhRefRun(ggPath, dir, text string, n int, out string) {
	g, m, tok := nhHost(ggPath, dir)
	m.Ref = &flmdec.NHRef{G: g, C: m.L.C}
	if os.Getenv("NH_REFQ") != "" { // the experts from the export's Q4_K images
		m.Ref = &flmdec.NHRefQ{NHRef: flmdec.NHRef{G: g, C: m.L.C}, L: m.L, Dir: os.Getenv("NH_REFQ")}
	}
	ids := nhTokens(tok, text, n)
	f, err := os.Create(out)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	binary.Write(f, binary.LittleEndian, int32(len(ids)))
	binary.Write(f, binary.LittleEndian, ids)
	ppl := nhForced(context.Background(), m, ids, func(p int, lg []float32) { binary.Write(f, binary.LittleEndian, lg) })
	fmt.Printf("reference: %d tokens, perplexity %.3f\n", len(ids), ppl)
}

func nhRun(ctx context.Context, dev *bonsaiai.Device, ggPath, dir, text string, n int, ref string) {
	g, m, tok := nhHost(ggPath, dir)
	ids := nhTokens(tok, text, n)
	var refF *os.File
	if ref != "" {
		var err error
		if refF, err = os.Open(ref); err != nil {
			log.Fatal(err)
		}
		var rn int32
		binary.Read(refF, binary.LittleEndian, &rn)
		rids := make([]int32, rn)
		binary.Read(refF, binary.LittleEndian, rids)
		if len(rids) < len(ids) {
			ids = ids[:len(rids)]
		}
		for i := range ids {
			if ids[i] != rids[i] {
				log.Fatalf("the reference's token %d differs", i)
			}
		}
	}
	nhLoad(ctx, dev, g, m)
	defer m.Close()
	V := m.L.C.VocabSize
	rl := make([]float32, V)
	var kls []float64
	top1 := 0
	t0 := time.Now()
	ppl := nhForced(ctx, m, ids, func(p int, lg []float32) {
		if refF == nil {
			return
		}
		if err := binary.Read(refF, binary.LittleEndian, rl); err != nil {
			log.Fatal(err)
		}
		if lg == nil {
			return
		}
		a, b := logSoftmax(rl), logSoftmax(lg)
		var kl float64
		for i := range a {
			kl += math.Exp(a[i]) * (a[i] - b[i])
		}
		kls = append(kls, kl)
		if argmax32(rl) == argmax32(lg) {
			top1++
		}
	})
	d := time.Since(t0)
	fmt.Printf("overlay: %d tokens, perplexity %.3f, %.1f ms a token (NPU %.1f)\n", len(ids), ppl,
		float64(d.Milliseconds())/float64(len(ids)-1), float64(m.Prof.NPU.Milliseconds())/float64(len(ids)-1))
	if len(kls) > 0 {
		var s float64
		for _, v := range kls {
			s += v
		}
		sorted := append([]float64(nil), kls...)
		sort.Float64s(sorted)
		fmt.Printf("against the reference: KL mean %.4f median %.4f max %.3f, top-1 %d/%d\n", s/float64(len(kls)),
			sorted[len(sorted)/2], sorted[len(sorted)-1], top1, len(kls))
	}
}

func argmax32(x []float32) int {
	b := 0
	for i, v := range x {
		if v > x[b] {
			b = i
		}
	}
	return b
}

func nhGen(ctx context.Context, dev *bonsaiai.Device, ggPath, dir, q string, gen int) {
	g, m, tok := nhHost(ggPath, dir)
	prompt, _, err := chat.NemotronH.Render([]chat.Message{{Role: "user", Content: chat.Content{Text: q}}}, nil, chat.Options{NoThink: true})
	if err != nil {
		log.Fatal(err)
	}
	ids := tok.Encode(prompt)
	if os.Getenv("NH_REF") == "1" {
		m.Ref = &flmdec.NHRef{G: g, C: m.L.C}
	} else {
		nhLoad(ctx, dev, g, m)
		defer m.Close()
	}
	t := time.Now()
	var lg []float32
	for _, id := range ids {
		if lg, err = m.Step(ctx, id); err != nil {
			log.Fatal(err)
		}
	}
	fmt.Printf("prompt of %d tokens in %.2f s\n", len(ids), time.Since(t).Seconds())
	end, _ := tok.ID("<|im_end|>")
	t = time.Now()
	npu0 := m.Prof.NPU
	var out []int32
	for len(out) < gen {
		next := int32(argmax32(lg))
		if next == end {
			break
		}
		out = append(out, next)
		if lg, err = m.Step(ctx, next); err != nil {
			log.Fatal(err)
		}
	}
	d := time.Since(t)
	if profOnNH := os.Getenv("FLMDEC_PROF") == "1"; profOnNH {
		for k, v := range m.Prof.Parts {
			if !strings.HasPrefix(k, "prompt") && !strings.HasPrefix(k, "npu prompt") {
				fmt.Printf("  %-14s %.2f ms a token\n", k, float64(v.Microseconds())/1000/float64(len(out)+len(ids)))
			}
		}
	}
	fmt.Printf("%s\n%d tokens in %.2f s: %.2f tokens/s (NPU %.1f ms a token)\n", tok.Decode(out, true), len(out), d.Seconds(),
		float64(len(out))/d.Seconds(), float64((m.Prof.NPU-npu0).Milliseconds())/float64(max(1, len(out))))
}

// nhSynth is random weights of the release's shapes (nhsynth: a few layers and experts), to
// check the overlay's products against the host's (FLMDEC_CHECK=1).
type nhSynth struct{ c *nemotronh.Config }

func (s nhSynth) rnd(name string, n int, scale float32) []float32 {
	var h uint64 = 1469598103934665603
	for _, b := range []byte(name) {
		h = (h ^ uint64(b)) * 1099511628211
	}
	out := make([]float32, n)
	for i := range out {
		h ^= h << 13
		h ^= h >> 7
		h ^= h << 17
		out[i] = (float32(h>>40)/float32(1<<24)*2 - 1) * scale
	}
	return out
}

func (s nhSynth) F32(name string) ([]float32, error) {
	c := s.c
	D, H, G, hd := c.HiddenSize, c.NumHeads, c.NumKVHeads, c.HeadDim
	suffix := name
	if strings.HasPrefix(name, "blk.") {
		rest := name[4:]
		suffix = rest[strings.IndexByte(rest, '.')+1:]
	}
	sc := float32(1 / math.Sqrt(float64(D)))
	n := map[string]int{
		"ssm_in.weight": flmdec.NHInProj(c) * D, "ssm_out.weight": D * flmdec.NHInner(c), "attn_q.weight": H * hd * D,
		"attn_k.weight": G * hd * D, "attn_v.weight": G * hd * D, "attn_output.weight": D * H * hd,
		"ffn_up_shexp.weight": c.SharedIntermediate * D, "ffn_down_shexp.weight": D * c.SharedIntermediate,
		"ffn_gate_inp.weight": c.NumExperts * D, "exp_probs_b.bias": c.NumExperts, "attn_norm.weight": D,
		"ssm_conv1d.weight": flmdec.NHConvDim(c) * c.ConvKernel, "ssm_conv1d.bias": flmdec.NHConvDim(c), "ssm_a": c.MambaHeads,
		"ssm_d": c.MambaHeads, "ssm_dt.bias": c.MambaHeads, "ssm_norm.weight": flmdec.NHInner(c), "output_norm.weight": D,
		"output.weight": c.VocabSize * D,
	}[suffix]
	if n == 0 {
		return nil, fmt.Errorf("nhsynth: %s", name)
	}
	v := s.rnd(name, n, sc)
	switch suffix {
	case "attn_norm.weight", "ssm_norm.weight", "output_norm.weight":
		for i := range v {
			v[i] = 1 + v[i]
		}
	case "ssm_a":
		for i := range v {
			v[i] = -1 - v[i]*float32(math.Sqrt(float64(D)))*0.5
		}
	}
	return v, nil
}

func (s nhSynth) Expert(name string, e, rows, cols int) ([]float32, error) {
	return s.rnd(fmt.Sprintf("%s/%d", name, e), rows*cols, float32(1/math.Sqrt(float64(cols)))), nil
}

func nhSynthRun(ctx context.Context, dev *bonsaiai.Device, dir, pattern string, experts, steps int) {
	raw, err := os.ReadFile(dir + "/config.json")
	if err != nil {
		log.Fatal(err)
	}
	c, err := nemotronh.ParseConfig(raw)
	if err != nil {
		log.Fatal(err)
	}
	c.Pattern, c.NumLayers, c.NumExperts = pattern, len(pattern), experts
	w := nhSynth{c}
	emb := func(tok int32, dst []float32) error {
		copy(dst, w.rnd(fmt.Sprint("tok", tok), len(dst), 1))
		return nil
	}
	q, err := flmdec.ParseNHQuant(os.Getenv("NH_Q4"))
	if err != nil {
		log.Fatal(err)
	}
	m, err := flmdec.NewNHHostQ(c, q, w, emb)
	if err != nil {
		log.Fatal(err)
	}
	kr, err := dev.Kernel()
	if err != nil {
		log.Fatal(err)
	}
	prog, err := kr.Load(ctx, bonsaiai.ProgramSource{Xclbin: overlay.Qwen4Decode})
	if err != nil {
		log.Fatal(err)
	}
	k, err := prog.Kernel(prog.Kernels()[0])
	if err != nil {
		log.Fatal(err)
	}
	if err := m.LoadNH(ctx, dev, k, w, flmdec.NHOptions{Cache: *cacheDir, Log: func(f string, a ...any) { log.Printf(f, a...) }}); err != nil {
		log.Fatal(err)
	}
	defer m.Close()
	for s := 0; s < steps; s++ {
		t := time.Now()
		lg, err := m.Step(ctx, int32(s+1))
		if err != nil {
			log.Fatal(err)
		}
		d := time.Since(t)
		if s == steps-1 {
			for k, v := range m.Prof.Parts {
				fmt.Printf("  %-12s %.2f ms a step\n", k, float64(v.Microseconds())/1000/float64(steps))
			}
		}
		fmt.Printf("step %d: %.1f ms (NPU %.1f so far), top %d\n", s, float64(d.Microseconds())/1000, float64(m.Prof.NPU.Microseconds())/1000, argmax32(lg))
	}
}

// nhExport makes an export in out from the GGUF and the release's files in dir (what the recipe's
// script and its finish step flm nemotronh do).
func nhExport(ggPath, dir, out string, context int) {
	if err := os.MkdirAll(out, 0o755); err != nil {
		log.Fatal(err)
	}
	for _, f := range []string{"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"} {
		b, err := os.ReadFile(dir + "/" + f)
		if err != nil {
			log.Fatal(err)
		}
		if err := os.WriteFile(out+"/"+f, b, 0o644); err != nil {
			log.Fatal(err)
		}
	}
	desc := fmt.Sprintf("{\n  \"model\": \"nemotronh\",\n  \"rows\": 1024,\n  \"context\": %d,\n  \"dense4\": %q,\n  \"version\": 0\n}\n", context, os.Getenv("NH_Q4"))
	if err := os.WriteFile(out+"/"+flmdec.F35File, []byte(desc), 0o644); err != nil {
		log.Fatal(err)
	}
	t := time.Now()
	if err := flmdec.WriteNHExport(out, ggPath, *imatrix, func(f string, a ...any) { log.Printf(f, a...) }); err != nil {
		log.Fatal(err)
	}
	log.Printf("written in %.0f s", time.Since(t).Seconds())
}

// nhCmp compares two logits files of nhref (the same tokens): KL of b against a, top-1.
func nhCmp(a, b string, V int) {
	fa, err := os.Open(a)
	if err != nil {
		log.Fatal(err)
	}
	fb, err := os.Open(b)
	if err != nil {
		log.Fatal(err)
	}
	var na, nb int32
	binary.Read(fa, binary.LittleEndian, &na)
	binary.Read(fb, binary.LittleEndian, &nb)
	ia, ib := make([]int32, na), make([]int32, nb)
	binary.Read(fa, binary.LittleEndian, ia)
	binary.Read(fb, binary.LittleEndian, ib)
	la, lb := make([]float32, V), make([]float32, V)
	var kl float64
	n, top := 0, 0
	for p := 0; p < int(min(na, nb))-1; p++ {
		if ia[p] != ib[p] || binary.Read(fa, binary.LittleEndian, la) != nil || binary.Read(fb, binary.LittleEndian, lb) != nil {
			break
		}
		x, y := logSoftmax(la), logSoftmax(lb)
		for i := range x {
			kl += math.Exp(x[i]) * (x[i] - y[i])
		}
		if argmax32(la) == argmax32(lb) {
			top++
		}
		n++
	}
	fmt.Printf("%d positions: KL mean %.4f, top-1 %d/%d\n", n, kl/float64(n), top, n)
}

// nhPassCost times prompt passes of few rows (a check of drafts' cost) after a prompt of P
// tokens, against a decode step.
func nhPassCost(ctx context.Context, dev *bonsaiai.Device, ggPath, dir, text string, P int) {
	g, m, tok := nhHost(ggPath, dir)
	ids := nhTokens(tok, text, P+64)
	nhLoad(ctx, dev, g, m)
	defer m.Close()
	if _, err := m.Prompt(ctx, ids[:P]); err != nil {
		log.Fatal(err)
	}
	st, _ := m.State()
	pos := m.Pos()
	m.Prof.Parts = nil
	rowsList := []int{1, 2, 4, 8, 16}
	if v, err := strconv.Atoi(os.Getenv("NH_PASSROWS")); err == nil {
		rowsList = []int{v}
	}
	for _, R := range rowsList {
		var best time.Duration
		for rep := 0; rep < 4; rep++ {
			if err := m.SetState(pos, st); err != nil {
				log.Fatal(err)
			}
			t := time.Now()
			var err error
			if R == 1 {
				_, err = m.Step(ctx, ids[P])
			} else {
				_, err = m.Prompt(ctx, ids[P:P+R])
			}
			if err != nil {
				log.Fatal(err)
			}
			if d := time.Since(t); rep == 0 || d < best {
				best = d
			}
		}
		fmt.Printf("rows %2d: %.1f ms (%.1f ms a row)\n", R, float64(best.Microseconds())/1000, float64(best.Microseconds())/1000/float64(R))
		if len(rowsList) == 1 {
			for k, v := range m.Prof.Parts {
				if strings.Contains(k, "prompt") {
					fmt.Printf("  %-26s %.1f ms a pass\n", k, float64(v.Microseconds())/1000/4)
				}
			}
		}
	}
}

// nhCheckTest compares a check's rows with decode steps from the same state, and steps after a
// commit of n rows with steps that never checked.
func nhCheckTest(ctx context.Context, dev *bonsaiai.Device, ggPath, dir, text string, P, n int) {
	g, m, tok := nhHost(ggPath, dir)
	ids := nhTokens(tok, text, P+32)
	nhLoad(ctx, dev, g, m)
	defer m.Close()
	if _, err := m.Prompt(ctx, ids[:P]); err != nil {
		log.Fatal(err)
	}
	st, _ := m.State()
	pos := m.Pos()
	R := m.CheckRows()
	kl := func(a, b []float32) float64 {
		x, y := logSoftmax(a), logSoftmax(b)
		var s float64
		for i := range x {
			s += math.Exp(x[i]) * (x[i] - y[i])
		}
		return s
	}
	// the steps' logits
	var steps [][]float32
	for i := 0; i < R+4; i++ {
		lg, err := m.Step(ctx, ids[P+i])
		if err != nil {
			log.Fatal(err)
		}
		steps = append(steps, append([]float32(nil), lg...))
	}
	if err := m.SetState(pos, st); err != nil {
		log.Fatal(err)
	}
	t := time.Now()
	if err := m.Check(ctx, ids[P:P+R]); err != nil {
		log.Fatal(err)
	}
	d := time.Since(t)
	for i := 0; i < R; i++ {
		r := m.CheckRow(i)
		fmt.Printf("row %d: KL against the step %.4f, top %d / %d\n", i, kl(steps[i], r), argmax32(r), argmax32(steps[i]))
	}
	fmt.Printf("check of %d rows in %.1f ms\n", R, float64(d.Microseconds())/1000)
	if err := m.Commit(n); err != nil {
		log.Fatal(err)
	}
	for i := n; i < n+4; i++ {
		lg, err := m.Step(ctx, ids[P+i])
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("after keeping %d: step %d KL against the plain steps' %.4f, top %d / %d\n", n, i, kl(steps[i], lg), argmax32(lg), argmax32(steps[i]))
	}
}
